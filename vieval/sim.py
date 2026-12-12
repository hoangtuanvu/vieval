"""A simulated VLM behind an OpenAI-compatible API, for the demo, the tests and an offline try. No model.

    python -m vieval.sim --bench bench --port 8100        # then: vieval run --server http://127.0.0.1:8100/v1 ...

It looks each request up in the benchmarks it was given and answers from the references, making
the mistakes real models make in Vietnamese, each at a set rate and seeded per item, so a run is
reproducible:

  right          the reference as written
  verbose        "Câu trả lời là: <reference>."          (exact match fails; containment holds)
  tone           the other tone placement (hòa <-> hoà)   (recovered by the "tone" rung)
  nfd            the reference in decomposed Unicode       (recovered by the "nfc" rung)
  iy             the other i/y spelling (kỹ <-> kĩ)        (recovered by the "iy" rung)
  diacritics     every diacritic dropped ("xa hoi")        (wrong; flagged as diacritic-only)
  english        "The answer is <reference>"               (flagged as mixed language)
  han            the reference plus Chinese characters     (flagged as another script)
  wrong          another item's reference                  (wrong)

Choice and yes/no items are right at a set rate; a structured-output request is always honoured.
A test can make calls fail: ``fail`` maps item ids to the HTTP status their requests get, and
``fail_all`` answers every request with one.
It never looks at an image or a clip, but where several items share one question (a video set
asks "Describe the road layout..." of every clip) the media URL in the request tells them apart.
An item without a reference (references withheld) gets a seeded verdict, letter or span, and an
invented sentence in the language it was asked in, with the same mistakes as above. Standard
library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import signal
import sys
import threading
import unicodedata
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

from .data import YES_NO, Benchmark
from .run import DOCTOR_QUESTION, DOCTOR_TEXT_QUESTION, media_url_path
from .text import _LETTER, fold, nfc, parse_syllable, render, tone_index

MODEL_ID = "simulated-vlm"
# Answers to text items that have no reference, in the language the item was asked in.
INVENTED = {
    "vi": [
        "Một xe máy màu đỏ va chạm với xe tải màu trắng ở giữa giao lộ.",
        "Đường đông, các xe đi chậm và không có sự cố nào.",
        "Chiếc xe con màu trắng rẽ trái mà không nhường đường cho xe đi thẳng.",
        "Hai xe dừng lại sau va chạm, không ai bị thương.",
    ],
    "en": [
        "A red motorbike collides with a white truck in the middle of the intersection.",
        "Traffic is heavy and slow, with no incident.",
        "The white car turns left without yielding to oncoming traffic.",
        "Both vehicles stop after the collision; no one is hurt.",
    ],
}


@dataclass
class Profile:
    """How often each kind of answer comes back for text items; the rest is ``right``."""

    verbose: float = 0.10
    tone: float = 0.08
    nfd: float = 0.04
    iy: float = 0.04
    diacritics: float = 0.05
    english: float = 0.03
    han: float = 0.02
    wrong: float = 0.12
    choice_right: float = 0.70
    yes_no_right: float = 0.80

    def kinds(self) -> list[tuple[str, float]]:
        return [
            (k, getattr(self, k)) for k in ("verbose", "tone", "nfd", "iy", "diacritics", "english", "han", "wrong")
        ]


def swap_tone(text: str) -> str:
    """Move every oa / oe / uy tone to the other placement (hòa <-> hoà)."""

    def one(m):
        w = m.group(0)
        p = parse_syllable(w)
        if p is None or w != w.lower():
            return w
        onset, nucleus, coda, tone = p
        main, first = tone_index(nucleus, coda, "main"), tone_index(nucleus, coda, "first")
        if not tone or main == first:
            return w
        other = first if w == render(onset, nucleus, coda, tone, main) else main
        return render(onset, nucleus, coda, tone, other)

    return _LETTER.sub(one, nfc(text))


def swap_iy(text: str) -> str:
    """Swap i and y in open syllables after a consonant (kỹ <-> kĩ)."""

    def one(m):
        w = m.group(0)
        p = parse_syllable(w)
        if p is None or w != w.lower():
            return w
        onset, nucleus, coda, tone = p
        if nucleus not in ("i", "y") or coda or not onset or onset == "gi":
            return w
        return render(onset, "y" if nucleus == "i" else "i", "", tone, 0)

    return _LETTER.sub(one, nfc(text))


def strip_diacritics(text: str) -> str:
    d = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return nfc("".join(c for c in d if not unicodedata.combining(c)))


def _url_tail(bench: Benchmark, rel) -> str:
    """How the path of a request's media URL ends for an item's image or clip: the path ``vieval run`` puts under
    --media-base-url, which a file:// URL ends with too. A path the run would not send is matched as it is."""
    try:
        return media_url_path(bench, rel)
    except (ValueError, TypeError, OSError, RuntimeError):  # outside the media root; a symlink loop before 3.13
        return str(rel)


@dataclass
class SimModel:
    benches: list[Benchmark]
    profile: Profile = field(default_factory=Profile)
    seed: int = 2026
    misses: int = 0
    fail: dict = field(default_factory=dict)  # item id -> the HTTP status its requests get
    fail_all: int | None = None  # every request gets this HTTP status

    def __post_init__(self):
        self.lookup: dict[str, list[tuple[Benchmark, dict]]] = {}
        self.refs: dict[str, list[str]] = {}  # text references per benchmark, for wrong answers
        for b in self.benches:
            for split in b.splits():
                for it in b.items(split):
                    for prompt in dict.fromkeys(b.prompt(it, lang) for lang in ("vi", "en")):
                        self.lookup.setdefault(prompt, []).append((b, it))
                    if it.get("task", "short") in ("short", "open"):
                        self.refs.setdefault(b.name, []).extend([str(a) for a in it.get("answers") or []][:1])
        self._lock = threading.Lock()

    @staticmethod
    def _pick(found: list, body: dict) -> tuple[Benchmark, dict]:
        """Of the items sharing a question, the one whose media the request carries (by path)."""
        if len(found) == 1:
            return found[0]
        urls = [  # each media URL's path: an http one may carry a query after it (a file server's token)
            unquote(urlsplit(str((part.get(key) or {}).get("url", ""))).path)
            for msg in body.get("messages", [])
            if isinstance(msg.get("content"), list)
            for part in msg["content"]
            if isinstance(part, dict)
            for key in ("image_url", "video_url")
            if isinstance(part.get(key), dict)
        ]
        for bench, item in found:
            media = item.get("image") or []
            media = ([media] if isinstance(media, str) else list(media)) + (
                [item["video"]] if item.get("video") else []
            )
            if media and all(any(u.endswith("/" + _url_tail(bench, rel)) for u in urls) for rel in media):
                return bench, item
        return found[0]

    def rng(self, key: str) -> HashRandom:
        return HashRandom(f"{self.seed}:{key}")

    def text_answer(self, item: dict, rng: HashRandom, bench: str = "", lang: str = "vi") -> str:
        ref = str((item.get("answers") or [""])[0])
        pool = self.refs.get(bench, [])
        if not ref.strip():  # no reference: an invented answer, with the same mistakes
            pool = INVENTED.get(lang, INVENTED["en"])
            ref = rng.choice(pool)
        roll, acc, kind = rng.random(), 0.0, "right"
        for name, p in self.profile.kinds():
            acc += p
            if roll < acc:
                kind = name
                break
        if kind == "verbose":
            return f"Câu trả lời là: {ref}."
        if kind == "tone":
            return swap_tone(ref)
        if kind == "nfd":
            return unicodedata.normalize("NFD", ref)
        if kind == "iy":
            return swap_iy(ref)
        if kind == "diacritics":
            return strip_diacritics(ref)
        if kind == "english":
            return f"The answer is {ref}"
        if kind == "han":
            return f"{ref} 的"
        if kind == "wrong":
            others = [r for r in pool if fold(r) != fold(ref)]
            return rng.choice(others) if others else "không biết"
        return ref

    @staticmethod
    def _text(body: dict) -> str:
        text = ""
        for msg in body.get("messages", []):
            content = msg.get("content")
            if isinstance(content, list):
                text = next((p.get("text", "") for p in content if p.get("type") == "text"), text)
            elif msg.get("role") == "user":
                text = content or text
        return text

    def status(self, body: dict) -> int:
        """The HTTP status this request gets: 200, or a failure a test asked for."""
        if self.fail_all:
            return self.fail_all
        found = self.lookup.get(self._text(body))
        if found and self.fail:
            return self.fail.get(self._pick(found, body)[1]["id"], 200)
        return 200

    def answer(self, body: dict) -> str:
        text = self._text(body)
        found = self.lookup.get(text)
        choices = (
            (body.get("structured_outputs") or {}).get("choice")
            or body.get("guided_choice")
            or (body.get("guided_decoding") or {}).get("choice")
        )
        if found is None and text == DOCTOR_QUESTION:  # `vieval doctor`'s red square: a model that sees it
            return choices[0] if choices else "Đỏ"
        if found is None and text == DOCTOR_TEXT_QUESTION:  # its checks asked without an image (milk: white)
            return choices[0] if choices else "Trắng"
        if found is None:
            with self._lock:
                self.misses += 1
            return choices[0] if choices else "Không rõ."
        bench, item = self._pick(found, body)
        rng = self.rng(f"{bench.name}/{item['id']}")
        task = item.get("task", "short")
        lang = bench.ask_lang(
            item, "en" if text == bench.prompt(item, "en") and text != bench.prompt(item, "vi") else "vi"
        )
        gold = str((item.get("answers") or [""])[0]).strip()
        if task == "choice":
            letters = sorted((item.get("choices") or {}).keys()) or list("ABCD")
            if gold:
                wrong = [x for x in letters if x != gold.upper()] or letters
                pick = gold.upper() if rng.random() < self.profile.choice_right else rng.choice(wrong)
            else:
                pick = rng.choice(letters)
            return pick if choices else f"Đáp án: {pick}"
        if task == "yes_no":
            yes, no = choices if choices and len(choices) == 2 else YES_NO[lang]
            if gold:
                gold_yes = gold.lower() in ("có", "yes", "đúng", "phải")
                right = rng.random() < self.profile.yes_no_right
                pick = yes if gold_yes == right else no
            else:
                pick = yes if rng.random() < 0.5 else no
            return pick if choices else f"{pick}."
        if task == "temporal":
            if gold:
                return gold
            a = int(rng.random() * 80) / 10
            return json.dumps({"start": f"00:{a:04.1f}", "end": f"00:{a + 1 + int(rng.random() * 40) / 10:04.1f}"})
        return self.text_answer(item, rng, bench.name, lang)


class HashRandom:
    """Uniform draws from SHA-256 of (key, counter): independent per item, the same on every run.

    (``random.Random`` seeded with near-identical strings gave visibly correlated first draws.)
    """

    def __init__(self, key: str):
        self.key, self.n = key, 0

    def random(self) -> float:
        self.n += 1
        digest = hashlib.sha256(f"{self.key}:{self.n}".encode()).digest()
        return int.from_bytes(digest[:7], "big") / 2**56

    def choice(self, seq):
        return seq[int(self.random() * len(seq))]


LOOPBACK_NAMES = ("127.0.0.1", "localhost", "::1")
MAX_BODY = 256 << 20  # a request with several base64 images (32 MB each at most) fits; a larger one is not read


def _host_name(header: str | None) -> str:
    """The host name in a Host header, port and IPv6 brackets dropped."""
    host = (header or "").strip().lower()
    if host.startswith("["):
        return host[1 : host.find("]")] if "]" in host else host
    return host.rsplit(":", 1)[0] if host.count(":") == 1 else host


class _Handler(BaseHTTPRequestHandler):
    server: SimServer

    def log_message(self, *args):
        pass

    def _refused(self) -> bool:
        """It answers requests addressed to this machine only: a web page whose name rebinds to 127.0.0.1
        must not read answers made from a benchmark's references."""
        if _host_name(self.headers.get("Host")) in LOOPBACK_NAMES:
            return False
        self._send({"object": "error", "message": "this simulated model answers on a loopback address only"}, 403)
        return True

    def _send(self, obj, status: int = 200):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self._refused():
            return
        self._send({"object": "list", "data": [{"id": MODEL_ID, "object": "model"}]})

    def do_POST(self):
        if self._refused():
            return
        try:
            length = int(self.headers.get("Content-Length") or "")
        except ValueError:
            return self._send({"object": "error", "message": "a request needs its Content-Length"}, 411)
        if not 0 <= length <= MAX_BODY:
            return self._send({"object": "error", "message": f"a request body is at most {MAX_BODY} bytes"}, 413)
        try:
            body = json.loads(self.rfile.read(length))
        except ValueError:
            return self._send({"object": "error", "message": "the body is not JSON"}, 400)
        if not isinstance(body, dict):
            return self._send({"object": "error", "message": "the body is not a JSON object"}, 400)
        if self.server.bodies is not None:
            self.server.bodies.append(body)
        status = self.server.sim.status(body)
        if status != 200:
            return self._send({"object": "error", "message": f"simulated failure {status}", "code": status}, status)
        content = self.server.sim.answer(body)
        message = {"role": "assistant", "content": content}
        if (body.get("chat_template_kwargs") or {}).get("enable_thinking"):
            message["reasoning_content"] = "suy nghĩ từng bước"
        self._send(
            {
                "object": "chat.completion",
                "model": MODEL_ID,
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 300, "completion_tokens": max(1, len(content) // 3)},
            }
        )


class SimServer(ThreadingHTTPServer):
    """The simulated model server: the model it answers as, and every request body it received (for the
    tests; ``keep_bodies=False``, as the command line serves it, keeps none)."""

    def __init__(self, address: tuple[str, int], sim: SimModel, keep_bodies: bool = True):
        super().__init__(address, _Handler)
        self.sim = sim
        self.bodies: list[dict] | None = [] if keep_bodies else None


def start(sim: SimModel, host: str = "127.0.0.1", port: int = 0) -> SimServer:
    """Serve in a background thread; port 0 picks a free one. Stop with srv.shutdown(); srv.server_close()."""
    srv = SimServer((host, port), sim)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def url(srv) -> str:
    host, port = srv.server_address[:2]
    return f"http://{host}:{port}/v1"


def main(argv=None) -> int:
    """Serve the simulated model for the benchmark folders given, on 127.0.0.1, until Ctrl-C or SIGTERM."""
    from .bundle import bench_folders
    from .data import load_benchmark

    p = argparse.ArgumentParser(
        prog="python -m vieval.sim",
        description="A simulated VLM behind an OpenAI-compatible API, on 127.0.0.1: it answers the items of the "
        "benchmarks given from their references, with the mistakes real models make in Vietnamese. No model, "
        "no GPU, no network: start it, then point vieval doctor and vieval run --server at the address it "
        "prints, to try a run after an install. Ctrl-C stops it.",
    )
    p.add_argument(
        "--bench",
        action="append",
        required=True,
        metavar="DIR",
        help="a benchmark folder, or a folder of them (repeat): the items it answers",
    )
    p.add_argument("--port", type=int, default=0, help="the port on 127.0.0.1 (default 0: a free one, printed)")
    p.add_argument("--seed", type=int, default=2026, help="the seed of its answers (default 2026)")
    a = p.parse_args(argv)
    try:
        benches = [load_benchmark(folder) for folder in bench_folders(a.bench)]
    except ValueError as e:
        print(f"python -m vieval.sim: {e}", file=sys.stderr)
        return 2
    try:
        srv = SimServer(("127.0.0.1", a.port), SimModel(benches, seed=a.seed), keep_bodies=False)
    except OSError as e:
        print(f"python -m vieval.sim: port {a.port}: {e.strerror or e}", file=sys.stderr)
        return 2
    names = ", ".join(b.name for b in benches)
    print(
        f"simulated model {MODEL_ID} on {url(srv)} for {names}: vieval run --server {url(srv)} --bench <one of "
        f"them> --out <run folder>. Ctrl-C stops it.",
        flush=True,
    )
    previous = None
    if threading.current_thread() is threading.main_thread():  # SIGTERM stops it as Ctrl-C does
        previous = signal.signal(signal.SIGTERM, _interrupt)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)
    return 0


def _interrupt(signum, frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    raise SystemExit(main())
