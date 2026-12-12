"""Edge cases of the runner: requests, media, retries and resume, each found by attacking vieval.run with a
scripted server, and each fixed. Synthetic data only; servers bind ephemeral ports on 127.0.0.1."""

import functools
import json
import socket
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import pytest

from vieval.cli import main as cli
from vieval.data import write_benchmark
from vieval.run import (
    Endpoint,
    EndpointError,
    build_request,
    complies,
    doctor,
    media_part,
    post,
    read_predictions,
    run_benchmarks,
)
from vieval.score import score_run
from vieval.sim import SimModel

QUIET = dict(progress=lambda *_: None)


class Canned(BaseHTTPRequestHandler):
    """A model server whose answer to each POST is ``server.reply(body, headers)``: (status, JSON object or raw
    bytes). GET lists one model, "m", unless ``server.listing`` says otherwise. Every request body is kept in
    ``server.bodies``."""

    def log_message(self, *a):
        pass

    def do_GET(self):
        self._send(200, getattr(self.server, "listing", {"data": [{"id": "m"}]}))

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
        with self.server.lock:
            self.server.bodies.append(body)
        status, answer = self.server.reply(body, self.headers)
        self._send(status, answer)

    def _send(self, status, answer):
        data = answer if isinstance(answer, bytes) else json.dumps(answer, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def canned():
    servers = []

    def start(reply):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), Canned)
        srv.daemon_threads = True
        srv.reply, srv.bodies, srv.lock = reply, [], threading.Lock()
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"

    yield start
    for srv in servers:
        srv.shutdown()
        srv.server_close()


def prompt_of(body: dict) -> str:
    return next(p["text"] for p in body["messages"][-1]["content"] if p.get("type") == "text")


def completion(content, **message) -> dict:
    return {"choices": [{"message": {"content": content, **message}, "finish_reason": "stop"}]}


def open_bench(root, questions, name="b"):
    """A benchmark of open questions, one item per question, ids b/0, b/1..."""
    items = [{"id": f"{name}/{i}", "task": "open", "question": q, "answers": ["x"]} for i, q in enumerate(questions)]
    return write_benchmark(root, {"name": name, "lang": "vi"}, {"test": items})


# --- predictions.jsonl ---------------------------------------------------------------------------------------


def test_an_answer_holding_a_unicode_line_separator_is_kept_and_never_asked_again(tmp_path, canned):
    """str.splitlines() splits on U+2028, U+2029 and U+0085 as well as on a newline, and json.dumps with
    ensure_ascii=False writes those three raw. An answer holding one (a model's line break) was cut in two when
    predictions.jsonl was read back: its item counted as never asked, the run as incomplete, and every resume
    asked it again; at temperature 0 the same answer came back, so the run could never complete."""
    said = {"Câu một?": "dòng một\u2028dòng hai", "Câu hai?": "đoạn một\u2029đoạn hai", "Câu ba?": "chữ\x85tiếp"}
    bench = open_bench(tmp_path / "b", list(said))
    srv, url = canned(lambda body, _: (200, completion(next(a for q, a in said.items() if q in prompt_of(body)))))
    ep = Endpoint(url=url, model="m")
    res = run_benchmarks([bench], ep, tmp_path / "run", lang="vi", **QUIET)
    assert (res.status, res.answered, res.errors, res.missing) == ("complete", 3, 0, 0)
    preds = read_predictions(tmp_path / "run" / "predictions.jsonl")
    assert sorted(r["prediction"] for r in preds.values()) == sorted(said.values())
    asked = len(srv.bodies)
    assert run_benchmarks([bench], ep, tmp_path / "run", lang="vi", **QUIET).status == "complete"
    assert len(srv.bodies) == asked  # the resume asked nothing again
    # Written escaped, so a reader that splits lines on them (any str.splitlines()) still reads one record a line.
    text = (tmp_path / "run" / "predictions.jsonl").read_text(encoding="utf-8")
    assert not {"\u2028", "\u2029", "\x85"} & set(text) and len(text.splitlines()) == 3


# --- what a chat completion holds ------------------------------------------------------------------------------


def parts_reply(body, _headers):
    """The answer as a list of content parts: a choice's first option, else đỏ (doctor's red square) or a sentence."""
    rule = body.get("structured_outputs") or body.get("guided_decoding") or {}
    options = rule.get("choice") or body.get("guided_choice")
    if options:
        return 200, completion([{"type": "text", "text": options[0]}])
    if "Màu chủ đạo" in prompt_of(body):
        return 200, completion([{"type": "text", "text": "Đỏ"}])
    return 200, completion([{"type": "reasoning", "text": "nghĩ"}, {"type": "text", "text": "Một "}, "câu."])


def test_content_given_as_a_list_of_text_parts_is_the_answer(tmp_path, canned):
    """Content may come back as a list of parts, the form a request sends it in ([{"type": "text", "text": "A"}]).
    The run took it for a string: every item failed with "AttributeError: 'list' object has no attribute 'strip'",
    and doctor said image input failed. The answer is now the text of its text parts, in order."""
    items = [
        {"id": "b/0", "task": "choice", "question": "Chọn?", "choices": {"A": "một", "B": "hai"}, "answers": ["A"]},
        {"id": "b/1", "task": "open", "question": "Tả?", "answers": ["x"]},
    ]
    bench = write_benchmark(tmp_path / "b", {"name": "b", "lang": "vi"}, {"test": items})
    _, url = canned(parts_reply)
    res = run_benchmarks([bench], Endpoint(url=url, model="m"), tmp_path / "run", lang="vi", **QUIET)
    assert (res.status, res.answered, res.errors) == ("complete", 2, 0)
    preds = read_predictions(tmp_path / "run" / "predictions.jsonl")
    assert preds[("b", "b/0")]["prediction"] == "A" and preds[("b", "b/0")]["compliant"] is True
    assert preds[("b", "b/1")]["prediction"] == "Một câu."
    checks = {name: passed for name, passed, _ in doctor(Endpoint(url=url, model="m"))}
    assert checks["image input"] is True and checks["structured outputs (structured)"] is True


def test_an_answer_without_choices_says_so_in_words_and_quotes_the_servers_own(tmp_path, canned):
    """A gateway may answer 200 with an error object and no choices. The record said "KeyError: 'choices'"; it now
    says what was wrong with the answer, with the server's own message (never on the web page, which echoes none)."""
    bench = open_bench(tmp_path / "b", ["Câu một?"])
    _, url = canned(lambda body, _: (200, {"error": {"message": "model overloaded", "code": 503}}))
    for echo, out in ((True, "cli"), (False, "page")):
        ep = Endpoint(url=url, model="m", echo_errors=echo)
        res = run_benchmarks([bench], ep, tmp_path / out, lang="vi", max_errors="100%", **QUIET)
        rec = read_predictions(tmp_path / out / "predictions.jsonl")[("b", "b/0")]
        assert res.errors == 1 and rec["error_kind"] == "response" and "KeyError" not in rec["error"]
        assert "no choices" in rec["error"] and ("model overloaded" in rec["error"]) is echo


@pytest.mark.parametrize(
    "answer",
    [
        completion("Có", reasoning=7),  # a reasoning field that is not text
        {**completion("Có"), "usage": "n/a"},  # usage that is not an object
        {**completion("Có"), "usage": {"prompt_tokens": "300", "completion_tokens": "2"}},  # counts as text
        {"choices": [{"message": {"content": "Có"}, "finish_reason": {"type": "stop"}}]},  # finish_reason not text
    ],
)
def test_odd_fields_beside_a_good_answer_never_lose_it_nor_break_its_scoring(tmp_path, canned, answer):
    """A reasoning, usage or finish_reason field of an odd type made an answered item fail ("object of type 'int'
    has no len()", "'str' object has no attribute 'get'"), and token counts sent as text broke `score` later
    (the median of "2" and 3). The answer is kept; what is not text or a whole number is left out."""
    bench = open_bench(tmp_path / "b", ["Câu một?", "Câu hai?"])
    _, url = canned(lambda body, _: (200, answer))
    res = run_benchmarks([bench], Endpoint(url=url, model="m"), tmp_path / "run", lang="vi", **QUIET)
    assert (res.status, res.answered) == ("complete", 2)
    rec = read_predictions(tmp_path / "run" / "predictions.jsonl")[("b", "b/0")]
    assert rec["prediction"] == "Có" and rec["reasoning_chars"] == 0
    assert rec["prompt_tokens"] is None and rec["completion_tokens"] is None
    assert rec["finish_reason"] in ("stop", None)
    assert score_run(tmp_path / "run")["benchmarks"][0]["answered"] == 2


def test_an_answer_holding_half_a_surrogate_pair_is_stored_not_a_crash_of_the_run(tmp_path, canned):
    """JSON may carry half of a UTF-16 surrogate pair ("\\ud83d": an emoji cut at max_tokens by a server that
    counts UTF-16 units); UTF-8 cannot. Writing that record raised UnicodeEncodeError: the run crashed with a
    traceback, run.json said "interrupted: run the same command again to resume", and the same answer crashed
    every resume. The half pair is now stored as U+FFFD, and the rest of the answer as it came."""
    bench = open_bench(tmp_path / "b", ["Câu một?", "Câu hai?"])
    raw = b'{"choices": [{"message": {"content": "xe m\\u00e1y \\ud83d"}, "finish_reason": "length\\udc00"}]}'
    _, url = canned(lambda body, _: (200, raw))
    res = run_benchmarks([bench], Endpoint(url=url, model="m"), tmp_path / "run", lang="vi", **QUIET)
    assert (res.status, res.answered) == ("complete", 2)
    rec = read_predictions(tmp_path / "run" / "predictions.jsonl")[("b", "b/0")]
    assert rec["prediction"] == "xe máy �" and rec["finish_reason"] == "length�"
    assert score_run(tmp_path / "run")["benchmarks"][0]["answered"] == 2


# --- one item's fault is that item's -------------------------------------------------------------------------


def test_a_symlink_loop_among_base64_media_fails_its_own_item_not_the_run(tmp_path, canned, capsys):
    """Python before 3.13 raises RuntimeError, not OSError, for a path that resolves through a symlink loop. In
    base64 mode (the default for images) the run's size check let it out: the whole run crashed before it asked
    anything, with a traceback. That item now fails alone, and the others are asked."""
    media = tmp_path / "b" / "media"
    media.mkdir(parents=True)
    (media / "ok.png").write_bytes(b"\x89PNG not really")
    (media / "loop-a.png").symlink_to("loop-b.png")
    (media / "loop-b.png").symlink_to("loop-a.png")
    items = [
        {"id": f"b/{i}", "task": "short", "question": f"Câu {i}?", "image": f"media/{name}", "answers": ["x"]}
        for i, name in enumerate(["ok.png", "loop-a.png", "ok.png"])
    ]
    bench = write_benchmark(tmp_path / "b", {"name": "b", "lang": "vi"}, {"test": items})
    srv, url = canned(lambda body, _: (200, completion("x")))
    res = run_benchmarks([bench], Endpoint(url=url, model="m"), tmp_path / "run", lang="vi", workers=1, **QUIET)
    assert (res.status, res.answered, res.errors, res.missing) == ("incomplete", 2, 1, 0)
    assert "loop-a.png" in read_predictions(tmp_path / "run" / "predictions.jsonl")[("b", "b/1")]["error"]
    argv = ["run", "--server", url, "--model", "m", "--bench", str(bench.root), "--out", str(tmp_path / "cli")]
    assert cli(argv) == 3 and "Traceback" not in capsys.readouterr().err  # incomplete, as any failed item makes it


@pytest.mark.parametrize("lang", ["vi", "en"])
def test_an_item_whose_task_this_vieval_does_not_know_fails_alone_in_any_language(tmp_path, canned, capsys, lang):
    """A benchmark written for a newer vieval may hold a task this one does not know. Asked in the benchmark's own
    language, such an item failed alone. Asked in another (--lang en on a Vietnamese set), looking up its prompt
    raised before call()'s guard and killed the worker thread: a traceback on stderr, and with one worker no item
    after it was ever asked. It now fails alone in either language, and the run asks the rest."""
    items = [{"id": "b/0", "task": "caption", "question": "Tả?", "answers": ["x"]}]
    items += [{"id": f"b/{i}", "task": "short", "question": f"Câu {i}?", "answers": ["x"]} for i in (1, 2)]
    bench = write_benchmark(tmp_path / "b", {"name": "b", "lang": "vi"}, {"test": items})
    _, url = canned(lambda body, _: (200, completion("x")))
    res = run_benchmarks([bench], Endpoint(url=url, model="m"), tmp_path / "run", lang=lang, workers=1, **QUIET)
    assert (res.answered, res.errors, res.missing) == (2, 1, 0)
    assert "caption" in read_predictions(tmp_path / "run" / "predictions.jsonl")[("b", "b/0")]["error"]
    assert "Traceback" not in capsys.readouterr().err


def test_an_item_this_machine_cannot_send_is_recorded_as_local_not_as_the_servers_reply(tmp_path, canned):
    """Some requests cannot be built or encoded here, and never reach the server: an image path that leaves the media
    folder, a task this vieval does not know, a question holding half a surrogate pair (JSON carries it, UTF-8 cannot).
    Each was recorded with error_kind "response", so the page counted it as "an unusable reply" and advised checking
    the server. It is now "local", beside its own error, and the server is asked only the item it can be."""
    (tmp_path / "outside.png").write_bytes(b"not the benchmark's")
    rows = [
        {"id": "b/0", "task": "short", "question": "Màu gì?", "image": "../outside.png"},
        {"id": "b/1", "task": "caption", "question": "Tả?"},
        {"id": "b/2", "task": "short", "question": "Câu nửa " + chr(0xD83D)},
        {"id": "b/3", "task": "short", "question": "Câu một?"},
    ]
    bench = write_benchmark(tmp_path / "b", {"name": "b", "lang": "vi"}, {"test": []})
    lines = [json.dumps({**r, "answers": ["x"]}) + "\n" for r in rows]  # ASCII: the half pair written as an escape
    bench.split_file("test").write_text("".join(lines), encoding="utf-8")
    srv, url = canned(lambda body, _: (200, completion("x")))
    res = run_benchmarks([bench], Endpoint(url=url, model="m"), tmp_path / "run", lang="vi", max_errors=3, **QUIET)
    assert (res.answered, res.errors, res.missing) == (1, 3, 0) and len(srv.bodies) == 1
    preds = read_predictions(tmp_path / "run" / "predictions.jsonl")
    for n, words in ((0, "leaves the media folder"), (1, "caption"), (2, "UnicodeEncodeError")):
        assert preds[("b", f"b/{n}")]["error_kind"] == "local" and words in preds[("b", f"b/{n}")]["error"], n
    assert score_run(tmp_path / "run")["benchmarks"][0]["error_kinds"] == {"local": 3}


def test_an_item_that_fails_on_this_machine_never_hides_an_endpoint_that_cannot_be_reached(tmp_path, canned):
    """A run stops after --max-consecutive-failures calls in a row could not reach the endpoint. An item that failed
    here, between two of them, reset that count, so items that cannot be sent, spread through a set, kept a run going
    against an endpoint that answered nothing. Such an item now leaves the count as it was, as a missing file does."""
    rows = [
        {"id": "b/0", "task": "short", "question": "Bận một?"},
        {"id": "b/1", "task": "caption", "question": "Tả?"},
        {"id": "b/2", "task": "short", "question": "Bận hai?"},
        {"id": "b/3", "task": "short", "question": "Câu ba?"},
    ]
    bench = write_benchmark(
        tmp_path / "b", {"name": "b", "lang": "vi"}, {"test": [{**r, "answers": ["x"]} for r in rows]}
    )
    busy = {"error": {"message": "busy"}}
    _, url = canned(lambda body, _: (503, busy) if "Bận" in prompt_of(body) else (200, completion("x")))
    ep = Endpoint(url=url, model="m", retries=0)
    res = run_benchmarks(
        [bench], ep, tmp_path / "run", lang="vi", workers=1, max_errors="100%", max_consecutive_failures=2, **QUIET
    )
    assert res.broke_off and "2 calls in a row could not reach the endpoint" in res.reason
    assert (res.answered, res.errors, res.missing) == (0, 3, 1)


# --- transport -------------------------------------------------------------------------------------------------------


def raw_server(answer):
    """A server on a bare socket: each connection's request is read whole, then ``answer(conn)`` runs. Returns the
    base URL and a list each finished ``answer`` appends its result to."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(8)
    done: list = []

    def one(conn):
        with conn:
            data = b""
            while b"\r\n\r\n" not in data:
                data += conn.recv(65536)
            head, _, body = data.partition(b"\r\n\r\n")
            length = next(int(h.split(b":")[1]) for h in head.split(b"\r\n") if h.lower().startswith(b"content-length"))
            while len(body) < length:
                body += conn.recv(65536)
            done.append(answer(conn))

    def serve():
        while True:
            try:
                conn, _ = sock.accept()
            except OSError:
                return
            threading.Thread(target=one, args=(conn,), daemon=True).start()

    threading.Thread(target=serve, daemon=True).start()
    return sock, f"http://127.0.0.1:{sock.getsockname()[1]}/v1", done


def test_a_server_that_hangs_up_without_answering_is_named_so():
    """http.client.RemoteDisconnected is a kind of ConnectionResetError, and _no_answer asked about the reset first,
    so its own branch never ran: a server that read the request and closed the connection was reported as "the
    connection was reset", which points at the network rather than at the server."""
    sock, url, _ = raw_server(lambda conn: None)
    try:
        with pytest.raises(EndpointError, match="the server closed the connection without an answer"):
            post(Endpoint(url=url, retries=0), "/chat/completions", {})
    finally:
        sock.close()


def test_an_error_answer_is_read_only_as_far_as_its_excerpt():
    """A failed call quotes at most 300 characters of the server's answer, from its first 4 KB, yet the whole body
    was read into memory first: a 300 MB error page cost about 600 MB, per worker and per retry. Only the first
    4 KB is read now, so the server cannot even send the rest."""
    size = 64 << 20

    def big_error(conn):
        conn.sendall(b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: %d\r\n\r\n" % size)
        sent = 0
        try:
            while sent < size:
                sent += conn.send(b"x" * min(1 << 20, size - sent))
        except OSError:  # the client hung up: it read what it needed
            pass
        return sent

    sock, url, done = raw_server(big_error)
    try:
        with pytest.raises(EndpointError, match="HTTP 500"):
            post(Endpoint(url=url, retries=0), "/chat/completions", {})
        deadline = time.time() + 10
        while not done and time.time() < deadline:
            time.sleep(0.05)
    finally:
        sock.close()
    assert done and done[0] < size


def test_an_answer_nested_too_deeply_to_read_is_the_servers_failed_call_not_a_traceback(tmp_path, canned, capsys):
    """Python's JSON parser raises RecursionError, not ValueError, past about a thousand levels of nesting, and a
    broken or malicious server may answer so. From /models that crashed `vieval run` (without --model) with a
    traceback; as the body of a 503 it escaped post() unretried, as though the call had failed on this machine. Each
    is now the server's failed call: the run stops in one line, a 503 is retried as any 503 is, and a 200 is an
    unusable reply. A model's answer to a time span nested that deep does not comply; checking it raised too, which
    failed the item here and crashed a NeMo Gym import (gymio checks with the same function)."""
    assert complies({"task": "temporal"}, "[" * 100_000, "vi") is False
    deep = b"[" * 100_000 + b"]" * 100_000
    bench = open_bench(tmp_path / "b", ["Câu một?"])
    srv, url = canned(lambda body, _: (503, deep))
    srv.listing = b'{"data": ' + deep + b"}"
    assert cli(["run", "--server", url, "--bench", str(bench.root), "--out", str(tmp_path / "run")]) == 2
    err = capsys.readouterr().err
    assert "nested too deeply" in err and "Traceback" not in err and not (tmp_path / "run").exists()
    with pytest.raises(EndpointError, match="HTTP 503"):
        post(Endpoint(url=url, retries=1, backoff=0.01), "/chat/completions", {})
    assert len(srv.bodies) == 2  # asked again, as a busy server is
    _, url = canned(lambda body, _: (200, b'{"choices": ' + deep + b"}"))
    run_benchmarks([bench], Endpoint(url=url, model="m"), tmp_path / "deep", lang="vi", max_errors=1, **QUIET)
    rec = read_predictions(tmp_path / "deep" / "predictions.jsonl")[("b", "b/0")]
    assert rec["error_kind"] == "response" and "nested too deeply" in rec["error"]


# --- secrets -------------------------------------------------------------------------------------------------------


def test_an_api_key_a_server_quotes_back_is_never_written_or_printed(tmp_path, canned, capsys, monkeypatch):
    """A server or proxy may quote the credentials it refused ("invalid credentials: Bearer sk-..."). The run kept
    its words: the API key landed in every failed record of predictions.jsonl, in run.json's reason, and on the
    terminal. The key is now redacted from whatever a server says, wherever the run keeps or prints it."""
    secret = "sk-edge-0123456789abcdef"
    bench = open_bench(tmp_path / "b", ["Câu một?", "Câu hai?", "Câu ba?"])

    def refuse(body, headers):
        return 401, {"error": {"message": f"invalid credentials: {headers.get('Authorization')}"}}

    _, url = canned(refuse)
    ep = Endpoint(url=url, model="m", api_key=secret, retries=0)
    res = run_benchmarks([bench], ep, tmp_path / "run", lang="vi", max_consecutive_failures=2, **QUIET)
    assert res.broke_off and "[redacted]" in res.reason
    monkeypatch.setenv("VIEVAL_API_KEY", secret)
    argv = run_argv(url, tmp_path / "cli", str(bench.root)) + ["--retries", "0", "--max-consecutive-failures", "2"]
    assert cli(argv) == 3
    said = capsys.readouterr()
    for out in ("run", "cli"):
        for name in ("run.json", "predictions.jsonl"):
            text = (tmp_path / out / name).read_text(encoding="utf-8")
            assert secret not in text and "invalid credentials: Bearer [redacted]" in text, (out, name)
    assert secret not in said.out + said.err and "[redacted]" in said.err


@pytest.mark.parametrize(
    "key,hidden", [("none", False), ("EMPTY", False), ("token", False), ("1234567", False), ("12345678", True)]
)
def test_a_placeholder_key_never_garbles_what_a_server_says(canned, key, hidden):
    """The API key is redacted from whatever a server says, wherever it stands. A placeholder key, which a local
    server ignores, was redacted as well: with "none", "none of the models match" became "[redacted] of the models
    match", and with "token", "max_tokens" became "max_[redacted]s". A key shorter than 8 characters is such a
    placeholder, not a secret, and the server's words are kept; from 8 characters on, a key is redacted."""
    said = f"{key} of the models match: model {key}; max_tokens is too large"
    _, url = canned(lambda body, _: (404, {"error": {"message": said}}))
    with pytest.raises(EndpointError) as caught:
        post(Endpoint(url=url, api_key=key, retries=0), "/chat/completions", {})
    message = str(caught.value)
    assert (said in message) is not hidden and (key in message) is not hidden, message
    assert ("[redacted] of the models match: model [redacted];" in message) is hidden, message


def test_an_endpoints_repr_never_shows_its_key():
    """Endpoint is a dataclass, and its repr (a traceback's locals, a debugger, a log line that formats it with %r)
    showed api_key in full. The key stays out of it; the rest of the repr is unchanged."""
    secret = "nvapi-edge-0123456789abcdef"
    shown = repr(Endpoint(url="http://127.0.0.1:8000/v1", model="m", api_key=secret))
    assert secret not in shown and "api_key" not in shown
    assert "url='http://127.0.0.1:8000/v1'" in shown and "model='m'" in shown
    assert Endpoint(url="u", api_key=secret) == Endpoint(url="u", api_key=secret) != Endpoint(url="u", api_key="x")


def test_an_answer_over_the_size_cap_is_a_failed_call_never_read_whole(canned, monkeypatch):
    """A 200 answer was read whole into memory whatever its size, by every worker at once: an endless or huge body
    took the machine's memory. Past MAX_ANSWER the read stops and the call fails as an answer that is not the API's
    ("response"), which another try would not mend: it is not asked again."""
    from vieval import run as run_module

    monkeypatch.setattr(run_module, "MAX_ANSWER", 1000)
    srv, url = canned(lambda body, _: (200, completion("x" * 5000)))
    with pytest.raises(EndpointError, match="over 1000 bytes") as caught:
        post(Endpoint(url=url, retries=3), "/chat/completions", {})
    assert caught.value.kind == "response" and len(srv.bodies) == 1
    monkeypatch.setattr(run_module, "MAX_ANSWER", 64 * 1024 * 1024)
    assert post(Endpoint(url=url, retries=0), "/chat/completions", {})["choices"][0]["message"]["content"] == "x" * 5000


def test_an_answer_that_trickles_in_is_cut_at_the_timeout_never_waited_on_for_good():
    """The socket's timeout bounds each read, not the answer: a server that sent its headers, then a byte now and
    then, held the worker for as long as it kept sending. An answer must arrive in full within --timeout of its
    start; past it the call fails as a read timeout does (asked once more), and the run goes on."""

    def trickle(conn):
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 100000\r\n\r\n{")
        try:
            for _ in range(400):
                time.sleep(0.02)
                conn.sendall(b" ")
        except OSError:  # the client hung up: what the cut is
            return "cut"
        return "sent in full"

    sock, url, done = raw_server(trickle)
    try:
        started = time.monotonic()
        with pytest.raises(EndpointError, match="did not arrive in full within 1 s") as caught:
            post(Endpoint(url=url, timeout=1.0, retries=0), "/chat/completions", {})
        assert time.monotonic() - started < 4 and caught.value.read_timeout
    finally:
        sock.close()


@pytest.mark.parametrize("inside", ["", "runs/first"], ids=["the folder itself", "a folder inside it"])
def test_a_run_folder_in_a_benchmark_folder_is_refused_before_anything_is_asked(tmp_path, canned, capsys, inside):
    """`vieval run --bench B --out B` wrote run.json, predictions.jsonl and metrics.json among the benchmark's own
    files, and `pack --bench B` carried them along. A run folder that is a benchmark's folder, or lies in one, is
    refused (one line, exit 2) before anything is asked, and nothing is written in the benchmark."""
    from vieval.run import RunStopped

    bench = open_bench(tmp_path / "b", ["Câu một?"])
    srv, url = canned(lambda body, _: (200, completion("x")))
    out = bench.root / inside if inside else bench.root
    before = sorted(str(p) for p in bench.root.rglob("*"))
    with pytest.raises(RunStopped, match="inside the benchmark folder"):
        run_benchmarks([bench], Endpoint(url=url, model="m"), out, lang="vi", **QUIET)
    assert cli(run_argv(url, out, str(bench.root))) == 2
    err = capsys.readouterr().err
    assert "inside the benchmark folder" in err and "Traceback" not in err
    assert srv.bodies == [] and sorted(str(p) for p in bench.root.rglob("*")) == before


# --- the plan: each answer is kept by (benchmark, id) ------------------------------------------------------------


def run_argv(url, out, *benches):
    return ["run", "--server", url, "--model", "m", "--out", str(out), *[a for b in benches for a in ("--bench", b)]]


def test_one_benchmark_named_twice_is_asked_once(tmp_path, canned):
    """`vieval run --bench b --bench b` asked every item twice, wrote two run.json entries for one benchmark, and
    `score` scored it twice: counts and totals doubled. The web page asks each benchmark once; so does the run."""
    bench = open_bench(tmp_path / "b", ["Câu một?", "Câu hai?"])
    srv, url = canned(lambda body, _: (200, completion("x")))
    assert cli(run_argv(url, tmp_path / "run", str(bench.root), str(bench.root))) == 0
    meta = json.loads((tmp_path / "run" / "run.json").read_text(encoding="utf-8"))
    assert len(srv.bodies) == 2 and len(meta["benchmarks"]) == 1 and meta["counts"]["items"] == 2
    metrics = json.loads((tmp_path / "run" / "metrics.json").read_text(encoding="utf-8"))
    assert len(metrics["benchmarks"]) == 1 and metrics["items"] == 2


def test_two_benchmarks_with_one_name_are_refused_before_anything_is_asked(tmp_path, canned, capsys):
    """Two folders whose cards share a name (a copy, edited) share every answer key, so their answers would mix:
    the web page refuses them, but `vieval run` asked both and counted one benchmark twice. It now refuses in one
    line, before anything is asked, and leaves no folder behind: run_benchmarks itself (a script's call) and,
    before it, the command line, which names the --bench it refuses."""
    from vieval.run import RunStopped

    bench = open_bench(tmp_path / "b", ["Câu một?"])
    other = open_bench(tmp_path / "copy" / "b", ["Câu khác?"])
    srv, url = canned(lambda body, _: (200, completion("x")))
    with pytest.raises(RunStopped, match="two benchmarks are named b"):
        run_benchmarks([bench, other], Endpoint(url=url, model="m"), tmp_path / "run", lang="vi", **QUIET)
    assert cli(run_argv(url, tmp_path / "cli", str(bench.root), str(other.root))) == 2
    err = capsys.readouterr().err
    assert "two benchmarks named 'b'" in err and "Traceback" not in err
    assert srv.bodies == [] and not (tmp_path / "run").exists() and not (tmp_path / "cli").exists()


@pytest.mark.parametrize(
    "items,limit,words",
    [
        ([{"id": "b/0", "question": "Màu gì?"}, {"id": "b/0", "question": "Bao nhiêu?"}], None, "the id 'b/0'"),
        ([{"id": "b/0", "question": "Màu gì?"}, {"question": "Bao nhiêu?"}], None, "has no id"),
        ([{"id": "b/0", "question": "Màu gì?"}, {"question": "Bao nhiêu?"}], "1", "has no id"),  # --limit sorts by id
    ],
)  # `vieval check` lists a shared id (not yet an item without one), so only that refusal points at it
def test_items_that_share_an_id_or_have_none_are_refused_before_anything_is_asked(
    tmp_path, canned, capsys, items, limit, words
):
    """Answers are kept by (benchmark, id). Two items with one id were both asked, and the latest answer was
    scored for both (half right when both were answered right); an item without an id stopped the run with a
    KeyError traceback. `vieval check` lists such items; the run now refuses them in one line, before anything is
    asked, and leaves no folder behind."""
    rows = [{"task": "short", "answers": ["x"], **it} for it in items]
    bench = write_benchmark(tmp_path / "b", {"name": "b", "lang": "vi"}, {"test": rows})
    srv, url = canned(lambda body, _: (200, completion("x")))
    argv = run_argv(url, tmp_path / "run", str(bench.root)) + (["--limit", limit] if limit else [])
    assert cli(argv) == 2
    err = capsys.readouterr().err
    assert words in err and ("vieval check" in err) is ("the id" in words) and "Traceback" not in err
    assert srv.bodies == [] and not (tmp_path / "run").exists()


@pytest.mark.parametrize("field,limit", [("id", None), ("id", "1"), ("task", None), ("name", None)])
def test_an_id_task_or_name_that_utf8_cannot_carry_is_refused_not_a_crash(tmp_path, canned, capsys, field, limit):
    """JSON may carry half of a UTF-16 surrogate pair; UTF-8 cannot. An item whose id or task held one crashed the
    run with a traceback as its record was written: run.json said "interrupted: run the same command again to
    resume", and every resume crashed the same way. With --limit, hashing such an id crashed it before; a card whose
    name held one crashed it as run.json was written. Such a benchmark is now refused in one line, before anything
    is asked, and no folder is left behind."""
    half = chr(0xD83D)
    row = {"id": "b/0", "task": "short", "question": "Câu một?", "answers": ["x"]}
    second = {**row, "id": "b/1"}
    if field in row:
        row[field] += half
    bench = write_benchmark(tmp_path / "b", {"name": "b", "lang": "vi"}, {"test": []})
    bench.split_file("test").write_text(json.dumps(row) + "\n" + json.dumps(second) + "\n", encoding="utf-8")
    if field == "name":
        card = json.loads((bench.root / "benchmark.json").read_text(encoding="utf-8"))
        (bench.root / "benchmark.json").write_text(json.dumps({**card, "name": "b" + half}), encoding="utf-8")
    srv, url = canned(lambda body, _: (200, completion("x")))
    argv = run_argv(url, tmp_path / "run", str(bench.root)) + (["--limit", limit] if limit else [])
    assert cli(argv) == 2
    err = capsys.readouterr().err
    assert "UTF-8 cannot carry" in err and "Traceback" not in err
    assert srv.bodies == [] and not (tmp_path / "run").exists()


@pytest.mark.parametrize(
    "media",
    [
        {"image": 5},
        {"image": True},
        {"image": {"bytes": None, "path": "media/a.png"}},  # a dataset's image feature, written as it is
        {"image": ["media/a.png", None]},
        {"video": ["media/a.mp4"]},
    ],
)
def test_an_item_whose_media_field_is_not_a_path_is_refused_before_anything_is_asked(tmp_path, canned, capsys, media):
    """An image is a path or a list of paths, and a video a path. An item with a number there crashed the run with
    a traceback after run.json was written as "running", so the folder looked busy for good; a dict was read as the
    paths of its keys ("media not found: bytes"). Such an item is now refused in one line, before anything is asked."""
    bench = write_benchmark(
        tmp_path / "b",
        {"name": "b", "lang": "vi"},
        {"test": [{"id": "b/0", "task": "short", "question": "Câu một?", "answers": ["x"], **media}]},
    )
    srv, url = canned(lambda body, _: (200, completion("x")))
    argv = run_argv(url, tmp_path / "run", str(bench.root)) + ["--image-mode", "file", "--video-mode", "file"]
    assert cli(argv) == 2
    err = capsys.readouterr().err
    assert "b/0" in err and "a path" in err and "Traceback" not in err
    assert srv.bodies == [] and not (tmp_path / "run").exists()


def test_a_media_base_url_with_a_query_keeps_it_after_each_items_path(tmp_path):
    """--media-base-url may carry a query: a static server's or a storage container's shared token
    ("https://store/media?sig=..."). The item's path was appended after the query ("...?sig=abc/media/a.png": the
    token swallowed the path), so every media URL was broken. The path now joins the base's own path, and the query
    follows it; a base without one is unchanged, and the simulated model still tells shared questions apart."""
    media = tmp_path / "b" / "media" / "sub dir"
    media.mkdir(parents=True)
    (media / "a b.png").write_bytes(b"picture")
    bench = write_benchmark(tmp_path / "b", {"name": "b"}, {"test": [{"id": "b/0", "question": "q", "answers": ["x"]}]})

    def url(base):
        return media_part(bench.media_path("media/sub dir/a b.png"), "image", "http", base, "media/sub dir/a b.png")[
            "image_url"
        ]["url"]

    assert (
        url("https://store.example/c?sv=1&sig=a%2Fb")
        == "https://store.example/c/media/sub%20dir/a%20b.png?sv=1&sig=a%2Fb"
    )
    assert url("http://h:8080/files/") == "http://h:8080/files/media/sub%20dir/a%20b.png"  # as before
    assert url("http://h:8080") == "http://h:8080/media/sub%20dir/a%20b.png"

    class Signed(BaseHTTPRequestHandler):  # a file server that serves only to holders of its token
        def log_message(self, *a):
            pass

        def do_GET(self):
            path, _, query = self.path.partition("?")
            target = tmp_path / "b" / unquote(path).removeprefix("/c/")
            ok = query == "sig=t0k" and target.is_file()
            self.send_response(200 if ok else 403)
            self.end_headers()
            self.wfile.write(target.read_bytes() if ok else b"")

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Signed)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        fetched = urllib.request.urlopen(url(f"http://127.0.0.1:{srv.server_address[1]}/c?sig=t0k"), timeout=5).read()
    finally:
        srv.shutdown()
        srv.server_close()
    assert fetched == b"picture"
    clips = [
        {"id": f"v/{i}", "task": "open", "question": "Tả?", "video": f"media/{i}.mp4", "answers": [f"x{i}"]}
        for i in (1, 2)
    ]
    shared = write_benchmark(tmp_path / "v", {"name": "v", "lang": "vi"}, {"test": clips})
    ep = Endpoint(url="http://127.0.0.1:1/v1", video_mode="http", media_base_url="https://store.example/c?sig=t0k")
    found = [(shared, it) for it in shared.items()]
    for it in shared.items():
        assert SimModel._pick(found, build_request(shared, it, ep, "m"))[1]["id"] == it["id"]


def test_an_absolute_media_path_goes_over_http_as_its_path_from_the_media_root(tmp_path):
    """An item may name its image by an absolute path inside the media folder: media_path allows it, and file and
    base64 modes send it. In http mode the whole path was appended to --media-base-url ("http://h:8080//private/var/
    .../b/media/1%20x.png"): a URL no static server serves, which also told the model server how this machine's
    folders are laid out. It is now the path from the media root, as a relative path is, and the simulated model
    reads it back, in http and in file mode, to tell apart the items that share a question."""
    media = tmp_path / "b" / "media"
    media.mkdir(parents=True)
    items = []
    for n in (1, 2):
        (media / f"{n} x.png").write_bytes(b"picture %d" % n)
        items.append({"id": f"b/{n}", "task": "open", "question": "Tả?", "image": str(media / f"{n} x.png")})
    bench = write_benchmark(
        tmp_path / "b", {"name": "b", "lang": "vi"}, {"test": [{**it, "answers": ["x"]} for it in items]}
    )

    class Files(SimpleHTTPRequestHandler):  # a static file server on the benchmark's folder
        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Files, directory=str(tmp_path / "b")))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}/"
    try:
        for n, it in enumerate(bench.items(), 1):
            body = build_request(
                bench, it, Endpoint(url="http://127.0.0.1:1/v1", image_mode="http", media_base_url=base), "m"
            )
            url = body["messages"][-1]["content"][0]["image_url"]["url"]
            assert url == f"{base}media/{n}%20x.png"
            assert urllib.request.urlopen(url, timeout=5).read() == b"picture %d" % n
    finally:
        srv.shutdown()
        srv.server_close()
    found = [(bench, it) for it in bench.items()]
    for mode in ("http", "file"):
        ep = Endpoint(url="http://127.0.0.1:1/v1", image_mode=mode, media_base_url="http://h:8080/files?sig=t0k")
        for it in bench.items():
            assert SimModel._pick(found, build_request(bench, it, ep, "m"))[1]["id"] == it["id"], (mode, it["id"])


@pytest.mark.parametrize("kind", ["image", "video"])
def test_http_media_without_a_base_url_are_refused_before_anything_is_asked(tmp_path, canned, capsys, kind):
    """--image-mode http (or --video-mode http) needs --media-base-url, the address the server fetches media from.
    Without it no request could be built, yet each item was recorded as a failed call (an "unusable reply" on the
    page) and the run ended incomplete (exit 3), advising to run it again, which could only fail the same way. It
    is now refused at once (exit 2), before anything is asked; a set without such media still runs."""
    item = {
        "id": "b/0",
        "task": "short",
        "question": "Câu một?",
        kind: f"media/a.{'png' if kind == 'image' else 'mp4'}",
    }
    bench = write_benchmark(tmp_path / "b", {"name": "b", "lang": "vi"}, {"test": [{**item, "answers": ["x"]}]})
    text_only = open_bench(tmp_path / "t", ["Câu hai?"], name="t")
    srv, url = canned(lambda body, _: (200, completion("x")))
    assert cli(run_argv(url, tmp_path / "run", str(bench.root)) + [f"--{kind}-mode", "http"]) == 2
    err = capsys.readouterr().err
    assert f"--{kind}-mode http" in err and "--media-base-url" in err and "Traceback" not in err
    assert srv.bodies == [] and not (tmp_path / "run").exists()
    assert cli(run_argv(url, tmp_path / "text", str(text_only.root)) + [f"--{kind}-mode", "http"]) == 0


@pytest.mark.parametrize("limit", [0, -3])
def test_a_limit_below_one_is_refused_not_read_as_every_item(tmp_path, canned, capsys, limit):
    """`--limit N` asks a fixed subset of N items. 0 was read as no limit at all (every item asked: a full run,
    hours on a GPU server, where none was asked for), and -3 as "all but 3". The web page refuses a limit below 1;
    run_benchmarks now refuses it too, in one line, before anything is asked, and leaves no folder behind, and the
    command line refuses it as an argument (exit 2)."""
    from vieval.run import RunStopped

    bench = open_bench(tmp_path / "b", [f"Câu {i}?" for i in range(5)])
    srv, url = canned(lambda body, _: (200, completion("x")))
    with pytest.raises(RunStopped, match="--limit takes 1 or more items"):
        run_benchmarks([bench], Endpoint(url=url, model="m"), tmp_path / "run", lang="vi", limit=limit, **QUIET)
    with pytest.raises(SystemExit) as stop:
        cli(run_argv(url, tmp_path / "cli", str(bench.root)) + ["--limit", str(limit)])
    err = capsys.readouterr().err
    assert stop.value.code == 2 and "--limit" in err and "Traceback" not in err
    assert srv.bodies == [] and not (tmp_path / "run").exists() and not (tmp_path / "cli").exists()


# --- run.json says what happened ------------------------------------------------------------------------------------


def test_a_run_stopped_because_structured_outputs_are_ignored_is_never_recorded_complete(tmp_path, canned, capsys):
    """A run stops at once when the server ignores structured outputs. When the answer that stopped it was the last
    one the run needed (its one closed item came last), run.json said "complete", `finished` set and no reason: the
    command had just said "stopped" (exit 2), while `score`, the report and the web page took it for finished. It
    is now incomplete, and says why."""
    items = [{"id": f"b/{i}", "task": "open", "question": f"Câu {i}?", "answers": ["x"]} for i in range(3)]
    items.append(
        {"id": "b/3", "task": "choice", "question": "Chọn?", "choices": {"A": "a", "B": "b"}, "answers": ["A"]}
    )
    bench = write_benchmark(tmp_path / "b", {"name": "b", "lang": "vi"}, {"test": items})
    _, url = canned(lambda body, _: (200, completion("Đáp án: A" if body.get("structured_outputs") else "một câu")))
    assert cli(run_argv(url, tmp_path / "run", str(bench.root)) + ["--workers", "1", "--no-score"]) == 2
    assert "structured outputs were not applied" in capsys.readouterr().err
    meta = json.loads((tmp_path / "run" / "run.json").read_text(encoding="utf-8"))
    assert meta["status"] == "incomplete" and "finished" not in meta
    assert "structured outputs were not applied" in meta["reason"]


@pytest.mark.parametrize(
    "text", ["", "{not json", "[1, 2]", '"run"', '{"model": "m", "lang": "vi", "benchmarks": [1]}']
)
def test_a_folder_whose_run_json_is_damaged_is_refused_in_one_line_and_left_as_it_is(tmp_path, canned, capsys, text):
    """Resuming into a folder whose run.json is not a run's (empty, cut, another tool's, a hand edit gone wrong)
    crashed with a traceback (JSONDecodeError, AttributeError, TypeError), where a folder a run cannot resume is
    refused in one line (exit 2), as the web page refuses it. It is refused before anything is asked, and the file
    is left as it was, to look at."""
    bench = open_bench(tmp_path / "b", ["Câu một?"])
    out = tmp_path / "run"
    out.mkdir()
    (out / "run.json").write_text(text, encoding="utf-8")
    srv, url = canned(lambda body, _: (200, completion("x")))
    assert cli(run_argv(url, out, str(bench.root))) == 2
    err = capsys.readouterr().err
    assert "run.json" in err and "Traceback" not in err and len(err.strip().splitlines()) == 1
    assert srv.bodies == [] and (out / "run.json").read_text(encoding="utf-8") == text


def test_an_answer_without_choices_is_quoted_even_when_its_message_holds_half_a_surrogate_pair(tmp_path, canned):
    """Quoting a 200 answer that holds no choices re-encoded the server's JSON as strict UTF-8: half a surrogate
    pair in its message recorded "UnicodeEncodeError" instead of what the server said."""
    bench = open_bench(tmp_path / "b", ["Câu một?"])
    _, url = canned(lambda body, _: (200, b'{"error": {"message": "l\\u1ed7i \\ud800 qu\\u00e1 t\\u1ea3i"}}'))
    run_benchmarks([bench], Endpoint(url=url, model="m"), tmp_path / "run", lang="vi", max_errors="1", **QUIET)
    error = read_predictions(tmp_path / "run" / "predictions.jsonl")[("b", "b/0")]["error"]
    assert "no choices" in error and "lỗi" in error and "quá tải" in error and "UnicodeEncodeError" not in error


def test_a_predictions_file_holding_a_raw_line_separator_inside_a_record_is_read_whole(tmp_path):
    """A run folder written before the fix holds such a record raw: it is still one record, not two fragments."""
    line = json.dumps(
        {"id": "b/0", "benchmark": "b", "prediction": "a\u2028b\u2029c\x85d", "error": None}, ensure_ascii=False
    )
    assert "\u2028" in line
    path = tmp_path / "predictions.jsonl"
    path.write_text(line + "\n", encoding="utf-8")
    assert read_predictions(path)[("b", "b/0")]["prediction"] == "a\u2028b\u2029c\x85d"


def test_the_runners_sources_hold_no_raw_line_or_paragraph_separator():
    """U+2028, U+2029 and U+0085 are invisible in most editors and in `git diff`, which shows them as blanks or line
    breaks, so an edit could change or drop one unseen. The runner's code and these tests write them as escapes."""
    root = Path(__file__).resolve().parent.parent
    for rel in ("vieval/run.py", "vieval/sim.py", "tests/test_edge_runner.py"):
        assert not {"\u2028", "\u2029", "\x85"} & set((root / rel).read_text(encoding="utf-8")), rel
