"""Run a model on benchmarks through any OpenAI-compatible endpoint. Standard library only.

vLLM, SGLang, TensorRT-LLM's ``trtllm-serve``, NIM and NVIDIA's hosted API all speak the same
``/v1/chat/completions``. Each item is one request: its images (or video) and the prompt in the
run's language. Closed answers use structured outputs where the server has them, so a choice is a
letter and a yes/no is "Có" or "Không" by construction. Answers land in ``predictions.jsonl`` as
they come back; a stopped run resumes where it stopped.

Media travel three ways (``image_mode`` and ``video_mode``): ``base64`` (a data: URL in the body),
``file`` (a file:// URL the server reads itself: vLLM needs ``--allowed-local-media-path`` above the
files) and ``http`` (``media_base_url`` + the item's path, from any static file server). A video is
one ``video_url`` part; the server samples its frames (vLLM: ``--media-io-kwargs``).
"""

from __future__ import annotations

import base64
import hashlib
import http.client
import ipaddress
import json
import math
import mimetypes
import os
import queue
import random
import re
import socket
import ssl
import struct
import threading
import time
import unicodedata
import urllib.error
import urllib.request
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from http import HTTPStatus
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

from . import __version__
from .data import CARD, TASKS, YES_NO, Benchmark, sha256
from .fsio import FORMAT, FormatError, atomic_write_json, read_json, run_lock
from .logs import REDACTED, redact_url

TEMPORAL_SCHEMA = {
    "type": "object",
    "properties": {
        "start": {"type": "string", "pattern": r"^\d{2}:\d{2}(\.\d{1,2})?$"},
        "end": {"type": "string", "pattern": r"^\d{2}:\d{2}(\.\d{1,2})?$"},
    },
    "required": ["start", "end"],
    "additionalProperties": False,
}
CHECK_FIRST = 5  # the first constrained answers that must comply, or the run stops
SO_STYLES = ("structured", "guided", "trtedge", "none")
DEFAULT_SO_STYLE = "structured"  # vLLM's structured_outputs: what a run asks on closed items unless told otherwise


def resolve_so_style(requested: str | None = None) -> str:
    """The structured-output style a run uses on closed items (choice, yes/no, time spans): the one asked
    for, else the default, ``structured``. No benchmark card changes it: a card's advice, such as VMMU's to
    run with ``--so-style none`` for its official free-text reading, is prose for the operator. ``vieval run``,
    ``doctor``, the web page's New run and the NeMo Gym export (vieval.gymio) all resolve it here, so a Gym
    row asks by default what a default ``vieval run`` asks."""
    style = DEFAULT_SO_STYLE if requested is None else requested
    if style not in SO_STYLES:
        raise ValueError(f"so_style must be one of {', '.join(SO_STYLES)}, not {style!r}")
    return style


MB = 1 << 20
# The largest media file sent as base64 (--max-base64-mb): its bytes sit in memory several times over
# (the file, the base64 text, the JSON body, its UTF-8), per worker. Larger ones go as a file or over http.
MAX_BASE64 = 32 * MB
MAX_ANSWER = 64 * MB  # the most of one answer a call reads: a completion, logprobs and all, is a few MB


@dataclass
class Endpoint:
    url: str  # ends in /v1
    model: str | None = None  # None: the server's first model
    api_key: str | None = field(default=None, repr=False)  # a traceback or a log line may show the repr
    timeout: float = 180.0
    retries: int = 3  # attempts after the first, on a busy or unreachable server
    backoff: float = 1.0  # seconds before the first retry; doubled each time, jittered
    so_style: str = DEFAULT_SO_STYLE  # structured (vLLM) | guided (vLLM < 0.12) | trtedge | none
    thinking: bool | None = None  # None: send nothing; False/True: chat_template_kwargs
    thinking_budget: int = 2048
    image_mode: str = "base64"  # base64 | file (server reads the path) | http
    media_base_url: str | None = None  # for image_mode/video_mode "http"
    video_mode: str = "file"
    temperature: float = 0.0
    system: str | None = None
    extra: dict = field(default_factory=dict)  # merged into every request body
    # Where calls may go and what comes back. The command line reaches any address its operator
    # gives; the web page reaches a registered endpoint ("public": never a link-local or metadata
    # address) or this machine ("loopback"), and keeps only the status of a failed call.
    guard: str = "none"  # none | public | loopback
    echo_errors: bool = True  # a failed call's message quotes the server's answer
    key_origin: str | None = None  # the key goes to this scheme://host:port only (default: url's)
    max_base64: int = MAX_BASE64  # bytes: a larger media file is refused in base64 mode

    def headers(self, url: str | None = None) -> dict:
        """The request headers; the key only when ``url`` is on the key's own origin."""
        h = {"Content-Type": "application/json"}
        if self.api_key and origin(url or self.url) == (self.key_origin or origin(self.url)):
            h["Authorization"] = f"Bearer {self.api_key}"
        return h


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


# --- HTTP ---------------------------------------------------------------------------------------
#
# Every call to a model server, from the command line or the page, refuses redirects: a server that
# answers 3xx gets an error, and the key never travels to the address it names. The page's calls
# also check every address a name resolves to, at the moment they connect.


class EndpointError(RuntimeError):
    """A call to the model server failed. ``status`` is the HTTP status (None when no answer came);
    ``kind`` is "transport" (the endpoint: unreachable, timed out, busy, a redirect, refused
    credentials), "request" (this request: 400, 413, 422...), "response" (an answer that is not the
    API's) or "refused" (an address the page may not reach). ``retry_after`` is the wait the server
    asked for; ``read_timeout`` says the request went out and no answer came in time."""

    def __init__(
        self,
        message: str,
        status: int | None = None,
        kind: str = "transport",
        retry_after: float | None = None,
        read_timeout: bool = False,
    ):
        super().__init__(message)
        self.status, self.kind, self.retry_after, self.read_timeout = status, kind, retry_after, read_timeout


class Stopped(Exception):
    """A call given up because the run is stopping (Ctrl-C, the page's Stop button, too many failures)."""


MAX_WAIT = 120.0  # the longest single wait before a retry, whatever a server asks


def retry_after(value) -> float | None:
    """A Retry-After header in seconds: delay-seconds ("120") or an HTTP date; None when absent or unreadable."""
    if not value:
        return None
    text = str(value).strip()
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError):
        return None
    if when is None:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())


def backoff(attempt: int, asked: float | None, base: float, rng=random) -> float:
    """Seconds to wait before retry ``attempt`` (0 first): the server's Retry-After plus up to a second
    of jitter, else ``base * 2**attempt`` jittered down to half, so workers do not retry in step."""
    if asked is not None:
        return min(MAX_WAIT, asked) + rng.uniform(0, 1.0)
    return min(MAX_WAIT, base * 2**attempt) * rng.uniform(0.5, 1.0)


REQUEST_ERRORS = (400, 413, 415, 422)  # the request's own fault: another item may well pass
RETRY_STATUS = (429, 500, 502, 503, 504)
# Never reached from the page: link-local addresses (cloud metadata services live there) and AWS's
# IPv6 metadata address.
BLOCKED_NETS = tuple(ipaddress.ip_network(n) for n in ("169.254.0.0/16", "fe80::/10", "fd00:ec2::254/128"))


def origin(url: str) -> str:
    """scheme://host:port, the default port spelled out: what a key is bound to."""
    parts = urlsplit(url)
    scheme = (parts.scheme or "").lower()
    try:
        port = parts.port or {"http": 80, "https": 443}.get(scheme)
    except ValueError:
        port = None
    host = (parts.hostname or "").lower()
    return f"{scheme}://[{host}]:{port}" if ":" in host else f"{scheme}://{host}:{port}"


def refusal(address: str, guard: str) -> str | None:
    """Why the page may not connect to this IP address, or None."""
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return f"{address} is not an IP address"
    if ip.version == 6 and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    if any(ip in net for net in BLOCKED_NETS):
        return "a link-local or metadata address, which the web page never reaches"
    if guard == "loopback" and not ip.is_loopback:
        return "not this machine: an address typed on the page must be a loopback one"
    return None


# What http.client passes when the caller gave no timeout (a private sentinel of the socket module).
_NO_TIMEOUT: object = socket._GLOBAL_DEFAULT_TIMEOUT  # type: ignore[attr-defined]


def _guarded_create_connection(guard: str):
    """socket.create_connection that resolves the name itself, refuses the whole name when any of
    its addresses is refused, and connects to the addresses it checked (no second lookup)."""

    def create(address, timeout=_NO_TIMEOUT, source_address=None, **_options):
        host, port = address[0], address[1]
        infos = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
        for info in infos:
            ip = str(info[4][0])
            why = refusal(ip, guard)
            if why:
                raise EndpointError(f"{host} resolves to {ip}: {why}", kind="refused")
        last: OSError | None = None
        for family, kind, proto, _canonical, sockaddr in infos:
            sock = socket.socket(family, kind, proto)
            try:
                if timeout is not _NO_TIMEOUT:
                    sock.settimeout(timeout)
                if source_address:
                    sock.bind(source_address)
                sock.connect(sockaddr)
                return sock
            except OSError as e:
                sock.close()
                last = e
        raise last or OSError(f"no address for {host}")

    return create


def _guarded(base, guard: str):
    class Connection(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._create_connection = _guarded_create_connection(guard)

    return Connection


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # the 3xx comes back as an HTTPError: never followed


def _opener(guard: str) -> urllib.request.OpenerDirector:
    handlers: list = [_NoRedirect]
    if guard != "none":
        plain, tls = _guarded(http.client.HTTPConnection, guard), _guarded(http.client.HTTPSConnection, guard)
        context = ssl.create_default_context()

        class Http(urllib.request.HTTPHandler):
            def http_open(self, req):
                return self.do_open(plain, req)

        class Https(urllib.request.HTTPSHandler):
            def https_open(self, req):
                return self.do_open(tls, req, context=context)

        # Never through an environment proxy: a proxy resolves the target itself, past the address
        # check above, and an http proxy would read a registered key in clear.
        handlers += [Http, Https(context=context), urllib.request.ProxyHandler({})]
    return urllib.request.build_opener(*handlers)


_OPENERS = {g: _opener(g) for g in ("none", "public", "loopback")}


EXCERPT = 4096  # the bytes of a server's answer that a failed call's message is taken from
SHORTEST_KEY = 8  # a key shorter than this is a placeholder ("none", "EMPTY") that a local server ignores


def _excerpt(raw: bytes, secret: str | None = None) -> str:
    """A server's error answer in one short line: the API's own message when it has one. ``secret``, the API key,
    never in it: a server or a proxy may quote back the credentials it refused. A key shorter than SHORTEST_KEY is a
    placeholder, not a secret, and is left in: redacting it would garble the server's words ("none of the models
    match" with the key "none", "max_tokens" with "token")."""
    text = raw[:EXCERPT].decode("utf-8", "replace")
    try:
        obj = json.loads(text)
    except (ValueError, RecursionError):  # RecursionError: nested deeper than Python's parser goes
        obj = None
    if isinstance(obj, dict):
        err = obj.get("error")
        msg = obj.get("message") or obj.get("detail") or (err.get("message") if isinstance(err, dict) else err)
        if isinstance(msg, str) and msg.strip():
            text = msg
    text = " ".join("".join(c if c.isprintable() else " " for c in text).split())
    if secret and len(secret) >= SHORTEST_KEY:
        text = text.replace(secret, REDACTED)
    return text[:300]


def _http_error(e: urllib.error.HTTPError, ep: Endpoint) -> EndpointError:
    try:
        phrase = HTTPStatus(e.code).phrase
    except ValueError:
        phrase = ""
    msg = f"HTTP {e.code} {phrase}".rstrip()
    if 300 <= e.code < 400:
        msg += ": the server answered with a redirect, which vieval never follows; give the address it redirects to"
    elif ep.echo_errors:
        try:
            detail = _excerpt(e.read(EXCERPT), ep.api_key)  # never the whole body: an error page may be any size
        except (OSError, http.client.HTTPException):
            detail = ""
        if detail:
            msg += f": {detail}"
    kind = "request" if e.code in REQUEST_ERRORS else "transport"
    return EndpointError(msg, status=e.code, kind=kind, retry_after=retry_after(e.headers.get("Retry-After")))


def _no_answer(e: BaseException, ep: Endpoint) -> str:
    reason = e.reason if isinstance(e, urllib.error.URLError) else e
    if isinstance(reason, (TimeoutError, socket.timeout)):
        return f"no answer within {ep.timeout:g} s"
    if isinstance(reason, ConnectionRefusedError):
        return "connection refused"
    if isinstance(reason, http.client.RemoteDisconnected):  # a ConnectionResetError too: asked about first
        return "the server closed the connection without an answer"
    if isinstance(reason, ConnectionResetError):
        return "the connection was reset"
    if isinstance(reason, socket.gaierror):
        return "the server's name does not resolve"
    if isinstance(reason, ssl.SSLError):
        return f"TLS error ({getattr(reason, 'reason', None) or type(reason).__name__})"
    return f"no answer ({type(reason).__name__})"


def _open(ep: Endpoint, url: str, data: bytes | None, timeout: float) -> bytes:
    """One request, no retry. Raises EndpointError. Only http and https: urllib would open file:,
    ftp: and data: URLs as readily."""
    if urlsplit(url).scheme.lower() not in ("http", "https"):
        raise EndpointError(f"{url[:80]!r} is not an http:// or https:// address", kind="request")
    req = urllib.request.Request(url, data=data, headers=ep.headers(url))  # noqa: S310 - the scheme is checked above
    try:
        with _OPENERS.get(ep.guard, _OPENERS["public"]).open(req, timeout=timeout) as r:
            return _read_answer(r, timeout)
    except urllib.error.HTTPError as e:
        raise _http_error(e, ep) from None
    except EndpointError:
        raise
    except TimeoutError as e:  # sent, and no answer in time (a connect timeout is a URLError)
        raise EndpointError(_no_answer(e, ep), read_timeout=True) from None
    except (urllib.error.URLError, OSError, http.client.HTTPException) as e:
        raise EndpointError(_no_answer(e, ep)) from None


def _read_answer(r, timeout: float) -> bytes:
    """An answer's body, read as it arrives: at most MAX_ANSWER bytes, and in full within ``timeout`` seconds of
    its start. The socket's timeout bounds each read, not the whole: a server that sends a byte now and then, or
    an endless body, held a worker for good and its memory with it. Over the size, the call failed with the
    server's answer ("response"); past the time, as a read timeout (retried once)."""
    read = getattr(r, "read1", r.read)  # read1: what has arrived, without waiting for a full chunk
    started = time.monotonic()
    chunks: list[bytes] = []
    size = 0
    while True:
        chunk = read(1 << 16)
        if not chunk:
            return b"".join(chunks)
        size += len(chunk)
        if size > MAX_ANSWER:
            cap = f"{MAX_ANSWER // MB} MB" if MAX_ANSWER >= MB else f"{MAX_ANSWER} bytes"
            raise EndpointError(f"the answer is over {cap}, more than any reply needs", kind="response")
        if time.monotonic() - started > timeout:
            raise EndpointError(f"the answer did not arrive in full within {timeout:g} s", read_timeout=True)
        chunks.append(chunk)


def _json(raw: bytes) -> dict:
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise EndpointError("the answer is not JSON", kind="response") from None
    except RecursionError:  # past about a thousand levels: no API's answer, and Python's parser goes no deeper
        raise EndpointError("the answer is JSON nested too deeply to read", kind="response") from None
    if not isinstance(obj, dict):
        raise EndpointError("the answer is not a JSON object", kind="response")
    return obj


def post(
    ep: Endpoint,
    path: str,
    body: dict,
    retries: int | None = None,
    stop: threading.Event | None = None,
    retry_http: bool = True,
) -> dict:
    """POST JSON, retrying a busy (429, 5xx) or unreachable server up to ``retries`` times after a
    jittered wait, the server's Retry-After when it gives one. A request sent and left unanswered
    (a read timeout) is retried once only: the server may still be working on it. ``stop`` ends the
    waits and the retries at once (raises Stopped). ``retry_http`` False raises an HTTP error status at
    once: a request whose media this machine lacks, which another try would not mend."""
    retries = ep.retries if retries is None else retries
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    url = ep.url.rstrip("/") + path
    attempt = timeouts = 0
    while True:
        if stop is not None and stop.is_set():
            raise Stopped(url)
        try:
            return _json(_open(ep, url, data, ep.timeout))
        except EndpointError as e:
            timeouts += e.read_timeout
            again = (
                attempt < retries
                and timeouts <= 1
                and ((retry_http and e.status in RETRY_STATUS) or (e.status is None and e.kind == "transport"))
            )
            if not again:
                raise
            wait = backoff(attempt, e.retry_after, ep.backoff)
            if stop is None:
                time.sleep(wait)
            elif stop.wait(wait):
                raise Stopped(url) from None
            attempt += 1


def _first_model(ep: Endpoint) -> str:
    """The server's first model, asked before anything else: a server that does not answer, or lists
    none, stops the run before it asks a question (RunStopped)."""
    try:
        names = models(ep)
    except EndpointError as e:
        raise RunStopped(
            f"{redact_url(ep.url)}/models did not answer ({e}), so the model is unknown and nothing was asked: "
            f"check the address (--server), or name the model (--model)"
        ) from None
    if not names:
        raise RunStopped(f"{redact_url(ep.url)}/models lists no model, so nothing was asked: name one with --model")
    return names[0]


def models(ep: Endpoint) -> list[str]:
    """The ids the server's /models lists (strings only, at most 500)."""
    data = _json(_open(ep, ep.url.rstrip("/") + "/models", None, min(ep.timeout, 30))).get("data")
    ids = [m.get("id") for m in data if isinstance(m, dict)] if isinstance(data, list) else []
    return [i for i in ids if isinstance(i, str) and 0 < len(i) <= 500 and i.isprintable()][:500]


# --- media --------------------------------------------------------------------------------------


def _data_url(path: Path, fallback: str) -> str:
    mime = mimetypes.guess_type(path.name)[0] or fallback
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()


class InflightBudget:
    """How many bytes of base64 media may be in requests at once, across every run of this process (the
    web app's jobs included): while a request is built and sent its media sit in memory several times
    over, so ``--max-base64-mb`` per file, times workers, times jobs, would have no bound. A request
    whose media alone exceed the budget still goes, by itself."""

    def __init__(self, limit: int):
        self.limit, self.used = limit, 0
        self._room = threading.Condition()

    def take(self, n: int, stop: threading.Event | None = None) -> int:
        """Wait for room for ``n`` bytes and hold it; returns what to ``give`` back. Raises Stopped when
        ``stop`` is set meanwhile."""
        if n <= 0:
            return 0
        n = min(n, self.limit)
        with self._room:
            while self.used and self.used + n > self.limit:
                if stop is not None and stop.is_set():
                    raise Stopped("the run stopped while it waited for room for its media")
                self._room.wait(0.2)
            self.used += n
        return n

    def give(self, n: int) -> None:
        if n > 0:
            with self._room:
                self.used -= n
                self._room.notify_all()


INFLIGHT = InflightBudget(4 * MAX_BASE64)  # 128 MB of files: about four times that in memory, at most


def _base64_bytes(bench: Benchmark, item: dict, ep: Endpoint) -> int:
    """The bytes of the item's media a request would carry in base64."""
    media = []
    if ep.image_mode == "base64":
        images = item.get("image") or []
        media += [images] if isinstance(images, str) else list(images)
    if ep.video_mode == "base64" and item.get("video"):
        media.append(item["video"])
    total = 0
    for rel in media:
        try:
            total += bench.media_path(rel).stat().st_size
        except (OSError, ValueError, TypeError, RuntimeError):  # RuntimeError: a symlink loop, before Python 3.13
            pass  # the call itself reports a missing file
    return total


class MediaTooLarge(ValueError):
    """A media file over the base64 cap: it would sit in memory several times over, per worker."""


def too_large(rel: str, kind: str, size: int, cap: int) -> str:
    return (
        f"{rel} is {size / MB:.1f} MB, over the {cap / MB:g} MB cap for base64 media (--max-base64-mb): send it "
        f"as a file (--{kind}-mode file, for a server on this machine) or over http (--{kind}-mode http "
        f"--media-base-url URL), or raise the cap"
    )


def media_part(
    path: Path,
    kind: str,
    mode: str,
    base_url: str | None = None,
    rel: str | None = None,
    max_base64: int | None = None,
) -> dict:
    """One ``image_url`` or ``video_url`` content part: a file:// URL, an http URL under ``base_url``
    (the item's own relative path, percent-encoded) or the file's bytes as a data: URL. A file over
    ``max_base64`` bytes is refused in base64 mode (MediaTooLarge)."""
    if mode == "file":
        url = path.resolve().as_uri()
    elif mode == "http":
        if not base_url:
            raise ValueError("http media needs --media-base-url")
        # The item's path joins the base's own path; a query the base carries (a file server's token) follows it.
        base = urlsplit(base_url)
        joined = base.path.rstrip("/") + "/" + quote(rel or path.name, safe="/=,;:@!$&'()*+-._~")
        url = urlunsplit(base._replace(path=joined))
    else:
        size = path.stat().st_size
        if max_base64 is not None and size > max_base64:
            raise MediaTooLarge(too_large(rel or path.name, kind, size, max_base64))
        url = _data_url(path, "image/jpeg" if kind == "image" else "video/mp4")
    key = "image_url" if kind == "image" else "video_url"
    return {"type": key, key: {"url": url}}


def media_url_path(bench: Benchmark, rel: str) -> str:
    """The path an item's image or clip has under --media-base-url: the item's own, relative to the media root. One
    given as an absolute path inside the media root (``Benchmark.media_path`` allows it) is taken from the media root,
    so a URL never carries this machine's folders. A path outside it raises what ``media_path`` raises."""
    if not Path(rel).is_absolute():
        return rel
    return bench.media_path(rel).relative_to(bench.media_root()).as_posix()


def solid_png(rgb=(220, 30, 30), size: int = 64) -> bytes:
    """A one-colour PNG, written with the standard library (for ``doctor`` and the demo)."""
    raw = b"".join(b"\x00" + bytes(rgb) * size for _ in range(size))

    def chunk(tag: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload))

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


# --- one request --------------------------------------------------------------------------------


def constraint(item: dict, lang: str) -> tuple[str, object] | None:
    task = item.get("task")
    if task == "choice":
        return "choice", sorted((item.get("choices") or {}).keys())
    if task == "yes_no":
        return "choice", YES_NO.get(lang, YES_NO["en"])
    if task == "temporal":
        return "json", TEMPORAL_SCHEMA
    return None


def build_request(bench: Benchmark, item: dict, ep: Endpoint, model: str, lang: str | None = None) -> dict:
    lang = bench.ask_lang(item, lang)
    content: list[dict[str, Any]] = []
    images = item.get("image") or []
    for rel in [images] if isinstance(images, str) else images:
        path, rel = bench.media_path(rel), media_url_path(bench, rel)
        content.append(media_part(path, "image", ep.image_mode, ep.media_base_url, rel, ep.max_base64))
    if item.get("video"):
        path, video = bench.media_path(item["video"]), media_url_path(bench, item["video"])
        content.append(media_part(path, "video", ep.video_mode, ep.media_base_url, video, ep.max_base64))
    content.append({"type": "text", "text": bench.prompt(item, lang)})
    messages: list[dict[str, Any]] = [{"role": "system", "content": ep.system}] if ep.system else []
    messages.append({"role": "user", "content": content})
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": ep.temperature,
        "max_tokens": bench.max_tokens(item) + (ep.thinking_budget if ep.thinking else 0),
    }
    if ep.thinking is not None:
        body["chat_template_kwargs"] = {"enable_thinking": bool(ep.thinking)}
    rule = constraint(item, lang) if ep.so_style != "none" else None
    if rule:
        kind, value = rule
        if kind == "choice":
            if ep.so_style == "guided":
                body["guided_choice"] = value
            elif ep.so_style == "trtedge":  # TensorRT Edge-LLM's `trtedge serve`
                body["guided_decoding"] = {"choice": value}
            else:
                body["structured_outputs"] = {"choice": value}
        else:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer", "schema": value}}
    body.update(ep.extra)
    return body


def _over_base64_cap(plan: list, ep: Endpoint) -> list[str]:
    """The planned items' media that base64 mode would send above ``ep.max_base64``, one line each.
    A file that is missing or outside the media folder is left to the call, which reports it."""
    lines = []
    for b, it in plan:
        media = []
        if ep.image_mode == "base64":
            images = it.get("image") or []
            media += [("image", rel) for rel in ([images] if isinstance(images, str) else images)]
        if ep.video_mode == "base64" and it.get("video"):
            media.append(("video", it["video"]))
        for kind, rel in media:
            try:
                size = b.media_path(rel).stat().st_size
            except (OSError, ValueError, TypeError, RuntimeError):  # RuntimeError: a symlink loop, before Python 3.13
                continue
            if size > ep.max_base64:
                lines.append(f"{b.name} {it['id']}: {too_large(str(rel), kind, size, ep.max_base64)}")
    return lines


def media_not_here(bench: Benchmark, item: dict, ep: Endpoint) -> list[tuple[str, str]]:
    """(path, mode) of each image or clip of the item that a run sends from this machine (``base64`` reads its
    bytes here, ``file`` gives the server its path) and that is not a file under the benchmark's media root.
    Media over http come from another server: never looked for here. A path that leaves the media folder is
    left to the call, which says so."""
    images = item.get("image") or []
    media = [(rel, ep.image_mode) for rel in ([images] if isinstance(images, str) else images)]
    if item.get("video"):
        media.append((item["video"], ep.video_mode))
    gone = []
    for rel, mode in media:
        if mode == "http":
            continue
        try:
            if bench.media_path(rel).is_file():
                continue
        except (ValueError, TypeError, RuntimeError):
            continue
        except OSError:
            pass  # this machine cannot tell: as good as not here
        gone.append((str(rel), mode))
    return gone


def _not_here(rels: list[str], how: str) -> str:
    more = f" (and {len(rels) - 1} more)" if len(rels) > 1 else ""
    return f"media not found on this machine: {rels[0]}{more}; {how}"


def _missing_note(plan: list, ep: Endpoint) -> str | None:
    """One line on the planned items that name an image or clip this machine does not have (``media_not_here``),
    or None: how many, the first paths and what becomes of them. Never a refusal: in file mode the server reads
    the path itself, and may see one this machine cannot."""
    found = [(b, gone) for b, it in plan if (gone := media_not_here(b, it, ep))]
    if not found:
        return None
    paths = list(dict.fromkeys(rel for _, gone in found for rel, _ in gone))
    modes = {mode for _, gone in found for _, mode in gone}
    roots = {str(b.media_root()) for b, _ in found}
    where = f" under {next(iter(roots))}" if len(roots) == 1 else ""
    first = ", ".join(paths[:3]) + (f" and {len(paths) - 3} more" if len(paths) > 3 else "")
    fates = []
    if "file" in modes:
        fates.append(
            "in file mode they are still asked, since the server reads the path itself; one the server then fails "
            "is recorded at once as media not found, without retries and without counting toward "
            "--max-consecutive-failures"
        )
    if "base64" in modes:
        fates.append("in base64 mode their bytes are read here, so they fail without being sent")
    fate = "; ".join(fates)
    return f"{len(found)} items name media not found on this machine{where}: {first}. {fate[0].upper()}{fate[1:]}"


def split_thinking(raw: str, reasoning: str) -> tuple[str, str]:
    """The answer and the reasoning when thinking came inside the content (no reasoning parser)."""
    if "</think>" in raw:
        head, _, raw = raw.rpartition("</think>")
        reasoning = reasoning or head.replace("<think>", "")
    return raw.strip(), reasoning


def message_of(resp: dict, ep: Endpoint) -> tuple[dict, str, str]:
    """A chat completion's first choice, and the text of its answer and of its reasoning. The content may be a
    string, null (no answer: "") or a list of parts, the form a request sends it in (then the text of its text
    parts, in order); a reasoning field that is not text counts as none. Raises EndpointError ("response") when the
    answer holds no choices[0].message, or content of another kind, quoting the server's own words where it may
    (``echo_errors``): a gateway may answer 200 with nothing but an error object."""
    choices = resp.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices else None
    msg = choice.get("message") if isinstance(choice, dict) else None
    if not isinstance(choice, dict) or not isinstance(msg, dict):
        quoted = json.dumps(resp, ensure_ascii=False).encode("utf-8", "replace")  # half a surrogate pair: "?"
        said = _excerpt(quoted, ep.api_key) if ep.echo_errors else ""
        raise EndpointError("the answer holds no choices[0].message" + (f": {said}" if said else ""), kind="response")
    content = msg.get("content")
    if isinstance(content, list):
        content = "".join(
            p if isinstance(p, str) else p["text"]
            for p in content
            if isinstance(p, str)
            or (
                isinstance(p, dict)
                and p.get("type", "text") in ("text", "output_text")
                and isinstance(p.get("text"), str)
            )
        )
    elif content is None:
        content = ""
    elif not isinstance(content, str):
        raise EndpointError(f"the answer's content is not text ({type(content).__name__})", kind="response")
    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    return choice, _text(content), reasoning if isinstance(reasoning, str) else ""


def _text(s: str) -> str:
    """Text a record can hold: half of a UTF-16 surrogate pair, which JSON may carry ("\\ud83d", an emoji cut in
    two) and UTF-8 cannot, becomes U+FFFD; otherwise predictions.jsonl could not be written."""
    return s.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def _whole(n) -> int | None:
    """A token count as a record keeps it: a whole number, else None (a count sent as text breaks a median)."""
    return n if isinstance(n, int) and not isinstance(n, bool) and n >= 0 else None


def complies(item: dict, content: str, lang: str) -> bool | None:
    rule = constraint(item, lang)
    if rule is None:
        return None
    kind, value = rule
    if kind == "choice":
        return isinstance(value, list) and content.strip() in value
    try:
        obj = json.loads(content)
    except (json.JSONDecodeError, TypeError, RecursionError):  # RecursionError: nested past the parser's depth
        return False
    return isinstance(obj, dict) and set(obj) == {"start", "end"}


def call(
    bench: Benchmark, item: dict, ep: Endpoint, model: str, lang: str | None = None, stop: threading.Event | None = None
) -> dict:
    """One item asked; its record (``error`` set when the call failed). Raises Stopped when ``stop``
    cut the call short: a stopped item has no record and is asked again on resume.

    An item whose image or clip is not on this machine (``media_not_here``) is still sent in file mode, since
    the server reads the path itself. When the server answers it with an HTTP error, that is the item's own
    failure: recorded at once (``error_kind`` "media"), never retried, and never counted as the endpoint
    failing. In base64 mode such an item cannot be sent, and fails the same way. The local check is the
    signal, never the server's words.

    A request this machine cannot build or encode (a media path that leaves the media folder, a task this vieval
    does not know, text UTF-8 cannot carry) is never sent: ``error_kind`` "local", not the server's reply, and
    never counted as the endpoint failing either."""
    t0 = time.time()
    record = {"id": item["id"], "benchmark": bench.name, "task": item.get("task"), "lang": lang, "model": model}
    not_here = media_not_here(bench, item, ep)
    gone = [rel for rel, _ in not_here]
    unsent = [rel for rel, mode in not_here if mode == "base64"]  # its bytes are read here: it cannot go
    held = INFLIGHT.take(_base64_bytes(bench, item, ep), stop)  # room for its base64 media, or Stopped
    replied = False  # an answer came back; until then, a failure that is not an EndpointError happened here
    try:
        # The language this item is asked in; a task this vieval does not know fails here, the item's own failure.
        lang = record["lang"] = bench.ask_lang(item, lang)
        body = build_request(bench, item, ep, model, lang)  # reads base64 media: a file not here raises
        resp = post(ep, "/chat/completions", body, stop=stop, retry_http=not gone)
        replied = True
        choice, content, reasoning = message_of(resp, ep)
        raw, reasoning = split_thinking(content, reasoning)
        usage = resp.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        finish = choice.get("finish_reason")
        record.update(
            {
                "prediction": raw,
                "reasoning_chars": len(reasoning),
                "finish_reason": _text(finish) if isinstance(finish, str) else None,
                "compliant": complies(item, raw, lang) if ep.so_style != "none" else None,
                "prompt_tokens": _whole(usage.get("prompt_tokens")),
                "completion_tokens": _whole(usage.get("completion_tokens")),
                "error": None,
            }
        )
    except Stopped:
        raise
    except Exception as e:  # recorded per item; the run goes on
        answered = isinstance(e, EndpointError) and e.status is not None  # an HTTP error: the server is there
        if unsent and isinstance(e, OSError):
            error, kind = _not_here(unsent, "not sent: base64 mode reads the file's bytes here"), "media"
        elif gone and answered:
            error, kind = _not_here(gone, f"the server answered {e}"), "media"
        else:
            kind = e.kind if isinstance(e, EndpointError) else "response" if replied else "local"
            error = f"{type(e).__name__}: {e}"
        record.update({"prediction": None, "error": error, "error_kind": kind})
    finally:
        INFLIGHT.give(held)
    record["latency_s"] = round(time.time() - t0, 3)
    return record


# --- a run --------------------------------------------------------------------------------------


def _good(r: dict | None) -> bool:
    if not r:
        return False
    return r.get("error") is None and r.get("compliant") is not False


# json.dumps(ensure_ascii=False) writes these raw, and str.splitlines() ends a line at each: escaped, a record whose
# text holds one (a model's line break) stays one line for every reader of predictions.jsonl.
_LINE_BREAKS = str.maketrans({"\u2028": "\\u2028", "\u2029": "\\u2029", "\x85": "\\u0085"})


def jsonl_line(rec: dict) -> str:
    """One line of predictions.jsonl: the record as UTF-8 JSON, its newline included."""
    return json.dumps(rec, ensure_ascii=False).translate(_LINE_BREAKS) + "\n"


def read_predictions(path: Path) -> dict[tuple, dict]:
    """The latest good answer per (benchmark, id), else the latest record. A line cut short (a
    process killed mid-write) or anything but a JSON object is skipped: its item is asked again."""
    if not path.exists():
        return {}
    return parse_predictions(path.read_bytes())


def parse_predictions(raw: bytes) -> dict[tuple, dict]:
    """``read_predictions`` of predictions.jsonl's bytes (``score`` hashes the very bytes it reads)."""

    def rows():
        # One record a "\n": str.splitlines() would also cut a record at a U+2028 its text holds raw.
        for line in raw.decode("utf-8", errors="replace").split("\n"):
            try:
                r = json.loads(line)
            except (ValueError, RecursionError):  # cut short, a number int() refuses, nested past the parser
                continue
            if isinstance(r, dict):
                yield r

    return pick_answers(rows())


def pick_answers(records) -> dict[tuple, dict]:
    """Per (benchmark, id), the latest good answer of ``records`` (in the order written), else the latest record.
    A record whose benchmark or id is a list or an object names no item (no item's key is one), and is skipped;
    so is one whose answer is not text: vieval writes text, or null for a failed call, and a hand-made number, list
    or object is no answer it can read (it stopped `score`, and the item's own answer was lost behind it)."""
    out: dict[tuple, dict] = {}
    for r in records:
        key = (r.get("benchmark"), r.get("id"))
        try:
            hash(key)
        except TypeError:
            continue
        if not isinstance(r.get("prediction"), (str, type(None))):
            continue
        if _good(r) or not _good(out.get(key)):
            out[key] = r
    return out


class RunStopped(RuntimeError):
    """The run refused to start, or stopped on a problem that asking again will not fix."""


class RunInterrupted(RunStopped):
    """The run was stopped from outside (the page's Stop button); asking again resumes it."""


class SettingsChanged(RunStopped):
    """Resuming would mix answers generated under other settings, or from changed benchmark files."""


# --- provenance: how a run's answers were generated, and from which files -------------------------

GENERATION_KEYS = (
    "model",
    "lang",
    "system",
    "extra_body",
    "so_style",
    "thinking",
    "thinking_budget",
    "image_mode",
    "video_mode",
    "temperature",
    "seed",
)
LEGACY_KEYS = ("so_style", "thinking", "temperature")  # what vieval 0.1 recorded beside model and lang
BENCH_KEYS = ("split", "card_sha256", "split_sha256", "max_tokens", "prompt_sha256")


def generation(ep: Endpoint, model: str, lang, seed: int) -> dict:
    """The settings that shape an answer: a resumed run must keep them (``--allow-changed-settings``
    overrides). The endpoint's address, timeout and workers are not among them."""
    return {
        "model": model,
        "lang": lang,
        "system": ep.system,
        "extra_body": ep.extra,
        "so_style": ep.so_style,
        "thinking": ep.thinking,
        "thinking_budget": ep.thinking_budget,
        "image_mode": ep.image_mode,
        "video_mode": ep.video_mode,
        "temperature": ep.temperature,
        "seed": seed,
    }


def bench_provenance(b: Benchmark, split: str, ep: Endpoint) -> dict:
    """A benchmark's files and what vieval made of them: the card's and the split's SHA-256, the
    max_tokens each task gets and a hash of the prompt templates."""
    card, items = b.root / CARD, b.split_file(split)
    budget = ep.thinking_budget if ep.thinking else 0
    templates = {lang: {t: b.template(t, lang) for t in TASKS} for lang in ("vi", "en")}
    return {
        "card_sha256": sha256(card) if card.exists() else None,
        "split_sha256": sha256(items) if items.exists() else None,
        "max_tokens": {t: b.max_tokens({"task": t}) + budget for t in TASKS},
        "prompt_sha256": hashlib.sha256(
            json.dumps(templates, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest(),
    }


def changed_settings(meta: dict, gen: dict, entries: list[dict]) -> list[str]:
    """What differs between a run folder and the call about to resume it, one line per change.
    Only what the folder recorded is compared: a run from an older vieval has fewer fields."""
    old = meta.get("generation")
    if isinstance(old, dict):
        keys = [k for k in GENERATION_KEYS if k in old and k not in ("model", "lang")]
    else:
        old, keys = meta, [k for k in LEGACY_KEYS if k in meta]
    out = [f"{k}: {old.get(k)!r} -> {gen.get(k)!r}" for k in keys if old.get(k) != gen.get(k)]
    before = {e.get("name"): e for e in meta.get("benchmarks") or [] if isinstance(e, dict)}
    for e in entries:
        prev = before.get(e["name"]) or {}
        for k in BENCH_KEYS:
            if prev.get(k) is not None and e.get(k) is not None and prev[k] != e[k]:
                out.append(f"{e['name']}: {k} changed" + (f" ({prev[k]!r} -> {e[k]!r})" if k == "split" else ""))
    return out


def errors_allowed(max_errors, items: int) -> int:
    """How many failed or missing items an error budget allows: a count ("5") or a share of the
    items ("1%", "0.5%"), rounded down."""
    text = str(max_errors).strip()
    try:
        if text.endswith("%"):
            share = float(text[:-1])
            if not 0 <= share <= 100:
                raise ValueError
            return math.floor(share * items / 100 + 1e-9)
        n = int(text)
        if n < 0:
            raise ValueError
        return n
    except ValueError:
        raise ValueError(f"--max-errors takes a count (5) or a share of the items (1%), not {max_errors!r}") from None


@dataclass
class RunResult:
    """What a call of ``run_benchmarks`` left: the run folder (path-like, so ``score_run(result)``
    works), the folder's status and this call's counts against its error budget."""

    path: Path
    status: str  # complete: every item has an answer; incomplete: some failed or were not asked
    items: int  # the items of this call's benchmarks
    answered: int
    errors: int  # failed calls (no answer)
    missing: int  # never asked (a run stopped early)
    allowed: int  # failed or missing items the error budget allows
    reason: str = ""
    broke_off: bool = False  # stopped early: too many calls in a row could not reach the endpoint

    def __fspath__(self) -> str:
        return str(self.path)

    @property
    def failed(self) -> int:
        return self.errors + self.missing

    @property
    def ok(self) -> bool:
        """Ran to the end within the error budget: ``vieval run`` exits 0 (else 3)."""
        return not self.broke_off and self.failed <= self.allowed


def count_answers(items: list[dict], name: str, preds: dict) -> dict:
    """How many of a benchmark's items have an answer, a failed call, or no record at all."""
    out = {"answered": 0, "errors": 0, "missing": 0}
    for it in items:
        rec = preds.get((name, it["id"]))
        out["missing" if rec is None else "errors" if rec.get("error") else "answered"] += 1
    return out


def _finish(
    meta: dict,
    meta_path: Path,
    pred_path: Path,
    current: list[tuple[dict, list]],
    max_errors,
    reason: str = "",
    status: str | None = None,
) -> RunResult:
    """Count every item's answer, set the run's status (and ``finished`` only when every item of
    every benchmark has an answer), write run.json and return this call's result. ``status``
    "interrupted" records a run stopped from outside, and "incomplete" one stopped on a problem (RunStopped),
    whatever it had answered."""
    preds = read_predictions(pred_path)
    for entry, items in current:
        entry.update(count_answers(items, entry["name"], preds))
    keys = ("items", "answered", "errors", "missing")
    # An entry an older vieval wrote has no counts: it was finished in its own run.
    counts = {
        k: sum(int(e.get(k, e.get("items", 0) if k == "answered" else 0) or 0) for e in meta["benchmarks"])
        for k in keys
    }
    this = {k: sum(int(e[k]) for e, _ in current) for k in keys}
    complete = counts["errors"] == 0 and counts["missing"] == 0 and status is None
    meta.update(
        {
            "status": status or ("complete" if complete else "incomplete"),
            "counts": counts,
            "ended": utc_now(),
            "max_errors": str(max_errors),
        }
    )
    if complete:
        meta["finished"] = meta["ended"]
        meta.pop("reason", None)
    else:
        meta.pop("finished", None)
        failed = counts["errors"] + counts["missing"]
        meta["reason"] = reason or (
            f"{failed} of {counts['items']} items have no answer ({counts['errors']} failed "
            f"calls, {counts['missing']} not asked)"
        )
    atomic_write_json(meta_path, meta)
    return RunResult(
        path=meta_path.parent,
        status=meta["status"],
        items=this["items"],
        answered=this["answered"],
        errors=this["errors"],
        missing=this["missing"],
        allowed=errors_allowed(max_errors, this["items"]),
        reason=meta.get("reason", ""),
        broke_off=bool(reason) and status is None,
    )


def run_benchmarks(
    benches: list[Benchmark],
    ep: Endpoint,
    out_dir,
    lang: str | None = None,
    split: str | None = None,
    limit: int | None = None,
    seed: int = 2026,
    workers: int = 8,
    progress=print,
    break_lock: bool = False,
    max_errors=0,
    max_consecutive_failures: int = 20,
    stop: threading.Event | None = None,
    allow_changed_settings: bool = False,
) -> RunResult:
    """Answer every item of every benchmark. Returns a RunResult: the folder, its status and
    this call's counts against ``max_errors`` (a count or "N%"). The folder is locked while the run
    works in it (fsio.run_lock): a second run or a scoring of it is refused meanwhile.

    The run stops early, incomplete, after ``max_consecutive_failures`` calls in a row could not
    reach the endpoint; an item whose media this machine lacks is not one of them (``call``), and the
    run says before it sends anything how many such items it holds. Ctrl-C (KeyboardInterrupt) or
    ``stop`` end it at once: requests in flight are abandoned, run.json says "interrupted", and
    KeyboardInterrupt or RunInterrupted is raised.

    run.json records how the answers are generated and from which benchmark files (``generation``,
    each benchmark's hashes); resuming under other settings or changed files raises SettingsChanged
    unless ``allow_changed_settings``, which records the change instead."""
    errors_allowed(max_errors, 0)  # a bad budget fails before anything is sent
    if limit is not None and not (isinstance(limit, int) and limit >= 1):  # 0 would read as no limit, -3 as all but 3
        raise RunStopped(f"--limit takes 1 or more items, not {limit!r}; nothing was asked")
    benches = _distinct(benches)
    out = Path(out_dir)
    _apart(out, benches)
    with run_lock(out, "vieval run", break_lock=break_lock, create=True):
        return _run_benchmarks(
            benches,
            ep,
            out,
            lang,
            split,
            limit,
            seed,
            workers,
            progress,
            max_errors,
            max(1, int(max_consecutive_failures)),
            stop,
            allow_changed_settings,
        )


def _resumed(meta_path: Path) -> dict:
    """The run.json of a folder a run resumes ({} for a new one), refused (RunStopped, the file left as it is) when
    it is not a run's: not a JSON object (empty, cut, another tool's file) or its benchmarks not entries with a name.
    A newer vieval's run.json raises FormatError, which says to upgrade."""
    if not meta_path.exists():
        return {}
    try:
        meta = read_json(meta_path)
    except FormatError:
        raise
    except ValueError:  # not JSON, or not UTF-8
        meta = None
    entries = meta.get("benchmarks", []) if isinstance(meta, dict) else None
    if not isinstance(entries, list) or not all(
        isinstance(e, dict) and isinstance(e.get("name"), str) for e in entries
    ):
        raise RunStopped(
            f"{meta_path} is not a vieval run's run.json, so this folder cannot be resumed: use another --out"
        )
    return meta


def _apart(out: Path, benches: list[Benchmark]) -> None:
    """Refuse (RunStopped) a run folder that is one of the run's benchmark folders or lies inside one: its run.json,
    answers and scores would sit among the benchmark's own files, and `pack --bench` would carry them along."""
    where = out.resolve()
    for b in benches:
        root = b.root.resolve()
        if where == root or root in where.parents:
            raise RunStopped(
                f"--out {out} is inside the benchmark folder {b.root}: a run's files would mix with the benchmark's. "
                f"Give a folder outside it; nothing was asked"
            )


def _distinct(benches: list[Benchmark]) -> list[Benchmark]:
    """Each benchmark once. A run keeps every answer by benchmark name and item id: one folder named twice is
    asked once, and two folders with one name are refused (RunStopped), as the web page refuses them, since
    their answers would mix."""
    by_name: dict[str, Benchmark] = {}
    for b in benches:
        first = by_name.setdefault(b.name, b)
        if first.root.resolve() != b.root.resolve():
            raise RunStopped(
                f"two benchmarks are named {b.name} ({first.root} and {b.root}): a run keeps each answer by benchmark "
                f"name and item id, so theirs would mix. Run them into separate --out folders, or rename one in its "
                f"{CARD}; nothing was asked"
            )
    return list(by_name.values())


def _media_fields_ok(item: dict) -> bool:
    """Whether the item names its image as a path or a list of paths, and its clip as a path (or none)."""
    image, video = item.get("image"), item.get("video")
    images_ok = (
        image is None or isinstance(image, str) or (isinstance(image, list) and all(isinstance(p, str) for p in image))
    )
    return images_ok and (video is None or isinstance(video, str))


def _utf8(value) -> bool:
    """Whether a value's text can be written as UTF-8: half of a UTF-16 surrogate pair, which JSON carries, cannot."""
    try:
        str(value).encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _run_items(b: Benchmark, split: str, limit, seed: int) -> list[dict]:
    """The split's items for a run, refused (RunStopped) when one has no id, or two share one: a run keeps each
    answer by benchmark and item id, so those answers could not be told apart. Refused too: an item whose image is
    not a path or a list of paths, or whose video is not a path (a number crashed the run part-way; a dict was read
    as the paths of its keys), and text every record carries that UTF-8 cannot (the card's name, an item's id or
    task: writing it crashed the run)."""
    if not _utf8(b.name):
        raise RunStopped(
            f"{b.root}: its name, {b.name!r}, holds half of a UTF-16 surrogate pair, which UTF-8 cannot carry, so no "
            f'record of it could be written: give it another "name" in its {CARD}; nothing was asked'
        )
    no_id = f"{b.name} ({split}): an item has no id, which a run keeps its answer by: give each item an id; nothing was asked"
    half = "holds half of a UTF-16 surrogate pair, which UTF-8 cannot carry, so its record could not be written"
    try:
        items = b.items(split, limit=limit, seed=seed)
    except KeyError:  # --limit orders the items by id
        raise RunStopped(no_id) from None
    except UnicodeEncodeError:  # --limit hashes each id
        where = f"fix it in {b.split_file(split)}; nothing was asked"
        raise RunStopped(f"{b.name} ({split}): an item's id {half}: {where}") from None
    if not items:  # a run of it would ask nothing and report a score of no items
        raise RunStopped(f"{b.name} ({split}): {b.split_file(split).name} holds no items; nothing was asked")
    seen: set = set()
    for it in items:
        key = it.get("id")
        if not isinstance(key, (str, int, float)):
            raise RunStopped(no_id)
        if not (_utf8(key) and _utf8(it.get("task", ""))):
            raise RunStopped(
                f"{b.name} ({split}) {key!r}: its id or task {half}: fix it in {b.split_file(split)}; nothing was asked"
            )
        if key in seen:
            raise RunStopped(
                f"{b.name} ({split}): two items have the id {key!r}, so their answers could not be told apart. "
                f"`vieval check {b.root}` lists every such item; nothing was asked"
            )
        seen.add(key)
        if not _media_fields_ok(it):
            raise RunStopped(
                f"{b.name} ({split}) {key}: an image is a path or a list of paths, and a video a path, not "
                f"{it.get('image')!r} and {it.get('video')!r}; nothing was asked"
            )
    return items


_DONE = object()


def _answer(
    plan: list,
    ep: Endpoint,
    model: str,
    lang,
    workers: int,
    halt: threading.Event,
    stop: threading.Event | None,
    on_record,
) -> None:
    """Ask the planned items, ``workers`` at a time, handing each record to ``on_record`` in this
    thread. The workers are daemon threads: when the run halts (Ctrl-C, ``stop``, a failure streak)
    this returns at once, and a request still in flight is abandoned, never written."""
    jobs: queue.SimpleQueue = queue.SimpleQueue()
    for job in plan:
        jobs.put(job)
    results: queue.SimpleQueue = queue.SimpleQueue()

    def worker():
        try:
            while not halt.is_set():
                try:
                    b, it = jobs.get_nowait()
                except queue.Empty:
                    break
                try:
                    results.put(call(b, it, ep, model, lang, stop=halt))
                except Stopped:
                    break
        finally:
            results.put(_DONE)

    threads = [
        threading.Thread(target=worker, name=f"vieval-worker-{i}", daemon=True)
        for i in range(max(1, min(workers, len(plan))))
    ]
    for t in threads:
        t.start()
    running = len(threads)
    while running:
        if stop is not None and stop.is_set():
            halt.set()
        if halt.is_set():
            return
        try:
            rec = results.get(timeout=0.2)
        except queue.Empty:
            continue
        if rec is _DONE:
            running -= 1
        else:
            on_record(rec)


def _run_benchmarks(
    benches,
    ep,
    out: Path,
    lang,
    split,
    limit,
    seed,
    workers,
    progress,
    max_errors,
    max_failures: int,
    stop: threading.Event | None,
    allow_changed: bool,
) -> RunResult:
    out.mkdir(parents=True, exist_ok=True)
    model = ep.model or _first_model(ep)
    pred_path, meta_path = out / "predictions.jsonl", out / "run.json"
    meta = _resumed(meta_path)
    if meta and (meta.get("model") != model or meta.get("lang") != lang):
        raise RunStopped(
            f"{out} holds a run of {meta.get('model')} in {meta.get('lang')}; "
            f"this one is {model} in {lang}: use another --out"
        )
    done = {k: r for k, r in read_predictions(pred_path).items() if _good(r)}
    plan = []
    meta_benches = []
    current = []  # (run.json entry, items) of this call's benchmarks
    for b in benches:
        if (b.card.get("prepared_from") or {}).get("media") is False:
            raise RunStopped(
                f"{b.name} was prepared text-only (for census and power); "
                f"prepare it again without --text-only to run a model on it"
            )
        sp = split or b.default_split()
        items = _run_items(b, sp, limit, seed)
        meta_benches.append(
            {
                "name": b.name,
                "path": str(b.root),
                "split": sp,
                "items": len(items),
                "limit": limit,
                "seed": seed,
                **bench_provenance(b, sp, ep),
            }
        )
        current.append((meta_benches[-1], items))
        plan += [(b, it) for it in items if (b.name, it["id"]) not in done]
    big = _over_base64_cap(plan, ep)
    if big:  # a setting problem, not a model's: refused before anything is written or sent
        raise RunStopped(f"{len(big)} items have media over the base64 cap; nothing was sent. The first: {big[0]}")
    for kind, mode in (("image", ep.image_mode), ("video", ep.video_mode)):
        if mode == "http" and not ep.media_base_url and any(it.get(kind) for _, it in plan):  # a setting problem too
            raise RunStopped(
                f"--{kind}-mode http needs --media-base-url, the address the server fetches each {kind} from "
                f"(the item's path is appended); nothing was sent"
            )
    gen = generation(ep, model, lang, seed)
    if meta:
        changes = changed_settings(meta, gen, meta_benches)
        if changes and not allow_changed:
            raise SettingsChanged(
                f"{out} was answered under other settings or from other benchmark files: "
                f"{'; '.join(changes)}. Resuming would mix them: use another --out, or pass "
                f"--allow-changed-settings to resume anyway (run.json then records the change)"
            )
        if changes:
            meta.setdefault("settings_changed", []).append({"at": utc_now(), "changes": changes})
    # A run folder can grow benchmark by benchmark: keep the ones an earlier call answered.
    kept = [b for b in meta.get("benchmarks", []) if b["name"] not in {m["name"] for m in meta_benches}]
    for key in ("finished", "reason", "ended"):  # a resumed run is unfinished until it finishes
        meta.pop(key, None)
    meta.update(
        {
            "format": FORMAT,
            "vieval": __version__,
            "endpoint": redact_url(ep.url),  # never a user:password@ or a key in the query
            "model": model,
            "lang": lang,
            "so_style": ep.so_style,
            "thinking": ep.thinking,
            "temperature": ep.temperature,
            "generation": gen,
            "benchmarks": kept + meta_benches,
            "started": meta.get("started") or utc_now(),
            "status": "running",
            "max_errors": str(max_errors),
        }
    )
    atomic_write_json(meta_path, meta)
    progress(f"{model}: {len(plan)} items to answer ({len(done)} already done) -> {pred_path}")
    missing = _missing_note(plan, ep)
    if missing:  # said before anything is sent, never a refusal: a server may read a path this machine cannot
        progress(f"warning: {missing}")

    checked = 0  # constrained answers checked so far (the first CHECK_FIRST must comply)
    streak, last_error = 0, ""  # calls in a row that could not reach the endpoint, and the last one's error
    done_now = 0
    halt = threading.Event()
    broke_off: list[str] = []

    if pred_path.exists() and pred_path.stat().st_size and not pred_path.read_bytes().endswith(b"\n"):
        with open(pred_path, "a", encoding="utf-8") as f:
            f.write("\n")  # a line cut short stays on its own: the item is asked again

    def on_record(rec: dict) -> None:
        nonlocal checked, streak, last_error, done_now
        f.write(jsonl_line(rec))
        f.flush()
        done_now += 1
        cut = rec.get("finish_reason") == "length" or not (rec.get("prediction") or "").strip()
        if rec.get("compliant") is not None and not cut and checked < CHECK_FIRST:
            checked += 1
            if rec["compliant"] is False:
                raise RunStopped(
                    f"structured outputs were not applied ({rec['benchmark']} {rec['id']} answered "
                    f"{str(rec.get('prediction'))[:60]!r}). Check --so-style for this server "
                    f"(structured for vLLM, guided for vLLM before 0.12, trtedge for TensorRT "
                    f"Edge-LLM, none to switch off)."
                )
        kind = rec.get("error_kind") if rec.get("error") else None
        if kind in ("transport", "refused"):
            streak += 1
            last_error = str(rec["error"])
            if streak >= max_failures and not halt.is_set():
                broke_off.append(
                    f"{streak} calls in a row could not reach the endpoint (last: "
                    f"{last_error[:200]}); stopped early, the rest not asked"
                )
                halt.set()
        elif kind not in ("media", "local"):  # a failure here says nothing about the endpoint: the streak stands
            streak = 0
        if done_now % 50 == 0 or done_now == len(plan):
            progress(f"  {done_now}/{len(plan)}")

    try:
        with open(pred_path, "a", encoding="utf-8") as f:
            _answer(plan, ep, model, lang, workers, halt, stop, on_record)
    except RunStopped as e:  # the run's status says why it stopped: never complete, even on its last answer
        halt.set()
        _finish(meta, meta_path, pred_path, current, max_errors, reason=str(e), status="incomplete")
        raise
    except BaseException:  # Ctrl-C, SIGTERM, anything: stop now, say so, then go
        halt.set()
        _finish(
            meta,
            meta_path,
            pred_path,
            current,
            max_errors,
            status="interrupted",
            reason="interrupted: run the same command again to resume",
        )
        raise
    if stop is not None and stop.is_set() and not broke_off:
        _finish(
            meta,
            meta_path,
            pred_path,
            current,
            max_errors,
            status="interrupted",
            reason="stopped from outside: start it again to resume",
        )
        raise RunInterrupted("stopped; start it again with the same name to resume")
    result = _finish(meta, meta_path, pred_path, current, max_errors, reason=broke_off[0] if broke_off else "")
    if result.status != "complete":
        progress(f"incomplete: {result.reason}")
    return result


# --- doctor -------------------------------------------------------------------------------------

DOCTOR_QUESTION = "Màu chủ đạo của bức ảnh là gì? Trả lời bằng một từ tiếng Việt."  # about a red square
# The same checks without an image, for a server that reads none (doctor --video on a set of clips): the answer,
# white (trắng), is neither option of the constraint check either, so only an applied constraint yields one.
DOCTOR_TEXT_QUESTION = "Sữa tươi có màu gì? Trả lời bằng một từ tiếng Việt."


def names_red(answer: str) -> bool:
    """Whether an answer to DOCTOR_QUESTION names the square's colour: đỏ (any case or Unicode form), or red."""
    text = unicodedata.normalize("NFC", answer).casefold()
    return "đỏ" in text or bool(re.search(r"\bred\b", text))


def doctor(ep: Endpoint, video: str | None = None) -> list[tuple[str, bool | None, str]]:
    """Quick requests that tell you what this endpoint supports before a long run: (check, passed,
    detail) each. ``passed`` is None when the endpoint answered but not what the check expects (the red
    square named another colour): neither ok nor failed, worth a look.

    With ``video`` (a clip's path; in ``video_mode`` http, its path under ``media_base_url``), one
    more request sends it the way the run will, so a server that cannot read it (vLLM without
    ``--allowed-local-media-path``, a model without video input) says so now. A refused image then
    does not end the checks: a server started for clips only (vLLM ``--limit-mm-per-prompt
    '{"image": 0, "video": 1}'``) refuses every image. The structured-output and thinking checks ask
    DOCTOR_TEXT_QUESTION instead, without an image, and once the clip is read image input is None: the
    server reads no images, which a set of clips does not need. Without ``video``, a refused image
    ends the checks."""
    results: list[tuple[str, bool | None, str]] = []

    def said(text: str, n: int = 120) -> str:
        """An answer as the report quotes it: on the web page (no echo) only its start."""
        return repr(text[:n] if ep.echo_errors else text[:40])

    try:
        names = models(ep)
    except Exception as e:
        return [("models", False, f"{ep.url}/models: {e}")]
    model = ep.model or (names[0] if names else None)
    if model is None:
        return [("models", False, f"{ep.url}/models lists no model: name one with --model")]
    results.append(("models", True, f"{len(names)} served; using {model if ep.echo_errors else model[:80]}"))
    red = "data:image/png;base64," + base64.b64encode(solid_png()).decode()
    no_image: str | None = None  # why the server refused the red image, when the checks go on without one

    def ask(extra: dict, max_tokens: int = 16) -> str:
        if no_image is None:
            content = [{"type": "image_url", "image_url": {"url": red}}, {"type": "text", "text": DOCTOR_QUESTION}]
        else:  # a server that reads no images: the same check, asked in text alone
            content = [{"type": "text", "text": DOCTOR_TEXT_QUESTION}]
        body = {
            "model": model,
            "temperature": 0,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": content}],
        }
        if ep.thinking is not None:  # check the endpoint the way the run will call it
            body["chat_template_kwargs"] = {"enable_thinking": bool(ep.thinking)}
        body.update(extra)
        resp = post(ep, "/chat/completions", body, retries=1)
        return split_thinking(message_of(resp, ep)[1], "")[0]

    image_at = len(results)
    try:
        answer = ask({})
        seen = names_red(answer)
        results.append(
            (
                "image input",
                True if seen else None,
                f"answered {said(answer)} for a red image (expect 'đỏ')"
                + ("" if seen else ": the model may not see the image; look before a long run"),
            )
        )
    except Exception as e:
        results.append(("image input", False, str(e)[:200]))
        if not video:
            return results
        no_image = str(e)[:200] or type(e).__name__  # a server for clips only refuses every image: the clip decides
    asked = " (asked without an image)" if no_image is not None else ""
    # Neither option is the image's colour (nor the text question's answer), so only an applied constraint
    # yields one of them.
    wrong = ["Xanh", "Tím"]
    for style, extra in (
        ("structured", {"structured_outputs": {"choice": wrong}}),
        ("guided", {"guided_choice": wrong}),
        ("trtedge", {"guided_decoding": {"choice": wrong}}),
    ):
        try:
            answer = ask(extra)
            ok = answer.strip() in wrong
            results.append(
                (
                    f"structured outputs ({style})",
                    ok,
                    f"answered {said(answer)}" + ("" if ok else ": ignored, use another --so-style") + asked,
                )
            )
        except Exception as e:
            results.append((f"structured outputs ({style})", False, str(e)[:200]))
    try:
        answer = ask({"chat_template_kwargs": {"enable_thinking": False}})
        results.append(("thinking switch", True, f"accepted chat_template_kwargs; answered {said(answer)}{asked}"))
    except Exception as e:
        results.append(("thinking switch", False, str(e)[:200]))
    if video:
        name = f"video input ({ep.video_mode})"
        read = False
        try:
            part = media_part(Path(video), "video", ep.video_mode, ep.media_base_url, video, ep.max_base64)
            body = {
                "model": model,
                "temperature": 0,
                "max_tokens": 64,
                "messages": [
                    {
                        "role": "user",
                        "content": [part, {"type": "text", "text": "Mô tả ngắn gọn đoạn video này trong một câu."}],
                    }
                ],
            }
            if ep.thinking is not None:
                body["chat_template_kwargs"] = {"enable_thinking": bool(ep.thinking)}
            body.update(ep.extra)
            resp = post(ep, "/chat/completions", body, retries=1)
            answer = split_thinking(message_of(resp, ep)[1], "")[0]
            read = bool(answer)
            results.append((name, read, f"answered {said(answer)}"))
        except Exception as e:
            results.append((name, False, str(e)[:300]))
        if no_image is not None and read:  # it reads the clip, not images: a warning, not a failed check
            results[image_at] = (
                "image input",
                None,
                f"the server reads no images, which is fine for a set of clips only ({no_image})",
            )
    return results


def api_key_from_env() -> str | None:
    return os.environ.get("VIEVAL_API_KEY") or os.environ.get("NVIDIA_API_KEY") or os.environ.get("OPENAI_API_KEY")
