"""python -m vieval serve: a self-hosted web app over a folder of runs. Standard library only.

    python -m vieval serve --runs runs --bench bench          # then open http://127.0.0.1:8765/

One process serves a JSON API (``/api/...``), the benchmarks' pictures and clips (``/media/...``)
and a single page in plain HTML, CSS and JavaScript shipped in ``vieval/static/``. Nothing comes
from anywhere else (no CDN, no web font, no outside script), so it runs on an air-gapped cluster.

Pages: the leaderboard (every run on every benchmark), a run (scoreboard, where the points go,
language, health, every answer with its image or clip), two runs compared item by item, the
benchmarks (cards, census, power), a new run against an OpenAI-compatible endpoint, a native
reviewer's page and the progress card for a tracking doc. A benchmark whose references are
withheld shows "unscored" and what needs no reference (answered, format, language, latency);
its answers are judged on the review page. Clips play in the page: /media answers byte ranges.

Safety:
- it binds 127.0.0.1 by default. Any other address needs a token (``--token-file``, the
  ``VIEVAL_TOKEN`` variable, or ``--token``, which shows in ``ps``) and either TLS
  (``--tls-cert``/``--tls-key``) or an explicit ``--insecure-http``;
- with a token, the page is opened once as ``/?token=<token>``: the server answers with a cookie
  (HttpOnly, SameSite=Strict, Secure under TLS) and a redirect to the address without it. Every
  other request carries that cookie, or ``Authorization: Bearer <token>`` (scripts); no other URL
  takes a token, and none is ever written into one. The server never prints the token;
- without a token it answers only requests addressed to a loopback name (no DNS rebinding), and
  a POST must be JSON from the page's own origin (no cross-site requests);
- media come only from known benchmark folders, through ``Benchmark.media_path``;
- it never runs a shell command: a new run calls ``run_benchmarks`` then ``score_run``;
- the page reaches a model server the operator registered (``serve --endpoint NAME=URL``,
  ``--endpoints FILE.json``), whose key comes from the environment variable the registry names and
  goes to that endpoint alone, or an address on this machine, which gets no key. It never follows
  a redirect, never connects to a link-local or metadata address, and shows the status of a failed
  call, never the server's answer.
"""

from __future__ import annotations

import hashlib
import hmac
import html
import ipaddress
import itertools
import json
import logging
import math
import os
import posixpath
import re
import secrets
import signal
import socket
import ssl
import sys
import threading
import time
import unicodedata
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, overload
from urllib.parse import parse_qs, quote, unquote, urlencode, urlsplit

from . import __version__, logs
from .census import census
from .data import CARD, Benchmark, load_benchmark, read_jsonl, sha256
from .fsio import (
    FORMAT,
    LOCK,
    FormatError,
    Locked,
    atomic_write_json,
    check_format,
    describe,
    lock_holder,
    run_lock,
)
from .report import Run, compare, is_unscored, progress_card, review_why, setting_differences
from .run import (
    MAX_BASE64,
    SO_STYLES,
    Endpoint,
    EndpointError,
    RunStopped,
    changed_settings,
    doctor,
    generation,
    models,
    origin,
    read_predictions,
    refusal,
    resolve_so_style,
    run_benchmarks,
    utc_now,
)
from .score import error_kinds, score_run
from .stats import detectable, half_width

STATIC = Path(__file__).resolve().parent / "static"
STATIC_FILES = {
    "index.html": "text/html; charset=utf-8",
    "app.js": "text/javascript; charset=utf-8",
    "app.css": "text/css; charset=utf-8",
    "favicon.svg": "image/svg+xml",
}
# What /media serves: pictures and clips a browser shows. Never .svg or .html, which could run script.
MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".avif": "image/avif",
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".mkv": "video/x-matroska",
    ".ogv": "video/ogg",
}
SECURITY_HEADERS = (
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    ("Referrer-Policy", "no-referrer"),
    ("Cross-Origin-Resource-Policy", "same-origin"),
    (
        "Content-Security-Policy",
        "default-src 'none'; script-src 'self'; style-src 'self'; "
        "img-src 'self' data:; media-src 'self'; connect-src 'self'; "
        "frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
    ),
)
MAX_BODY = 1 << 20
MB = 1 << 20
CACHE_MB = 256  # serve --cache-mb: what the computed pages may hold in memory
REVIEW = "review.json"
VERDICTS = ("dung", "sai", "kho_hieu")  # Đúng, Sai, Khó hiểu: the codes of `vieval review`'s sheet
STATUSES = ("all", "wrong", "right", "differ", "diacritics", "language", "unparsed", "invalid", "unscored", "noanswer")
THINKING = {"default": None, "on": True, "off": False}
AUDIT = "vieval-audit.jsonl"  # in the runs folder: who started, stopped and reviewed what
JOB = "job.json"  # in a run folder: the last job the web app ran there, its state and the form that asked for it
ACTIVE = ("queued", "running", "scoring")
SHUTDOWN_GRACE = 20.0  # seconds serve waits, on SIGTERM or Ctrl-C, for its jobs to stop (a scoring to finish)
USER = re.compile(r"[\w.@+-]{1,200}")  # a user from the trusted proxy header: letters, digits, . _ @ + - (NFC)
HEADER_NAME = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9-]{0,63}"
)  # a user name from the trusted proxy header: printable, short
log = logging.getLogger("vieval.web")
access_log = logging.getLogger("vieval.access")
audit_log = logging.getLogger("vieval.audit")
RUN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,119}")
ENDPOINT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}")
RIGHT = 0.5  # an item counts as right at a fair score of 0.5 or more, as in compare's discordance
MAX_JOBS = 3  # serve --max-jobs: runs and scorings at once
HEALTH = "/healthz"  # no token needed; says ok, stopping or unavailable, and nothing else
FLIPS_SHOWN = 200
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class ApiError(Exception):
    """An answer to the client: a status code and a one-line message, never a stack trace."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


# --- files, read once and again when they change ---------------------------------------------------


def _sig(path: Path):
    try:
        st = path.stat()
    except (OSError, ValueError):
        return None
    return st.st_mtime_ns, st.st_size


_ATOMS = (str, bytes, bytearray, int, float, complex, bool, type(None))
_SAMPLE = 32  # elements measured per container; the rest are taken to be like them


def approx_size(obj, _seen: set | None = None, _depth: int = 0) -> int:
    """About how many bytes ``obj`` holds: sys.getsizeof over dicts, lists, tuples and sets, each
    container measured on at most 32 evenly spaced elements and scaled to its length, each object
    counted once. Any other object (a Benchmark, a Path, a BenchRef) counts shallowly: the registry
    owns it, not the value that refers to it. Cheap: a few thousand objects for a 10k-item run."""
    seen = set() if _seen is None else _seen
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    size = sys.getsizeof(obj)
    if _depth >= 8 or isinstance(obj, _ATOMS):
        return size
    if isinstance(obj, dict):
        n = len(obj)
        sample = list(itertools.islice(obj.items(), 0, None, max(1, n // _SAMPLE)))[:_SAMPLE]
        part = sum(approx_size(k, seen, _depth + 1) + approx_size(v, seen, _depth + 1) for k, v in sample)
    elif isinstance(obj, (list, tuple, set, frozenset, deque)):
        n = len(obj)
        sample = list(itertools.islice(obj, 0, None, max(1, n // _SAMPLE)))[:_SAMPLE]
        part = sum(approx_size(x, seen, _depth + 1) for x in sample)
    else:
        return size
    return size + (part * n // len(sample) if sample else 0)


class Cache:
    """Values computed from files, kept while their files are unchanged (mtime, size) and within a
    budget of bytes (approx_size): the least recently used go first, and a value larger than the
    whole budget is computed and returned but not kept."""

    def __init__(self, max_bytes: int = CACHE_MB * MB, max_entries: int = 4096):
        self.max_bytes, self.max_entries = int(max_bytes), max_entries
        self._d: OrderedDict = OrderedDict()  # key -> (signature, value, bytes), least recently used first
        self._bytes = 0
        self._lock = threading.Lock()

    def get(self, key, paths, compute):
        sig = tuple(_sig(Path(p)) for p in paths)
        with self._lock:
            hit = self._d.get(key)
            if hit is not None and hit[0] == sig:
                self._d.move_to_end(key)
                return hit[1]
        value = compute()
        size = approx_size(value)
        with self._lock:
            self._remove(key)
            if size <= self.max_bytes:
                self._d[key] = (sig, value, size)
                self._bytes += size
                while self._d and (self._bytes > self.max_bytes or len(self._d) > self.max_entries):
                    _, (_, _, gone) = self._d.popitem(last=False)
                    self._bytes -= gone
        return value

    def _remove(self, key) -> None:  # with the lock held
        entry = self._d.pop(key, None)
        if entry is not None:
            self._bytes -= entry[2]

    def drop(self, path: Path) -> None:
        """Forget every value keyed on ``path``, after this process rewrote files in it."""
        with self._lock:
            for key in [k for k in self._d if isinstance(k, tuple) and path in k]:
                self._remove(key)

    def forget(self, key) -> None:
        with self._lock:
            self._remove(key)

    def keys(self) -> list:
        with self._lock:
            return list(self._d)

    def sizes(self) -> list[int]:
        with self._lock:
            return [entry[2] for entry in self._d.values()]

    def stats(self) -> dict:
        with self._lock:
            return {"entries": len(self._d), "bytes": self._bytes, "max_bytes": self.max_bytes}


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):  # not UTF-8 or not JSON; a number of 4,301+ digits; too deep
        return None  # missing, being written, or damaged: absent until it changes


def _newer(obj, path: Path) -> str | None:
    """Why this vieval will not read a file (a newer format), or None."""
    try:
        check_format(obj, path)
    except FormatError as e:
        return str(e)
    return None


def _read_jsonl(path: Path) -> list[dict]:
    """The JSON objects of a .jsonl file, one a line; a damaged line (cut short, a byte that is not UTF-8,
    a number too long for int(), nested too deep to read) costs that line alone."""
    try:
        text = path.read_bytes().decode("utf-8", errors="replace")
    except OSError:
        return []
    rows = []
    for line in text.splitlines():
        if line.strip():
            try:
                obj = json.loads(line)
            except (ValueError, RecursionError):  # not JSON; a number of 4,301+ digits; nested too deep
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def _number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _score_row(s: dict) -> bool:
    """A row of scores.jsonl as a scoring writes it, as far as the pages rely on it: its benchmark named by
    text, its item by text or a whole number, its scores numbers or null, its meta an object, its leaks and
    untranslated words lists. Any other row is a damaged line, left out as a line cut short is."""
    item_id = s.get("id")
    return (
        isinstance(s.get("benchmark"), str)
        and (isinstance(item_id, str) or (isinstance(item_id, int) and not isinstance(item_id, bool)))
        and all(s.get(k) is None or _number(s.get(k)) for k in ("fair", "official"))
        and isinstance(s.get("meta") or {}, dict)
        and all(isinstance(s.get(k) or [], list) for k in ("leaks", "untranslated"))
    )


def _kinds_by_bench(pred: Path, scores: Path) -> dict:
    """Each benchmark's failed items by error_kind, counted in predictions.jsonl over the items the scoring
    had (scores.jsonl names them), for metrics scored before they counted it. A small value, so the
    leaderboard keeps no run's answers; a predictions.jsonl it cannot read gives no reasons, never an error."""
    try:
        preds = read_predictions(pred)
    except (OSError, TypeError, ValueError, RecursionError):  # a folder or no permission; run.py's reader skips a
        return {}  # damaged line itself (a list id, 4,301+ digits, nested too deep): the rest stay as a guard
    scored = set()
    for s in _read_jsonl(scores):
        try:
            scored.add((s.get("benchmark"), s.get("id")))
        except TypeError:  # a damaged row (an id that is a list): it names no item
            continue
    failed: dict = {}
    for key, rec in preds.items():
        if key in scored:
            failed.setdefault(key[0], []).append(rec)
    return {bench: error_kinds(recs) for bench, recs in failed.items()}


def _digest(path: Path) -> str | None:
    """predictions.jsonl's SHA-256, or None when it is gone or cannot be read (its scores then read stale)."""
    try:
        return sha256(path) if path.is_file() else None
    except OSError:
        return None


def _count_lines(path: Path) -> int | None:
    try:
        with open(path, "rb") as f:
            return sum(1 for line in f if line.strip())
    except OSError:
        return None


# --- small helpers -------------------------------------------------------------------------------


def _finite(x):
    """NaN and infinity become null: JSON has neither, and the browser's parser refuses them."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    return x


def _num(x) -> float:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else 0.0


def _mean(values) -> float | None:
    values = list(values)
    return sum(values) / len(values) if values else None


def _fold(text: str) -> str:
    """Casefolded, every diacritic dropped, đ as d: what a search typed without accents compares."""
    t = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return unicodedata.normalize("NFC", "".join(c for c in t if not unicodedata.combining(c))).casefold()


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def _one(q: dict, name: str, limit: int = 500) -> str | None:
    values = q.get(name)
    if not values:
        return None
    if len(values[-1]) > limit:
        raise ApiError(400, f"{name} is too long")
    return values[-1]


@overload
def _int(value, name: str, default: int, low: int, high: int) -> int: ...
@overload
def _int(value, name: str, default: None, low: int, high: int) -> int | None: ...
def _int(value, name: str, default: int | None, low: int, high: int) -> int | None:
    """A whole number in [low, high] from a query or a body, or ``default`` when it is blank."""
    if value is None or value == "":
        return default
    if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
        raise ApiError(400, f"{name} must be a whole number")
    try:
        n = int(value)
    except (TypeError, ValueError):
        raise ApiError(400, f"{name} must be a whole number") from None
    if not low <= n <= high:
        raise ApiError(400, f"{name} must be between {low} and {high}")
    return n


def _str(value, name: str, limit: int, required: bool = True, multiline: bool = False) -> str:
    if value is None or value == "":
        if required:
            raise ApiError(400, f"{name} is required")
        return ""
    if not isinstance(value, str):
        raise ApiError(400, f"{name} must be text")
    if len(value) > limit:
        raise ApiError(400, f"{name} is longer than {limit} characters")
    if _CONTROL.search(value) or (not multiline and any(c in value for c in "\r\n\t")):
        raise ApiError(400, f"{name} has control characters")
    return value


def _server_url(value) -> str:
    url = _str(value, "server", 500).strip()
    try:
        parts = urlsplit(url)
        _ = parts.port  # raises on a port that isn't a number
    except ValueError:
        raise ApiError(400, "server is not a valid address") from None
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username or parts.password:
        raise ApiError(400, "server must be an http:// or https:// address, e.g. http://localhost:8000/v1")
    if parts.query or parts.fragment or "?" in url or "#" in url:  # a key would ride in it, into job.json
        raise ApiError(400, "server must be a base address without a query or a fragment")
    return url.rstrip("/")


def _id_text(item_id):
    """An item's id as a request names it: text as it is, and a whole number (a benchmark may number its
    items, {"id": 0}) as its digits, since a query string and review.json's keys hold only text."""
    return str(item_id) if isinstance(item_id, int) and not isinstance(item_id, bool) else item_id


def _byte_pos(digits: str) -> int:
    """A position from a Range header, leading zeros and all. Past 18 digits it is beyond any file's end,
    and int() refuses a string of more than 4,300 digits: such a number counts as 10**18."""
    digits = digits.lstrip("0") or "0"
    return int(digits) if len(digits) <= 18 else 10**18


def _count(counts, key: str) -> int:
    """A whole count from a run.json's counts or a metrics.json benchmark, 0 when it is missing or not one."""
    value = counts.get(key) if isinstance(counts, dict) else None
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


COUNTS = ("items", "answered", "errors", "missing")  # a benchmark's and a run's: the page adds them up


def _counts(entry: dict) -> dict:
    """The COUNTS an entry holds (a metrics.json benchmark, run.json's counts), each a whole count, 0 for
    anything else: the page adds them up, and "2" as text would show as "02"."""
    return {k: _count(entry, k) for k in COUNTS if k in entry}


def _only_ours(folder: Path) -> bool:
    """A folder holding nothing but what a job of the web app leaves before its run writes run.json
    (job.json, the lock, temporary files): a run that stopped before its first answer, free to reuse."""
    try:
        return all(p.name in (JOB, LOCK) or p.name.startswith(".") for p in folder.iterdir())
    except OSError:
        return False


def _short(e: Exception) -> str:
    return f"{type(e).__name__}: {e}"[:300]


def _when(meta: dict) -> str:
    return str(meta.get("finished") or meta.get("started") or "")


def is_loopback(host: str) -> bool:
    h = (host or "").strip().strip("[]").lower()
    if h == "localhost" or h.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def _hostname(host_header: str) -> str:
    h = (host_header or "").strip().lower()
    if h.startswith("["):
        return h[1 : h.find("]")] if "]" in h else h
    return h.rsplit(":", 1)[0] if h.count(":") == 1 else h


def check_bind(host: str, token: str | None, tls: bool = False, insecure_http: bool = False) -> None:
    """Refuse to listen beyond this machine without a token, and without TLS unless told so."""
    if not is_loopback(host):
        if not token:
            raise ValueError(
                f"--host {host} makes the app reachable from other machines: give it a token "
                f"(--token-file FILE, or the VIEVAL_TOKEN variable), or keep --host 127.0.0.1 and "
                f"reach it through an SSH tunnel"
            )
        if not tls and not insecure_http:
            raise ValueError(
                f"--host {host} would send the token and every page over the network in clear: serve "
                f"TLS with --tls-cert FILE --tls-key FILE, or say --insecure-http on a network you trust"
            )
    if token is not None and (len(token) < MIN_TOKEN or not token.isprintable() or " " in token):
        raise ValueError(
            f"the token must be at least {MIN_TOKEN} printable characters, without spaces: "
            f'python3 -c "import secrets; print(secrets.token_urlsafe(32))" makes one'
        )


SESSION = "vieval_session"
MIN_TOKEN = 16  # characters: nothing limits how often a token can be tried, so it must be long


def tls_context(cert, key) -> ssl.SSLContext | None:
    """A server TLS context from a certificate chain and its key (PEM files), or None without them."""
    if not cert and not key:
        return None
    if not cert or not key:
        raise ValueError("TLS needs both --tls-cert and --tls-key")
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    try:
        ctx.load_cert_chain(str(cert), str(key))
    except (OSError, ssl.SSLError, ValueError) as e:
        raise ValueError(f"--tls-cert {cert} / --tls-key {key}: {e}") from None
    return ctx


# --- the model servers the page may reach --------------------------------------------------------


@dataclass(frozen=True)
class Registered:
    """An endpoint the operator registered: the page names it, the server holds its key."""

    name: str
    url: str
    key_env: str | None = None  # the environment variable its API key is read from


def _endpoint_url(value, where: str) -> str:
    url = value.strip() if isinstance(value, str) else ""
    try:
        parts = urlsplit(url)
        _ = parts.port  # raises on a port that isn't a number
    except ValueError:
        raise ValueError(f"{where}: {url!r} is not a valid address") from None
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username or parts.password:
        raise ValueError(
            f"{where}: {url!r} must be an http:// or https:// address without credentials, e.g. http://gpu-7:8000/v1"
        )
    if parts.query or parts.fragment or "?" in url or "#" in url:
        raise ValueError(f"{where}: give the base address without a query or a fragment, e.g. http://gpu-7:8000/v1")
    return url.rstrip("/")


def parse_endpoints(pairs=(), file=None, mapping=None) -> dict[str, Registered]:
    """The registry from ``--endpoint NAME=URL`` (repeatable), ``--endpoints FILE.json`` ({"NAME":
    {"url": ..., "key_env": "VAR"}} or {"NAME": "URL"}) and a mapping of the same shape."""
    entries: list[tuple[str, object, str]] = []
    for pair in pairs or ():
        name, sep, url = str(pair).partition("=")
        if not sep:
            raise ValueError(f"--endpoint {pair!r}: write NAME=URL, e.g. gpu=http://gpu-7:8000/v1")
        entries.append((name.strip(), url, "--endpoint"))
    sources = []
    if file:
        try:
            sources.append((json.loads(Path(file).read_text(encoding="utf-8")), f"--endpoints {file}"))
        except (OSError, ValueError, RecursionError) as e:  # not UTF-8 or not JSON; a number of 4,301+ digits
            raise ValueError(f"--endpoints {file}: {type(e).__name__}: {e}") from None
    if mapping:
        sources.append((mapping, "endpoints"))
    for obj, where in sources:
        if not isinstance(obj, dict):
            raise ValueError(f'{where}: write a JSON object of NAME: {{"url": ..., "key_env": ...}}')
        for name, spec in obj.items():
            entries.append((name, spec, where))
    out: dict[str, Registered] = {}
    for name, spec, where in entries:
        if not isinstance(name, str) or not ENDPOINT_NAME.fullmatch(name):
            raise ValueError(f"{where}: endpoint name {name!r}: letters, digits, '.', '_' and '-'")
        if name in out:
            raise ValueError(f"{where}: endpoint {name!r} is registered twice")
        spec = {"url": spec} if isinstance(spec, str) else spec
        if not isinstance(spec, dict) or set(spec) - {"url", "key_env"}:
            raise ValueError(f"{where}: endpoint {name!r} takes a url and an optional key_env")
        key_env = spec.get("key_env")
        if key_env is not None and not (isinstance(key_env, str) and ENV_NAME.fullmatch(key_env)):
            raise ValueError(f"{where}: endpoint {name!r}: key_env must name an environment variable")
        out[name] = Registered(name, _endpoint_url(spec.get("url"), f"{where} {name}"), key_env)
    return out


def _preflight(url: str, guard: str) -> None:
    """Refuse, before any connection, a host that resolves to an address the page may not reach.
    The connection checks again (run._guarded_create_connection): a DNS answer can change."""
    parts = urlsplit(url)
    try:
        infos = socket.getaddrinfo(
            parts.hostname, parts.port or (443 if parts.scheme == "https" else 80), 0, socket.SOCK_STREAM
        )
    except (OSError, UnicodeError):
        return  # unresolvable: the call itself reports it
    for info in infos:
        ip = str(info[4][0])
        why = refusal(ip, guard)
        if why:
            raise ApiError(400, f"{parts.hostname} resolves to {ip}: {why}")


# --- what the pages show -------------------------------------------------------------------------


@dataclass
class BenchRef:
    """A benchmark folder the app knows: under --bench, or named by a run's run.json."""

    key: str
    folder: Path
    bench: Benchmark
    listed: bool = False
    used_by: list = field(default_factory=list)

    @property
    def text_only(self) -> bool:
        return (self.bench.card.get("prepared_from") or {}).get("media") is False


def _bench_key(name: str, folder: Path) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-") or "bench"
    digest = hashlib.sha1(str(folder).encode("utf-8"), usedforsecurity=False).hexdigest()  # a name, not a secret
    return f"{slug[:40]}-{digest[:6]}"


def _bench_folders(d: Path) -> list[Path]:
    """One benchmark folder, or every benchmark folder one level under ``d``."""
    if (d / CARD).is_file():
        return [d]
    try:
        return sorted(c for c in d.iterdir() if not c.name.startswith(".") and c.is_dir() and (c / CARD).is_file())
    except OSError:
        return []


def _media_url(ref: BenchRef | None, rel) -> str | None:
    if ref is None or not isinstance(rel, str) or not rel:
        return None
    return f"/media/{quote(ref.key, safe='')}/{quote(rel, safe='/')}"


def _missing(ref: BenchRef | None, rel) -> bool:
    """A clip the item names that is not on disk under the benchmark's media folder."""
    if ref is None or not isinstance(rel, str) or not rel:
        return False
    try:
        return not ref.bench.media_path(rel).is_file()
    except (ValueError, OSError):
        return True


def _media_rel(rel: str) -> str:
    """A media path as /media compares it: dot segments resolved (a browser drops a "./"), NFC."""
    return unicodedata.normalize("NFC", posixpath.normpath(rel))


def _media_refs(bench: Benchmark) -> frozenset:
    out: set[str] = set()
    try:
        splits = bench.splits()
    except (OSError, ValueError):
        return frozenset()
    for split in splits:
        try:
            rows = read_jsonl(bench.split_file(split))
        except (OSError, ValueError, RecursionError):
            continue  # a missing or damaged split names nothing
        for it in rows:
            if not isinstance(it, dict):
                continue
            images = it.get("image") or []
            for rel in [images] if isinstance(images, str) else images if isinstance(images, list) else []:
                if isinstance(rel, str) and rel:
                    out.add(_media_rel(rel))
            if isinstance(it.get("video"), str) and it["video"]:
                out.add(_media_rel(it["video"]))
    return frozenset(out)


def _item_row(s: dict, it: dict, rec: dict, ref: BenchRef | None) -> dict:
    """One answer as the pages show it: the item, the model's answer, its scores and flags."""
    images = it.get("image") or []
    images = [images] if isinstance(images, str) else [x for x in images if isinstance(x, str)]
    video = it.get("video") if isinstance(it.get("video"), str) else None
    answers = [str(a) for a in it.get("answers") or []] if isinstance(it.get("answers"), list) else []
    question = str(it.get("question") or "")
    pred = rec.get("prediction") if isinstance(rec.get("prediction"), str) else None
    answered = bool(s.get("answered"))
    scored = s.get("scored", True) is not False  # the item has a reference
    graded = scored and answered and s.get("fair") is not None  # and an answer: it has a score
    official, fair = (_num(s.get("official")), _num(s.get("fair"))) if graded else (None, None)
    rank, why = review_why({**s, "official": official, "fair": fair, "scored": scored, "answered": answered})
    hay = "\n".join([str(s.get("id")), question, *answers, pred or ""])
    meta = (
        s.get("meta") if isinstance(s.get("meta"), dict) else it.get("meta") if isinstance(it.get("meta"), dict) else {}
    )
    return {
        "benchmark": s.get("benchmark"),
        "id": s.get("id"),
        "task": s.get("task"),
        "question": question,
        "answers": answers,
        "choices": it.get("choices") if isinstance(it.get("choices"), dict) else None,
        "images": [u for u in (_media_url(ref, r) for r in images) if u],
        "video": _media_url(ref, video),
        "video_missing": False,
        "video_path": video,  # video_missing: checked when shown (_public)
        "prediction": pred,
        "error": rec.get("error"),
        "official": official,
        "fair": fair,
        "answered": answered,
        "scored": scored,
        "valid": s.get("valid"),
        "parsed": s.get("parsed"),
        "diacritic_only": bool(s.get("diacritic_only")),
        "lang_ref": s.get("lang_ref"),
        "lang_answer": s.get("lang_answer"),
        "leaks": list(s.get("leaks") or []),
        "untranslated": list(s.get("untranslated") or []),
        "finish_reason": s.get("finish_reason"),
        "compliant": s.get("compliant"),
        "latency_s": s.get("latency_s"),
        "completion_tokens": s.get("completion_tokens"),
        "meta": meta,
        "rank": rank,
        "why": why,
        "_hay": _fold(hay),
        "_hay_nfc": _nfc(hay),
        "_ladder": s.get("ladder"),
        "_it": it,
        "_rec": rec,
        "_ref": ref,
    }


def _public(row: dict) -> dict:
    """A row as the API returns it; whether its clip is on disk is checked now, so a clip copied in
    after the server started shows up without a restart."""
    out = {k: v for k, v in row.items() if not k.startswith("_")}
    out["video_missing"] = _missing(row.get("_ref"), row.get("video_path"))
    return out


def _graded(row: dict) -> bool:
    """An answered item with a reference: it has a score (a failed call has none)."""
    return row.get("scored", True) is not False and row["answered"] and row.get("fair") is not None


def _right(row: dict) -> bool:
    return _graded(row) and row["fair"] >= RIGHT


def _status(row: dict, status: str) -> bool:
    scored = row.get("scored", True) is not False
    if status == "wrong":
        return _graded(row) and not _right(row)
    if status == "right":
        return _right(row)
    if status == "differ":
        return _graded(row) and abs(row["official"] - row["fair"]) > 1e-9
    if status == "diacritics":
        return row["diacritic_only"]
    if status == "language":
        return bool(row["leaks"]) or (row["lang_ref"] == "vi" and row["lang_answer"] in ("mixed", "en", "other"))
    if status == "unparsed":
        return row["answered"] and row["parsed"] is False
    if status == "invalid":
        return row["answered"] and row.get("valid") is False
    if status == "unscored":
        return not scored
    if status == "noanswer":
        return not row["answered"]
    return True


def _matcher(text: str):
    """Typed without accents, the search ignores them ("hoa binh" finds "Hòa Bình"); with accents, it doesn't."""
    exact, folded = _nfc(text), _fold(text)
    if folded == exact:
        return lambda row: folded in row["_hay"]
    return lambda row: exact in row["_hay_nfc"]


def _slices(scores: list[dict]) -> dict:
    """Fair and official score per value of every item meta field, benchmark by benchmark."""
    acc: dict = {}
    counts: dict = {}
    for s in scores:
        bench = s.get("benchmark")
        counts[bench] = counts.get(bench, 0) + 1
        for k, v in (s.get("meta") or {}).items():
            if isinstance(v, (str, int, float, bool)):
                acc.setdefault(bench, {}).setdefault(str(k), {}).setdefault(str(v), []).append(s)
    out = {}
    for bench, fields in acc.items():
        res = []
        for k, values in sorted(fields.items()):
            if not 2 <= len(values) <= 60 or len(values) >= counts[bench]:
                continue  # one value says nothing; a value per item is an id, not a slice
            vals = []
            for v, ss in values.items():
                sc = [s for s in ss if s.get("fair") is not None and s.get("answered", True)]
                closed = [s for s in ss if s.get("parsed") is not None and s.get("answered")]
                vals.append(
                    {
                        "value": v,
                        "n": len(ss),
                        "scored": len(sc),
                        "fair": _mean(_num(s.get("fair")) for s in sc),
                        "official": _mean(_num(s.get("official")) for s in sc),
                        "parsed": _mean(float(bool(s.get("parsed"))) for s in closed),
                    }
                )
            vals.sort(key=lambda x: (-x["n"], x["value"]))
            res.append({"field": k, "values": vals})
        out[bench] = res
    return out


def _measures(b: dict | None) -> dict | None:
    """The numbers a benchmark without references still has, for the leaderboard and compare."""
    if not isinstance(b, dict):
        return None
    f, lg, lat = b.get("format") or {}, b.get("language") or {}, b.get("latency") or {}
    return {
        "answered": b.get("answered"),
        "items": b.get("items"),
        "parsed": f.get("parsed"),
        "valid": f.get("valid"),
        "as_asked": lg.get("as_asked"),
        "cut": f.get("cut_by_max_tokens"),
        "p50_s": lat.get("p50_s"),
        "errors": b.get("errors"),
    }


def _flip(item_id, x: dict, y: dict) -> dict:
    """One item two runs scored differently: its question and media, and each run's answer."""
    return {
        "id": item_id,
        "task": x["task"],
        "question": x["question"] or y["question"],
        "answers": x["answers"] or y["answers"],
        "choices": x["choices"] or y["choices"],
        "images": x["images"] or y["images"],
        "video": x["video"] or y["video"],
        "video_missing": _missing(x["_ref"] or y["_ref"], x["video_path"] or y["video_path"]),
        "a_answer": x["prediction"],
        "b_answer": y["prediction"],
        "a_error": x["error"],
        "b_error": y["error"],
        "a_fair": x["fair"],
        "b_fair": y["fair"],
    }


def _compare_rows(a: Run, b: Run) -> list[dict]:
    out = []
    for c in compare(a, b):
        name = c["benchmark"]
        sa, sb = a.item_scores(name), b.item_scores(name)
        ids = set(sa) & set(sb)
        title = (a.bench(name) or {}).get("title") or (b.bench(name) or {}).get("title") or name
        out.append(
            {
                **c,
                "title": title,
                "a_mean": _mean(sa[i] for i in ids),
                "b_mean": _mean(sb[i] for i in ids),
                "a_items": len(sa),
                "b_items": len(sb),
            }
        )
    return out


class _Tally:
    """A reader's verdicts. On scored answers: how often the reader agrees with the fair score. On
    answers without a reference, the reader's verdict is the only one: how many the reader finds right."""

    def __init__(self):
        self.d = {
            "reviewed": 0,
            "dung": 0,
            "sai": 0,
            "kho_hieu": 0,
            "judged": 0,
            "agree": 0,
            "human_right_auto_wrong": 0,
            "human_wrong_auto_right": 0,
            "unscored_judged": 0,
            "unscored_right": 0,
        }

    def add(self, verdict: str, row: dict) -> None:
        d = self.d
        d["reviewed"] += 1
        d[verdict] += 1
        if verdict == "kho_hieu":
            return
        human = verdict == "dung"
        if row.get("scored", True) is False:
            d["unscored_judged"] += 1
            d["unscored_right"] += human
            return
        auto = _right(row)
        d["judged"] += 1
        d["agree"] += human == auto
        d["human_right_auto_wrong"] += human and not auto
        d["human_wrong_auto_right"] += auto and not human

    def view(self) -> dict:
        d = self.d
        return {
            **d,
            "agreement": d["agree"] / d["judged"] if d["judged"] else None,
            "reader_right": d["unscored_right"] / d["unscored_judged"] if d["unscored_judged"] else None,
        }


@dataclass
class Job:
    """A run or a scoring in a background thread; the page polls its progress."""

    kind: str  # "run" or "score"
    run: str
    path: Path
    planned: frozenset = frozenset()  # (benchmark, item id) pairs a run will answer
    id: str = field(default_factory=lambda: secrets.token_hex(6))
    status: str = "queued"  # queued, running, scoring; then done, failed, stopped or interrupted
    message: str = ""
    created: str = field(default_factory=utc_now)
    finished: str | None = None
    stop: threading.Event = field(default_factory=threading.Event)
    log: deque = field(default_factory=lambda: deque(maxlen=20))
    args: dict = field(default_factory=dict)  # how it was asked for (a run's form, never a key): enough to ask again
    by: dict = field(default_factory=dict)  # who asked: the client's address, and the user when --user-header names one
    resumed_from: str | None = None  # the interrupted job this one resumes (serve --resume-jobs)
    interrupting: bool = False  # the server is stopping: the job ends "interrupted", not "stopped"
    ended: bool = False  # its end is written: job.json, the audit log
    thread: threading.Thread | None = field(default=None, repr=False, compare=False)

    @property
    def active(self) -> bool:
        return self.status in ACTIVE

    def record(self) -> dict:
        """What job.json holds: the state and the form, never a key or a token."""
        return {
            "format": FORMAT,
            "vieval": __version__,
            "id": self.id,
            "kind": self.kind,
            "run": self.run,
            "status": self.status,
            "message": self.message,
            "created": self.created,
            "finished": self.finished,
            "args": self.args,
            "by": self.by,
            "resumed_from": self.resumed_from,
            "host": socket.gethostname(),
            "pid": os.getpid(),
        }


class App:
    """The state behind the API: the runs folder, the benchmark folders, caches, jobs and reviews."""

    def __init__(
        self,
        runs_dir,
        bench_dirs=(),
        token: str | None = None,
        endpoints: dict[str, Registered] | None = None,
        user_header: str | None = None,
        cache_mb: float = CACHE_MB,
        max_base64: int = MAX_BASE64,
        max_jobs: int = MAX_JOBS,
    ):
        self.runs_dir = Path(runs_dir).resolve()
        self.max_jobs = max_jobs
        self.bench_dirs = [Path(b).resolve() for b in bench_dirs]
        self.token = token or None
        self.endpoints = dict(endpoints or {})
        self.user_header = user_header or None  # a header a trusted proxy sets; without it, no user is named
        self._request = threading.local()  # who is asking, in the thread that answers them
        self._audit_lock = threading.Lock()
        self.closing = False  # set when the server stops: no new job starts
        self._job_io = threading.RLock()  # a job's status changes, its end and its job.json writes, in order
        self.cache = Cache(max_bytes=int(cache_mb * MB))
        self.max_base64 = max_base64  # serve --max-base64-mb, in bytes: for the runs the page starts
        self.lock = threading.RLock()
        self.jobs: dict[str, Job] = {}
        self._review_locks: dict[Path, threading.Lock] = {}
        self._registry: tuple[dict, dict] | None = None
        self._registry_at = 0.0

    # --- access ------------------------------------------------------------------------------------

    @property
    def session(self) -> str | None:
        """The cookie value a browser holds once it has shown the token: derived from it, so the
        cookie is never the token itself (and changing the token signs everyone out)."""
        if self.token is None:
            return None
        return hmac.new(self.token.encode("utf-8"), b"vieval-session-v1", hashlib.sha256).hexdigest()

    def _same(self, got: str, want: str | None) -> bool:
        return bool(got) and want is not None and hmac.compare_digest(got.encode("utf-8"), want.encode("utf-8"))

    def identify(self, headers, client: str | None) -> dict:
        """Who sends the request this thread answers: the client's address, and a user only from the
        header ``--user-header`` names (a reverse proxy that authenticates sets it). Without that flag
        no header names a user: any client could send one."""
        claimed = None
        if self.user_header:
            value = unicodedata.normalize("NFC", (headers.get(self.user_header) or "").strip())
            claimed = value if USER.fullmatch(value) else None
        who = {"client": client, "user": None}
        self._request.who, self._request.claimed = who, claimed
        return who

    def admit(self) -> None:
        """The request passed the access check: from now on the user the trusted header names counts
        (in the access log and the audit log). Before it, no header names anyone."""
        who = getattr(self._request, "who", None)
        if who is not None:
            who["user"] = getattr(self._request, "claimed", None)

    def who(self) -> dict:
        """The identity of the request this thread answers; the server itself outside a request."""
        return dict(getattr(self._request, "who", None) or {"client": None, "user": None})

    def audit(self, event: str, by: dict | None = None, **values) -> None:
        """One line in the runs folder's audit log (and in the server's log): what happened, when,
        and who asked. Never a token, a key or a reviewer's note."""
        record = {"ts": utc_now(), "event": event, **(by if by is not None else self.who()), **values}
        audit_log.info("%s %s", event, values.get("run", ""), extra=logs.fields(**record))
        line = json.dumps(record, ensure_ascii=False, default=str) + "\n"
        try:
            with self._audit_lock, open(self.runs_dir / AUDIT, "a", encoding="utf-8") as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())
        except OSError:
            log.exception("could not append to %s", self.runs_dir / AUDIT)

    def authorize(self, headers, query: dict, method: str, page: bool = False) -> str | None:
        """None when the request may go on; "exchange" for the page opened with a valid ?token=
        (answer with the cookie and a redirect to the clean address). Raises ApiError otherwise."""
        host = headers.get("Host") or ""
        grant = None
        if self.token is None:
            if not is_loopback(_hostname(host)):
                raise ApiError(403, "this server answers only on a loopback address (127.0.0.1 or localhost)")
        elif page and "token" in query and method in ("GET", "HEAD"):
            if not self._same((query.get("token") or [""])[-1], self.token):
                raise ApiError(401, "this token is not the server's")
            grant = "exchange"
        else:
            auth = headers.get("Authorization") or ""
            bearer = auth[7:].strip() if auth[:7].lower() == "bearer " else ""
            try:
                jar = SimpleCookie(headers.get("Cookie") or "")
            except CookieError:
                jar = SimpleCookie()
            cookie = jar[SESSION].value if SESSION in jar else ""
            if not (self._same(bearer, self.token) or self._same(cookie, self.session)):
                raise ApiError(
                    401,
                    "this server needs its token: open the page once as /?token=<your token>; "
                    "the browser then keeps a cookie",
                )
        if method == "POST":
            origin = headers.get("Origin")
            if origin is not None and (origin == "null" or urlsplit(origin).netloc.lower() != host.lower()):
                raise ApiError(403, "cross-origin request refused")
        return grant

    # --- runs --------------------------------------------------------------------------------------

    def run_dirs(self) -> dict[str, Path]:
        try:
            children = sorted(self.runs_dir.iterdir())
        except OSError:
            return {}
        return {p.name: p for p in children if not p.name.startswith(".") and p.is_dir() and (p / "run.json").is_file()}

    def run_path(self, name: str) -> Path:
        path = self.run_dirs().get(name)
        if path is None:
            raise ApiError(404, f"no run named {name!r}")
        return path

    def _raw(self, kind: str, path: Path):
        return self.cache.get((kind, path), [path / f"{kind}.json"], lambda: _read_json(path / f"{kind}.json"))

    def format_error(self, path: Path) -> str | None:
        """A run whose run.json or metrics.json a newer vieval wrote: shown as such, never misread."""
        return next(
            (e for e in (_newer(self._raw(k, path), path / f"{k}.json") for k in ("run", "metrics")) if e), None
        )

    def meta(self, path: Path) -> dict:
        m = self._raw("run", path)
        return m if isinstance(m, dict) and not _newer(m, path) else {}

    def planned(self, path: Path) -> list[dict]:
        """run.json's benchmarks, each an object naming its benchmark by text: every page that finds a
        benchmark's folder reads every run's, so one written otherwise (a number, a list for a name) must
        cost that run its benchmarks, never the other pages."""
        entries = self.meta(path).get("benchmarks")
        return (
            [b for b in entries if isinstance(b, dict) and isinstance(b.get("name"), str)]
            if isinstance(entries, list)
            else []
        )

    def metrics(self, path: Path) -> dict | None:
        """metrics.json, its benchmarks the entries a scoring writes (an object naming its benchmark by
        text, its primary score, format, language and latency objects): the leaderboard reads every run's,
        so another's must cost that run the entry, never the page."""
        m = self._raw("metrics", path)
        if not (isinstance(m, dict) and isinstance(m.get("benchmarks"), list)) or _newer(m, path):
            return None
        usable = [
            b
            for b in m["benchmarks"]
            if isinstance(b, dict)
            and isinstance(b.get("benchmark"), str)
            and all(isinstance(b.get(k) or {}, dict) for k in ("primary", "format", "language", "latency"))
        ]
        return m if len(usable) == len(m["benchmarks"]) else {**m, "benchmarks": usable}

    def scores(self, path: Path) -> list[dict]:
        f = path / "scores.jsonl"
        return self.cache.get(("scores", path), [f], lambda: [s for s in _read_jsonl(f) if _score_row(s)])

    def predictions(self, path: Path) -> dict:
        f = path / "predictions.jsonl"
        return self.cache.get(("preds", path), [f], lambda: read_predictions(f))

    def gap_kinds(self, path: Path, b: dict) -> dict:
        """Why a benchmark's failed items failed, by ``error_kind`` ({"media": 12}): from its metrics, or,
        for metrics scored before they held it, counted in predictions.jsonl (only when some failed)."""
        kinds = b.get("error_kinds")
        if isinstance(kinds, dict):  # whole positive counts only: the page adds them up
            return {str(k): n for k, n in kinds.items() if isinstance(n, int) and not isinstance(n, bool) and n > 0}
        if not _count(b, "errors"):
            return {}
        # Counted once a run and kept small: the leaderboard asks this of every older incomplete run.
        files = [path / "predictions.jsonl", path / "scores.jsonl"]
        return self.cache.get(("kinds", path), files, lambda: _kinds_by_bench(*files)).get(b.get("benchmark"), {})

    def status(self, name: str, path: Path) -> str:
        job = self.active_job(name)
        if job:
            return job.status
        if self.format_error(path):
            return "newer"  # written by a newer vieval: upgrade to read it
        if lock_holder(path):
            return "running"  # a `vieval run` or `score` works in it now
        meta, metrics = self.meta(path), self.metrics(path)
        if meta.get("status") in ("running", "interrupted"):
            return "interrupted"  # stopped mid-way (Ctrl-C, a restart, a crash): asking again resumes it
        if meta.get("status") == "incomplete":
            return "incomplete"  # some items have no answer: failed calls, or never asked
        if metrics is None:
            return "unscored"
        if not meta.get("finished"):
            return "unfinished"
        if self.answers_changed(path, metrics):
            return "stale"  # the answers changed since the last scoring
        if metrics.get("status") == "incomplete":
            return "incomplete"
        return "done"

    def answers_changed(self, path: Path, metrics: dict) -> bool:
        """Whether predictions.jsonl changed since ``metrics`` were scored, by content: the SHA-256 the
        scoring recorded, hashed again only when the file changes. Never by file times: a run copied to
        another machine gets fresh ones. Metrics from before the digest compare counts: the items with an
        answer and those with a failed call, against what the scoring counted. Either way an answers file
        that cannot be read has changed: the leaderboard asks this of every finished run."""
        pred = path / "predictions.jsonl"
        want = metrics.get("predictions_sha256")
        if isinstance(want, str):
            got = self.cache.get(("answers_sha256", path), [pred], lambda: _digest(pred))
            return got != want
        scored = [b for b in metrics.get("benchmarks") or [] if isinstance(b, dict)]
        counted = {k: sum(_count(b, k) for b in scored) for k in ("answered", "errors")}
        items = {(s.get("benchmark"), s.get("id")) for s in self.scores(path)}  # only what the scoring had
        try:
            answers = self.predictions(path)
        except (OSError, TypeError, ValueError, RecursionError):  # as _kinds_by_bench: a folder or no permission
            return True  # (run.py's reader skips a damaged line itself, as `vieval score` does)
        now = {"answered": 0, "errors": 0}
        for key, rec in answers.items():
            if key in items:
                now["errors" if rec.get("error") else "answered"] += 1
        return now != counted

    def run_obj(self, name: str) -> Run:
        path = self.run_path(name)
        newer = self.format_error(path)
        if newer:
            raise ApiError(409, newer)
        metrics = self.metrics(path)
        if metrics is None:
            raise ApiError(409, f"run {name!r} has no scores yet: score it first")
        return Run(path=path, metrics=metrics, scores=self.scores(path), meta=self.meta(path))

    # --- benchmarks --------------------------------------------------------------------------------

    def registry(self) -> dict[str, BenchRef]:
        return self._snapshot()[0]

    def _snapshot(self) -> tuple[dict, dict]:
        with self.lock:
            if self._registry is not None and time.monotonic() - self._registry_at < 1.0:
                return self._registry
        by_folder: dict[Path, BenchRef] = {}

        def add(folder: Path, listed: bool = False, run: str | None = None) -> None:
            folder = folder.resolve()
            ref = by_folder.get(folder)
            if ref is None:
                try:
                    bench = self.cache.get(("bench", folder), [folder / CARD], lambda: load_benchmark(folder))
                except (OSError, ValueError, RecursionError):
                    return  # an unreadable card (not JSON, nested too deep): left out until it is fixed
                if not isinstance(bench.name, str):
                    return  # a card naming its benchmark otherwise ({"name": 2024}): it has no key, left out too
                try:
                    for split in bench.splits():
                        bench.split_file(split)
                except (OSError, ValueError, TypeError, AttributeError):
                    return  # a split outside the folder (CardError), or splits the card does not name right: left out
                ref = by_folder[folder] = BenchRef(key=_bench_key(bench.name, folder), folder=folder, bench=bench)
            ref.listed = ref.listed or listed
            if run and run not in ref.used_by:
                ref.used_by.append(run)

        for d in self.bench_dirs:
            for folder in _bench_folders(d):
                add(folder, listed=True)
        for name, path in self.run_dirs().items():
            for b in self.planned(path):
                located = self._locate(b, by_folder)
                if located is not None:
                    add(located, run=name)
        snap = ({ref.key: ref for ref in by_folder.values()}, by_folder)
        with self.lock:
            self._registry, self._registry_at = snap, time.monotonic()
        return snap

    def _locate(self, b: dict, known: dict) -> Path | None:
        """The folder a run's benchmark is in: the path in run.json, else a --bench folder of that name."""
        raw = b.get("path")
        if isinstance(raw, str) and raw:
            p = Path(raw)
            for cand in [p] if p.is_absolute() else [Path.cwd() / p, self.runs_dir.parent / p]:
                if (cand / CARD).is_file() or (cand / f"{b.get('split')}.jsonl").is_file():
                    return cand.resolve()
        name = b.get("name")
        return next((folder for folder, ref in known.items() if ref.listed and ref.bench.name == name), None)

    def bench_for(self, b: dict) -> BenchRef | None:
        _, by_folder = self._snapshot()
        folder = self._locate(b, by_folder)
        return by_folder.get(folder) if folder is not None else None

    def items(self, ref: BenchRef, split, limit, seed) -> list[dict]:
        f = ref.bench.split_file(split) if split else ref.folder / "-"
        return self.cache.get(
            ("items", ref.folder, split, limit, seed),
            [f, ref.folder / CARD],
            lambda: ref.bench.items(split, limit=limit, seed=seed),
        )

    def media_refs(self, ref: BenchRef) -> frozenset:
        """Every image and clip the benchmark's items name, in every split: all /media serves of it."""
        files = [ref.bench.split_file(s) for s in ref.bench.splits()]
        return self.cache.get(("media", ref.folder), [ref.folder / CARD, *files], lambda: _media_refs(ref.bench))

    def health(self) -> tuple[int, str]:
        """For a load balancer or a container's health check: ok, stopping, or unavailable (the runs
        folder cannot be written). Nothing about the runs, the version or the host."""
        if self.closing:
            return 503, "stopping"
        if not (self.runs_dir.is_dir() and os.access(self.runs_dir, os.W_OK)):
            return 503, "unavailable"
        return 200, "ok"

    def split_size(self, ref: BenchRef, split: str) -> int | None:
        info = (ref.bench.card.get("splits") or {}).get(split) or {}
        if isinstance(info, dict) and isinstance(info.get("items"), int):
            return info["items"]
        f = ref.bench.split_file(split)
        return self.cache.get(("lines", f), [f], lambda: _count_lines(f))

    # --- a run's answers, joined with their items --------------------------------------------------

    def rows(self, name: str) -> dict:
        path = self.run_path(name)
        plan = [(b, self.bench_for(b)) for b in self.planned(path)]
        deps = [path / "run.json", path / "scores.jsonl", path / "predictions.jsonl"]
        for b, ref in plan:
            if ref is not None:
                deps += [ref.folder / CARD, ref.bench.split_file(str(b.get("split")))]
        return self.cache.get(("rows", path), deps, lambda: self._join(path, plan))

    def _join(self, path: Path, plan) -> dict:
        items = {}
        for b, ref in plan:
            found = {}
            if ref is not None:
                try:
                    found = {
                        it.get("id"): it for it in self.items(ref, b.get("split"), b.get("limit"), b.get("seed", 2026))
                    }
                except (OSError, ValueError, KeyError, TypeError, RecursionError):
                    found = {}  # a split it cannot read: the answers show without their questions
            items[b.get("name")] = (ref, found)
        preds = self.predictions(path)
        rows: list[dict] = []
        index: dict[tuple, int] = {}
        for s in self.scores(path):
            key = (s.get("benchmark"), s.get("id"))
            ref, found = items.get(key[0], (None, {}))
            index[(key[0], _id_text(key[1]))] = len(rows)  # how the page and review.json name the item
            rows.append(_item_row(s, found.get(key[1]) or {}, preds.get(key) or {}, ref))
        return {"rows": rows, "index": index, "benches": [b.get("name") for b, _ in plan]}

    def slices(self, path: Path) -> dict:
        return self.cache.get(("slices", path), [path / "scores.jsonl"], lambda: _slices(self.scores(path)))

    # --- reviews -----------------------------------------------------------------------------------

    def review(self, path: Path) -> dict:
        f = path / REVIEW

        def load():
            if not f.exists():
                return {"verdicts": {}}
            obj = _read_json(f)
            if _newer(obj, f):
                return {"verdicts": {}, "unreadable": True, "newer": _newer(obj, f)}
            verdicts = obj.get("verdicts") if isinstance(obj, dict) else None
            return {"verdicts": verdicts} if isinstance(verdicts, dict) else {"verdicts": {}, "unreadable": True}

        return self.cache.get(("review", path), [f], load)

    def tally(self, name: str) -> dict:
        path = self.run_path(name)
        data = self.rows(name)
        total = _Tally()
        per: dict[str, _Tally] = {}
        for bench, entries in self.review(path)["verdicts"].items():
            if not isinstance(entries, dict):
                continue
            for item_id, v in entries.items():
                i = data["index"].get((bench, item_id))
                verdict = v.get("verdict") if isinstance(v, dict) else None
                if i is None or verdict not in VERDICTS:
                    continue
                total.add(verdict, data["rows"][i])
                per.setdefault(bench, _Tally()).add(verdict, data["rows"][i])
        return {
            **total.view(),
            "answered": sum(r["answered"] for r in data["rows"]),
            "by_benchmark": {b: t.view() for b, t in per.items()},
        }

    def _review_lock(self, path: Path) -> threading.Lock:
        with self.lock:
            return self._review_locks.setdefault(path, threading.Lock())

    # --- jobs --------------------------------------------------------------------------------------

    def active_job(self, run: str) -> Job | None:
        with self.lock:
            return next((j for j in self.jobs.values() if j.run == run and j.active), None)

    def job_view(self, job: Job) -> dict:
        answered = errors = 0
        total = len(job.planned)
        if job.kind == "run" and job.planned:
            preds = self.predictions(job.path)
            for key in job.planned:
                rec = preds.get(key)
                if rec is not None:
                    if rec.get("error") is None:
                        answered += 1
                    else:
                        errors += 1
        elif job.kind == "run":  # a job read back at start: the counts its run.json last wrote
            counts = self.meta(job.path).get("counts")
            total, answered, errors = (_count(counts, k) for k in ("items", "answered", "errors"))
        return {
            "id": job.id,
            "kind": job.kind,
            "run": job.run,
            "status": job.status,
            "message": job.message,
            "created": job.created,
            "finished": job.finished,
            "total": total,
            "answered": answered,
            "errors": errors,
            "log": list(job.log),
            "resumed_from": job.resumed_from,
        }

    def _launch(self, job: Job, work) -> tuple[int, dict]:
        with self.lock:
            if self.closing:
                raise ApiError(503, "the server is stopping; start the job again once it is back")
            if self.active_job(job.run):
                raise ApiError(409, f"run {job.run!r} is already being worked on")
            if sum(j.active for j in self.jobs.values()) >= self.max_jobs:
                raise ApiError(429, f"{self.max_jobs} jobs are already going; wait for one to finish")
            done = [j.id for j in self.jobs.values() if not j.active]
            for old in done[:-20]:
                del self.jobs[old]
            # Registered, written, audited and started under the lock: shutdown() never finds a job
            # without its thread, and job.start is in the audit log before anything the job writes.
            job.by = job.by or self.who()
            self.jobs[job.id] = job
            try:
                self._save(job)
                extra = {"resumed_from": job.resumed_from} if job.resumed_from else {}
                self.audit("job.start", by=job.by, job=job.id, kind=job.kind, run=job.run, args=job.args, **extra)
                job.thread = threading.Thread(
                    target=self._work, args=(job, work), name=f"vieval-job-{job.id}", daemon=True
                )
                job.thread.start()
            except BaseException:
                self.jobs.pop(job.id, None)
                raise
        log.info("job %s: %s %s started", job.id, job.kind, job.run)
        return 202, {"job": self.job_view(job)}

    def _save(self, job: Job, record: dict | None = None) -> None:
        """Write job.json, whole; a failure to write it is logged, never the job's failure."""
        with self._job_io:
            try:
                job.path.mkdir(parents=True, exist_ok=True)
                atomic_write_json(job.path / JOB, record or job.record())
            except OSError:
                log.exception("could not write %s", job.path / JOB)

    def _set(self, job: Job, status: str) -> None:
        """A job's next step (running, scoring), on the page and in job.json; none once it has ended."""
        with self._job_io:
            if job.ended:
                return
            job.status = status
            self._save(job)

    def _end(self, job: Job, status: str, message: str) -> None:
        """Write a job's end once (job.json, then the audit log), and only then let the page see it:
        until it is written the job still holds its run, so a new job of the same run cannot start
        and have its job.json replaced by this one's."""
        with self._job_io:
            if job.ended:
                return
            job.ended = True
            job.finished = job.finished or utc_now()
            self._save(job, {**job.record(), "status": status, "message": message})
        self.audit("job.end", by=job.by, job=job.id, kind=job.kind, run=job.run, status=status, message=message)
        job.status, job.message = status, message
        log.info("job %s: %s %s %s", job.id, job.kind, job.run, status)

    def _work(self, job: Job, work) -> None:
        status, message = "failed", "the job ended without a result"
        try:
            work(job)
            status, message = "done", ""
        except RunStopped as e:
            if job.interrupting:
                status = "interrupted"
                message = "the server stopped; it resumes with serve --resume-jobs, or start it again"
            else:
                status, message = ("stopped" if job.stop.is_set() else "failed"), str(e)
        except Locked as e:
            status, message = "failed", f"run {job.run!r} is in use by {describe(e.holder)}"
        except Exception as e:  # recorded on the job: the page shows it; the server log has the trace
            status, message = "failed", _short(e)
            log.exception("job %s (%s %s) failed", job.id, job.kind, job.run)
        finally:
            self.cache.drop(job.path)
            with self.lock:
                self._registry = None
            self._end(job, status, message)

    # --- the jobs a stopped server left, and stopping this one's -----------------------------------

    def recover(self, resume: bool = False) -> list[Job]:
        """The jobs a previous server left unfinished: job.json says queued, running or scoring (that
        server died) or interrupted (it stopped cleanly), and no live process holds the run folder.
        Each is listed on the page as interrupted and reported in the log; with ``resume`` each starts
        again where it stopped, with the form that asked for it. Returns the interrupted jobs."""
        try:
            folders = sorted(p for p in self.runs_dir.iterdir() if p.is_dir() and (p / JOB).is_file())
        except OSError:
            return []
        found = []
        for folder in folders:
            try:
                job = self._recovered(folder)
            except Exception:  # a damaged job.json is reported, and never keeps the server from starting
                log.exception("%s: could not read the job it holds; left as it is", folder / JOB)
                continue
            if job is None:
                continue
            with self.lock:
                self.jobs[job.id] = job
            found.append(job)
            log.warning(
                "job %s (%s %s) was interrupted: %s",
                job.id,
                job.kind,
                job.run,
                "resuming it" if resume else "serve --resume-jobs resumes it, or start it again from the page",
            )
        if resume:
            for job in found:
                self._resume(job)
        return found

    def _recovered(self, folder: Path) -> Job | None:
        """The interrupted job a run folder's job.json describes, or None (no job, a job that ended, a
        newer format, a folder another live process holds)."""
        f = folder / JOB
        obj = _read_json(f)
        newer = _newer(obj, f)
        if newer:
            log.warning("%s; it is left as it is", newer)
            return None
        if not isinstance(obj, dict) or obj.get("kind") not in ("run", "score"):
            return None
        if obj.get("status") not in (*ACTIVE, "interrupted"):
            return None
        holder = lock_holder(folder)
        if holder:
            log.info("job %s: %s is in use by %s; left to it", obj.get("id"), folder.name, describe(holder))
            return None
        args, by = obj.get("args"), obj.get("by")
        job = Job(
            kind=obj["kind"],
            run=folder.name,
            path=folder,
            id=str(obj.get("id") or secrets.token_hex(6)),
            status="interrupted",
            message=str(obj.get("message") or ""),
            created=str(obj.get("created") or utc_now()),
            finished=obj.get("finished") or utc_now(),
            args=args if isinstance(args, dict) else {},
            by=by if isinstance(by, dict) else {},
            resumed_from=obj.get("resumed_from"),
            ended=True,
        )
        if obj.get("status") != "interrupted":  # its server died without a word: say so, once
            job.message = f"the server stopped while this job was {obj.get('status')}"
            self._save(job)
            self.audit(
                "job.end", by=job.by, job=job.id, kind=job.kind, run=job.run, status=job.status, message=job.message
            )
        return job

    def _resume(self, old: Job) -> None:
        """Start an interrupted job again with the form that asked for it, every check of the page
        included (the benchmarks still there, the endpoint still registered, the settings unchanged)."""
        self._request.who = {"client": old.by.get("client"), "user": old.by.get("user")}
        try:
            if old.kind == "run":
                args = dict(old.args)
                args["name"] = old.run  # the folder job.json is in, whatever its form says
                args["model"] = args.get("model") or self.meta(old.path).get("model")  # the model it answered with
                self.post_runs({}, args, resumed_from=old.id)
            else:
                self.post_score({}, {}, old.run, resumed_from=old.id)
        except Exception as e:  # ApiError for a check that fails; anything else from a damaged form
            old.message = f"could not resume: {e if isinstance(e, ApiError) else _short(e)}"
            self._save(old)
            log.warning("job %s (%s %s) %s", old.id, old.kind, old.run, old.message)
            return
        finally:
            self._request.who = None
        with self.lock:
            self.jobs.pop(old.id, None)  # the new job carries on, resumed_from the old one

    def shutdown(self, grace: float = SHUTDOWN_GRACE, force: threading.Event | None = None) -> list[Job]:
        """Stop every job, for a server that is stopping: no new job starts; a run stops at once
        (requests in flight are abandoned, run.json says interrupted); a scoring is waited for up to
        ``grace`` seconds (its files are written whole either way). Each ends "interrupted" in
        job.json. ``force``, once set, ends the wait. Returns the jobs that were going."""
        with self.lock:
            self.closing = True
            active = [j for j in self.jobs.values() if j.active]
        for job in active:
            job.interrupting = True
            job.stop.set()
        deadline = time.monotonic() + grace
        for job in active:
            while job.thread is not None and job.thread.is_alive() and time.monotonic() < deadline:
                if force is not None and force.is_set():
                    break
                job.thread.join(0.1)
        for job in active:
            if job.active:  # still at work when the wait ended (a long scoring): its files are whole
                self._end(
                    job, "interrupted", "the server stopped before this job ended; serve --resume-jobs resumes it"
                )
        return active

    def target(self, body: dict, **settings) -> Endpoint:
        """The model server a request from the page names: {"endpoint": NAME}, a registered one with
        its key, or {"server": URL} on this machine, without one."""
        name = body.get("endpoint")
        if name:
            reg = self.endpoints.get(name) if isinstance(name, str) else None
            if reg is None:
                raise ApiError(
                    400, f"no endpoint named {str(name)[:64]!r}; the server registers them with --endpoint NAME=URL"
                )
            _preflight(reg.url, "public")
            key = os.environ.get(reg.key_env) if reg.key_env else None
            return Endpoint(
                url=reg.url,
                api_key=key or None,
                key_origin=origin(reg.url),
                guard="public",
                echo_errors=False,
                max_base64=self.max_base64,
                **settings,
            )
        url = _server_url(body.get("server"))
        if not is_loopback(urlsplit(url).hostname or ""):
            raise ApiError(
                400,
                "an address typed on the page must be on this machine (localhost, 127.0.0.1, ::1); "
                "the server's operator registers others with --endpoint NAME=URL",
            )
        _preflight(url, "loopback")
        return Endpoint(
            url=url, api_key=None, guard="loopback", echo_errors=False, max_base64=self.max_base64, **settings
        )

    def _check_free(self, name: str, path: Path) -> None:
        """Refuse a job on a folder another process (a command-line run, say) works in."""
        holder = lock_holder(path) if path.is_dir() else None
        if holder:
            raise ApiError(409, f"run {name!r} is in use by {describe(holder)}; try again when it is done")

    def _bench_paths(self, path: Path) -> dict[str, str]:
        out = {}
        for b in self.planned(path):
            ref = self.bench_for(b)
            if ref is not None:
                out[b["name"]] = str(ref.folder)
        return out

    # --- the API: GET ------------------------------------------------------------------------------

    def get_info(self, q, body):
        with self.lock:
            active = sum(j.active for j in self.jobs.values())
        return {
            "version": __version__,
            "runs_dir": str(self.runs_dir),
            "bench_dirs": [str(d) for d in self.bench_dirs],
            "token": self.token is not None,
            "jobs": active,
            **self.get_endpoints(q, body),
        }

    def get_endpoints(self, q, body):
        """The registered endpoints, never their keys: whether one has a key set, nothing more."""
        return {
            "endpoints": [
                {"name": r.name, "url": r.url, "key": bool(r.key_env and os.environ.get(r.key_env))}
                for r in self.endpoints.values()
            ]
        }

    def get_leaderboard(self, q, body):
        runs: list[dict] = []
        cols: dict[str, dict] = {}
        for name, path in self.run_dirs().items():
            meta, metrics = self.meta(path), self.metrics(path)
            row: dict[str, Any] = {
                "name": name,
                "model": meta.get("model"),
                "lang": meta.get("lang"),
                "started": meta.get("started"),
                "finished": meta.get("finished"),
                "status": self.status(name, path),
                "source": meta.get("source"),  # "nemo-gym" for a run imported from Gym rollouts
                "benchmarks": {},
            }
            for b in (metrics or {}).get("benchmarks") or []:
                if not isinstance(b, dict) or not b.get("benchmark"):
                    continue
                p = b.get("primary") or {}
                counts = {k: _count(b, k) for k in COUNTS}  # whole counts only: the page adds them up
                row["benchmarks"][b["benchmark"]] = {
                    "fair": p.get("fair"),
                    "fair_low": p.get("fair_low"),
                    "fair_high": p.get("fair_high"),
                    "official": p.get("official"),
                    "metric": p.get("metric"),
                    **counts,
                    "error_kinds": self.gap_kinds(path, b),
                    "status": b.get("status") or ("incomplete" if counts["errors"] + counts["missing"] else "complete"),
                    "left_out": b.get("left_out", 0),
                    "unscored": bool(is_unscored(b)),
                    "scored_items": b.get("scored_items", b.get("items")),
                    "measures": _measures(b),
                }
                col = cols.setdefault(
                    b["benchmark"],
                    {
                        "name": b["benchmark"],
                        "title": b.get("title") or b["benchmark"],
                        "metric": p.get("metric"),
                        "runs": 0,
                    },
                )
                col["runs"] += 1
            runs.append(row)
        runs.sort(key=lambda r: str(r["finished"] or r["started"] or ""), reverse=True)
        columns = sorted(cols.values(), key=lambda c: (-c["runs"], str(c["title"]).lower()))
        return {"runs": runs, "benchmarks": columns, "runs_dir": str(self.runs_dir)}

    def get_run(self, q, body, name):
        path = self.run_path(name)
        newer = self.format_error(path)
        if newer:
            raise ApiError(409, newer)
        meta, metrics = self.meta(path), self.metrics(path)
        planned = {b["name"]: b for b in self.planned(path)}
        slices = self.slices(path) if metrics else {}
        benches = []
        for m in (metrics or {}).get("benchmarks") or []:
            if not isinstance(m, dict):
                continue
            b = planned.get(m.get("benchmark")) or {}
            ref = self.bench_for(b) if b else None
            benches.append(
                {
                    **m,
                    **_counts(m),  # whole counts only: the page adds them up
                    "error_kinds": self.gap_kinds(path, m),
                    "key": ref.key if ref else None,
                    "found": ref is not None,
                    "limit": b.get("limit"),
                    "seed": b.get("seed"),
                    "slices": slices.get(m.get("benchmark"), []),
                }
            )
        job = self.active_job(name)
        keys = (
            "vieval",
            "endpoint",
            "model",
            "lang",
            "so_style",
            "thinking",
            "temperature",
            "started",
            "finished",
            "status",
            "counts",
            "reason",
            "max_errors",
            "source",
        )
        info = {k: meta.get(k) for k in keys}
        if isinstance(info["counts"], dict):  # whole counts only: an unscored run's page adds them up
            info["counts"] = _counts(info["counts"])
        return {
            "name": name,
            "path": str(path),
            "status": self.status(name, path),
            "scored": metrics is not None,
            "meta": info,
            "planned": [{k: b.get(k) for k in ("name", "split", "items", "limit", "seed")} for b in planned.values()],
            "benchmarks": benches,
            "review": self.tally(name) if metrics else None,
            "job": self.job_view(job) if job else None,
        }

    def get_items(self, q, body, name):
        data = self.rows(name)
        bench = _one(q, "bench") or ""
        status = _one(q, "status") or "all"
        if status not in STATUSES:
            raise ApiError(400, f"status must be one of {', '.join(STATUSES)}")
        text = (_one(q, "q", limit=200) or "").strip()
        page = _int(_one(q, "page"), "page", 1, 1, 10**6)
        size = _int(_one(q, "size"), "size", 25, 1, 200)
        rows = data["rows"]
        if bench:
            if bench not in data["benches"] and not any(r["benchmark"] == bench for r in rows):
                raise ApiError(400, f"this run has no benchmark {bench!r}")
            rows = [r for r in rows if r["benchmark"] == bench]
        if text:
            rows = list(filter(_matcher(text), rows))
        counts = {s: sum(1 for r in rows if _status(r, s)) for s in STATUSES}
        rows = [r for r in rows if _status(r, status)]
        pages = max(1, math.ceil(len(rows) / size))
        page = min(page, pages)
        chunk = rows[(page - 1) * size : page * size]
        return {
            "total": len(rows),
            "page": page,
            "pages": pages,
            "size": size,
            "counts": counts,
            "benchmarks": data["benches"],
            "items": [_public(r) for r in chunk],
        }

    def get_item(self, q, body, name):
        bench, item_id = _one(q, "bench"), _one(q, "id")
        if not bench or not item_id:
            raise ApiError(400, "an item needs ?bench=<benchmark>&id=<item id>")
        path = self.run_path(name)
        data = self.rows(name)
        i = data["index"].get((bench, item_id))
        if i is None:
            raise ApiError(404, f"no item {item_id!r} in {bench!r} for this run")
        row = data["rows"][i]
        out = _public(row)
        rec, it, ref = row["_rec"], row["_it"], row["_ref"]
        prompt = None
        if ref is not None and it:
            try:
                prompt = ref.bench.prompt(it, self.meta(path).get("lang"))
            except (KeyError, IndexError, ValueError):
                prompt = None
        verdicts = self.review(path)["verdicts"]
        out.update(
            {
                "ladder": row["_ladder"],
                "prompt": prompt,
                "reasoning_chars": rec.get("reasoning_chars"),
                "prompt_tokens": rec.get("prompt_tokens"),
                "model": rec.get("model"),
                "review": (verdicts.get(bench) or {}).get(item_id) if isinstance(verdicts.get(bench), dict) else None,
            }
        )
        return out

    def get_review(self, q, body, name):
        path = self.run_path(name)
        data = self.rows(name)
        bench = _one(q, "bench") or ""
        order = {b: i for i, b in enumerate(data["benches"])}
        rows = [r for r in data["rows"] if r["answered"] and (not bench or r["benchmark"] == bench)]
        rows.sort(key=lambda r: (r["rank"], order.get(r["benchmark"], len(order)), str(r["id"])))
        verdicts = self.review(path)["verdicts"]

        def mark(r):
            v = (
                (verdicts.get(r["benchmark"]) or {}).get(_id_text(r["id"]))
                if isinstance(verdicts.get(r["benchmark"]), dict)
                else None
            )
            v = v if isinstance(v, dict) else {}
            return {
                "benchmark": r["benchmark"],
                "id": r["id"],
                "why": r["why"],
                "rank": r["rank"],
                "fair": r["fair"],
                "scored": r["scored"],
                "verdict": v.get("verdict"),
                "note": v.get("note") or "",
            }

        return {
            "run": name,
            "benchmarks": data["benches"],
            "queue": [mark(r) for r in rows],
            "tally": self.tally(name),
            "unreadable": bool(self.review(path).get("unreadable")),
        }

    def get_compare(self, q, body):
        a, b = _one(q, "a"), _one(q, "b")
        if not a or not b:
            raise ApiError(400, "compare needs two runs: ?a=<run>&b=<run>")
        ra, rb = self.run_obj(a), self.run_obj(b)
        deps = [ra.path / "metrics.json", ra.path / "scores.jsonl", rb.path / "metrics.json", rb.path / "scores.jsonl"]
        rows = self.cache.get(("compare", ra.path, rb.path), deps, lambda: _compare_rows(ra, rb))
        ja, jb = self.rows(a), self.rows(b)
        flips = []
        for c in rows:
            name = c["benchmark"]
            sa = {r["id"]: r for r in ja["rows"] if r["benchmark"] == name and _graded(r)}
            sb = {r["id"]: r for r in jb["rows"] if r["benchmark"] == name and _graded(r)}
            common = sorted(set(sa) & set(sb), key=str)
            a_only = [i for i in common if _right(sa[i]) and not _right(sb[i])]
            b_only = [i for i in common if _right(sb[i]) and not _right(sa[i])]
            flips.append(
                {
                    "benchmark": name,
                    "title": c["title"],
                    "a_right_b_wrong": [_flip(i, sa[i], sb[i]) for i in a_only[:FLIPS_SHOWN]],
                    "a_right_b_wrong_total": len(a_only),
                    "b_right_a_wrong": [_flip(i, sa[i], sb[i]) for i in b_only[:FLIPS_SHOWN]],
                    "b_right_a_wrong_total": len(b_only),
                }
            )

        def summary(run: Run):
            return {
                "name": run.label,
                "model": run.metrics.get("model"),
                "lang": run.metrics.get("lang"),
                "finished": run.metrics.get("finished"),
            }

        paired = {c["benchmark"] for c in rows}
        unscored = []
        for m in ra.metrics.get("benchmarks") or []:
            if not isinstance(m, dict) or m.get("benchmark") in paired:
                continue
            other = rb.bench(str(m.get("benchmark")))
            if other and (is_unscored(m) or is_unscored(other)):
                unscored.append(
                    {
                        "benchmark": m["benchmark"],
                        "title": m.get("title") or m["benchmark"],
                        "a": _measures(m),
                        "b": _measures(other),
                    }
                )
        return {
            "a": summary(ra),
            "b": summary(rb),
            "rows": rows,
            "flips": flips,
            "right_at": RIGHT,
            "unscored": unscored,
            "settings": setting_differences(ra, rb),  # how the two runs were not generated alike
        }

    def get_card(self, q, body):
        a, b = _one(q, "a"), _one(q, "b")
        scored = sorted((_when(self.meta(p)), n) for n, p in self.run_dirs().items() if self.metrics(p) is not None)
        choices = [n for _, n in scored]
        names = [x for x in (a, b) if x] or choices[-2:]  # the runs asked for, else the latest two
        if not names:
            raise ApiError(404, "no scored runs yet")
        runs = [self.run_obj(n) for n in names]
        deps = [f for r in runs for f in (r.path / "metrics.json", r.path / "scores.jsonl")]
        markdown = self.cache.get(("card", *[r.path for r in runs]), deps, lambda: progress_card(runs))
        return {"runs": names, "markdown": markdown, "choices": choices}

    def get_benchmarks(self, q, body):
        out = []
        for ref in sorted(self.registry().values(), key=lambda r: (not r.listed, str(r.bench.title).lower(), r.key)):
            card = ref.bench.card
            try:
                default = ref.bench.default_split()
            except FileNotFoundError:
                default = None
            splits: list[dict[str, Any]] = [{"name": s, "items": self.split_size(ref, s)} for s in ref.bench.splits()]
            n = next((s["items"] for s in splits if s["name"] == default), None)
            power = (
                {
                    "items": n,
                    "half_width": half_width(n, 0.5),
                    "detectable_10": detectable(n, 0.10),
                    "detectable_25": detectable(n, 0.25),
                }
                if n
                else None
            )
            out.append(
                {
                    "key": ref.key,
                    "name": ref.bench.name,
                    "title": ref.bench.title,
                    **{k: card.get(k) for k in ("source", "licence", "lang", "official", "official_metric", "notes")},
                    "metrics": ref.bench.metrics,
                    "primary": ref.bench.primary,
                    "splits": splits,
                    "default_split": default,
                    "path": str(ref.folder),
                    "text_only": ref.text_only,
                    "listed": ref.listed,
                    "used_by": ref.used_by,
                    "power": power,
                }
            )
        return {"benchmarks": out, "bench_dirs": [str(d) for d in self.bench_dirs]}

    def get_census(self, q, body, key):
        ref = self.registry().get(key)
        if ref is None:
            raise ApiError(404, f"no benchmark {key!r}")
        split = _one(q, "split", limit=100)
        splits = ref.bench.splits()
        if split and split not in splits:
            raise ApiError(400, f"{ref.bench.name} has no split {split!r}; it has {', '.join(splits)}")
        try:
            split = split or ref.bench.default_split()
        except FileNotFoundError:
            raise ApiError(404, f"{ref.bench.name} has no split file") from None
        f = ref.bench.split_file(split)
        if not f.is_file():
            raise ApiError(404, f"{ref.bench.name}: {f.name} is missing")
        try:
            result = self.cache.get(
                ("census", ref.folder, split), [f, ref.folder / CARD], lambda: census(ref.bench, split)
            )
        except (OSError, ValueError, RecursionError) as e:  # a line cut short, not JSON, nested too deep
            raise ApiError(409, f"{ref.bench.name}: {f.name} cannot be read: {_short(e)}") from None
        return {"key": key, "name": ref.bench.name, "split": split, "census": result}

    def get_power(self, q, body):
        ns = [n for n in (_int(v, "n", None, 1, 10**7) for v in (q.get("n") or [])[:12]) if n is not None]
        rows = []
        for ref in sorted(self.registry().values(), key=lambda r: str(r.bench.title).lower()):
            for split in ref.bench.splits():
                n = self.split_size(ref, split)
                if n:
                    rows.append(
                        {
                            "key": ref.key,
                            "name": ref.bench.name,
                            "title": ref.bench.title,
                            "split": split,
                            "items": n,
                            "half_width": half_width(n, 0.5),
                            "detectable_10": detectable(n, 0.10),
                            "detectable_25": detectable(n, 0.25),
                        }
                    )
        for n in ns:
            rows.append(
                {
                    "key": None,
                    "name": f"n = {n}",
                    "title": None,
                    "split": None,
                    "items": n,
                    "custom": True,
                    "half_width": half_width(n, 0.5),
                    "detectable_10": detectable(n, 0.10),
                    "detectable_25": detectable(n, 0.25),
                }
            )
        return {"rows": rows}

    def get_jobs(self, q, body):
        with self.lock:
            jobs = list(self.jobs.values())
        return {"jobs": [self.job_view(j) for j in sorted(jobs, key=lambda j: j.created, reverse=True)]}

    def get_job(self, q, body, job_id):
        job = self.jobs.get(job_id)
        if job is None:
            raise ApiError(404, "no such job (the server keeps the last 20)")
        return {"job": self.job_view(job)}

    # --- the API: POST -----------------------------------------------------------------------------

    def post_review(self, q, body, name):
        path = self.run_path(name)
        bench = _str(body.get("benchmark"), "benchmark", 500)
        item_id = _str(_id_text(body.get("id")), "id", 500)  # the page sends a numbered item's number
        verdict = body.get("verdict")
        if verdict is not None and verdict not in VERDICTS:
            raise ApiError(400, f"verdict must be one of {', '.join(VERDICTS)}, or null to clear it")
        note = _str(body.get("note"), "note", 2000, required=False, multiline=True).strip()
        if (bench, item_id) not in self.rows(name)["index"]:
            raise ApiError(404, f"no item {item_id!r} in {bench!r} for this run")
        f = path / REVIEW
        with self._review_lock(path):
            current: Any = {"verdicts": {}}
            if f.exists():
                current = _read_json(f)
                newer = _newer(current, f)
                if newer:
                    raise ApiError(409, newer)
                if not isinstance(current, dict) or not isinstance(current.get("verdicts"), dict):
                    raise ApiError(409, f"{f} is not readable JSON; fix or move it before reviewing more")
            entries = current["verdicts"].setdefault(bench, {})
            if not isinstance(entries, dict):
                raise ApiError(409, f"{f} holds a damaged entry for {bench!r}; fix or move it before reviewing more")
            if verdict is None and not note:
                entries.pop(item_id, None)
                if not entries:
                    current["verdicts"].pop(bench, None)
            else:
                entries[item_id] = {"verdict": verdict, "note": note, "at": utc_now()}
            current.update(
                {
                    "format": FORMAT,
                    "run": name,
                    "updated": utc_now(),
                    "codes": {"dung": "right", "sai": "wrong", "kho_hieu": "unclear"},
                }
            )
            atomic_write_json(f, current)
            self.cache.forget(("review", path))
        self.audit("review.save", run=name, benchmark=bench, id=item_id, verdict=verdict, note=bool(note))
        return {"saved": (current["verdicts"].get(bench) or {}).get(item_id), "tally": self.tally(name)}

    def post_runs(self, q, body, resumed_from: str | None = None):
        model = _str(body.get("model"), "model", 200, required=False).strip() or None
        thinking, lang = body.get("thinking", "default"), body.get("lang", "vi")
        try:
            so_style = resolve_so_style(body.get("so_style"))  # the command line's rule and default
        except ValueError:
            raise ApiError(400, f"so_style must be one of {', '.join(SO_STYLES)}") from None
        if thinking not in THINKING:
            raise ApiError(400, "thinking must be default, on or off")
        if lang not in ("vi", "en"):
            raise ApiError(400, "lang must be vi or en")
        limit = _int(body.get("limit"), "limit", None, 1, 10**7)
        seed = _int(body.get("seed"), "seed", 2026, 0, 2**31 - 1)
        workers = _int(body.get("workers"), "workers", 8, 1, 64)
        timeout = _int(body.get("timeout"), "timeout", 180, 5, 3600)
        name = _str(body.get("name"), "name", 120)
        if not RUN_NAME.fullmatch(name):
            raise ApiError(400, "name: letters, digits, '.', '_' and '-', starting with a letter or a digit")
        keys = body.get("benchmarks")
        if not isinstance(keys, list) or not keys or len(keys) > 50 or not all(isinstance(k, str) for k in keys):
            raise ApiError(400, "benchmarks must list one or more benchmark keys")
        reg = self.registry()
        refs = []
        for k in dict.fromkeys(keys):
            ref = reg.get(k)
            if ref is None:
                raise ApiError(400, f"no benchmark {k!r}")
            if ref.text_only:
                raise ApiError(
                    400,
                    f"{ref.bench.name} was prepared text-only (census and power): prepare it again "
                    f"with its images to run a model on it",
                )
            refs.append(ref)
        if len({r.bench.name for r in refs}) != len(refs):
            raise ApiError(400, "two of these benchmark folders have the same name; a run needs distinct names")
        path = self.runs_dir / name
        existing = _read_json(path / "run.json") if (path / "run.json").exists() else None
        if path.exists() and existing is None and not _only_ours(path):
            raise ApiError(409, f"{path} exists and is not a run folder; choose another name")
        if existing is not None:
            if not isinstance(existing, dict):
                raise ApiError(409, f"{path / 'run.json'} is not readable JSON; choose another name")
            newer = _newer(existing, path / "run.json")
            if newer:
                raise ApiError(409, newer)
            if existing.get("lang") != lang or (model and existing.get("model") != model):
                raise ApiError(
                    409, f"{name} holds a run of {existing.get('model')} in {existing.get('lang')}; choose another name"
                )
        planned = set()
        for ref in refs:
            try:
                split = ref.bench.default_split()
                planned |= {(ref.bench.name, it.get("id")) for it in self.items(ref, split, limit, seed)}
            except (OSError, ValueError, KeyError, RecursionError) as e:
                raise ApiError(400, f"{ref.bench.name}: {_short(e)}") from None
        ep = self.target(body, model=model, timeout=float(timeout), so_style=so_style, thinking=THINKING[thinking])
        if existing is not None:  # resuming: the settings must be the ones it was answered under
            answered_by = model or str(existing.get("model") or "")
            changes = changed_settings(existing, generation(ep, answered_by, lang, seed), [])
            if changes:
                raise ApiError(
                    409,
                    f"{name} was answered under other settings ({'; '.join(changes)}); choose "
                    f"another name, or resume it from the command line with --allow-changed-settings",
                )
        benches = [r.bench for r in refs]
        bench_paths = {r.bench.name: str(r.folder) for r in refs}
        self._check_free(name, path)
        # The form as checked: enough to ask for the same run again, and never a key (a registered
        # endpoint is named, its key stays in the server's environment).
        args = {
            "name": name,
            "benchmarks": [r.key for r in refs],
            "model": model,
            "so_style": so_style,
            "thinking": thinking,
            "lang": lang,
            "limit": limit,
            "seed": seed,
            "workers": workers,
            "timeout": timeout,
            **({"endpoint": body["endpoint"]} if body.get("endpoint") else {"server": ep.url}),
        }

        def work(job: Job) -> None:
            self._set(job, "running")
            with run_lock(path, "vieval serve: a run from the page", create=True):
                run_benchmarks(
                    benches,
                    ep,
                    path,
                    lang=lang,
                    limit=limit,
                    seed=seed,
                    workers=workers,
                    progress=lambda message: job.log.append(str(message)),
                    stop=job.stop,
                )
                self._set(job, "scoring")
                score_run(path, bench_paths={**self._bench_paths(path), **bench_paths})

        job = Job(kind="run", run=name, path=path, planned=frozenset(planned), args=args, resumed_from=resumed_from)
        return self._launch(job, work)

    def post_score(self, q, body, name, resumed_from: str | None = None):
        path = self.run_path(name)
        if not (path / "predictions.jsonl").is_file():
            raise ApiError(409, "this run has no answers to score yet")
        self._check_free(name, path)

        def work(job: Job) -> None:
            self._set(job, "scoring")
            score_run(path, bench_paths=self._bench_paths(path))

        job = Job(kind="score", run=name, path=path, args={"name": name}, resumed_from=resumed_from)
        return self._launch(job, work)

    def post_stop(self, q, body, job_id):
        job = self.jobs.get(job_id)
        if job is None:
            raise ApiError(404, "no such job")
        if not job.active:
            raise ApiError(409, f"this job has already {job.status}")
        if job.kind != "run":
            raise ApiError(409, "scoring cannot be stopped; it takes seconds")
        job.stop.set()
        job.message = "stopping: requests in flight are abandoned; start it again with the same name to resume"
        self.audit("job.stop", job=job.id, kind=job.kind, run=job.run)
        return {"job": self.job_view(job)}

    def post_models(self, q, body):
        ep = self.target(body, timeout=15)
        try:
            names = models(ep)
        except EndpointError as e:  # the status and a short message: never the server's own answer
            raise ApiError(502, f"could not list the models at {ep.url}/models: {e}") from None
        return {"models": names}

    def post_doctor(self, q, body):
        model = _str(body.get("model"), "model", 200, required=False).strip() or None
        thinking = body.get("thinking", "default")
        if thinking not in THINKING:
            raise ApiError(400, "thinking must be default, on or off")
        ep = self.target(body, model=model, timeout=60, thinking=THINKING[thinking])
        checks = doctor(ep)  # ok None: answered, not as the check expects (worth a look, not a failure)
        return {
            "checks": [
                {"name": n, "ok": ok is True, "doubt": ok is None, "detail": str(d)[:300]} for n, ok, d in checks
            ]
        }


# --- HTTP ----------------------------------------------------------------------------------------

ROUTES = [
    (re.compile(p), n)
    for p, n in (
        (r"/api/info", "info"),
        (r"/api/leaderboard", "leaderboard"),
        (r"/api/runs", "runs"),
        (r"/api/runs/([^/]+)", "run"),
        (r"/api/runs/([^/]+)/items", "items"),
        (r"/api/runs/([^/]+)/item", "item"),
        (r"/api/runs/([^/]+)/review", "review"),
        (r"/api/runs/([^/]+)/score", "score"),
        (r"/api/compare", "compare"),
        (r"/api/card", "card"),
        (r"/api/benchmarks", "benchmarks"),
        (r"/api/benchmarks/([^/]+)/census", "census"),
        (r"/api/power", "power"),
        (r"/api/jobs", "jobs"),
        (r"/api/jobs/([^/]+)", "job"),
        (r"/api/jobs/([^/]+)/stop", "stop"),
        (r"/api/models", "models"),
        (r"/api/doctor", "doctor"),
        (r"/api/endpoints", "endpoints"),
    )
]


class Handler(BaseHTTPRequestHandler):
    server: Server
    server_version = f"vieval/{__version__}"
    sys_version = ""
    timeout = 30  # seconds a connection may sit idle or stall mid-request before it is closed

    def log_message(self, format, *args):  # the standard log writes the raw request line: _access() redacts
        pass

    def do_GET(self):
        self._handle("GET")

    def do_POST(self):
        self._handle("POST")

    def do_HEAD(self):  # and every other method: refused, after the same access check
        self._handle(self.command)

    do_PUT = do_DELETE = do_PATCH = do_OPTIONS = do_HEAD

    def _handle(self, method: str) -> None:
        self._sent, self._page = False, False
        self._status, self._bytes = 0, 0
        timer = logs.Timer()
        app: App = self.server.app
        who = app.identify(self.headers, self.client_address[0] if self.client_address else None)
        if method != "POST":
            self.server.settled()  # the request line and headers are in; a POST's body is read below
        try:
            self._answer(app, method)
        finally:
            self._access(method, who, timer)

    def _answer(self, app: App, method: str) -> None:
        try:
            try:
                url = urlsplit(self.path)
                query = parse_qs(url.query, keep_blank_values=True, max_num_fields=64)
            except ValueError:
                raise ApiError(400, "malformed address") from None
            if url.path == HEALTH:  # before any access check: it says nothing a stranger may not know
                if method not in ("GET", "HEAD"):
                    raise ApiError(405, "only GET")
                status, word = app.health()
                return self._json({"status": word}, status)
            self._page = url.path in ("/", "/index.html")
            grant = app.authorize(self.headers, query, method, page=self._page)
            app.admit()
            if grant == "exchange":
                return self._exchange(app, url.path, query)
            if method not in ("GET", "POST"):
                raise ApiError(405, "only GET and POST")
            self._route(app, method, url.path, query)
        except ApiError as e:
            self._error(e.status, str(e))
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            target = logs.redact(self.path)
            log.exception("%s %s failed", method, target, extra=logs.fields(method=method, path=target))
            self._error(500, "internal error; the server's log has the details")

    def _access(self, method: str, who: dict, timer: logs.Timer) -> None:
        """One access record: the target with its credentials redacted, never a header."""
        target, ms = logs.redact(self.path), timer.ms()
        access_log.log(
            logging.DEBUG if target.split("?", 1)[0] == HEALTH else logging.INFO,  # a health check every few s
            '%s %s "%s %s" %s %s %sms',
            who["client"] or "-",
            who["user"] or "-",
            method,
            target,
            self._status,
            self._bytes,
            ms,
            extra=logs.fields(
                client=who["client"],
                user=who["user"],
                method=method,
                path=target,
                status=self._status,
                bytes=self._bytes,
                ms=ms,
            ),
        )

    def _route(self, app: App, method: str, path: str, query: dict) -> None:
        if self._page or path.lstrip("/") in STATIC_FILES:
            if method != "GET":
                raise ApiError(405, "only GET")
            return self._static(app, "index.html" if self._page else path.lstrip("/"))
        if path.startswith("/media/"):
            if method != "GET":
                raise ApiError(405, "only GET")
            key, _, rel = path[len("/media/") :].partition("/")
            return self._media(app, unquote(key), unquote(rel))
        for rx, name in ROUTES:
            m = rx.fullmatch(path)
            if m:
                fn = getattr(app, f"{method.lower()}_{name}", None)
                if fn is None:
                    raise ApiError(405, f"{method} is not allowed here")
                body = self._body() if method == "POST" else None
                result = fn(query, body, *[unquote(g) for g in m.groups()])
                status, obj = result if isinstance(result, tuple) else (200, result)
                return self._json(obj, status)
        raise ApiError(404, "not found")

    def _body(self) -> dict:
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise ApiError(400, "bad Content-Length") from None
        if n < 0:
            raise ApiError(400, "bad Content-Length")
        if n > MAX_BODY:
            raise ApiError(413, "the request body is too large")
        raw = self.rfile.read(n) if n else b""
        self.server.settled()
        if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
            raise ApiError(415, "send JSON (Content-Type: application/json)")
        try:
            obj = json.loads(raw.decode("utf-8")) if raw else {}
        except (ValueError, RecursionError):  # not UTF-8 or not JSON; an integer of 4,301+ digits; nested too deep
            raise ApiError(400, "the body is not valid JSON") from None
        if not isinstance(obj, dict):
            raise ApiError(400, "the body must be a JSON object")
        return obj

    def _send(self, status: int, data: bytes, ctype: str, cache: str = "no-store", extra=()) -> None:
        self._status, self._bytes = status, 0 if self.command == "HEAD" else len(data)
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache)
        for k, v in (*SECURITY_HEADERS, *extra):
            self.send_header(k, v)
        self.end_headers()
        self._sent = True
        if self.command != "HEAD":
            self.wfile.write(data)

    def _json(self, obj, status: int = 200) -> None:
        data = json.dumps(_finite(obj), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self._send(status, data, "application/json; charset=utf-8")

    def _error(self, status: int, message: str) -> None:
        if self._sent:
            return
        if self._page:
            page = (
                f'<!doctype html><html lang="en"><meta charset="utf-8"><title>vieval</title>'
                f"<p>{html.escape(message)}</p></html>"
            )
            self._send(status, page.encode("utf-8"), "text/html; charset=utf-8")
        else:
            self._json({"error": message}, status)

    def _exchange(self, app: App, path: str, query: dict) -> None:
        """The page opened with its token: set the session cookie, send the browser to the same page
        without the token (so it leaves the address bar, history and any Referer)."""
        rest = urlencode([(k, v) for k, values in query.items() if k != "token" for v in values])
        secure = "; Secure" if self.server.tls is not None else ""
        self._send(
            303,
            b"",
            "text/plain; charset=utf-8",
            extra=(
                ("Location", path + (f"?{rest}" if rest else "")),
                ("Set-Cookie", f"{SESSION}={app.session}; Path=/; HttpOnly; SameSite=Strict{secure}"),
            ),
        )

    def _static(self, app: App, name: str) -> None:
        data = (STATIC / name).read_bytes()
        if name == "index.html":  # the version busts a stale cache; nothing else rides in the URLs
            data = data.replace(b"{{q}}", html.escape(f"?v={__version__}").encode("utf-8"))
        self._send(200, data, STATIC_FILES[name], cache="no-store" if name == "index.html" else "no-cache")

    def _media(self, app: App, key: str, rel: str) -> None:
        ref = app.registry().get(key)
        if ref is None or not rel or "\x00" in rel or "\\" in rel:
            raise ApiError(404, "not found")
        if _media_rel(rel) not in app.media_refs(ref):  # only what an item names: a media_root may hold far more
            raise ApiError(404, "not found")
        try:
            path = ref.bench.media_path(rel)
        except (ValueError, OSError):
            raise ApiError(403, "outside the benchmark's media folder") from None
        ctype = MEDIA_TYPES.get(path.suffix.lower())
        if ctype is None or not path.is_file():
            raise ApiError(404, "not found")
        size = path.stat().st_size
        start, end, status = 0, size - 1, 200
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", (self.headers.get("Range") or "").strip())
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = _byte_pos(m.group(1))
                end = min(_byte_pos(m.group(2)), size - 1) if m.group(2) else size - 1
            else:
                start = max(0, size - _byte_pos(m.group(2)))
            if start > end or start >= size:
                self._status = 416
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                for k, v in SECURITY_HEADERS:
                    self.send_header(k, v)
                self.end_headers()
                self._sent = True
                return
            status = 206
        length = end - start + 1 if size else 0
        self._status = status
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "private, max-age=3600")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        for k, v in SECURITY_HEADERS:
            self.send_header(k, v)
        self.end_headers()
        self._sent = True
        with open(path, "rb") as f:
            f.seek(start)
            left = length
            while left > 0:
                chunk = f.read(min(1 << 16, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                self._bytes += len(chunk)
                left -= len(chunk)


class Server(ThreadingHTTPServer):
    """One thread per connection, at most ``max_handlers`` at once: a connection beyond that gets a
    503 from the accepting thread and is closed, so idle or slow clients cannot take every thread.
    ``Handler.timeout`` closes a connection that sends nothing."""

    daemon_threads = True
    block_on_close = False  # Ctrl-C does not wait for idle connections to time out
    allow_reuse_address = True
    request_queue_size = 64
    max_handlers = 32
    request_deadline = 30.0  # seconds a client has to send a whole request, TLS handshake included
    reap_every = 1.0
    BUSY = b'{"error":"the server is busy: try again in a moment"}'
    app: App  # set by make_server

    def __init__(self, *args, max_handlers: int | None = None, tls: ssl.SSLContext | None = None, **kwargs):
        # Before the socket binds: a bind that fails (a port in use) calls server_close, which sets it. Set
        # after, its AttributeError hid the OSError, and `serve` ended in a traceback instead of one line.
        self._closing = threading.Event()
        super().__init__(*args, **kwargs)
        self.slots = threading.BoundedSemaphore(max_handlers or self.max_handlers)
        self.tls = tls
        self._reading: dict[int, list] = {}  # handler thread -> [deadline, socket], until its request is in
        self._reading_lock = threading.Lock()
        threading.Thread(target=self._reap, name="vieval-deadlines", daemon=True).start()

    def _reap(self) -> None:
        """Shut a connection whose request is not in by its deadline. Handler.timeout bounds each
        read; this bounds them all, so a client sending a byte now and then cannot hold a handler."""
        while not self._closing.wait(self.reap_every):
            now = time.monotonic()
            with self._reading_lock:
                late = [sock for deadline, sock in self._reading.values() if deadline < now]
            for sock in late:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def reading(self, sock) -> None:
        """This thread's request, on ``sock``, must be in by the deadline (set once per connection)."""
        with self._reading_lock:
            entry = self._reading.setdefault(threading.get_ident(), [time.monotonic() + self.request_deadline, sock])
            entry[1] = sock

    def settled(self) -> None:
        """This thread's request is in: answering it is not bound by the deadline."""
        with self._reading_lock:
            self._reading.pop(threading.get_ident(), None)

    def server_close(self):
        self._closing.set()
        super().server_close()

    def finish_request(self, request, client_address):
        """Under TLS the handshake happens here, in the connection's own thread and under its
        timeout and deadline, never in the accepting thread: a slow or plain-HTTP client stalls
        only itself."""
        self.reading(request)
        try:
            if self.tls is None:
                return super().finish_request(request, client_address)
            request.settimeout(Handler.timeout)
            try:
                conn = self.tls.wrap_socket(request, server_side=True)
            except (ssl.SSLError, OSError):
                return  # a failed handshake (plain HTTP, a scanner): nothing to answer
            self.reading(conn)
            try:
                super().finish_request(conn, client_address)
            finally:
                conn.close()
        finally:
            self.settled()

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            return self._busy(request)
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()

    def _busy(self, request) -> None:
        if self.tls is not None:  # no handshake yet: a plain answer would be noise; just close
            return self.shutdown_request(request)
        head = (
            b"HTTP/1.0 503 Service Unavailable\r\nContent-Type: application/json; charset=utf-8\r\n"
            b"Content-Length: %d\r\nRetry-After: 1\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n"
            % len(self.BUSY)
        )
        try:
            request.settimeout(1.0)  # a few hundred bytes: the send buffer takes them at once
            request.sendall(head + self.BUSY)
        except OSError:
            pass
        self.shutdown_request(request)


class Server6(Server):
    """The same server on an IPv6 address."""

    address_family = socket.AF_INET6


def make_server(
    runs_dir,
    bench_dirs=(),
    host: str = "127.0.0.1",
    port: int = 8765,
    token: str | None = None,
    endpoints: dict[str, Registered] | None = None,
    max_handlers: int | None = None,
    tls_cert=None,
    tls_key=None,
    insecure_http: bool = False,
    user_header: str | None = None,
    resume_jobs: bool = False,
    cache_mb: float = CACHE_MB,
    max_base64: int = MAX_BASE64,
    max_jobs: int = MAX_JOBS,
) -> Server:
    """The app's HTTP(S) server, bound but not yet serving: call ``serve_forever()`` (port 0 picks a free one).
    Jobs an earlier server left interrupted are listed (App.recover), and with ``resume_jobs`` started again."""
    token = token or None
    tls = tls_context(tls_cert, tls_key)
    check_bind(host, token, tls=tls is not None, insecure_http=insecure_http)
    if user_header is not None and not HEADER_NAME.fullmatch(user_header):
        raise ValueError(f"--user-header {user_header!r} is not a header name")
    runs = Path(runs_dir)
    if runs.exists() and not runs.is_dir():
        raise ValueError(f"--runs {runs} is a file, not a folder")
    runs.mkdir(parents=True, exist_ok=True)
    for d in bench_dirs:
        if not Path(d).is_dir():
            raise ValueError(f"--bench {d} is not a folder")
    cls = Server6 if ":" in host.strip("[]") else Server
    srv = cls((host.strip("[]"), port), Handler, max_handlers=max_handlers, tls=tls)
    srv.app = App(
        runs,
        bench_dirs,
        token,
        endpoints,
        user_header=user_header,
        cache_mb=cache_mb,
        max_base64=max_base64,
        max_jobs=max_jobs,
    )
    srv.app.recover(resume=resume_jobs)
    return srv


def serve(
    runs_dir,
    bench_dirs=(),
    host: str = "127.0.0.1",
    port: int = 8765,
    token: str | None = None,
    endpoints: dict[str, Registered] | None = None,
    tls_cert=None,
    tls_key=None,
    insecure_http: bool = False,
    user_header: str | None = None,
    log_level: str = "info",
    log_format: str = "text",
    resume_jobs: bool = False,
    cache_mb: float = CACHE_MB,
    max_base64: int = MAX_BASE64,
    max_jobs: int = MAX_JOBS,
) -> int:
    """``python -m vieval serve``: serve until Ctrl-C or SIGTERM. The log goes to stderr as text or
    JSON lines; the banner goes to stdout, or into the log in JSON mode (every line on stderr is then
    one JSON object)."""
    logs.setup(log_level, log_format)
    try:
        return _serve(
            runs_dir,
            bench_dirs,
            host,
            port,
            token,
            endpoints,
            tls_cert,
            tls_key,
            insecure_http,
            user_header,
            resume_jobs,
            cache_mb=cache_mb,
            max_base64=max_base64,
            max_jobs=max_jobs,
        )
    finally:
        logs.reset()


def _serve(
    runs_dir,
    bench_dirs,
    host,
    port,
    token,
    endpoints,
    tls_cert,
    tls_key,
    insecure_http,
    user_header,
    resume_jobs: bool,
    cache_mb: float = CACHE_MB,
    max_base64: int = MAX_BASE64,
    max_jobs: int = MAX_JOBS,
) -> int:
    say = logs.emit  # the banner: plain lines in text mode, records in JSON mode

    try:
        srv = make_server(
            runs_dir,
            bench_dirs,
            host,
            port,
            token,
            endpoints,
            tls_cert=tls_cert,
            tls_key=tls_key,
            insecure_http=insecure_http,
            user_header=user_header,
            resume_jobs=resume_jobs,
            cache_mb=cache_mb,
            max_base64=max_base64,
            max_jobs=max_jobs,
        )
    except ValueError as e:
        say(f"vieval serve: {e}", logging.ERROR)
        return 2
    except OSError as e:
        say(f"vieval serve: cannot listen on {host}:{port}: {e}", logging.ERROR)
        return 2
    app = srv.app
    url = banner_url(host, srv.server_address[1], tls=srv.tls is not None)
    say(f"vieval {__version__}: {len(app.run_dirs())} runs in {app.runs_dir}, {len(app.registry())} benchmark folders")
    if app.token:
        say(f"the first visit needs the token: {url}?token=<your token>; the browser then keeps a cookie")
    if not srv.tls and not is_loopback(host.strip("[]")):
        say(
            f"vieval serve: warning: plain HTTP on {host}: the token and every page cross the network in clear",
            logging.WARNING,
        )
    if app.user_header:
        say(f"users are named by the {app.user_header} header: only a proxy that sets it may reach this server")
    for reg in app.endpoints.values():
        key = (
            f"key from ${reg.key_env}" + ("" if os.environ.get(reg.key_env) else " (not set: calls go without one)")
            if reg.key_env
            else "no key"
        )
        say(f"endpoint {reg.name}: {reg.url} ({key})")
    say(f"open {url}   (Ctrl-C stops it)")
    # SIGTERM or Ctrl-C asks to stop; a second one ends the wait for the jobs. The signals only set
    # events, so no exception can cut the stop sequence short.
    asked, force = threading.Event(), threading.Event()
    restore = _trap_signals(lambda: (force if asked.is_set() else asked).set())
    serving = threading.Thread(target=srv.serve_forever, name="vieval-serve", daemon=True)
    try:
        serving.start()
        while serving.is_alive() and not asked.wait(0.5):
            pass
        stopped = stop_serving(srv, SHUTDOWN_GRACE, force)
    finally:
        restore()
    say(f"stopped ({len(stopped)} jobs interrupted: serve --resume-jobs resumes them)" if stopped else "stopped")
    return 0


def stop_serving(srv: Server, grace: float = SHUTDOWN_GRACE, force: threading.Event | None = None) -> list[Job]:
    """Stop a serving server as SIGTERM does: no new job starts and /healthz says "stopping"; every job
    stops (App.shutdown) while the server still answers, so a load balancer sees the 503 and the page
    its jobs ending; then the listener closes. Returns the jobs that were going."""
    with srv.app.lock:
        srv.app.closing = True
    try:
        return srv.app.shutdown(grace, force)
    finally:
        srv.shutdown()
        srv.server_close()


def _trap_signals(callback):
    """Run ``callback`` on SIGINT and SIGTERM instead of raising; returns what puts the old handlers back.
    Signals reach the main thread only: elsewhere (a test serving in a thread) nothing is trapped."""
    if threading.current_thread() is not threading.main_thread():
        return lambda: None
    previous = {sig: signal.signal(sig, lambda *_: callback()) for sig in (signal.SIGINT, signal.SIGTERM)}

    def restore() -> None:
        for sig, handler in previous.items():
            signal.signal(sig, handler)

    return restore


def banner_url(host: str, port: int, tls: bool) -> str:
    """The address the banner shows: the machine's name for a wildcard host, brackets around IPv6."""
    shown = host.strip("[]")
    if shown in ("0.0.0.0", "::", ""):  # noqa: S104 - recognises the wildcard, binds nothing
        shown = socket.gethostname()
    if ":" in shown:
        shown = f"[{shown}]"
    return f"{'https' if tls else 'http'}://{shown}:{port}/"
