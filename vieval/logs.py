"""The web server's logs, on the standard library's logging. Standard library only.

    python -m vieval serve --log-level info --log-format json      # one JSON object per line, on stderr

Loggers, under ``vieval``:

    vieval.web      the server: start, stop, jobs, warnings, and errors with their traces
    vieval.access   one record per request: client address, user, method, path, status, bytes, ms
    vieval.audit    job and review events (also appended to the runs folder's vieval-audit.jsonl)
    vieval.files    warnings about run folders (a lock taken over, benchmark files that changed)

Never logged: a token, a cookie, an Authorization header, an API key or a request body. A query
parameter whose name says it holds a secret (token, key, secret, password, auth, session, cookie,
signature...) keeps its name and loses its value: ``/?token=[redacted]``.

Text records read ``2026-12-10T08:00:00.123Z INFO vieval.access: <message>``; JSON records are
``{"ts", "level", "logger", "msg"}`` plus the record's own fields (an access record's client, user,
method, path, status, bytes and ms; an error's ``exc``, its trace).
"""

from __future__ import annotations

import json
import logging
import re
import sys
import time
from datetime import datetime, timezone
from typing import IO, Any
from urllib.parse import parse_qsl, quote, urlsplit

LEVELS = ("debug", "info", "warning", "error")
FORMATS = ("text", "json")
REDACTED = "[redacted]"
# A query parameter named like a credential: its value never reaches a log.
SECRET_NAME = re.compile(r"(?i)token|key|secret|passw|auth|session|cookie|credential|signature|^sig$|bearer")

log = logging.getLogger("vieval")


def redact(target: str) -> str:
    """A request target (path and query) with the value of every credential-like parameter
    replaced: what the access log writes. A target that cannot be parsed keeps its path only."""
    target = target[:4096]
    try:
        parts = urlsplit(target)
        pairs = parse_qsl(parts.query, keep_blank_values=True, max_num_fields=100)
    except ValueError:
        return target.split("?", 1)[0][:500]
    if not parts.query:
        return parts.path[:2000]
    query = "&".join(
        f"{quote(k, safe='')}={REDACTED if SECRET_NAME.search(k) else quote(v, safe='/:,')}" for k, v in pairs
    )
    return f"{parts.path}?{query}"[:2000]


def redact_url(url: str) -> str:
    """A URL fit to store or show: no user:password@, and credential-like query values redacted
    (``https://h/v1?api_key=[redacted]``)."""
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
        port = parts.port
    except ValueError:
        return url.split("?", 1)[0].rsplit("@", 1)[-1]
    netloc = (f"[{host}]" if ":" in host else host) + (f":{port}" if port else "")
    target = redact(parts.path + (f"?{parts.query}" if parts.query else ""))
    return f"{parts.scheme}://{netloc}{target}" if parts.scheme else target


def _iso(created: float) -> str:
    return (
        datetime.fromtimestamp(created, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.")
        + f"{int(created * 1000) % 1000:03d}Z"
    )


class TextFormatter(logging.Formatter):
    """``<UTC time> <LEVEL> <logger>: <message>``, a trace below an error's line."""

    def format(self, record: logging.LogRecord) -> str:
        line = f"{_iso(record.created)} {record.levelname} {record.name}: {record.getMessage()}"
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info)
        return line


class JsonFormatter(logging.Formatter):
    """One JSON object per record: ts, level, logger, msg, the record's ``fields`` and an error's trace."""

    def format(self, record: logging.LogRecord) -> str:
        obj: dict[str, Any] = {
            "ts": _iso(record.created),
            "level": record.levelname.lower(),
            "logger": record.name,
            "msg": record.getMessage(),
        }
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            obj.update({k: v for k, v in fields.items() if k not in obj})
        if record.exc_info:
            obj["exc"] = self.formatException(record.exc_info)
        return json.dumps(obj, ensure_ascii=False, default=str)


def setup(level: str = "info", fmt: str = "text", stream: IO[str] | None = None) -> logging.Handler:
    """Send every ``vieval`` record at ``level`` or above to ``stream`` (stderr) as text or JSON."""
    if level not in LEVELS:
        raise ValueError(f"log level {level!r}: one of {', '.join(LEVELS)}")
    if fmt not in FORMATS:
        raise ValueError(f"log format {fmt!r}: one of {', '.join(FORMATS)}")
    global _json
    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.setFormatter(JsonFormatter() if fmt == "json" else TextFormatter())
    reset()
    log.addHandler(handler)
    log.setLevel(level.upper())
    log.propagate = False
    _json = fmt == "json"
    return handler


_json = False  # setup's format is JSON: every message for the operator becomes a record


def emit(message: str, level: int = logging.INFO, logger: str = "vieval.web") -> None:
    """A message for the person running ``serve`` (its banner, a warning about the token): a plain
    line in text mode (stdout; stderr from a warning up), a record in JSON mode, where every line on
    stderr is one JSON object."""
    if _json and configured():
        logging.getLogger(logger).log(level, message)
    else:
        print(message, file=sys.stdout if level < logging.WARNING else sys.stderr, flush=True)


def reset() -> None:
    """Forget the handlers ``setup`` added: records go where Python's defaults send them again."""
    global _json
    _json = False
    for handler in list(log.handlers):
        log.removeHandler(handler)
        handler.close()
    log.setLevel(logging.NOTSET)
    log.propagate = True


def configured() -> bool:
    """Whether ``setup`` is in effect (``vieval serve``): warnings then join the log."""
    return bool(log.handlers)


def warn(message: str) -> None:
    """A warning about a run folder: in the log when the server set one up, else on stderr as a
    command-line tool says it (``vieval: warning: ...``)."""
    if configured():
        logging.getLogger("vieval.files").warning(message)
    else:
        print(f"vieval: warning: {message}", file=sys.stderr, flush=True)


def fields(**values: Any) -> dict[str, Any]:
    """The ``extra`` that carries structured fields to the JSON formatter."""
    return {"fields": values}


class Timer:
    """Milliseconds since it was made, rounded to a tenth."""

    def __init__(self) -> None:
        self.start = time.monotonic()

    def ms(self) -> float:
        return round((time.monotonic() - self.start) * 1000, 1)
