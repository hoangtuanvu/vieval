"""The web server's logs: stdlib logging as text or JSON lines, an access log that never holds a token,
a cookie or a key, and an audit log of jobs and reviews in the runs folder, attributed to a user only
through the proxy header the operator names (serve --user-header). Synthetic data; ephemeral ports."""

import http.client
import io
import json
import queue
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from vieval import logs, sim, web
from vieval.cli import main as cli
from vieval.data import load_benchmark
from vieval.demo import main as demo_main

TOKEN = "s3cret-token-for-the-logs"
REPO = str(Path(__file__).resolve().parents[1])
QUIET = dict(progress=lambda *_: None)


def call(port, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    hdrs = dict(headers or {})
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    conn.request(method, path, body=data, headers=hdrs)
    r = conn.getresponse()
    payload = r.read()
    conn.close()
    is_json = (r.getheader("Content-Type") or "").startswith("application/json")
    return r.status, (json.loads(payload) if is_json else payload), r


def records(buf: io.StringIO) -> list[dict]:
    return [json.loads(line) for line in buf.getvalue().splitlines() if line.strip()]


def audit(runs: Path) -> list[dict]:
    return [json.loads(line) for line in (runs / web.AUDIT).read_text(encoding="utf-8").splitlines()]


def wait_job(port, job, headers=None, seconds=15):
    deadline = time.time() + seconds
    while job["status"] in ("queued", "running", "scoring") and time.time() < deadline:
        time.sleep(0.05)
        job = call(port, "GET", f"/api/jobs/{job['id']}", headers=headers)[1]["job"]
    return job


@pytest.fixture
def demo(tmp_path):
    assert demo_main(tmp_path / "demo", **QUIET) == 0
    return tmp_path / "demo"


@pytest.fixture
def server(demo):
    made = []

    def make(**kw):
        srv = web.make_server(demo / "runs", [demo / "bench"], port=0, **kw)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        made.append(srv)
        return srv.server_address[1]

    yield make
    for srv in made:
        srv.shutdown()
        srv.server_close()


@pytest.fixture
def logbuf():
    buf = io.StringIO()
    logs.setup("info", "json", stream=buf)
    yield buf
    logs.reset()


@pytest.fixture
def answered(monkeypatch):
    """Waits for the server's access records: a handler logs after its answer has gone, so a client that
    has its answer may be ahead of the log. ``answered(n)`` returns once n requests have been logged."""
    done = threading.Condition()
    count = [0]
    real = web.Handler._access

    def access(self, *args, **kwargs):
        try:
            return real(self, *args, **kwargs)
        finally:
            with done:
                count[0] += 1
                done.notify_all()

    monkeypatch.setattr(web.Handler, "_access", access)

    def wait(n, seconds=10.0):
        with done:
            assert done.wait_for(lambda: count[0] >= n, seconds), f"{count[0]} of {n} requests logged"

    return wait


def child_lines(stream):
    """A child process's stream, line by line, through a queue: a wait for a line never blocks past
    its own deadline, whatever the child prints (or does not)."""
    lines: queue.Queue = queue.Queue()

    def pump():
        for line in iter(stream.readline, ""):
            lines.put(line)
        lines.put(None)

    threading.Thread(target=pump, daemon=True).start()
    return lines


def test_the_access_log_says_who_asked_what_and_never_holds_a_secret(server, logbuf, answered):
    port = server(token=TOKEN)
    status, _, r = call(port, "GET", f"/?token={TOKEN}&lang=vi")
    assert status == 303
    cookie = r.getheader("Set-Cookie").split(";")[0]
    bearer = {"Authorization": f"Bearer {TOKEN}"}
    assert call(port, "GET", "/api/leaderboard", headers={"Cookie": cookie})[0] == 200
    assert call(port, "GET", "/api/info", headers=bearer)[0] == 200
    search = "/api/runs/round-1/items?q=hoa&api_key=sk-live-123&Secret=xyz789&sig=abc"
    assert call(port, "GET", search, headers=bearer)[0] == 200
    assert call(port, "GET", "/api/info")[0] == 401
    answered(5)
    text = logbuf.getvalue()
    for secret in (TOKEN, cookie.split("=", 1)[1], "sk-live-123", "xyz789", "abc"):
        assert secret not in text
    access = [r for r in records(logbuf) if r["logger"] == "vieval.access"]
    assert [(r["method"], r["status"]) for r in access] == [
        ("GET", 303),
        ("GET", 200),
        ("GET", 200),
        ("GET", 200),
        ("GET", 401),
    ]
    exchange, found = access[0], access[3]
    assert exchange["path"] == "/?token=[redacted]&lang=vi" and exchange["client"] == "127.0.0.1"
    assert exchange["user"] is None and {"ts", "level", "msg", "bytes", "ms"} <= set(exchange)
    assert found["path"] == "/api/runs/round-1/items?q=hoa&api_key=[redacted]&Secret=[redacted]&sig=[redacted]"
    assert found["bytes"] > 0 and found["ms"] >= 0


def test_the_text_format_is_one_line_per_record_and_the_level_filters(server, answered):
    buf = io.StringIO()
    logs.setup("info", "text", stream=buf)
    try:
        port = server()
        assert call(port, "GET", "/api/info?token=nope")[0] == 200
        answered(1)
    finally:
        logs.reset()
    line = next(x for x in buf.getvalue().splitlines() if "vieval.access" in x)
    assert re.fullmatch(
        r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z INFO vieval\.access: 127\.0\.0\.1 - "GET /api/info\?token=\[redacted\]" '
        r"200 \d+ \d+\.\dms",
        line,
    ), line
    quiet = io.StringIO()
    logs.setup("warning", "json", stream=quiet)
    try:
        call(port, "GET", "/api/info")
        answered(2)  # its access record was made, and filtered out
    finally:
        logs.reset()
    assert quiet.getvalue() == ""


def test_a_handler_error_is_logged_with_its_trace_and_never_sent(server, logbuf, monkeypatch):
    monkeypatch.setattr(web.App, "get_info", lambda self, q, body: 1 / 0)
    port = server()
    status, body, _ = call(port, "GET", "/api/info")
    assert status == 500 and "Division" not in json.dumps(body)
    errors = [r for r in records(logbuf) if r["level"] == "error"]
    assert errors and "ZeroDivisionError" in errors[0]["exc"] and errors[0]["path"] == "/api/info"


def test_the_audit_log_records_jobs_and_reviews_and_the_trusted_user(server, demo):
    bench = load_benchmark(demo / "bench" / "demo-exam")
    simsrv = sim.start(sim.SimModel([bench], seed=2))
    try:
        port = server(user_header="X-Remote-User")
        keys = {b["name"]: b["key"] for b in call(port, "GET", "/api/benchmarks")[1]["benchmarks"]}
        form = {
            "server": sim.url(simsrv),
            "model": sim.MODEL_ID,
            "benchmarks": [keys["demo-exam"]],
            "limit": 4,
            "name": "audited",
        }
        status, data, _ = call(port, "POST", "/api/runs", form, headers={"X-Remote-User": "alice"})
        assert status == 202
        assert wait_job(port, data["job"])["status"] == "done"
        q = call(port, "GET", "/api/runs/audited/review")[1]["queue"][0]
        review = {"benchmark": q["benchmark"], "id": q["id"], "verdict": "sai", "note": "a private note"}
        assert call(port, "POST", "/api/runs/audited/review", review, headers={"X-Remote-User": "bob"})[0] == 200
        assert call(port, "POST", "/api/runs/audited/review", review, headers={"X-Remote-User": "eve\x01"})[0] == 200
        assert call(port, "POST", "/api/runs/audited/review", review)[0] == 200
    finally:
        simsrv.shutdown()
        simsrv.server_close()
    events = audit(demo / "runs")
    start = next(e for e in events if e["event"] == "job.start")
    assert (start["user"], start["client"], start["run"], start["kind"]) == ("alice", "127.0.0.1", "audited", "run")
    assert start["args"]["benchmarks"] == [keys["demo-exam"]] and start["args"]["limit"] == 4 and start["ts"]
    end = next(e for e in events if e["event"] == "job.end")
    assert (end["job"], end["status"], end["run"]) == (start["job"], "done", "audited")
    reviews = [e for e in events if e["event"] == "review.save"]
    assert [e["user"] for e in reviews] == ["bob", None, None]  # a header with a control character is no user
    assert all(e["verdict"] == "sai" and e["id"] == q["id"] and e["note"] is True for e in reviews)
    assert "a private note" not in (demo / "runs" / web.AUDIT).read_text(encoding="utf-8")


def test_without_user_header_no_header_names_a_user(server, demo):
    port = server()
    q = call(port, "GET", "/api/runs/round-1/review")[1]["queue"][0]
    review = {"benchmark": q["benchmark"], "id": q["id"], "verdict": "dung"}
    spoof = {"X-Remote-User": "mallory", "X-Forwarded-User": "mallory", "Remote-User": "mallory"}
    assert call(port, "POST", "/api/runs/round-1/review", review, headers=spoof)[0] == 200
    (event,) = [e for e in audit(demo / "runs") if e["event"] == "review.save"]
    assert event["user"] is None and event["client"] == "127.0.0.1" and event["run"] == "round-1"


def test_serve_writes_json_lines_to_stderr_with_log_format_json(tmp_path):
    with pytest.raises(SystemExit):
        cli(["serve", "--runs", str(tmp_path / "r"), "--log-level", "loud"])
    with pytest.raises(SystemExit):
        cli(["serve", "--runs", str(tmp_path / "r"), "--log-format", "xml"])
    token = tmp_path / "token"
    token.write_text(TOKEN, encoding="utf-8")
    token.chmod(0o644)  # readable by others: serve warns, in JSON too
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "vieval",
            "serve",
            "--runs",
            str(tmp_path / "runs"),
            "--port",
            "0",
            "--log-format",
            "json",
            "--user-header",
            "X-Remote-User",
            "--token-file",
            str(token),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=REPO,
    )
    stderr = child_lines(proc.stderr)
    lines, port = [], None
    try:
        deadline = time.time() + 20
        while port is None and time.time() < deadline:
            try:
                line = stderr.get(timeout=max(0.1, deadline - time.time()))
            except queue.Empty:
                break
            if line is None:
                break
            lines.append(line)
            m = re.search(r"open http://127\.0\.0\.1:(\d+)/", json.loads(line)["msg"])
            port = int(m.group(1)) if m else None
        bearer = {"X-Remote-User": "carol", "Authorization": f"Bearer {TOKEN}"}
        assert port and call(port, "GET", "/api/info", headers=bearer)[0] == 200
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=30) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    while (line := stderr.get(timeout=10)) is not None:
        lines.append(line)
    out = proc.stdout.read()
    err = "".join(lines)
    parsed = [json.loads(x) for x in lines if x.strip()]  # every line on stderr is a JSON object
    assert out == ""
    access = [r for r in parsed if r["logger"] == "vieval.access"]
    assert access and access[0]["user"] == "carol" and access[0]["path"] == "/api/info"
    assert any(r["level"] == "warning" and "readable by other users" in r["msg"] for r in parsed)
    assert TOKEN not in err
