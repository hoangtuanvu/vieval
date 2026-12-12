"""Jobs the web page starts outlive the server: each is written to <run>/job.json (its state and the form that
asked for it, never a key); serve stops its jobs cleanly on SIGTERM or Ctrl-C (each marked interrupted,
nothing half-written); a restart reports interrupted jobs and `serve --resume-jobs` resumes them.
Synthetic data only; local servers on ephemeral ports."""

import http.client
import io
import json
import os
import queue
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from vieval import fsio, logs, sim, web
from vieval.cli import build_parser
from vieval.demo import build_demo_benches

REPO = str(Path(__file__).resolve().parents[1])
KEY = "sk-registered-key-for-the-jobs-test"


class Slow(BaseHTTPRequestHandler):
    """A model server that answers every chat completion "A" after ``server.delay`` seconds."""

    def log_message(self, *a):
        pass

    def do_GET(self):
        self._reply({"data": [{"id": "m"}]})

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        with self.server.lock:
            self.server.times.append(time.monotonic())
        time.sleep(self.server.delay)
        self._reply({"choices": [{"message": {"content": "A"}, "finish_reason": "stop"}]})

    def _reply(self, obj):
        data = json.dumps(obj).encode()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except OSError:
            pass


def slow_server(delay):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    srv.daemon_threads, srv.block_on_close = True, False
    srv.delay, srv.times, srv.lock = delay, [], threading.Lock()
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def url_of(srv):
    return f"http://127.0.0.1:{srv.server_address[1]}/v1"


def call(port, method, path, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    data, headers = None, {}
    if body is not None:
        data, headers = json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"}
    conn.request(method, path, body=data, headers=headers)
    r = conn.getresponse()
    payload = r.read()
    conn.close()
    return r.status, json.loads(payload)


def wait_until(check, seconds=30.0):
    """True once ``check()`` is, polled every 50 ms. The cap only bounds a failure: a shared CI runner
    under load once took more than 10 s over a three-item job that takes half a second here."""
    deadline = time.time() + seconds
    while time.time() < deadline:
        if check():
            return True
        time.sleep(0.05)
    return check()


def dead_pid():
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def exam_key(app: web.App) -> str:
    return next(k for k, ref in app.registry().items() if ref.bench.name == "demo-exam")


@pytest.fixture
def benches(tmp_path):
    return build_demo_benches(tmp_path / "bench")


def test_a_job_is_written_to_job_json_with_its_form_and_never_a_key(benches, tmp_path, monkeypatch):
    monkeypatch.setenv("JOBS_KEY", KEY)
    srv = sim.start(sim.SimModel(benches, seed=1))
    try:
        endpoints = web.parse_endpoints([], None, {"gpu": {"url": sim.url(srv), "key_env": "JOBS_KEY"}})
        app = web.App(tmp_path / "runs", [tmp_path / "bench"], endpoints=endpoints)
        key = exam_key(app)
        status, data = app.post_runs(
            {}, {"endpoint": "gpu", "model": sim.MODEL_ID, "benchmarks": [key], "limit": 3, "name": "kept"}
        )
        job = app.jobs[data["job"]["id"]]
        assert status == 202 and wait_until(lambda: not job.active)
    finally:
        srv.shutdown()
        srv.server_close()
    text = (tmp_path / "runs" / "kept" / web.JOB).read_text(encoding="utf-8")
    saved = json.loads(text)
    assert (saved["format"], saved["id"], saved["kind"], saved["run"], saved["status"]) == (
        1,
        job.id,
        "run",
        "kept",
        "done",
    )
    assert saved["args"]["endpoint"] == "gpu" and saved["args"]["benchmarks"] == [key] and saved["args"]["limit"] == 3
    assert "server" not in saved["args"] and KEY not in text and saved["finished"]


def start_serve(runs, bench, *extra):
    """`vieval serve` in a process, and its port from the banner. Its stdout is read by a thread, so a
    banner that never comes fails the test at its deadline instead of hanging it."""
    proc = subprocess.Popen(
        [sys.executable, "-m", "vieval", "serve", "--runs", str(runs), "--bench", str(bench), "--port", "0", *extra],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=REPO,
    )
    lines: queue.Queue = queue.Queue()
    threading.Thread(target=lambda: [lines.put(x) for x in iter(proc.stdout.readline, "")], daemon=True).start()
    deadline = time.time() + 20
    while time.time() < deadline:
        try:
            line = lines.get(timeout=max(0.1, deadline - time.time()))
        except queue.Empty:
            break
        if line.startswith("open http://127.0.0.1:"):
            return proc, int(line.split(":")[2].split("/")[0])
    proc.kill()
    proc.wait()
    raise AssertionError(f"serve did not start: {proc.stderr.read()}")


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_serve_stops_its_jobs_cleanly_and_a_restart_reports_and_resumes_them(benches, tmp_path, sig):
    hang = slow_server(delay=60)  # every answer takes a minute: the run is mid-way when the signal comes
    runs = tmp_path / "runs"
    run = runs / "long"
    try:
        proc, port = start_serve(runs, tmp_path / "bench")
        try:
            key = next(
                b["key"] for b in call(port, "GET", "/api/benchmarks")[1]["benchmarks"] if b["name"] == "demo-exam"
            )
            form = {
                "server": url_of(hang),
                "model": "m",
                "benchmarks": [key],
                "name": "long",
                "timeout": 120,
                "workers": 4,
            }
            status, data = call(port, "POST", "/api/runs", form)
            assert status == 202 and wait_until(lambda: len(hang.times) >= 4)
            started = time.perf_counter()
            proc.send_signal(sig)
            proc.wait(timeout=30)
            took = time.perf_counter() - started
            err = proc.stderr.read()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        assert proc.returncode == 0 and took < 10 and "Traceback" not in err, (proc.returncode, took, err)
        first = data["job"]["id"]
        meta, job = read(run / "run.json"), read(run / web.JOB)
        assert meta["status"] == "interrupted" and (job["id"], job["status"]) == (first, "interrupted")
        assert not (run / ".vieval.lock").exists() and not list(run.glob(".*.tmp"))  # nothing half-written
        for line in (run / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
            json.loads(line)

        # A restart without --resume-jobs reports the job, lists it on the page and leaves the run as it is.
        buf = io.StringIO()
        logs.setup("info", "json", stream=buf)
        try:
            srv = web.make_server(runs, [tmp_path / "bench"], port=0)
        finally:
            logs.reset()
        try:
            listed = srv.app.get_jobs({}, None)["jobs"]
            assert [(j["id"], j["status"], j["run"]) for j in listed] == [(first, "interrupted", "long")]
            warnings = [json.loads(x) for x in buf.getvalue().splitlines() if '"warning"' in x]
            assert any("long" in w["msg"] and "--resume-jobs" in w["msg"] for w in warnings)
            assert srv.app.status("long", run) == "interrupted" and read(run / web.JOB)["status"] == "interrupted"
        finally:
            srv.server_close()

        # With --resume-jobs the same job starts again where it stopped and finishes.
        hang.delay = 0
        srv = web.make_server(runs, [tmp_path / "bench"], port=0, resume_jobs=True)
        try:
            (again,) = [j for j in srv.app.jobs.values() if j.active or j.status == "done"]
            assert again.resumed_from == first and again.args["name"] == "long"
            assert wait_until(lambda: not again.active, 30) and again.status == "done", again.message
        finally:
            srv.server_close()
    finally:
        hang.shutdown()
        hang.server_close()
    meta, job = read(run / "run.json"), read(run / web.JOB)
    assert meta["status"] == "complete" and meta["finished"] and (run / "metrics.json").is_file()
    assert (job["status"], job["resumed_from"]) == ("done", first)
    starts = [
        e
        for e in map(json.loads, (runs / web.AUDIT).read_text(encoding="utf-8").splitlines())
        if e["event"] == "job.start"
    ]
    assert [e.get("resumed_from") for e in starts] == [None, first]


def test_a_crashed_servers_job_is_reported_interrupted_and_its_lock_freed(benches, tmp_path):
    runs = tmp_path / "runs"
    crashed, elsewhere, newer = runs / "crashed", runs / "elsewhere", runs / "newer"
    for folder in (crashed, elsewhere, newer):
        folder.mkdir(parents=True)
        job = {
            "format": 1,
            "id": f"id-{folder.name}",
            "kind": "run",
            "run": folder.name,
            "status": "running",
            "message": "",
            "created": "2026-12-10T00:00:00+00:00",
            "args": {"name": folder.name},
            "by": {},
        }
        (folder / web.JOB).write_text(json.dumps(job), encoding="utf-8")
    holder = {
        "host": socket.gethostname(),
        "pid": dead_pid(),
        "started": "2026-12-10T00:00:00+00:00",
        "command": "vieval serve: a run from the page",
        "nonce": "gone",
    }
    (crashed / ".vieval.lock").write_text(json.dumps(holder), encoding="utf-8")  # SIGKILL leaves its lock
    (elsewhere / ".vieval.lock").write_text(json.dumps({**holder, "host": "another-host"}), encoding="utf-8")
    (newer / web.JOB).write_text(json.dumps({**read(newer / web.JOB), "format": 99}), encoding="utf-8")
    srv = web.make_server(runs, [], port=0)
    try:
        jobs = {j["run"]: j["status"] for j in srv.app.get_jobs({}, None)["jobs"]}
    finally:
        srv.server_close()
    assert jobs == {"crashed": "interrupted"}  # a folder another host holds, or a newer format, is left alone
    saved = read(crashed / web.JOB)
    assert saved["status"] == "interrupted" and "stopped" in saved["message"]
    assert read(elsewhere / web.JOB)["status"] == "running" and read(newer / web.JOB)["format"] == 99


def test_a_lock_left_by_an_earlier_process_with_this_pid_is_stale(tmp_path, capsys):
    """In a container the server is pid 1 every time it starts: a lock naming this pid that this
    process did not take was left by the process before the restart."""
    run = tmp_path / "run"
    run.mkdir()
    before = {
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "started": "2026-12-10T00:00:00+00:00",
        "command": "vieval serve: a run from the page",
        "nonce": "from-before-the-restart",
    }
    (run / ".vieval.lock").write_text(json.dumps(before), encoding="utf-8")
    assert fsio.lock_holder(run) is None
    with fsio.run_lock(run, "vieval run"):
        assert fsio.lock_holder(run)["pid"] == os.getpid()  # the lock this process holds is not stale
    assert "taking over" in capsys.readouterr().err and not (run / ".vieval.lock").exists()


def test_a_run_folder_holding_only_its_job_can_be_started_again(benches, tmp_path):
    early = tmp_path / "runs" / "early"
    early.mkdir(parents=True)
    (early / web.JOB).write_text(
        json.dumps({"format": 1, "id": "x", "kind": "run", "run": "early", "status": "interrupted", "args": {}}),
        encoding="utf-8",
    )
    srv = sim.start(sim.SimModel(benches, seed=1))
    try:
        app = web.App(tmp_path / "runs", [tmp_path / "bench"])
        status, data = app.post_runs(
            {},
            {"server": sim.url(srv), "model": sim.MODEL_ID, "benchmarks": [exam_key(app)], "limit": 2, "name": "early"},
        )
        job = app.jobs[data["job"]["id"]]
        assert status == 202 and wait_until(lambda: not job.active) and job.status == "done"
        (early / "notes.txt").write_text("someone's file", encoding="utf-8")
        (tmp_path / "runs" / "other").mkdir()
        (tmp_path / "runs" / "other" / "notes.txt").write_text("someone's file", encoding="utf-8")
        with pytest.raises(web.ApiError) as refused:
            app.post_runs({}, {"server": sim.url(srv), "benchmarks": [exam_key(app)], "name": "other"})
        assert refused.value.status == 409
    finally:
        srv.shutdown()
        srv.server_close()


def test_a_server_that_is_stopping_starts_no_job(benches, tmp_path):
    app = web.App(tmp_path / "runs", [tmp_path / "bench"])
    assert app.shutdown(grace=0) == []
    with pytest.raises(web.ApiError) as refused:
        app.post_runs(
            {}, {"server": "http://127.0.0.1:9/v1", "model": "m", "benchmarks": [exam_key(app)], "name": "late"}
        )
    assert refused.value.status == 503 and not (tmp_path / "runs" / "late").exists()
    assert build_parser().parse_args(["serve", "--runs", "r", "--resume-jobs"]).resume_jobs is True


def test_a_job_still_writing_its_end_holds_the_run_and_never_overwrites_the_next_job(benches, tmp_path, monkeypatch):
    """From a review: the old job looked finished before it wrote job.json, so a new job of the same run
    could start, and the old job's late write replaced the new job's record."""
    srv = sim.start(sim.SimModel(benches, seed=1))
    app = web.App(tmp_path / "runs", [tmp_path / "bench"])
    gate, writing = threading.Event(), threading.Event()
    real = web.App.audit

    def slow_end(self, event, by=None, **values):
        if event == "job.end" and not gate.is_set():
            writing.set()
            gate.wait(10)  # the old job is inside its end: job.json and the audit line
        return real(self, event, by=by, **values)

    monkeypatch.setattr(web.App, "audit", slow_end)
    form = {"server": sim.url(srv), "model": sim.MODEL_ID, "benchmarks": [exam_key(app)], "limit": 2, "name": "again"}
    try:
        first = app.jobs[app.post_runs({}, form)[1]["job"]["id"]]
        assert writing.wait(10)
        with pytest.raises(web.ApiError) as busy:  # the run is not free until its job has written its end
            app.post_runs({}, form)
        assert busy.value.status == 409 and first.active
        gate.set()
        assert wait_until(lambda: not first.active)
        second = app.jobs[app.post_runs({}, form)[1]["job"]["id"]]
        assert wait_until(lambda: not second.active) and second.status == "done"
    finally:
        gate.set()
        srv.shutdown()
        srv.server_close()
    saved = read(tmp_path / "runs" / "again" / web.JOB)
    assert (saved["id"], saved["status"]) == (second.id, "done")


def test_a_malformed_job_json_is_reported_and_never_stops_the_server_from_starting(benches, tmp_path):
    bad = tmp_path / "runs" / "odd"
    bad.mkdir(parents=True)
    job = {
        "format": 1,
        "id": "odd1",
        "kind": "run",
        "run": "odd",
        "status": "running",
        "args": {"name": "odd", "benchmarks": "not-a-list", "workers": {"x": 1}},
    }
    (bad / web.JOB).write_text(json.dumps(job), encoding="utf-8")
    (bad / "run.json").write_text(
        json.dumps({"format": 1, "status": "running", "counts": {"items": "junk"}}), encoding="utf-8"
    )
    srv = web.make_server(tmp_path / "runs", [tmp_path / "bench"], port=0, resume_jobs=True)
    try:
        (listed,) = srv.app.get_jobs({}, None)["jobs"]
        assert listed["status"] == "interrupted" and "could not resume" in listed["message"]
    finally:
        srv.server_close()


def test_resume_targets_the_folder_its_job_json_is_in(benches, tmp_path, monkeypatch):
    folder = tmp_path / "runs" / "here"
    folder.mkdir(parents=True)
    job = {
        "format": 1,
        "id": "h1",
        "kind": "run",
        "run": "here",
        "status": "running",
        "args": {"name": "elsewhere", "benchmarks": [], "server": "http://127.0.0.1:9/v1"},
    }
    (folder / web.JOB).write_text(json.dumps(job), encoding="utf-8")
    asked = []
    monkeypatch.setattr(web.App, "post_runs", lambda self, q, body, resumed_from=None: asked.append(body["name"]))
    srv = web.make_server(tmp_path / "runs", [], port=0, resume_jobs=True)
    srv.server_close()
    assert asked == ["here"]


def test_while_serve_drains_its_jobs_it_still_answers_and_health_says_stopping(tmp_path, monkeypatch):
    """From a review: the listener was closed before the jobs were stopped, so a load balancer never saw
    "stopping", only a refused connection."""
    from vieval.demo import main as demo_main

    assert demo_main(tmp_path / "demo", progress=lambda *_: None) == 0
    release, scoring = threading.Event(), threading.Event()
    monkeypatch.setattr(web, "score_run", lambda *a, **kw: (scoring.set(), release.wait(20)))
    srv = web.make_server(tmp_path / "demo" / "runs", [tmp_path / "demo" / "bench"], port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    assert call(port, "POST", "/api/runs/round-0/score", {})[0] == 202 and scoring.wait(10)
    stopper = threading.Thread(target=web.stop_serving, args=(srv, 20.0), daemon=True)
    stopper.start()
    try:
        assert wait_until(lambda: call(port, "GET", "/healthz") == (503, {"status": "stopping"}))
        assert call(port, "GET", "/api/jobs")[0] == 200  # the page still answers while the scoring ends
        assert call(port, "POST", "/api/runs/round-1/score", {})[0] == 503  # but no new job starts
    finally:
        release.set()
    stopper.join(20)
    assert not stopper.is_alive()
    with pytest.raises(OSError):
        call(port, "GET", "/healthz")


def test_the_banner_shows_a_usable_address():
    assert web.banner_url("127.0.0.1", 8765, tls=False) == "http://127.0.0.1:8765/"
    assert web.banner_url("[::1]", 8765, tls=True) == "https://[::1]:8765/"
    assert web.banner_url("::1", 9, tls=False) == "http://[::1]:9/"
    assert web.banner_url("0.0.0.0", 8765, tls=True) == f"https://{socket.gethostname()}:8765/"
