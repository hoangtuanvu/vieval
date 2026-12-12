"""A run that fails must not look like a result: failed calls are left out of scores and comparisons,
an error budget decides the exit code, and the run says it is incomplete everywhere it is read.
Synthetic data only; the model is vieval.sim."""

import json
import random
import signal
import socket
import subprocess
import sys
import threading
import time
from email.utils import formatdate
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from vieval import run as runmod
from vieval import score as score_mod
from vieval import sim, web
from vieval.cli import main as cli
from vieval.demo import build_demo_benches
from vieval.report import compare, load_run, progress_card, render
from vieval.run import Endpoint, EndpointError, run_benchmarks
from vieval.score import score_run
from vieval.stats import mcnemar_p

QUIET = dict(progress=lambda *_: None)
REPO = str(Path(__file__).resolve().parents[1])
ALWAYS_RIGHT = sim.Profile(
    verbose=0, tone=0, nfd=0, iy=0, diacritics=0, english=0, han=0, wrong=0, choice_right=1.0, yes_no_right=1.0
)


@pytest.fixture
def benches(tmp_path):
    return build_demo_benches(tmp_path / "bench")


def start(benches, profile=None, fail=None, fail_all=None, seed=1):
    model = sim.SimModel(benches, profile=profile or ALWAYS_RIGHT, seed=seed)
    model.fail = dict(fail or {})
    model.fail_all = fail_all
    return model, sim.start(model)


def stop(srv):
    srv.shutdown()
    srv.server_close()


def wait_until(check, seconds=5.0):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if check():
            return True
        time.sleep(0.05)
    return check()


def exam_ids(n):
    return [f"demo-exam/test/{i:04d}" for i in range(n)]


def run_cli(srv, bench, out, *extra):
    return cli(["run", "--server", sim.url(srv), "--bench", str(bench.root), "--out", str(out), *extra])


def test_a_run_whose_every_call_fails_exits_3_unfinished_and_unscored(benches, tmp_path, capsys):
    """The audit: every call HTTP 400, yet exit 0, `finished` set and a fair score of 0.0."""
    model, srv = start(benches, fail_all=400)
    try:
        assert run_cli(srv, benches[1], tmp_path / "run") == 3
    finally:
        stop(srv)
    out = capsys.readouterr()
    assert "incomplete" in out.out + out.err
    meta = json.loads((tmp_path / "run" / "run.json").read_text(encoding="utf-8"))
    assert meta["status"] == "incomplete" and "finished" not in meta
    assert meta["counts"] == {"items": 12, "answered": 0, "errors": 12, "missing": 0}
    m = json.loads((tmp_path / "run" / "metrics.json").read_text(encoding="utf-8"))
    b = m["benchmarks"][0]
    assert m["status"] == "incomplete" and b["status"] == "incomplete"
    assert b["primary"]["fair"] is None and b["primary"]["official"] is None
    assert (b["answered"], b["errors"], b["left_out"]) == (0, 12, 12)
    assert b["error_kinds"] == {"request": 12}  # why: the server refused each request (HTTP 400)


def test_failed_items_are_left_out_of_the_score_not_scored_wrong(benches, tmp_path):
    model, srv = start(benches, fail={i: 400 for i in exam_ids(4)})
    try:
        run_benchmarks([benches[1]], Endpoint(url=sim.url(srv)), tmp_path / "run", lang="vi", **QUIET)
    finally:
        stop(srv)
    b = score_run(tmp_path / "run")["benchmarks"][0]
    assert (b["items"], b["answered"], b["errors"], b["missing"], b["left_out"]) == (12, 8, 4, 0, 4)
    assert b["error_kinds"] == {"request": 4}
    assert b["primary"]["fair"] == 1.0 and b["primary"]["official"] == 1.0  # 8 of 8 right, not 8 of 12
    assert b["by_task"]["choice"]["fair"] == 1.0 and b["status"] == "incomplete"
    rows = [json.loads(x) for x in (tmp_path / "run" / "scores.jsonl").read_text(encoding="utf-8").splitlines()]
    failed = [r for r in rows if r["id"] in exam_ids(4)]
    assert all(r["answered"] is False and r["fair"] is None and r["parsed"] is None for r in failed)


def test_the_error_budget_sets_the_exit_code_and_the_run_stays_incomplete(benches, tmp_path):
    model, srv = start(benches, fail={i: 400 for i in exam_ids(4)})
    try:
        for budget, code in (("4", 0), ("3", 3), ("34%", 0), ("30%", 3), ("0", 3)):
            out = tmp_path / f"run-{budget.replace('%', 'pct')}"
            assert run_cli(srv, benches[1], out, "--max-errors", budget) == code, budget
            meta = json.loads((out / "run.json").read_text(encoding="utf-8"))
            assert meta["status"] == "incomplete" and "finished" not in meta and meta["max_errors"] == budget
        assert (
            cli(
                [
                    "run",
                    "--server",
                    sim.url(srv),
                    "--bench",
                    str(benches[1].root),
                    "--out",
                    str(tmp_path / "x"),
                    "--max-errors",
                    "lots",
                ]
            )
            == 2
        )
    finally:
        stop(srv)


def test_a_complete_run_says_so_and_a_resume_retries_only_the_failed_items(benches, tmp_path):
    model, srv = start(benches, fail={i: 503 for i in exam_ids(3)})
    ep = Endpoint(url=sim.url(srv), retries=0)
    try:
        res = run_benchmarks([benches[1]], ep, tmp_path / "run", lang="vi", **QUIET)
        assert (res.status, res.answered, res.errors, res.ok) == ("incomplete", 9, 3, False)
        model.fail = {}
        asked = len(srv.bodies)
        res = run_benchmarks([benches[1]], ep, tmp_path / "run", lang="vi", **QUIET)
        assert len(srv.bodies) - asked == 3 and (res.status, res.ok) == ("complete", True)
    finally:
        stop(srv)
    meta = json.loads((tmp_path / "run" / "run.json").read_text(encoding="utf-8"))
    assert meta["status"] == "complete" and meta["finished"] and meta["counts"]["answered"] == 12
    assert meta["benchmarks"][0]["errors"] == 0 and meta["benchmarks"][0]["missing"] == 0
    assert score_run(tmp_path / "run")["status"] == "complete"


def test_comparisons_pair_only_items_both_runs_answered_and_say_how_many_were_dropped(benches, tmp_path):
    profile = sim.Profile(choice_right=0.6, yes_no_right=0.6)
    for name, fail in (("a", {}), ("b", {i: 400 for i in exam_ids(3)})):
        model, srv = start(benches, profile=profile, fail=fail, seed=7 if name == "a" else 8)
        try:
            run_benchmarks([benches[1]], Endpoint(url=sim.url(srv)), tmp_path / name, lang="vi", **QUIET)
        finally:
            stop(srv)
        score_run(tmp_path / name)
    a, b = load_run(tmp_path / "a"), load_run(tmp_path / "b")
    (row,) = compare(a, b)
    assert row["items"] == 9 and row["dropped"] == 3
    xa = [r["fair"] for r in a.scores if r["id"] not in exam_ids(3)]
    xb = [r["fair"] for r in b.scores if r["id"] not in exam_ids(3)]
    assert row["mcnemar_p"] == pytest.approx(mcnemar_p(xa, xb))
    report = render([a, b], "md")
    assert "Incomplete" in report and "3 without an answer left out" in report
    assert "Incomplete" in progress_card([a, b])
    assert "Incomplete" in render([a, b], "html")


def test_the_web_shows_an_incomplete_run_and_keeps_failed_items_out_of_right_and_wrong(benches, tmp_path):
    runs = tmp_path / "runs"
    model, srv = start(benches, fail={i: 400 for i in exam_ids(3)})
    try:
        run_benchmarks([benches[1]], Endpoint(url=sim.url(srv)), runs / "partial", lang="vi", **QUIET)
        model.fail = {}
        run_benchmarks([benches[1]], Endpoint(url=sim.url(srv)), runs / "whole", lang="vi", **QUIET)
    finally:
        stop(srv)
    score_run(runs / "partial")
    score_run(runs / "whole")
    app = web.App(runs, [tmp_path / "bench"])
    board = {r["name"]: r for r in app.get_leaderboard({}, None)["runs"]}
    assert board["partial"]["status"] == "incomplete" and board["whole"]["status"] == "done"
    cell = board["partial"]["benchmarks"]["demo-exam"]
    assert cell["status"] == "incomplete" and cell["left_out"] == 3 and cell["fair"] == 1.0
    # Why, for the page to say: the kinds of the failed calls, and where the run came from (not Gym).
    assert cell["error_kinds"] == {"request": 3} and board["partial"]["source"] is None
    assert board["whole"]["benchmarks"]["demo-exam"]["error_kinds"] == {}
    run = app.get_run({}, None, "partial")
    assert run["status"] == "incomplete" and run["meta"]["status"] == "incomplete"
    assert run["meta"]["counts"]["errors"] == 3
    assert run["benchmarks"][0]["error_kinds"] == {"request": 3} and run["meta"]["source"] is None
    # Metrics scored before they held the kinds: the page counts them in predictions.jsonl instead.
    mf = runs / "partial" / "metrics.json"
    old = json.loads(mf.read_text(encoding="utf-8"))
    for b in old["benchmarks"]:
        b.pop("error_kinds")
    mf.write_text(json.dumps(old), encoding="utf-8")
    again = web.App(runs, [tmp_path / "bench"])
    board = {r["name"]: r for r in again.get_leaderboard({}, None)["runs"]}  # by name: two runs of one second sort
    assert board["partial"]["benchmarks"]["demo-exam"]["error_kinds"] == {"request": 3}  # either way
    assert again.get_run({}, None, "partial")["benchmarks"][0]["error_kinds"] == {"request": 3}
    items = app.get_items({"size": ["200"]}, None, "partial")
    assert items["counts"]["noanswer"] == 3 and items["counts"]["wrong"] == 0 and items["counts"]["right"] == 9
    assert items["counts"]["differ"] == 0
    rows = web.App(runs, [tmp_path / "bench"]).get_compare({"a": ["whole"], "b": ["partial"]}, None)["rows"]
    assert rows[0]["items"] == 9 and rows[0]["dropped"] == 3


# --- demo --out ------------------------------------------------------------------------------------


def test_demo_never_deletes_a_folder_it_did_not_write(tmp_path, capsys):
    """The audit: `demo --out` on a run folder wiped it, review.json included."""
    work = tmp_path / "work"
    (work / "runs" / "ckpt").mkdir(parents=True)
    (work / "runs" / "ckpt" / "review.json").write_text('{"verdicts": {}}', encoding="utf-8")
    assert cli(["demo", "--out", str(work)]) == 2
    assert (work / "runs" / "ckpt" / "review.json").read_text(encoding="utf-8") == '{"verdicts": {}}'
    assert "not empty" in capsys.readouterr().err
    a_file = tmp_path / "notes.txt"
    a_file.write_text("x", encoding="utf-8")
    assert cli(["demo", "--out", str(a_file)]) == 2 and a_file.read_text(encoding="utf-8") == "x"
    empty = tmp_path / "empty"
    empty.mkdir()
    assert cli(["demo", "--out", str(empty)]) == 0 and (empty / ".vieval-demo").is_file()
    (empty / "report.md").write_text("old", encoding="utf-8")
    assert cli(["demo", "--out", str(empty)]) == 0  # its own output: replaced
    assert (empty / "report.md").read_text(encoding="utf-8") != "old"
    assert cli(["demo", "--out", str(tmp_path / "new" / "deep")]) == 0


# --- interrupt and retry ---------------------------------------------------------------------------


class Scripted(BaseHTTPRequestHandler):
    """Answers POSTs from ``server.script``: a list of (status, headers, sleep) consumed in order, the
    last one repeating. 200 answers a valid chat completion."""

    def log_message(self, *a):
        pass

    def do_GET(self):
        self._reply(200, {"data": [{"id": "m"}]})

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        with self.server.lock:
            self.server.times.append(time.monotonic())
            step = self.server.script[min(len(self.server.times), len(self.server.script)) - 1]
        status, headers, sleep = step
        if sleep:
            time.sleep(sleep)
        body = (
            {"choices": [{"message": {"content": "A"}, "finish_reason": "stop"}]}
            if status == 200
            else {"error": {"message": "busy"}}
        )
        self._reply(status, body, headers)

    def _reply(self, code, obj, headers=()):
        data = json.dumps(obj).encode()
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for k, v in headers:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)
        except OSError:
            pass


def scripted(*script):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Scripted)
    srv.daemon_threads = True
    srv.block_on_close = False
    srv.script, srv.times, srv.lock = list(script), [], threading.Lock()
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def url_of(srv):
    return f"http://127.0.0.1:{srv.server_address[1]}/v1"


def closed_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_retry_after_and_backoff_with_jitter():
    assert runmod.retry_after("3") == 3.0 and runmod.retry_after(None) is None and runmod.retry_after("soon") is None
    later = runmod.retry_after(formatdate(time.time() + 5, usegmt=True))
    assert 3.5 <= later <= 5.5
    assert runmod.retry_after(formatdate(time.time() - 60, usegmt=True)) == 0.0
    rng = random.Random(1)
    waits = [runmod.backoff(2, None, 1.0, rng) for _ in range(50)]
    assert all(2.0 <= w <= 4.0 for w in waits) and len(set(waits)) > 40  # 2**2 seconds, jittered
    assert all(2.0 <= runmod.backoff(0, 2.0, 1.0, rng) <= 3.0 for _ in range(20))  # the server's wait, plus jitter
    assert runmod.backoff(9, 10_000, 1.0, rng) <= 121  # never longer than two minutes


@pytest.mark.parametrize("header", ["seconds", "date"])
def test_a_retry_waits_what_the_server_says(header):
    value = "1" if header == "seconds" else formatdate(time.time() + 2, usegmt=True)
    srv = scripted((429, [("Retry-After", value)], 0), (200, [], 0))
    try:
        assert runmod.post(Endpoint(url=url_of(srv), backoff=0.01), "/chat/completions", {})["choices"]
        assert len(srv.times) == 2 and srv.times[1] - srv.times[0] >= 0.95
    finally:
        srv.shutdown()


def test_a_read_timeout_is_retried_once_only():
    srv = scripted((200, [], 3))
    try:
        t = time.perf_counter()
        with pytest.raises(EndpointError, match="no answer within 0.4 s"):
            runmod.post(Endpoint(url=url_of(srv), timeout=0.4, retries=3, backoff=0.01), "/chat/completions", {})
        assert len(srv.times) == 2 and time.perf_counter() - t < 2.5
    finally:
        srv.shutdown()


def test_a_stop_ends_the_backoff_at_once():
    srv = scripted((503, [("Retry-After", "30")], 0))
    stop = threading.Event()
    threading.Timer(0.3, stop.set).start()
    try:
        t = time.perf_counter()
        with pytest.raises(runmod.Stopped):
            runmod.post(Endpoint(url=url_of(srv)), "/chat/completions", {}, stop=stop)
        assert time.perf_counter() - t < 1.5 and len(srv.times) == 1
    finally:
        srv.shutdown()


def test_only_http_and_https_addresses_are_ever_opened(tmp_path, capsys):
    """urllib opens file:, ftp: and data: URLs too: a model server is http(s) or nothing."""
    secret = tmp_path / "secret.json"
    secret.write_text('{"data": [{"id": "read-from-disk"}]}', encoding="utf-8")
    for url in (secret.as_uri(), "ftp://127.0.0.1/v1", "data:application/json,{}"):
        with pytest.raises(EndpointError, match="http:// or https://"):
            runmod.models(Endpoint(url=url))
    with pytest.raises(SystemExit) as stopped:
        cli(["doctor", "--server", secret.parent.as_uri()])
    assert stopped.value.code == 2 and "http:// or https://" in capsys.readouterr().err


def test_a_run_stops_after_consecutive_failures_to_reach_the_endpoint(benches, tmp_path):
    ep = Endpoint(url=f"http://127.0.0.1:{closed_port()}/v1", model="m", retries=0)
    res = run_benchmarks(
        [benches[0]], ep, tmp_path / "run", lang="vi", workers=2, max_consecutive_failures=5, max_errors="100%", **QUIET
    )
    assert res.status == "incomplete" and not res.ok and "in a row" in res.reason and res.missing > 0
    meta = json.loads((tmp_path / "run" / "run.json").read_text(encoding="utf-8"))
    assert meta["status"] == "incomplete" and "in a row" in meta["reason"] and "finished" not in meta
    assert (
        cli(
            [
                "run",
                "--server",
                ep.url,
                "--model",
                "m",
                "--bench",
                str(benches[0].root),
                "--out",
                str(tmp_path / "cli"),
                "--max-consecutive-failures",
                "3",
                "--max-errors",
                "100%",
                "--retries",
                "0",
            ]
        )
        == 3
    )


def interrupt_run(tmp_path, benches, sig):
    srv = scripted((200, [], 60))  # every request hangs
    out = tmp_path / f"run-{sig}"
    # A shell's background job (`cmd &`) starts with Ctrl-C ignored, and Python leaves it ignored,
    # as a background job should. A handler is reset to the default across exec, so the child
    # starts with Ctrl-C at its default and the test asks what a foreground Ctrl-C does, wherever
    # the suite runs.
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "vieval",
                "run",
                "--server",
                url_of(srv),
                "--model",
                "m",
                "--bench",
                str(benches[1].root),
                "--out",
                str(out),
                "--timeout",
                "3",
                "--workers",
                "4",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=REPO,
        )
    finally:
        if previous is not None:
            signal.signal(signal.SIGINT, previous)
    try:
        assert wait_until(lambda: len(srv.times) >= 4)
        t = time.perf_counter()
        proc.send_signal(sig)
        out_text, err = proc.communicate(timeout=30)
        took = time.perf_counter() - t
    finally:
        srv.shutdown()
    return proc.returncode, err, took, json.loads((out / "run.json").read_text(encoding="utf-8")), out


@pytest.mark.parametrize("sig,code", [(signal.SIGINT, 130), (signal.SIGTERM, 143)])
def test_ctrl_c_ends_a_run_at_once_without_a_traceback(benches, tmp_path, sig, code):
    """The audit: Ctrl-C took 17 s at --timeout 3 and printed a traceback."""
    returncode, err, took, meta, out = interrupt_run(tmp_path, benches, sig)
    assert returncode == code and took < 1.5, (returncode, took, err)
    assert "Traceback" not in err and "interrupted" in err
    assert meta["status"] == "interrupted" and "finished" not in meta and not (out / ".vieval.lock").exists()


def test_the_web_stop_button_stops_a_run_at_once(benches, tmp_path):
    srv = scripted((200, [], 60))
    runs = tmp_path / "runs"
    app = web.App(runs, [tmp_path / "bench"])
    key = next(k for k, ref in app.registry().items() if ref.bench.name == "demo-exam")
    try:
        status, data = app.post_runs(
            {}, {"server": url_of(srv), "model": "m", "benchmarks": [key], "name": "hang", "timeout": 30}
        )
        job = app.jobs[data["job"]["id"]]
        assert wait_until(lambda: len(srv.times) >= 1)
        t = time.perf_counter()
        app.post_stop({}, {}, job.id)
        assert wait_until(lambda: not job.active, 3) and time.perf_counter() - t < 2
        assert job.status == "stopped"
        assert json.loads((runs / "hang" / "run.json").read_text(encoding="utf-8"))["status"] == "interrupted"
    finally:
        srv.shutdown()


# --- provenance ------------------------------------------------------------------------------------


def sim_run(benches, out, *, limit=3, **ep_kw):
    model, srv = start(benches)
    try:
        return run_benchmarks([benches[1]], Endpoint(url=sim.url(srv), **ep_kw), out, lang="vi", limit=limit, **QUIET)
    finally:
        stop(srv)


def test_run_json_records_how_the_answers_were_generated(benches, tmp_path):
    sim_run(
        benches,
        tmp_path / "run",
        system="Bạn là trợ lý.",
        extra={"top_p": 0.9},
        thinking=False,
        image_mode="base64",
        video_mode="http",
        media_base_url="http://127.0.0.1:9/media",
    )
    meta = json.loads((tmp_path / "run" / "run.json").read_text(encoding="utf-8"))
    gen = meta["generation"]
    assert gen == {
        "model": "simulated-vlm",
        "lang": "vi",
        "system": "Bạn là trợ lý.",
        "extra_body": {"top_p": 0.9},
        "so_style": "structured",
        "thinking": False,
        "thinking_budget": 2048,
        "image_mode": "base64",
        "video_mode": "http",
        "temperature": 0.0,
        "seed": 2026,
    }
    (entry,) = meta["benchmarks"]
    assert entry["card_sha256"] == runmod.sha256(benches[1].root / "benchmark.json")
    assert entry["split_sha256"] == runmod.sha256(benches[1].root / "test.jsonl")
    assert entry["max_tokens"] == {"short": 64, "choice": 16, "yes_no": 16, "open": 512, "temporal": 64}
    assert len(entry["prompt_sha256"]) == 64


def test_resume_refuses_changed_settings_unless_told_to_allow_them(benches, tmp_path):
    sim_run(benches, tmp_path / "run")
    for change, word in (
        ({"system": "Khác."}, "system"),
        ({"extra": {"top_p": 0.5}}, "extra_body"),
        ({"thinking": True}, "thinking"),
        ({"temperature": 0.7}, "temperature"),
        ({"image_mode": "file"}, "image_mode"),
    ):
        with pytest.raises(runmod.SettingsChanged, match=word):
            sim_run(benches, tmp_path / "run", limit=4, **change)
    model, srv = start(benches)
    try:
        res = run_benchmarks(
            [benches[1]],
            Endpoint(url=sim.url(srv), system="Khác."),
            tmp_path / "run",
            lang="vi",
            limit=4,
            allow_changed_settings=True,
            **QUIET,
        )
        assert res.status == "complete" and len(srv.bodies) == 1
        assert run_cli(srv, benches[1], tmp_path / "run", "--limit", "5") == 2  # back to the old settings
        assert run_cli(srv, benches[1], tmp_path / "run", "--limit", "5", "--allow-changed-settings") == 0
    finally:
        stop(srv)
    meta = json.loads((tmp_path / "run" / "run.json").read_text(encoding="utf-8"))
    assert [c["changes"][0].split(":")[0] for c in meta["settings_changed"]] == ["system", "system"]


def test_resume_refuses_a_benchmark_whose_files_changed(benches, tmp_path):
    sim_run(benches, tmp_path / "run")
    split = benches[1].root / "test.jsonl"
    split.write_text(split.read_text(encoding="utf-8").replace("Hà Nội", "Hải Phòng"), encoding="utf-8")
    with pytest.raises(runmod.SettingsChanged, match="split_sha256"):
        sim_run(benches, tmp_path / "run")


def test_score_checks_the_benchmark_files_against_the_run(benches, tmp_path, capsys):
    sim_run(benches, tmp_path / "run")
    assert score_run(tmp_path / "run")["provenance"] == {"checked": 1, "changed": []}
    split = benches[1].root / "test.jsonl"
    split.write_text(split.read_text(encoding="utf-8").replace("Hà Nội", "Hải Phòng"), encoding="utf-8")
    capsys.readouterr()
    m = score_run(tmp_path / "run")
    assert "changed since the run" in capsys.readouterr().err
    assert len(m["provenance"]["changed"]) == 1 and "test.jsonl" in m["provenance"]["changed"][0]
    before = (tmp_path / "run" / "metrics.json").read_bytes()
    with pytest.raises(score_mod.ProvenanceError, match="test.jsonl"):
        score_run(tmp_path / "run", strict=True)
    assert (tmp_path / "run" / "metrics.json").read_bytes() == before
    assert cli(["score", str(tmp_path / "run"), "--strict"]) == 1
    assert cli(["score", str(tmp_path / "run")]) == 0
    assert "changed since the run" in render([load_run(tmp_path / "run")], "md")


def test_a_run_folder_from_an_older_vieval_resumes(benches, tmp_path):
    sim_run(benches, tmp_path / "run")
    meta_path = tmp_path / "run" / "run.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for key in ("generation", "status", "counts", "ended", "max_errors"):
        meta.pop(key, None)
    for entry in meta["benchmarks"]:
        for key in ("split_sha256", "max_tokens", "prompt_sha256", "answered", "errors", "missing"):
            entry.pop(key, None)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    res = sim_run(benches, tmp_path / "run", limit=4)
    assert res.status == "complete" and json.loads(meta_path.read_text(encoding="utf-8"))["generation"]["seed"] == 2026
    with pytest.raises(runmod.SettingsChanged, match="so_style"):
        sim_run(benches, tmp_path / "run", limit=4, so_style="guided")


def test_the_web_refuses_to_resume_a_run_under_other_settings(benches, tmp_path):
    runs = tmp_path / "runs"
    model, srv = start(benches)
    try:
        run_benchmarks(
            [benches[1]], Endpoint(url=sim.url(srv), thinking=False), runs / "r", lang="vi", limit=2, **QUIET
        )
        app = web.App(runs, [tmp_path / "bench"])
        key = next(k for k, ref in app.registry().items() if ref.bench.name == "demo-exam")
        form = {"server": sim.url(srv), "benchmarks": [key], "name": "r", "limit": 2}
        with pytest.raises(web.ApiError) as e:
            app.post_runs({}, {**form, "thinking": "on"})
        assert e.value.status == 409 and "thinking" in str(e.value)
    finally:
        stop(srv)
