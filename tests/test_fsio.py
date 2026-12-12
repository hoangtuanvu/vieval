"""Files on disk: written whole (a crash leaves the old file or the new one, never half), a run folder
locked while one process works in it, and every JSON file versioned. Synthetic data only."""

import json
import os
import socket
import subprocess
import sys
import threading

import pytest

from vieval import fsio, sim, web
from vieval.cli import main as cli
from vieval.data import load_benchmark, write_benchmark
from vieval.demo import build_demo_benches
from vieval.report import load_run
from vieval.run import Endpoint, read_predictions, run_benchmarks
from vieval.score import score_run

QUIET = dict(progress=lambda *_: None)


@pytest.fixture
def benches(tmp_path):
    return build_demo_benches(tmp_path / "bench")


def answered_run(benches, out, limit=4):
    model = sim.SimModel(benches, seed=1)
    srv = sim.start(model)
    try:
        run_benchmarks(benches[:1], Endpoint(url=sim.url(srv)), out, lang="vi", limit=limit, **QUIET)
    finally:
        srv.shutdown()
        srv.server_close()
    return srv


def temps(folder):
    return sorted(p.name for p in folder.iterdir() if p.name.endswith(".tmp"))


# --- atomic writes ---------------------------------------------------------------------------------


def test_an_atomic_write_replaces_the_file_whole_and_leaves_no_temp(tmp_path):
    target = tmp_path / "metrics.json"
    fsio.atomic_write_json(target, {"a": "Hòa Bình"})
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": "Hòa Bình"}
    assert target.read_text(encoding="utf-8").endswith("}\n") and "Hòa" in target.read_text(encoding="utf-8")
    fsio.atomic_write_jsonl(tmp_path / "scores.jsonl", [{"i": 1}, {"i": 2}])
    assert (tmp_path / "scores.jsonl").read_text(encoding="utf-8") == '{"i": 1}\n{"i": 2}\n'
    assert temps(tmp_path) == []


def test_a_writer_that_dies_half_way_leaves_the_old_file(tmp_path):
    target = tmp_path / "scores.jsonl"
    target.write_text("old\n", encoding="utf-8")

    def rows():
        yield {"i": 1}
        raise RuntimeError("the process died here")

    with pytest.raises(RuntimeError):
        fsio.atomic_write_jsonl(target, rows())
    assert target.read_text(encoding="utf-8") == "old\n" and temps(tmp_path) == []


def test_an_atomic_write_keeps_the_mode_the_operator_gave_the_file(tmp_path):
    target = tmp_path / "run.json"
    target.write_text("{}", encoding="utf-8")
    os.chmod(target, 0o640)
    fsio.atomic_write_json(target, {"x": 1})
    assert (target.stat().st_mode & 0o777) == 0o640


def test_every_result_file_is_written_atomically(benches, tmp_path, monkeypatch):
    """With the final rename failing (a full disk, a crash), each file keeps its old content, though
    each writer was about to change it."""
    run = tmp_path / "run"
    answered_run(benches, run)
    score_run(run)
    (run / "review.json").write_text(json.dumps({"verdicts": {}}), encoding="utf-8")
    meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
    (run / "run.json").write_text(
        json.dumps(dict(meta, started="1999-01-01T00:00:00+00:00", finished="1999-01-01T00:00:00+00:00")),
        encoding="utf-8",
    )
    card = benches[1].root / "benchmark.json"
    app = web.App(tmp_path, [tmp_path / "bench"])
    bench, item_id = next(iter(read_predictions(run / "predictions.jsonl")))

    def boom(src, dst):
        raise OSError(28, "No space left on device")

    def unchanged(path, call):
        before = path.read_bytes()
        with monkeypatch.context() as m:
            m.setattr(os, "replace", boom)
            with pytest.raises(OSError):
                call()
        assert path.read_bytes() == before, path.name
        assert temps(path.parent) == [], path.name

    unchanged(
        run / "review.json", lambda: app.post_review({}, {"benchmark": bench, "id": item_id, "verdict": "dung"}, "run")
    )
    unchanged(
        run / "run.json",
        lambda: run_benchmarks(
            benches[:1], Endpoint(url="http://127.0.0.1:9/v1", model="simulated-vlm"), run, lang="vi", limit=4, **QUIET
        ),
    )
    unchanged(
        card,
        lambda: write_benchmark(benches[1].root, dict(benches[1].card, title="changed"), {"test": benches[1].items()}),
    )
    for name in ("metrics.json", "scores.jsonl"):
        (run / name).write_text('{"old": true}\n', encoding="utf-8")
        unchanged(run / name, lambda: score_run(run))


def test_resume_asks_again_an_item_whose_line_was_torn(benches, tmp_path):
    run = tmp_path / "run"
    answered_run(benches, run)
    pred = run / "predictions.jsonl"
    lines = pred.read_text(encoding="utf-8").splitlines()
    torn = json.loads(lines[-1])
    pred.write_text("\n".join(lines[:-1]) + "\n" + lines[-1][:25], encoding="utf-8")  # cut mid-line, no newline
    assert (torn["benchmark"], torn["id"]) not in read_predictions(pred)
    srv = answered_run(benches, run)
    assert len(srv.bodies) == 1  # only the torn item is asked again
    preds = read_predictions(pred)
    assert len(preds) == 4 and all(r["error"] is None for r in preds.values())
    assert score_run(run)["benchmarks"][0]["answered"] == 4


def test_a_line_that_is_json_but_not_an_answer_is_skipped(tmp_path):
    pred = tmp_path / "predictions.jsonl"
    good = {"benchmark": "b", "id": "1", "prediction": "Có", "error": None}
    pred.write_text("\n".join([json.dumps(good), "123", '"text"', "[1, 2]", "null"]) + "\n", encoding="utf-8")
    assert read_predictions(pred) == {("b", "1"): good}


def test_a_benchmark_card_is_written_whole(tmp_path):
    bench = write_benchmark(
        tmp_path / "b", {"name": "b"}, {"test": [{"id": "1", "task": "short", "question": "?", "answers": ["x"]}]}
    )
    assert load_benchmark(bench.root).card["splits"]["test"]["items"] == 1 and temps(bench.root) == []


# --- the run-folder lock ---------------------------------------------------------------------------


def dead_pid():
    """The pid of a process that has exited."""
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def hold(folder, ready, release, command="vieval run"):
    """Hold the folder's lock in another thread, as another process would, until ``release`` is set."""

    def body():
        with fsio.run_lock(folder, command):
            ready.set()
            release.wait(10)

    t = threading.Thread(target=body, daemon=True)
    t.start()
    assert ready.wait(5)
    return t


def test_a_folder_in_use_refuses_a_second_run_and_a_score(benches, tmp_path, capsys):
    run = tmp_path / "run"
    answered_run(benches, run)
    ready, release = threading.Event(), threading.Event()
    t = hold(run, ready, release)
    try:
        holder = json.loads((run / ".vieval.lock").read_text(encoding="utf-8"))
        assert (
            holder["pid"] == os.getpid()
            and holder["host"] == socket.gethostname()
            and holder["command"] == "vieval run"
        )
        assert holder["started"]
        with pytest.raises(fsio.Locked, match=f"pid {os.getpid()}"):
            run_benchmarks(benches[:1], Endpoint(url="http://127.0.0.1:9/v1", model="m"), run, lang="vi", **QUIET)
        with pytest.raises(fsio.Locked, match="--break-lock"):
            score_run(run)
        assert (
            cli(
                [
                    "run",
                    "--server",
                    "http://127.0.0.1:9/v1",
                    "--model",
                    "simulated-vlm",
                    "--bench",
                    str(benches[0].root),
                    "--out",
                    str(run),
                    "--limit",
                    "4",
                ]
            )
            == 2
        )
        assert "in use" in capsys.readouterr().err
        assert cli(["score", str(run)]) == 2
    finally:
        release.set()
        t.join(5)
    assert not (run / ".vieval.lock").exists()
    assert score_run(run)["benchmarks"][0]["answered"] == 4  # free again


def test_two_runs_on_one_folder_ask_each_item_once(benches, tmp_path):
    """The audit's probe: two `run` processes on one --out asked every item twice. Now one waits out."""
    model = sim.SimModel(benches, seed=1)
    srv = sim.start(model)
    outcomes = []
    gate = threading.Barrier(2)

    def one():
        gate.wait()
        try:
            run_benchmarks(benches[:1], Endpoint(url=sim.url(srv)), tmp_path / "run", lang="vi", workers=4, **QUIET)
            outcomes.append("ran")
        except fsio.Locked:
            outcomes.append("locked")

    try:
        threads = [threading.Thread(target=one) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
    finally:
        srv.shutdown()
        srv.server_close()
    assert sorted(outcomes) == ["locked", "ran"] and len(srv.bodies) == 24


def test_a_lock_left_by_a_dead_process_on_this_host_is_taken_over(benches, tmp_path, capsys):
    run = tmp_path / "run"
    run.mkdir()
    stale = {
        "host": socket.gethostname(),
        "pid": dead_pid(),
        "started": "2026-01-01T00:00:00+00:00",
        "command": "vieval run",
    }
    (run / ".vieval.lock").write_text(json.dumps(stale), encoding="utf-8")
    assert fsio.lock_holder(run) is None
    answered_run(benches, run)
    assert "taking over" in capsys.readouterr().err and not (run / ".vieval.lock").exists()


def test_a_lock_held_on_another_host_is_refused_until_it_is_broken(benches, tmp_path, capsys):
    run = tmp_path / "run"
    answered_run(benches, run)
    other = {"host": "gpu-node-7", "pid": 4242, "started": "2026-12-09T01:02:03+00:00", "command": "vieval run"}
    (run / ".vieval.lock").write_text(json.dumps(other), encoding="utf-8")
    assert fsio.lock_holder(run)["host"] == "gpu-node-7"
    with pytest.raises(fsio.Locked, match="pid 4242 on gpu-node-7 since 2026-12-09T01:02:03"):
        score_run(run)
    assert cli(["score", str(run)]) == 2
    assert cli(["score", str(run), "--break-lock"]) == 0
    assert "breaking the lock" in capsys.readouterr().err and not (run / ".vieval.lock").exists()


def test_an_unreadable_lock_is_refused_and_can_be_broken(benches, tmp_path):
    run = tmp_path / "run"
    answered_run(benches, run)
    (run / ".vieval.lock").write_text("", encoding="utf-8")
    with pytest.raises(fsio.Locked, match="cannot be read"):
        score_run(run)
    assert score_run(run, break_lock=True)["benchmarks"][0]["answered"] == 4


def test_the_lock_nests_in_one_thread_and_is_released_after_a_failure(benches, tmp_path):
    run = tmp_path / "run"
    with fsio.run_lock(run, "vieval run", create=True):
        answered_run(benches, run)  # run_benchmarks takes the same lock again: no deadlock
        score_run(run)
        assert (run / ".vieval.lock").exists()
    assert not (run / ".vieval.lock").exists()
    with pytest.raises(RuntimeError):
        with fsio.run_lock(run, "vieval run"):
            raise RuntimeError("boom")
    assert not (run / ".vieval.lock").exists()


def test_the_web_refuses_a_job_on_a_folder_a_command_line_run_holds(benches, tmp_path):
    runs = tmp_path / "runs"
    answered_run(benches, runs / "cli-run")
    score_run(runs / "cli-run")
    app = web.App(runs, [tmp_path / "bench"])
    ready, release = threading.Event(), threading.Event()
    t = hold(runs / "cli-run", ready, release)
    try:
        assert app.status("cli-run", runs / "cli-run") == "running"
        with pytest.raises(web.ApiError) as e:
            app.post_score({}, {}, "cli-run")
        assert e.value.status == 409 and "in use" in str(e.value)
    finally:
        release.set()
        t.join(5)


# --- formats ---------------------------------------------------------------------------------------


def scored_run(benches, tmp_path):
    runs = tmp_path / "runs"
    answered_run(benches, runs / "r")
    score_run(runs / "r")
    app = web.App(runs, [tmp_path / "bench"])
    bench, item_id = next(iter(read_predictions(runs / "r" / "predictions.jsonl")))
    app.post_review({}, {"benchmark": bench, "id": item_id, "verdict": "dung"}, "r")
    return runs, runs / "r"


def test_every_json_file_says_its_format(benches, tmp_path):
    runs, run = scored_run(benches, tmp_path)
    for path in (run / "run.json", run / "metrics.json", run / "review.json", benches[0].root / "benchmark.json"):
        assert json.loads(path.read_text(encoding="utf-8"))["format"] == fsio.FORMAT == 1, path.name


def test_files_without_a_format_are_read_as_format_0(benches, tmp_path):
    runs, run = scored_run(benches, tmp_path)
    for path in (run / "run.json", run / "metrics.json", run / "review.json", benches[0].root / "benchmark.json"):
        obj = json.loads(path.read_text(encoding="utf-8"))
        obj.pop("format")
        path.write_text(json.dumps(obj), encoding="utf-8")
    assert load_benchmark(benches[0].root).name == "demo-scene-text"
    assert score_run(run)["format"] == 1 and load_run(run).metrics["benchmarks"]
    assert web.App(runs, [tmp_path / "bench"]).get_run({}, None, "r")["review"]["reviewed"] == 1


@pytest.mark.parametrize("name", ["run.json", "metrics.json", "review.json", "benchmark.json"])
def test_a_newer_format_is_refused_with_a_clear_message(benches, tmp_path, capsys, name):
    runs, run = scored_run(benches, tmp_path)
    path = benches[0].root / name if name == "benchmark.json" else run / name
    obj = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(dict(obj, format=7)), encoding="utf-8")
    newer = r"written by a newer vieval \(format 7\); upgrade"
    app = web.App(runs, [tmp_path / "bench"])
    if name == "benchmark.json":
        with pytest.raises(fsio.FormatError, match=newer):
            load_benchmark(benches[0].root)
        assert cli(["check", str(benches[0].root)]) == 2
    if name in ("run.json", "benchmark.json"):
        with pytest.raises(fsio.FormatError, match=newer):
            score_run(run)
        assert cli(["score", str(run)]) == 2
    if name == "run.json":
        with pytest.raises(fsio.FormatError, match=newer):
            run_benchmarks(
                benches[:1],
                Endpoint(url="http://127.0.0.1:9/v1", model="simulated-vlm"),
                run,
                lang="vi",
                limit=4,
                **QUIET,
            )
    if name == "run.json":
        key = next(k for k, ref in app.registry().items() if ref.bench.name == "demo-scene-text")
        with pytest.raises(web.ApiError, match=newer):
            app.post_runs({}, {"server": "http://127.0.0.1:9/v1", "benchmarks": [key], "name": "r", "limit": 4})
    if name in ("run.json", "metrics.json"):
        assert {r["name"]: r for r in app.get_leaderboard({}, None)["runs"]}["r"]["status"] == "newer"
        with pytest.raises(web.ApiError, match=newer):
            app.get_run({}, None, "r")
    if name == "metrics.json":
        with pytest.raises(fsio.FormatError, match=newer):
            load_run(run)
        assert cli(["report", str(run)]) == 2
    if name == "review.json":
        bench, item_id = next(iter(read_predictions(run / "predictions.jsonl")))
        with pytest.raises(web.ApiError, match=newer):
            app.post_review({}, {"benchmark": bench, "id": item_id, "verdict": "sai"}, "r")
    assert "newer vieval" in capsys.readouterr().err or name in ("review.json",)


def test_scoring_a_folder_that_is_not_there_says_so_in_one_line(tmp_path, capsys):
    assert cli(["score", str(tmp_path / "nope")]) == 2
    err = capsys.readouterr().err
    assert "is not a run folder" in err and "Traceback" not in err and not (tmp_path / "nope").exists()


def test_a_format_must_be_a_whole_number():
    for bad in (-1, "1", 1.5, True, None):
        with pytest.raises(fsio.FormatError):
            fsio.check_format({"format": bad}, "x.json")
    assert fsio.check_format({}, "x.json") == {} and fsio.check_format({"format": 1}, "x.json") == {"format": 1}


# --- the lock under races and failures (from a review) -----------------------------------------------


def test_a_takeover_never_removes_a_lock_another_process_just_took(tmp_path, monkeypatch):
    """Two processes find one stale lock: the second must not delete the fresh lock the first just made."""
    run = tmp_path / "run"
    run.mkdir()
    path = run / ".vieval.lock"
    stale = {
        "host": socket.gethostname(),
        "pid": dead_pid(),
        "started": "2026-01-01T00:00:00+00:00",
        "command": "vieval run",
        "nonce": "old",
    }
    fresh = {
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "started": "2026-12-09T00:00:00+00:00",
        "command": "vieval run (the other process)",
        "nonce": "fresh",
    }
    path.write_text(json.dumps(stale), encoding="utf-8")
    real_unlink, real_rename = os.unlink, os.rename
    swapped = []

    def other_process_wins_first(p):
        if str(p) == str(path) and not swapped:  # right before this process acts on the stale lock
            swapped.append(1)
            path.write_text(json.dumps(fresh), encoding="utf-8")

    def unlink(p, *a, **kw):
        other_process_wins_first(p)
        return real_unlink(p, *a, **kw)

    def rename(src, dst, *a, **kw):
        other_process_wins_first(src)
        return real_rename(src, dst, *a, **kw)

    monkeypatch.setattr(os, "unlink", unlink)
    monkeypatch.setattr(os, "rename", rename)
    with pytest.raises(fsio.Locked, match="the other process"):
        with fsio.run_lock(run, "vieval run"):
            pass
    assert json.loads(path.read_text(encoding="utf-8"))["nonce"] == "fresh"


def test_a_lock_is_never_left_empty_when_writing_it_fails(tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()

    def full(fd):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "fsync", full)
    with pytest.raises(OSError):
        with fsio.run_lock(run, "vieval run"):
            pass
    monkeypatch.undo()
    assert sorted(p.name for p in run.iterdir()) == []
    with fsio.run_lock(run, "vieval run"):  # and the folder is free afterwards
        pass


def test_a_folder_removed_by_another_run_between_mkdir_and_the_lock_is_made_again(tmp_path, monkeypatch):
    """A run refused before it wrote anything removes the folder it made; another process that had just made
    the same folder (and not yet locked it) makes it again rather than failing."""
    from vieval import fsio

    real, calls = fsio._create, []

    def vanish_first(path, info):
        if not calls:
            calls.append(1)
            path.parent.rmdir()  # the other process's cleanup, right here
        return real(path, info)

    monkeypatch.setattr(fsio, "_create", vanish_first)
    with fsio.run_lock(tmp_path / "runs" / "r", "test", create=True):
        assert (tmp_path / "runs" / "r" / fsio.LOCK).is_file()
    assert not (tmp_path / "runs").exists()  # made by this run, left empty: removed again
