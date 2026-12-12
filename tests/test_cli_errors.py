"""Every command answers a bad path, an unreachable server, a missing extra or a refused run with one line
and the README's exit code (2: refused, nothing more was sent), never a traceback, and a refused run
leaves no run folder behind. Synthetic data; servers on ephemeral ports, or on a port nothing listens on."""

import json
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from vieval import sim
from vieval.cli import main as cli
from vieval.demo import build_demo_benches
from vieval.run import Endpoint, run_benchmarks
from vieval.score import score_run

ROOT = Path(__file__).resolve().parents[1]
QUIET = dict(progress=lambda *_: None)


def closed_port() -> int:
    """A port on 127.0.0.1 that nothing listens on (bound, then released)."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def one_line(err: str) -> str:
    lines = [line for line in err.splitlines() if line.strip()]
    assert len(lines) == 1 and "Traceback" not in err, err
    return lines[0]


@pytest.fixture
def bench(tmp_path):
    return build_demo_benches(tmp_path / "bench")[1]  # demo-exam: choice items, one image each


@pytest.fixture
def scored(tmp_path, bench):
    """A scored run folder of the simulated model."""
    srv = sim.start(sim.SimModel([bench]))
    try:
        run_benchmarks([bench], Endpoint(url=sim.url(srv)), tmp_path / "runs" / "ok", lang="vi", **QUIET)
    finally:
        srv.shutdown()
        srv.server_close()
    score_run(tmp_path / "runs" / "ok")
    return tmp_path / "runs" / "ok"


def test_an_unreachable_server_without_a_model_is_refused_in_one_line_and_leaves_no_folder(tmp_path, bench, capsys):
    out = tmp_path / "runs" / "r"
    server = f"http://127.0.0.1:{closed_port()}/v1"
    assert cli(["run", "--server", server, "--bench", str(bench.root), "--out", str(out)]) == 2
    line = one_line(capsys.readouterr().err)
    assert "--model" in line and "--server" in line and "nothing was asked" in line
    assert not out.exists()


def test_a_run_refused_for_its_media_leaves_no_folder(tmp_path, bench, capsys):
    """The base64 cap refuses the run before anything is sent: the folder it would have made is gone too."""
    out = tmp_path / "runs" / "big"
    server = f"http://127.0.0.1:{closed_port()}/v1"
    argv = ["run", "--server", server, "--model", "m", "--bench", str(bench.root), "--out", str(out)]
    assert cli([*argv, "--max-base64-mb", "0.00001"]) == 2
    assert "base64 cap" in capsys.readouterr().err
    assert not out.exists()
    out.mkdir(parents=True)  # a folder that was there before stays, empty or not
    assert cli([*argv, "--max-base64-mb", "0.00001"]) == 2
    assert out.is_dir()


@pytest.mark.parametrize(
    "argv,words",
    [
        (["run", "--server", "http://127.0.0.1:9/v1", "--model", "m", "--bench", "{missing}", "--out", "{out}"], ""),
        (["report", "{missing}"], "no such run folder"),
        (["compare", "{run}", "{missing}"], "no such run folder"),
        (["card", "{run}", "{missing}"], "no such run folder"),
        (["review", "{missing}", "--out", "{out}"], "no such run folder"),
        (["census", "{missing}"], "no such benchmark folder"),
        (["power", "--bench", "{missing}"], "no such benchmark folder"),
        (["check", "{missing}"], "no such benchmark folder"),
        (["import-gym", "{missing}", "--out", "{out}"], ""),
        (["verify", "{missing}"], "no such"),
        (["unpack", "{missing}", "--to", "{out}"], "no such"),
        (["new", "/dev/null/x"], ""),
        (["new", "{run}"], "not empty"),
        (["prepare", "no-such-set"], "unknown benchmark"),
    ],
)
def test_a_missing_path_or_a_bad_name_is_one_line_and_exit_2(tmp_path, scored, capsys, argv, words):
    paths = {"missing": str(tmp_path / "nowhere" / "x"), "out": str(tmp_path / "out"), "run": str(scored)}
    argv = [a.format(**paths) for a in argv]
    assert cli(argv) == 2
    line = one_line(capsys.readouterr().err)
    assert words in line
    assert not (tmp_path / "out").exists()


def test_a_run_folder_that_is_not_scored_yet_says_so(tmp_path, bench, capsys):
    srv = sim.start(sim.SimModel([bench]))
    try:
        run_benchmarks([bench], Endpoint(url=sim.url(srv)), tmp_path / "unscored", lang="vi", **QUIET)
    finally:
        srv.shutdown()
        srv.server_close()
    for argv in (["report", str(tmp_path / "unscored")], ["card", str(tmp_path / "unscored")]):
        assert cli(argv) == 2
        assert f"vieval score {tmp_path / 'unscored'}" in one_line(capsys.readouterr().err)


def test_prepare_without_its_extra_says_what_to_install(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "datasets", None)  # `import datasets` fails as it does without the extra
    assert cli(["prepare", "mtvqa-vi", "--out", str(tmp_path / "bench")]) == 2
    line = one_line(capsys.readouterr().err)
    assert "[prepare]" in line and "datasets" in line and ".whl" in line


def test_the_usage_line_names_the_command_it_was_run_as(tmp_path):
    """`python -m vieval` says so; the installed `vieval` command says vieval."""
    done = subprocess.run([sys.executable, "-m", "vieval", "--no-such-flag"], capture_output=True, text=True, cwd=ROOT)
    assert done.returncode == 2 and done.stderr.startswith("usage: python -m vieval")
    script = tmp_path / "bin" / "vieval"  # what pip's console script does: call vieval.cli.main
    script.parent.mkdir()
    script.write_text("import sys\nfrom vieval.cli import main\nsys.exit(main())\n", encoding="utf-8")
    done = subprocess.run(
        [sys.executable, str(script), "--no-such-flag"],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"},
    )
    assert done.returncode == 2 and done.stderr.startswith("usage: vieval "), done.stderr


def test_import_gym_refuses_a_run_block_that_is_not_an_object(tmp_path, bench, capsys):
    from vieval import gymio

    rows = gymio.export_rows(bench)
    task = rows[0]["vieval"]
    for bad, field in (("x", "vieval.run"), ([1, 2], "vieval.run"), ({"limit": "5"}, "vieval.run.limit")):
        with pytest.raises(ValueError, match=field.replace(".", r"\.")):
            gymio.check_task(dict(task, run=bad))
    rollout = dict(rows[0], response={"output": []}, _ng_task_index=0, _ng_rollout_index=0)
    rollout["vieval"] = dict(task, run="x")
    (tmp_path / "r.jsonl").write_text(json.dumps(rollout, ensure_ascii=False) + "\n", encoding="utf-8")
    assert cli(["import-gym", str(tmp_path / "r.jsonl"), "--out", str(tmp_path / "run")]) == 2
    assert "vieval.run" in one_line(capsys.readouterr().err)
    assert not (tmp_path / "run").exists()


def test_a_path_argument_that_cannot_be_written_is_one_line_and_exit_2(tmp_path, bench, capsys):
    a_file = tmp_path / "a-file"
    a_file.write_text("x", encoding="utf-8")
    server = f"http://127.0.0.1:{closed_port()}/v1"
    for argv in (
        ["run", "--server", server, "--model", "m", "--bench", str(bench.root), "--out", str(a_file)],
        ["pack", "--bench", str(bench.root), "--out", str(a_file / "b.tar.gz")],
        ["demo", "--out", str(a_file / "demo")],
    ):
        assert cli(argv) == 2, argv
        assert str(a_file) in one_line(capsys.readouterr().err)


def test_a_file_error_that_no_argument_names_is_not_called_a_bad_argument(monkeypatch):
    """A missing or unreadable file the command line did not name is a fault inside vieval or its data, not a
    bad argument: it keeps its traceback (exit 1), so it can be found."""
    import vieval.cli as climod

    def broken(a):
        raise FileNotFoundError(2, "No such file or directory", "/somewhere/vieval/never/named.json")

    monkeypatch.setattr(climod, "cmd_list", broken)
    with pytest.raises(FileNotFoundError):
        cli(["list"])


def test_serve_on_a_port_already_taken_says_so_in_one_line_and_exits_2(tmp_path):
    """The failed bind calls the server's cleanup, which once touched state set only after the bind: its
    AttributeError hid the OSError, and the operator got a traceback and exit 1."""
    for d in ("runs", "bench"):
        (tmp_path / d).mkdir()
    taken = socket.socket()
    taken.bind(("127.0.0.1", 0))
    taken.listen(1)
    port = taken.getsockname()[1]
    try:
        done = subprocess.run(
            [sys.executable, "-m", "vieval", "serve", "--port", str(port)]
            + ["--runs", str(tmp_path / "runs"), "--bench", str(tmp_path / "bench")],
            capture_output=True,
            text=True,
            cwd=ROOT,
            timeout=60,
        )
    finally:
        taken.close()
    assert done.returncode == 2, done.stderr
    assert f"cannot listen on 127.0.0.1:{port}" in one_line(done.stderr)
