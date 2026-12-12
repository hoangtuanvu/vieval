"""The experiment scripts treat `vieval run`'s exit 3 as what it is: an incomplete run (failed calls beyond
--max-errors, or an endpoint that stopped answering) whose answers are kept and which the same command
resumes. They record it and go on, under `set -e` too; any other failure still stops them. Fake `python`
and `uv` on PATH stand in for vieval and the model servers: nothing is run for real."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="the experiment scripts are bash")

FAKE = """#!/usr/bin/env bash
# a stand-in for python and uv: `-m vieval run` exits $FAKE_RC; everything else succeeds quietly
for a in "$@"; do
  if [ "$a" = run ] && [ "${prev:-}" = vieval ]; then echo "$*" >> "$FAKE_LOG"; exit "${FAKE_RC:-0}"; fi
  prev=$a
done
exit 0
"""


@pytest.fixture
def fakes(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("python", "python3", "uv"):
        (bin_dir / name).write_text(FAKE, encoding="utf-8")
        (bin_dir / name).chmod(0o755)

    def env(rc, **extra):
        return {
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "FAKE_RC": str(rc),
            "FAKE_LOG": str(tmp_path / "calls.log"),
            **extra,
        }

    return env


def bash(script, env, cwd):
    return subprocess.run(["bash", "-c", script], env=env, cwd=cwd, capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize(
    "rc,goes_on,recorded", [(0, True, False), (3, True, True), (2, False, False), (1, False, False)]
)
def test_vieval_run_records_an_incomplete_run_and_goes_on_under_set_e(fakes, tmp_path, rc, goes_on, recorded):
    log = tmp_path / "incomplete.txt"
    done = bash(
        f'set -euo pipefail; . "{REPO}/experiments/lib.sh"; vieval_run --out runs/x --limit 5; echo after',
        fakes(rc, INCOMPLETE=str(log)),
        tmp_path,
    )
    assert ("after" in done.stdout) == goes_on and done.returncode == (0 if goes_on else rc), done
    assert log.exists() == recorded
    if recorded:
        assert "incomplete" in log.read_text(encoding="utf-8") and "--out runs/x" in log.read_text(encoding="utf-8")
        assert "exited 3" in done.stderr


def test_reference_runs_goes_on_after_incomplete_runs_and_says_so(fakes, tmp_path):
    out = tmp_path / "work"
    done = bash(f'bash "{REPO}/experiments/reference_runs.sh"', fakes(3, OUT=str(out), MODEL_DIR="m"), tmp_path)
    assert done.returncode == 0, done
    lines = (out / "incomplete.txt").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4 and all("vieval run" in x for x in lines)
    assert "4 runs are incomplete" in done.stderr
    failed = bash(
        f'bash "{REPO}/experiments/reference_runs.sh"', fakes(1, OUT=str(tmp_path / "w2"), MODEL_DIR="m"), tmp_path
    )
    assert failed.returncode == 1 and len((tmp_path / "calls.log").read_text(encoding="utf-8").splitlines()) == 5


@pytest.mark.parametrize("rc", [3, 1])
def test_gpu_runs_records_incomplete_runs_and_logs_other_failures(fakes, tmp_path, rc):
    """The Brev script, end to end, with a fake vLLM, curl and sleep: an incomplete run is recorded and the
    batch goes on; any other failure is logged as FAILED, as before."""
    home = tmp_path / "home"
    (home / "vieval").mkdir(parents=True)
    (home / "venv" / "bin").mkdir(parents=True)
    for name in ("vllm", "python"):
        (home / "venv" / "bin" / name).write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        (home / "venv" / "bin" / name).chmod(0o755)
    for bench in ("mtvqa-vi", "viinfographicvqa", "vmmu", "openvivqa-dev"):
        (home / "bench" / bench).mkdir(parents=True)
        (home / "bench" / bench / "benchmark.json").write_text("{}", encoding="utf-8")
    env = fakes(rc, HOME=str(home))
    for name in ("curl", "sleep"):  # the model server is "up" at once; the pauses take no time
        shim = Path(env["PATH"].split(os.pathsep)[0]) / name
        shim.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        shim.chmod(0o755)
    (home / "incomplete.txt").write_text("an old line from an earlier batch\n", encoding="utf-8")
    done = bash(f'bash "{REPO}/experiments/gpu_runs.sh"', env, tmp_path)
    log = (home / "bench.log").read_text(encoding="utf-8")
    recorded = (home / "incomplete.txt").read_text(encoding="utf-8").splitlines()
    assert done.returncode == 0 and "ALL DONE" in log, done
    if rc == 3:
        assert len(recorded) == 28 and "FAILED" not in log and "28 runs are incomplete" in log
        assert all("--limit 500" in line for line in recorded)
    else:
        assert recorded == [] and log.count("run FAILED") == 28


def test_a_recorded_command_keeps_its_quoting(fakes, tmp_path):
    log = tmp_path / "incomplete.txt"
    bash(
        f'. "{REPO}/experiments/lib.sh"; vieval_run --extra-body \'{{"a": "b c"}}\' --out "my runs/x"',
        fakes(3, INCOMPLETE=str(log)),
        tmp_path,
    )
    command = log.read_text(encoding="utf-8").split("\t")[2].strip()
    assert command.startswith("vieval run ") and "my\\ runs/x" in command and "b\\ c" in command
