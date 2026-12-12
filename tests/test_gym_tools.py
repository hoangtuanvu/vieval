"""gym/tools/: parity verifies the rows that ship against the scores vieval recorded (through vieval.gymio, so
no nemo-gym is needed here), and make_examples writes the committed example rows whatever vieval's version
says. Synthetic benchmarks; the simulated model on an ephemeral port."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from test_video_unscored import video_bench

from vieval import gymio, sim
from vieval.cli import main as cli
from vieval.demo import build_demo_benches

GYM = Path(__file__).resolve().parents[1] / "gym"


def tool(name: str, monkeypatch):
    """A gym/tools script, loaded by path (it is not a package); its sys.path changes are undone after."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location(f"gym_tool_{name}", GYM / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_sim(benches, out, *extra):
    srv = sim.start(sim.SimModel(benches))
    try:
        argv = ["run", "--server", sim.url(srv), "--out", str(out), *extra]
        for b in benches:
            argv += ["--bench", str(b.root)]
        assert cli(argv) == 0
    finally:
        srv.shutdown()
        srv.server_close()


def test_parity_verifies_the_rows_that_ship_and_reports_a_run_asked_otherwise(tmp_path, monkeypatch, capsys):
    """The shipped rows constrain closed answers, as a default `vieval run` does: a run asked that way is
    compared item by item (0 mismatches); a run asked without the constraint is not comparable with them, and
    parity says so instead of building rows to match it."""
    parity = tool("parity", monkeypatch)
    assert parity.SHIPPED == {"run_lang": "vi", "thinking": False, "structured": gymio.structured_default()}
    benches = build_demo_benches(tmp_path / "bench")[1:]  # exam questions (choice), camera questions (mixed)
    run_sim(benches, tmp_path / "runs" / "default")
    run_sim(benches, tmp_path / "runs" / "free", "--so-style", "none")
    capsys.readouterr()
    common = ["--via", "gymio", "--bench", str(tmp_path / "bench")]
    assert parity.main([*common, "--runs", str(tmp_path / "runs" / "default")]) == 0
    out = capsys.readouterr().out
    total = out.splitlines()[-1].split()
    assert total[0] == "total" and int(total[1]) == 24 and total[-2:] == ["0", "0"]
    assert parity.main([*common, "--runs", str(tmp_path / "runs"), "--report", str(tmp_path / "p.json")]) == 1
    report = json.loads((tmp_path / "p.json").read_text(encoding="utf-8"))
    free = [r for r in report["results"] if r["run"] == "free"]
    assert free and all("not comparable" in r["error"] and r["compared"] == 0 for r in free)
    assert all(r.get("error") is None and r["compared"] for r in report["results"] if r["run"] == "default")


def test_parity_skips_the_items_with_a_clip_and_counts_them(tmp_path, monkeypatch, capsys):
    """A run holding video items used to crash parity: the export made no row for them. Those it cannot
    export are skipped and counted (video); once the export takes clips (gym/video), they are compared."""
    parity = tool("parity", monkeypatch)
    answers = {}
    for i in range(3):
        answers |= {
            f"clips/test/{i}-yes_no": ["Có"],
            f"clips/test/{i}-choice": ["B"],
            f"clips/test/{i}-temporal": ['{"start": "00:01.0", "end": "00:03.0"}'],
            f"clips/test/{i}-open": ["Một xe máy chạy qua ngã tư."],
        }
    clips = video_bench(tmp_path / "bench", references=None, answers=answers)
    exam = build_demo_benches(tmp_path / "bench")[1]
    run_sim([clips, exam], tmp_path / "runs" / "mixed")
    capsys.readouterr()
    argv = ["--via", "gymio", "--bench", str(tmp_path / "bench"), "--runs", str(tmp_path / "runs" / "mixed")]
    assert parity.main([*argv, "--report", str(tmp_path / "p.json")]) == 0
    results = {r["benchmark"]: r for r in json.loads((tmp_path / "p.json").read_text(encoding="utf-8"))["results"]}
    clips = results["clips"]
    assert clips["video"] + clips["compared"] == 12 and clips["eval_mismatch"] == clips["official_mismatch"] == 0
    assert results["demo-exam"]["compared"] == 12 and results["demo-exam"]["video"] == 0


def test_the_committed_examples_do_not_depend_on_vievals_version(monkeypatch):
    """make_examples --check compares what it would write with the committed files: they carry no version,
    so a version bump never makes them stale (they once embedded 0.1.0, and the check failed on 0.2.0)."""
    make_examples = tool("make_examples", monkeypatch)
    assert make_examples.main(["--check"]) == 0, "run: python3 gym/tools/make_examples.py"
    monkeypatch.setattr(gymio, "__version__", "99.0.0")
    assert make_examples.main(["--check"]) == 0
    for path in make_examples.build():
        assert "99.0.0" not in path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "path", sorted(GYM.glob("benchmarks/*/data/example.jsonl")), ids=lambda p: p.parent.parent.name
)
def test_the_example_rows_ask_what_the_shipped_rows_ask(path):
    """The committed examples are made the way prepare.py makes the rows it ships: a closed item carries the
    choice constraint a default `vieval run` sends."""
    for row in (json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()):
        assert row["vieval"]["structured"] is gymio.structured_default()
        if row["vieval"]["task"] == "choice":
            extra = json.loads(row["responses_create_params"]["metadata"]["extra_body"])
            assert extra["structured_outputs"]["choice"] == sorted(row["vieval"]["choices"])


def test_example_validation_fails_when_gym_drops_a_row(tmp_path, monkeypatch, capsys):
    """gym dataset collate drops an example row it cannot read and still exits 0: validate_examples.py
    compares what it kept with what each committed file holds. A fake `gym` stands in for NeMo Gym here; the
    real one runs in the manual CI job (and was run by hand: gym/README.md)."""
    validate = tool("validate_examples", monkeypatch)
    configs = validate.configs()
    assert len(configs) == 5 and all(validate.example_files(c) for c in configs)
    for config in configs:
        for name in validate.example_files(config):
            assert (GYM / name).is_file(), name
    drop = {"benchmarks/vmmu/data/example.jsonl"}
    written = []

    def fake_collate(command, cwd, capture_output, text):
        config = GYM / command[command.index("--config") + 1]
        for name in validate.example_files(config):
            path = GYM / name
            n = validate.rows(path) - (name in drop)
            metrics = tmp_path / f"{len(written)}_metrics.json"
            metrics.write_text(json.dumps({"Number of examples": n}), encoding="utf-8")
            written.append((path, metrics))
        return type("Done", (), {"returncode": 0, "stderr": ""})()

    monkeypatch.setattr(validate.subprocess, "run", fake_collate)
    monkeypatch.setattr(
        validate, "kept", lambda path: json.loads(dict(written)[path].read_text())["Number of examples"]
    )
    assert validate.main([]) == 1
    err = capsys.readouterr().err
    assert "benchmarks/vmmu/data/example.jsonl: Gym kept 2 of its 3 rows" in err and err.count("NO") == 1
    drop.clear()
    written.clear()
    assert validate.main([]) == 0


def test_example_validation_never_reads_an_old_count(tmp_path, monkeypatch, capsys):
    """collate writes <stem>_metrics.json beside the rows; one a run left before must not pass for this one."""
    validate = tool("validate_examples", monkeypatch)
    removed = []
    monkeypatch.setattr(validate, "configs", lambda: [validate.SERVER_CONFIG])
    stale = GYM / "resources_servers" / "vieval_vqa" / "data" / "example_metrics.json"
    monkeypatch.setattr(Path, "unlink", lambda self, missing_ok=False: removed.append(self))
    monkeypatch.setattr(
        validate.subprocess, "run", lambda *a, **k: type("Done", (), {"returncode": 0, "stderr": ""})()
    )  # a collate that wrote nothing
    monkeypatch.setattr(validate, "kept", lambda path: None)
    assert validate.main([]) == 1 and stale in removed
    assert "Gym kept None" in capsys.readouterr().err


def test_parity_reports_a_run_json_it_cannot_read_and_raises_on_any_other_export_fault(tmp_path, monkeypatch):
    parity = tool("parity", monkeypatch)
    benches = build_demo_benches(tmp_path / "bench")[1:2]
    run_sim(benches, tmp_path / "runs" / "odd")
    meta = json.loads((tmp_path / "runs" / "odd" / "run.json").read_text(encoding="utf-8"))
    meta["so_style"] = "a-future-style"
    (tmp_path / "runs" / "odd" / "run.json").write_text(json.dumps(meta), encoding="utf-8")
    verify = parity.make_verify("gymio")
    results = parity.parity(tmp_path / "runs" / "odd", {b.name: b for b in benches}, verify)
    assert all("a-future-style" in r["error"] for r in results)
    meta["so_style"] = "structured"
    (tmp_path / "runs" / "odd" / "run.json").write_text(json.dumps(meta), encoding="utf-8")

    def broken(*a, **k):
        raise ValueError("something else went wrong")

    monkeypatch.setattr(parity.gymio, "build_row", broken)
    with pytest.raises(ValueError, match="something else"):
        parity.parity(tmp_path / "runs" / "odd", {b.name: b for b in benches}, verify)
