"""The README's teasers show what vieval computes (docs/teaser/build_teasers.py builds them from vieval's own output).

Their files exist and stay small, and the verdicts they show are what vieval gives the demo's own answer today: when
the scorer, the demo or the simulated model changes them, this fails, and the teasers are built again.
"""

import json
import re
from pathlib import Path

from vieval import demo, sim
from vieval.data import load_benchmark
from vieval.run import read_predictions
from vieval.score import score_item

ROOT = Path(__file__).resolve().parents[1]
TEASER = ROOT / "docs" / "assets" / "teaser"


def test_the_readmes_teasers_exist_and_stay_small():
    for readme in ("README.md", "README.vi.md"):
        shown = re.findall(r"\]\((docs/assets/teaser/[^)\s]+)\)", (ROOT / readme).read_text(encoding="utf-8"))
        assert shown, f"{readme} shows no teaser"
        for rel in shown:
            assert (ROOT / rel).is_file(), rel
            assert (ROOT / rel).stat().st_size < 3_000_000, rel
    provenance = json.loads((TEASER / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["files"]
    for name in provenance["files"]:
        assert (TEASER / name).is_file(), name


def test_the_teasers_verdicts_are_what_vieval_gives_the_demos_own_answer(tmp_path):
    show = json.loads((TEASER / "provenance.json").read_text(encoding="utf-8"))["showcase"]
    assert demo.main(out=str(tmp_path / "demo"), progress=lambda *_: None) == 0
    bench = load_benchmark(tmp_path / "demo" / "bench" / "demo-scene-text")
    item = next(it for it in bench.items("test") if it["id"] == show["item"])
    assert (item["question"], item["answers"][0]) == (show["question"], show["reference"])
    record = read_predictions(tmp_path / "demo" / "runs" / show["run"] / "predictions.jsonl")[(bench.name, item["id"])]
    assert record["prediction"] == show["answer"]  # the run's own answer, as the teaser says
    assert sim.strip_diacritics(show["answer"]) == show["answer_without_diacritics"]

    scored = score_item(bench, item, record, "vi")
    assert (scored["official"], scored["fair"]) == (show["official"], show["fair"])
    plain = score_item(bench, item, {"prediction": show["answer_without_diacritics"], "lang": "vi"}, "vi")
    assert (plain["official"], plain["fair"]) == (
        show["without_diacritics"]["official"],
        show["without_diacritics"]["fair"],
    )
    ladder = scored["ladder"][bench.primary]
    assert [{"rung": r["rung"], "exact": ladder[r["rung"]]} for r in show["ladder"]] == show["ladder"]
