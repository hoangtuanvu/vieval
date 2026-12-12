"""experiments/tar_official.py: TAR's own readings of an answer (its test/evaluate.py, re-implemented), and a
run scored both ways. Synthetic TAR file and run; no BERTScore model (a stand-in scorer where one is needed)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from test_gym_tools import run_sim
from test_video_unscored import clip_files, tar_file

from vieval.bench.tar import from_tar
from vieval.cli import main as cli

SCRIPT = Path(__file__).resolve().parents[1] / "experiments" / "tar_official.py"


@pytest.fixture
def tar(monkeypatch):
    """The script, loaded by path (it is not a package); its sys.path change is undone after."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("tar_official", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_yes_no_is_the_leading_word_else_the_first_one_anywhere(tar):
    assert tar.extract_yesno("Yes, the van flips.") == "yes"
    assert tar.extract_yesno("  no") == "no"
    assert tar.extract_yesno("The answer is yes, not no.") == "yes"  # the first; vieval reads the last
    assert tar.extract_yesno("Có") is None  # TAR reads English only
    assert tar.extract_yesno("") is None
    assert tar.gt_yesno("No. The car keeps going.") == "no"


def test_a_letter_is_read_at_the_start_whatever_it_is_else_the_first_standalone_a_to_d(tar):
    assert tar.extract_letter("B") == "B"
    assert tar.extract_letter("(C) because the SUV failed to yield") == "C"
    assert tar.extract_letter("A white van turns left.") == "A"  # the article reads as option A
    assert tar.extract_letter("I think it is D") == "I"  # any leading letter, the pronoun too
    assert tar.extract_letter("The answer is D") == "D"
    assert tar.extract_letter("none of them") is None
    assert tar.gt_letter("B) An SUV failed to yield.") == "B"
    assert tar.gt_letter("b") == "B"  # from-tar keeps the letter alone


def test_temporal_iou_reads_json_only_and_skips_what_it_cannot_read(tar):
    ref = '{"start": "00:01.00", "end": "00:03.00"}'
    assert tar.temporal_iou('{"start": "00:01.00", "end": "00:03.00"}', ref) == 1.0
    assert tar.temporal_iou('```json\n[{"start": "00:02", "end": "00:04"}]\n```', ref) == pytest.approx(1 / 3)
    assert tar.temporal_iou('{"start": "00:05", "end": "00:06"}', ref) == 0.0
    assert tar.temporal_iou("from 00:01 to 00:03", ref) is None  # no JSON: left out of the mean
    assert tar.temporal_iou("5", ref) is None  # TAR's own code stops here with a TypeError
    assert tar.temporal_iou('{"start": "soon"}', ref) is None


def test_a_run_is_scored_by_tars_rules_beside_vieval_and_the_differences_are_counted(tar, tmp_path):
    videos = clip_files(tmp_path)
    bench = from_tar(tar_file(tmp_path / "gt.json", translated=False, answers=True), tmp_path / "tar-x", videos=videos)
    run = tmp_path / "runs" / "free-text"
    run_sim([bench], run, "--lang", "en", "--so-style", "none")
    by_task = {it["meta"]["task_type"]: it["id"] for it in bench.items("test")}
    answers = {
        "bcq": "The answer is yes, not no.",  # TAR: yes (right); vieval: the last word, no (wrong)
        "mcq": "A van turned left, so it is B",  # TAR: A (wrong); vieval: no clear letter (wrong)
        "temporal_localization": "It happens from 00:01 to 00:02.5",  # TAR skips it; vieval reads the span
        "scene_description": "A four-way intersection with lights.",
    }
    lines = [json.loads(x) for x in (run / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if x]
    for rec in lines:
        task = next(t for t, i in by_task.items() if i == rec["id"])
        rec.update(prediction=answers[task], error=None)
    (run / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
    assert cli(["score", str(run)]) == 0

    out = tar.official(bench, run)
    tasks = out["tasks"]
    assert tasks["bcq"]["tar"] == 1.0 and tasks["bcq"]["vieval_fair"] == 0.0 and tasks["bcq"]["disagree"] == 1
    assert tasks["mcq"]["tar"] == 0.0 and tasks["mcq"]["vieval_fair"] == 0.0 and tasks["mcq"]["disagree"] == 0
    tl = tasks["temporal_localization"]
    assert (tl["tar"], tl["tar_skipped"], tl["vieval_fair"], tl["disagree"]) == (0.0, 1, 1.0, 1)
    assert tasks["scene_description"]["tar"] is None  # BERTScore only with a scorer
    assert out["leaderboard_9"] is None and out["mean_10"] is None  # four of TAR's ten tasks here
    assert [d["id"] for d in out["_disagree"]["bcq"]] == [by_task["bcq"]]

    scored = tar.official(bench, run, bertscore=lambda preds, refs: [0.25] * len(preds))
    assert scored["tasks"]["scene_description"]["tar"] == 0.25


def test_an_item_without_an_answer_is_left_out_as_tars_allow_missing_does(tar, tmp_path):
    videos = clip_files(tmp_path)
    bench = from_tar(tar_file(tmp_path / "gt.json", translated=False, answers=True), tmp_path / "tar-y", videos=videos)
    run = tmp_path / "runs" / "one-missing"
    run_sim([bench], run, "--lang", "en")
    lines = [json.loads(x) for x in (run / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if x]
    bcq = next(it["id"] for it in bench.items("test") if it["meta"]["task_type"] == "bcq")
    for rec in lines:
        if rec["id"] == bcq:
            rec.update(prediction=None, error="media not found on this machine", error_kind="media")
    (run / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
    out = tar.official(bench, run)
    assert out["tasks"]["bcq"] == {"items": 1, "answered": 0, "tar": None, "vieval_fair": None, "disagree": 0}


def test_the_cli_writes_numbers_only_unless_asked_for_the_ids(tar, tmp_path, capsys):
    videos = clip_files(tmp_path)
    bench = from_tar(tar_file(tmp_path / "gt.json", translated=False, answers=True), tmp_path / "tar-z", videos=videos)
    run = tmp_path / "runs" / "sim"
    run_sim([bench], run, "--lang", "en")
    out = tmp_path / "official.json"
    assert tar.main(["--bench", str(bench.root), "--run", str(run), "--out", str(out)]) == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["bertscore"] is None and "_disagree" not in doc["results"][0]
    assert "bcq" in capsys.readouterr().out


def _answer(run, bench, answers):
    """Overwrite a run's answers by TAR task: {task_type: prediction}."""
    by_id = {it["id"]: it["meta"]["task_type"] for it in bench.items("test")}
    lines = [json.loads(x) for x in (run / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if x]
    for rec in lines:
        if by_id.get(rec["id"]) in answers:
            rec.update(prediction=answers[by_id[rec["id"]]], error=None)
    (run / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")


def test_a_translated_bench_is_scored_by_tars_rules_its_yes_no_reference_read_as_tar_wrote_it(tar, tmp_path):
    """from-tar writes a bcq reference in the language the item is asked in: TAR's "Yes" becomes "Có". TAR's
    reading of the answer stays English-only, so a right Vietnamese answer scores 0 by TAR's rules."""
    assert (tar.gt_yesno("Có"), tar.gt_yesno("Không."), tar.gt_yesno("Yes")) == ("yes", "no", "yes")
    videos = clip_files(tmp_path)
    gt = tar_file(tmp_path / "gt.json", translated=True, answers=True)
    bench = from_tar(gt, tmp_path / "tar-vi", videos=videos)
    assert {it["meta"]["task_type"]: it["answers"] for it in bench.items("test")}["bcq"] == ["Có"]
    run = tmp_path / "runs" / "vi"
    run_sim([bench], run, "--lang", "vi", "--so-style", "none")
    _answer(run, bench, {"bcq": "Có.", "mcq": "B"})
    assert cli(["score", str(run)]) == 0
    tasks = tar.official(bench, run)["tasks"]
    assert (tasks["bcq"]["tar"], tasks["bcq"]["vieval_fair"], tasks["bcq"]["disagree"]) == (0.0, 1.0, 1)
    assert (tasks["mcq"]["tar"], tasks["mcq"]["vieval_fair"]) == (1.0, 1.0)


def test_an_item_without_a_reference_is_left_out_and_counted_never_scored_against_nothing(tar, tmp_path):
    """A bench whose references are withheld, or a translated one whose open items have only TAR's English
    reference (from-tar leaves those unscored): TAR's rules have nothing to score them against. Such an item
    is left out of TAR's means and counted, never read as a wrong answer nor scored against an empty text."""
    videos = clip_files(tmp_path)
    withheld = from_tar(
        tar_file(tmp_path / "none.json", translated=False, answers=False), tmp_path / "tar-w", videos=videos
    )
    assert withheld.references == "withheld"
    run = tmp_path / "runs" / "withheld"
    run_sim([withheld], run, "--lang", "en")
    out = tar.official(withheld, run)
    for task, t in out["tasks"].items():
        assert (t["answered"], t["unscored"], t["tar"]) == (1, 1, None), task
    assert out["closed_mean"] is None and out["leaderboard_9"] is None

    translated = from_tar(
        tar_file(tmp_path / "vi.json", translated=True, answers=True), tmp_path / "tar-v", videos=videos
    )
    assert translated.references == "partial"  # the open item has no Vietnamese reference
    run = tmp_path / "runs" / "translated"
    run_sim([translated], run, "--lang", "vi")
    seen = []

    def bertscore(preds, refs):
        seen.extend(refs)
        return [0.5] * len(preds)

    tasks = tar.official(translated, run, bertscore=bertscore)["tasks"]
    assert seen == [] and tasks["scene_description"]["tar"] is None and tasks["scene_description"]["unscored"] == 1
    assert "unscored" not in tasks["bcq"] and tasks["temporal_localization"]["tar_skipped"] == 0


def test_a_line_cut_short_in_predictions_is_skipped_as_vieval_skips_it(tar, tmp_path):
    """A run killed mid-write can leave predictions.jsonl ending in a line cut short, even inside a Vietnamese
    letter. vieval's own reader skips that line ("a line cut short is skipped"), and so does this script."""
    videos = clip_files(tmp_path)
    gt = tar_file(tmp_path / "gt.json", translated=False, answers=True)
    bench = from_tar(gt, tmp_path / "tar-c", videos=videos, lang="en")
    run = tmp_path / "runs" / "cut"
    run_sim([bench], run, "--lang", "en")
    assert cli(["score", str(run)]) == 0
    whole = tar.official(bench, run)
    line = json.dumps({"id": "tar/test/x", "benchmark": bench.name, "prediction": "Có"}, ensure_ascii=False).encode()
    with open(run / "predictions.jsonl", "ab") as f:
        f.write(line[: line.index("ó".encode()) + 1])  # cut inside "ó"
    assert cli(["score", str(run)]) == 0  # vieval reads the run without the cut line
    assert tar.official(bench, run)["tasks"] == whole["tasks"]


def _damaged_line(damage, bench_name, item_id, word) -> bytes:
    if damage == "a number too long to read":
        return b'{"benchmark": "' + bench_name.encode() + b'", "id": "x", "n": ' + b"9" * 5000 + b"}"
    if damage == "nested too deep":
        return b"[" * 100_000 + b"]" * 100_000
    if damage == "a scores line whose id is a list":
        return json.dumps({"benchmark": bench_name, "id": [item_id], "fair": 1.0}).encode()
    fields = {
        "an id that is a list": {"id": [item_id], "prediction": word},
        "an answer that is a number": {"id": item_id, "prediction": 42},
        "an answer that is a list": {"id": item_id, "prediction": [word]},  # str() of it reads as the word
    }[damage]
    return json.dumps({"benchmark": bench_name, "error": None, **fields}).encode()


@pytest.mark.parametrize(
    "damage",
    [
        "a number too long to read",
        "nested too deep",
        "an id that is a list",
        "an answer that is a number",
        "an answer that is a list",
        "a scores line whose id is a list",
    ],
)
def test_a_line_vievals_readers_skip_is_skipped_here_too_never_a_crash(tar, tmp_path, damage):
    """The script read predictions.jsonl and scores.jsonl with a reader of its own, which `vieval score` skips more
    than: a 4,300-digit number or a line nested past the parser (no JSONDecodeError), an id that is a list (no key)
    or a hand-made answer that is not text stopped it, or put a number where vieval read the model's answer. It
    reads the answers with vieval's own reader now, so it scores the answers `vieval score` scored."""
    videos = clip_files(tmp_path)
    gt = tar_file(tmp_path / "gt.json", translated=False, answers=True)
    bench = from_tar(gt, tmp_path / "tar-d", videos=videos, lang="en")
    run = tmp_path / "runs" / "damaged"
    run_sim([bench], run, "--lang", "en")
    assert cli(["score", str(run)]) == 0
    whole = tar.official(bench, run)
    bcq = next(it["id"] for it in bench.items("test") if it["meta"]["task_type"] == "bcq")
    lines = (run / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    own = tar.extract_yesno(next(r["prediction"] for r in map(json.loads, lines) if r["id"] == bcq))
    other = "no" if own == "yes" else "yes"  # read in place of the model's own, it would change the score
    target = "scores.jsonl" if damage.startswith("a scores line") else "predictions.jsonl"
    with open(run / target, "ab") as f:
        f.write(_damaged_line(damage, bench.name, bcq, other) + b"\n")
    if target == "predictions.jsonl":
        assert cli(["score", str(run)]) == 0  # vieval skips the line
    assert tar.official(bench, run)["tasks"] == whole["tasks"]


def test_a_run_on_a_subset_is_scored_on_the_items_it_asked(tar, tmp_path):
    """`run --limit N` asks a seeded subset; vieval's score covers those items, and so does this script: the
    split's other items were never asked, so they are not this run's items left without an answer."""
    videos = clip_files(tmp_path)
    gt = tar_file(tmp_path / "gt.json", translated=False, answers=True)
    bench = from_tar(gt, tmp_path / "tar-s", videos=videos, lang="en")
    run = tmp_path / "runs" / "subset"
    run_sim([bench], run, "--lang", "en", "--limit", "2")
    assert cli(["score", str(run)]) == 0
    asked = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["benchmarks"][0]
    tasks = tar.official(bench, run)["tasks"]
    assert sum(t["items"] for t in tasks.values()) == asked["items"] == 2
    assert all(t["answered"] == t["items"] for t in tasks.values())


def test_an_answer_whose_json_python_cannot_decode_is_skipped_not_a_crash(tar):
    """A degenerate answer can nest brackets past Python's recursion limit, or hold an integer too long to
    convert: json.loads then raises RecursionError or a plain ValueError, not JSONDecodeError. Such an answer is
    skipped like any unreadable one (vieval's own span reader already reads it as nothing)."""
    ref = '{"start": "00:01.00", "end": "00:03.00"}'
    deep = "[" * 100_000  # past the recursion limit of every Python vieval supports
    for answer in (deep, "```json\n" + deep + "\n```", '{"start": 1' + "0" * 4400 + ', "end": 3}'):
        assert tar.extract_json(answer) is None and tar.temporal_iou(answer, ref) is None


def test_a_json_fence_left_open_on_a_long_run_of_newlines_is_read_in_linear_time(tar):
    """TAR's fence search, ```json\\s*(.*?)\\s*```, put three runs that all take whitespace side by side: an answer
    that opens a fence and pours out newlines without closing it took cubic time (4,000 newlines: about 27 s).
    The same fence is found and the same text read, in one pass."""
    import time

    started = time.perf_counter()
    assert tar.extract_json("```json" + "\n" * 4000 + "x") is None
    assert time.perf_counter() - started < 2.0
    span = '{"start": "00:02", "end": "00:04"}'
    assert tar.extract_json(f"Here:\n```json\n  [{span}]  \n```\nand ```json {{}} ```") == json.loads(span)
    assert tar.extract_json("```json``` ```json {} ```") is None  # the first fence is empty: no JSON, then none
