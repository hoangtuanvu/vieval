"""Edge cases of the NeMo Gym bridge (vieval.gymio, gym/tools): each test is a bug that was found, shown with
synthetic data only (made-up questions, one-colour images, answers written here)."""

import json
import re

import pytest
from test_gym_tools import run_sim, tool
from test_gymio import gym_response, make_bench, write_rollouts

from vieval import gymio
from vieval.data import CARD, MAX_TOKENS
from vieval.demo import build_demo_benches
from vieval.score import score_item

# --- export ------------------------------------------------------------------------------------------


def test_option_texts_that_are_numbers_travel_as_text_and_score_as_vieval_scores_them(tmp_path):
    """A maths exam's options are often numbers ({"A": 4, "B": 5}). vieval run asks them and vieval score reads
    "5" as B, but the rows carried the numbers, and the verifier refuses an option that is not text: every such
    row failed /verify, and NeMo Gym 0.7.0 stops a run at the first rollout that fails. An option without a
    text (null) reads as vieval reads it: empty, never the word "None"."""
    items = [("choice", "2 + 3 = ?", ["B"], {"A": 4, "B": 5, "C": 6.5, "D": None})]
    bench = make_bench(tmp_path / "maths", "maths", items, {"metrics": ["accuracy"]})
    for structured in (True, False):
        task = gymio.export_rows(bench, structured=structured)[0]["vieval"]
        assert task["choices"] == {"A": "4", "B": "5", "C": "6.5", "D": ""}
        item = bench.items()[0]
        for answer in ("B", "5", "{B}", "6.5", "4", "None", "Đáp án là 5"):
            want = score_item(bench, item, {"prediction": answer, "lang": "vi", "compliant": None})
            got = gymio.score_answer(dict(task, structured=False), answer)
            assert (got["reward"], got["parsed"]) == (want["fair"], want["parsed"]), answer


SHORT_AND_OPEN = [("short", "Thành phố là gì?", ["Hà Nội"], None), ("open", "Người đó làm gì?", ["đang bán hoa"], None)]


@pytest.mark.parametrize(
    "card,split,limit,items,field",
    [
        ({}, "test", 0, SHORT_AND_OPEN, "vieval.run.limit"),
        ({}, "test", -1, SHORT_AND_OPEN, "vieval.run.limit"),  # vieval's items() then drops the last item
        ({"metrics": ["contains", "exact"], "primary": "contains"}, "test", None, SHORT_AND_OPEN, "scoring.primary"),
        ({"fair_level": "fold"}, "test", None, SHORT_AND_OPEN, "vieval.scoring.fair_level"),
        ({"metrics": ["exactt"]}, "test", None, SHORT_AND_OPEN, "vieval.scoring.metrics"),
        ({}, "test v2", None, SHORT_AND_OPEN, "vieval.run.split"),
        ({}, "test", None, [("choice", "Biển gì?", ["B"], None)], "vieval.choices"),
    ],
)
def test_the_export_refuses_a_row_its_verifier_would_refuse(tmp_path, capsys, card, split, limit, items, field):
    """`gym env validate` checks rows against task_data.py's schema, which leaves out vieval's own rules (a subset
    of 1 item or more, a split's name, no contains or fold in a reward, a choice item's options). Such a row
    passed it, then failed /verify with 422 at its first rollout, after the model was called, and NeMo Gym 0.7.0
    stops the whole run there. The export refuses it instead: one line naming the item and the field, nothing
    written."""
    bench = make_bench(tmp_path / "b", "b", items, {"metrics": ["exact", "f1"], **card}, split=split)
    with pytest.raises(ValueError, match=re.escape(field)):
        gymio.export_rows(bench, limit=limit)
    out = tmp_path / "rows.jsonl"
    argv = ["export", "--bench", str(bench.root), "--out", str(out)]
    assert gymio.main(argv + ([] if limit is None else ["--limit", str(limit)])) == 2
    err = capsys.readouterr().err
    assert field in err and "b/" in err and "Traceback" not in err  # the item it stopped at, and why
    assert not out.exists()


def test_an_out_the_export_cannot_write_is_one_line_and_leaves_nothing_behind(tmp_path, capsys):
    """export-gym --out naming a folder died in os.replace with a traceback (IsADirectoryError about <out>.tmp, a
    path the command line never named, so vieval's one-line rule for a bad path missed it) and left <out>.tmp
    beside it holding every row. Now one line naming --out, exit 2, and nothing written, from both commands."""
    from vieval.cli import main as cli

    bench = make_bench(tmp_path / "b", "b", SHORT_AND_OPEN, {"metrics": ["exact", "f1"]})
    (tmp_path / "rows").mkdir()
    a_file = tmp_path / "a-file"
    a_file.write_text("x", encoding="utf-8")
    for out in (tmp_path / "rows", a_file / "rows.jsonl"):
        for main, command in ((gymio.main, "export"), (cli, "export-gym")):
            assert main([command, "--bench", str(bench.root), "--out", str(out)]) == 2
            err = capsys.readouterr().err
            assert "Traceback" not in err and len(err.strip().splitlines()) == 1 and str(out) in err, err
            assert sorted(p.name for p in tmp_path.iterdir()) == ["a-file", "b", "rows"]


def test_two_bench_folders_holding_one_benchmark_are_refused(tmp_path, capsys):
    """A row names its benchmark by the card's name. Two --bench folders holding one name (two versions of a set,
    or one folder given twice) exported together, Gym asked both, and the import read one folder's answers as
    repeats of the other's items: the run scored one folder and dropped the other's answers without a word
    (the summary even counted "set 2" for 4 rows). The export refuses, naming both folders."""
    v1 = make_bench(tmp_path / "v1" / "set", "set", SHORT_AND_OPEN, {"metrics": ["exact", "f1"]})
    v2 = make_bench(tmp_path / "v2" / "set", "set", SHORT_AND_OPEN, {"metrics": ["exact", "f1"]})
    out = tmp_path / "rows.jsonl"
    for second in (v2.root, v1.root):
        assert gymio.main(["export", "--bench", str(v1.root), "--bench", str(second), "--out", str(out)]) == 2
        err = capsys.readouterr().err
        assert "'set'" in err and str(v1.root) in err and "Traceback" not in err and not out.exists()


def test_the_export_never_tells_the_operator_to_let_vllm_read_every_file(tmp_path, capsys):
    """export-gym ends by naming the folder vLLM's --allowed-local-media-path must allow: the common folder of
    the benchmarks' media. Media kept on another tree (a card's media_root on shared storage) share none but the
    filesystem's root, and the export said "start vLLM with --allowed-local-media-path /", which lets any request
    read any file the server can. It names the folders instead, and what to do."""
    a = make_bench(tmp_path / "a", "a", SHORT_AND_OPEN, {"metrics": ["exact", "f1"]})
    elsewhere = "/vieval-test-media-elsewhere"  # another tree than tmp_path's; nothing is read there
    b = make_bench(tmp_path / "b", "b", SHORT_AND_OPEN, {"metrics": ["exact", "f1"], "media_root": elsewhere})
    argv = ["export", "--bench", str(a.root), "--bench", str(b.root), "--out", str(tmp_path / "rows.jsonl")]
    assert gymio.main(argv) == 0  # b's items are left out (their media are not there), a's are written
    out = capsys.readouterr().out
    assert not re.search(r"--allowed-local-media-path /(\s|$)", out), out
    assert str(a.media_root()) in out and elsewhere in out and "--media data" in out
    assert gymio.main(["export", "--bench", str(a.root), "--out", str(tmp_path / "rows.jsonl")]) == 0
    assert f"--allowed-local-media-path {a.media_root()}" in capsys.readouterr().out  # one tree: as before


# --- verify ------------------------------------------------------------------------------------------

SPAN = '{"start": "00:01.0", "end": "00:03.0"}'


@pytest.mark.parametrize("structured", [True, False])
def test_a_time_span_in_the_form_asked_for_is_true_to_its_language(tmp_path, structured):
    """A time span is asked for as {"start": "MM:SS.s", "end": "MM:SS.s"}, and --structured forces that JSON
    schema on the model. Its two keys read as English words, so vi_fidelity was 0 for every well-formed span,
    whatever the model, and 1 for "00:01.0 - 00:03.0", which is not the form asked. The keys are the form, not
    the answer's language; words around the span still count, and a leaked script never passes."""
    items = [("temporal", "Va chạm xảy ra khi nào?", [SPAN], None)]
    bench = make_bench(tmp_path / "t", "t", items, {"metrics": ["iou"]})
    task = gymio.export_rows(bench, structured=structured)[0]["vieval"]
    want = {
        SPAN: 1.0,
        "```json\n" + SPAN + "\n```": 1.0,
        "{start: 00:01.0, end: 00:03.0}": 1.0,
        SPAN + " vì xe tải rẽ trái": 1.0,
        SPAN + " because the truck turned left": 0.0,
        SPAN + " 河内": 0.0,
    }
    got = {answer: gymio.score_answer(task, answer)["components"]["vi_fidelity"] for answer in want}
    assert got == want
    assert gymio.verify(task, gym_response(SPAN))["components"]["vi_fidelity"] == 1.0  # the Gym path, the same
    english = gymio.export_rows(bench, structured=structured, run_lang="en")[0]["vieval"]
    assert gymio.score_answer(english, SPAN + " vì xe tải rẽ trái")["components"]["vi_fidelity"] == 0.0
    assert gymio.score_answer(english, SPAN)["components"]["vi_fidelity"] == 1.0


# --- import ------------------------------------------------------------------------------------------


def test_a_file_cut_inside_a_character_loses_only_its_cut_line(tmp_path):
    """NeMo Gym writes rollouts.jsonl and its failures with orjson, as raw UTF-8, and a run killed mid-write leaves
    its last line cut short (Gym's own resume drops such a line). Cut inside a Vietnamese letter, that line made
    the whole import stop ("'utf-8' codec can't decode byte"), where a cut in plain ASCII was skipped: now it is
    skipped too, in the rollouts and in the failures alike."""
    items = [("short", "Thành phố là gì?", ["Hà Nội"], None), ("short", "Tỉnh nào?", ["Hòa Bình"], None)]
    bench = make_bench(tmp_path / "b", "b", items, {"metrics": ["exact"]})
    rows = gymio.export_rows(bench)
    rollouts = tmp_path / "rollouts.jsonl"
    write_rollouts(rollouts, rows, ["Hà Nội", "Hòa Bình"])
    data = rollouts.read_bytes()
    rollouts.write_bytes(data[: data.rindex("Hòa Bình".encode()) + 2])  # inside the two bytes of "ò"
    meta = gymio.import_rollouts(rollouts, tmp_path / "run")
    assert (meta["summary"]["records"], meta["summary"]["missing"]) == (1, {"b": 1})
    failures = tmp_path / "rollouts_failures.jsonl"
    failed = {"_ng_task_index": 1, "_ng_rollout_index": 0, "_ng_failure_class": "agent_run_error", "vieval": None}
    lines = [json.dumps(dict(failed, vieval=rows[1]["vieval"]), ensure_ascii=False)] * 2
    text = "\n".join(lines).encode()
    failures.write_bytes(text[: text.rindex("Hòa Bình".encode()) + 2])
    meta = gymio.import_rollouts(rollouts, tmp_path / "run", force=True)
    assert (meta["summary"]["failed"], meta["summary"]["missing"]) == (1, {"b": 0})
    assert gymio.main(["import", str(rollouts), "--out", str(tmp_path / "run2")]) == 0


def test_an_import_says_which_items_changed_since_the_export(tmp_path, capsys):
    """run.json records the split's SHA-256 at import time, so `vieval score`, --strict included, sees no change
    made between the export and the import; the import compared the card alone. A reference corrected by hand in
    the split meanwhile (the card untouched) gave Gym's reward 1 and vieval's score 0 for the same answer, without
    a word. The import names the items whose question, references, options or task differ from their rows; an
    edit that changes nothing asked or scored (meta) says nothing."""
    items = [*SHORT_AND_OPEN, ("choice", "Biển gì?", ["B"], {"A": "Biển cấm", "B": "Biển nguy hiểm"})]
    bench = make_bench(tmp_path / "b", "b", items, {"metrics": ["exact", "f1"]})
    rows = gymio.export_rows(bench)
    write_rollouts(tmp_path / "r.jsonl", rows, ["Hà Nội", "đang bán hoa", "B"])
    path = bench.split_file("test")
    edited = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    edited[0]["answers"] = ["Thủ đô Hà Nội"]
    edited[1]["meta"] = {"checked": True}
    edited[2]["choices"]["B"] = "Biển báo nguy hiểm"
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in edited), encoding="utf-8")
    meta = gymio.import_rollouts(tmp_path / "r.jsonl", tmp_path / "run")
    (said,) = [w for w in meta["summary"]["warnings"] if "changed since the export" in w]
    assert "2 items" in said and "b/test/000" in said
    assert gymio.main(["import", str(tmp_path / "r.jsonl"), "--out", str(tmp_path / "again")]) == 0
    assert "changed since the export" in capsys.readouterr().out
    fresh = gymio.export_rows(bench)
    write_rollouts(tmp_path / "fresh.jsonl", fresh, ["Hà Nội", "đang bán hoa", "B"])
    assert gymio.import_rollouts(tmp_path / "fresh.jsonl", tmp_path / "fresh")["summary"]["warnings"] == []


def test_an_import_checks_the_provenance_of_every_row_not_the_last_of_each_item(tmp_path):
    """Rows of two exports put in one Gym input by hand, from two folders holding one benchmark: the import keyed
    items by name and id and read the export's provenance (folder, card, subset) from the last row of each item
    only, so it never saw two folders, scored the second against both folders' answers and dropped the first's.
    Every row's provenance is read now: the rows disagree, and the import says so."""
    v1 = make_bench(tmp_path / "v1" / "set", "set", SHORT_AND_OPEN, {"metrics": ["exact", "f1"]})
    fixed = [("short", "Thành phố là gì?", ["Thủ đô Hà Nội"], None), SHORT_AND_OPEN[1]]
    v2 = make_bench(tmp_path / "v2" / "set", "set", fixed, {"metrics": ["exact", "f1"]})
    rows = gymio.export_rows(v1) + gymio.export_rows(v2)
    write_rollouts(tmp_path / "r.jsonl", rows, ["Hà Nội", "đang bán hoa"] * 2)
    with pytest.raises(ValueError, match="disagree on bench_path"):
        gymio.import_rollouts(tmp_path / "r.jsonl", tmp_path / "run")
    rows = gymio.export_rows(v1, record_path=False) + gymio.export_rows(v2, record_path=False)
    write_rollouts(tmp_path / "s.jsonl", rows, ["Hà Nội", "đang bán hoa"] * 2)
    with pytest.raises(ValueError, match="disagree on card_sha256"):  # the cards record different splits
        gymio.import_rollouts(tmp_path / "s.jsonl", tmp_path / "run", benches=[v2.root])
    again = gymio.export_rows(v1) * 2  # the same export twice: repeats of one item, as before
    write_rollouts(tmp_path / "t.jsonl", again, ["Hà Nội", "đang bán hoa"] * 2)
    assert gymio.import_rollouts(tmp_path / "t.jsonl", tmp_path / "run")["summary"]["duplicates"] == 2


EXAM = [("choice", "Câu hỏi trong hình?", ["C"], {"A": "", "B": "", "C": "", "D": ""})]


def test_an_imports_so_style_is_the_one_its_closed_items_were_asked_with(tmp_path):
    """A structured-output constraint changes closed answers alone. An exam exported with --no-structured (VMMU's
    card advises it for its official free-text reading), run in one Gym run with a text benchmark exported as the
    default, was imported as so_style "structured", since any row said structured: vieval compare then called a
    vieval run that asked the exam alike different, and one that did not alike. so_style is now the closed
    items'; closed items asked both ways are said."""
    text = make_bench(tmp_path / "text", "text", SHORT_AND_OPEN, {"metrics": ["exact", "f1"]})
    exam = make_bench(tmp_path / "exam", "exam", EXAM, {"metrics": ["accuracy"], "official_metric": "braces_letter"})
    rows = gymio.export_rows(text, structured=True) + gymio.export_rows(exam, structured=False)
    write_rollouts(tmp_path / "r.jsonl", rows, ["Hà Nội", "đang bán hoa", "Đáp án là {C}"])
    meta = gymio.import_rollouts(tmp_path / "r.jsonl", tmp_path / "run")
    assert (meta["so_style"], meta["generation"]["so_style"], meta["summary"]["warnings"]) == ("none", "none", [])
    other = make_bench(tmp_path / "other", "other", EXAM, {"metrics": ["accuracy"]})
    rows = gymio.export_rows(other, structured=True) + gymio.export_rows(exam, structured=False)
    write_rollouts(tmp_path / "s.jsonl", rows, ["C", "Đáp án là {C}"])
    meta = gymio.import_rollouts(tmp_path / "s.jsonl", tmp_path / "both")
    (said,) = meta["summary"]["warnings"]
    assert meta["so_style"] == "structured" and "constraint" in said and "exam" in said
    write_rollouts(tmp_path / "t.jsonl", gymio.export_rows(text, structured=True), ["Hà Nội", "đang bán hoa"])
    assert gymio.import_rollouts(tmp_path / "t.jsonl", tmp_path / "text-only")["so_style"] == "structured"


def test_an_import_says_when_gym_sent_other_sampling_settings_than_the_rows(tmp_path, capsys):
    """gym eval run --temperature or --max-output-tokens, or responses_create_params in a Gym config, replace what
    every row asks, and the rollouts carry what was sent. The import records the rows' settings (the README asks
    to keep them) and said nothing: run.json claimed temperature 0 and the card's max tokens for answers sampled
    at 0.7 with 999 tokens, and vieval compare called such a run alike with a vieval run at 0. It says so now."""
    bench = make_bench(tmp_path / "b", "b", SHORT_AND_OPEN, {"metrics": ["exact", "f1"]})
    rows = gymio.export_rows(bench)
    sent = [r | {"responses_create_params": r["responses_create_params"] | {"temperature": 0.7}} for r in rows]
    sent[1]["responses_create_params"]["max_output_tokens"] = 999
    write_rollouts(tmp_path / "r.jsonl", sent, ["Hà Nội", "đang bán hoa"])
    meta = gymio.import_rollouts(tmp_path / "r.jsonl", tmp_path / "run")
    (said,) = meta["summary"]["warnings"]
    assert "temperature 0.7" in said and "max_output_tokens 999" in said and meta["temperature"] == 0.0
    assert gymio.main(["import", str(tmp_path / "r.jsonl"), "--out", str(tmp_path / "again")]) == 0
    assert "temperature 0.7" in capsys.readouterr().out
    thinking = gymio.export_rows(bench, thinking=True)  # the thinking budget is what the rows ask: nothing to say
    write_rollouts(tmp_path / "s.jsonl", thinking, ["Hà Nội", "đang bán hoa"])
    assert gymio.import_rollouts(tmp_path / "s.jsonl", tmp_path / "plain")["summary"]["warnings"] == []


def test_an_import_never_blames_gym_for_max_tokens_the_rows_did_not_ask(tmp_path, monkeypatch):
    """A row asks the max tokens its card gave at the export, and the import compared what Gym sent with the card as
    it is now: a card whose max_tokens was edited after the export made it say, beside "the card changed", that Gym
    sent max_output_tokens 64 where the rows ask otherwise, although Gym sent just what they asked. A vieval whose
    defaults changed meanwhile did the same. What a row asked is known only while its card and its vieval are the
    export's, so max tokens are compared only then; temperature, which each row records, always."""
    bench = make_bench(tmp_path / "b", "b", SHORT_AND_OPEN, {"metrics": ["exact", "f1"]})
    rows = gymio.export_rows(bench)
    write_rollouts(tmp_path / "r.jsonl", rows, ["Hà Nội", "đang bán hoa"])
    hot = [r | {"responses_create_params": r["responses_create_params"] | {"temperature": 0.7}} for r in rows]
    write_rollouts(tmp_path / "hot.jsonl", hot, ["Hà Nội", "đang bán hoa"])
    card = bench.root / CARD
    edited = json.loads(card.read_text(encoding="utf-8")) | {"max_tokens": {"short": 99}}
    card.write_text(json.dumps(edited, ensure_ascii=False), encoding="utf-8")
    (said,) = gymio.import_rollouts(tmp_path / "r.jsonl", tmp_path / "run")["summary"]["warnings"]
    assert "the card changed since the export" in said
    card_said, gym_said = gymio.import_rollouts(tmp_path / "hot.jsonl", tmp_path / "hot")["summary"]["warnings"]
    assert "card changed" in card_said and "temperature 0.7" in gym_said and "max_output_tokens" not in gym_said
    other = make_bench(tmp_path / "c", "c", SHORT_AND_OPEN, {"metrics": ["exact", "f1"]})
    with monkeypatch.context() as m:
        m.setattr(gymio, "__version__", "0.9.0")  # rows exported by an earlier vieval...
        old = gymio.export_rows(other)
    monkeypatch.setitem(MAX_TOKENS, "open", 1024)  # ...whose default for an open answer was not today's
    write_rollouts(tmp_path / "old.jsonl", old, ["Hà Nội", "đang bán hoa"])
    assert gymio.import_rollouts(tmp_path / "old.jsonl", tmp_path / "old")["summary"]["warnings"] == []


# --- gym/tools/parity.py -----------------------------------------------------------------------------


def test_parity_reports_a_run_not_scored_yet_and_checks_the_others(tmp_path, monkeypatch, capsys):
    """--runs takes a folder of run folders, and a run is not always scored (vieval run --no-score, import-gym
    without --score). parity died on the first such run, a FileNotFoundError on its scores.jsonl, and checked
    none of the others. It reports that run as not scored, with the command that scores it, and checks the rest;
    a run.json that names no benchmark adds nothing."""
    parity = tool("parity", monkeypatch)
    benches = build_demo_benches(tmp_path / "bench")[1:2]  # exam questions: 12 choice items
    run_sim(benches, tmp_path / "runs" / "scored")
    run_sim(benches, tmp_path / "runs" / "unscored", "--no-score")
    (tmp_path / "runs" / "empty").mkdir()
    (tmp_path / "runs" / "empty" / "run.json").write_text('{"format": 1}', encoding="utf-8")
    capsys.readouterr()
    argv = ["--via", "gymio", "--bench", str(tmp_path / "bench"), "--runs", str(tmp_path / "runs")]
    assert parity.main([*argv, "--report", str(tmp_path / "p.json")]) == 1  # a run left unchecked is a failure
    results = {r["run"]: r for r in json.loads((tmp_path / "p.json").read_text(encoding="utf-8"))["results"]}
    assert set(results) == {"scored", "unscored"}
    assert results["scored"]["compared"] == 12 and results["scored"].get("error") is None
    unscored = results["unscored"]
    assert unscored["compared"] == 0 and "not scored" in unscored["error"] and "vieval score" in unscored["error"]
    assert "not scored" in capsys.readouterr().out
