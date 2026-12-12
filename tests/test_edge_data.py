"""Edge cases of the benchmark folders, TAR conversion, the demo and the reports: each test is a bug
found by attacking that area, kept so it stays fixed. Synthetic data only."""

import json
import os
import re
from pathlib import Path

import pytest

from vieval import sim
from vieval.bench.tar import from_tar
from vieval.cli import main as cli
from vieval.data import CardError, check, load_benchmark
from vieval.demo import MARKER
from vieval.demo import main as demo_main
from vieval.run import Endpoint, run_benchmarks

QUIET = dict(progress=lambda *_: None)
GOOD = {"id": "b/1", "task": "short", "question": "Biển ghi gì?", "answers": ["Cấm đỗ xe"]}


def folder(base: Path, card, lines, name="b") -> Path:
    """A benchmark folder written by hand, as a user writes one: ``card`` a dict or raw text, ``lines`` items
    (dicts) or raw lines (text)."""
    root = base / name
    root.mkdir(parents=True)
    (root / "benchmark.json").write_text(card if isinstance(card, str) else json.dumps(card), encoding="utf-8")
    text = "".join((x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)) + "\n" for x in lines)
    (root / "test.jsonl").write_text(text, encoding="utf-8")
    return root


# --- demo --out ------------------------------------------------------------------------------------


def a_run_of_ones_own(out: Path) -> Path:
    """What docs/operations.md suggests after a demo: a run of one's own, written into the demo's folder."""
    bench = load_benchmark(out / "bench" / "demo-exam")
    srv = sim.start(sim.SimModel([bench], profile=sim.Profile(), seed=1))
    try:
        run_benchmarks([bench], Endpoint(url=sim.url(srv), model="mine"), out / "runs" / "sim", lang="vi", **QUIET)
    finally:
        srv.shutdown()
        srv.server_close()
    return out / "runs" / "sim"


def test_demo_never_deletes_what_it_did_not_write_in_its_own_folder(tmp_path, capsys):
    out = tmp_path / "try"
    assert demo_main(out, **QUIET) == 0
    mine = a_run_of_ones_own(out)
    verdicts = out / "runs" / "round-1" / "review.json"  # a reader's verdicts on the demo's run, from the web page
    verdicts.write_text('{"verdicts": {"demo-exam/test/0000": "dung"}}', encoding="utf-8")
    before = {p: p.read_bytes() for p in [*mine.iterdir(), verdicts]}
    assert cli(["demo", "--out", str(out)]) == 2
    err = capsys.readouterr().err
    assert "runs/round-1/review.json" in err and "runs/sim/" in err
    assert {p: p.read_bytes() for p in before} == before  # nothing deleted, nothing rewritten
    verdicts.unlink()
    for p in mine.iterdir():
        p.unlink()
    mine.rmdir()
    (out / "report.md").write_text("edited", encoding="utf-8")  # the demo's own file: replaced
    assert cli(["demo", "--out", str(out)]) == 0 and (out / "report.md").read_text(encoding="utf-8") != "edited"


OLDER = "Written by `vieval demo`, which replaces this folder on every run.\n"  # every demo folder made before the list
HALF_WAY = json.dumps({"note": "Written by `vieval demo`", "files": None})  # a demo stopped before it finished


@pytest.mark.parametrize("marker", [OLDER, HALF_WAY], ids=["older-vieval", "half-way"])
def test_a_demo_stopped_half_way_or_from_an_older_vieval_is_replaced_but_never_what_sits_beside_it(
    tmp_path, capsys, marker
):
    """A marker that lists no files left the demo everything under runs/round-0 and runs/round-1: a reader's
    review.json there (the web page saves verdicts beside the run) was deleted."""
    out = tmp_path / "try"
    assert demo_main(out, **QUIET) == 0
    (out / MARKER).write_text(marker, encoding="utf-8")
    (out / "runs" / "round-0" / ".vieval.lock").write_text("{}", encoding="utf-8")  # a demo killed while it ran
    assert cli(["demo", "--out", str(out)]) == 0  # only the demo's own files: replaced
    (out / MARKER).write_text(marker, encoding="utf-8")
    beside = [out / "runs" / "round-1" / name for name in ("review.json", "job.json")]  # a reader's verdicts, a job
    for f in beside:
        f.write_text('{"verdicts": {"demo-exam/test/0000": "dung"}}', encoding="utf-8")
    assert cli(["demo", "--out", str(out)]) == 2
    assert "runs/round-1/job.json, runs/round-1/review.json" in capsys.readouterr().err
    beside.append(a_run_of_ones_own(out) / "predictions.jsonl")
    assert cli(["demo", "--out", str(out)]) == 2 and "runs/sim/" in capsys.readouterr().err
    assert all(f.is_file() for f in beside)


def test_a_demo_that_cannot_clear_its_folder_leaves_it_the_demos(tmp_path, monkeypatch, capsys):
    """The demo deleted its marker with the rest (a sorted folder, as on Windows, lists it first); when a file then
    would not go (review.csv open in Excel), the folder was left without its marker, refused by every later demo."""
    out = tmp_path / "try"
    assert demo_main(out, **QUIET) == 0
    unlink, deleted = Path.unlink, []

    def in_use(self, *args, **kwargs):
        deleted.append(self.name)
        if self.name == "review.csv":
            raise PermissionError(13, "in use by another program", str(self))
        return unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", in_use)
    assert cli(["demo", "--out", str(out)]) == 2 and "review.csv" in capsys.readouterr().err
    monkeypatch.undo()
    assert MARKER not in deleted and (out / MARKER).is_file()
    assert cli(["demo", "--out", str(out)]) == 0 and (out / "report.html").is_file()
    elsewhere = tmp_path / "notes.txt"  # a marker that is a link: replaced by a file, never written through
    elsewhere.write_text(OLDER, encoding="utf-8")
    (out / MARKER).unlink()
    (out / MARKER).symlink_to(elsewhere)
    assert cli(["demo", "--out", str(out)]) == 0 and not (out / MARKER).is_symlink()
    assert elsewhere.read_text(encoding="utf-8") == OLDER


def test_the_demo_refuses_a_folder_it_cannot_look_into_before_it_deletes_anything(tmp_path, capsys):
    out = tmp_path / "try"
    assert demo_main(out, **QUIET) == 0
    locked = out / "runs" / "mine"
    locked.mkdir()
    (locked / "run.json").write_text("{}", encoding="utf-8")
    before = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    locked.chmod(0)
    try:
        if os.access(locked, os.R_OK):
            pytest.skip("this user reads any folder")
        assert cli(["demo", "--out", str(out)]) == 2 and "(runs/mine/)" in capsys.readouterr().err
    finally:
        locked.chmod(0o755)
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == before


def test_the_litter_a_file_browser_leaves_never_stops_the_demo(tmp_path):
    """Finder writes .DS_Store into each folder it shows (and "._" companion files on a disk that is not a Mac's),
    Windows Explorer Thumbs.db and desktop.ini: the demo refused its own folder as holding files it did not write,
    and a new folder made in Finder as not empty."""
    out = tmp_path / "try"
    out.mkdir()
    (out / ".DS_Store").write_bytes(b"\0\0\0\1Bud1")  # a new folder, opened in Finder
    assert cli(["demo", "--out", str(out)]) == 0
    for litter in ("bench/.DS_Store", "bench/._.DS_Store", "runs/round-1/Thumbs.db", "bench/demo-exam/Desktop.ini"):
        (out / litter).write_bytes(b"\0")
    assert cli(["demo", "--out", str(out)]) == 0 and (out / "report.html").is_file()
    assert ".DS_Store" not in (out / MARKER).read_text(encoding="utf-8")  # the list names what the demo wrote


@pytest.mark.parametrize("marker, rc", [('{"files": [["report.md"]]}', 2), ("[" * 100_000, 0)], ids=["list", "deep"])
def test_a_damaged_marker_is_read_as_far_as_it_can_be_never_a_traceback(tmp_path, marker, rc):
    """A list that names no file leaves the demo nothing (it refuses); a marker that is not one lists none."""
    out = tmp_path / "try"
    assert demo_main(out, **QUIET) == 0
    (out / MARKER).write_text(marker, encoding="utf-8")
    assert cli(["demo", "--out", str(out)]) == rc and (out / "report.md").is_file()


def test_the_demo_in_the_current_folder_runs_again(tmp_path, monkeypatch):
    """`--out .` a second time removed the demo's files, then failed to remove "." itself, and wrote nothing."""
    monkeypatch.chdir(tmp_path)
    assert cli(["demo", "--out", "."]) == 0
    assert cli(["demo", "--out", "."]) == 0 and (tmp_path / "report.html").is_file()


# --- check: what it cannot read, and what a run would crash on --------------------------------------


def test_check_reports_lines_and_fields_it_cannot_read_instead_of_a_traceback(tmp_path, capsys):
    """A hand-written JSONL with a broken line made `vieval check` print a traceback, not the problem."""
    root = folder(
        tmp_path,
        {"name": "b"},
        [
            GOOD,
            '{"id": "b/2", "task": "short",',  # cut short
            "[1, 2]",
            '"text"',
            dict(GOOD, id=["b/5"]),
            dict(GOOD, id="b/6", image=5),
            dict(GOOD, id="b/7", image=[None]),
            dict(GOOD, id="b/8", video=["a.mp4"]),
            dict(GOOD, id="b/9", task="choice", choices=[1, 2], answers=["B"]),
        ],
    )
    problems = "\n".join(check(root))
    for needle in (
        "test:2: not JSON",
        "test:3: not an item",
        "test:4: not an item",
        "test:5 (['b/5']): id must be text or a number",
        "test:6 (b/6): image must be a path or a list of paths",
        "test:7 (b/7): image must be a path or a list of paths",
        "test:8 (b/8): video must be a path",
        "test:9 (b/9): choices must be an object",
    ):
        assert needle in problems
    assert cli(["check", str(root)]) == 1 and "test:2: not JSON" in capsys.readouterr().out


@pytest.mark.parametrize(
    "card, needle",
    [
        ({"splits": ["test"]}, "splits in the card must be an object"),
        ({"splits": {"test": "test.jsonl"}}, "splits in the card must be an object"),
        ({"media_root": 5}, "media_root in the card must be a path"),
    ],
)
def test_check_reports_a_card_field_of_the_wrong_type(tmp_path, card, needle):
    root = folder(tmp_path, card, [dict(GOOD, image="media/a.png")])
    assert needle in "\n".join(check(root))


def test_check_finds_what_a_run_would_crash_on(tmp_path):
    """Each of these passed check, then stopped `vieval run` (or `score`) with a traceback."""
    root = folder(
        tmp_path,
        {
            "prompts": {"vi": {"temporal": 'Trả về {"start": ..., "end": ...}: {question}', "short": 5}},
            "max_tokens": {"short": "many", "open": 0},
        },
        [
            {"task": "short", "question": "Biển ghi gì?", "answers": ["x"]},
            dict(GOOD, id="b/2", task="choice", choices=["A", "B"], answers=["B"]),
            dict(GOOD, id="b/3", meta="cam-01"),
        ],
    )
    problems = "\n".join(check(root))
    for needle in (
        "test:1 (?): no id",
        "test:2 (b/2): choices must be an object",
        "test:3 (b/3): meta must be an object",
        "prompts: the vi template for temporal does not format",
        "prompts: the vi template for short is not text",
        "max_tokens for short must be a whole number of 1 or more",
        "max_tokens for open must be a whole number of 1 or more",
    ):
        assert needle in problems


@pytest.mark.parametrize("file", ["", "media"])
def test_check_reports_a_split_file_that_is_a_folder(tmp_path, file):
    """A card whose split "file" names a folder ("" names the benchmark's own) made check raise IsADirectoryError,
    from the checksum or from reading the lines."""
    root = folder(tmp_path, {"splits": {"test": {"file": file, "sha256": "0" * 64}}}, [GOOD])
    (root / "media").mkdir()
    assert check(root) == [f"test: {(root / file).name} is a folder, not a split file"]


def test_a_card_that_is_a_folder_is_one_line(tmp_path, capsys):
    """A folder named benchmark.json made load_benchmark, so check and every command, raise IsADirectoryError."""
    root = folder(tmp_path, {}, [GOOD])
    (root / "benchmark.json").unlink()
    (root / "benchmark.json").mkdir()
    with pytest.raises(CardError, match=r"benchmark\.json: cannot be read as a benchmark card"):
        check(root)
    assert cli(["check", str(root)]) == 2 and "cannot be read as a benchmark card" in capsys.readouterr().err


def test_a_split_or_a_card_this_user_may_not_read_is_one_line(tmp_path):
    root = folder(tmp_path, {"name": "b"}, [GOOD])
    for name in ("test.jsonl", "benchmark.json"):
        (root / name).chmod(0)
    try:
        if os.access(root / "test.jsonl", os.R_OK):
            pytest.skip("this user reads any file")
        with pytest.raises(CardError, match=r"benchmark\.json: cannot be read as a benchmark card \("):
            load_benchmark(root)
        (root / "benchmark.json").chmod(0o644)
        assert [line.split(" (")[0] for line in check(root)] == ["test: test.jsonl cannot be read"]
    finally:
        for name in ("test.jsonl", "benchmark.json"):
            (root / name).chmod(0o644)


def test_check_reports_a_name_the_file_system_refuses(tmp_path):
    """A split or media file named past the file system's limit (255 bytes: a hundred Vietnamese letters reach it),
    or a symbolic link that leads back to itself, made check raise OSError or RuntimeError, naming no item."""
    long = "x" * 300
    splits = {"test": {"file": "test.jsonl"}, "dev": {"file": f"{long}.jsonl"}}
    root = folder(tmp_path, {"splits": splits}, [dict(GOOD, image=f"media/{long}.png")])
    (root / "media").mkdir()
    (root / "media" / "loop.png").symlink_to(root / "media" / "loop.png")
    with (root / "test.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(dict(GOOD, id="b/2", image="media/loop.png")) + "\n")
    problems = check(root)
    assert len(problems) == 3, problems
    assert problems[0].startswith(f"dev: {long}.jsonl ")  # "cannot be read (...)"; Python 3.14: "is missing"
    assert problems[1].startswith(f"test:1 (b/1): cannot read media media/{long}.png: ")
    assert problems[2].startswith("test:2 (b/2): cannot read media media/loop.png: ")


def test_check_reports_a_media_folder_this_user_may_not_search_in_one_line(tmp_path):
    """A media_root on shared storage this user may not search made check raise PermissionError at the first item."""
    root = folder(tmp_path, {"media_root": "store"}, [dict(GOOD, id=f"b/{i}", image=f"cam/{i}.png") for i in range(3)])
    (root / "store" / "cam").mkdir(parents=True)
    (root / "store").chmod(0)
    try:
        if os.access(root / "store", os.X_OK):
            pytest.skip("this user searches any folder")
        problems = check(root)
    finally:
        (root / "store").chmod(0o755)
    assert len(problems) == 1 and problems[0].startswith("test:1 (b/0): cannot read media cam/0.png: ")
    assert problems[0].endswith(" (and 2 more items)")


def test_a_split_written_with_a_byte_order_mark_is_read(tmp_path):
    """Notepad and Excel save UTF-8 with a BOM: the run's reader and check refused the first line."""
    root = folder(tmp_path, "\ufeff" + json.dumps({"name": "b"}), [])
    (root / "test.jsonl").write_text("\ufeff" + json.dumps(GOOD, ensure_ascii=False) + "\n", encoding="utf-8")
    bench = load_benchmark(root)
    assert bench.name == "b" and bench.items()[0]["id"] == "b/1" and check(root) == []


# --- a benchmark is its folder: a split outside it, or with no item, is refused -------------------------------


def closed_endpoint() -> Endpoint:
    """An endpoint nothing listens on, its model named: a run refused while it plans never reaches it."""
    import socket

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return Endpoint(url=f"http://127.0.0.1:{port}/v1", model="m", retries=0)


@pytest.mark.parametrize("where", ["dot-dot", "absolute", "a link out"])
def test_a_split_the_card_places_outside_the_folder_is_never_read(tmp_path, capsys, where):
    """A card's split "file" could name any JSONL file on the machine: "../x.jsonl", an absolute path, or a link
    inside the folder leading out. check, run, score and the web page read it as the benchmark's items, and the page
    served them, though `pack` carries the folder only. It is refused as a media path outside the media folder is."""
    from vieval import web

    outside = tmp_path / "elsewhere" / "outside.jsonl"
    outside.parent.mkdir()
    outside.write_text(json.dumps(GOOD, ensure_ascii=False) + "\n", encoding="utf-8")
    root = tmp_path / "bench" / "b"
    root.mkdir(parents=True)
    file = {"dot-dot": "../../elsewhere/outside.jsonl", "absolute": str(outside), "a link out": "link.jsonl"}[where]
    if where == "a link out":
        (root / "link.jsonl").symlink_to(outside)
    card = {"name": "b", "splits": {"test": {"file": file}}}
    (root / "benchmark.json").write_text(json.dumps(card), encoding="utf-8")
    bench = load_benchmark(root)
    with pytest.raises(CardError, match="outside the benchmark folder"):
        bench.items("test")
    assert [p for p in check(root) if "outside the benchmark folder" in p], check(root)
    with pytest.raises(CardError, match="outside the benchmark folder"):
        run_benchmarks([bench], closed_endpoint(), tmp_path / "run", lang="vi", **QUIET)
    assert not (tmp_path / "run").exists()
    argv = ["run", "--server", closed_endpoint().url, "--model", "m"]
    assert cli([*argv, "--bench", str(root), "--out", str(tmp_path / "r")]) == 2
    err = capsys.readouterr().err
    assert "outside the benchmark folder" in err and "Traceback" not in err and not (tmp_path / "r").exists()
    assert web.App(tmp_path / "runs", [tmp_path / "bench"]).get_benchmarks({}, None)["benchmarks"] == []


def test_a_split_with_no_item_is_reported_and_never_run(tmp_path, capsys):
    """A split file holding no item passed check, and a run of it asked nothing and wrote a run of no items, read
    as a score. check names it, and a run refuses it before anything is asked."""
    root = folder(tmp_path, {"name": "b"}, [])
    assert check(root) == ["test: test.jsonl holds no items"]
    from vieval.run import RunStopped

    with pytest.raises(RunStopped, match="holds no items"):
        run_benchmarks([load_benchmark(root)], closed_endpoint(), tmp_path / "run", lang="vi", **QUIET)
    assert not (tmp_path / "run").exists()


# --- check: what a run would score wrong without a word ---------------------------------------------


def test_check_finds_what_a_run_would_score_wrong_without_a_word(tmp_path):
    """Each passed check, then the run asked "None", scored against "None" or "True", could never score an item
    right, or scored every right text answer 0."""
    root = folder(
        tmp_path,
        {
            "metrics": ["accuracy"],  # no text metric: every short and open item scores 0, right or wrong
            "prompts": {"vi": {"open": "Trả lời bằng tiếng Việt."}},  # the question is never sent
            "splits": {"test": {"file": "test.jsonl", "items": 9}},
        },
        [
            dict(GOOD, question=None),  # asked as "None"
            dict(GOOD, id="b/2", question=0),
            dict(GOOD, id="b/3", answers=[None]),  # scored against "None"
            dict(GOOD, id="b/4", task="yes_no", answers=["1"]),  # never read as yes or no
            dict(GOOD, id="b/5", task="temporal", answers=["1.5 - 3.0"]),  # never read as a span
            dict(GOOD, id="b/6", task="open"),
            dict(GOOD, id="b/7", task="yes_no", answers=[True]),
        ],
    )
    problems = "\n".join(check(root))
    for needle in (
        "test:1 (b/1): empty question",
        "test:2 (b/2): question is not text",
        "test:3 (b/3): answer None is not text",
        "test:4 (b/4): reference '1' reads as neither yes nor no",
        "test:5 (b/5): reference '1.5 - 3.0' is not a time span",
        "test:7 (b/7): answer True is not text",
        "no text metric among the card's metrics ['accuracy']: its 4 short and open items would all score 0",
        "prompts: the vi template for open never sends the question",
        "test: the card says 9 items, test.jsonl has 7",
    ):
        assert needle in problems
    other = folder(tmp_path, {"metrics": ["exact", "f1"], "primary": "anls"}, [GOOD], name="c")
    assert "primary 'anls' is not one of the card's metrics" in "\n".join(check(other))


@pytest.mark.parametrize("metric", [["exact"], {"name": "exact"}])
def test_a_metric_that_is_a_list_or_an_object_is_one_line(tmp_path, metric):
    """The text-metric line matched the card's metrics as a set: a list or an object among them raised TypeError
    (unhashable) where check had said "unknown metric". The scorer stops at one, so "would all score 0" is not said."""
    root = folder(tmp_path, {"metrics": [metric]}, [GOOD])
    assert check(root) == [f"unknown metric {metric!r} in the card"]


def test_a_card_that_is_not_a_json_object_is_one_line_in_every_command(tmp_path, capsys):
    """A card cut short, or written as a list, stopped check, run, census and power with a traceback."""
    for name, text in (("cut", '{"name": "b",'), ("listed", "[1, 2]")):
        root = folder(tmp_path, text, [GOOD], name=name)
        out = tmp_path / f"run-{name}"
        for argv in (
            ["check", str(root)],
            ["census", str(root)],
            ["power", "--bench", str(root)],
            ["run", "--server", "http://127.0.0.1:9/v1", "--model", "m", "--bench", str(root), "--out", str(out)],
        ):
            assert cli(argv) == 2, argv
            err = capsys.readouterr().err.strip()
            assert len(err.splitlines()) == 1 and f"{name}/benchmark.json" in err and "not a benchmark card" in err
        assert not out.exists()


def test_the_web_page_leaves_out_a_folder_whose_card_is_not_an_object(tmp_path):
    """One such folder among the benchmarks made the page's benchmark list fail (AttributeError)."""
    from vieval import web
    from vieval.data import write_benchmark

    write_benchmark(tmp_path / "bench" / "good", {"name": "good"}, {"test": [GOOD]})
    folder(tmp_path / "bench", "[1, 2]", [GOOD], name="listed")
    (tmp_path / "runs").mkdir()
    page = web.App(tmp_path / "runs", [tmp_path / "bench"]).get_benchmarks({}, None)
    assert [b["name"] for b in page["benchmarks"]] == ["good"]


# --- from-tar ----------------------------------------------------------------------------------------

MCQ = "Which vehicle caused the crash?\nA) A car\nB) A truck\nAnswer with the option's letter."


def tar_doc(path: Path, items: list[dict], **extra) -> Path:
    """A file in TAR-Bench's test format (synthetic items)."""
    doc = {"format": "tao-vl-reason-v1.0", "items": items, **extra}
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return path


def tar_item(idx, task="mcq", question=MCQ, answer="B) A truck", video="cam/a.mp4", **more) -> dict:
    return {"item_index": idx, "task_type": task, "video_id": video, "question": question, "answer": answer, **more}


@pytest.mark.parametrize("answer", ["B", "b)", "B.", "B: A truck", "(B) A truck", "B) A truck", " B"])
def test_from_tar_reads_an_mcq_reference_letter_in_its_usual_shapes(tmp_path, answer):
    gt = tar_doc(tmp_path / "gt.json", [tar_item("m1", answer=answer)])
    bench = from_tar(gt, tmp_path / "tar", lang="en")
    assert bench.items()[0]["answers"] == ["B"] and check(bench.root, deep=False) == []


@pytest.mark.parametrize("answer", ["A truck", "Answer: B", "An SUV failed to yield.", "The answer is B."])
def test_from_tar_refuses_an_mcq_answer_that_does_not_start_with_its_letter(tmp_path, answer):
    """Its first character was taken as the letter: "A truck" (option B's text) and "Answer: B" became A."""
    gt = tar_doc(tmp_path / "gt.json", [tar_item("m1", answer=answer)])
    with pytest.raises(ValueError, match="m1: an mcq answer that does not start with its option letter"):
        from_tar(gt, tmp_path / "tar", lang="en")
    assert not (tmp_path / "tar").exists()


YN_EN = "Does the truck stop?\nAnswer with Yes or No."
YN_VI = "Xe tải có dừng không?\nHãy đáp Có hoặc Không."


def test_a_blank_translation_leaves_its_item_in_english_never_an_empty_question(tmp_path):
    """The docstring: an item with no translation stays English. A blank one ("" or spaces, as a translator leaves
    an item it skipped) became the item's question: an empty one, which check then refused."""
    gt = tar_doc(tmp_path / "gt.json", [tar_item("y1", "bcq", YN_EN, "Yes"), tar_item("y2", "bcq", YN_EN, "No")])
    (tmp_path / "q.json").write_text(json.dumps({"y1": "", "y2": "   "}), encoding="utf-8")
    bench = from_tar(gt, tmp_path / "from-map", questions=tmp_path / "q.json")
    assert [(it["lang"], it["question"], it["answers"]) for it in bench.items()] == [
        ("en", YN_EN, ["Yes"]),
        ("en", YN_EN, ["No"]),
    ]
    translated = tar_doc(  # a translation file of its own: question beside question_en, one left blank
        tmp_path / "translated.json",
        [tar_item("y1", "bcq", "", "", question_en=YN_EN), tar_item("y2", "bcq", YN_VI, "", question_en=YN_EN)],
        metadata={"task": "tar_test"},
    )
    bench = from_tar(translated, tmp_path / "from-file")
    assert [(it["lang"], it["question"]) for it in bench.items()] == [("en", YN_EN), ("vi", YN_VI)]
    assert check(bench.root, deep=False) == []


def test_translations_reach_items_whose_index_is_a_number(tmp_path):
    """JSON keys are text: a map's "0" never matched an item_index of 0, so every such item stayed English."""
    gt = tar_doc(tmp_path / "gt.json", [tar_item(0, "bcq", YN_EN, "Yes"), tar_item(1, "open_qa", "What happens?", "")])
    (tmp_path / "q.json").write_text(json.dumps({"0": YN_VI, "1": "Chuyện gì xảy ra?"}), encoding="utf-8")
    (tmp_path / "r.json").write_text(json.dumps({"1": "Xe tải dừng lại."}), encoding="utf-8")
    bench = from_tar(gt, tmp_path / "tar", questions=tmp_path / "q.json", references=tmp_path / "r.json")
    items = {it["id"]: it for it in bench.items()}
    assert items["tar/dev/0"]["question"] == YN_VI and items["tar/dev/0"]["answers"] == ["Có"]
    assert items["tar/dev/1"]["lang"] == "vi" and items["tar/dev/1"]["answers"] == ["Xe tải dừng lại."]


@pytest.mark.parametrize(
    "doc, needle",
    [
        ([], "not a file in TAR-Bench's test format"),
        ({"format": "tao-vl-reason-v1.0"}, "not a file in TAR-Bench's test format"),
        ({"format": "tao-vl-reason-v1.0", "items": []}, "no items: nothing to convert"),
        ({"items": [tar_item("v1", video=None)]}, "v1: no video_id"),
        ({"items": [tar_item("v1", video="")]}, "v1: no video_id"),
        ({"items": [{"task_type": "bcq", "video_id": "a.mp4", "question": "q?"}]}, "item 1: no item_index"),
        ({"items": [tar_item("q1", question=None)]}, "q1: no question"),
    ],
)
def test_from_tar_refuses_what_it_cannot_convert_by_name(tmp_path, doc, needle):
    """A clip-less item became a video question asked without its video (check passed it); the rest stopped with
    a KeyError, AttributeError or TypeError that named no item."""
    (tmp_path / "gt.json").write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match=needle):
        from_tar(tmp_path / "gt.json", tmp_path / "tar")
    assert not (tmp_path / "tar").exists()


# --- reports -----------------------------------------------------------------------------------------


def scored_run(out: Path, benches, profile=None, fail_all=None, model="m"):
    """A run of the simulated model, scored and loaded; ``fail_all`` an HTTP status every call gets."""
    from vieval.report import load_run
    from vieval.score import score_run

    model_ = sim.SimModel(benches, profile=profile or sim.Profile(), seed=3)
    if fail_all:
        model_.fail_all = fail_all
    srv = sim.start(model_)
    try:
        run_benchmarks(benches, Endpoint(url=sim.url(srv), model=model, retries=0), out, max_errors="100%", **QUIET)
    finally:
        srv.shutdown()
        srv.server_close()
    score_run(out)
    return load_run(out)


def camera_bench(base: Path, title="Camera", camera="c1", n=10):
    from vieval.data import write_benchmark
    from vieval.run import solid_png

    (base / "cam" / "media").mkdir(parents=True, exist_ok=True)
    (base / "cam" / "media" / "a.png").write_bytes(solid_png())
    items = [
        {
            "id": f"cam/{i}",
            "task": "yes_no",
            "question": f"Có sự cố {i} không?",
            "image": "media/a.png",
            "answers": ["Có"],
            "meta": {"camera": camera},
        }
        for i in range(n)
    ]
    return write_benchmark(base / "cam", {"name": "cam", "title": title, "metrics": ["exact"]}, {"test": items})


def test_slices_keep_two_runs_apart_when_their_folders_share_a_name(tmp_path):
    """`report a/final b/final --by camera` merged the two runs' scores: 50.0 for both, over twice the items."""
    from vieval.report import slices

    bench = camera_bench(tmp_path)
    right = scored_run(tmp_path / "a" / "final", [bench], sim.Profile(yes_no_right=1.0))
    wrong = scored_run(tmp_path / "b" / "final", [bench], sim.Profile(yes_no_right=0.0))
    assert slices([right, wrong], "camera")[1] == [["cam", "c1", 10, "100.0", "0.0"]]


def test_a_comparison_left_empty_by_failed_calls_is_never_called_unscored(tmp_path):
    """A benchmark with references whose second run failed every call read "unscored (references withheld)" in the
    report, and "first run" on the card, though the first run had scored it."""
    from vieval.report import UNSCORED, progress_card, render

    bench = camera_bench(tmp_path)
    first = scored_run(tmp_path / "first", [bench])
    failed = scored_run(tmp_path / "failed", [bench], fail_all=500)
    row = next(line for line in render([first, failed]).splitlines() if line.startswith("| cam | failed − first"))
    assert UNSCORED not in row and "no item both runs answered" in row
    card = progress_card([first, failed])
    assert "first run" not in card and "no item both runs answered" in card


def test_markdown_tables_keep_their_columns_whatever_a_name_holds(tmp_path):
    """A "|" or a line break in a benchmark title, a model name or a meta value split a cell in two: the numbers
    of report.md and the card fell under the wrong headers."""
    from vieval.report import progress_card, render

    bench = camera_bench(tmp_path, title="Camera | night\nset", camera="cam|1")
    a = scored_run(tmp_path / "a", [bench], model="org/model|v2")
    b = scored_run(tmp_path / "b", [bench])
    for text in (render([a, b], "md", slice_by="camera"), progress_card([a, b])):
        tables = [block.splitlines() for block in text.split("\n\n") if block.startswith("|")]
        assert tables
        for rows in tables:
            widths = {len(re.findall(r"(?<!\\)\|", row)) for row in rows}
            assert len(widths) == 1, rows


def test_readouts_take_a_split_whose_ids_mix_numbers_and_text(tmp_path):
    """check accepts an id that is text or a number. A split mixing them (1, "x2") ran and scored, then report,
    the card, the review sheet and the web page's compare stopped with a TypeError, sorting the ids."""
    from vieval import web
    from vieval.data import write_benchmark
    from vieval.report import compare, progress_card, render, review_sheet
    from vieval.run import solid_png

    (tmp_path / "b" / "media").mkdir(parents=True)
    (tmp_path / "b" / "media" / "a.png").write_bytes(solid_png())
    items = [
        {
            "id": i if i % 2 else f"x{i}",
            "task": "yes_no",
            "question": f"Có {i} không?",
            "image": "media/a.png",
            "answers": ["Có"],
        }
        for i in range(6)
    ]
    bench = write_benchmark(tmp_path / "b", {"name": "b"}, {"test": items})
    assert check(bench.root) == []
    first, second = (scored_run(tmp_path / "runs" / name, [bench]) for name in ("first", "second"))
    assert compare(first, second)[0]["items"] == 6
    assert "| b |" in render([first, second]) and "| b |" in progress_card([first, second])
    assert review_sheet(second, tmp_path / "review.csv") == 6
    page = web.App(tmp_path / "runs", [tmp_path / "b"]).get_compare({"a": ["first"], "b": ["second"]}, None)
    assert page["rows"][0]["items"] == 6


@pytest.mark.parametrize(
    "metrics,said",
    [
        (
            {"status": "incomplete", "benchmarks": [{"benchmark": "b", "items": 10, "errors": "1", "missing": 2}]},
            "2 of 10 items have no answer (0 failed calls, 2 not asked)",
        ),
        (
            {"status": "incomplete", "items": "10", "errors": 1, "missing": None, "benchmarks": []},
            "1 of 0 items have no answer (1 failed calls, 0 not asked)",
        ),
        (
            {"benchmarks": ["b", {"benchmark": "c", "items": 4, "errors": 1, "missing": 0}]},
            "1 of 4 items have no answer (1 failed calls, 0 not asked)",
        ),
    ],
    ids=["a count that is text", "counts of the run that are not whole", "an entry that is not an object"],
)
def test_the_incomplete_note_adds_up_whole_counts_only(tmp_path, metrics, said):
    """The report's line for an incomplete run added metrics.json's counts as they stood: "errors": "1" (a
    hand-edited or foreign file) raised TypeError in `vieval report`, and the page's progress card answered 500.
    Only whole counts are added; anything else counts 0, and an entry that is not an object is skipped."""
    from vieval.report import Run, incomplete_note

    note = incomplete_note(Run(path=tmp_path / "r", metrics=metrics, scores=[]))
    assert note is not None and note.startswith(f"Incomplete: r: {said}"), note


# --- prepare -----------------------------------------------------------------------------------------


def test_prepare_never_gives_two_different_images_one_file(tmp_path, monkeypatch):
    """Images were named by the key made safe (any other character to "_") and cut at 120 characters, and a name
    already written was reused: "cam/1" and "cam_1", or two long URLs alike for 120 characters, got the first
    one's picture, without a word."""
    import sys
    import types

    from vieval.bench import prepare_hf
    from vieval.run import solid_png

    class FakeDS(list):
        features = {"img": None}

        def cast_column(self, col, feature):
            return self

    long = "https://example.org/" + "a" * 120
    keys = ["cam/1", "cam_1", long + "/1.jpg", long + "/2.jpg", "cam/1"]  # the last shares the first's picture
    pngs = [solid_png((40 * n, 0, 0)) for n in range(4)] + [solid_png((0, 0, 0))]
    rows = [
        {"qid": n, "img": {"bytes": png, "path": None}, "key": key, "q": f"Câu {n}?", "ans": "x"}
        for n, (key, png) in enumerate(zip(keys, pngs, strict=True))
    ]
    fake = types.ModuleType("datasets")
    fake.load_dataset = lambda *a, **k: FakeDS(rows)
    fake.Image = lambda decode=True: None
    monkeypatch.setitem(sys.modules, "datasets", fake)
    spec = {"name": "fake", "hf_id": "org/fake", "split": "test", "id": "qid", "image": "img", "image_key": "key"}
    spec |= {"question": "q", "answers": "ans", "metrics": ["exact"]}
    bench = prepare_hf(tmp_path / "fake", spec)
    images = [it["image"] for it in bench.items()]
    assert len(set(images[:4])) == 4 and images[4] == images[0]
    assert [(bench.root / rel).read_bytes() for rel in images] == pngs[:4] + [pngs[0]]


def test_a_zip_of_images_never_gives_two_different_images_one_file(tmp_path, monkeypatch):
    """prepare_coco_json wrote each image as its file name made safe: "x y.jpg" and "x_y.jpg" both became
    media/x_y.jpg, the second over the first, and both items showed the second picture."""
    import sys
    import types
    import zipfile

    from vieval.bench import prepare_coco_json
    from vieval.run import solid_png

    pngs = {"x y.jpg": solid_png((200, 0, 0)), "x_y.jpg": solid_png((0, 200, 0))}

    def hf_hub_download(repo, filename, repo_type=None, revision=None):
        path = tmp_path / "hub" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        if filename.endswith(".zip"):
            with zipfile.ZipFile(path, "w") as z:
                for name, png in pngs.items():
                    z.writestr(f"imgs/{name}", png)
        else:
            images = [{"id": n, "filename": name} for n, name in enumerate(pngs)]
            anns = [{"id": n, "image_id": n, "question": f"Ảnh {n}?", "answers": ["x"]} for n in range(2)]
            path.write_text(json.dumps({"images": images, "annotations": anns}), encoding="utf-8")
        return str(path)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=hf_hub_download))
    spec = {"name": "coco", "hf_id": "org/coco", "split": "dev", "files": {"dev": "dev.json"}}
    spec |= {"images_zip": {"dev": "dev.zip"}, "task": "open", "metrics": ["f1"]}
    bench = prepare_coco_json(tmp_path / "coco", spec)
    images = [it["image"] for it in bench.items()]
    assert images[0] == "media/x_y.jpg" and images[1].endswith(".jpg") and images[1] != images[0]
    assert [(bench.root / rel).read_bytes() for rel in images] == list(pngs.values())
