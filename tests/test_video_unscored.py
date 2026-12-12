"""Video question answering and benchmarks whose references are withheld: the format, the runner's
request bodies, the simulated server, scoring without references, the readouts, TAR-Bench's test
format and the web app (clips with byte ranges, unscored pages). Synthetic data only."""

import base64
import csv
import http.client
import json
import threading
import time
from pathlib import Path
from urllib.parse import unquote, urlencode, urlsplit
from urllib.request import url2pathname

import pytest

from vieval import sim, web
from vieval.bench.tar import from_tar
from vieval.cli import main as cli
from vieval.data import TASKS, check, write_benchmark
from vieval.demo import build_demo_benches
from vieval.report import compare, load_run, progress_card, render, review_sheet
from vieval.run import Endpoint, build_request, doctor, run_benchmarks
from vieval.score import score_run, valid_format

QUIET = dict(progress=lambda *_: None)
# Not a real video: nothing here decodes it. 4 KiB, so byte ranges have room.
CLIP = b"\x00\x00\x00\x18ftypmp42" + bytes(range(256)) * 16
CLIPS = ("cam-1/a.mp4", "cam-1/b.mp4", "cam 2/c=1.mp4")  # a space and "=" in a path, as real sets have
AS_GIVEN = {lang: {task: "{question}" for task in TASKS} for lang in ("vi", "en")}
YN = "Có va chạm không?\n\nHãy đáp đúng một từ: Có hoặc Không."
MCQ = "Xe nào gây ra va chạm?\n\nA) Xe tải trắng\nB) Xe máy đỏ\n\nHãy đáp bằng chữ cái của phương án."
SPAN = "Va chạm xảy ra khi nào?\n\nHãy trả về JSON có hai khóa start và end."
OPEN = "Mô tả con đường và khung cảnh trong đoạn video."  # the same for every clip


def clip_files(base: Path) -> Path:
    videos = base / "videos"
    for rel in CLIPS:
        (videos / rel).parent.mkdir(parents=True, exist_ok=True)
        (videos / rel).write_bytes(CLIP)
    return videos


def video_bench(base: Path, name="clips", references="withheld", answers=None) -> "object":
    """A TAR-style set: questions carry their own instruction, clips live outside the folder."""
    clip_files(base)
    answers = answers or {}
    items = []
    for i, rel in enumerate(CLIPS):
        for task, q, extra in (
            ("yes_no", YN, {}),
            ("choice", MCQ, {"choices": {"A": "Xe tải trắng", "B": "Xe máy đỏ"}}),
            ("temporal", SPAN, {}),
            ("open", OPEN, {}),
        ):
            iid = f"{name}/test/{i}-{task}"
            items.append(
                {
                    "id": iid,
                    "task": task,
                    "question": q,
                    "video": rel,
                    "answers": answers.get(iid, []),
                    "question_en": f"[en] {q}",
                    "meta": {"camera": rel.split("/")[0]},
                    **extra,
                }
            )
    card = {
        "name": name,
        "title": f"Clips ({name})",
        "lang": "vi",
        "metrics": ["f1", "exact"],
        "primary": "f1",
        "media_root": "../videos",
        "prompts": AS_GIVEN,
    }
    if references:
        card["references"] = references
    return write_benchmark(base / name, card, {"test": items})


def answer_key(prefix="clips"):
    """References for a scored twin of video_bench: the open question differs per clip only in its answer."""
    out = {}
    for i in range(len(CLIPS)):
        out[f"{prefix}/test/{i}-yes_no"] = ["Có" if i % 2 == 0 else "Không"]
        out[f"{prefix}/test/{i}-choice"] = ["B"]
        out[f"{prefix}/test/{i}-temporal"] = ['{"start": "00:01.0", "end": "00:03.0"}']
        out[f"{prefix}/test/{i}-open"] = [f"Ngã tư thứ {i + 1} có đèn tín hiệu và vạch kẻ đường."]
    return out


def serve_sim(benches, profile=None):
    model = sim.SimModel(benches, profile=profile or sim.Profile(), seed=4)
    return model, sim.start(model)


def stop(srv):
    srv.shutdown()
    srv.server_close()


def parts(body: dict) -> list[dict]:
    """The content parts of a chat request's messages."""
    return [
        p
        for m in body.get("messages", [])
        if isinstance(m.get("content"), list)
        for p in m["content"]
        if isinstance(p, dict)
    ]


def media_server(benches, profile=None, refuse_images=False):
    """The simulated model reading media as vLLM does in file mode: the server opens each file:// URL itself and
    answers HTTP 500 for a file that is not there, as vLLM 0.35 does. With ``refuse_images``, a request that
    carries an image gets HTTP 400, as vLLM started for clips only (--limit-mm-per-prompt '{"image": 0,
    "video": 1}') answers."""
    model, srv = serve_sim(benches, profile)

    def status(body):
        found = parts(body)
        if refuse_images and any(p.get("type") == "image_url" for p in found):
            return 400
        for p in found:
            url = str((p.get("image_url") or p.get("video_url") or {}).get("url", ""))
            if url.startswith("file://") and not Path(url2pathname(urlsplit(url).path)).is_file():
                return 500
        return 200

    model.status = status
    return model, srv


# --- the format ------------------------------------------------------------------------------------


def test_check_accepts_empty_answers_only_where_the_card_says_references_are_withheld(tmp_path):
    assert check(video_bench(tmp_path / "w").root) == []
    complete = video_bench(tmp_path / "c", references=None)
    assert "no reference answer" in "\n".join(check(complete.root))
    keyed = video_bench(tmp_path / "k", answers=answer_key())
    assert "the card says references are withheld, but the item has one" in "\n".join(check(keyed.root))
    partial = video_bench(tmp_path / "p", references="partial", answers={"clips/test/0-yes_no": ["Có"]})
    assert check(partial.root) == []
    card = json.loads((partial.root / "benchmark.json").read_text(encoding="utf-8"))
    (partial.root / "benchmark.json").write_text(json.dumps({**card, "references": "secret"}), encoding="utf-8")
    assert "is not one of" in "\n".join(check(partial.root))


def test_check_names_a_missing_clip_once_for_all_its_items(tmp_path):
    bench = video_bench(tmp_path)
    (tmp_path / "videos" / "cam-1" / "a.mp4").unlink()
    problems = check(bench.root)
    assert problems == ["test:1 (clips/test/0-yes_no): missing media cam-1/a.mp4 (and 3 more items)"]


# --- what the runner sends -------------------------------------------------------------------------


def test_a_video_item_is_one_video_url_part_in_each_media_mode(tmp_path):
    bench = video_bench(tmp_path)
    item = bench.items()[-1]  # cam 2/c=1.mp4, an open question
    clip = tmp_path / "videos" / "cam 2" / "c=1.mp4"

    def parts(**kw):
        return build_request(bench, item, Endpoint(url="http://x/v1", **kw), "m", "vi")["messages"][-1]["content"]

    video, text = parts(video_mode="file")
    assert video == {"type": "video_url", "video_url": {"url": clip.resolve().as_uri()}}
    assert text == {"type": "text", "text": OPEN}
    video, _ = parts(video_mode="base64")
    head, _, data = video["video_url"]["url"].partition(",")
    assert head == "data:video/mp4;base64" and base64.b64decode(data) == CLIP
    video, _ = parts(video_mode="http", media_base_url="http://media:8080/clips/")
    assert video["video_url"]["url"] == "http://media:8080/clips/cam%202/c=1.mp4"
    with pytest.raises(ValueError, match="media-base-url"):
        parts(video_mode="http")
    both = dict(item, image="still.png")
    (tmp_path / "videos" / "still.png").write_bytes(b"\x89PNG")
    content = build_request(bench, both, Endpoint(url="http://x/v1"), "m", "vi")["messages"][-1]["content"]
    assert [c["type"] for c in content] == ["image_url", "video_url", "text"]


def test_a_question_that_carries_its_instruction_is_sent_once_and_english_runs_ask_question_en(tmp_path):
    bench = video_bench(tmp_path)
    yn, mcq = bench.items()[0], bench.items()[1]
    body = build_request(bench, yn, Endpoint(url="http://x/v1"), "m", "vi")
    assert body["messages"][-1]["content"][-1]["text"] == YN  # nothing appended
    assert body["structured_outputs"] == {"choice": ["Có", "Không"]}
    assert bench.prompt(mcq, "vi") == MCQ and mcq["choices"] == {"A": "Xe tải trắng", "B": "Xe máy đỏ"}
    body = build_request(bench, yn, Endpoint(url="http://x/v1"), "m", "en")
    assert body["messages"][-1]["content"][-1]["text"] == f"[en] {YN}"
    assert body["structured_outputs"] == {"choice": ["Yes", "No"]}


def test_an_item_with_no_text_in_the_run_language_is_asked_in_its_own(tmp_path):
    root = tmp_path / "mixed"
    items = [
        {
            "id": "m/1",
            "task": "yes_no",
            "lang": "en",
            "question": "Is there a crash?\nAnswer with Yes or No.",
            "answers": ["Yes"],
        },
        {"id": "m/2", "task": "yes_no", "question": YN, "answers": ["Có"]},
    ]
    bench = write_benchmark(root, {"name": "m", "lang": "vi", "prompts": AS_GIVEN}, {"test": items})
    english, vietnamese = bench.items()
    assert bench.ask_lang(english, "vi") == "en" and bench.ask_lang(vietnamese, "vi") == "vi"
    assert build_request(bench, english, Endpoint(url="http://x/v1"), "m", "vi")["structured_outputs"] == {
        "choice": ["Yes", "No"]
    }
    plain = write_benchmark(tmp_path / "plain", {"name": "p", "lang": "vi"}, {"test": items})
    assert plain.ask_lang(plain.items()[0], "vi") == "vi"  # vieval's templates: the run's language


# --- the simulated server ----------------------------------------------------------------------------


def test_the_simulated_server_answers_clips_and_tells_shared_questions_apart(tmp_path):
    bench = video_bench(tmp_path, references=None, answers=answer_key())
    exact = sim.Profile(
        verbose=0, tone=0, nfd=0, iy=0, diacritics=0, english=0, han=0, wrong=0, choice_right=1, yes_no_right=1
    )
    for mode in ("file", "http"):
        model, srv = serve_sim([bench], exact)
        try:
            run_benchmarks(
                [bench],
                Endpoint(url=sim.url(srv), video_mode=mode, media_base_url="http://m/"),
                tmp_path / f"run-{mode}",
                lang="vi",
                **QUIET,
            )
        finally:
            stop(srv)
        assert model.misses == 0
        assert all(any(p.get("type") == "video_url" for p in b["messages"][-1]["content"]) for b in srv.bodies)
        m = score_run(tmp_path / f"run-{mode}")["benchmarks"][0]
        assert m["primary"]["fair"] == pytest.approx(1.0)  # each clip got its own answer


# --- scoring without references ----------------------------------------------------------------------


@pytest.fixture
def withheld_run(tmp_path):
    bench = video_bench(tmp_path)
    model, srv = serve_sim([bench])
    try:
        run_benchmarks([bench], Endpoint(url=sim.url(srv)), tmp_path / "run", lang="vi", **QUIET)
    finally:
        stop(srv)
    assert model.misses == 0
    return bench, tmp_path / "run", score_run(tmp_path / "run")


def test_a_withheld_benchmark_is_measured_not_scored(withheld_run):
    bench, run, metrics = withheld_run
    m = metrics["benchmarks"][0]
    assert m["references"] == "withheld" and (m["scored_items"], m["unscored_items"]) == (0, 12)
    assert m["primary"]["fair"] is None and m["primary"]["official"] is None
    assert m["answered"] == 12 and m["errors"] == 0
    assert m["format"]["closed_answered"] == 9 and m["format"]["parsed"] == 1.0 and m["format"]["valid"] == 1.0
    assert m["language"]["as_asked_checked"] == 3 and m["latency"]["p50_s"] is not None
    assert all(t["fair"] is None and t["scored"] == 0 for t in m["by_task"].values())
    rows = [json.loads(x) for x in (run / "scores.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(r["scored"] is False and r["fair"] is None and r["official"] is None for r in rows)
    assert {r["lang_ref"] for r in rows if r["task"] == "open"} == {"vi"}  # expected: the language asked in
    assert all(r["valid"] is True for r in rows if r["task"] != "open")


def test_valid_format_is_strict_where_parsed_is_lenient():
    yn, ch = {"task": "yes_no"}, {"task": "choice", "choices": {"A": "x", "B": "y"}}
    span = {"task": "temporal"}
    assert valid_format(yn, "Có", "vi") and valid_format(yn, "không.", "vi") and valid_format(yn, "Yes", "en")
    assert not valid_format(yn, "Yes", "vi") and not valid_format(yn, "Có, vì xe bị lật.", "vi")
    assert valid_format(ch, "B", "vi") and valid_format(ch, "(A)", "vi") and valid_format(ch, "b)", "vi")
    assert not valid_format(ch, "C", "vi") and not valid_format(ch, "B) Xe máy đỏ", "vi")
    assert valid_format(span, '{"start": "00:01.5", "end": "00:03"}', "vi")
    assert valid_format(span, '```json\n{"start": "00:01", "end": "00:02"}\n```', "vi")
    assert not valid_format(span, '{"start": "00:05", "end": "00:02"}', "vi")
    assert not valid_format(span, "từ 00:01 đến 00:02", "vi") and not valid_format(span, '{"start": "00:01"}', "vi")
    assert valid_format({"task": "open"}, "Một câu.", "vi") is None and valid_format(yn, None, "vi") is None


def test_partial_references_score_only_the_items_that_have_one(tmp_path):
    key = {k: v for k, v in answer_key().items() if not k.endswith("-open")}  # closed items only
    bench = video_bench(tmp_path, references="partial", answers=key)
    model, srv = serve_sim([bench], sim.Profile(choice_right=1, yes_no_right=1))
    try:
        run_benchmarks([bench], Endpoint(url=sim.url(srv)), tmp_path / "run", lang="vi", **QUIET)
    finally:
        stop(srv)
    m = score_run(tmp_path / "run")["benchmarks"][0]
    assert m["references"] == "partial" and (m["scored_items"], m["unscored_items"]) == (9, 3)
    assert m["primary"]["fair"] == pytest.approx(1.0)
    assert m["by_task"]["open"]["scored"] == 0 and m["by_task"]["open"]["fair"] is None


def test_the_readouts_say_unscored_and_show_what_needs_no_reference(withheld_run, tmp_path):
    bench, run, _ = withheld_run
    r = load_run(run)
    text = render([r], "md")
    assert "unscored (references withheld): answered 12/12" in text and "## Answers without a reference" in text
    assert "unscored (references withheld)" in render([r], "html")
    assert "| clips | cam-1 | 8 | unscored |" in render([r], "md", slice_by="camera")  # no score to break down
    card = progress_card([r])
    assert "| Clips (clips) | unscored | – | – | references withheld |" in card and "parsed 100.0%" in card
    assert compare(r, r) == []  # nothing paired to compare
    assert "no paired score" not in render([r, r], "md") and "unscored (references withheld)" in render([r, r], "md")
    n = review_sheet(r, tmp_path / "sheet.csv", n=50)
    with open(tmp_path / "sheet.csv", encoding="utf-8-sig") as f:
        sheet = list(csv.DictReader(f))
    assert n == 12 and {row["auto_fair"] for row in sheet} == {""}
    assert {row["why"] for row in sheet} <= {
        "no reference: a reader judges it",
        "no reference; not in the requested form",
        "answer language: mixed",
        "answer language: en",
        "answer language: other",
    }


# --- TAR-Bench's test format -----------------------------------------------------------------------------


def tar_file(path: Path, translated: bool, answers: bool) -> Path:
    """A TAR-Bench-style file: English questions with their instructions, or a translation beside them."""
    en = {
        "bcq": "Does the red car stop at the light?\n\nReply Yes or No only.",
        "mcq": "What caused the crash?\n\nA) A van turned left.\nB) An SUV failed to yield.\n\n"
        "Reply with the option's letter only.",
        "temporal_localization": "When does the crash happen?\n\nReturn JSON with the keys 'start' and 'end' (mm:ss).",
        "scene_description": "Describe the road and its surroundings in this clip.",
    }
    vi = {"bcq": YN, "mcq": MCQ, "temporal_localization": SPAN, "scene_description": OPEN}
    ref = {
        "bcq": "Yes",
        "mcq": "B) An SUV failed to yield.",
        "temporal_localization": '{"start": "00:01.00", "end": "00:02.50"}',
        "scene_description": "A four-way intersection with traffic lights.",
    }
    items = []
    for n, task in enumerate(en):
        it = {
            "item_index": f"{n:016x}",
            "task_type": task,
            "video_id": CLIPS[n % 3],
            "question": vi[task] if translated else en[task],
            "answer": ref[task] if answers else "",
        }
        if translated:
            it["question_en"] = en[task]
        items.append(it)
    doc = {
        "format": "tao-vl-reason-v1.0",
        "metadata": {"type": "annotation", "task": "tar_test"},
        "media_root": None,
        "items": items,
    }
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return path


def test_from_tar_reads_a_translated_test_file_without_answers_as_an_unscored_benchmark(tmp_path):
    videos = clip_files(tmp_path)
    gt = tar_file(tmp_path / "translated.json", translated=True, answers=False)
    vi = from_tar(gt, tmp_path / "bench" / "tar-x-vi", videos=videos)
    assert check(vi.root) == [] and vi.references == "withheld" and vi.name == "tar-x-vi"
    items = {it["meta"]["task_type"]: it for it in vi.items("test")}
    assert set(items) == {"bcq", "mcq", "temporal_localization", "scene_description"}
    assert all(it["id"].startswith("tar/test/") and it["answers"] == [] and it["lang"] == "vi" for it in items.values())
    assert items["mcq"]["question"] == MCQ and items["mcq"]["choices"] == {"A": "Xe tải trắng", "B": "Xe máy đỏ"}
    for it in items.values():  # sent as given: the instruction once, no option list twice
        assert vi.prompt(it, "vi") == it["question"] and vi.prompt(it, "en") == it["question_en"]
    assert vi.prompt(items["bcq"], "vi").count("Có hoặc Không") == 1
    en = from_tar(gt, tmp_path / "bench" / "tar-x-en", videos=videos, lang="en")
    assert check(en.root) == [] and {it["lang"] for it in en.items("test")} == {"en"}
    assert en.items("test")[0]["question"].startswith("Does the red car stop at the light?")
    assert cli(["from-tar", "--gt", str(gt), "--out", str(tmp_path / "bench" / "cli"), "--videos", str(videos)]) == 0


def test_from_tar_with_answers_scores_closed_items_and_leaves_vietnamese_open_items_unscored(tmp_path):
    videos = clip_files(tmp_path)
    gt = tar_file(tmp_path / "test.json", translated=False, answers=True)
    qmap = {f"{n:016x}": q for n, q in enumerate([YN, MCQ])}  # two questions translated
    (tmp_path / "q.json").write_text(json.dumps(qmap, ensure_ascii=False), encoding="utf-8")
    bench = from_tar(gt, tmp_path / "bench" / "tar-scored", questions=tmp_path / "q.json", videos=videos)
    items = {it["meta"]["task_type"]: it for it in bench.items("test")}
    assert bench.references == "complete" and check(bench.root) == []
    assert items["bcq"]["answers"] == ["Có"] and items["mcq"]["answers"] == ["B"] and items["bcq"]["question_en"]
    assert items["temporal_localization"]["lang"] == "en"  # untranslated: stays English
    assert items["scene_description"]["answers"] == ["A four-way intersection with traffic lights."]
    assert bench.ask_lang(items["temporal_localization"], "vi") == "en"
    qmap[f"{3:016x}"] = OPEN  # a Vietnamese open question, English reference
    (tmp_path / "q.json").write_text(json.dumps(qmap, ensure_ascii=False), encoding="utf-8")
    bench = from_tar(gt, tmp_path / "bench" / "tar-partial", questions=tmp_path / "q.json", videos=videos)
    assert bench.references == "partial" and check(bench.root) == []
    assert {it["meta"]["task_type"]: it["answers"] for it in bench.items("test")}["scene_description"] == []


def test_doctor_sends_a_clip_the_way_a_run_will(tmp_path):
    bench = video_bench(tmp_path)
    model, srv = serve_sim([bench])
    try:
        clip = str(tmp_path / "videos" / CLIPS[0])
        results = {n: (ok, d) for n, ok, d in doctor(Endpoint(url=sim.url(srv), video_mode="file"), video=clip)}
        sent = srv.bodies[-1]["messages"][-1]["content"][0]
    finally:
        stop(srv)
    assert results["video input (file)"][0] and sent["video_url"]["url"] == Path(clip).resolve().as_uri()


def test_doctor_with_a_clip_checks_a_server_that_reads_no_images(tmp_path, capsys):
    """The README's video recipe starts vLLM for clips only (--limit-mm-per-prompt '{"image": 0, "video": 1}'), then
    runs doctor --video. That server refuses the red image (HTTP 400), and doctor stopped there: NO image input,
    exit 1, the clip never sent. With a clip, a refused image no longer ends the checks: structured outputs and the
    thinking switch are asked without an image, and once the clip is read image input is a warning (??), so the
    recipe exits 0. What a run needs still decides: an ignored constraint, or a clip not read, exits 1. Without a
    clip, nothing changes, on the command line or the page."""
    bench = video_bench(tmp_path)
    model, srv = media_server([bench], refuse_images=True)
    url, clip = sim.url(srv), str(tmp_path / "videos" / CLIPS[0])

    def check(out, name):
        return next(line for line in out.splitlines() if line[4:].startswith(f"{name} "))

    try:
        assert cli(["doctor", "--server", url, "--video", clip]) == 0
        out = capsys.readouterr().out
        image = check(out, "image input")
        assert image.startswith("?? ") and "reads no images" in image and "clips only" in image
        for name in ("models", "structured outputs (structured)", "thinking switch", "video input (file)"):
            assert check(out, name).startswith("ok "), name
        assert "'Trắng'" in check(out, "thinking switch")  # the text question, answered freely: milk is white
        asked = srv.bodies[1:]  # after the refused image: three constraint styles, the thinking switch, the clip
        assert len(asked) == 5 and not any(p["type"] == "image_url" for body in asked for p in parts(body))
        assert asked[0]["structured_outputs"] == {"choice": ["Xanh", "Tím"]}
        assert [p["type"] for p in parts(asked[-1])] == ["video_url", "text"]

        model.answer = lambda body: "Trắng"  # ignores every constraint: the style a run would use is not applied
        assert cli(["doctor", "--server", url, "--video", clip]) == 1
        assert "--so-style structured is not applied" in capsys.readouterr().err

        assert cli(["doctor", "--server", url, "--video", str(tmp_path / "videos" / "nope.mp4")]) == 1
        out = capsys.readouterr().out  # no clip read either: the refused image stays a failed check
        assert check(out, "image input").startswith("NO ") and check(out, "video input (file)").startswith("NO ")

        assert cli(["doctor", "--server", url]) == 1  # without a clip: the image check fails and ends it, as before
        out = capsys.readouterr().out
        assert check(out, "image input").startswith("NO ") and "structured" not in out and "video" not in out
        page = web.App(tmp_path / "runs", []).post_doctor({}, {"server": url})["checks"]  # the page sends no clip
        assert [(c["name"], c["ok"], c["doubt"]) for c in page] == [
            ("models", True, False),
            ("image input", False, False),
        ]
    finally:
        stop(srv)


# --- media this machine does not have -----------------------------------------------------------------------


def media_gone(base: Path, kind: str):
    """A benchmark whose first 8 items' clip (two clips, 4 items each) or image (one each) is gone from disk;
    the benchmark, the paths gone and each item's path."""
    if kind == "video":
        bench, gone = video_bench(base), list(CLIPS[:2])
    else:
        bench = next(b for b in build_demo_benches(base) if b.name == "demo-exam")
        gone = [it["image"] for it in bench.items()[:8]]
    for rel in gone:
        bench.media_path(rel).unlink()
    return bench, gone, {it["id"]: it.get("video") or it.get("image") for it in bench.items()}


def sent_with(bodies, bench, rels) -> int:
    """How many requests named one of these files by its file:// URL."""
    uris = {bench.media_path(rel).as_uri() for rel in rels}
    return sum(
        any(str((p.get("image_url") or p.get("video_url") or {}).get("url")) in uris for p in parts(body))
        for body in bodies
    )


@pytest.mark.parametrize("kind,mode", [("video", "file"), ("image", "file"), ("image", "base64")])
def test_an_item_whose_media_is_not_on_this_machine_fails_at_once_never_as_an_outage(tmp_path, capsys, kind, mode):
    """The GPU run of 2026-12-10: in file mode the server reads each file:// path itself, and vLLM 0.35 answers
    HTTP 500 for a clip that is not there. vieval took that for a server in trouble: it retried each such item and
    counted it toward --max-consecutive-failures, so 20 in a row would have stopped a healthy run. Now the run says,
    before it sends anything, how many items name media this machine does not have; such an item that the server
    fails is recorded at once as "media not found on this machine", without retries and without a step toward that
    stop, and it still counts toward --max-errors. In base64 mode it cannot be sent at all, and says so alike."""
    bench, gone, rel_of = media_gone(tmp_path, kind)
    model, srv = media_server([bench])
    said: list[str] = []
    try:
        res = run_benchmarks(
            [bench],
            Endpoint(url=sim.url(srv), backoff=0.01, **{f"{kind}_mode": mode}),
            tmp_path / "run",
            lang="vi",
            workers=1,
            max_consecutive_failures=5,
            progress=said.append,
        )
        asked = list(srv.bodies)
        argv = ["run", "--server", sim.url(srv), "--bench", str(bench.root), f"--{kind}-mode", mode]
        argv += ["--workers", "1", "--retries", "0", "--max-consecutive-failures", "5"]
        assert cli([*argv, "--out", str(tmp_path / "cli-7"), "--max-errors", "7"]) == 3
        assert cli([*argv, "--out", str(tmp_path / "cli-8"), "--max-errors", "8"]) == 0
    finally:
        stop(srv)
    assert (res.status, res.broke_off, res.answered, res.errors, res.missing) == ("incomplete", False, 4, 8, 0)
    warnings = [line for line in said if line.startswith("warning:")]
    assert len(warnings) == 1 and "8 items" in warnings[0] and gone[0] in warnings[0]
    assert "warning: 8 items" in capsys.readouterr().out  # the command line prints it too
    assert sent_with(asked, bench, gone) == (8 if mode == "file" else 0)  # once each in file mode; none in base64
    records = [json.loads(x) for x in (tmp_path / "run" / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    failed = [r for r in records if r["error"]]
    assert len(failed) == 8 and {r["error_kind"] for r in failed} == {"media"}
    for r in failed:
        assert r["error"].startswith(f"media not found on this machine: {rel_of[r['id']]}"), r["error"]
        assert ("the server answered HTTP 500" if mode == "file" else "not sent") in r["error"]


def test_media_sent_over_http_are_not_looked_for_on_this_machine(tmp_path):
    """With --media-base-url another server holds the media: a file missing here says nothing about them, so the
    run warns of nothing and asks every item as before."""
    bench, gone, _ = media_gone(tmp_path, "image")
    model, srv = media_server([bench])
    said: list[str] = []
    try:
        ep = Endpoint(url=sim.url(srv), image_mode="http", media_base_url="http://127.0.0.1:9/media")
        res = run_benchmarks([bench], ep, tmp_path / "run", lang="vi", progress=said.append)
    finally:
        stop(srv)
    assert not [line for line in said if line.startswith("warning:")]
    assert (res.status, res.answered, res.errors, len(srv.bodies)) == ("complete", 12, 0, 12)


def test_a_job_from_the_page_treats_media_missing_here_as_a_run_does(tmp_path, monkeypatch):
    """The page's New run calls the same runner (clips in file mode): the job's log carries the warning, each item
    whose clip is missing here fails at once, and the run ends incomplete. The page never quotes a server's answer."""
    bench, gone, _ = media_gone(tmp_path / "bench", "video")
    model, srv = media_server([bench])
    monkeypatch.setattr("vieval.run.backoff", lambda *a, **k: 0.01)  # the page's retries wait a second or more
    app = web.App(tmp_path / "runs", [tmp_path / "bench"])
    key = next(k for k, ref in app.registry().items() if ref.bench.name == "clips")
    form = {"server": sim.url(srv), "model": sim.MODEL_ID, "benchmarks": [key], "name": "gone"}
    try:
        status, data = app.post_runs({}, form)
        job = app.jobs[data["job"]["id"]]
        deadline = time.time() + 60
        while job.active and time.time() < deadline:
            time.sleep(0.05)
        asked = list(srv.bodies)
    finally:
        stop(srv)
    view = app.job_view(job)
    assert (status, job.status, view["answered"], view["errors"]) == (202, "done", 4, 8)
    assert sum(line.startswith("warning: 8 items") for line in view["log"]) == 1
    assert sent_with(asked, bench, gone) == 8  # one request each: no retries
    run = tmp_path / "runs" / "gone"
    records = [json.loads(x) for x in (run / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    failed = [r for r in records if r["error"]]
    assert len(failed) == 8 and {r["error_kind"] for r in failed} == {"media"}
    assert all("HTTP 500" in r["error"] and "simulated failure" not in r["error"] for r in failed)
    assert json.loads((run / "run.json").read_text(encoding="utf-8"))["status"] == "incomplete"


# --- the web app ----------------------------------------------------------------------------------------


def call(port, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    hdrs = dict(headers or {})
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    conn.request(method, path, body=data, headers=hdrs)
    r = conn.getresponse()
    payload = r.read()
    conn.close()
    is_json = (r.getheader("Content-Type") or "").startswith("application/json")
    return r.status, (json.loads(payload) if is_json else payload), r


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    """Two runs of the simulated model on a withheld video set, and the web app over them."""
    base = tmp_path_factory.mktemp("vid")
    bench = video_bench(base / "bench")
    for name, seed in (("vid-a", 1), ("vid-b", 2)):
        model = sim.SimModel([bench], seed=seed)
        srv = sim.start(model)
        try:
            run_benchmarks(
                [bench], Endpoint(url=sim.url(srv), model=f"sim-{name}"), base / "runs" / name, lang="vi", **QUIET
            )
        finally:
            stop(srv)
        score_run(base / "runs" / name)
    app = web.make_server(base / "runs", [base / "bench"], port=0)
    threading.Thread(target=app.serve_forever, daemon=True).start()
    yield {"base": base, "port": app.server_address[1]}
    app.shutdown()
    app.server_close()


def items(site, run="vid-a", **q):
    status, data, _ = call(site["port"], "GET", f"/api/runs/{run}/items?" + urlencode(q))
    assert status == 200, data
    return data


def test_clips_are_served_with_byte_ranges(site):
    port = site["port"]
    row = next(
        i for i in items(site, size=50)["items"] if i["video"].endswith("c%3D1.mp4") or "c=1" in unquote(i["video"])
    )
    url = row["video"]
    assert row["video_missing"] is False and not row["images"]
    status, body, r = call(port, "GET", url)
    assert status == 200 and body == CLIP and r.getheader("Content-Type") == "video/mp4"
    assert r.getheader("Accept-Ranges") == "bytes" and r.getheader("Content-Length") == str(len(CLIP))
    size = len(CLIP)
    for rng, start, end in (
        ("bytes=0-99", 0, 99),
        ("bytes=100-", 100, size - 1),
        ("bytes=-64", size - 64, size - 1),
        (f"bytes=4000-{size + 500}", 4000, size - 1),
    ):
        status, body, r = call(port, "GET", url, headers={"Range": rng})
        assert status == 206 and body == CLIP[start : end + 1], rng
        assert r.getheader("Content-Range") == f"bytes {start}-{end}/{size}" and r.getheader("Content-Length") == str(
            end - start + 1
        )
    status, body, r = call(port, "GET", url, headers={"Range": f"bytes={size}-"})
    assert status == 416 and r.getheader("Content-Range") == f"bytes */{size}" and body == b""
    status, body, _ = call(port, "GET", url, headers={"Range": "bytes=0-1,5-6"})  # several ranges: the whole clip
    assert status == 200 and body == CLIP


def test_a_clip_missing_from_disk_is_flagged_not_served_until_it_is_back(site):
    clip = site["base"] / "bench" / "videos" / CLIPS[1]
    data = clip.read_bytes()

    def rows():
        return [i for i in items(site, size=50)["items"] if unquote(i["video"]).endswith(CLIPS[1])]

    assert rows() and not any(i["video_missing"] for i in rows())
    clip.unlink()
    try:
        gone = rows()
        assert all(i["video_missing"] for i in gone) and call(site["port"], "GET", gone[0]["video"])[0] == 404
        detail = call(site["port"], "GET", f"/api/runs/vid-a/item?bench=clips&id={gone[0]['id']}")[1]
        assert detail["video_missing"] and detail["video_path"] == CLIPS[1]
    finally:
        clip.write_bytes(data)
    assert not any(i["video_missing"] for i in rows())  # copied back: no restart needed


def test_an_unscored_benchmark_on_every_page(site):
    port = site["port"]
    lb = call(port, "GET", "/api/leaderboard")[1]
    cell = {r["name"]: r for r in lb["runs"]}["vid-a"]["benchmarks"]["clips"]
    assert cell["unscored"] is True and cell["fair"] is None and cell["measures"]["answered"] == 12
    run = call(port, "GET", "/api/runs/vid-a")[1]
    b = run["benchmarks"][0]
    assert b["references"] == "withheld" and b["scored_items"] == 0 and b["format"]["closed_answered"] == 9
    data = items(site, size=50)
    assert data["counts"]["unscored"] == 12 and data["counts"]["right"] == data["counts"]["wrong"] == 0
    first = data["items"][0]
    assert first["scored"] is False and first["fair"] is None and first["why"].startswith("no reference")
    detail = call(port, "GET", f"/api/runs/vid-a/item?bench=clips&id={first['id']}")[1]
    assert (
        detail["scored"] is False and detail["prompt"] == detail["question"] and detail["video"].startswith("/media/")
    )
    queue = call(port, "GET", "/api/runs/vid-a/review")[1]["queue"]
    assert len(queue) == 12 and all(q["scored"] is False for q in queue)
    for q, verdict in zip(queue[:3], ("dung", "dung", "sai"), strict=True):
        status, res, _ = call(
            port, "POST", "/api/runs/vid-a/review", {"benchmark": q["benchmark"], "id": q["id"], "verdict": verdict}
        )
        assert status == 200
    tally = res["tally"]
    assert (tally["unscored_judged"], tally["unscored_right"], tally["judged"]) == (3, 2, 0)
    assert tally["reader_right"] == pytest.approx(2 / 3) and tally["agreement"] is None
    cmp = call(port, "GET", "/api/compare?a=vid-a&b=vid-b")[1]
    assert cmp["rows"] == [] and cmp["flips"] == []
    assert cmp["unscored"][0]["benchmark"] == "clips" and cmp["unscored"][0]["a"]["answered"] == 12
    card = call(port, "GET", "/api/card?a=vid-a&b=vid-b")[1]["markdown"]
    assert "references withheld" in card
