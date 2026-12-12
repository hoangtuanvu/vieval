import csv
import json
import tarfile
from pathlib import Path

import pytest

from vieval import sim
from vieval.bundle import pack, unpack, verify
from vieval.census import census
from vieval.cli import main as cli
from vieval.data import check, write_benchmark
from vieval.demo import build_demo_benches
from vieval.demo import main as demo_main
from vieval.report import compare, load_run, progress_card, render, review_sheet
from vieval.run import Endpoint, RunStopped, build_request, doctor, run_benchmarks, solid_png
from vieval.score import iou, score_run

QUIET = dict(progress=lambda *_: None)


@pytest.fixture
def benches(tmp_path):
    return build_demo_benches(tmp_path / "bench")


def serve(benches, profile=None, seed=1):
    model = sim.SimModel(benches, profile=profile or sim.Profile(), seed=seed)
    return model, sim.start(model)


def stop(srv):
    srv.shutdown()
    srv.server_close()


def test_demo_benches_are_valid_and_every_request_is_recognised(benches, tmp_path):
    for b in benches:
        assert check(b.root) == []
    model, srv = serve(benches)
    try:
        run_benchmarks(benches, Endpoint(url=sim.url(srv)), tmp_path / "run", lang="vi", **QUIET)
    finally:
        stop(srv)
    assert model.misses == 0
    m = score_run(tmp_path / "run")
    assert [b["answered"] for b in m["benchmarks"]] == [24, 12, 12]
    assert all(b["errors"] == 0 for b in m["benchmarks"])


def test_requests_carry_the_image_the_prompt_and_the_right_constraint(benches):
    scene, exam, camera = benches
    ep = Endpoint(url="http://x/v1")
    body = build_request(exam, exam.items()[0], ep, "m", "vi")
    parts = body["messages"][-1]["content"]
    assert parts[0]["type"] == "image_url" and parts[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert "Hãy trả lời bằng chữ cái" in parts[-1]["text"] and "A. Biển nguy hiểm" in parts[-1]["text"]
    assert body["structured_outputs"] == {"choice": ["A", "B", "C", "D"]}
    yn = next(it for it in camera.items() if it["task"] == "yes_no")
    assert build_request(camera, yn, ep, "m", "vi")["structured_outputs"] == {"choice": ["Có", "Không"]}
    assert build_request(camera, yn, ep, "m", "en")["structured_outputs"] == {"choice": ["Yes", "No"]}
    old = Endpoint(url="http://x/v1", so_style="guided", thinking=False)
    body = build_request(camera, yn, old, "m", "vi")
    assert body["guided_choice"] == ["Có", "Không"] and body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "structured_outputs" not in build_request(scene, scene.items()[0], ep, "m")


def test_a_stopped_run_resumes_without_asking_twice(benches, tmp_path):
    model, srv = serve(benches)
    try:
        ep = Endpoint(url=sim.url(srv))
        run_benchmarks(benches[:1], ep, tmp_path / "run", lang="vi", limit=10, **QUIET)
        first = len(srv.bodies)
        run_benchmarks(benches[:1], ep, tmp_path / "run", lang="vi", limit=10, **QUIET)
        assert len(srv.bodies) == first == 10
    finally:
        stop(srv)


def test_a_run_folder_refuses_another_model(benches, tmp_path):
    model, srv = serve(benches)
    try:
        run_benchmarks(benches[:1], Endpoint(url=sim.url(srv)), tmp_path / "run", lang="vi", limit=2, **QUIET)
        with pytest.raises(RunStopped):
            run_benchmarks(
                benches[:1], Endpoint(url=sim.url(srv), model="other"), tmp_path / "run", lang="vi", limit=2, **QUIET
            )
    finally:
        stop(srv)


def test_a_server_that_ignores_structured_outputs_stops_the_run(benches, tmp_path, monkeypatch):
    model, srv = serve(benches)
    monkeypatch.setattr(model, "answer", lambda body: "Tôi nghĩ là có")
    try:
        with pytest.raises(RunStopped, match="structured outputs were not applied"):
            run_benchmarks([benches[1]], Endpoint(url=sim.url(srv)), tmp_path / "run", lang="vi", workers=1, **QUIET)
    finally:
        stop(srv)


def test_the_ladder_recovers_spelling_and_the_report_flags_leaks(tmp_path):
    root = tmp_path / "bench" / "spell"
    (root / "media").mkdir(parents=True)
    (root / "media" / "a.png").write_bytes(solid_png())
    refs = ["Hòa Bình", "Thủy sản", "kỹ thuật", "công ty", "khỏe mạnh"]
    items = [
        {
            "id": f"spell/test/{i:03d}",
            "task": "short",
            "question": f"Câu {i}?",
            "image": "media/a.png",
            "answers": [refs[i % 5]],
        }
        for i in range(200)
    ]
    bench = write_benchmark(root, {"name": "spell", "metrics": ["exact", "f1"], "primary": "exact"}, {"test": items})
    profile = sim.Profile(verbose=0, tone=0.3, nfd=0.1, iy=0.3, diacritics=0.1, english=0, han=0.1, wrong=0)
    model, srv = serve([bench], profile)
    try:
        run_benchmarks([bench], Endpoint(url=sim.url(srv)), tmp_path / "run", lang="vi", **QUIET)
    finally:
        stop(srv)
    m = score_run(tmp_path / "run")["benchmarks"][0]
    lad = m["ladders"]["exact"]
    assert lad["tone"] > lad["basic"] and lad["iy"] > lad["tone"] and lad["nfc"] > lad["raw"]
    assert m["primary"]["fair"] > m["primary"]["official"]
    assert m["diacritic_only_errors"]["count"] > 0
    assert m["language"]["any_leak"] > 0
    text = render([load_run(tmp_path / "run")], "md")
    assert "Where the points go" in text and "Language fidelity" in text


def test_compare_report_review_and_card_on_the_demo(tmp_path):
    assert demo_main(tmp_path / "demo", progress=lambda *_: None) == 0
    a, b = load_run(tmp_path / "demo/runs/round-0"), load_run(tmp_path / "demo/runs/round-1")
    rows = compare(a, b)
    assert {r["benchmark"] for r in rows} == {"demo-scene-text", "demo-exam", "demo-camera"}
    assert all(r["items"] in (24, 12) for r in rows)
    html = render([a, b], "html")
    assert html.startswith("<!doctype html>") and "Run against run" in html
    card = progress_card([a, b])
    assert "| Benchmark | Fair | Official | Change | Verdict |" in card
    n = review_sheet(b, tmp_path / "review.csv", n=5)
    with open(tmp_path / "review.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert n == len(rows) == 15 and {"verdict", "why", "reference", "answer"} <= set(rows[0])


def test_census_counts_words_spelled_both_ways_and_the_ceiling_they_cost(tmp_path):
    import unicodedata

    root = tmp_path / "c"
    items = [
        {"id": "c/1", "task": "short", "question": "Tỉnh nào?", "answers": ["Hòa Bình"]},
        {"id": "c/2", "task": "short", "question": "Tỉnh nào?", "answers": ["Hoà Bình"]},
        {"id": "c/3", "task": "short", "question": "Tỉnh nào?", "answers": ["Hòa Bình"]},
        {"id": "c/4", "task": "short", "question": "Ngành nào ở Thủy Nguyên?", "answers": ["thuỷ sản"]},
        {"id": "c/5", "task": "short", "question": "Môn gì?", "answers": ["kỹ thuật", "kĩ thuật"]},
        {"id": "c/6", "task": "short", "question": "Môn gì?", "answers": ["kĩ thuật"]},
        {"id": "c/7", "task": "short", "question": "Đi đâu?", "answers": ["đi chợ"]},
        {"id": "c/8", "task": "short", "question": "Ở đâu?", "answers": [unicodedata.normalize("NFD", "Hà Nội")]},
    ]
    bench = write_benchmark(root, {"name": "c"}, {"test": items})
    c = census(bench)
    assert c["tone"]["words_with_both_spellings"] == 1  # hòa/hoà; thuỷ appears one way only
    assert c["tone"]["items_lost"] == 1  # c/2 uses the minority spelling
    assert c["iy"]["words_with_both_spellings"] == 1 and c["iy"]["items_lost"] == 0  # c/5 accepts both
    assert c["ceiling_loss"]["tone"] == pytest.approx(1 / 8)
    assert c["non_nfc_items"] == 1 and c["ceiling_loss"]["nfc"] == pytest.approx(1 / 8)
    assert c["question_answer_clash"] == 1  # Thủy in the question, thuỷ in the answer


def test_check_reports_what_would_spoil_a_run(tmp_path):
    root = tmp_path / "bad"
    items = [
        {
            "id": "x",
            "task": "choice",
            "question": "?",
            "choices": {"A": "a"},
            "answers": ["B"],
            "image": "media/no.png",
        },
        {"id": "x", "task": "guess", "question": "", "answers": []},
    ]
    write_benchmark(root, {"name": "bad"}, {"test": items})
    problems = "\n".join(check(root))
    for needle in (
        "not one of the choice letters",
        "missing media",
        "duplicate id",
        "task 'guess'",
        "empty question",
        "no reference answer",
    ):
        assert needle in problems


def test_a_bundle_round_trips_and_refuses_a_changed_file(benches, tmp_path):
    out = tmp_path / "bundle.tar.gz"
    manifest = pack([b.root for b in benches], out)
    assert any(k.startswith("vieval/") for k in manifest["files"])
    assert any(k.startswith("bench/demo-exam/") for k in manifest["files"])
    assert verify(out) == []
    assert unpack(out, tmp_path / "offline") == []
    assert verify(tmp_path / "offline") == []
    assert check(tmp_path / "offline" / "bench" / "demo-exam") == []
    (tmp_path / "offline" / "bench" / "demo-exam" / "test.jsonl").write_text("{}\n", encoding="utf-8")
    assert verify(tmp_path / "offline") == ["changed: bench/demo-exam/test.jsonl"]
    evil = tmp_path / "evil.tar.gz"
    with tarfile.open(evil, "w:gz") as tar:
        tar.add(out, arcname="../escape")
    assert unpack(evil, tmp_path / "x") and not (tmp_path / "escape").exists()


def test_doctor_reports_what_the_endpoint_supports(benches):
    model, srv = serve(benches)
    try:
        results = {name: ok for name, ok, _ in doctor(Endpoint(url=sim.url(srv)))}
    finally:
        stop(srv)
    assert results["models"] and results["image input"] is True and results["thinking switch"]
    assert results["structured outputs (structured)"] and results["structured outputs (guided)"]
    assert results["structured outputs (trtedge)"]


def test_doctor_sees_a_server_that_ignores_the_constraint(benches, monkeypatch):
    model, srv = serve(benches)
    monkeypatch.setattr(model, "answer", lambda body: "Đỏ")  # answers freely, whatever it is asked
    try:
        results = {name: ok for name, ok, _ in doctor(Endpoint(url=sim.url(srv)))}
    finally:
        stop(srv)
    assert not results["structured outputs (structured)"] and not results["structured outputs (trtedge)"]


def test_temporal_iou():
    assert iou('{"start": "00:02.0", "end": "00:04.0"}', '{"start": "00:03.0", "end": "00:05.0"}') == pytest.approx(
        1 / 3
    )
    assert iou("từ 00:02.0 đến 00:04.0", '{"start": "00:02.0", "end": "00:04.0"}') == 1
    assert iou("không rõ", '{"start": "00:02.0", "end": "00:04.0"}') is None


def test_cli_new_check_power_and_demo(tmp_path, capsys):
    assert cli(["new", str(tmp_path / "mine")]) == 0
    card = json.loads((tmp_path / "mine" / "benchmark.json").read_text(encoding="utf-8"))
    assert card["name"] == "mine" and card["splits"]["test"]["items"] == 4
    assert cli(["check", str(tmp_path / "mine")]) == 1  # the example media aren't there yet
    assert "missing media" in capsys.readouterr().out
    assert cli(["power", "--n", "500", "--n", "2000"]) == 0
    assert "detectable" in capsys.readouterr().out
    assert cli(["demo", "--out", str(tmp_path / "demo")]) == 0
    assert (tmp_path / "demo" / "report.html").exists()


def test_a_tar_dev_set_becomes_one_benchmark_among_the_others(tmp_path):
    from vieval.bench.tar import from_tar

    videos = tmp_path / "videos" / "TAD-benchmark"
    videos.mkdir(parents=True)
    (videos / "a.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
    gt = {
        "format": "tao-vl-reason-v1.0",
        "items": [
            {
                "item_index": "i1",
                "task_type": "bcq",
                "video_id": "TAD-benchmark/a.mp4",
                "question": "Is there a collision?",
                "answer": "Yes.",
            },
            {
                "item_index": "i2",
                "task_type": "mcq",
                "video_id": "TAD-benchmark/a.mp4",
                "question": "Which vehicle?\nA) A car\nB) A truck",
                "answer": "B) A truck",
            },
            {
                "item_index": "i3",
                "task_type": "temporal_localization",
                "video_id": "TAD-benchmark/a.mp4",
                "question": "When?",
                "answer": '{"start": "00:01.50", "end": "00:03.00"}',
            },
            {
                "item_index": "i4",
                "task_type": "open_qa",
                "video_id": "TAD-benchmark/a.mp4",
                "question": "What happened?",
                "answer": "A truck hit a car.",
            },
        ],
    }
    (tmp_path / "gt.json").write_text(json.dumps(gt), encoding="utf-8")
    (tmp_path / "q.json").write_text(
        json.dumps({"i1": "Có va chạm không?", "i2": "Xe nào?\nA) Xe con\nB) Xe tải"}), encoding="utf-8"
    )
    (tmp_path / "r.json").write_text(json.dumps({"i4": "Một xe tải tông vào xe con."}), encoding="utf-8")
    bench = from_tar(
        tmp_path / "gt.json",
        tmp_path / "bench" / "tar-dev",
        questions=tmp_path / "q.json",
        references=tmp_path / "r.json",
        videos=tmp_path / "videos",
    )
    assert check(bench.root) == []
    items = {it["id"]: it for it in bench.items("dev")}
    assert items["tar/dev/i1"]["task"] == "yes_no" and items["tar/dev/i1"]["answers"] == ["Có"]
    assert (
        items["tar/dev/i2"]["choices"] == {"A": "Xe con", "B": "Xe tải"}
        and items["tar/dev/i2"]["question"] == "Xe nào?"
    )
    assert items["tar/dev/i4"]["answers"] == ["Một xe tải tông vào xe con."]
    body = build_request(bench, items["tar/dev/i3"], Endpoint(url="http://x/v1", video_mode="file"), "m", "vi")
    assert body["messages"][-1]["content"][0]["video_url"]["url"].endswith("TAD-benchmark/a.mp4")
    assert body["response_format"]["json_schema"]["schema"]["required"] == ["start", "end"]


def test_report_breaks_scores_down_by_a_meta_field(tmp_path, capsys):
    root = tmp_path / "bench" / "cam"
    (root / "media").mkdir(parents=True)
    (root / "media" / "a.png").write_bytes(solid_png())
    items = [
        {
            "id": f"cam/{i}",
            "task": "yes_no",
            "question": f"Có sự cố {i} không?",
            "image": "media/a.png",
            "answers": ["Có"],
            "meta": {"event": ["fight", "sidewalk"][i % 2]},
        }
        for i in range(20)
    ]
    bench = write_benchmark(root, {"name": "cam"}, {"test": items})
    model, srv = serve([bench])
    try:
        run_benchmarks([bench], Endpoint(url=sim.url(srv)), tmp_path / "run", lang="vi", **QUIET)
    finally:
        stop(srv)
    score_run(tmp_path / "run")
    text = render([load_run(tmp_path / "run")], "md", slice_by="event")
    assert "## By event" in text and "| cam | fight | 10 |" in text and "| cam | sidewalk | 10 |" in text
    # A field no item has is said so, in the report and on stderr, with the fields the items do have.
    text = render([load_run(tmp_path / "run")], "md", slice_by="camera")
    assert "## By camera" in text and "No item of these runs has a meta field 'camera'" in text and "event" in text
    assert cli(["report", str(tmp_path / "run"), "--by", "camera"]) == 0
    err = capsys.readouterr().err
    assert "no item" in err and "'camera'" in err and "event" in err


class _FakeImage:
    def __init__(self, decode=True):
        self.decode = decode


class _FakeDS(list):
    """Just enough of datasets.Dataset for prepare_hf: features, filter, select, cast_column."""

    def __init__(self, rows):
        super().__init__(rows)
        self.features = {k: None for k in rows[0]} if rows else {}

    def filter(self, fn):
        return _FakeDS([r for r in self if fn(r)])

    def select(self, idx):
        return _FakeDS([self[i] for i in idx])

    def cast_column(self, col, feature):
        return self

    def remove_columns(self, cols):
        return _FakeDS([{k: v for k, v in r.items() if k not in cols} for r in self])


def test_prepare_hf_maps_fields_keeps_original_bytes_and_shares_images(tmp_path, monkeypatch):
    import sys
    import types

    from vieval.bench import prepare_hf

    png = solid_png()
    rows = [
        {
            "qid": 1,
            "img": {"bytes": png, "path": None},
            "image_id": "im1",
            "q": "Biển ghi gì?",
            "ans": ["Cấm đỗ"],
            "lang": "vi",
        },
        {"qid": 2, "img": {"bytes": png, "path": None}, "image_id": "im1", "q": "Màu gì?", "ans": "đỏ", "lang": "vi"},
        {"qid": 3, "img": {"bytes": png, "path": None}, "image_id": "im2", "q": "What?", "ans": "red", "lang": "en"},
        {"qid": 4, "img": {"bytes": png, "path": None}, "image_id": "im3", "q": "", "ans": "x", "lang": "vi"},
    ]
    fake = types.ModuleType("datasets")
    fake.load_dataset = lambda *a, **k: _FakeDS(rows)
    fake.Image = _FakeImage
    monkeypatch.setitem(sys.modules, "datasets", fake)
    spec = {
        "name": "fake",
        "hf_id": "org/fake",
        "split": "test",
        "id": "qid",
        "image": "img",
        "image_key": "image_id",
        "question": "q",
        "answers": "ans",
        "filter": ("lang", "vi"),
        "metrics": ["exact", "f1"],
        "primary": "exact",
        "licence": "CC-BY-4.0",
        "source": "https://example.org/fake",
    }
    bench = prepare_hf(tmp_path / "fake", spec)
    items = bench.items()
    assert [it["id"] for it in items] == ["fake/test/1", "fake/test/2"]  # English row filtered, empty question dropped
    assert items[0]["answers"] == ["Cấm đỗ"] and items[1]["answers"] == ["đỏ"]
    assert items[0]["image"] == items[1]["image"] == "media/im1.png"  # one file per source image
    assert (bench.root / "media" / "im1.png").read_bytes() == png  # the original bytes
    assert check(bench.root) == []
    assert bench.card["prepared_from"] == {
        "hf_id": "org/fake",
        "config": None,
        "split": "test",
        "limit": None,
        "media": True,
    }
    text_only = prepare_hf(tmp_path / "fake-text", spec, media=False)
    assert all(it["image"] is None for it in text_only.items())
    with pytest.raises(RunStopped, match="text-only"):
        run_benchmarks([text_only], Endpoint(url="http://127.0.0.1:9/v1", model="m"), tmp_path / "r", **QUIET)


def test_a_run_folder_grows_benchmark_by_benchmark(benches, tmp_path):
    model, srv = serve(benches)
    try:
        ep = Endpoint(url=sim.url(srv))
        run_benchmarks([benches[0]], ep, tmp_path / "run", lang="vi", limit=5, **QUIET)
        run_benchmarks([benches[1]], ep, tmp_path / "run", lang="vi", limit=5, **QUIET)
    finally:
        stop(srv)
    m = score_run(tmp_path / "run")
    assert [b["benchmark"] for b in m["benchmarks"]] == ["demo-scene-text", "demo-exam"]


def test_temporal_iou_reads_hours():
    assert iou("00:01:10 - 00:01:20", "00:01:10 - 00:01:50") == pytest.approx(0.25)


def test_a_symlinked_file_is_packed_as_its_content(tmp_path):
    bench = tmp_path / "bd"
    bench.mkdir()
    (bench / "benchmark.json").write_text('{"name": "bd"}', encoding="utf-8")
    (tmp_path / "real.txt").write_text("dữ liệu", encoding="utf-8")
    (bench / "l.txt").symlink_to(tmp_path / "real.txt")
    out = tmp_path / "b.tar.gz"
    pack([bench], out, include_code=False)
    assert verify(out) == []
    assert unpack(out, tmp_path / "x") == []
    assert (tmp_path / "x" / "bench" / "bd" / "l.txt").read_text(encoding="utf-8") == "dữ liệu"


def test_cut_answers_do_not_stop_a_run(benches, tmp_path, monkeypatch):
    model, srv = serve(benches)
    monkeypatch.setattr(model, "answer", lambda body: "")  # a thinking model that ran out of tokens
    try:
        run_benchmarks([benches[1]], Endpoint(url=sim.url(srv)), tmp_path / "run", lang="vi", workers=1, **QUIET)
    finally:
        stop(srv)
    m = score_run(tmp_path / "run")["benchmarks"][0]
    assert m["format"]["unparsed"] == 12


def test_no_change_reads_no_evidence_of_a_change_in_the_cli_and_the_card(tmp_path, capsys):
    """The README's words for a change the paired test cannot tell from noise; "same" is only the
    machine value (metrics, the web API), never what a reader sees."""
    assert demo_main(tmp_path / "demo", **QUIET) == 0
    run = tmp_path / "demo" / "runs" / "round-1"
    assert cli(["compare", str(run), str(run)]) == 0
    out = capsys.readouterr().out
    assert out.count("no evidence of a change") == 3 and " same " not in out
    a = load_run(run)
    card = progress_card([a, a])
    assert card.count("| no evidence of a change |") == 3 and "| same |" not in card
    assert {c["verdict"] for c in compare(a, a)} == {"same"}  # the value the web page translates


def test_pack_refuses_a_bench_that_is_missing_a_file_or_holds_no_benchmark(tmp_path, capsys):
    """`pack --bench` that names nothing packable exits 2 and writes nothing: it used to exit 0 with a
    bundle holding no benchmark."""
    out = tmp_path / "b.tar.gz"
    a_file = tmp_path / "file.txt"
    a_file.write_text("x", encoding="utf-8")
    empty = tmp_path / "empty"
    empty.mkdir()
    for bad, why in ((tmp_path / "nope", "no such folder"), (a_file, "a file"), (empty, "no benchmark.json")):
        assert cli(["pack", "--bench", str(bad), "--out", str(out)]) == 2
        err = capsys.readouterr().err
        assert why in err and str(bad) in err and len(err.strip().splitlines()) == 1
        assert not out.exists()


def test_pack_takes_each_benchmark_in_a_folder_of_them(tmp_path, capsys):
    """A folder of benchmark folders packs each one under bench/<name>/, never bench/bench/...; two folders
    with one name are refused."""
    build_demo_benches(tmp_path / "bench")
    out = tmp_path / "b.tar.gz"
    assert cli(["pack", "--no-code", "--bench", str(tmp_path / "bench"), "--out", str(out)]) == 0
    assert "demo-camera, demo-exam, demo-scene-text" in capsys.readouterr().out
    with tarfile.open(out) as tar:
        names = tar.getnames()
    assert {n.split("/")[1] for n in names if n.startswith("bench/")} == {"demo-camera", "demo-exam", "demo-scene-text"}
    assert not any(n.startswith("bench/bench/") for n in names) and verify(out) == []
    twin = tmp_path / "other" / "demo-exam"
    build_demo_benches(tmp_path / "other")
    assert twin.is_dir()
    assert cli(["pack", "--bench", str(tmp_path / "bench"), "--bench", str(twin), "--out", str(out)]) == 2
    assert "demo-exam" in capsys.readouterr().err


def test_doctor_fails_when_the_style_a_run_would_use_is_ignored(benches, monkeypatch, capsys):
    """doctor exits 1 when the structured-output style `run` would use is not applied (the run would then
    stop with exit 2); another style's failure is information, not a failed check."""
    model, srv = serve(benches)

    def only_structured(body):  # applies vLLM's structured_outputs, ignores guided_* and guided_decoding
        return (body.get("structured_outputs") or {}).get("choice", ["Đỏ"])[0]

    monkeypatch.setattr(model, "answer", only_structured)
    url = sim.url(srv)
    try:
        assert cli(["doctor", "--server", url]) == 0  # run's default style, structured, is applied
        assert cli(["doctor", "--server", url, "--so-style", "guided"]) == 1
        err = capsys.readouterr().err
        assert "--so-style guided" in err and "structured" in err  # what run would hit, and what works
        assert cli(["doctor", "--server", url, "--so-style", "none"]) == 0
        monkeypatch.setattr(model, "answer", lambda body: "Đỏ")  # ignores every constraint
        assert cli(["doctor", "--server", url]) == 1
    finally:
        stop(srv)


def test_doctor_never_says_ok_next_to_a_wrong_answer(benches, monkeypatch, capsys):
    """The image check expects the red square named red: another answer is marked ?? (worth a look before a
    long run), not ok, and is no failed check."""
    model, srv = serve(benches)
    try:
        assert cli(["doctor", "--server", sim.url(srv)]) == 0
        image = next(line for line in capsys.readouterr().out.splitlines() if "image input" in line)
        assert image.startswith("ok ") and "Đỏ" in image
        monkeypatch.setattr(
            model, "answer", lambda body: (body.get("structured_outputs") or {}).get("choice", ["Có"])[0]
        )
        assert cli(["doctor", "--server", sim.url(srv)]) == 0
        image = next(line for line in capsys.readouterr().out.splitlines() if "image input" in line)
        assert image.startswith("?? ") and "'Có'" in image and "expect 'đỏ'" in image
        results = {name: ok for name, ok, _ in doctor(Endpoint(url=sim.url(srv)))}
        assert results["image input"] is None  # answered, not as expected: neither ok nor failed
    finally:
        stop(srv)


def test_the_simulated_model_serves_from_the_command_line_for_an_offline_try(tmp_path, capsys):
    """`python -m vieval.sim --help` says what it does; `--bench` serves a simulated model that `doctor`
    and `run` work against, without a model or a network: the offline way to try a run after an install."""
    import subprocess
    import sys

    done = subprocess.run([sys.executable, "-m", "vieval.sim", "--help"], capture_output=True, text=True)
    assert done.returncode == 0 and "--bench" in done.stdout and "--port" in done.stdout and "vieval run" in done.stdout
    build_demo_benches(tmp_path / "bench")
    proc = subprocess.Popen(
        [sys.executable, "-m", "vieval.sim", "--bench", str(tmp_path / "bench"), "--port", "0"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        line = proc.stdout.readline()
        url = next(w for w in line.split() if w.startswith("http://127.0.0.1:"))
        assert cli(["doctor", "--server", url]) == 0
        out = tmp_path / "runs" / "sim"
        assert cli(["run", "--server", url, "--bench", str(tmp_path / "bench" / "demo-exam"), "--out", str(out)]) == 0
        assert json.loads((out / "run.json").read_text(encoding="utf-8"))["status"] == "complete"
    finally:
        proc.terminate()
        proc.wait(timeout=30)
    bad = subprocess.run(
        [sys.executable, "-m", "vieval.sim", "--bench", str(tmp_path / "nope")], capture_output=True, text=True
    )
    assert bad.returncode == 2 and "nope" in bad.stderr and "Traceback" not in bad.stderr


def test_prepare_reads_a_rows_file_only_inside_the_hugging_face_caches(tmp_path, monkeypatch, capsys):
    """A dataset row whose image has no bytes but a path is read only when that path, symlinks resolved, lies
    inside the caches the download used (datasets' or the hub's). A crafted row naming any other file is
    refused with a clear error: it used to copy that file into the benchmark's media."""
    import sys
    import types

    from vieval import bench as benchmod
    from vieval.bench import UnsafeRow, prepare_hf

    png = solid_png()
    datasets_cache, hub_cache = tmp_path / "hf" / "datasets", tmp_path / "hf" / "hub"
    (datasets_cache / "extracted").mkdir(parents=True)
    (hub_cache / "blobs").mkdir(parents=True)
    inside = datasets_cache / "extracted" / "a.png"
    inside.write_bytes(png)
    (hub_cache / "blobs" / "b.png").write_bytes(png)
    secret = tmp_path / "home" / "secret.txt"
    secret.parent.mkdir()
    secret.write_text("not an image: a private file", encoding="utf-8")
    link = datasets_cache / "extracted" / "link.png"
    link.symlink_to(secret)  # inside the cache by name, outside once resolved
    rows: list = []
    fake = types.ModuleType("datasets")
    fake.load_dataset = lambda *a, **k: _FakeDS(rows)
    fake.Image = _FakeImage
    fake.config = types.SimpleNamespace(HF_DATASETS_CACHE=str(datasets_cache))
    hub = types.ModuleType("huggingface_hub")
    hub.constants = types.SimpleNamespace(HF_HUB_CACHE=str(hub_cache))
    monkeypatch.setitem(sys.modules, "datasets", fake)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    spec = {
        "name": "p",
        "hf_id": "org/p",
        "split": "test",
        "id": "qid",
        "image": "img",
        "question": "q",
        "answers": "ans",
    }

    def row(path):
        return {"qid": 1, "img": {"bytes": None, "path": str(path)}, "q": "Biển ghi gì?", "ans": "Cấm đỗ"}

    for n, good in enumerate((inside, hub_cache / "blobs" / "b.png")):
        rows[:] = [row(good)]
        made = prepare_hf(tmp_path / f"ok{n}", spec)
        assert (made.root / made.items()[0]["image"]).read_bytes() == png
    for bad in (secret, link, tmp_path / "hf" / "elsewhere.png", "../../home/secret.txt"):
        rows[:] = [row(bad)]
        with pytest.raises(UnsafeRow, match="outside the Hugging Face caches"):
            prepare_hf(tmp_path / "bad", spec)
        assert not any((tmp_path / "bad" / "media").glob("*")) if (tmp_path / "bad").exists() else True
    rows[:] = [row(secret)]
    monkeypatch.setitem(benchmod.PREPARERS, "mtvqa-vi", lambda root, **kw: prepare_hf(root, spec))
    assert cli(["prepare", "mtvqa-vi", "--out", str(tmp_path / "cli")]) == 2
    err = capsys.readouterr().err
    assert "outside the Hugging Face caches" in err and str(secret) in err and "Traceback" not in err


def test_compare_warns_when_two_runs_were_not_generated_alike(benches, tmp_path, capsys):
    """A paired change between a constrained run and an unconstrained one (or thinking on and off, other max
    tokens or prompts) may come from the settings, not the model: compare, the report and the card say so."""
    model, srv = serve(benches[1:2])
    url = sim.url(srv)
    try:
        for name, extra in (("a", []), ("b", ["--so-style", "none", "--thinking", "off"]), ("c", [])):
            argv = ["run", "--server", url, "--bench", str(benches[1].root), "--out", str(tmp_path / name), *extra]
            assert cli(argv) == 0
    finally:
        stop(srv)
    capsys.readouterr()
    assert cli(["compare", str(tmp_path / "a"), str(tmp_path / "b")]) == 0
    err = capsys.readouterr().err
    assert "not generated alike" in err and "so-style" in err and "structured in a, none in b" in err
    assert "thinking: not sent in a, off in b" in err
    assert cli(["compare", str(tmp_path / "a"), str(tmp_path / "c")]) == 0
    assert "not generated alike" not in capsys.readouterr().err  # the same settings: no warning
    a, b = load_run(tmp_path / "a"), load_run(tmp_path / "b")
    assert "not generated alike" in render([a, b], "md") and "structured in a, none in b" in render([a, b], "html")
    assert "Not generated alike" in progress_card([a, b])
    assert "Not generated alike" not in progress_card([a, load_run(tmp_path / "c")])
    # an older run.json (no generation block) compares what it recorded
    meta = json.loads((tmp_path / "c" / "run.json").read_text(encoding="utf-8"))
    meta.pop("generation")
    for entry in meta["benchmarks"]:
        entry.pop("max_tokens"), entry.pop("prompt_sha256")
    meta["so_style"] = "guided"
    (tmp_path / "c" / "run.json").write_text(json.dumps(meta), encoding="utf-8")
    assert cli(["compare", str(tmp_path / "a"), str(tmp_path / "c")]) == 0
    assert "structured in a, guided in c" in capsys.readouterr().err


def test_settings_of_odd_types_in_a_run_json_are_compared_not_crashed_on(tmp_path):
    """run.json is read from disk: a system prompt that is a number or a list, a benchmark named by a list,
    are shown as they are, never a 500 on the page or a traceback in compare."""
    from vieval.report import Run, setting_differences

    a = Run(Path("a"), {}, [], {"generation": {"system": 5, "so_style": ["x"] * 50}, "benchmarks": [{"name": ["n"]}]})
    b = Run(Path("b"), {}, [], {"generation": {"system": "s" * 100, "so_style": None}, "benchmarks": [{"name": {}}]})
    diffs = setting_differences(a, b)
    assert any(d.startswith("system prompt:") for d in diffs) and any("--so-style" in d for d in diffs)


def test_the_cache_rule_holds_for_odd_rows_and_odd_caches(tmp_path, monkeypatch):
    """A relative path, the cache folder itself, a NUL, a control character: refused as UnsafeRow, never read
    and never a traceback. A cache root that is empty, / or the home folder (or above it) is no cache at all."""
    import sys
    import types

    from vieval.bench import UnsafeRow, _cached_file, hf_caches

    cache = tmp_path / "hf" / "datasets"
    cache.mkdir(parents=True)
    (cache / "ok.png").write_bytes(b"png")
    roots = lambda: [cache.resolve()]  # noqa: E731
    assert _cached_file(cache / "ok.png", roots).read_bytes() == b"png"
    monkeypatch.chdir(cache)
    for bad in ("ok.png", str(cache), str(cache) + "/x\x00y", str(cache / "nope.png")):
        with pytest.raises(UnsafeRow):
            _cached_file(bad, roots)
    with pytest.raises(UnsafeRow) as e:
        _cached_file("/etc/\x1b[31mhosts", roots)
    assert "\x1b" not in str(e.value)
    for unsafe in ("", "/", str(Path.home()), str(Path.home().parent)):
        fake = types.ModuleType("datasets")
        fake.config = types.SimpleNamespace(HF_DATASETS_CACHE=unsafe)
        monkeypatch.setitem(sys.modules, "datasets", fake)
        monkeypatch.setitem(sys.modules, "huggingface_hub", None)
        assert hf_caches() == [], unsafe


def test_the_simulated_model_answers_this_machine_only_and_bounds_what_it_reads(benches):
    """`python -m vieval.sim` can run for a while now: a request addressed to another host name (a page
    rebinding DNS) is refused, a body without a length or over the cap is not read, and only the tests keep
    the request bodies."""
    import socket

    model, srv = serve(benches)
    port = srv.server_address[1]

    def raw(request: bytes) -> bytes:
        with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
            s.sendall(request)
            return s.recv(4096)

    try:
        assert raw(b"GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n").startswith(
            b"HTTP/1.0 200"
        )
        assert raw(b"GET /v1/models HTTP/1.1\r\nHost: attacker.example\r\nConnection: close\r\n\r\n").startswith(
            b"HTTP/1.0 403"
        )
        assert raw(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").startswith(
            b"HTTP/1.0 411"
        )
        huge = b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 999999999999\r\n\r\n"
        assert raw(huge).startswith(b"HTTP/1.0 413")
    finally:
        stop(srv)
    quiet = sim.SimServer(("127.0.0.1", 0), sim.SimModel(benches), keep_bodies=False)
    assert quiet.bodies is None
    quiet.server_close()
