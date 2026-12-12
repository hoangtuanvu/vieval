"""vieval.gymio: NeMo Gym rows from a benchmark folder, vieval's scoring of a Gym answer, and Gym rollouts
back into a run that `vieval score`, `report`, `compare` and the web page read. Synthetic data only: made-up
questions, one-colour images, made-up clip bytes (nothing here decodes them), answers written here."""

import http.client
import json
import subprocess
import sys
import threading
import unicodedata

import pytest

from vieval import __version__, gymio, web
from vieval.data import CARD, sha256, write_benchmark
from vieval.report import compare, load_run, render
from vieval.run import Endpoint, MediaTooLarge, build_request, solid_png, split_thinking
from vieval.score import score_item, score_run

SPELL_ITEMS = [
    ("short", "Thành phố trên bản đồ là gì?", ["Hà Nội"], None),
    ("short", "Tỉnh nào được ghi trên biển?", ["Hòa Bình"], None),
    ("short", "Ngành học trên tấm bằng là gì?", ["kỹ thuật"], None),
    ("short", "Có bao nhiêu quả táo?", ["11"], None),
    ("short", "Chiếc xe màu gì?", ["màu đỏ"], None),
    ("short", "Tên môn học là gì?", ["xã hội"], None),
    ("yes_no", "Đèn có đang bật không?", ["Không"], None),
    (
        "choice",
        "Biển báo trong ảnh là biển gì?",
        ["B"],
        {"A": "Biển cấm", "B": "Biển nguy hiểm", "C": "Biển hiệu lệnh", "D": "Biển chỉ dẫn"},
    ),
    ("open", "Người đàn ông đang làm gì?", ["người đàn ông đang bán hoa quả"], None),
]
MTVQA_CARD = {
    "metrics": ["substring", "exact", "f1", "anls"],
    "primary": "substring",
    "official_metric": "mtvqa_acc",
    "max_tokens": {"short": 128},
}
EXAM_CARD = {
    "metrics": ["accuracy"],
    "primary": "accuracy",
    "official_metric": "braces_letter",
    "prompts": {"vi": {"choice": "{question}"}},
    "max_tokens": {"choice": 1024},
}
EXAM_Q = "Hãy trả lời câu hỏi trắc nghiệm trong hình, ghi chữ cái của đáp án trong dấu ngoặc nhọn, ví dụ: {A}."


def make_bench(root, name, items, card, split="test"):
    (root / "media").mkdir(parents=True)
    (root / "media" / "a.png").write_bytes(solid_png((200, 40, 40), size=8))
    rows = []
    for n, (task, question, answers, choices) in enumerate(items):
        row = {
            "id": f"{name}/{split}/{n:03d}",
            "task": task,
            "question": question,
            "lang": "vi",
            "image": "media/a.png",
            "answers": answers,
            "meta": {"n": n},
        }
        if choices:
            row["choices"] = choices
        rows.append(row)
    return write_benchmark(root, {"name": name, "lang": "vi", **card}, {split: rows})


@pytest.fixture
def spell(tmp_path):
    return make_bench(
        tmp_path / "bench" / "spell", "spell", SPELL_ITEMS, {"metrics": ["exact", "f1", "contains"], "primary": "exact"}
    )


@pytest.fixture
def mtvqa(tmp_path):
    items = [
        ("short", "Giá bao nhiêu?", ["50.000"], None),
        ("short", "Quán tên gì?", ["Phở Hoà"], None),
        ("short", "Địa chỉ là gì?", ["12 Lê Lợi - TP. Huế"], None),
    ]
    return make_bench(tmp_path / "bench" / "mt", "mt", items, MTVQA_CARD)


@pytest.fixture
def exam(tmp_path):
    letters = {"A": "", "B": "", "C": "", "D": ""}
    items = [("choice", EXAM_Q, ["C"], letters), ("choice", EXAM_Q, ["A"], letters)]
    return make_bench(tmp_path / "bench" / "exam", "exam", items, EXAM_CARD, split="full_vqa")


def task_of(bench, n, **kw):
    return gymio.export_rows(bench, **kw)[n]["vieval"]


def item_of(bench, n):
    return bench.items()[n]


# --- export ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("media,mode", [("file", "file"), ("data", "base64")])
def test_a_row_asks_exactly_what_a_vieval_run_asks(spell, media, mode):
    rows = gymio.export_rows(spell, media=media)
    for row, item in zip(rows, spell.items(), strict=True):
        body = build_request(
            spell, item, Endpoint(url="http://x/v1", image_mode=mode, thinking=False, so_style="none"), "m", "vi"
        )
        sent = body["messages"][-1]["content"]
        params = row["responses_create_params"]
        content = params["input"][-1]["content"]
        assert [c["type"] for c in content] == ["input_image", "input_text"]
        assert content[0]["image_url"] == sent[0]["image_url"]["url"]
        assert content[1]["text"] == sent[1]["text"]
        assert params["max_output_tokens"] == body["max_tokens"] and params["temperature"] == body["temperature"]
        assert json.loads(params["metadata"]["chat_template_kwargs"]) == body["chat_template_kwargs"]
    assert rows[0]["responses_create_params"]["input"][-1]["content"][0]["image_url"].startswith(
        "file:///" if media == "file" else "data:image/png;base64,"
    )


def test_rows_carry_the_cards_scoring_fields_and_the_run_provenance(mtvqa):
    row = gymio.export_rows(mtvqa, limit=2, seed=7)[0]
    task = row["vieval"]
    assert task["scoring"] == {
        "metrics": MTVQA_CARD["metrics"],
        "primary": "substring",
        "primary_by_task": None,
        "official_metric": "mtvqa_acc",
        "official_level": "basic",
        "fair_level": "number",
        "references": "complete",
    }
    run = task["run"]
    assert run["split"] == "test" and run["limit"] == 2 and run["seed"] == 7 and run["lang"] == "vi"
    assert run["bench_path"] == str(mtvqa.root.resolve())
    assert run["card_sha256"] == sha256(mtvqa.root / CARD) and run["vieval"] == __version__
    assert "bench_path" not in gymio.export_rows(mtvqa, record_path=False)[0]["vieval"]["run"]


def test_a_limit_exports_vievals_own_seeded_subset(spell):
    ids = [r["vieval"]["id"] for r in gymio.export_rows(spell, limit=4, seed=11)]
    assert ids == [it["id"] for it in spell.items(limit=4, seed=11)]


def test_structured_rows_carry_vievals_constraints(spell):
    rows = gymio.export_rows(spell, structured=True, thinking=None)
    ep = Endpoint(url="http://x/v1", image_mode="file")
    for row, item in zip(rows, spell.items(), strict=True):
        params = row["responses_create_params"]
        want = build_request(spell, item, ep, "m", "vi").get("structured_outputs")
        got = json.loads(params.get("metadata", {}).get("extra_body", "{}")).get("structured_outputs")
        assert got == want
        assert row["vieval"]["structured"] is True
        assert "chat_template_kwargs" not in params.get("metadata", {})


def test_thinking_on_adds_vievals_thinking_budget(spell):
    row = gymio.export_rows(spell, thinking=True)[0]
    assert row["responses_create_params"]["max_output_tokens"] == spell.max_tokens(item_of(spell, 0)) + 2048
    assert gymio.THINKING_BUDGET == Endpoint(url="http://x/v1").thinking_budget


def test_text_only_benchmarks_are_refused(spell):
    spell.card["prepared_from"] = {"media": False}
    with pytest.raises(ValueError, match="text-only"):
        gymio.export_rows(spell)


# --- export: video ---------------------------------------------------------------------------------

# Not a real clip: nothing here decodes it (vLLM does, on a GPU server).
CLIP = b"\x00\x00\x00\x18ftypmp42" + bytes(range(256)) * 4
CLIP_ITEMS = [  # TAR's four kinds of question, on clips kept outside the benchmark folder
    ("yes_no", "Có va chạm giữa hai xe không?", ["Có"], None),
    ("choice", "Xe nào gây ra va chạm?", ["B"], {"A": "Xe tải trắng", "B": "Xe máy đỏ"}),
    ("temporal", "Va chạm xảy ra khi nào?", ['{"start": "00:01.0", "end": "00:03.0"}'], None),
    ("open", "Mô tả khung cảnh ở ngã tư.", ["ngã tư có đèn tín hiệu và vạch kẻ đường"], None),
    ("open", "Thời tiết trong đoạn video thế nào?", [], None),  # measured, not scored
]


@pytest.fixture
def clips(tmp_path):
    """A video benchmark whose clips live beside it (the card's media_root), one item with an image too."""
    videos = tmp_path / "videos"
    (videos / "cam 1").mkdir(parents=True)  # a space in the path, as real collections have
    for rel in ("cam 1/a.mp4", "cam 1/b=2.mp4"):
        (videos / rel).write_bytes(CLIP)
    (videos / "frame.png").write_bytes(solid_png((40, 70, 200), size=8))
    rows = []
    for n, (task, question, answers, choices) in enumerate(CLIP_ITEMS):
        row = {
            "id": f"clips/test/{n:03d}",
            "task": task,
            "question": question,
            "lang": "vi",
            "video": "cam 1/a.mp4" if n % 2 == 0 else "cam 1/b=2.mp4",
            "answers": answers,
            "meta": {},
        }
        if choices:
            row["choices"] = choices
        if n == 3:
            row["image"] = "frame.png"  # an image and a clip: images first, as vieval run sends them
        rows.append(row)
    card = {"name": "clips", "lang": "vi", "metrics": ["f1", "exact"], "primary": "f1", "media_root": "../../videos"}
    return write_benchmark(tmp_path / "bench" / "clips", dict(card, references="partial"), {"test": rows})


@pytest.mark.parametrize("media,mode", [("file", "file"), ("data", "base64")])
def test_a_video_row_asks_exactly_what_a_vieval_run_asks(clips, media, mode):
    rows = gymio.export_rows(clips, media=media)
    ep = Endpoint(url="http://x/v1", image_mode=mode, video_mode=mode, thinking=False, so_style="none")
    for row, item in zip(rows, clips.items(), strict=True):
        body = build_request(clips, item, ep, "m", "vi")
        sent = body["messages"][-1]["content"]
        content = row["responses_create_params"]["input"][-1]["content"]
        assert [c["type"] for c in content] == [
            {"image_url": "input_image", "video_url": "input_video", "text": "input_text"}[s["type"]] for s in sent
        ]
        for got, want in zip(content, sent, strict=True):
            if want["type"] == "text":
                assert got["text"] == want["text"]
            else:
                key = want["type"]  # image_url or video_url: a URL string, as in a Responses input_image
                assert got[key] == want[key]["url"]
        assert row["responses_create_params"]["max_output_tokens"] == body["max_tokens"]
    video = rows[0]["responses_create_params"]["input"][-1]["content"][0]
    # the part is its type and its URL alone: Gym 0.7.0's NeMoGymInputVideoPart, which vllm_model converts
    assert video == {"type": "input_video", "video_url": video["video_url"]}
    assert video["video_url"].startswith("file:///" if media == "file" else "data:video/mp4;base64,")
    mixed = rows[3]["responses_create_params"]["input"][-1]["content"]
    assert [c["type"] for c in mixed] == ["input_image", "input_video", "input_text"]


def test_structured_video_rows_carry_vievals_constraints_choice_and_time_span(clips):
    rows = gymio.export_rows(clips, structured=True)
    ep = Endpoint(url="http://x/v1", video_mode="file", thinking=False)
    for row, item in zip(rows, clips.items(), strict=True):
        body, params = build_request(clips, item, ep, "m", "vi"), row["responses_create_params"]
        extra = json.loads(params["metadata"].get("extra_body", "{}"))
        assert extra.get("structured_outputs") == body.get("structured_outputs")
        if item["task"] == "temporal":  # a time span: vieval's JSON schema, as Responses text.format
            assert params["text"]["format"]["schema"] == body["response_format"]["json_schema"]["schema"]
        else:
            assert "text" not in params and "response_format" not in body


def test_an_imported_video_run_scores_exactly_like_the_same_answers_in_a_vieval_run(clips, tmp_path):
    answers = ["Có, hai xe va chạm.", "B", '{"start": "00:01.5", "end": "00:03.0"}', "ngã tư có đèn", "trời nắng"]
    rows = gymio.export_rows(clips)
    write_rollouts(tmp_path / "rollouts.jsonl", rows, answers)
    gymio.import_rollouts(tmp_path / "rollouts.jsonl", tmp_path / "gym-run")
    write_vieval_run(tmp_path / "vieval-run", clips, answers)
    gym, vieval = score_run(tmp_path / "gym-run"), score_run(tmp_path / "vieval-run")

    def read(d):
        return [json.loads(line) for line in (d / "scores.jsonl").read_text(encoding="utf-8").splitlines()]

    assert read(tmp_path / "gym-run") == read(tmp_path / "vieval-run")
    assert gym["benchmarks"][0]["primary"] == vieval["benchmarks"][0]["primary"]
    scored = [s for s in read(tmp_path / "gym-run") if s.get("fair") is not None]
    assert len(scored) == 4  # the item without a reference is measured, not scored


def test_a_clip_over_the_base64_cap_is_refused_inline_and_sent_as_a_file(clips, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(gymio, "MAX_BASE64", len(CLIP) - 1)  # vieval run's cap (32 MB), made small
    item = item_of(clips, 0)
    with pytest.raises(MediaTooLarge, match="over the .* cap"):
        gymio.build_row(clips, item, media="data")
    assert gymio.build_row(clips, item, media="file")["responses_create_params"]["input"][-1]["content"][0][
        "video_url"
    ].startswith("file:///")
    out = tmp_path / "rows.jsonl"
    assert gymio.main(["export", "--bench", str(clips.root), "--out", str(out), "--media", "data"]) == 2
    assert "stopped:" in capsys.readouterr().err and not out.exists()  # nothing is written


def test_items_whose_clip_is_missing_are_left_out_said_so_and_imported_as_unanswered(clips, tmp_path, capsys):
    # NeMo Gym 0.7.0 stops a whole run at the first row the model server fails: a row for a missing clip
    # would end the run there, and a missing file cannot go inline.
    (clips.media_root() / "cam 1" / "b=2.mp4").unlink()
    gone = [f"clips/test/{n:03d}" for n in range(len(CLIP_ITEMS)) if n % 2 == 1]
    for media in gymio.MEDIA:
        left: list = []
        rows = gymio.export_rows(clips, media=media, left_out=left)
        assert [r["vieval"]["id"] for r in rows] == [f"clips/test/{n:03d}" for n in (0, 2, 4)]
        assert left == [("clips", i, "cam 1/b=2.mp4") for i in gone]
    out = tmp_path / "rows.jsonl"
    assert gymio.main(["export", "--bench", str(clips.root), "--out", str(out), "--media", "data"]) == 0
    said = capsys.readouterr()
    assert "wrote 3 rows" in said.out and "left out 2 items whose media is missing" in said.err
    assert "cam 1/b=2.mp4" in said.err
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    write_rollouts(
        tmp_path / "rollouts.jsonl", rows, ["Có", '<think>x</think>{"start": "00:01.0", "end": "00:03.0"}', "nắng"]
    )
    meta = gymio.import_rollouts(tmp_path / "rollouts.jsonl", tmp_path / "run")
    assert meta["summary"]["missing"] == {"clips": 2}
    metrics = score_run(tmp_path / "run")
    assert (metrics["benchmarks"][0]["answered"], metrics["benchmarks"][0]["missing"]) == (3, 2)
    assert gymio.main(["export", "--bench", str(clips.root), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "--allowed-local-media-path" in printed and str(clips.media_root()) in printed


# --- scoring ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n,answer,reward",
    [
        (0, "Hà Nội", 1.0),
        (0, unicodedata.normalize("NFD", "Hà Nội"), 1.0),  # decomposed Unicode
        (1, "Hoà Bình", 1.0),  # tone placement
        (2, "kĩ thuật", 1.0),  # i/y
        (3, "mười một", 1.0),  # number words
        (6, "Điều này không đúng.", 1.0),  # a negated verdict is a no
        (7, "Đáp án: B", 1.0),  # the letter after a label
        (0, "Đà Nẵng", 0.0),
        (0, "", 0.0),
    ],
)
def test_vietnamese_spellings_score_as_vieval_scores_them(spell, n, answer, reward):
    res = gymio.score_answer(task_of(spell, n), answer)
    assert res["reward"] == reward
    assert set(res["components"]) == set(gymio.COMPONENTS)


def test_closed_answers_report_the_value_they_parse_to(spell):
    assert gymio.score_answer(task_of(spell, 6), "Điều này không đúng.")["parsed_value"] == "no"
    assert gymio.score_answer(task_of(spell, 7), "Đáp án: B")["parsed_value"] == "B"
    unread = gymio.score_answer(task_of(spell, 7), "Tôi không chắc lắm")
    assert unread["components"]["format_ok"] == 0.0 and unread["parsed"] is False


def test_language_fidelity_catches_english_and_leaked_scripts(spell):
    english = gymio.score_answer(task_of(spell, 4), "The car is red.")
    assert english["components"]["vi_fidelity"] == 0.0 and english["lang_answer"] == "en"
    han = gymio.score_answer(task_of(spell, 0), "Hà Nội 河内")
    assert han["components"]["vi_fidelity"] == 0.0 and han["leaks"] == ["han"] and han["reward"] == 0.0
    assert gymio.score_answer(task_of(spell, 8), "người đàn ông đang bán hoa quả")["components"]["vi_fidelity"] == 1.0
    assert gymio.score_answer(task_of(spell, 7), "B")["components"]["vi_fidelity"] == 1.0  # too short to tell


def test_an_answer_without_diacritics_is_never_paid_and_shows_as_fold_only(spell):
    for mode in gymio.REWARD_MODES:
        res = gymio.score_answer(task_of(spell, 5), "xa hoi", mode)
        assert res["reward"] == 0.0 and res["fold_only"] is True
        assert res["ladder"]["exact"]["fold"] == 1.0 and res["ladder"]["exact"]["number"] == 0.0


def test_an_mtvqa_reference_with_a_dot_official_zero_fair_one(mtvqa):
    task = task_of(mtvqa, 0)  # items sort by id: 000 is "50.000"
    assert task["references"] == ["50.000"]
    rewards = {m: gymio.score_answer(task, "50.000", m)["reward"] for m in gymio.REWARD_MODES}
    assert rewards == {"eval": 1.0, "official": 0.0, "train": 1.0}


def test_train_mode_never_pays_for_containment(mtvqa, tmp_path):
    rambling = "Giá ghi trên bảng là 50.000 đồng cho mỗi ly"
    assert gymio.score_answer(task_of(mtvqa, 0), rambling, "eval")["reward"] == 1.0  # MTVQA's own rule
    train = gymio.score_answer(task_of(mtvqa, 0), rambling, "train")
    assert train["reward"] == 0.0 and train["metric"] == "exact"
    only = make_bench(tmp_path / "only", "only", [("short", "Giá?", ["50.000"], None)], {"metrics": ["substring"]})
    res = gymio.score_answer(task_of(only, 0), rambling, "train")
    assert res["metric"] == "exact" and res["reward"] == 0.0 and "exact" in res["ladder"]
    assert gymio.score_answer(task_of(only, 0), "50.000", "train")["reward"] == 1.0


def test_eval_and_official_rewards_are_vievals_own_scores(spell, mtvqa, exam):
    answers = [
        "Hà Nội",
        "Hoà Bình",
        "kĩ thuật",
        "mười một",
        "The car is red.",
        "xa hoi",
        "Không",
        "B",
        "người đàn ông bán hoa",
        "",
        "{C}",
        "Đáp án là {A}",
        "50.000 đồng",
        "phở hoà",
        "12 lê lợi tp huế",
    ]
    for bench in (spell, mtvqa, exam):
        for n, item in enumerate(bench.items()):
            task = task_of(bench, n)
            for answer in answers + [None]:
                rec = {"prediction": answer, "lang": "vi", "compliant": None}
                want = score_item(bench, item, rec)
                assert gymio.score_answer(task, answer, "eval")["reward"] == (want["fair"] if answer else 0.0)
                assert gymio.score_answer(task, answer, "official")["reward"] == (want["official"] if answer else 0.0)


def test_a_structured_run_scores_closed_answers_as_vieval_does(exam):
    task = task_of(exam, 0, structured=True)
    item = item_of(exam, 0)
    for answer in ("C", "{C}", "Đáp án: C"):
        want = score_item(exam, item, {"prediction": answer, "lang": "vi", "compliant": answer == "C"})
        got = gymio.score_answer(task, answer, "official")
        assert got["reward"] == want["official"] and got["compliant"] == (answer == "C")


def test_an_item_without_a_reference_is_masked(spell):
    task = dict(task_of(spell, 0), references=[])
    res = gymio.score_answer(task, "Hà Nội")
    assert res["reward"] == 0.0 and res["mask_sample"] is True and res["scored"] is False


@pytest.mark.parametrize(
    "change,message",
    [
        (lambda t: t["scoring"].update(fair_level="fold"), "fold is a diagnostic"),
        (lambda t: t["scoring"].update(primary="contains"), "never a reward"),
        (lambda t: t["scoring"].update(primary=None, metrics=["contains", "exact"]), "never a reward"),
        (lambda t: t.update(task="essay"), "vieval.task"),
        (lambda t: t.update(choices=None, task="choice"), "needs its options"),
        (lambda t: t["scoring"].update(official_metric="bleu4"), "official_metric"),
        (lambda t: t.update(references="Hà Nội"), "vieval.references"),
        (lambda t: t.pop("scoring"), "vieval.scoring"),
        (lambda t: t.update(id=""), "vieval.id"),
    ],
)
def test_bad_rows_are_refused_with_the_field_named(spell, change, message):
    task = json.loads(json.dumps(task_of(spell, 0)))
    change(task)
    with pytest.raises(ValueError, match=message):
        gymio.score_answer(task, "Hà Nội")
    with pytest.raises(ValueError, match="reward_mode"):
        gymio.score_answer(task_of(spell, 0), "Hà Nội", "fold")


def test_the_answer_is_the_last_assistant_message_without_reasoning():
    resp = {
        "output": [
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "suy nghĩ"}]},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "bản nháp"}]},
            {
                "type": "message",
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": "<think>xem bản đồ</think> Hà "},
                    {"type": "output_text", "text": "Nội"},
                ],
            },
        ]
    }
    assert gymio.final_answer(resp) == ("Hà Nội", "suy nghĩ")
    assert gymio.final_answer(
        {"output": [{"type": "message", "role": "assistant", "content": "<think>x</think>B"}]}
    ) == split_thinking("<think>x</think>B", "")
    assert gymio.final_answer({"output": [{"type": "reasoning", "summary": []}]}) == ("", "")
    assert gymio.final_answer({}) == ("", "")


# --- import ----------------------------------------------------------------------------------------


def gym_response(text, cut=False):
    return {
        "id": "resp",
        "object": "response",
        "created_at": 1765000000.0,
        "completed_at": 1765000002,
        "model": "test/vlm",
        "status": "incomplete" if cut else "completed",
        "incomplete_details": {"reason": "max_output_tokens"} if cut else None,
        "output": [
            {
                "id": "msg",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        "usage": {"input_tokens": 120, "output_tokens": 7},
    }


def write_rollouts(path, rows, answers, *, repeat=0, keep_task=True, cut=()):
    """rollouts.jsonl as `gym eval run` writes it: the verify response of each finished rollout."""
    with open(path, "a", encoding="utf-8") as f:
        for n, (row, answer) in enumerate(zip(rows, answers, strict=False)):  # a subset: fewer rows
            if answer is None:
                continue
            out = {k: v for k, v in row.items() if keep_task or k != "vieval"}
            score = gymio.verify(row["vieval"], gym_response(answer, n in cut))
            out.update(
                {
                    "response": gym_response(answer, n in cut),
                    "reward": score["reward"],
                    "vieval_score": {"mode": "eval"},
                    "_ng_task_index": n,
                    "_ng_rollout_index": repeat,
                    "agent_ref": {"name": "spell_agent"},
                    "ng_perf": {"total_latency_ms": 250.0},
                }
            )
            f.write(json.dumps(out, ensure_ascii=False) + "\n")


def write_vieval_run(run_dir, bench, answers, limit=None, seed=2026, cut=()):
    """The run folder `vieval run` would write for the same answers."""
    run_dir.mkdir(parents=True)
    items = bench.items(limit=limit, seed=seed)
    meta = {
        "vieval": __version__,
        "endpoint": "http://x/v1",
        "model": "test/vlm",
        "lang": "vi",
        "so_style": "none",
        "thinking": False,
        "temperature": 0.0,
        "benchmarks": [
            {
                "name": bench.name,
                "path": str(bench.root),
                "split": bench.default_split(),
                "items": len(items),
                "limit": limit,
                "seed": seed,
                "card_sha256": sha256(bench.root / CARD),
            }
        ],
        "started": "2025-12-06T05:46:40+00:00",
        "finished": "2025-12-06T05:46:42+00:00",
    }
    (run_dir / "run.json").write_text(json.dumps(meta), encoding="utf-8")
    with open(run_dir / "predictions.jsonl", "w", encoding="utf-8") as f:
        for n, (item, answer) in enumerate(zip(items, answers, strict=True)):
            if answer is None:
                continue
            f.write(
                json.dumps(
                    {
                        "id": item["id"],
                        "benchmark": bench.name,
                        "task": item["task"],
                        "lang": "vi",
                        "model": "test/vlm",
                        "prediction": split_thinking(answer, "")[0],
                        "reasoning_chars": 0,
                        "finish_reason": "length" if n in cut else "stop",
                        "compliant": None,
                        "prompt_tokens": 120,
                        "completion_tokens": 7,
                        "error": None,
                        "latency_s": 0.25,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


ANSWERS = [
    "Hà Nội",
    "Hoà Bình",
    "<think>bằng kỹ sư</think>kĩ thuật",
    "mười một",
    "The car is red.",
    "xa hoi",
    "Không có",
    "Đáp án: B",
    "người đàn ông đang bán hoa",
]


def test_an_imported_gym_run_scores_exactly_like_the_same_answers_in_a_vieval_run(spell, tmp_path):
    rows = gymio.export_rows(spell)
    rollouts = tmp_path / "gym" / "rollouts.jsonl"
    rollouts.parent.mkdir()
    write_rollouts(rollouts, rows, ANSWERS, cut={3})
    meta = gymio.import_rollouts(rollouts, tmp_path / "runs" / "gym-run")
    write_vieval_run(tmp_path / "runs" / "vieval-run", spell, ANSWERS, cut={3})
    assert meta["source"] == "nemo-gym" and meta["rollouts"] == str(rollouts.resolve())
    assert meta["rollouts_sha256"] == sha256(rollouts) and meta["model"] == "test/vlm"
    planned = json.loads((tmp_path / "runs" / "vieval-run" / "run.json").read_text(encoding="utf-8"))["benchmarks"]
    keys = [k for k in planned[0] if k != "path"]  # the import adds split_sha256, max_tokens, prompt_sha256, counts
    assert [{k: b[k] for k in keys} for b in meta["benchmarks"]] == [{k: b[k] for k in keys} for b in planned]
    assert meta["benchmarks"][0]["path"] == str(spell.root.resolve())
    saved = json.loads((tmp_path / "runs" / "gym-run" / "run.json").read_text(encoding="utf-8"))
    assert saved["source"] == "nemo-gym" and "summary" not in saved and saved["finished"]
    assert (saved["lang"], saved["so_style"], saved["thinking"], saved["temperature"]) == ("vi", "none", False, 0.0)

    gym_metrics = score_run(tmp_path / "runs" / "gym-run")
    vieval_metrics = score_run(tmp_path / "runs" / "vieval-run")

    def read(d):
        return [json.loads(line) for line in (d / "scores.jsonl").read_text(encoding="utf-8").splitlines()]

    assert read(tmp_path / "runs" / "gym-run") == read(tmp_path / "runs" / "vieval-run")
    assert gym_metrics["benchmarks"][0]["primary"] == vieval_metrics["benchmarks"][0]["primary"]
    gym, vieval = load_run(tmp_path / "runs" / "gym-run"), load_run(tmp_path / "runs" / "vieval-run")
    assert all(c["diff"] == 0 for c in compare(vieval, gym))
    assert "spell" in render([vieval, gym], "md")


def test_imported_predictions_have_run_pys_format(spell, tmp_path):
    rows = gymio.export_rows(spell)
    write_rollouts(tmp_path / "r.jsonl", rows, ANSWERS, cut={3})
    gymio.import_rollouts(tmp_path / "r.jsonl", tmp_path / "run")
    recs = [
        json.loads(line) for line in (tmp_path / "run" / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert list(recs[0]) == [
        "id",
        "benchmark",
        "task",
        "lang",
        "model",
        "prediction",
        "reasoning_chars",
        "finish_reason",
        "compliant",
        "prompt_tokens",
        "completion_tokens",
        "error",
        "latency_s",
    ]
    assert recs[2]["prediction"] == "kĩ thuật" and recs[3]["finish_reason"] == "length"
    assert (recs[0]["latency_s"], recs[0]["completion_tokens"], recs[0]["prompt_tokens"]) == (0.25, 7, 120)


def test_failed_rollouts_become_errors_and_a_dropped_block_is_joined_from_the_inputs(spell, tmp_path):
    rows = gymio.export_rows(spell)
    answers = list(ANSWERS)
    answers[4] = None  # Gym gave up on this one
    rollouts = tmp_path / "rollouts.jsonl"
    write_rollouts(rollouts, rows, answers, keep_task=False)
    with open(tmp_path / "rollouts_materialized_inputs.jsonl", "w", encoding="utf-8") as f:
        for n, row in enumerate(rows):
            f.write(json.dumps(dict(row, _ng_task_index=n, _ng_rollout_index=0), ensure_ascii=False) + "\n")
    with open(tmp_path / "rollouts_failures.jsonl", "w", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "_ng_task_index": 4,
                    "_ng_rollout_index": 0,
                    "_ng_failure_class": "agent_run_error",
                    "_ng_failure_message": "model server timed out",
                }
            )
            + "\n"
        )
    meta = gymio.import_rollouts(rollouts, tmp_path / "run")
    assert meta["summary"]["failed"] == 1 and meta["gym"]["materialized_inputs_sha256"]
    err = [json.loads(x) for x in (tmp_path / "run" / "predictions.jsonl").read_text(encoding="utf-8").splitlines()][-1]
    assert err["prediction"] is None and "timed out" in err["error"]
    assert score_run(tmp_path / "run")["benchmarks"][0]["errors"] == 1


def test_one_repeat_becomes_one_run(spell, tmp_path):
    rows = gymio.export_rows(spell)
    rollouts = tmp_path / "rollouts.jsonl"
    write_rollouts(rollouts, rows, ANSWERS, repeat=0)
    write_rollouts(rollouts, rows, ["Tôi không chắc"] * len(rows), repeat=1)
    first = gymio.import_rollouts(rollouts, tmp_path / "r0")
    second = gymio.import_rollouts(rollouts, tmp_path / "r1", repeat=1)
    assert first["gym"]["other_repeats"] == second["gym"]["other_repeats"] == len(rows)
    assert score_run(tmp_path / "r1")["benchmarks"][0]["primary"]["fair"] == 0.0
    with pytest.raises(ValueError, match="no rollout with index 2"):
        gymio.import_rollouts(rollouts, tmp_path / "r2", repeat=2)


def test_an_import_scores_the_exported_subset_and_counts_the_rest_missing(spell, tmp_path):
    rows = gymio.export_rows(spell, limit=4, seed=3)
    write_rollouts(tmp_path / "r.jsonl", rows[:3], ANSWERS)
    meta = gymio.import_rollouts(tmp_path / "r.jsonl", tmp_path / "run")
    assert meta["benchmarks"][0]["limit"] == 4 and meta["benchmarks"][0]["seed"] == 3
    assert meta["summary"]["missing"] == {"spell": 1}
    b = score_run(tmp_path / "run")["benchmarks"][0]
    assert (b["items"], b["answered"], b["missing"]) == (4, 3, 1)


def test_an_import_refuses_rows_that_are_not_the_benchmarks_items(spell, tmp_path):
    rows = gymio.export_rows(spell, limit=2, seed=3)
    for row in rows:
        row["vieval"]["run"]["seed"] = 4  # claims another subset
    write_rollouts(tmp_path / "r.jsonl", rows, ANSWERS)
    with pytest.raises(ValueError, match="not items of split"):
        gymio.import_rollouts(tmp_path / "r.jsonl", tmp_path / "run")


def test_an_import_finds_the_benchmark_by_name_and_will_not_overwrite_a_run(spell, tmp_path):
    rows = gymio.export_rows(spell, record_path=False)
    write_rollouts(tmp_path / "r.jsonl", rows, ANSWERS)
    with pytest.raises(ValueError, match="--bench"):
        gymio.import_rollouts(tmp_path / "r.jsonl", tmp_path / "run")
    gymio.import_rollouts(tmp_path / "r.jsonl", tmp_path / "run", benches=[spell.root])
    score_run(tmp_path / "run")
    with pytest.raises(ValueError, match="already holds a run"):
        gymio.import_rollouts(tmp_path / "r.jsonl", tmp_path / "run", benches=[spell.root])
    gymio.import_rollouts(tmp_path / "r.jsonl", tmp_path / "run", benches=[spell.root], force=True)
    assert not (tmp_path / "run" / "scores.jsonl").exists()  # the old scores would read as current


def test_the_command_line_round_trip(spell, tmp_path, capsys):
    out = tmp_path / "rows.jsonl"
    assert gymio.main(["export", "--bench", str(spell.root), "--out", str(out), "--limit", "5", "--media", "data"]) == 0
    assert "wrote 5 rows" in capsys.readouterr().out
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    write_rollouts(tmp_path / "rollouts.jsonl", rows, ANSWERS)
    assert gymio.main(["import", str(tmp_path / "rollouts.jsonl"), "--out", str(tmp_path / "run"), "--score"]) == 0
    assert "fair" in capsys.readouterr().out and (tmp_path / "run" / "metrics.json").exists()
    assert gymio.main(["import", str(tmp_path / "rollouts.jsonl"), "--out", str(tmp_path / "run")]) == 2
    done = subprocess.run([sys.executable, "-m", "vieval.gymio", "--help"], capture_output=True, text=True)
    assert done.returncode == 0 and "export" in done.stdout and "import" in done.stdout


def test_export_gym_and_import_gym_are_vieval_commands(spell, tmp_path, capsys):
    """`vieval export-gym` and `vieval import-gym` are `python -m vieval.gymio export|import`: the same
    arguments, the same files, the same exit codes."""
    from vieval.cli import main as cli

    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    common = ["--bench", str(spell.root), "--limit", "5", "--media", "data", "--structured"]
    assert cli(["export-gym", *common, "--out", str(a)]) == 0
    assert gymio.main(["export", *common, "--out", str(b)]) == 0
    assert "wrote 5 rows" in capsys.readouterr().out
    assert a.read_text(encoding="utf-8") == b.read_text(encoding="utf-8")
    rows = [json.loads(line) for line in a.read_text(encoding="utf-8").splitlines()]
    write_rollouts(tmp_path / "rollouts.jsonl", rows, ANSWERS)
    assert cli(["import-gym", str(tmp_path / "rollouts.jsonl"), "--out", str(tmp_path / "run"), "--score"]) == 0
    assert "fair" in capsys.readouterr().out and (tmp_path / "run" / "metrics.json").exists()
    assert cli(["import-gym", str(tmp_path / "rollouts.jsonl"), "--out", str(tmp_path / "run")]) == 2
    spell.card["prepared_from"] = {"media": False}
    (spell.root / CARD).write_text(json.dumps(spell.card), encoding="utf-8")
    assert cli(["export-gym", "--bench", str(spell.root), "--out", str(tmp_path / "c.jsonl")]) == 2
    done = subprocess.run([sys.executable, "-m", "vieval", "--help"], capture_output=True, text=True)
    assert "export-gym" in done.stdout and "import-gym" in done.stdout


def test_the_web_page_lists_an_imported_run(spell, tmp_path):
    runs = tmp_path / "runs"
    write_rollouts(tmp_path / "r.jsonl", gymio.export_rows(spell), ANSWERS)
    gymio.import_rollouts(tmp_path / "r.jsonl", runs / "gym-run")
    score_run(runs / "gym-run")
    srv = web.make_server(runs, [spell.root.parent], port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=30)
        conn.request("GET", "/api/leaderboard")
        board = json.loads(conn.getresponse().read())
        run = next(r for r in board["runs"] if r["name"] == "gym-run")
        assert run["status"] == "done" and run["model"] == "test/vlm"
        conn.request("GET", "/api/runs/gym-run/items?size=50")
        items = json.loads(conn.getresponse().read())
        assert {r["prediction"] for r in items["items"]} >= {"Hà Nội", "kĩ thuật"}
        conn.close()
    finally:
        srv.shutdown()
        srv.server_close()


# --- prepare: vieval's public benchmarks, pinned, for gym/benchmarks/*/prepare.py ---------------


def prepared_like(tmp_path, name="mtvqa-vi", hf_id="ByteDance/MTVQA", revision=None, media=True, n=3):
    """A folder as `vieval prepare` writes it (made-up items), with the card's provenance."""
    made = {"hf_id": hf_id, "config": None, "split": "test", "limit": None, "media": media}
    if revision:
        made["revision"] = revision
    items = [("short", f"Câu hỏi {i}?", [f"đáp án {i}"], None) for i in range(n)]
    return make_bench(tmp_path / name, name, items, dict(MTVQA_CARD, prepared_from=made))


def test_prepare_public_exports_a_folder_vieval_prepared(tmp_path):
    bench = prepared_like(tmp_path)
    out = gymio.prepare_public(
        "mtvqa-vi",
        tmp_path / "gym" / "rows.jsonl",
        revision="abc",
        expected_items=3,
        from_bench=bench.root,
        limit=2,
        progress=lambda *_: None,
    )
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["vieval"]["id"] for r in rows] == [it["id"] for it in bench.items(limit=2)]
    assert rows[0]["vieval"]["scoring"]["official_metric"] == "mtvqa_acc"


@pytest.mark.parametrize(
    "kw,message",
    [
        (dict(name="vmmu", hf_id="anvo25/vmmu"), "not 'mtvqa-vi'"),
        (dict(revision="old"), "prepared from revision old"),
        (dict(media=False), "text-only"),
        (dict(n=2), "not the 3 this benchmark pins"),
    ],
)
def test_prepare_public_refuses_a_folder_that_is_not_the_pinned_benchmark(tmp_path, kw, message):
    bench = prepared_like(tmp_path, **kw)
    with pytest.raises(ValueError, match=message):
        gymio.prepare_public(
            "mtvqa-vi",
            tmp_path / "rows.jsonl",
            revision="abc",
            expected_items=3,
            from_bench=bench.root,
            progress=lambda *_: None,
        )


class FakeRows(list):
    features: dict = {}


def fake_hub(monkeypatch, tmp_path):
    """Offline stand-ins for datasets and huggingface_hub that record the revision they are asked for."""
    import types
    import zipfile

    calls = []
    png = solid_png((10, 120, 40), size=8)

    def load_dataset(hf_id, config=None, split=None, **kw):
        calls.append(("load_dataset", hf_id, kw.get("revision")))
        return FakeRows(
            [{"id": i, "question": f"Câu {i}?", "answer": f"đáp {i}", "image": {"bytes": png}} for i in range(2)]
        )

    def hf_hub_download(repo_id, filename, repo_type=None, revision=None):
        calls.append(("hf_hub_download", filename, revision))
        path = tmp_path / "hub" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        if filename.endswith(".zip"):
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("imgs/a.jpg", png)
        else:
            path.write_text(
                json.dumps(
                    {
                        "images": [{"id": 1, "filename": "a.jpg"}],
                        "annotations": [{"id": 7, "image_id": 1, "question": "Gì?", "answers": ["xe"]}],
                    }
                ),
                encoding="utf-8",
            )
        return str(path)

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=load_dataset, Image=None))
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=hf_hub_download))
    return calls


HF_SPEC = {
    "name": "fake",
    "hf_id": "org/fake",
    "split": "test",
    "id": "id",
    "image": "image",
    "question": "question",
    "answers": "answer",
    "task": "short",
    "lang": "vi",
    "metrics": ["exact"],
}
COCO_SPEC = {
    "loader": "coco_json",
    "name": "coco",
    "hf_id": "org/coco",
    "split": "dev",
    "files": {"dev": "dev.json"},
    "images_zip": {"dev": "dev.zip"},
    "task": "open",
    "lang": "vi",
    "metrics": ["f1"],
}


def test_a_pinned_revision_reaches_hugging_face_and_the_card(monkeypatch, tmp_path):
    from vieval.bench import prepare_coco_json, prepare_hf

    calls = fake_hub(monkeypatch, tmp_path)
    hf = prepare_hf(tmp_path / "hf", dict(HF_SPEC, revision="r1"))
    coco = prepare_coco_json(tmp_path / "coco", dict(COCO_SPEC, revision="r2"))
    assert calls == [
        ("load_dataset", "org/fake", "r1"),
        ("hf_hub_download", "dev.json", "r2"),
        ("hf_hub_download", "dev.zip", "r2"),
    ]
    assert hf.card["prepared_from"]["revision"] == "r1" and coco.card["prepared_from"]["revision"] == "r2"
    assert len(hf.items()) == 2 and len(coco.items()) == 1


def test_without_a_revision_preparation_is_unchanged(monkeypatch, tmp_path):
    from vieval.bench import prepare_coco_json, prepare_hf

    calls = fake_hub(monkeypatch, tmp_path)
    hf = prepare_hf(tmp_path / "hf", HF_SPEC)
    coco = prepare_coco_json(tmp_path / "coco", COCO_SPEC)
    assert [c[-1] for c in calls] == [None, None, None]
    assert hf.card["prepared_from"] == {
        "hf_id": "org/fake",
        "config": None,
        "split": "test",
        "limit": None,
        "media": True,
    }
    assert "revision" not in coco.card["prepared_from"]


# --- what a review of the first version turned up --------------------------------------------------


def test_contains_is_refused_only_where_an_item_would_be_scored_on_it(tmp_path):
    items = [("short", "Biển ghi gì?", ["Hà Nội"], None), ("open", "Người đó làm gì?", ["đang bán hoa"], None)]
    bench = make_bench(tmp_path / "c", "c", items, {"metrics": ["contains", "f1"]})
    short, open_ = (gymio.task_fields(bench, item) for item in bench.items())
    assert gymio.headline_metric("open", gymio.check_task(open_)["scoring"]) == "f1"  # score_item's open rule
    assert gymio.score_answer(open_, "đang bán hoa")["reward"] == 1.0
    with pytest.raises(ValueError, match="never a reward"):
        gymio.score_answer(short, "Hà Nội")
    with pytest.raises(ValueError, match="never a reward"):  # the export refuses the row the verifier would
        gymio.export_rows(bench)
    hidden = dict(short, scoring=dict(short["scoring"], metrics=["accuracy", "contains"], primary="accuracy"))
    with pytest.raises(ValueError, match="never a reward"):  # accuracy has no ladder
        gymio.check_task(hidden)


@pytest.mark.parametrize(
    "field,value",
    [
        ("metrics", [["exact"]]),
        ("primary", ["exact"]),
        ("official_metric", {"a": 1}),
        ("fair_level", ["number"]),
        ("references", ["complete"]),
        ("primary_by_task", {"short": ["f1"]}),
    ],
)
def test_odd_json_types_are_refused_as_bad_rows_not_crashes(spell, field, value):
    task = json.loads(json.dumps(task_of(spell, 0)))
    task["scoring"][field] = value
    with pytest.raises(ValueError, match="vieval.scoring"):
        gymio.check_task(task)


def test_an_import_keeps_the_benchmarks_own_id_type(tmp_path):
    root = tmp_path / "ints"
    (root / "media").mkdir(parents=True)
    (root / "media" / "a.png").write_bytes(solid_png(size=8))
    items = [
        {"id": n, "task": "short", "question": f"Số {n}?", "image": "media/a.png", "answers": [str(n)]}
        for n in (3, 7, 11)
    ]
    bench = write_benchmark(root, {"name": "ints", "metrics": ["exact"]}, {"test": items})
    rows = gymio.export_rows(bench)
    assert [r["vieval"]["id"] for r in rows] == ["3", "7", "11"]  # rows carry ids as text
    write_rollouts(tmp_path / "r.jsonl", rows, [r["vieval"]["references"][0] for r in rows])
    gymio.import_rollouts(tmp_path / "r.jsonl", tmp_path / "run")
    recs = [json.loads(line) for line in (tmp_path / "run" / "predictions.jsonl").read_text().splitlines()]
    assert {r["id"] for r in recs} == {3, 7, 11}
    b = score_run(tmp_path / "run")["benchmarks"][0]
    assert (b["answered"], b["missing"], b["primary"]["fair"]) == (3, 0, 1.0)


def test_a_failed_rollout_that_names_no_item_is_reported_not_fatal(spell, tmp_path):
    rows = gymio.export_rows(spell)
    write_rollouts(tmp_path / "rollouts.jsonl", rows, ANSWERS)
    (tmp_path / "rollouts_failures.jsonl").write_text(
        json.dumps({"_ng_task_index": 99, "_ng_rollout_index": 0, "_ng_failure_class": "agent_run_error"}) + "\n",
        encoding="utf-8",
    )
    meta = gymio.import_rollouts(tmp_path / "rollouts.jsonl", tmp_path / "run")
    assert meta["summary"]["failed"] == 0 and "left out" in meta["summary"]["warnings"][0]


def test_a_rollout_without_a_response_is_an_error_not_an_empty_answer(spell, tmp_path):
    rows = gymio.export_rows(spell)
    write_rollouts(tmp_path / "r.jsonl", rows, ANSWERS)
    lines = (tmp_path / "r.jsonl").read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    first.pop("response")
    (tmp_path / "r.jsonl").write_text(
        "\n".join([json.dumps(first, ensure_ascii=False)] + lines[1:]) + "\n", encoding="utf-8"
    )
    meta = gymio.import_rollouts(tmp_path / "r.jsonl", tmp_path / "run")
    recs = [json.loads(line) for line in (tmp_path / "run" / "predictions.jsonl").read_text().splitlines()]
    assert recs[0]["prediction"] is None and "no response" in recs[0]["error"] and meta["summary"]["failed"] == 1
    assert score_run(tmp_path / "run")["benchmarks"][0]["errors"] == 1


def test_an_export_that_cannot_finish_says_why_and_writes_nothing(spell, tmp_path, capsys):
    spell.card["prepared_from"] = {"media": False}
    (spell.root / CARD).write_text(json.dumps(spell.card), encoding="utf-8")
    out = tmp_path / "rows.jsonl"
    assert gymio.main(["export", "--bench", str(spell.root), "--out", str(out)]) == 2
    assert "text-only" in capsys.readouterr().err and not out.exists()


# --- every public benchmark is pinned to a dataset commit ------------------------------------------


def test_every_catalogue_benchmark_pins_a_dataset_commit_and_gym_pins_the_same():
    """vieval prepare downloads each public benchmark at a fixed Hugging Face commit (40 hex), and records it
    in the card; the Gym benchmarks pin the very same commits."""
    import re
    from pathlib import Path

    from vieval.bench import CATALOGUE

    for name, spec in CATALOGUE.items():
        assert re.fullmatch(r"[0-9a-f]{40}", spec.get("revision") or ""), name
    gym = Path(__file__).resolve().parents[1] / "gym" / "benchmarks"
    for prepare in sorted(gym.glob("*/prepare.py")):
        text = prepare.read_text(encoding="utf-8")
        name = re.search(r'(?m)^VIEVAL_NAME = "([^"]+)"', text).group(1)
        assert re.search(r'(?m)^REVISION = "([0-9a-f]{40})"', text).group(1) == CATALOGUE[name]["revision"], name


def test_preparing_a_catalogue_benchmark_asks_for_its_pinned_commit(monkeypatch, tmp_path):
    from vieval.bench import CATALOGUE, PREPARERS

    calls = fake_hub(monkeypatch, tmp_path)
    monkeypatch.setitem(CATALOGUE, "fake", dict(HF_SPEC, revision="a" * 40))
    monkeypatch.setitem(CATALOGUE, "coco", dict(COCO_SPEC, revision="b" * 40))
    from vieval.bench import _preparer

    hf = _preparer("fake")(tmp_path / "hf")
    coco = _preparer("coco")(tmp_path / "coco")
    assert [c[-1] for c in calls] == ["a" * 40, "b" * 40, "b" * 40]
    assert hf.card["prepared_from"]["revision"] == "a" * 40 and coco.card["prepared_from"]["revision"] == "b" * 40
    assert set(PREPARERS) == {n for n in CATALOGUE if n not in ("fake", "coco")}


def test_an_unpinned_folder_is_used_with_a_warning_that_says_so(tmp_path):
    bench = prepared_like(tmp_path)  # prepared before the catalogue pinned anything: no revision in its card
    said = []
    gymio.prepare_public(
        "mtvqa-vi",
        tmp_path / "rows.jsonl",
        revision="abc",
        expected_items=3,
        from_bench=bench.root,
        progress=said.append,
    )
    warning = next(s for s in said if "revision" in s)
    assert "unpinned" in warning and "abc" in warning and "prepare" in warning


# --- what the release check found in the import -----------------------------------------------------


def overflow_response():
    """What NeMo Gym 0.7.0's vllm_model makes of vLLM's 400 (the prompt and max_tokens exceed the context, or
    max_tokens is invalid): an empty completion cut "for length", no usage."""
    resp = gym_response("", cut=True)
    resp.pop("usage")
    return resp


def failed_response():
    resp = gym_response("")
    resp.update(status="failed", error={"code": "server_error", "message": "upstream died"}, output=[])
    return resp


def rewrite(path, n, response):
    lines = path.read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[n])
    row["response"] = response
    lines[n] = json.dumps(row, ensure_ascii=False)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_a_failed_model_call_is_no_answer_not_a_wrong_one(spell, tmp_path):
    """A rollout whose model call failed (vLLM's 400 turned into an empty completion, a response that says it
    failed) is what `vieval run` records for a failed call: an error, left out of the scores, and the run is
    incomplete. A real truncation with text stays an answer cut at max tokens, as in `vieval run`."""
    rows = gymio.export_rows(spell)
    rollouts = tmp_path / "rollouts.jsonl"
    write_rollouts(rollouts, rows, ANSWERS)
    rewrite(rollouts, 0, overflow_response())
    rewrite(rollouts, 1, failed_response())
    zeros = overflow_response()  # the same, with output [] and zero usage
    zeros.update(output=[], usage={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0})
    rewrite(rollouts, 2, zeros)
    cut = gym_response("mười", cut=True)  # a real truncation: text, and the tokens it took
    cut["usage"]["output_tokens"] = 128
    rewrite(rollouts, 3, cut)
    meta = gymio.import_rollouts(rollouts, tmp_path / "run")
    recs = [json.loads(x) for x in (tmp_path / "run" / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    for rec in recs[:3]:
        assert rec["prediction"] is None and rec["error"].startswith("nemo-gym: ") and rec["error_kind"]
    assert "context" in recs[0]["error"] and "upstream died" in recs[1]["error"]
    assert recs[3]["prediction"] == "mười" and recs[3]["finish_reason"] == "length" and recs[3]["error"] is None
    assert meta["status"] == "incomplete" and meta["counts"]["errors"] == 3 and "finished" not in meta
    assert "3 failed calls" in meta["reason"] and meta["summary"]["failed"] == 3
    b = score_run(tmp_path / "run")["benchmarks"][0]
    assert (b["errors"], b["answered"], b["status"]) == (3, len(rows) - 3, "incomplete")
    scores = [json.loads(x) for x in (tmp_path / "run" / "scores.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(s["fair"] is None and not s["answered"] for s in scores[:3])  # left out, not scored 0
    # The verifier says the same to Gym: no reward to count (masked), and why.
    for response in (overflow_response(), failed_response(), zeros):
        res = gymio.verify(rows[0]["vieval"], response)
        assert res["reward"] == 0.0 and res["mask_sample"] is True and res["error"]
    assert gymio.verify(rows[3]["vieval"], cut)["mask_sample"] is False
    assert gymio.verify(rows[0]["vieval"], gym_response(""))["mask_sample"] is False  # an empty answer is an answer


def test_import_force_moves_the_replaced_runs_review_and_job_aside(spell, tmp_path, capsys):
    """--force replaces a run's answers: a reader's verdicts and the last job's record were about the old ones,
    so they are moved aside under a timestamped name, and the import says so in one line."""
    rows = gymio.export_rows(spell)
    write_rollouts(tmp_path / "r.jsonl", rows, ANSWERS)
    run = tmp_path / "run"
    gymio.import_rollouts(tmp_path / "r.jsonl", run)
    review = {"format": 1, "verdicts": {"spell": {rows[0]["vieval"]["id"]: {"verdict": "dung", "note": ""}}}}
    (run / "review.json").write_text(json.dumps(review), encoding="utf-8")
    (run / "job.json").write_text(json.dumps({"id": "j1", "status": "done"}), encoding="utf-8")
    assert gymio.main(["import", str(tmp_path / "r.jsonl"), "--out", str(run), "--force"]) == 0
    out = capsys.readouterr().out
    assert f"spell: the benchmark folder the rows name, {spell.root.resolve()}" in out  # not --bench: said so
    assert not (run / "review.json").exists() and not (run / "job.json").exists()
    (moved_review,) = run.glob("review.replaced-*.json")
    (moved_job,) = run.glob("job.replaced-*.json")
    assert json.loads(moved_review.read_text(encoding="utf-8")) == review
    line = next(x for x in out.splitlines() if "moved aside" in x)
    assert moved_review.name in line and moved_job.name in line


def test_an_imported_run_json_is_the_one_vieval_run_writes_written_whole_under_the_lock(spell, tmp_path, capsys):
    """import-gym writes run.json with the schema of `vieval run` (format, status, counts, the generation
    settings, each benchmark's files and max tokens), atomically, holding the run folder's lock."""
    from vieval import fsio, sim
    from vieval.run import BENCH_KEYS, GENERATION_KEYS, run_benchmarks

    rows = gymio.export_rows(spell, structured=True, thinking=None)  # what a default `vieval run` asks
    write_rollouts(tmp_path / "r.jsonl", rows, ANSWERS)
    gymio.import_rollouts(tmp_path / "r.jsonl", tmp_path / "gym")
    srv = sim.start(sim.SimModel([spell]))
    try:
        run_benchmarks([spell], Endpoint(url=sim.url(srv)), tmp_path / "vieval", lang="vi", progress=lambda *_: None)
    finally:
        srv.shutdown()
        srv.server_close()
    gym = json.loads((tmp_path / "gym" / "run.json").read_text(encoding="utf-8"))
    ran = json.loads((tmp_path / "vieval" / "run.json").read_text(encoding="utf-8"))
    assert set(ran) - {"max_errors"} <= set(gym)
    assert gym["format"] == fsio.FORMAT and gym["status"] == "complete" and gym["counts"]["answered"] == len(rows)
    assert set(gym["generation"]) == set(GENERATION_KEYS)
    same = ("lang", "system", "extra_body", "so_style", "thinking", "thinking_budget", "temperature", "seed")
    assert {k: gym["generation"][k] for k in same} == {k: ran["generation"][k] for k in same}
    for key in BENCH_KEYS:
        assert gym["benchmarks"][0][key] == ran["benchmarks"][0][key], key
    assert not list((tmp_path / "gym").glob(".*.tmp"))  # written aside, then renamed
    other = {"host": "another-host", "pid": 1, "started": "2026-12-10T00:00:00+00:00", "command": "vieval run"}
    (tmp_path / "gym" / fsio.LOCK).write_text(json.dumps(other), encoding="utf-8")
    assert gymio.main(["import", str(tmp_path / "r.jsonl"), "--out", str(tmp_path / "gym"), "--force"]) == 2
    assert "in use by" in capsys.readouterr().err


def test_verify_refuses_a_response_that_is_not_a_responses_object(spell):
    task = gymio.export_rows(spell)[0]["vieval"]
    for bad in ("boom", ["x"], 3):
        with pytest.raises(TypeError, match="a Responses object"):
            gymio.verify(task, bad)
    nothing = gymio.verify(task, None)  # no response at all: no answer, as an import records it
    assert nothing["answer"] is None and nothing["mask_sample"] is True and "no response" in nothing["error"]


# --- a Gym row asks by default what a default `vieval run` asks ------------------------------------


def test_exported_rows_ask_what_a_default_vieval_run_asks_constraint_included(spell, tmp_path):
    """`vieval run` constrains closed answers unless told otherwise (run.resolve_so_style); the Gym export,
    on the command line and in the benchmarks' prepare scripts, does the same by default (it sent no
    constraint), and --no-structured is --so-style none."""
    from vieval.cli import main as cli
    from vieval.run import resolve_so_style

    assert resolve_so_style() == "structured" and resolve_so_style("none") == "none"
    with pytest.raises(ValueError):
        resolve_so_style("magic")
    default_run = Endpoint(url="http://x/v1", image_mode="file", so_style=resolve_so_style(), thinking=False)
    assert cli(["export-gym", "--bench", str(spell.root), "--out", str(tmp_path / "rows.jsonl")]) == 0
    rows = [json.loads(x) for x in (tmp_path / "rows.jsonl").read_text(encoding="utf-8").splitlines()]
    for row, item in zip(rows, spell.items(), strict=True):
        body = build_request(spell, item, default_run, "m", "vi")
        params = row["responses_create_params"]
        extra = json.loads((params.get("metadata") or {}).get("extra_body", "{}"))
        assert extra.get("structured_outputs") == body.get("structured_outputs")
        assert row["vieval"]["structured"] is True
    assert any(
        "structured_outputs" in json.loads(r["responses_create_params"]["metadata"].get("extra_body", "{}"))
        for r in rows
    )
    assert (
        cli(["export-gym", "--bench", str(spell.root), "--out", str(tmp_path / "free.jsonl"), "--no-structured"]) == 0
    )
    free = [json.loads(x) for x in (tmp_path / "free.jsonl").read_text(encoding="utf-8").splitlines()]
    assert not any("extra_body" in (r["responses_create_params"].get("metadata") or {}) for r in free)
    assert not any(r["vieval"]["structured"] for r in free)
    # gym/benchmarks/*/prepare.py: prepare_public resolves the same default, and takes structured=False
    bench = prepared_like(tmp_path)
    for structured, want in ((None, True), (False, False)):
        out = gymio.prepare_public(
            "mtvqa-vi",
            tmp_path / "p.jsonl",
            revision="abc",
            from_bench=bench.root,
            structured=structured,
            progress=lambda *_: None,
        )
        assert {json.loads(x)["vieval"]["structured"] for x in out.read_text(encoding="utf-8").splitlines()} == {want}


def test_a_gym_run_and_a_default_vieval_run_differ_only_in_what_the_contract_says(spell, tmp_path, capsys):
    """gym/README's step 4 compares a vieval run with the Gym run of the same model. Rows exported with the
    defaults ask what a default `vieval run` asks, constraint included; what still differs (thinking off in
    the rows, no switch in a default run) is said by compare, never silent."""
    from vieval import sim
    from vieval.cli import main as cli
    from vieval.report import load_run, setting_differences
    from vieval.run import run_benchmarks

    assert cli(["export-gym", "--bench", str(spell.root), "--out", str(tmp_path / "rows.jsonl")]) == 0
    rows = [json.loads(x) for x in (tmp_path / "rows.jsonl").read_text(encoding="utf-8").splitlines()]
    write_rollouts(tmp_path / "rollouts.jsonl", rows, ANSWERS)
    gymio.import_rollouts(tmp_path / "rollouts.jsonl", tmp_path / "gym")
    srv = sim.start(sim.SimModel([spell]))
    try:
        run_benchmarks([spell], Endpoint(url=sim.url(srv)), tmp_path / "vieval", lang="vi", progress=lambda *_: None)
    finally:
        srv.shutdown()
        srv.server_close()
    score_run(tmp_path / "gym")
    score_run(tmp_path / "vieval")
    assert setting_differences(load_run(tmp_path / "vieval"), load_run(tmp_path / "gym")) == [
        "thinking: not sent in vieval, off in gym"
    ]
    capsys.readouterr()
    assert cli(["compare", str(tmp_path / "vieval"), str(tmp_path / "gym")]) == 0
    assert "thinking: not sent in vieval, off in gym" in capsys.readouterr().err


# --- from the security review of this branch --------------------------------------------------------


def test_a_rollout_cannot_choose_which_file_is_read_as_the_split(spell, tmp_path):
    """A row's run.split names a split of the benchmark, never a path: '../other' would read any .jsonl file
    the user can read as the run's items."""
    rows = gymio.export_rows(spell)
    for bad in ("../other", "/tmp/x", "a/b", "..", ""):
        task = json.loads(json.dumps(rows[0]["vieval"]))
        task["run"]["split"] = bad
        if bad:
            with pytest.raises(ValueError, match=r"vieval\.run\.split"):
                gymio.check_task(task)
    (spell.root.parent / "other.jsonl").write_text(
        spell.split_file("test").read_text(encoding="utf-8"), encoding="utf-8"
    )
    for row in rows:
        row["vieval"]["run"]["split"] = "dev"  # a name, but not a split of this benchmark
    write_rollouts(tmp_path / "r.jsonl", rows, ANSWERS)
    with pytest.raises(ValueError, match="no split 'dev'"):
        gymio.import_rollouts(tmp_path / "r.jsonl", tmp_path / "run")


def test_an_import_moves_aside_a_review_left_in_its_folder_even_without_force(spell, tmp_path):
    rows = gymio.export_rows(spell)
    write_rollouts(tmp_path / "r.jsonl", rows, ANSWERS)
    run = tmp_path / "run"
    run.mkdir()
    (run / "review.json").write_text(json.dumps({"format": 1, "verdicts": {}}), encoding="utf-8")
    meta = gymio.import_rollouts(tmp_path / "r.jsonl", run)
    assert not (run / "review.json").exists() and meta["summary"]["moved_aside"][0].startswith("review.replaced-")


def test_a_failed_calls_message_is_kept_short_and_printable(spell):
    task = gymio.export_rows(spell)[0]["vieval"]
    resp = {"status": "failed", "error": {"code": "x\x1b[31m", "message": "upstream\n" + "y" * 2000}, "output": []}
    why = gymio.call_failure(resp)[1]
    assert why.isprintable() and len(why) < 400
    assert gymio.verify(task, resp)["error"] == why


def test_a_forced_import_cut_short_never_leaves_the_old_run_json_over_new_answers(spell, tmp_path, monkeypatch):
    from vieval import fsio

    rows = gymio.export_rows(spell)
    write_rollouts(tmp_path / "a.jsonl", rows, ANSWERS)
    write_rollouts(tmp_path / "b.jsonl", rows, ["Tôi không chắc"] * len(rows))
    gymio.import_rollouts(tmp_path / "a.jsonl", tmp_path / "run")

    def crash(path, obj):
        raise OSError("disk full")

    monkeypatch.setattr(fsio, "atomic_write_json", crash)  # dies right before the new run.json
    with pytest.raises(OSError):
        gymio.import_rollouts(tmp_path / "b.jsonl", tmp_path / "run", force=True)
    assert not (tmp_path / "run" / "run.json").exists()  # not the old one: its counts and status are gone
    with pytest.raises(ValueError, match="already holds a run"):  # the answers are there: --force again
        gymio.import_rollouts(tmp_path / "b.jsonl", tmp_path / "run")


@pytest.mark.parametrize("error", [[], False, 0, "", {}, None])
def test_an_empty_error_field_is_no_failure(spell, error):
    resp = gym_response("")
    resp["error"] = error
    assert gymio.call_failure(resp) is None
    assert gymio.verify(gymio.export_rows(spell)[0]["vieval"], resp)["mask_sample"] is False
