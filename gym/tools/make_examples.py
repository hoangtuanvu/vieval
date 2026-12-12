"""Write the synthetic files gym/ commits, so they can be regenerated rather than hand-edited:

  gym/benchmarks/<name>/data/example.jsonl                  a few rows per benchmark
  gym/resources_servers/vieval_vqa/data/example.jsonl       two rows of each benchmark
  gym/resources_servers/vieval_vqa/tests/verifier_cases.jsonl   the verifier fixture

Every row comes from ``vieval.gymio.export_rows`` on a throwaway benchmark folder whose card copies the
real benchmark's scoring fields and prompts (vieval/bench CATALOGUE), so the rows exercise the scoring
each benchmark uses, asked the way gym/benchmarks/*/prepare.py ask (closed answers constrained, as a default
``vieval run``). Questions and answers are made up; images are one-colour PNGs (vieval.run.solid_png) sent
as data: URLs. No benchmark data. The files carry no vieval version, so a version bump leaves them current.

    python3 gym/tools/make_examples.py           # rewrite the files
    python3 gym/tools/make_examples.py --check   # exit 1 when a committed file differs
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import unicodedata
from pathlib import Path

GYM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GYM.parent))

from vieval import gymio  # noqa: E402
from vieval.bench import CATALOGUE  # noqa: E402
from vieval.data import write_benchmark  # noqa: E402
from vieval.run import solid_png  # noqa: E402

SERVER = GYM / "resources_servers" / "vieval_vqa"
CARD_KEYS = (
    "lang",
    "metrics",
    "primary",
    "primary_by_task",
    "official_metric",
    "official_level",
    "fair_level",
    "prompts",
    "max_tokens",
)
EXAM = "Hãy trả lời câu hỏi trắc nghiệm trong hình và ghi chữ cái của đáp án trong dấu ngoặc nhọn, ví dụ: {A}."
LETTERS = {"A": "", "B": "", "C": "", "D": ""}

# Gym benchmark -> (vieval benchmark whose scoring the rows copy, split, made-up items)
BENCHMARKS = {
    "mtvqa_vi": (
        "mtvqa-vi",
        "test",
        [
            {"task": "short", "question": "Tên cửa hàng trên biển hiệu là gì?", "answers": ["Tiệm Bánh Hoà Bình"]},
            {"task": "short", "question": "Một ly cà phê sữa giá bao nhiêu?", "answers": ["25.000 đồng"]},
            {"task": "short", "question": "Số điện thoại trên tấm biển là gì?", "answers": ["0912 345 678"]},
        ],
    ),
    "viinfographicvqa": (
        "viinfographicvqa",
        "single_test",
        [
            {
                "task": "short",
                "question": "Theo biểu đồ, tỉnh nào có lượng mưa cao nhất trong tuần?",
                "answers": ["Thừa Thiên Huế"],
            },
            {
                "task": "short",
                "question": "Có bao nhiêu ca khám bệnh được ghi nhận trong tháng ba?",
                "answers": ["1.250 ca"],
            },
            {"task": "short", "question": "Chủ đề của bản tin là gì?", "answers": ["phòng chống sốt xuất huyết"]},
        ],
    ),
    "vmmu": (
        "vmmu",
        "full_vqa",
        [
            {"task": "choice", "question": EXAM, "choices": LETTERS, "answers": ["C"]},
            {"task": "choice", "question": EXAM, "choices": LETTERS, "answers": ["A"]},
            {"task": "choice", "question": EXAM, "choices": LETTERS, "answers": ["D"]},
        ],
    ),
    "openvivqa_dev": (
        "openvivqa-dev",
        "dev",
        [
            {
                "task": "open",
                "question": "người đàn ông đang làm gì trên vỉa hè ?",
                "answers": ["người đàn ông đang bán hoa quả trên vỉa hè"],
            },
            {"task": "open", "question": "chiếc xe máy màu gì ?", "answers": ["chiếc xe máy màu đỏ"]},
            {"task": "open", "question": "có bao nhiêu người đang ngồi trong quán ?", "answers": ["có ba người"]},
        ],
    ),
}
COLOURS = [(200, 40, 40), (40, 160, 60), (40, 70, 200), (220, 180, 30)]


def synthetic_bench(root: Path, name: str, split: str, items: list[dict], card: dict):
    """A throwaway benchmark folder: the given card, one 8x8 one-colour PNG per item."""
    (root / "media").mkdir(parents=True, exist_ok=True)
    rows = []
    for n, it in enumerate(items, 1):
        rel = f"media/{n:04d}.png"
        (root / rel).write_bytes(solid_png(COLOURS[(n - 1) % len(COLOURS)], size=8))
        rows.append({"id": f"{name}/{split}/{n:04d}", "lang": "vi", "image": rel, "meta": {}, **it})
    card = {
        "name": name,
        "title": f"{name} (synthetic)",
        "licence": "CC0-1.0",
        "source": "made up by gym/tools/make_examples.py",
        **card,
    }
    return write_benchmark(root, card, {split: rows})


def rows_for(tmp: Path, name: str, split: str, items: list[dict], card: dict, **export) -> list[dict]:
    """Rows as prepare.py ships them, without the exporting vieval's version (it would make every
    committed file stale at each release)."""
    bench = synthetic_bench(tmp / name, name, split, items, card)
    export.setdefault("structured", gymio.structured_default())
    rows = gymio.export_rows(bench, split, media="data", record_path=False, **export)
    for row in rows:
        row["vieval"]["run"].pop("vieval", None)
    return rows


def catalogue_card(vieval_name: str) -> dict:
    spec = CATALOGUE[vieval_name]
    return {k: spec[k] for k in CARD_KEYS if k in spec}


def response(text: str | None, reasoning: str | None = None) -> dict:
    """A Responses object as Gym's vllm_model returns it: an optional reasoning item, then the message."""
    output = []
    if reasoning is not None:
        output.append(
            {"id": "fixture_reasoning", "type": "reasoning", "summary": [{"type": "summary_text", "text": reasoning}]}
        )
    if text is not None:
        output.append(
            {
                "id": "fixture_message",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        )
    return {
        "id": "fixture_response",
        "created_at": 0,
        "model": "fixture",
        "object": "response",
        "output": output,
        "parallel_tool_calls": False,
        "tool_choice": "none",
        "tools": [],
    }


def fixture_cases(tmp: Path) -> list[dict]:
    """The verifier fixture: Vietnamese spelling variants that must score 1, wrong or empty or
    wrong-language answers that must score 0, and requests the verifier must refuse."""
    exact = {"lang": "vi", "metrics": ["exact", "f1"], "primary": "exact"}
    short = rows_for(
        tmp,
        "fixture-short",
        "test",
        [
            {"task": "short", "question": "Thành phố trên tấm bản đồ là gì?", "answers": ["Hà Nội"]},
            {"task": "short", "question": "Tỉnh nào được ghi trên biển?", "answers": ["Hòa Bình"]},
            {"task": "short", "question": "Ngành học trên tấm bằng là gì?", "answers": ["kỹ thuật"]},
            {"task": "short", "question": "Có bao nhiêu quả táo?", "answers": ["11"]},
            {"task": "short", "question": "Chiếc xe màu gì?", "answers": ["màu đỏ"]},
            {"task": "short", "question": "Tên môn học là gì?", "answers": ["xã hội"]},
        ],
        exact,
    )
    mtvqa = rows_for(
        tmp,
        "fixture-mtvqa",
        "test",
        [
            {"task": "short", "question": "Giá trên bảng là bao nhiêu?", "answers": ["50.000"]},
        ],
        catalogue_card("mtvqa-vi"),
    )
    closed = rows_for(
        tmp,
        "fixture-closed",
        "test",
        [
            {"task": "yes_no", "question": "Đèn giao thông có đang bật màu xanh không?", "answers": ["Không"]},
            {
                "task": "choice",
                "question": "Biển báo trong ảnh là biển gì?",
                "answers": ["B"],
                "choices": {"A": "Biển cấm", "B": "Biển nguy hiểm", "C": "Biển hiệu lệnh", "D": "Biển chỉ dẫn"},
            },
        ],
        exact,
    )
    rows = {r["vieval"]["references"][0]: r for r in short + mtvqa + closed}
    for r in rows.values():
        r["vieval"].pop("run", None)  # provenance is the importer's, not the verifier's

    def case(name, kind, ref, answer=None, *, reasoning=None, expect=None, error=None, mutate=None):
        request = json.loads(json.dumps(rows[ref]))
        request["response"] = response(answer, reasoning)
        if mutate:
            mutate(request)
        out = {"name": name, "kind": kind, "request": request}
        out.update({"expected_error": error} if kind == "malformed" else {"expected_reward": expect})
        return out

    def drop(key):
        return lambda r: r.pop(key)

    def set_field(path, value):
        def go(r):
            node = r
            for k in path[:-1]:
                node = node[k]
            node[path[-1]] = value

        return go

    return [
        case("exact answer", "full_reward", "Hà Nội", "Hà Nội", expect=1.0),
        case(
            "NFD answer to an NFC reference",
            "full_reward",
            "Hà Nội",
            unicodedata.normalize("NFD", "Hà Nội"),
            expect=1.0,
        ),
        case("tone placement: hoà for hòa", "full_reward", "Hòa Bình", "Hoà Bình", expect=1.0),
        case("i/y spelling: kĩ for kỹ", "full_reward", "kỹ thuật", "kĩ thuật", expect=1.0),
        case("number words: mười một for 11", "full_reward", "11", "mười một", expect=1.0),
        case("'không đúng' reads as no", "full_reward", "Không", "Điều này không đúng.", expect=1.0),
        case("'Đáp án: B' reads as B", "full_reward", "B", "Đáp án: B", expect=1.0),
        case(
            "MTVQA reference with a dot: fair 1 (its official scorer gives 0)",
            "full_reward",
            "50.000",
            "50.000",
            expect=1.0,
        ),
        case(
            "reasoning and a think block are not the answer",
            "full_reward",
            "Hà Nội",
            "<think>Bản đồ ghi Hà Nội.</think>Hà Nội",
            reasoning="Tôi nhìn bản đồ.",
            expect=1.0,
        ),
        case("wrong answer", "zero_reward", "Hà Nội", "Đà Nẵng", expect=0.0),
        case("empty answer", "zero_reward", "Hà Nội", "", expect=0.0),
        case("no assistant message", "zero_reward", "Hà Nội", None, reasoning="Tôi không chắc.", expect=0.0),
        case("English answer (vi_fidelity 0)", "zero_reward", "màu đỏ", "The car is red.", expect=0.0),
        case("Han characters leak in (vi_fidelity 0)", "zero_reward", "Hà Nội", "Hà Nội 河内", expect=0.0),
        case("no diacritics: 0 (the fold diagnostic is 1)", "zero_reward", "xã hội", "xa hoi", expect=0.0),
        case("missing response", "malformed", "Hà Nội", "Hà Nội", error="response", mutate=drop("response")),
        case("missing vieval block", "malformed", "Hà Nội", "Hà Nội", error="vieval", mutate=drop("vieval")),
        case(
            "unknown task",
            "malformed",
            "Hà Nội",
            "Hà Nội",
            error="vieval.task",
            mutate=set_field(["vieval", "task"], "essay"),
        ),
        case(
            "choice item without options",
            "malformed",
            "B",
            "B",
            error="needs its options",
            mutate=set_field(["vieval", "choices"], None),
        ),
        case(
            "fold as the fair level",
            "malformed",
            "Hà Nội",
            "Hà Nội",
            error="fair_level",
            mutate=set_field(["vieval", "scoring", "fair_level"], "fold"),
        ),
        case(
            "contains as the primary metric",
            "malformed",
            "Hà Nội",
            "Hà Nội",
            error="never a reward",
            mutate=lambda r: r["vieval"]["scoring"].update(metrics=["contains", "exact"], primary="contains"),
        ),
    ]


def render(rows) -> str:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=False) + "\n" for r in rows)


def build() -> dict[Path, str]:
    files = {}
    server_rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for gym_name, (vieval_name, split, items) in BENCHMARKS.items():
            rows = rows_for(tmp, f"{vieval_name}-example", split, items, catalogue_card(vieval_name))
            files[GYM / "benchmarks" / gym_name / "data" / "example.jsonl"] = render(rows)
            server_rows += rows[:2]
        files[SERVER / "data" / "example.jsonl"] = render(server_rows)
        files[SERVER / "tests" / "verifier_cases.jsonl"] = "".join(
            json.dumps(c, ensure_ascii=False, sort_keys=True) + "\n" for c in fixture_cases(tmp)
        )
    return files


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Write gym/'s synthetic example rows and verifier fixture.")
    p.add_argument("--check", action="store_true", help="exit 1 when a committed file differs, write nothing")
    a = p.parse_args(argv)
    stale = []
    for path, text in build().items():
        current = path.read_text(encoding="utf-8") if path.exists() else None
        if current == text:
            continue
        stale.append(path)
        if not a.check:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
    for path in stale:
        print(f"{'differs' if a.check else 'wrote'}: {path.relative_to(GYM.parent)}")
    return 1 if a.check and stale else 0


if __name__ == "__main__":
    raise SystemExit(main())
