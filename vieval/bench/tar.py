"""NVIDIA's TAR traffic-anomaly video QA as one benchmark among the others.

Every input is in TAR-Bench's test format ({"format": "tao-vl-reason-v1.0", "items": [...]}):
- a held-out dev set built from TAR's training annotations, with answers: scored;
- TAR-Bench's test file, or a translation of it that keeps the English question beside the
  translated one (``question`` and ``question_en``). Where its answers are empty (TAR-Bench
  withheld them until its challenge ended), the benchmark is unscored ("references": "withheld"):
  a run measures what needs no reference, and a native reader judges the answers.
Videos stay where they are: the card's ``media_root`` points at the folder TAR's ``video_id``
paths resolve under, and the clips cross an air gap once, separately.

Questions. TAR's questions carry their own answer instruction ("Answer with Yes or No.", "Answer
with a single letter.", and its translation): they are sent as given (the card's templates are
"{question}"), never with vieval's instruction added on top. Bare questions (no instruction line)
get vieval's templates.

Languages. ``lang="vi"`` takes each question from ``questions`` (a {item_index: text} map), else
from the file's own translation; an item with neither stays English (its ``lang`` is "en"), and a
run asks it in English. ``lang="en"`` takes the English question. A translated item keeps
``question_en``, so a run in English asks the same items in English.

References. Closed tasks need no translation: bcq -> yes_no ("Có" or "Yes"), mcq -> choice (the
letter), temporal_localization -> temporal (a {"start", "end"} span). An open-ended reference must
be in the language the item is asked in: ``references`` (a {item_index: text} map) supplies a
translation; an item asked in Vietnamese with only TAR's English reference is left unscored, since
token overlap between two languages measures nothing.

The seven open-ended tasks map to open (token F1 here; TAR's official metric is BERTScore, which
needs a model: keep the TAR scorer for numbers comparable with TAR's leaderboard).
Standard library only.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from ..data import AS_GIVEN, TASKS, Benchmark, write_benchmark

OPTION = re.compile(r"(?m)^\(?([A-D])[).:]\s+(.+?)\s*$")
YES_NO = {"vi": {"yes": "Có", "no": "Không"}, "en": {"yes": "Yes", "no": "No"}}
VERDICT = re.compile(r"(?i)^\s*(yes|no)\b")
# An mcq reference's letter: "B", "b)", "(B) ...", "B) ...", "B. ...", "B: ...". Never a word's first letter: in
# "A truck" (option B's text) or "Answer: B", the A is not the answer. TAR's own scorer refuses those too.
LETTER = re.compile(r"^\(?([A-Za-z])(?:\)|[.:](?=\s|$)|$)")
OPEN = (
    "bcq_openended",
    "mcq_openended",
    "open_qa",
    "causal_linkage",
    "scene_description",
    "temporal_description",
    "video_summarization",
)


def _load_map(path) -> dict:
    found = json.loads(Path(path).read_text(encoding="utf-8")) if path else {}
    if not isinstance(found, dict):
        raise ValueError(f"{path}: a JSON object of item_index: text is expected")
    return found


def _text(value) -> str | None:
    """A question or reference given as text; None when it is missing or blank (an item a translator skipped)."""
    return value if isinstance(value, str) and value.strip() else None


def _items(doc, gt_json) -> list[dict]:
    """The file's items, once each names its index, a question and a clip; else ValueError naming the item."""
    if not isinstance(doc, dict) or not isinstance(doc.get("items"), list):
        raise ValueError(
            f'{gt_json}: not a file in TAR-Bench\'s test format ({{"format": "tao-vl-reason-v1.0", "items": [...]}})'
        )
    if not doc["items"]:
        raise ValueError(f"{gt_json}: no items: nothing to convert")
    for n, it in enumerate(doc["items"], 1):
        if not isinstance(it, dict) or it.get("item_index") in (None, ""):
            raise ValueError(f"{gt_json}: item {n}: no item_index")
        if _text(it.get("question")) is None and _text(it.get("question_en")) is None:
            raise ValueError(f"{it['item_index']}: no question")
        if _text(it.get("video_id")) is None:  # else a video question asked without its video
            raise ValueError(f"{it['item_index']}: no video_id: every TAR item is a question about a clip")
    return doc["items"]


def instruction(question: str) -> str | None:
    """The answer instruction a TAR question ends with, if any: the last line, when the question
    still has two lines or more once its options are taken out, and that line asks nothing."""
    lines = [x.strip() for x in OPTION.sub("", question).split("\n") if x.strip()]
    return lines[-1] if len(lines) >= 2 and not lines[-1].endswith("?") else None


def convert(
    item: dict,
    question: str,
    reference: str | None,
    lang: str,
    as_given: bool = False,
    split: str = "dev",
    question_en: str | None = None,
    scored_open: bool = True,
) -> dict:
    """One TAR item in vieval's format. ``lang`` is the language of ``question``; an empty answer
    gives an item without a reference. ``scored_open`` False leaves an open item without one."""
    task = item["task_type"]
    out = {
        "id": f"tar/{split}/{item['item_index']}",
        "lang": lang,
        "video": item["video_id"],
        "meta": {"task_type": task, "video_id": item["video_id"], "question_lang": lang},
    }
    if question_en and lang != "en":
        out["question_en"] = question_en
    answer = str(item.get("answer") or "").strip()
    if task == "bcq":
        m = VERDICT.match(answer)
        if answer and not m:
            raise ValueError(f"{item['item_index']}: a bcq answer that is not yes or no: {answer[:40]!r}")
        out.update(
            task="yes_no", question=question, answers=[YES_NO.get(lang, YES_NO["en"])[m.group(1).lower()]] if m else []
        )
    elif task == "mcq":
        choices = dict(OPTION.findall(question))
        stem = question if as_given else OPTION.sub("", question).strip()
        letter = LETTER.match(answer)
        if answer and not letter:
            raise ValueError(
                f"{item['item_index']}: an mcq answer that does not start with its option letter: {answer[:40]!r}"
            )
        out.update(task="choice", question=stem, choices=choices, answers=[letter.group(1).upper()] if letter else [])
    elif task == "temporal_localization":
        out.update(task="temporal", question=question, answers=[answer] if answer else [])
    elif task in OPEN:
        ref = reference or (answer if scored_open else "")
        out.update(task="open", question=question, answers=[ref] if ref else [])
    else:
        raise ValueError(f"unknown TAR task {task!r}")
    return out


def from_tar(
    gt_json,
    out,
    questions=None,
    references=None,
    videos=None,
    lang: str = "vi",
    split: str | None = None,
    name: str | None = None,
    title: str | None = None,
    prompts: str = "auto",
) -> Benchmark:
    """A benchmark folder from a TAR file. ``prompts``: "auto" (as given when the questions carry
    an answer instruction), "as-given" or "vieval" (vieval's templates around bare questions)."""
    if prompts not in ("auto", "as-given", "vieval"):
        raise ValueError("prompts must be auto, as-given or vieval")
    doc = json.loads(Path(gt_json).read_text(encoding="utf-8"))
    found = _items(doc, gt_json)
    meta = doc["metadata"] if isinstance(doc.get("metadata"), dict) else {}
    split = split or ("test" if meta.get("task") == "tar_test" else "dev")
    qmap, rmap = _load_map(questions), _load_map(references)
    plan = []
    for it in found:
        idx = str(it["item_index"])  # a map's keys are JSON text, whatever type the file's index has
        english = _text(it.get("question_en")) or it["question"]  # TAR's own question is English
        translated = _text(qmap.get(idx))
        if lang == "en":
            text, item_lang = translated or english, "en"
        elif translated:
            text, item_lang = translated, lang
        elif "question_en" in it and _text(it.get("question")):  # a translated file: question beside question_en
            text, item_lang = it["question"], lang
        else:  # no translation, or a blank one: the item stays English
            text, item_lang = english, "en"
        plan.append((it, text, item_lang, english))
    as_given = prompts == "as-given" or (prompts == "auto" and any(instruction(t) for _, t, _, _ in plan))
    items = []
    for it, text, item_lang, english in plan:
        # An open reference counts only in the language the item is asked in: TAR's own (English)
        # reference for an item asked in English, or a translated one from the map.
        asked_in_english = item_lang == "en" and (as_given or lang == "en")
        items.append(
            convert(
                it,
                text,
                _text(rmap.get(str(it["item_index"]))),
                item_lang,
                as_given,
                split,
                question_en=english if item_lang != "en" else None,
                scored_open=asked_in_english,
            )
        )
    with_ref = sum(bool(i["answers"]) for i in items)
    out = Path(out)
    source = (
        "NVIDIA PhysicalAI-Traffic-Anomaly-Reasoning, TAR-Bench test set"
        if split == "test"
        else "NVIDIA PhysicalAI-Traffic-Anomaly-Reasoning, held-out dev set from its training annotations"
    )
    card: dict[str, Any] = {
        "name": name or out.name,
        "title": title or f"TAR {split} set ({lang})",
        "lang": lang,
        "source": source + " (https://huggingface.co/datasets/nvidia/PhysicalAI-Traffic-Anomaly-Reasoning)",
        "licence": "CC-BY-4.0 (annotations); each video source keeps its own licence and terms",
        "metrics": ["f1", "exact", "contains"],
        "primary": "f1",
        "max_tokens": {"open": 1024},
        "official": "TAR's evaluate.py: accuracy for bcq/mcq, mean IoU for temporal localization, "
        "BERTScore F1 (roberta-large, English) for open-ended tasks.",
        "notes": "Open-ended items are scored with token F1 here; use the TAR scorer for BERTScore.",
    }
    if as_given:
        card["prompts"] = {lg: {task: AS_GIVEN for task in TASKS} for lg in sorted({lang, "en"})}
        card["notes"] += " Questions carry TAR's own answer instructions and are sent as given."
    if with_ref == 0:
        card["references"] = "withheld"
        card["notes"] += (
            " References are withheld: the benchmark is unscored; a run measures what needs no "
            "reference and a native reader judges the answers."
        )
    elif with_ref < len(items):
        card["references"] = "partial"
        card["notes"] += (
            f" {len(items) - with_ref} items have no reference in the language they are asked in: "
            "they are measured, not scored."
        )
    if isinstance(meta.get("translation"), dict):
        card["translation"] = meta["translation"]
    if videos:
        out.mkdir(parents=True, exist_ok=True)
        card["media_root"] = os.path.relpath(Path(videos).resolve(), out.resolve())
    return write_benchmark(out, card, {split: items})
