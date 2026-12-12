"""NeMo Gym and vieval: Gym task rows from a benchmark folder, vieval's scoring of a Gym answer, and Gym
rollouts back into a vieval run folder. Standard library only.

    python -m vieval.gymio export --bench bench/mtvqa-vi --out mtvqa_vi.jsonl --limit 500
    python -m vieval.gymio import results/rollouts.jsonl --out runs/my-model-gym

A row asks exactly what a vieval run asks: the item's images (``input_image`` parts) and its video (one
``input_video`` part, which Gym's vllm_model sends to vLLM as the ``video_url`` part ``vieval run`` sends), then
vieval's own prompt for the task, at temperature 0 with the card's max tokens. It also carries everything
scoring needs, so the Gym verifier (gym/resources_servers/vieval_vqa) reads no benchmark folder:

    {"responses_create_params": {"input": [...], "temperature": 0.0, "max_output_tokens": 128, ...},
     "vieval": {"benchmark", "id", "task", "lang", "question", "references", "choices",
                "scoring": {"metrics", "primary", "primary_by_task", "official_metric",
                            "official_level", "fair_level", "references"},
                "structured", "run": {"split", "limit", "seed", "lang", "bench_path", ...}}}

Scoring goes through ``vieval.score.score_item``, so a Gym reward is the number vieval reports. Reward modes:

    eval      the fair primary score, vieval's ``fair`` (the default);
    official  the benchmark's official scorer as written, vieval's ``official`` (``fair`` when the item
              has no official score);
    train     the fair score of a metric that never pays for containment: the card's primary, or its
              first other string metric when the primary is ``substring`` (MTVQA's own rule; a model
              paid for containment learns to ramble).

``contains`` is never a reward in any mode: a row whose item would be scored on it is refused.
``fold`` (diacritics stripped) is a diagnostic in every mode and never part of a reward: a model paid
for it learns to drop diacritics.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NoReturn

from . import __version__
from .data import CARD, CLOSED, REFERENCES, TASKS, Benchmark, load_benchmark, sha256
from .metrics import OFFICIAL, OFFICIAL_CHOICE, STRING_METRICS, choice_letter, ladder, yes_no
from .run import MAX_BASE64, complies, constraint, media_part, split_thinking
from .score import primary_metric, score_item
from .text import LEVELS, answer_language

ROW_KEY = "vieval"  # the block a Gym row carries for the verifier
REWARD_MODES = ("eval", "official", "train")
COMPONENTS = ("accuracy_fair", "accuracy_official", "vi_fidelity", "format_ok")
CONTAINMENT = frozenset({"contains", "substring"})  # pay an answer that merely holds the reference
METRICS = frozenset(STRING_METRICS) | {"accuracy", "bleu", "iou"}
MEDIA = ("file", "data")
THINKING_BUDGET = 2048  # vieval.run.Endpoint's thinking_budget: added when thinking is on
SOURCE = "nemo-gym"


# --- export: benchmark items -> Gym rows ----------------------------------------------------------


def task_fields(bench: Benchmark, item: dict, run_lang: str | None = None, structured: bool = False) -> dict:
    """What the verifier needs to score one item: the item, the language it is asked in, and the card's
    scoring fields."""
    card = bench.card
    # Option texts as text, the way vieval's scoring reads them (vieval.text.normalize): a maths exam's 5 is
    # "5", an option without a text is empty. The verifier takes text only.
    choices = {str(k): "" if v is None else str(v) for k, v in item["choices"].items()} if item.get("choices") else None
    return {
        "benchmark": bench.name,
        "id": str(item["id"]),
        "task": item.get("task", "short"),
        "lang": bench.ask_lang(item, run_lang),
        "question": str(item.get("question", "")),
        "references": [str(a) for a in item.get("answers") or []],
        "choices": choices,
        "scoring": {
            "metrics": bench.metrics,
            "primary": bench.primary,
            "primary_by_task": dict(card.get("primary_by_task") or {}) or None,
            "official_metric": card.get("official_metric"),
            "official_level": card.get("official_level", "basic"),
            "fair_level": card.get("fair_level", "number"),
            "references": bench.references,
        },
        "structured": bool(structured),
    }


def media_url(bench: Benchmark, rel: str, kind: str = "image", media: str = "file") -> str:
    """An item's image or video the way vieval sends it: a file:// URL that the server reads itself (vLLM
    needs ``--allowed-local-media-path`` above it), or the file's bytes in a data: URL. As in ``vieval run``,
    a file over the base64 cap (32 MB) is refused in data mode (``vieval.run.MediaTooLarge``)."""
    if media not in MEDIA:
        raise ValueError(f"media must be one of {MEDIA}, not {media!r}")
    if kind not in ("image", "video"):
        raise ValueError(f"kind must be image or video, not {kind!r}")
    mode = "file" if media == "file" else "base64"
    part = media_part(bench.media_path(rel), kind, mode, rel=rel, max_base64=MAX_BASE64)
    return part[f"{kind}_url"]["url"]


def image_url(bench: Benchmark, rel: str, media: str = "file") -> str:
    """An item's image, as ``media_url`` gives it."""
    return media_url(bench, rel, "image", media)


def build_row(
    bench: Benchmark,
    item: dict,
    *,
    run_lang: str | None = "vi",
    media: str = "file",
    thinking: bool | None = False,
    structured: bool = False,
    temperature: float = 0.0,
    system: str | None = None,
    run: dict | None = None,
) -> dict:
    """One Gym row: the request vieval's run would send, as Responses input, plus the scoring fields.

    The content parts come in ``vieval run``'s order: the images (``input_image``), the video (one
    ``input_video`` part with a ``video_url``; NeMo Gym 0.7.0's vllm_model turns it into the chat
    ``video_url`` part, and vLLM picks the frames as it does for ``vieval run``), then the prompt.

    ``thinking`` False or True travels as ``chat_template_kwargs`` in the request metadata, where Gym's
    vllm_model merges it into the vLLM request; None sends nothing. ``structured`` adds vieval's constraint
    for closed answers: a choice list in ``metadata.extra_body`` (vLLM's structured outputs), a JSON
    schema as ``text.format`` for time spans.
    """
    task = task_fields(bench, item, run_lang, structured)
    images = item.get("image") or []
    images = [images] if isinstance(images, str) else list(images)
    content: list[dict[str, Any]] = [
        {"type": "input_image", "image_url": media_url(bench, rel, "image", media), "detail": "auto"} for rel in images
    ]
    if item.get("video"):
        content.append({"type": "input_video", "video_url": media_url(bench, item["video"], "video", media)})
    content.append({"type": "input_text", "text": bench.prompt(item, run_lang)})
    messages: list[dict[str, Any]] = [{"role": "system", "type": "message", "content": system}] if system else []
    messages.append({"role": "user", "type": "message", "content": content})
    params: dict[str, Any] = {
        "input": messages,
        "temperature": temperature,
        "max_output_tokens": bench.max_tokens(item) + (THINKING_BUDGET if thinking else 0),
    }
    metadata = {}
    if thinking is not None:
        metadata["chat_template_kwargs"] = json.dumps({"enable_thinking": bool(thinking)})
    rule = constraint(item, task["lang"]) if structured else None
    if rule:
        kind, value = rule
        if kind == "choice":
            metadata["extra_body"] = json.dumps({"structured_outputs": {"choice": value}}, ensure_ascii=False)
        else:
            params["text"] = {"format": {"type": "json_schema", "name": "answer", "schema": value}}
    if metadata:
        params["metadata"] = metadata
    if run is not None:
        task["run"] = dict(run)
    return {"responses_create_params": params, ROW_KEY: task}


def missing_media(bench: Benchmark, item: dict) -> list[str]:
    """The item's images and clip whose files are not there. A path that leaves the media folder raises
    ValueError, as everywhere else."""
    rels = item.get("image") or []
    rels = [rels] if isinstance(rels, str) else list(rels)
    if item.get("video"):
        rels.append(item["video"])
    return [str(rel) for rel in rels if not bench.media_path(rel).is_file()]


def export_rows(
    bench: Benchmark,
    split: str | None = None,
    limit: int | None = None,
    seed: int = 2026,
    *,
    run_lang: str | None = "vi",
    media: str = "file",
    thinking: bool | None = False,
    structured: bool = False,
    temperature: float = 0.0,
    system: str | None = None,
    record_path: bool = True,
    left_out: list | None = None,
) -> list[dict]:
    """Every item of a split as Gym rows; with ``limit``, vieval's own seeded subset (the one ``vieval run
    --limit`` asks), so an imported Gym run scores exactly those items.

    An item whose image or clip is missing gets no row: NeMo Gym 0.7.0 stops a whole ``gym eval run`` at the
    first row the model server fails, and a missing file cannot go inline. Its (benchmark, id, path) is
    appended to ``left_out``; the import counts the item as unanswered.

    A row the verifier would refuse (``check_task``: a limit under 1, a split's name, ``contains`` or ``fold`` in
    a reward, a choice item without options) raises ValueError naming the item and the field: ``gym env
    validate`` checks task_data.py's schema alone, so such a row would pass it and stop the run at /verify."""
    if (bench.card.get("prepared_from") or {}).get("media") is False:
        raise ValueError(f"{bench.name} was prepared text-only: prepare it again with its images to export it")
    split = split or bench.default_split()
    items = bench.items(split, limit=limit, seed=seed)
    card = bench.root / CARD
    run = {
        "split": split,
        "limit": limit,
        "seed": seed,
        "lang": run_lang,
        "media": media,
        "thinking": thinking,
        "temperature": temperature,
        "vieval": __version__,
        "card_sha256": sha256(card) if card.exists() else None,
    }
    if record_path:
        run["bench_path"] = str(bench.root.resolve())
    rows = []
    for it in items:
        gone = missing_media(bench, it)
        if gone:
            if left_out is not None:
                left_out.append((bench.name, str(it["id"]), gone[0]))
            continue
        row = build_row(
            bench,
            it,
            run_lang=run_lang,
            media=media,
            thinking=thinking,
            structured=structured,
            temperature=temperature,
            system=system,
            run=run,
        )
        try:
            check_task(row[ROW_KEY])
        except ValueError as e:
            raise ValueError(f"{bench.name}, item {it['id']}: the verifier would refuse its row: {e}") from None
        rows.append(row)
    return rows


def left_out_note(left_out: list) -> str:
    """One line on the items an export left out because their media is missing."""
    names = ", ".join(sorted({b for b, _, _ in left_out}))
    return (
        f"left out {len(left_out)} items whose media is missing ({names}; first: {left_out[0][2]}): NeMo Gym 0.7.0 "
        f"stops a whole run at the first row the model server fails, and `import-gym` counts them as unanswered"
    )


def write_rows(path, rows) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):  # a failed write (path is a folder, a full disk) leaves no rows behind
            tmp.unlink(missing_ok=True)
        raise
    return len(rows)


def prepare_public(
    name: str,
    output,
    *,
    revision: str,
    expected_items: int | None = None,
    from_bench=None,
    bench_dir=None,
    limit: int | None = None,
    seed: int = 2026,
    media: str = "file",
    thinking: bool | None = False,
    structured: bool | None = None,
    run_lang: str = "vi",
    progress=print,
) -> Path:
    """Gym rows for one of vieval's public benchmarks (vieval/bench CATALOGUE); returns ``output``.

    Without ``from_bench``, vieval's own preparation runs into ``bench_dir`` (default: ``vieval/<name>``
    beside ``output``) pinned to ``revision``: it needs network to Hugging Face and vieval's prepare
    extra (datasets, pillow, huggingface_hub). ``from_bench`` takes a folder ``vieval prepare`` already
    wrote instead: it must hold this benchmark, from this dataset, at this revision when its card
    records one. ``expected_items`` checks the split's size, so a changed dataset cannot slip through.
    ``structured`` None constrains closed answers as a default ``vieval run`` does (``structured_default``)."""
    from .bench import CATALOGUE, prepare_coco_json, prepare_hf

    spec = CATALOGUE[name]
    if from_bench:
        bench = load_benchmark(from_bench)
        made = bench.card.get("prepared_from") or {}
        if bench.name != spec["name"] or made.get("hf_id") != spec["hf_id"]:
            raise ValueError(
                f"{from_bench} holds {bench.name!r} from {made.get('hf_id')!r}, "
                f"not {spec['name']!r} from {spec['hf_id']!r}"
            )
        if made.get("media") is False:
            raise ValueError(f"{from_bench} was prepared text-only: prepare it again with its images")
        if made.get("revision") and made["revision"] != revision:
            raise ValueError(f"{from_bench} was prepared from revision {made['revision']}, not {revision}")
        if not made.get("revision"):
            progress(
                f"warning: {from_bench} is unpinned: its card records no dataset revision (prepared before "
                f"vieval pinned {spec['hf_id']}), so nothing shows it came from revision {revision}. Its "
                f"{spec['split']} split is used as it is, if its item count matches; prepare it again "
                f"(python -m vieval prepare {name}) to export a pinned one"
            )
    else:
        root = Path(bench_dir) if bench_dir else Path(output).parent / "vieval" / name
        loader = {"hf": prepare_hf, "coco_json": prepare_coco_json}[spec.get("loader", "hf")]
        progress(f"preparing {name} from {spec['hf_id']} at {revision} into {root}")
        bench = loader(root, dict(spec, revision=revision), None, None, True)
    split = spec["split"]
    if split not in bench.splits():
        raise ValueError(f"{bench.root} has no {split!r} split")
    total = len(bench.items(split))
    if expected_items is not None and total != expected_items:
        raise ValueError(f"{bench.name} {split} has {total} items, not the {expected_items} this benchmark pins")
    structured = structured_default() if structured is None else structured
    left_out: list = []
    rows = export_rows(
        bench,
        split,
        limit,
        seed,
        run_lang=run_lang,
        media=media,
        thinking=thinking,
        structured=structured,
        left_out=left_out,
    )
    write_rows(output, rows)
    progress(f"wrote {len(rows)} rows of {bench.name} ({split}) to {output}")
    if left_out:
        progress(left_out_note(left_out))
    return Path(output)


def structured_default() -> bool:
    """Whether a Gym row constrains closed answers when nobody says: as a default ``vieval run`` does
    (``vieval.run.resolve_so_style``, the one rule for both)."""
    from .run import resolve_so_style

    return resolve_so_style() != "none"


def prepare_cli(prepare, argv=None) -> int:
    """The command line of a gym/benchmarks/<name>/prepare.py: its ``prepare()`` keyword arguments."""
    p = argparse.ArgumentParser(description=(prepare.__doc__ or "").split("\n\n")[0])
    p.add_argument("--from-bench", default=None, help="a folder `python -m vieval prepare` already wrote")
    p.add_argument("--bench-dir", default=None, help="where vieval prepares the dataset (default: data/vieval/)")
    p.add_argument("--media", choices=MEDIA, default="file")
    p.add_argument("--limit", type=int, default=None, help="vieval's seeded subset")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument(
        "--structured",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="constrain closed answers (the default, as vieval run's --so-style structured); --no-structured "
        "lets the model answer in its own words (--so-style none)",
    )
    a = p.parse_args(argv)
    kwargs = {} if a.structured is None else {"structured": a.structured}
    prepare(from_bench=a.from_bench, bench_dir=a.bench_dir, media=a.media, limit=a.limit, seed=a.seed, **kwargs)
    return 0


# --- verification: one Gym answer -> vieval's scores, a reward and its components ---------------


def _fail(field: str, message: str) -> NoReturn:
    raise ValueError(f"vieval.{field}: {message}")


def _names(value) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(v, str) for v in value)


def headline_metric(task: str, scoring: dict) -> str | None:
    """The string metric ``score_item`` reads for a short or open item of this card (the rule of
    ``vieval.score.primary_metric``, known before any answer is scored); None for closed tasks."""
    if task in CLOSED:
        return None
    ladders = [m for m in scoring["metrics"] if m in STRING_METRICS]
    wanted = (scoring.get("primary_by_task") or {}).get(task)
    if wanted is None and task == "open" and "f1" in ladders:
        wanted = "f1"
    wanted = wanted or scoring.get("primary") or scoring["metrics"][0]
    return wanted if wanted in ladders else next(iter(ladders), None)


# The provenance fields the importer reads from a row's ``run`` block, and the JSON types they take.
RUN_FIELDS: dict[str, tuple] = {
    "split": (str,),
    "limit": (int,),
    "seed": (int,),
    "lang": (str,),
    "bench_path": (str,),
    "card_sha256": (str,),
    "media": (str,),
    "thinking": (bool,),
    "temperature": (int, float),
    "vieval": (str,),
}
RUN_KINDS = {(str,): "text", (int,): "a whole number", (bool,): "true or false", (int, float): "a number"}
SPLIT_NAME = re.compile(r"(?!\.\.?$)[A-Za-z0-9._-]{1,100}")  # a split is a file name in the benchmark folder


def check_task(task) -> dict:
    """A row's ``vieval`` block, checked, with defaults filled in. ValueError names the field at fault.

    Besides shapes, two rules keep a reward honest: no scoring level may be ``fold`` (diacritics
    stripped), and the metric an item is scored on (``headline_metric``) may not be ``contains``."""
    if not isinstance(task, dict):
        raise ValueError("vieval: expected an object holding the item and its scoring fields")
    t = dict(task)
    for key in ("benchmark", "id"):
        if not isinstance(t.get(key), str) or not t[key].strip():
            _fail(key, "required, a non-empty string")
    t["task"] = t.get("task") or "short"
    if t["task"] not in TASKS:
        _fail("task", f"{t['task']!r} is not one of {', '.join(TASKS)}")
    t["lang"] = t.get("lang") or "vi"
    if not isinstance(t["lang"], str):
        _fail("lang", "must be a language code such as 'vi'")
    t["question"] = "" if t.get("question") is None else t["question"]
    if not isinstance(t["question"], str):
        _fail("question", "must be text")
    refs = t.get("references")
    refs = [] if refs is None else refs
    if not isinstance(refs, list) or not all(isinstance(r, str) for r in refs):
        _fail("references", "must be a list of strings")
    t["references"] = refs
    choices = t.get("choices") or None
    if choices is not None and (
        not isinstance(choices, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in choices.items())
    ):
        _fail("choices", "must map option letters to option texts")
    if t["task"] == "choice" and not choices:
        _fail("choices", "a choice item needs its options")
    t["choices"] = choices
    t["structured"] = bool(t.get("structured", False))
    run = t.get("run")
    if run is not None:
        if not isinstance(run, dict):
            _fail("run", "must be an object: the export's provenance (split, limit, seed, lang, bench_path...)")
        for key, kinds in RUN_FIELDS.items():
            value = run.get(key)
            if value is None:
                continue
            if not isinstance(value, kinds) or (isinstance(value, bool) and bool not in kinds):
                _fail(f"run.{key}", f"{value!r} is not {RUN_KINDS[kinds]}")
            if key == "limit" and value < 1:
                _fail("run.limit", f"{value!r}: a subset holds 1 item or more")
            if key == "split" and not SPLIT_NAME.fullmatch(value):
                _fail(
                    "run.split", f"{value[:80]!r} is not a split's name (letters, digits, '.', '_', '-'; never a path)"
                )

    s = t.get("scoring")
    if not isinstance(s, dict):
        _fail("scoring", "required: the card's metrics, primary metric, official scorer and levels")
    s = dict(s)
    metrics = s.get("metrics") or ["exact", "f1"]
    if not _names(metrics) or any(m not in METRICS for m in metrics):
        _fail("scoring.metrics", f"{metrics!r}: each must be one of {', '.join(sorted(METRICS))}")
    s["metrics"] = list(metrics)
    primary = s.get("primary") or None
    by_task = s.get("primary_by_task") or None
    if primary is not None and (not isinstance(primary, str) or primary not in METRICS):
        _fail("scoring.primary", f"{primary!r} is not a known metric")
    if by_task is not None and (
        not isinstance(by_task, dict)
        or not all(
            isinstance(k, str) and k in TASKS and isinstance(v, str) and v in METRICS for k, v in by_task.items()
        )
    ):
        _fail("scoring.primary_by_task", "must map tasks to known metrics")
    s["primary"], s["primary_by_task"] = primary, by_task
    if headline_metric(t["task"], s) == "contains":
        _fail(
            "scoring.primary",
            "'contains' is never a reward (it pays an answer that holds the reference "
            "among other words); keep it as a reported metric",
        )
    official = s.get("official_metric") or None
    if official is not None and (
        not isinstance(official, str) or (official not in OFFICIAL and official not in OFFICIAL_CHOICE)
    ):
        _fail(
            "scoring.official_metric", f"{official!r} is not one of {', '.join(sorted({*OFFICIAL, *OFFICIAL_CHOICE}))}"
        )
    s["official_metric"] = official
    for key, default in (("official_level", "basic"), ("fair_level", "number")):
        level = s.get(key) or default
        if not isinstance(level, str) or level not in LEVELS:
            why = " (fold is a diagnostic, never a score)" if level == "fold" else ""
            _fail(f"scoring.{key}", f"{level!r} is not one of {', '.join(LEVELS)}{why}")
        s[key] = level
    s["references"] = s.get("references") or "complete"
    if not isinstance(s["references"], str) or s["references"] not in REFERENCES:
        _fail("scoring.references", f"{s['references']!r} is not one of {', '.join(REFERENCES)}")
    t["scoring"] = s
    return t


def _responses_object(response) -> dict:
    """``response`` if it is a Responses object (a dict), {} for None; TypeError for anything else."""
    if response is None:
        return {}
    if not isinstance(response, dict):
        raise TypeError(f"response must be a Responses object (a dict), not {type(response).__name__}")
    return response


def final_answer(response) -> tuple[str, str]:
    """The answer in a Responses object and its reasoning: the last assistant message's text, with a
    ``<think>`` block removed the way vieval's runs remove it. Reasoning items are never the answer."""
    text, reasoning = None, []
    output = _responses_object(response).get("output")
    for out in output if isinstance(output, list) else []:
        if not isinstance(out, dict):
            continue
        kind = out.get("type")
        if kind == "reasoning":
            for key in ("summary", "content"):
                for part in out.get(key) or []:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        reasoning.append(part["text"])
        elif kind == "message" and out.get("role", "assistant") == "assistant":
            content = out.get("content")
            if isinstance(content, str):
                text = content
            elif isinstance(content, list):
                text = "".join(
                    p["text"]
                    for p in content
                    if isinstance(p, dict)
                    and p.get("type") in ("output_text", "text")
                    and isinstance(p.get("text"), str)
                )
    return split_thinking(text or "", "\n".join(reasoning))


def train_metric(metrics: list[str], primary: str | None) -> str:
    """The metric a training reward pays: the primary, unless it pays for containment; then the card's
    first other string metric, else exact match."""
    if primary is not None and primary not in CONTAINMENT:
        return primary
    return next((m for m in metrics if m in STRING_METRICS and m not in CONTAINMENT), "exact")


# A time span's keys, as the prompt asks for them ({"start": "MM:SS.s", "end": "MM:SS.s"}) and --structured forces
# them: the form of the answer, not words of it.
SPAN_KEYS = re.compile(r"""["']?\b(?:start|end)\b["']?\s*:""", re.IGNORECASE)


def _vi_fidelity(task: dict, out: dict, empty: bool, answer: str | None = None) -> float:
    """1 when the answer is in the language the item expects and no other script leaks in.

    The expected language is the one the item was asked in, plus the reference's own language when it
    reads as Vietnamese or English (a brand or a plate number answers in its own script). An answer
    too short to tell (one bare word, a letter) counts as fine; a leak (Han, kana, hangul, Thai,
    Cyrillic, U+FFFD) never does. A time span's "start" and "end" keys are left out of the reading: alone they
    read as English, so every span in the form asked for would fail."""
    if empty or out.get("leaks"):
        return 0.0
    got = out.get("lang_answer")
    if task["task"] == "temporal" and answer:
        context = " ".join([task["question"], *(r for r in task["references"] if r.strip())])  # as score_item
        got = answer_language(SPAN_KEYS.sub(" ", answer), context)
    if got == "short":
        return 1.0
    expected = {task["lang"]}
    if out.get("lang_ref") in ("vi", "en"):
        expected.add(out["lang_ref"])
    return float(got in expected)


def score_answer(task: dict, answer: str | None, mode: str = "eval") -> dict:
    """Score one answer the way ``vieval score`` does (``score_item`` on a one-item card built from the
    row's scoring fields), then the reward for ``mode``, Gym's reward components and diagnostics.

    ``answer`` None means no answer at all (vieval's error record); "" is an empty answer. Both get
    reward 0. An item without a reference is measured, not scored: reward 0 and ``mask_sample``."""
    if mode not in REWARD_MODES:
        raise ValueError(f"reward_mode {mode!r} is not one of {', '.join(REWARD_MODES)}")
    t = check_task(task)
    s = t["scoring"]
    card = {
        "name": t["benchmark"],
        "lang": t["lang"],
        "metrics": s["metrics"],
        "primary": s["primary"],
        "primary_by_task": s["primary_by_task"],
        "official_metric": s["official_metric"],
        "official_level": s["official_level"],
        "fair_level": s["fair_level"],
        "references": s["references"],
    }
    bench = Benchmark(root=Path("."), card={k: v for k, v in card.items() if v is not None})
    item = {
        "id": t["id"],
        "task": t["task"],
        "question": t["question"],
        "answers": list(t["references"]),
        "lang": t["lang"],
    }
    if t["choices"]:
        item["choices"] = dict(t["choices"])
    pred = None if answer is None else str(answer)
    compliant = complies(item, pred, t["lang"]) if t["structured"] and pred is not None else None
    out = score_item(bench, item, {"prediction": pred, "lang": t["lang"], "compliant": compliant})

    scored = bool(out.get("scored", out.get("fair") is not None))
    fair, official = out.get("fair"), out.get("official")
    empty = pred is None or not pred.strip()
    ladders = dict(out.get("ladder") or {})
    metric = primary_metric(bench, t["task"], ladders) if ladders else None
    acc_fair = float(fair or 0.0) if scored else 0.0
    acc_official = float(official if official is not None else (fair or 0.0)) if scored else 0.0
    lad = ladders.get(metric) if metric else None
    if mode == "train" and lad is not None:
        metric = train_metric(s["metrics"], metric)
        if metric not in ladders:  # the card has only containment metrics: exact match it is
            refs = [r for r in t["references"] if r.strip()]
            ladders[metric] = (
                ladder(pred, refs, metric) if pred is not None else {lvl: 0.0 for lvl in (*LEVELS, "fold")}
            )
        lad = ladders[metric]
        acc_fair, acc_official = lad[s["fair_level"]], lad[s["official_level"]]
    if empty:
        acc_fair = acc_official = 0.0
    if not scored or empty:
        reward = 0.0
    else:
        reward = acc_official if mode == "official" else acc_fair
    fold_only = bool(lad is not None and not empty and lad[s["fair_level"]] < 1 and lad["fold"] == 1)
    if empty:
        format_ok = 0.0
    elif t["task"] in CLOSED:
        format_ok = float(bool(out.get("parsed")))
    else:
        format_ok = 1.0
    parsed_value = None
    if pred and t["task"] == "choice":
        parsed_value = choice_letter(pred, letters="".join(t["choices"]) or "ABCD", options=t["choices"])
    elif pred and t["task"] == "yes_no":
        parsed_value = yes_no(pred)
    return {
        "mode": mode,
        "reward": float(reward),
        "mask_sample": not scored,
        "components": {
            "accuracy_fair": float(acc_fair),
            "accuracy_official": float(acc_official),
            "vi_fidelity": _vi_fidelity(t, out, empty, pred),
            "format_ok": format_ok,
        },
        "metric": metric,
        "fold_only": fold_only,
        "answer": pred,
        "answered": bool(out.get("answered")),
        "scored": scored,
        "fair": fair,
        "official": official,
        "ladder": ladders or None,
        "parsed": out.get("parsed"),
        "parsed_value": parsed_value,
        "valid": out.get("valid"),
        "compliant": compliant,
        "lang": t["lang"],
        "lang_ref": out.get("lang_ref"),
        "lang_answer": out.get("lang_answer"),
        "leaks": list(out.get("leaks") or []),
    }


def _printable(text: str, limit: int) -> str:
    """A rollout's own words, fit for one line of a record or a log: control characters as spaces, cut short."""
    return " ".join("".join(c if c.isprintable() else " " for c in text).split())[:limit]


CONTEXT_ERROR = (
    "the model server refused the request (vLLM answers 400 when the prompt and max_tokens exceed the "
    "model's context, or max_tokens is invalid), and NeMo Gym's vllm_model recorded it as an empty answer"
)


def call_failure(response) -> tuple[str, str] | None:
    """(error_kind, why) when a Gym response holds no answer because the model call failed, else None:
    what ``vieval run`` records as a failed call (``error_kind`` as run.py names it), never an answer.

    - A response that says it failed (``status: "failed"``) or carries an ``error`` object.
    - NeMo Gym 0.7.0's vllm_model turns vLLM's 400 (context length, max_tokens) into an empty completion
      cut "for length": ``status: "incomplete"``, nothing in the output, no output token. A real
      truncation took tokens (and usually has text): an answer cut at max tokens, as ``vieval run`` keeps it.
    - An output that is not a list of items: not a Responses object's.
    """
    if response is None:
        return "response", "the rollout holds no response"
    response = _responses_object(response)
    error = response.get("error")
    if response.get("status") == "failed" or error:
        if isinstance(error, dict):
            detail = ": ".join(str(error[k]) for k in ("code", "message") if error.get(k))
        else:
            detail = str(error or "")
        return "response", f"the model call failed ({_printable(detail, 200) or 'status failed'})"
    output = response.get("output")
    if output is not None and (
        not isinstance(output, list) or (output and not any(isinstance(o, dict) for o in output))
    ):
        return "response", "the response's output is not a list of items: not a Responses object"
    if response.get("status") == "incomplete":
        text, reasoning = final_answer(response)
        usage = response.get("usage")
        tokens = usage.get("output_tokens") if isinstance(usage, dict) else None
        if not text and not reasoning and not (isinstance(tokens, (int, float)) and tokens > 0):
            details = response.get("incomplete_details")
            reason = details.get("reason") if isinstance(details, dict) else None
            return "request", f"{CONTEXT_ERROR} (incomplete: {reason or 'no reason given'})"
    return None


def verify(task: dict, response: dict, mode: str = "eval") -> dict:
    """Score the answer in a Gym Responses object (see ``score_answer``). A failed model call
    (``call_failure``) is no answer: reward 0, ``mask_sample`` (its reward measures nothing, so Gym leaves it
    out of its means, as vieval leaves it out of its scores) and ``error`` saying why. TypeError when
    ``response`` is not a Responses object."""
    failed = call_failure(response)
    if failed:
        result = score_answer(task, None, mode)
        result.update(mask_sample=True, error=failed[1], reasoning_chars=0)
        return result
    answer, reasoning = final_answer(response)
    result = score_answer(task, answer, mode)
    result.update(reasoning_chars=len(reasoning), error=None)
    return result


# --- import: Gym rollouts -> a vieval run folder --------------------------------------------------


def _read_rows(path: Path):
    """JSON objects, one per line; a cut or broken line (a run killed mid-write) is skipped. Lines are read as
    bytes: Gym writes raw UTF-8, so a cut can fall inside a character, which must cost that line alone."""
    with open(path, "rb") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)  # UTF-8 bytes, decoded strictly
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if isinstance(row, dict):
                yield row


def _key(row: dict) -> tuple:
    return row.get("_ng_task_index"), row.get("_ng_rollout_index") or 0


def _iso(ts) -> str | None:
    try:
        return datetime.fromtimestamp(float(ts), timezone.utc).replace(microsecond=0).isoformat()
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def finish_reason(response: dict) -> str | None:
    """vLLM's finish reason, as Gym records it on a Responses object."""
    details = response.get("incomplete_details")
    reason = details.get("reason") if isinstance(details, dict) else None
    if reason == "max_output_tokens":
        return "length"
    if reason:
        return str(reason)
    status = response.get("status")
    return "stop" if status in (None, "completed") else str(status)


def _latency(row: dict) -> float | None:
    perf: dict = row["ng_perf"] if isinstance(row.get("ng_perf"), dict) else {}
    latency = perf.get("total_latency_ms")
    return round(latency / 1000, 3) if isinstance(latency, (int, float)) and not isinstance(latency, bool) else None


def rollout_record(task: dict, row: dict) -> dict:
    """One prediction record in run.py's format, from one Gym rollout. A rollout whose model call failed
    (``call_failure``: no response, a failed one, vLLM's refusal turned into an empty answer) is an error
    record, as ``vieval run`` records a failed call: nothing was answered, so nothing is scored."""
    response = row.get("response")
    if not isinstance(response, dict):
        return failure_record(
            task,
            dict(
                row,
                _ng_failure_class=row.get("_ng_failure_class") or "no_response",
                _ng_failure_message=row.get("_ng_failure_message") or "the rollout holds no response",
            ),
        )
    failed = call_failure(response)
    if failed:
        kind, why = failed
        model = response.get("model")
        return {
            "id": task["id"],
            "benchmark": task["benchmark"],
            "task": task["task"],
            "lang": task["lang"],
            "model": model if isinstance(model, str) else None,
            "prediction": None,
            "error": f"nemo-gym: {why}"[:500],
            "error_kind": kind,
            "latency_s": _latency(row),
        }
    answer, reasoning = final_answer(response)
    usage: dict = response["usage"] if isinstance(response.get("usage"), dict) else {}
    item = {"task": task["task"], "choices": task.get("choices")}
    return {
        "id": task["id"],
        "benchmark": task["benchmark"],
        "task": task["task"],
        "lang": task["lang"],
        "model": response.get("model"),
        "prediction": answer,
        "reasoning_chars": len(reasoning),
        "finish_reason": finish_reason(response),
        "compliant": complies(item, answer, task["lang"]) if task.get("structured") else None,
        "prompt_tokens": usage.get("input_tokens"),
        "completion_tokens": usage.get("output_tokens"),
        "error": None,
        "latency_s": _latency(row),
    }


def failure_record(task: dict, row: dict) -> dict:
    """A rollout Gym gave up on: vieval's error record (no prediction, the error kept)."""
    kind = row.get("_ng_failure_class") or "failure"
    message = row.get("_ng_failure_message") or row.get("failure_reason") or "the rollout failed"
    return {
        "id": task["id"],
        "benchmark": task["benchmark"],
        "task": task["task"],
        "lang": task["lang"],
        "model": None,
        "prediction": None,
        "error": f"nemo-gym {kind}: {message}"[:500],
        "error_kind": "transport",
        "latency_s": None,
    }


def _asked(task: dict) -> tuple:
    """What an item puts to the model and is scored against, as a row's ``vieval`` block holds it."""
    choices = task.get("choices") or None
    return (task.get("task") or "short", task.get("question") or "", list(task.get("references") or []), choices)


def _one(values: list, what: str, name: str):
    found = {json.dumps(v, sort_keys=True) for v in values}
    if len(found) > 1:
        raise ValueError(f"{name}: rows disagree on {what} ({', '.join(sorted(found))}); export them again together")
    return values[0] if values else None


def import_rollouts(
    rollouts, out, *, benches: list | None = None, inputs=None, repeat: int = 0, force: bool = False
) -> dict:
    """Write a vieval run folder (run.json and predictions.jsonl) from Gym's rollouts.jsonl.

    A row is matched to its item through its ``vieval`` block. Rows whose verifier dropped that block
    are joined on (task, rollout) index with the materialized inputs Gym writes beside the rollouts
    (``<stem>_materialized_inputs.jsonl``, or ``inputs``). Failed rollouts from ``<stem>_failures.jsonl``
    become error records. One repeat becomes one run (``repeat``, default the first). Each benchmark's
    folder comes from ``benches`` (matched by card name) or the path the export recorded; run.json
    names it with the split, limit and seed, so ``vieval score`` rescores the very items Gym asked.
    Returns run.json's content plus a ``summary``. The run folder is written as ``vieval run`` writes it:
    run.json in its schema and atomically, holding the folder's lock (``fsio.run_lock``)."""
    from .fsio import FORMAT, atomic_write_json, atomic_write_jsonl, run_lock
    from .run import Endpoint, bench_provenance, count_answers, pick_answers, utc_now

    rollouts, out = Path(rollouts), Path(out)
    if not rollouts.is_file():
        raise ValueError(
            f"{rollouts}: no such file" + (" (a folder: give its rollouts.jsonl)" if rollouts.is_dir() else "")
        )
    for folder in benches or []:
        if not (Path(folder) / CARD).is_file():
            raise ValueError(f"--bench {folder}: no such benchmark folder (no {CARD} in it)")
    rows = list(_read_rows(rollouts))
    if not rows:
        raise ValueError(f"{rollouts}: no rollouts in it")
    if out.exists() and any((out / f).exists() for f in ("run.json", "predictions.jsonl")) and not force:
        raise ValueError(f"{out} already holds a run: choose another --out, or --force to replace it")
    inputs_path = Path(inputs) if inputs else rollouts.with_name(rollouts.stem + "_materialized_inputs.jsonl")
    inputs_used = inputs is not None or any(not isinstance(r.get(ROW_KEY), dict) for r in rows)
    by_key: dict = {}

    def task_of(row: dict) -> dict:
        nonlocal by_key, inputs_used
        task = row.get(ROW_KEY)
        if not isinstance(task, dict):
            if not by_key:
                if not inputs_path.exists():
                    raise ValueError(
                        f"{rollouts}: rollout {_key(row)} has no '{ROW_KEY}' block and "
                        f"{inputs_path.name} is missing: pass --inputs <materialized inputs>"
                    )
                inputs_used = True
                by_key = {_key(r): r for r in _read_rows(inputs_path)}
            task = (by_key.get(_key(row)) or {}).get(ROW_KEY)
        if not isinstance(task, dict):
            raise ValueError(
                f"{rollouts}: no '{ROW_KEY}' block for rollout {_key(row)}: "
                f"export the rows with `python -m vieval.gymio export`"
            )
        return check_task(task)

    chosen = [r for r in rows if (r.get("_ng_rollout_index") or 0) == repeat]
    if not chosen:
        raise ValueError(f"{rollouts}: no rollout with index {repeat}")
    records: list[dict] = []
    tasks: dict = {}
    every: list[dict] = []  # each row's block, repeats included: the export's provenance is checked on them all
    sent: list[tuple[dict, dict]] = []  # (block, the request Gym sent): its overrides replace what a row asks
    responses: list = []
    agents: Counter[str] = Counter()
    modes: Counter[str] = Counter()
    warnings: list[str] = []
    duplicates = failed = 0
    for r in sorted(chosen, key=lambda r: (r.get("_ng_task_index") is None, r.get("_ng_task_index") or 0)):
        task = task_of(r)
        key = (task["benchmark"], task["id"])
        duplicates += key in tasks
        tasks[key] = task
        every.append(task)
        if isinstance(r.get("responses_create_params"), dict):
            sent.append((task, r["responses_create_params"]))
        records.append(rollout_record(task, r))
        if isinstance(r.get("response"), dict):
            responses.append(r["response"])
        else:
            failed += 1  # recorded as an error: there is no answer to score
        agents[str((r.get("agent_ref") or {}).get("name"))] += 1
        score = r.get("vieval_score")
        modes[str(score.get("mode")) if isinstance(score, dict) else "unknown"] += 1
    failures_path = rollouts.with_name(rollouts.stem + "_failures.jsonl")
    if failures_path.exists():
        for r in _read_rows(failures_path):
            if (r.get("_ng_rollout_index") or 0) != repeat:
                continue
            try:
                task = task_of(r)
            except ValueError as e:  # a failure that names no item is reported, not fatal
                warnings.append(f"{failures_path.name}: a failed rollout was left out ({e})")
                continue
            key = (task["benchmark"], task["id"])
            if key in tasks:
                continue  # answered on another attempt
            tasks[key] = task
            every.append(task)
            records.append(failure_record(task, r))
            failed += 1

    names = list(dict.fromkeys(b for b, _ in tasks))
    folders = {}
    for folder in benches or []:
        bench = load_benchmark(folder)
        folders[bench.name] = Path(folder)
    provs = [t.get("run") or {} for t in every]
    thinking = _one([p.get("thinking") for p in provs if "thinking" in p], "thinking", "the run")
    gym_endpoint = Endpoint(url="http://nemo-gym.invalid", thinking=thinking)  # for vieval's own provenance
    plan, missing, item_lists = [], {}, {}
    overridden: dict[str, set] = {}  # what Gym sent in place of what the rows ask
    for name in names:
        # Every row's, not the last of each item's: rows of two folders holding one benchmark must disagree.
        provs = [t.get("run") or {} for t in every if t["benchmark"] == name]
        prov = {k: _one([p.get(k) for p in provs], k, name) for k in ("split", "limit", "seed", "lang")}
        folder = folders.get(name) or _one([p.get("bench_path") for p in provs], "bench_path", name)
        if not folder or not (Path(folder) / CARD).is_file():
            raise ValueError(f"benchmark {name}: its folder was not found ({folder}); pass --bench <folder>")
        bench = load_benchmark(folder)
        if bench.name != name:
            raise ValueError(f"{folder} holds benchmark {bench.name!r}, not {name!r}")
        split = prov["split"] or bench.default_split()
        if split not in bench.splits():
            raise ValueError(f"benchmark {name}: no split {split!r} in {folder} (it has {', '.join(bench.splits())})")
        seed = prov["seed"] if prov["seed"] is not None else 2026
        items = bench.items(split, limit=prov["limit"], seed=seed)
        own = {str(it["id"]): it["id"] for it in items}  # rows carry ids as text; score_run reads the item's own
        ids = set(own)
        got = {i for b, i in tasks if b == name}
        stray = sorted(got - ids)
        if stray:
            raise ValueError(
                f"benchmark {name}: {len(stray)} rollouts are not items of split {split!r} "
                f"(limit {prov['limit']}, seed {seed}) in {folder}, e.g. {stray[0]}"
            )
        missing[name] = len(ids - got)
        for rec in records:
            if rec["benchmark"] == name:
                rec["id"] = own[rec["id"]]
        provenance = bench_provenance(bench, split, gym_endpoint)  # the card's and split's SHA-256, max tokens
        exported = _one([p.get("card_sha256") for p in provs], "card_sha256", name)
        if exported and exported != provenance["card_sha256"]:
            warnings.append(f"{name}: the card changed since the export ({folder})")
        for task, request in sent:
            if task["benchmark"] != name:
                continue
            run = task.get("run") or {}
            # A row asked the max tokens its card and vieval's defaults gave at the export: known only while both are
            # the export's (an edited card is said above), so Gym is never blamed for a change made since.
            asked = run.get("card_sha256") == provenance["card_sha256"] and run.get("vieval") == __version__
            wants = {
                "temperature": run.get("temperature"),  # each row records its own
                "max_output_tokens": provenance["max_tokens"].get(task["task"]) if asked else None,  # budget added
            }
            for setting, want in wants.items():
                value = request.get(setting)
                if want is not None and isinstance(value, (int, float)) and value != want:
                    overridden.setdefault(setting, set()).add(value)
        # run.json takes the split's SHA-256 as it is now, so `vieval score` cannot see an edit made since the
        # export: compare what each row asked and was rewarded on with the item vieval will score.
        changed = [
            str(it["id"])
            for it in items
            if str(it["id"]) in got and _asked(tasks[(name, str(it["id"]))]) != _asked(task_fields(bench, it))
        ]
        if changed:
            warnings.append(
                f"{name}: {len(changed)} items changed since the export (question, references, options or task), "
                f"e.g. {changed[0]}: Gym asked and rewarded them as they were, vieval scores them as they are"
            )
        item_lists[name] = items
        plan.append(
            {
                "name": name,
                "path": str(bench.root.resolve()),
                "split": split,
                "items": len(items),
                "limit": prov["limit"],
                "seed": seed,
                **provenance,
            }
        )
    if overridden:
        said = ", ".join(f"{k} {', '.join(str(v) for v in sorted(values))}" for k, values in overridden.items())
        warnings.append(
            f"Gym sent {said} where the rows ask otherwise (gym eval run --temperature or --max-output-tokens, or "
            f"responses_create_params in a Gym config): run.json records the rows' settings, not these"
        )

    picked = pick_answers(records)  # what `vieval score` reads: each item's latest good answer
    for entry in plan:
        entry.update(count_answers(item_lists[entry["name"]], entry["name"], picked))
    provs = [t.get("run") or {} for t in every]
    lang = _one([p.get("lang") for p in provs if "lang" in p], "lang", "the run") if provs else None
    lang = lang if lang is not None else Counter(t["lang"] for t in tasks.values()).most_common(1)[0][0]
    models = Counter(r["model"] for r in records if r.get("model"))
    model = models.most_common(1)[0][0] if models else None
    # A constraint changes closed answers alone: the run's so_style is the one its closed items were asked with
    # (an exam exported with --no-structured beside text benchmarks exported as the default is a run of "none").
    closed = [t for t in every if t["task"] in CLOSED]
    so_style = "structured" if any(t["structured"] for t in closed or every) else "none"
    both = {flag: sorted({t["benchmark"] for t in closed if t["structured"] is flag}) for flag in (True, False)}
    if both[True] and both[False]:
        warnings.append(
            f"closed items were asked with the structured-output constraint ({', '.join(both[True])}) and without it "
            f"({', '.join(both[False])}): run.json records one, structured"
        )
    temperature = _one([p.get("temperature") for p in provs if "temperature" in p], "temperature", "the run")
    media = _one([p.get("media") for p in provs if "media" in p], "media", "the run")
    seeds = {entry["seed"] for entry in plan}
    params = [r["responses_create_params"] for r in chosen if isinstance(r.get("responses_create_params"), dict)]
    created = [t for t in (resp.get("created_at") for resp in responses) if isinstance(t, (int, float))]
    done = [
        t
        for t in (resp.get("completed_at") or resp.get("created_at") for resp in responses)
        if isinstance(t, (int, float))
    ]
    counts = {k: sum(int(entry[k]) for entry in plan) for k in ("items", "answered", "errors", "missing")}
    complete = counts["errors"] == 0 and counts["missing"] == 0
    ended = _iso(max(done)) if done else utc_now()
    # run.json as `vieval run` writes it, as far as the rollouts say: the generation settings come from the
    # rows the export wrote, the counts from the records, so status, report and the web page read it alike.
    meta = {
        "format": FORMAT,
        "vieval": __version__,
        "endpoint": None,  # Gym's model server: the rollouts do not name it
        "model": model,
        "lang": lang,
        "so_style": so_style,
        "thinking": thinking,
        "temperature": temperature,
        "generation": {
            "model": model,
            "lang": lang,
            "system": _one([_system(p) for p in params], "the system prompt", "the run") if params else None,
            "extra_body": {},  # the rows' extra_body holds the choice constraint only: that is so_style
            "so_style": so_style,
            "thinking": thinking,
            "thinking_budget": THINKING_BUDGET,
            "image_mode": MEDIA_MODES.get(media),
            "video_mode": MEDIA_MODES.get(media),
            "temperature": temperature,
            "seed": seeds.pop() if len(seeds) == 1 else None,
        },
        "benchmarks": plan,
        "started": _iso(min(created)) if created else None,
        "status": "complete" if complete else "incomplete",
        "counts": counts,
        "ended": ended,
    }
    if complete:
        meta["finished"] = ended
    else:
        meta["reason"] = (
            f"{counts['errors'] + counts['missing']} of {counts['items']} items have no answer "
            f"({counts['errors']} failed calls, {counts['missing']} without a rollout)"
        )
    meta.update(
        {
            "source": SOURCE,
            "rollouts": str(rollouts.resolve()),
            "rollouts_sha256": sha256(rollouts),
            "gym": {
                "repeat": repeat,
                "rollouts": len(chosen),
                "other_repeats": len(rows) - len(chosen),
                "failed": sum(1 for r in records if r.get("error")),
                "agents": sorted(agents),
                "reward_modes": dict(modes),
            },
        }
    )
    if inputs_used and inputs_path.exists():
        meta["gym"]["materialized_inputs"] = str(inputs_path.resolve())
        meta["gym"]["materialized_inputs_sha256"] = sha256(inputs_path)
    if failures_path.exists():
        meta["gym"]["failures"] = str(failures_path.resolve())
    with run_lock(out, "vieval import-gym", create=True):  # one process in a run folder, as `vieval run`
        held = [f for f in ("run.json", "predictions.jsonl") if (out / f).exists()]
        if held and not force:
            raise ValueError(f"{out} already holds a run: choose another --out, or --force to replace it")
        # A reader's verdicts and a job's record were about other answers, whatever left them here.
        moved = _move_aside(out, ("review.json", "job.json"))
        # The old run.json goes first and the new one comes last: a crash in between leaves answers without a
        # run.json (an import to do again), never new answers under the old run's counts and status.
        for stale in ("run.json", "scores.jsonl", "metrics.json"):
            (out / stale).unlink(missing_ok=True)
        atomic_write_jsonl(out / "predictions.jsonl", records)
        atomic_write_json(out / "run.json", meta)
    meta["summary"] = {
        "records": len(records),
        "answered": sum(1 for r in records if not r.get("error")),
        "failed": meta["gym"]["failed"],
        "duplicates": duplicates,
        "missing": missing,
        "warnings": warnings,
        "moved_aside": moved,
        # the folders the rows named (no --bench for them): the rows' author chose them, so the import says so
        "from_rows": {e["name"]: e["path"] for e in plan if e["name"] not in folders},
    }
    return meta


MEDIA_MODES = {"file": "file", "data": "base64"}  # an export's --media, as `vieval run`'s image and video modes


def _system(params: dict) -> str | None:
    """The system prompt a row's request carries (its first input message, when that is a system one)."""
    messages = params.get("input")
    first = messages[0] if isinstance(messages, list) and messages else None
    if isinstance(first, dict) and first.get("role") in ("system", "developer"):
        content = first.get("content")
        return content if isinstance(content, str) else None
    return None


def _move_aside(folder: Path, names) -> list[str]:
    """Rename ``names`` in ``folder`` to ``<stem>.replaced-<UTC time>.json``: a replaced run's review verdicts
    and job record were about other answers, so they must not stay attached to the new ones."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    moved = []
    for name in names:
        src = folder / name
        if not src.exists():
            continue
        stem, _, suffix = name.rpartition(".")
        dst, n = folder / f"{stem}.replaced-{stamp}.{suffix}", 1
        while dst.exists():
            n += 1
            dst = folder / f"{stem}.replaced-{stamp}-{n}.{suffix}"
        os.replace(src, dst)
        moved.append(dst.name)
    return moved


# --- command line ---------------------------------------------------------------------------------


def cmd_export(a) -> int:
    thinking = {"off": False, "on": True, "unset": None}[a.thinking]
    rows, counts = [], {}
    left_out: list = []
    folders: dict[str, str] = {}
    try:
        for path in a.bench:
            bench = load_benchmark(path)
            if bench.name in folders:  # a row names its benchmark: the import would merge the two
                raise ValueError(
                    f"--bench {folders[bench.name]} and --bench {path} both hold benchmark {bench.name!r}: the import "
                    f"would read one's answers as repeats of the other's items; export each on its own"
                )
            folders[bench.name] = path
            got = export_rows(
                bench,
                a.split,
                a.limit,
                a.seed,
                run_lang=a.lang,
                media=a.media,
                thinking=thinking,
                structured=structured_default() if a.structured is None else a.structured,
                temperature=a.temperature,
                system=a.system,
                record_path=not a.no_bench_path,
                left_out=left_out,
            )
            counts[bench.name] = len(got)
            rows += got
    except (ValueError, OSError) as e:  # nothing is written unless every benchmark exports
        print(f"stopped: {e}", file=sys.stderr)
        return 2
    try:
        write_rows(a.out, rows)
    except OSError as e:  # --out is a folder, or under a file: one line, as for any path the command line names
        print(f"stopped: cannot write {a.out}: {e.strerror or e}", file=sys.stderr)
        return 2
    print(f"wrote {len(rows)} rows to {a.out} ({', '.join(f'{k} {n}' for k, n in counts.items())})")
    if left_out:
        print(f"warning: {left_out_note(left_out)}", file=sys.stderr)
    if a.media == "file" and rows:
        roots = list(dict.fromkeys(str(load_benchmark(p).media_root()) for p in a.bench))
        try:
            where = os.path.commonpath(roots)
        except ValueError:  # folders on different drives
            where = ""
        if where and Path(where).parent != Path(where):
            print(f"images and videos travel as file:// URLs: start vLLM with --allowed-local-media-path {where}")
        else:  # nothing above them all but the filesystem's root, which would let any request read any file
            print(
                f"images and videos travel as file:// URLs from {' and '.join(roots)}, which share no folder but the "
                f"filesystem's root: give vLLM's --allowed-local-media-path one folder that holds them all (never the "
                f"root, which lets any request read any file on the server), or export with --media data"
            )
    return 0


def cmd_import(a) -> int:
    from .fsio import Locked

    try:
        meta = import_rollouts(a.rollouts, a.out, benches=a.bench, inputs=a.inputs, repeat=a.repeat, force=a.force)
    except Locked as e:  # another process works in the run folder
        print(f"refused: {e}", file=sys.stderr)
        return 2
    except (ValueError, OSError) as e:  # a bad row, a missing file: one line, nothing written
        print(f"stopped: {e}", file=sys.stderr)
        return 2
    s = meta["summary"]
    print(
        f"wrote {a.out}: {s['records']} records ({s['failed']} failed calls) of {meta['model']} "
        f"from {Path(a.rollouts).name}"
    )
    if s["moved_aside"]:
        print(f"  moved aside the replaced run's review and job: {', '.join(s['moved_aside'])}")
    for name, path in s["from_rows"].items():
        print(f"  {name}: the benchmark folder the rows name, {path} (--bench <folder> to use another)")
    for name, n in s["missing"].items():
        if n:
            print(f"  {name}: {n} items have no rollout (scored as unanswered)")
    if s["duplicates"]:
        print(f"  {s['duplicates']} rollouts repeat an item; vieval reads each item's latest good answer")
    for w in s["warnings"]:
        print(f"  warning: {w}")
    if meta["status"] == "incomplete":
        print(f"incomplete: {meta['reason']}; their items are left out of the scores", file=sys.stderr)
    if a.score:
        from .score import score_run

        for b in score_run(a.out)["benchmarks"]:
            p = b["primary"]
            fair = "–" if p["fair"] is None else f"{100 * p['fair']:.1f}"
            official = "–" if p["official"] is None else f"{100 * p['official']:.1f}"
            flag = "  INCOMPLETE" if b.get("status") == "incomplete" else ""
            print(
                f"{b['title']:40} fair {fair}  official {official}  ({b['answered']}/{b['items']} answered, "
                f"{b['errors']} failed calls){flag}"
            )
    else:
        print(f"next: python -m vieval score {a.out}")
    return 0


EXPORT_HELP = "benchmark items -> NeMo Gym rows (JSONL), vieval's prompts and scoring fields"
IMPORT_HELP = "NeMo Gym rollouts.jsonl -> a vieval run folder (run.json, predictions.jsonl)"


def add_export_args(s: argparse.ArgumentParser) -> None:
    """The arguments of ``export`` (and of ``vieval export-gym``, which is the same command)."""
    s.add_argument("--bench", action="append", required=True, help="a benchmark folder (repeat)")
    s.add_argument("--out", required=True, help="the JSONL file to write")
    s.add_argument("--split", default=None)
    s.add_argument("--limit", type=int, default=None, help="vieval's seeded subset per benchmark")
    s.add_argument("--seed", type=int, default=2026)
    s.add_argument("--lang", default="vi", help="the prompt language: vi or en")
    s.add_argument(
        "--media",
        choices=MEDIA,
        default="file",
        help="file: file:// URLs (vLLM --allowed-local-media-path); data: the bytes inline",
    )
    s.add_argument(
        "--thinking",
        choices=["off", "on", "unset"],
        default="off",
        help="chat_template_kwargs.enable_thinking in the request metadata (unset: send nothing)",
    )
    s.add_argument(
        "--structured",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="constrain closed answers with vLLM's structured outputs, as a default vieval run does "
        "(--so-style structured; the default); --no-structured sends no constraint (--so-style none)",
    )
    s.add_argument("--temperature", type=float, default=0.0)
    s.add_argument("--system", default=None, help="a system prompt for every row")
    s.add_argument(
        "--no-bench-path",
        action="store_true",
        help="leave the benchmark folder's path out of the rows (import then needs --bench)",
    )
    s.set_defaults(fn=cmd_export)


def add_import_args(s: argparse.ArgumentParser) -> None:
    """The arguments of ``import`` (and of ``vieval import-gym``, which is the same command)."""
    s.add_argument("rollouts", help="the rollouts.jsonl that `gym eval run` wrote")
    s.add_argument("--out", required=True, help="the run folder to write")
    s.add_argument(
        "--bench", action="append", default=[], help="a benchmark folder, when not where the export found it"
    )
    s.add_argument("--inputs", default=None, help="the materialized inputs (default: <stem>_materialized_inputs.jsonl)")
    s.add_argument("--repeat", type=int, default=0, help="which repeat becomes the run (default 0)")
    s.add_argument("--force", action="store_true", help="replace a run already in --out")
    s.add_argument("--score", action="store_true", help="score the run right away")
    s.set_defaults(fn=cmd_import)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m vieval.gymio",
        description="NeMo Gym rows from vieval benchmarks, and Gym rollouts back into vieval runs "
        "(also `vieval export-gym` and `vieval import-gym`).",
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    add_export_args(sub.add_parser("export", help=EXPORT_HELP))
    add_import_args(sub.add_parser("import", help=IMPORT_HELP))
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    return a.fn(a) or 0


if __name__ == "__main__":
    raise SystemExit(main())
