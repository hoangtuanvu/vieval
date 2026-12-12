"""Score a run: per item, then per benchmark, with intervals, the normalisation ladder and
language fidelity. Standard library only.

Each item gets two scores:
  official  the benchmark's own metric at its own normalisation (the card's ``official_level``,
            "basic" unless the card says otherwise), so numbers compare with published ones;
  fair      the same metric after every Vietnamese normalisation (``fair_level``, "number").
Comparisons between runs use ``fair``; reports show both and every rung in between.

An item without a reference (a benchmark whose references are withheld, or the items of a
"partial" one that have none) is not scored: ``official`` and ``fair`` are null. It is still
measured, as is every item: answered, ``parsed`` (a scorer can read a verdict, a letter, a span),
``valid`` (the answer has exactly the requested form), language, latency and cut answers.

An item without an answer (its call failed, or the run stopped before asking it) is not a wrong
answer: its scores are null and it is left out of every mean, so a score averages the answered
items only. A benchmark says how many items it left out, and a run with any such item is
"incomplete".
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
from pathlib import Path

from .data import CARD, CLOSED, YES_NO, Benchmark, load_benchmark, sha256
from .fsio import FORMAT, atomic_write_json, atomic_write_jsonl, read_json, run_lock
from .logs import warn
from .metrics import OFFICIAL, OFFICIAL_CHOICE, STRING_METRICS, bleu, choice_letter, ladder, yes_no
from .run import parse_predictions
from .stats import bootstrap_ci
from .text import LEVELS, answer_language, nfc, script_leaks, untranslated_words, word_tokens


def _seconds(ts) -> float | None:
    try:
        parts = str(ts).strip().split(":")
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        return float(ts)
    except (TypeError, ValueError):
        return None


def _span(text) -> tuple[float, float] | None:
    if text is None:
        return None
    s = str(text)
    try:
        obj = json.loads(s[s.find("{") : s.rfind("}") + 1]) if "{" in s else None
    except (ValueError, RecursionError):  # ValueError: malformed JSON, or an integer of 4,300+ digits
        obj = None
    if isinstance(obj, dict) and "start" in obj and "end" in obj:
        a, b = _seconds(obj["start"]), _seconds(obj["end"])
    else:
        m = re.findall(r"\d{1,2}(?::\d{2}){1,2}(?:\.\d+)?", s)
        if len(m) < 2:
            return None
        a, b = _seconds(m[0]), _seconds(m[1])
    if a is None or b is None or b < a:
        return None
    return a, b


def iou(pred, ref) -> float | None:
    """Temporal IoU of two spans; None when the prediction has no span."""
    p, r = _span(pred), _span(ref)
    if p is None or r is None:
        return None
    inter = max(0.0, min(p[1], r[1]) - max(p[0], r[0]))
    union = max(p[1], r[1]) - min(p[0], r[0])
    return inter / union if union > 0 else float(p == r)


# One run up to the closing fence, its spaces stripped after: "\s*(.*?)\s*" took cubic time on a fence left
# open over a long run of newlines.
_FENCE = re.compile(r"^```(?:json)?(.*)```$", re.S)
_LETTER_ONLY = re.compile(r"\(?([A-Za-z])\)?[.)]?")


def valid_format(item: dict, pred, lang: str) -> bool | None:
    """Whether a closed answer has exactly the form the question asks for, beyond what a lenient
    reader recovers (``parsed``): the yes/no word of the language it was asked in ("Có", "Không",
    a final full stop allowed), a bare option letter ("B", "(B)", "B)"), or one JSON object holding
    exactly "start" and "end" timestamps, start before end (a ```json fence allowed, as TAR's
    scorer does). None for text answers, which have no form to check."""
    task = item.get("task")
    if task not in CLOSED or pred is None:
        return None
    s = nfc(str(pred)).strip()  # a decomposed "Có" is the same word
    if task == "yes_no":
        words = {w.lower() for w in YES_NO.get(lang, YES_NO["en"])}
        return s.rstrip(".").strip().lower() in words
    if task == "choice":
        letters = {k.upper() for k in (item.get("choices") or {})} or set("ABCD")
        m = _LETTER_ONLY.fullmatch(s)
        return m is not None and m.group(1).upper() in letters
    m = _FENCE.match(s)
    try:
        obj = json.loads(m.group(1).strip() if m else s)
    except (ValueError, RecursionError):  # as in _span
        return False
    if not isinstance(obj, dict) or set(obj) != {"start", "end"}:
        return False
    a, b = _seconds(obj["start"]), _seconds(obj["end"])
    return a is not None and b is not None and a <= b


def primary_metric(bench: Benchmark, task: str, ladders: dict) -> str | None:
    """The card's metric for this task: ``primary_by_task``, else token F1 for open answers
    (exact match is meaningless on a sentence), else the card's ``primary``."""
    wanted = (bench.card.get("primary_by_task") or {}).get(task)
    if wanted is None and task == "open" and "f1" in ladders:
        wanted = "f1"
    wanted = wanted or bench.primary
    return wanted if wanted in ladders else next(iter(ladders), None)


def _latency(x) -> float | None:
    """A record's latency_s as the scores keep it: seconds, finite and at least 0, else unknown. vieval writes a
    float; a hand-made "1.2 s" stopped the median, and Infinity reached metrics.json, which is no JSON."""
    seconds = isinstance(x, (int, float)) and not isinstance(x, bool)
    return x if seconds and math.isfinite(x) and x >= 0 else None


def _tokens(x) -> int | None:
    """A record's completion_tokens as the scores keep it: a whole number of at least 0, else unknown (the
    runner's own rule, run._whole); a count given as text stopped the median."""
    return x if isinstance(x, int) and not isinstance(x, bool) and x >= 0 else None


def score_item(bench: Benchmark, item: dict, rec: dict | None, lang: str | None = None) -> dict:
    """One item's scores and measures. ``lang`` is the run's language; the item is judged in the
    language it was asked in (the prediction's, else ``Benchmark.ask_lang``)."""
    task = item.get("task", "short")
    refs = [str(a) for a in item.get("answers") or [] if str(a).strip()]
    scored = bool(refs) and bench.references != "withheld"
    pred = None if not rec or rec.get("error") else rec.get("prediction")
    told = (rec or {}).get("lang")  # text as vieval writes it; a hand-made list is no language (and no dict key)
    asked = told if isinstance(told, str) and told else bench.ask_lang(item, lang)
    answered = pred is not None
    grade = scored and answered  # a failed call is no answer, not a wrong one
    out = {
        "benchmark": bench.name,
        "id": item["id"],
        "task": task,
        "answered": answered,
        "scored": scored,
        "parsed": None,
        "valid": valid_format(item, pred, asked),
        "official": 0.0 if grade else None,
        "fair": 0.0 if grade else None,
    }
    if item.get("meta") and isinstance(item["meta"], dict):  # `check` lets any meta through; only an object has fields
        out["meta"] = {k: v for k, v in item["meta"].items() if isinstance(v, (str, int, float, bool))}
    official_level = bench.card.get("official_level", "basic")
    fair_level = bench.card.get("fair_level", "number")
    if not answered:
        pass  # nothing to read, nothing to score
    elif task == "choice":
        letter = choice_letter(pred, letters="".join(item.get("choices") or {}) or "ABCD", options=item.get("choices"))
        out["parsed"] = letter is not None
        if grade:
            gold = refs[0].strip().upper()
            out["official"] = out["fair"] = float(letter is not None and letter == gold)
            official_choice = OFFICIAL_CHOICE.get(bench.card.get("official_metric") or "")
            if official_choice and (rec or {}).get("compliant") is None:
                # A free-text run is read the official way ({A} braces); a structured-output run already
                # returns the bare letter, which is the answer under any reading.
                out["official"] = float(official_choice(pred) == gold)
    elif task == "yes_no":
        got = yes_no(pred)
        out["parsed"] = got is not None
        if grade:
            out["official"] = out["fair"] = float(got is not None and got == yes_no(refs[0]))
    elif task == "temporal":
        if grade:
            value = iou(pred, refs[0])
            out["parsed"] = value is not None
            out["official"] = out["fair"] = value or 0.0
        else:
            out["parsed"] = _span(pred) is not None
    elif grade:
        ladders = {}
        for metric in bench.metrics:
            if metric in STRING_METRICS:
                ladders[metric] = ladder(pred or "", refs, metric)
        out["ladder"] = ladders
        primary = primary_metric(bench, task, ladders)
        if primary:
            out["official"] = ladders[primary][official_level]
            out["fair"] = ladders[primary][fair_level]
            official_text = OFFICIAL.get(bench.card.get("official_metric") or "")
            if official_text:
                out["official"] = official_text(pred, refs)
            out["diacritic_only"] = bool(ladders[primary][fair_level] < 1 and ladders[primary]["fold"] == 1)
    # Language fidelity only where the reference itself is Vietnamese text, so a brand name or a
    # plate number in a scene-text answer never counts as "not Vietnamese". Without a reference, the
    # answer is expected in the language the item was asked in.
    if task in ("short", "open"):
        out["lang_ref"] = answer_language(refs[0]) if scored else asked
    else:
        out["lang_ref"] = None
    if pred is not None:
        context = " ".join([str(item.get("question", ""))] + refs)
        out["lang_answer"] = answer_language(pred, context)
        untranslated = untranslated_words(pred, context)
        n_words = max(len(word_tokens(pred)), 1)
        out["untranslated"] = untranslated[:10]
        out["foreign_share"] = round(len(untranslated) / n_words, 4)
        out["leaks"] = script_leaks(pred)
    if rec:
        out["latency_s"] = _latency(rec.get("latency_s"))
        out["completion_tokens"] = _tokens(rec.get("completion_tokens"))
        out["finish_reason"] = rec.get("finish_reason")
        out["compliant"] = rec.get("compliant")
    return out


def _pct(values) -> float | None:
    values = list(values)
    return sum(values) / len(values) if values else None


def _quantile(values, q) -> float | None:
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    return values[min(len(values) - 1, int(q * len(values)))]


def _ci(values) -> tuple:
    return bootstrap_ci(values) if values else (None, None, None)


def error_kinds(records) -> dict[str, int]:
    """How many failed records of each ``error_kind``: "media" (an image or clip not on this machine),
    "request", "transport", "response", "refused", "local" (a request this machine could not build or send);
    "other" for a record without a kind (an older run)."""
    kinds: dict[str, int] = {}
    for rec in records:
        if rec.get("error"):
            kind = str(rec.get("error_kind") or "other")
            kinds[kind] = kinds.get(kind, 0) + 1
    return dict(sorted(kinds.items()))


def aggregate(bench: Benchmark, rows: list[dict], items: list[dict], preds: dict) -> dict:
    scored = [r for r in rows if r.get("scored", True)]  # items with a reference
    graded = [r for r in scored if r["answered"]]  # those a score averages
    mean_o, lo_o, hi_o = _ci([r["official"] for r in graded])
    mean_f, lo_f, hi_f = _ci([r["fair"] for r in graded])
    unscored = len(rows) - len(scored)
    failed = [rec for it in items if (rec := preds.get((bench.name, it["id"])) or {}).get("error")]
    errors = len(failed)
    missing = sum(1 for it in items if (bench.name, it["id"]) not in preds)
    out = {
        "benchmark": bench.name,
        "title": bench.title,
        "items": len(rows),
        "answered": sum(r["answered"] for r in rows),
        "errors": errors,
        "error_kinds": error_kinds(failed),  # why they failed: {"media": 12} is a clip not on this machine
        "missing": missing,
        # complete: every item has an answer; incomplete: the scores cover the answered items only
        "status": "complete" if not errors and not missing else "incomplete",
        # "withheld": nothing to score against, the measures below are all there is; "partial": the
        # score covers the scored items only
        "references": "withheld" if rows and not scored else "partial" if unscored else "complete",
        "scored_items": len(scored),
        "unscored_items": unscored,
        "left_out": len(scored) - len(graded),  # scored items without an answer
        "primary": {
            "metric": bench.primary,
            "official_level": bench.card.get("official_level", "basic"),
            "fair_level": bench.card.get("fair_level", "number"),
            "official": mean_o,
            "official_low": lo_o,
            "official_high": hi_o,
            "fair": mean_f,
            "fair_low": lo_f,
            "fair_high": hi_f,
        },
    }
    ladders = {}
    text_rows = [r for r in rows if r.get("ladder")]
    for metric in sorted({m for r in text_rows for m in r["ladder"]}):
        ladders[metric] = {lvl: _pct(r["ladder"][metric][lvl] for r in text_rows) for lvl in (*LEVELS, "fold")}
    out["ladders"] = ladders
    if "bleu" in bench.metrics and text_rows:
        ids = {r["id"] for r in text_rows}
        pairs = [
            ((preds.get((bench.name, it["id"])) or {}).get("prediction") or "", it.get("answers") or [])
            for it in items
            if it["id"] in ids
        ]
        out["bleu"] = {
            lvl: bleu([p for p, _ in pairs], [a for _, a in pairs], lvl)
            for lvl in ("basic", out["primary"]["fair_level"])
        }
    by_task: dict[str, list[dict]] = {}
    for r in rows:
        by_task.setdefault(r["task"], []).append(r)
    out["by_task"] = {
        t: {
            "n": len(rs),
            "scored": sum(r.get("scored", True) for r in rs),
            "answered": sum(r["answered"] for r in rs),
            "official": _pct(r["official"] for r in rs if r.get("scored", True) and r["answered"]),
            "fair": _pct(r["fair"] for r in rs if r.get("scored", True) and r["answered"]),
            "parsed": _pct(bool(r["parsed"]) for r in rs if r["parsed"] is not None),
            "valid": _pct(bool(r["valid"]) for r in rs if r.get("valid") is not None),
        }
        for t, rs in sorted(by_task.items())
    }
    checked = [r for r in rows if r.get("lang_ref") == "vi" and r.get("lang_answer")]
    langs = [r["lang_answer"] for r in checked]
    # in the language asked for: answers to Vietnamese text in Vietnamese, to English in English
    asked = [
        r for r in rows if r.get("lang_ref") in ("vi", "en") and r.get("lang_answer") and r["lang_answer"] != "short"
    ]
    out["language"] = {
        "checked": len(checked),
        "vi": _pct(x == "vi" for x in langs),
        "mixed": _pct(x == "mixed" for x in langs),
        "en": _pct(x == "en" for x in langs),
        "other_script": _pct(x == "other" for x in langs),
        "foreign_word_share": _pct(r["foreign_share"] for r in checked),
        "any_leak": _pct(bool(r.get("leaks")) for r in rows if r.get("answered")),
        "as_asked": _pct(r["lang_answer"] == r["lang_ref"] for r in asked),
        "as_asked_checked": len(asked),
    }
    wrong = [r for r in text_rows if r["fair"] < 1]
    out["diacritic_only_errors"] = {"count": sum(bool(r.get("diacritic_only")) for r in wrong), "of_wrong": len(wrong)}
    lat = [r.get("latency_s") for r in rows if r["answered"] and r.get("latency_s") is not None]
    toks: list[float] = [
        r["completion_tokens"] for r in rows if r["answered"] and r.get("completion_tokens") is not None
    ]
    out["latency"] = {
        "p50_s": _quantile(lat, 0.5),
        "p95_s": _quantile(lat, 0.95),
        "output_tokens_median": statistics.median(toks) if toks else None,
    }
    closed = [r for r in rows if r["task"] in CLOSED and r["answered"]]
    out["format"] = {
        "cut_by_max_tokens": sum(r.get("finish_reason") == "length" for r in rows),
        "not_compliant": sum(r.get("compliant") is False for r in rows),
        "unparsed": sum(r["parsed"] is False and r["answered"] for r in rows),
        "invalid": sum(r.get("valid") is False for r in rows),
        "closed_answered": len(closed),
        "parsed": _pct(bool(r["parsed"]) for r in closed),
        "valid": _pct(bool(r.get("valid")) for r in closed),
    }
    return out


class ProvenanceError(ValueError):
    """``score --strict``: a benchmark's files changed since the run answered it."""


def changed_files(entry: dict, bench: Benchmark) -> list[str]:
    """The benchmark files whose SHA-256 differs from what run.json recorded when the run answered."""
    out = []
    for key, path in (("card_sha256", bench.root / CARD), ("split_sha256", bench.split_file(entry["split"]))):
        want = entry.get(key)
        if not want:
            continue  # not recorded (an older vieval): nothing to check
        got = sha256(path) if path.exists() else None
        if got != want:
            out.append(
                f"{entry['name']}: {path.name} changed since the run "
                f"(sha256 {want[:12]}… then, {got[:12] + '…' if got else 'missing'} now)"
            )
    return out


def score_run(
    run_dir, bench_paths: dict[str, str] | None = None, break_lock: bool = False, strict: bool = False
) -> dict:
    """Score a run folder; writes scores.jsonl and metrics.json next to predictions.jsonl. The
    folder is locked meanwhile (fsio.run_lock), so a run still answering in it refuses the scoring.

    The benchmark files are checked against the hashes run.json recorded: a change is a warning
    (on stderr, and in metrics.json's ``provenance``), or with ``strict`` a ProvenanceError raised
    before anything is written."""
    run = Path(run_dir)
    with run_lock(run, "vieval score", break_lock=break_lock):
        return _score_run(run, bench_paths, strict)


def _score_run(run: Path, bench_paths: dict[str, str] | None, strict: bool) -> dict:
    meta = read_json(run / "run.json")
    pred_path = run / "predictions.jsonl"
    raw = pred_path.read_bytes() if pred_path.exists() else b""
    preds = parse_predictions(raw)
    plan = [(b, load_benchmark((bench_paths or {}).get(b["name"]) or b["path"])) for b in meta["benchmarks"]]
    changed = [line for b, bench in plan for line in changed_files(b, bench)]
    if changed and strict:
        raise ProvenanceError("; ".join(changed))
    for line in changed:
        warn(f"{line}; its scores may not match its answers (score --strict refuses)")
    results, all_rows = [], []
    for b, bench in plan:
        items = bench.items(b["split"], limit=b.get("limit"), seed=b.get("seed", 2026))
        rows = [score_item(bench, it, preds.get((bench.name, it["id"])), meta.get("lang")) for it in items]
        all_rows += rows
        agg = aggregate(bench, rows, items, preds)
        agg["split"] = b["split"]
        results.append(agg)
    atomic_write_jsonl(run / "scores.jsonl", all_rows)
    totals = {k: sum(b[k] for b in results) for k in ("items", "answered", "errors", "missing")}
    metrics = {
        "format": FORMAT,
        "run": run.name,
        "model": meta.get("model"),
        "lang": meta.get("lang"),
        "started": meta.get("started"),
        "finished": meta.get("finished"),
        "status": "complete" if all(b["status"] == "complete" for b in results) else "incomplete",
        **totals,
        "provenance": {
            "checked": sum(1 for b, _ in plan if b.get("card_sha256") or b.get("split_sha256")),
            "changed": changed,
        },
        # the answers these scores were computed from: whether scores are out of date is decided by content,
        # never by file times (a run copied to another machine gets new ones)
        "predictions_sha256": hashlib.sha256(raw).hexdigest(),
        "benchmarks": results,
    }
    atomic_write_json(run / "metrics.json", metrics)
    return metrics
