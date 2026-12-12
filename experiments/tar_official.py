"""TAR-Bench's own metrics for vieval runs: the rules of TAR's ``test/evaluate.py``, re-implemented.

TAR's evaluator (AI City Challenge 2026 Track 3) scores:

- bcq and mcq by accuracy, each read with its own parser (the first yes/no; a leading letter, else the first
  standalone A-D);
- temporal localization by mean IoU over the predictions it can parse as ``{"start", "end"}`` JSON. The
  others are left out of the mean, not counted as 0;
- the seven open-ended tasks by BERTScore F1: ``bert_score.BERTScorer(lang="en", rescale_with_baseline=True)``,
  which is roberta-large. TAR pins transformers 4.57.0, since 5.x moves the scores by up to 0.02.

Its "mean" covers the ten task metrics; the challenge's leaderboard is the mean of nine, with temporal
localization left out. An item without an answer is left out, as TAR's ``--allow-missing`` does. So is an item
without a reference (withheld, or an open item asked in Vietnamese), counted as ``unscored``.

This script applies those rules to a vieval run folder (``predictions.jsonl``, read with vieval's own reader:
each item's latest good answer, as ``vieval score`` takes it), against the benchmark folder the run asked
from. ``from-tar`` keeps TAR's ``task_type`` in each item's meta, and the references as TAR
wrote them; an mcq reference is kept as its letter, and a bcq one asked in Vietnamese as "Có" or "Không", which
reads back as TAR's yes or no. The script puts the results beside vieval's own scores
(``scores.jsonl``). For each task it gives both numbers, and on the closed tasks it counts the answers that
the two readings score differently. It never runs TAR's code.

    # the closed tasks only (standard library)
    python3 experiments/tar_official.py --bench <tar bench> --run <run folder> [--run ...]
    # with BERTScore (pip install bert_score transformers==4.57.0)
    python3 experiments/tar_official.py --bench <tar bench> --run <run folder> --bertscore --out official.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from vieval.data import load_benchmark  # noqa: E402
from vieval.run import read_predictions  # noqa: E402

CLOSED = ("bcq", "mcq", "temporal_localization")
OPEN_ENDED = (
    "bcq_openended",
    "mcq_openended",
    "open_qa",
    "causal_linkage",
    "scene_description",
    "temporal_description",
    "video_summarization",
)
METRIC = {"bcq": "bcq_accuracy", "mcq": "mcq_accuracy", "temporal_localization": "temporal_localization_miou"}
METRIC.update({t: f"{t}_bertscore_f1" for t in OPEN_ENDED})


# ---- TAR's readings of an answer (test/evaluate.py, 2026-12-07 release) ----


def _blank(text) -> bool:
    return text is None or not str(text).strip()


def extract_yesno(text) -> str | None:
    """The first word if it is yes or no, else the first standalone yes or no anywhere."""
    if _blank(text):
        return None
    s = str(text).strip().lower()
    m = re.match(r"^(yes|no)\b", s)
    if m:
        return m.group(1)
    m = re.search(r"\b(yes|no)\b", s)
    return m.group(1) if m else None


def extract_letter(text) -> str | None:
    """A leading letter followed by ) . , : or a space (any letter: "A white van" reads as A), an answer
    that is only A-D, else the first standalone capital A-D."""
    if _blank(text):
        return None
    s = str(text).strip()
    m = re.match(r"^\(?([A-Za-z])\)?[).\s,:]", s)
    if m:
        return m.group(1).upper()
    if re.fullmatch(r"[A-Da-d]", s):
        return s.upper()
    m = re.search(r"\b([A-D])\b", s)
    return m.group(1) if m else None


# from-tar writes a bcq reference in the language the item is asked in: TAR's yes / no as "Có" / "Không"
FROM_TAR_YES_NO = {"có": "yes", "không": "no"}


def gt_yesno(answer) -> str:
    first = str(answer).strip().lower().split(".")[0].split()[0]
    first = FROM_TAR_YES_NO.get(first, first)
    if first not in ("yes", "no"):
        raise ValueError(f"a bcq reference that does not start with yes or no: {answer!r}")
    return first


def gt_letter(answer) -> str:
    s = str(answer).strip()
    m = re.match(r"^([A-Za-z])\)", s) or re.fullmatch(r"([A-Za-z])", s)  # TAR's "B) ...", or from-tar's "B"
    if not m:
        raise ValueError(f"an mcq reference without its letter: {answer!r}")
    return m.group(1).upper()


def parse_timestamp(ts) -> float:
    parts = str(ts).strip().split(":")
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    return float(ts)


def extract_json(text):
    """A ```json block, else the whole answer, parsed as JSON; None when neither parses.

    Python, not the JSON, can fail too: too deep a nesting (RecursionError) or an integer of 4,300+ digits (a
    plain ValueError). A reader that catches only JSONDecodeError stops there; here, as for a bare number, that is
    an unreadable answer."""
    if _blank(text):
        return None
    s = str(text).strip()
    # TAR's ```json\s*(.*?)\s*```, as one lazy run stripped after: the same fence and text, without the cubic
    # time three adjacent runs of whitespace took on a fence left open
    m = re.search(r"```json(.*?)```", s, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(1).strip())
            if isinstance(obj, list) and obj and isinstance(obj[0], dict) and "start" in obj[0] and "end" in obj[0]:
                return obj[0]
            return obj
        except (ValueError, RecursionError):  # JSONDecodeError is a ValueError
            pass
    try:
        return json.loads(s)
    except (ValueError, RecursionError):
        return None


def temporal_iou(prediction, reference) -> float | None:
    """TAR's IoU of the two spans; None where TAR skips the item (no {start, end} it can read).

    TAR's own code would stop with a TypeError on an answer that parses as a bare number; here that is a
    skip like any other unreadable answer."""
    gt = extract_json(reference)
    pred = extract_json(prediction)
    if not isinstance(gt, dict) or not isinstance(pred, dict) or "start" not in pred or "end" not in pred:
        return None
    try:
        gs, ge = parse_timestamp(gt["start"]), parse_timestamp(gt["end"])
        ps, pe = parse_timestamp(pred["start"]), parse_timestamp(pred["end"])
    except (KeyError, ValueError, TypeError):
        return None
    inter = max(0.0, min(ge, pe) - max(gs, ps))
    union = max(0.0, (ge - gs) + (pe - ps) - inter)
    return inter / union if union > 0 else 0.0


# ---- a run against its benchmark ----


def _jsonl(path: Path) -> list[dict]:
    """The JSON objects of a JSONL file (scores.jsonl). A line cut short (a run killed mid-write, maybe inside a
    multi-byte letter), one json.loads refuses (a number of more than 4,300 digits, nesting past the parser) or
    anything but an object is skipped, as vieval's own readers skip it. A record ends at "\\n" only: splitlines()
    would also cut one at a U+2028 its text holds."""
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").split("\n"):
        try:
            row = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _mean(values) -> float | None:
    values = list(values)
    return sum(values) / len(values) if values else None


def official(bench, run_dir: Path, bertscore=None) -> dict:
    """TAR's metrics for one run, vieval's beside them, and where the closed readings disagree."""
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    entry = next((b for b in meta["benchmarks"] if b["name"] == bench.name), None)
    if entry is None:
        raise SystemExit(f"tar_official: {run_dir} asked no benchmark named {bench.name}")
    # the items the run asked, as `vieval score` takes them: a `--limit` run asked a seeded subset
    asked = bench.items(entry["split"], limit=entry.get("limit"), seed=entry.get("seed", 2026))
    items = {it["id"]: it for it in asked}
    # the answers `vieval score` scored: its own reader keeps each item's latest good answer and skips a line it
    # cannot read, an id that is no key and an answer that is not text
    picked = read_predictions(run_dir / "predictions.jsonl")
    preds = {item_id: r for (name, item_id), r in picked.items() if name == bench.name}
    vscores = {
        s["id"]: s
        for s in _jsonl(run_dir / "scores.jsonl")
        if s.get("benchmark") == bench.name and isinstance(s.get("id"), (str, int))
    }
    per_task: dict[str, dict] = {}
    open_pairs: list[tuple[str, str, str]] = []  # (task, prediction, reference)
    disagree: dict[str, list[dict]] = {t: [] for t in CLOSED}
    for item_id, it in items.items():
        task = (it.get("meta") or {}).get("task_type")
        if task not in METRIC:
            raise SystemExit(f"tar_official: {item_id} has no TAR task_type in its meta (not a from-tar benchmark?)")
        t = per_task.setdefault(
            task, {"items": 0, "answered": 0, "values": [], "skipped": 0, "vieval": [], "unscored": 0}
        )
        t["items"] += 1
        rec = preds.get(item_id)
        pred = None if not rec or rec.get("error") else rec.get("prediction")
        if pred is None:
            continue  # no answer: left out, as TAR's --allow-missing does
        t["answered"] += 1
        ref = (it.get("answers") or [""])[0]
        if _blank(ref):
            # Nothing to score against: references withheld, or an open item asked in Vietnamese whose only
            # reference is TAR's English one. Left out and counted, never scored as wrong or against "".
            t["unscored"] += 1
            continue
        vs = vscores.get(item_id) or {}
        if vs.get("fair") is not None:
            t["vieval"].append(vs["fair"])
        if task == "bcq":
            value = float(extract_yesno(pred) == gt_yesno(ref))
        elif task == "mcq":
            value = float(extract_letter(pred) == gt_letter(ref))
        elif task == "temporal_localization":
            value = temporal_iou(pred, ref)
            if value is None:
                t["skipped"] += 1
        else:
            open_pairs.append((task, str(pred), str(ref)))
            continue
        if value is not None:
            t["values"].append(value)
        theirs = vs.get("fair")
        if theirs is not None and (value is None or abs(value - theirs) > 1e-9):
            disagree[task].append({"id": item_id, "tar": value, "vieval": theirs})
    if bertscore is not None and open_pairs:
        f1 = bertscore([p for _, p, _ in open_pairs], [r for _, _, r in open_pairs])
        for (task, _, _), value in zip(open_pairs, f1, strict=True):
            per_task[task]["values"].append(value)
    metrics, tasks = {}, {}
    for task in CLOSED + OPEN_ENDED:
        t = per_task.get(task)
        if not t:
            continue
        value = _mean(t["values"])
        if task == "temporal_localization" and value is None and t["answered"] > t["unscored"]:
            value = 0.0  # TAR: no parseable prediction at all scores 0
        if task in OPEN_ENDED and bertscore is None:
            value = None
        if value is not None:
            metrics[METRIC[task]] = value
        tasks[task] = {
            "items": t["items"],
            "answered": t["answered"],
            "tar": value,
            "vieval_fair": _mean(t["vieval"]),
            **({"tar_skipped": t["skipped"]} if task == "temporal_localization" else {}),
            **({"disagree": len(disagree[task])} if task in CLOSED else {}),
            **({"unscored": t["unscored"]} if t["unscored"] else {}),  # answered, without a reference
        }
    nine = [metrics[METRIC[t]] for t in CLOSED[:2] + OPEN_ENDED if METRIC[t] in metrics]
    out = {
        "run": run_dir.name,
        "model": meta.get("model"),
        "benchmark": bench.name,
        "split": entry["split"],
        "tasks": tasks,
        "mean_10": _mean(metrics.values()) if len(metrics) == 10 else None,
        "leaderboard_9": _mean(nine) if len(nine) == 9 else None,
        "closed_mean": _mean(metrics[METRIC[t]] for t in CLOSED if METRIC[t] in metrics),
    }
    out["_disagree"] = disagree  # ids only; dropped from --out unless --keep-ids
    return out


def bertscorer(device: str | None):
    from importlib.metadata import version  # noqa: PLC0415

    import bert_score  # noqa: PLC0415  (only with --bertscore)

    scorer = bert_score.BERTScorer(lang="en", rescale_with_baseline=True, device=device)
    versions = {p: version(p) for p in ("bert_score", "transformers", "torch")}
    versions["model"] = scorer.model_type

    def score(predictions, references):
        _, _, f1 = scorer.score(predictions, references)
        return [float(x) for x in f1]

    score.versions = versions  # type: ignore[attr-defined]
    return score


def _pct(x) -> str:
    return "–" if x is None else f"{100 * x:.1f}"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--bench", required=True, help="the TAR benchmark folder the runs asked (from-tar)")
    p.add_argument("--run", action="append", required=True, help="a run folder; repeatable")
    p.add_argument("--bertscore", action="store_true", help="score the open-ended tasks as TAR does (bert_score)")
    p.add_argument("--device", default=None, help="BERTScore's device (default: cuda when there is one)")
    p.add_argument("--out", default=None, help="write every number to this JSON file")
    p.add_argument("--keep-ids", action="store_true", help="also write the ids of the disagreeing items")
    a = p.parse_args(argv)
    bench = load_benchmark(Path(a.bench))
    scorer = bertscorer(a.device) if a.bertscore else None
    results = [official(bench, Path(r), scorer) for r in a.run]
    for r in results:
        print(f"{r['run']} ({r['model']}): leaderboard (9) {_pct(r['leaderboard_9'])}, mean (10) {_pct(r['mean_10'])}")
        for task, t in r["tasks"].items():
            extra = f", {t['tar_skipped']} skipped by TAR" if "tar_skipped" in t else ""
            extra += f", {t['disagree']} read differently" if "disagree" in t else ""
            extra += f", {t['unscored']} without a reference" if "unscored" in t else ""
            print(
                f"  {task:22} answered {t['answered']:>3}/{t['items']:<3} TAR {_pct(t['tar']):>5}  "
                f"vieval fair {_pct(t['vieval_fair']):>5}{extra}"
            )
    if a.out:
        doc = {
            "tool": "experiments/tar_official.py",
            "rules": "TAR test/evaluate.py (2026-12-07 release), re-implemented",
            "bertscore": getattr(scorer, "versions", None),
            "results": [{k: v for k, v in r.items() if k != "_disagree" or a.keep_ids} for r in results],
        }
        Path(a.out).write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
