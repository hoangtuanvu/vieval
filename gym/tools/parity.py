"""Parity: does the Gym verifier give, for every recorded answer, the score vieval recorded?

For each run folder (run.json, predictions.jsonl, scores.jsonl) and each benchmark in it, every scored
item's recorded prediction is wrapped as a Gym rollout (the row gym/benchmarks/*/prepare.py ships for the
item: ``vieval.gymio.build_row`` with the export's defaults, ``SHIPPED``, plus a Responses object holding the
answer) and verified twice: the ``eval`` reward must equal the run's ``fair`` score in scores.jsonl, the
``official`` reward its ``official`` score. A run asked under other settings than the shipped rows (no
structured outputs where they constrain closed answers, another prompt language) cannot be compared with them:
it is reported, never silently checked against rows built to match it. Items with a clip are compared like
the others (their row carries it as an ``input_video`` part); one whose clip the export refuses is counted
apart (``video``).

    # through the Gym server's verifier (needs nemo-gym: run it with the Gym venv's python)
    ~/.venvs/vieval-gym/bin/python gym/tools/parity.py --runs <runs folder> --bench <bench folder>
    # through vieval.gymio alone (any Python 3.10+)
    python3 gym/tools/parity.py --via gymio --runs <runs folder> --bench <bench folder>

``--runs`` and ``--bench`` take a folder or a folder of folders, repeatable. Benchmarks are matched by
their card's name (run.json's paths may point at another machine). Exit status 1 on any mismatch.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

GYM = Path(__file__).resolve().parents[1]
REPO = GYM.parent
sys.path[:0] = [str(REPO), str(GYM)]

from vieval import gymio  # noqa: E402
from vieval.data import CARD, load_benchmark  # noqa: E402
from vieval.run import read_predictions, resolve_so_style  # noqa: E402

TOLERANCE = 1e-12
# What gym/benchmarks/*/prepare.py export (gymio.prepare_public's defaults): the rows that ship.
SHIPPED = {"run_lang": "vi", "thinking": False, "structured": gymio.structured_default()}


def folders(paths: list[str], marker: str) -> list[Path]:
    """Each path itself when it holds ``marker``, else its subfolders that do."""
    out = []
    for p in map(Path, paths):
        if not p.is_dir():
            raise SystemExit(f"parity: {p} is not a folder")
        if (p / marker).is_file():
            out.append(p)
        else:
            out += sorted(c for c in p.iterdir() if c.is_dir() and (c / marker).is_file())
    return out


def response_for(answer: str, model: str | None) -> dict:
    return {
        "id": "parity",
        "object": "response",
        "created_at": 0,
        "model": model or "parity",
        "status": "completed",
        "parallel_tool_calls": False,
        "tool_choice": "none",
        "tools": [],
        "output": [
            {
                "id": "parity_msg",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": answer, "annotations": []}],
            }
        ],
    }


def make_verify(via: str):
    """A function (row, response, mode) -> reward, through the Gym server's verifier or gymio."""
    if via == "gymio":
        return lambda row, response, mode: gymio.verify(row[gymio.ROW_KEY], response, mode)["reward"]
    from resources_servers.vieval_vqa.app import VievalVqaVerifier, VievalVqaVerifyRequest

    verifiers = {m: VievalVqaVerifier(m) for m in gymio.REWARD_MODES}
    loop = asyncio.new_event_loop()

    def verify(row, response, mode):
        request = VievalVqaVerifyRequest.model_validate(row | {"response": response})
        return loop.run_until_complete(verifiers[mode].verify(request)).reward

    return verify


def parity(run_dir: Path, benches: dict, verify) -> list[dict]:
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    preds = read_predictions(run_dir / "predictions.jsonl")
    scored = run_dir / "scores.jsonl"  # absent after vieval run --no-score, or import-gym without --score
    scores = {}
    for line in scored.read_text(encoding="utf-8").splitlines() if scored.is_file() else []:
        if line.strip():
            s = json.loads(line)
            scores[(s["benchmark"], s["id"])] = s
    try:
        style = resolve_so_style(meta.get("so_style"))  # a run.json without one asked with the default
    except ValueError:
        style = str(meta.get("so_style"))  # not a style this vieval knows: reported below, not compared
    lang = meta.get("lang") or SHIPPED["run_lang"]
    unlike = []
    if style not in ("structured", "guided", "trtedge", "none"):
        unlike.append(f"--so-style {style}, which this vieval does not know")
    elif (style != "none") != SHIPPED["structured"]:
        shipped = "structured" if SHIPPED["structured"] else "none"
        unlike.append(f"--so-style {style}, where the shipped rows ask with {shipped}")
    if lang != SHIPPED["run_lang"]:
        unlike.append(f"--lang {lang}, where the shipped rows ask in {SHIPPED['run_lang']}")
    results = []
    for b in meta.get("benchmarks") or []:
        bench = benches.get(b["name"])
        res = {
            "run": run_dir.name,
            "model": meta.get("model"),
            "benchmark": b["name"],
            "compared": 0,
            "skipped": 0,
            "video": 0,
            "eval_mismatch": 0,
            "official_mismatch": 0,
            "mismatches": [],
        }
        results.append(res)
        if bench is None:
            res["error"] = f"no --bench folder holds {b['name']}"
            continue
        if not scored.is_file():
            res["error"] = f"not scored yet, nothing recorded to compare with: python -m vieval score {run_dir}"
            continue
        if unlike:
            res["error"] = f"the run asked with {'; '.join(unlike)}: its scores are not comparable with them"
            continue
        for item in bench.items(b["split"], limit=b.get("limit"), seed=b.get("seed", 2026)):
            key = (bench.name, item["id"])
            s, rec = scores.get(key), preds.get(key)
            pred = None if not rec or rec.get("error") else rec.get("prediction")
            if s is None or s.get("fair") is None or pred is None:
                res["skipped"] += 1  # no score to compare, or no answer to send
                continue
            try:
                row = gymio.build_row(bench, item, **SHIPPED)
            except ValueError as e:
                if not item.get("video") or "video" not in str(e):
                    raise
                res["video"] += 1  # a clip the export refuses: no row, nothing to verify
                continue
            response = response_for(pred, meta.get("model"))
            got = {mode: verify(row, response, mode) for mode in ("eval", "official")}
            res["compared"] += 1
            for mode, want in (("eval", s["fair"]), ("official", s["official"])):
                if want is None or abs(got[mode] - want) > TOLERANCE:
                    res[f"{mode}_mismatch"] += 1
                    res["mismatches"].append(
                        {
                            "id": item["id"],
                            "mode": mode,
                            "reward": got[mode],
                            "recorded": want,
                            "prediction": pred,
                            "references": item.get("answers"),
                        }
                    )
    return results


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--runs", action="append", required=True, help="a run folder, or a folder of run folders")
    p.add_argument("--bench", action="append", required=True, help="a benchmark folder, or a folder of them")
    p.add_argument(
        "--via",
        choices=["auto", "server", "gymio"],
        default="auto",
        help="server: the Gym server's verifier (needs nemo-gym); gymio: vieval.gymio alone",
    )
    p.add_argument("--report", default=None, help="write every count and mismatch to this JSON file")
    p.add_argument("--show", type=int, default=5, help="mismatches to print per run and benchmark")
    a = p.parse_args(argv)
    via = a.via
    if via == "auto":
        try:
            import nemo_gym  # noqa: F401

            via = "server"
        except ImportError:
            via = "gymio"
    verify = make_verify(via)
    benches = {}
    for folder in folders(a.bench, CARD):
        bench = load_benchmark(folder)
        benches[bench.name] = bench
    results = []
    for run_dir in folders(a.runs, "run.json"):
        results += parity(run_dir, benches, verify)
    print(f"verifier: {'Gym server (resources_servers/vieval_vqa)' if via == 'server' else 'vieval.gymio'}")
    print(f"rows: as shipped ({', '.join(f'{k} {v}' for k, v in SHIPPED.items())})")
    print(f"{'run':24} {'benchmark':18} {'compared':>8} {'skipped':>7} {'video':>5} {'eval≠fair':>9} {'official≠':>9}")
    for r in results:
        print(
            f"{r['run']:24} {r['benchmark']:18} {r['compared']:>8} {r['skipped']:>7} {r['video']:>5} "
            f"{r['eval_mismatch']:>9} {r['official_mismatch']:>9}" + (f"  {r['error']}" if r.get("error") else "")
        )
        for m in r["mismatches"][: a.show]:
            print(
                f"    {m['mode']:8} {m['id']}: reward {m['reward']} vs recorded {m['recorded']} "
                f"(answer {m['prediction']!r}, reference {m['references']!r})"
            )
    total = {
        k: sum(r[k] for r in results) for k in ("compared", "skipped", "video", "eval_mismatch", "official_mismatch")
    }
    print(
        f"{'total':43} {total['compared']:>8} {total['skipped']:>7} {total['video']:>5} {total['eval_mismatch']:>9} "
        f"{total['official_mismatch']:>9}"
    )
    if a.report:
        Path(a.report).write_text(
            json.dumps({"via": via, "rows": SHIPPED, "total": total, "results": results}, ensure_ascii=False, indent=2)
            + "\n",
            encoding="utf-8",
        )
    failed = total["eval_mismatch"] + total["official_mismatch"] + sum(bool(r.get("error")) for r in results)
    return 1 if failed or not total["compared"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
