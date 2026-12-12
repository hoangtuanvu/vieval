"""Validate the committed example rows the way NeMo Gym does, strictly: ``gym dataset collate --mode
example_validation`` for the vieval_vqa server and each benchmark, then a check that Gym kept every row.
collate drops a row it cannot read and still exits 0, so its own exit status proves nothing.

    cd gym && python3 tools/validate_examples.py        # with Gym's venv first on PATH (the manual CI job)

A fresh checkout holds the example rows only: a benchmark's prepared rows are dataset items, never committed
(`gym eval prepare` makes them), so this and the server's own tests are what CI can run on a checkout.
Standard library only; it runs the ``gym`` command it finds on PATH.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

GYM = Path(__file__).resolve().parents[1]
SERVER_CONFIG = GYM / "resources_servers" / "vieval_vqa" / "configs" / "vieval_vqa.yaml"


def configs() -> list[Path]:
    return [*sorted(GYM.glob("benchmarks/*/config.yaml")), SERVER_CONFIG]


def example_files(config: Path) -> list[str]:
    """The example datasets a config names (``jsonl_fpath: .../example.jsonl``), relative to gym/."""
    text = config.read_text(encoding="utf-8")
    return sorted(set(re.findall(r"(?m)^\s*jsonl_fpath:\s*(\S*example\.jsonl)\s*$", text)))


def rows(path: Path) -> int:
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def kept(path: Path) -> int | None:
    """How many rows collate kept: ``Number of examples`` in the metrics it writes beside the file."""
    metrics = path.with_name(path.stem + "_metrics.json")
    try:
        return int(json.loads(metrics.read_text(encoding="utf-8"))["Number of examples"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def main(argv=None) -> int:
    problems = []
    for config in configs():
        rel = config.relative_to(GYM).as_posix()
        files = example_files(config)
        if not files:
            problems.append(f"{rel}: names no example dataset")
            continue
        out = GYM / "results" / "examples" / (config.parent.name if config.stem == "config" else config.stem)
        for name in files:  # an old count must never pass for this run's
            path = GYM / name
            path.with_name(path.stem + "_metrics.json").unlink(missing_ok=True)
        command = ["gym", "dataset", "collate", "--config", rel, "--mode", "example_validation", "--search-dir", "."]
        argv = [*command, "--output-dir", str(out)]  # the gym command on PATH, with arguments made here
        done = subprocess.run(argv, cwd=GYM, capture_output=True, text=True)  # noqa: S603
        if done.returncode:
            problems.append(f"{rel}: gym dataset collate exited {done.returncode}: {done.stderr.strip()[-500:]}")
            continue
        for name in files:
            path = GYM / name
            have, got = rows(path), kept(path)
            if got != have:
                problems.append(f"{name}: Gym kept {got} of its {have} rows")
            else:
                print(f"ok  {name}: {have} rows")
    for p in problems:
        print(f"NO  {p}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
