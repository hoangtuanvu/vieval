"""Prepare MTVQA's Vietnamese test subset for NeMo Gym: vieval's own preparation at a pinned dataset
revision, exported to Gym rows by vieval.gymio (vieval's prompts and scoring fields).

    cd gym && gym eval prepare --benchmark mtvqa_vi --search-dir . [+prepare_script_args.from_bench=<folder>]
    python gym/benchmarks/mtvqa_vi/prepare.py [--from-bench <folder>] [--media data] [--limit 500]
"""

import sys
from pathlib import Path

BENCHMARK_DIR = Path(__file__).parent
try:
    from vieval import gymio
except ModuleNotFoundError as missing:  # vieval is standard library only: the checkout this benchmark lives in serves
    if missing.name != "vieval":
        raise
    sys.path.insert(0, str(BENCHMARK_DIR.resolve().parents[2]))
    from vieval import gymio

VIEVAL_NAME = "mtvqa-vi"
REVISION = "7cdca63ec6cd71cdd0b52f79fc3176bb9ce36a9c"  # ByteDance/MTVQA on Hugging Face
ITEMS = 884
OUTPUT_FPATH = BENCHMARK_DIR / "data" / "mtvqa_vi_benchmark.jsonl"


def prepare(
    from_bench: str | None = None,
    bench_dir: str | None = None,
    media: str = "file",
    limit: int | None = None,
    seed: int = 2026,
    structured: bool | None = None,
) -> Path:
    """Write the benchmark rows and return their path.

    from_bench: a folder `python -m vieval prepare mtvqa-vi` already wrote (no download). Otherwise vieval
    prepares the dataset at REVISION into bench_dir (default data/vieval/mtvqa-vi), which needs network to
    Hugging Face and vieval's prepare extra. media: file (file:// URLs; vLLM --allowed-local-media-path) or
    data (the bytes inline). limit: vieval's seeded subset, the one `vieval run --limit` asks. structured: None
    constrains closed answers as a default `vieval run` does; False sends no constraint (--so-style none)."""
    return gymio.prepare_public(
        VIEVAL_NAME,
        OUTPUT_FPATH,
        revision=REVISION,
        expected_items=ITEMS,
        from_bench=from_bench,
        bench_dir=bench_dir,
        media=media,
        limit=limit,
        seed=seed,
        structured=structured,
    )


if __name__ == "__main__":
    raise SystemExit(gymio.prepare_cli(prepare))
