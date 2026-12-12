#!/usr/bin/env bash
# The commands behind the README's "Measured" section. Run from the repository root on a machine
# with internet (preparation) and a model server (runs). On a GPU server, replace experiments/hf_server.py
# with `vllm serve <model>`; the vieval commands stay the same.
set -euo pipefail
OUT=${OUT:-work}
B=$OUT/bench
R=$OUT/runs
mkdir -p "$OUT"
PYTHON=${PYTHON:-python}
INCOMPLETE=${INCOMPLETE:-$OUT/incomplete.txt}  # vieval_run records each run that exits 3 here, and goes on
# shellcheck source=experiments/lib.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
incomplete_start

# 1. Public benchmarks (connected side). --text-only is enough for the census.
for name in openvivqa-dev mtvqa-vi viinfographicvqa vmmu; do
  uv run --no-project --with "datasets>=3.0" --with pillow --with huggingface_hub \
      python -m vieval prepare "$name" --out "$B"
done
for name in vitextvqa viocrvqa; do
  uv run --no-project --with "datasets>=3.0" --with pillow --with huggingface_hub \
      python -m vieval prepare "$name" --out "$B" --text-only
done

# 2. How the references are spelled, and what that costs under exact match (no model).
for name in vitextvqa viocrvqa openvivqa-dev mtvqa-vi viinfographicvqa; do
  python -m vieval census "$B/$name" > "$OUT/census-$name.json"
done

# 3. Zero-shot runs. Serve each model in turn on port 8009, for example:
#    uv run --no-project --python 3.12 --with torch --with torchvision --with "transformers>=5.0" \
#        --with pillow --with accelerate python experiments/hf_server.py --model Qwen/Qwen3-VL-2B-Instruct
MODEL_DIR=${MODEL_DIR:?set MODEL_DIR to the run folder name, e.g. qwen3-vl-2b}
S=http://127.0.0.1:8009/v1
python -m vieval doctor --server "$S"
# Exit 3 (incomplete: failed calls beyond --max-errors) is recorded and the next run goes on; run the
# same command again later to ask the rest. Any other failure stops the script.
vieval_run --server "$S" --bench "$B/openvivqa-dev" --limit 400 --workers 1 --out "$R/$MODEL_DIR"
vieval_run --server "$S" --bench "$B/mtvqa-vi" --workers 1 --out "$R/$MODEL_DIR"
vieval_run --server "$S" --bench "$B/viinfographicvqa" --limit 400 --workers 1 --out "$R/$MODEL_DIR"
vieval_run --server "$S" --bench "$B/vmmu" --limit 400 --workers 1 --out "$R/$MODEL_DIR"
incomplete_summary

# 4. Read out, once every model has run:
#    python -m vieval report "$R/qwen3-vl-2b" "$R/qwen3-vl-4b" "$R/cosmos3-edge" --out "$OUT/report.html"
