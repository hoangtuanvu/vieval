#!/usr/bin/env bash
# Runs on the Brev GPU VM. Zero-shot Vietnamese benchmarks of small VLMs with vLLM + vieval.
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
# shellcheck source=experiments/lib.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"  # vieval_run: exit 3 (incomplete) is recorded, not a failure
export INCOMPLETE=~/incomplete.txt
incomplete_start
LOG=~/bench.log
B=~/bench
R=~/runs
VLLM=~/venv/bin/vllm
cd ~/vieval
log() { echo "== $(date -u +%H:%M:%S) $*" >> "$LOG"; }

if [ ! -x "$VLLM" ]; then
  log "installing uv and vLLM"
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh >> "$LOG" 2>&1
  uv venv ~/venv --python 3.12 >> "$LOG" 2>&1
  uv pip install --python ~/venv/bin/python "vllm==0.35.0" >> "$LOG" 2>&1 || { log "vLLM install FAILED"; exit 1; }
fi
log "vllm $(~/venv/bin/python -c 'import vllm; print(vllm.__version__)' 2>&1 | tail -1)"

for name in mtvqa-vi viinfographicvqa vmmu openvivqa-dev; do
  if [ ! -f "$B/$name/benchmark.json" ]; then
    log "prepare $name"
    uv run --no-project --python 3.12 --with "datasets>=3.0" --with pillow --with huggingface_hub \
      python -m vieval prepare "$name" --out "$B" >> "$LOG" 2>&1 || log "prepare $name FAILED"
  fi
done

run_model() {   # run_model <run name> <hf id> <vieval flags> [vllm flags...]
  local name=$1 model=$2 eflags=$3
  shift 3
  if [ -f "$R/$name/metrics.json" ]; then log "$name already done"; return; fi
  log "$name: serve $model"
  "$VLLM" serve "$model" --port 8000 --max-model-len 8192 --gpu-memory-utilization 0.85 "$@" \
      > ~/vllm-"$name".log 2>&1 &
  local pid=$!
  for _ in $(seq 1 240); do
    curl -s -m 2 localhost:8000/v1/models >/dev/null 2>&1 && break
    kill -0 "$pid" 2>/dev/null || break
    sleep 5
  done
  if ! curl -s -m 2 localhost:8000/v1/models >/dev/null 2>&1; then
    log "$name FAILED to start (see ~/vllm-$name.log)"; kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; return
  fi
  log "$name: ready"
  # shellcheck disable=SC2086
  python3 -m vieval doctor --server http://localhost:8000/v1 $eflags >> "$LOG" 2>&1
  for b in mtvqa-vi viinfographicvqa vmmu openvivqa-dev; do
    # shellcheck disable=SC2086
    vieval_run --server http://localhost:8000/v1 --bench "$B/$b" --workers 8 --limit 500 --no-score \
        --out "$R/$name" $eflags >> "$LOG" 2>&1 || log "$name $b run FAILED"
  done
  python3 -m vieval score "$R/$name" >> "$LOG" 2>&1 || log "$name score FAILED"
  kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; sleep 15
  log "$name: done"
}

MP='{"max_pixels": 602112}'
run_model cosmos3-edge      nvidia/Cosmos3-Edge              "--thinking off" --mm-processor-kwargs "$MP"
run_model qwen3-vl-2b       Qwen/Qwen3-VL-2B-Instruct        ""               --mm-processor-kwargs "$MP"
run_model qwen3-vl-4b       Qwen/Qwen3-VL-4B-Instruct        ""               --mm-processor-kwargs "$MP"
run_model lfm3-vl-2b        LiquidAI/LFM3-VL-2B              "--thinking off"
run_model internvl3.5-2b    OpenGVLab/InternVL3_5-2B-HF      ""
run_model gemma-4-e2b       google/gemma-4-E2B-it            ""
run_model qwen3.5-4b        Qwen/Qwen3.5-4B                  "--thinking off" --mm-processor-kwargs "$MP"
incomplete_summary 2>> "$LOG"
log "ALL DONE"
