# GPU runs, 2026-12-10

One NVIDIA L40S (AWS g6e.2xlarge: 8 vCPU, 62 GB, driver 595), vLLM 0.35.0, nemo-gym 0.7.0, and vieval 0.2.0, a development build before release 0.1.0, from its own wheel (`uv build`, then `pip install --no-index` into a fresh venv). The code was branch `gym/video`.

Every file here is an aggregate: `metrics_<run>.json` is a run's metrics.json, unchanged; `parity.json` holds the agreement numbers. There are no answers, no logs and no paths.

## Every item of the four public test sets

`experiments/gpu_runs.sh`'s settings without `--limit`: Vietnamese prompts, greedy decoding, choice questions under a choice constraint, images capped at about 600k pixels (Cosmos3-Edge with `"do_resize": true`), and thinking off where a model has it. That is 8,326 items per model.

| Model | MTVQA-vi (official / fair) | ViInfographicVQA (official code / ANLS) | VMMU (accuracy) | OpenViVQA dev (F1) | Items per second |
|---|---|---|---|---|---|
| Qwen3-VL-4B-Instruct | 29.6 / 36.0 | 64.3 / 57.9 | 31.0 | 38.7 | 15.7 |
| Qwen3-VL-2B-Instruct | 26.0 / 32.0 | 56.7 / 50.4 | 24.4 | 47.3 | 34.5 |
| Cosmos3-Edge | 8.4 / 9.5 | 27.6 / 22.1 | 26.8 | 21.7 | 7.3 |

**How to read the table:**

- **Every item answered.** Each model answered 8,326 of 8,326 items. There was no failed call and no retry, and no item was asked twice.
- **Intervals.** On the full sets a score carries about ±3.3 points on MTVQA-vi, ±2.6 on ViInfographicVQA, ±2.0 on VMMU and ±1.6 on OpenViVQA (`vieval power`).
- **Against the 500-item subsets of 2026-12-09.** Every score is within those subsets' ±4 points. The order of the models holds,
  except on VMMU, where Qwen3-VL-2B and Cosmos3-Edge, both near random, swap places.
- **VMMU.** Random is 25.9. On the full set Qwen3-VL-4B is above it (31.0, 95% interval 29.3–32.8). Qwen3-VL-2B (24.4, 22.7–26.1) and Cosmos3-Edge (26.8, 25.0–28.5) cannot be told apart from it: their intervals hold 25.9.
- **Answer length.** On OpenViVQA, 734 of Qwen3-VL-4B's 3,545 answers and 905 of Cosmos3-Edge's ran past the 96-token limit (Qwen3-VL-2B: 107). Token F1 punishes them.
- **Language.** On MTVQA-vi items whose reference is Vietnamese, the answers were Vietnamese 81% of the time (4B), 80% (2B) and 66% (Cosmos3-Edge).
- **Throughput.** Items per second over the four sets, with 8 workers on one L40S. Cosmos3-Edge's VMMU pages alone took 499 s.
- **Resume.** Qwen3-VL-2B's OpenViVQA run got a Ctrl-C after 61 s. It kept its 1,793 answers and said so ("interrupted: ... keeps every answer so far"). The same command again asked the other 1,752 and nothing twice.

## NeMo Gym against `vieval run` (Qwen3-VL-2B-Instruct, 500 seeded items per benchmark)

The Gym rows came from `gym eval prepare ... +prepare_script_args.limit=500`. They hold the same 500 items per benchmark as `vieval run --limit 500` (checked id by id, and against the 2026-12-09 run). Gym ran them with `gym eval run --model-type vllm_model`, and `vieval import-gym --score` brought them back. `vieval run` then asked the same items on the same server, as the rows ask them: images as file:// URLs, no choice constraint, thinking off.

| Benchmark | Gym and `vieval run`: same answer | same score | Gym − `vieval run` (fair) | Gym against 2026-12-09: same answer, Δ fair | `vieval run` against 2026-12-09 | `vieval run` again, the baseline's settings, against 2026-12-09 |
|---|---|---|---|---|---|---|
| MTVQA-vi | 92.0% | 99.2% | +0.0 | 93.2%, −0.4 | 90.2%, −0.4 | 93.0%, −0.2 |
| ViInfographicVQA | 94.2% | 97.8% | +0.4 | 95.4%, +0.9 | 94.4%, +0.5 | 95.4%, +0.6 |
| OpenViVQA dev | 87.6% | 90.2% | −0.1 | 86.6%, −0.0 | 86.4%, +0.1 | 88.2%, +0.0 |
| VMMU, no choice constraint | 21.6% | 92.2% | −3.0 | 0.0%, −11.4 | 0.0%, −8.4 | |
| VMMU, the choice constraint on both sides | 99.8% | 100% | 0.0 | 99.4%, +0.2 | +0.2 | 99.4%, −0.2 |

Scores (official / fair), Gym run first, then `vieval run`: MTVQA-vi 27.0 / 32.4 and 27.4 / 32.4; ViInfographicVQA 57.1 / 51.1 and 56.6 / 50.7; OpenViVQA dev 46.8 / 46.8 and 46.9 / 46.9; VMMU without the constraint 15.4 / 16.6 and 17.8 / 19.6, with it 28.2 and 28.2. The 2026-12-09 run had 27.4 / 32.8, 56.6 / 50.2, 46.8 and 28.0. `parity.json` holds no same-answer share for `vieval run` under the constraint against 2026-12-09, so that cell gives the difference of the fair scores alone.

**How to read the table:**

- **The floor.** vLLM's greedy decoding is not bit-reproducible under concurrent batching. Two repeats of the same MTVQA-vi rows inside one Gym run gave the same answer 96.6% of the time (the same reward 99.4%). `vieval run` with the 2026-12-09 baseline's own settings, a day later on a new machine, matched 88–95% of its free-text answers and 99.4% of its one-letter VMMU answers. Gym against `vieval run` sits at that floor: the two paths differ about as much as two runs of either.
- **Short answers agree, long ones drift.** A one-letter VMMU answer under the constraint agreed 99.8% of the time. OpenViVQA's sentences agreed 87.6%. Unconstrained VMMU answers run to hundreds of tokens and agreed 21.6%, while their scores agreed 92.2%.
- **The choice constraint.** The rows `gym eval prepare` wrote then carried none (since 0.1.0 they carry it by default): they ask what `vieval run --so-style none --thinking off` asks. On VMMU that costs Qwen3-VL-2B 11 points against the baseline (16.6 against 28.0). Exported with `vieval export-gym --structured` and run through `gym env start` and `gym eval run --no-serve --input`, the same rows scored 28.2, as `vieval run` did.
- **Official against fair.** `gym eval reverify` with `reward_mode=official` reproduced vieval's official score exactly on all four benchmarks (27.0, 57.1, 15.4, 46.8), and the run's own rewards were vieval's fair scores (32.4, 51.1, 16.6, 46.8). `gym eval compare` of the same MTVQA-vi answers, two repeats, official against fair: −5.3 points [−7.1, −3.5], with 27 items going from pass to fail and 1 from fail to pass. That is the reference-dot rule.
- **file:// or data:.** The same Gym rows with the images inline gave the same answers within the floor (92.2% and 94.8% the same, scores within 0.3). They made 310 MB of rows for 500 MTVQA-vi items instead of 0.6 MB, 833 MB of rollouts for 1,000 items instead of 4 MB, and a run of 71 s instead of 50 s.
- **vllm_model's `uses_reasoning_parser`.** False instead of the default true changed nothing here (92.8% the same answers, +0.2), on a server without a reasoning parser.
