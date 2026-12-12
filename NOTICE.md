# Notices and attribution

**vieval** code: Apache License 2.0 (`LICENSE`).

## Benchmarks

`python -m vieval prepare` builds each public benchmark on your machine from its own source. Each keeps its own
licence, which the benchmark's card records (`benchmark.json`, `licence`), and that licence binds what you do with it:
some are for non-commercial use only.

| Benchmark | Source | Licence |
|---|---|---|
| MTVQA (Vietnamese) | https://huggingface.co/datasets/ByteDance/MTVQA | CC BY-NC 4.0 |
| ViInfographicVQA | https://huggingface.co/datasets/VLAI-AIVN/ViInfographicVQA | not stated on the dataset card |
| VMMU | https://huggingface.co/datasets/anvo25/vmmu | MIT |
| OpenViVQA | https://huggingface.co/datasets/uitnlp/OpenViVQA-dataset | MIT |
| ViTextVQA | https://huggingface.co/datasets/minhquan6203/ViTextVQA | CC BY-NC 3.0 (the original's) |
| ViOCRVQA | https://huggingface.co/datasets/xuandin/ViOCRVQA | MIT (the uploader's tag) |
| TAR-Bench | https://huggingface.co/datasets/nvidia/PhysicalAI-Traffic-Anomaly-Reasoning | CC BY 4.0 (annotations); each video source keeps its own licence and terms |

**This repository redistributes none of their images, videos, questions or answers.** `experiments/results/` holds
scores and counts only. The demo's benchmarks (`python -m vieval demo`), the Gym example rows
(`gym/benchmarks/*/data/example.jsonl`) and every test's data are invented.

## TAR-Bench's metrics

`experiments/tar_official.py` re-implements the rules of TAR-Bench's own `test/evaluate.py`. It never runs that code,
and copies none of it.

## Models

The results in `README.md` and `experiments/results/` name the models evaluated, each under its own licence. This
repository holds no model weights.

## Teaser typeface

The README's teasers (`docs/teaser/build_teasers.py`) are set in **Be Vietnam Pro**, © 2021 The Be Vietnam Pro Project
Authors (https://github.com/bettergui/BeVietnamPro), SIL Open Font License 1.1: three weights, vendored unmodified in
`docs/teaser/fonts/` with the licence (`OFL.txt`). The package does not include them.
