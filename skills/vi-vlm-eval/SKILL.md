---
name: vi-vlm-eval
description: Evaluate a vision-language model in Vietnamese with vieval - check the endpoint, run the benchmarks, read the scores fairly, compare checkpoints and write the progress card. Use when asked to evaluate, benchmark or compare a VLM (or a training checkpoint) on Vietnamese image, document or video questions.
---

# Evaluate a VLM in Vietnamese with vieval

vieval runs on the Python standard library: no install is needed on the evaluation machine.
Run every command from the folder that holds `vieval/` (the repository, or an unpacked bundle).

## Steps

1. **Check the endpoint** (vLLM, NIM, SGLang, trtllm-serve or a hosted API):

   ```bash
   python -m vieval doctor --server http://<host>:8000/v1
   ```

   - `image input` must be `ok`: the answer to the red image says "đỏ". `??` means it answered something
     else, so the image may not be reaching the model: stop and report.
   - For a set of clips, add `--video <one of its clips>`. A server started for clips only refuses images:
     `image input` is then `??` with "the server reads no images", which is fine for clips only, and
     `video input` must be `ok`.
   - doctor exits 1 when the `--so-style` you pass it (default `structured`) is not applied: a run with
     that style would stop at once.
   - Note which structured-output style works (`structured` for current vLLM, `guided` for vLLM
     before 0.12, which removed the `guided_*` fields). Use it as `--so-style`. If neither works,
     use `--so-style none`.
2. **Check the benchmarks** you were given: `python -m vieval check bench/<name>` for each one.
   Fix every problem it lists before you run anything.
3. **Smoke run:** 20 items per benchmark, into a throwaway folder.

   ```bash
   python -m vieval run --server <url> --bench bench/<a> --bench bench/<b> --limit 20 --out runs/smoke
   ```

   Open `runs/smoke/predictions.jsonl` and read five answers. Each should be short and in
   Vietnamese, with a letter for each choice question.
4. **Full run:** the same command with a run name that says what it is (`runs/<model>-<checkpoint>`)
   and without `--limit`. Keep the same `--limit` and `--seed` for every run you will compare.
   A stopped run resumes when you run the same command again.
5. **Read out:**

   ```bash
   python -m vieval report runs/<baseline> runs/<new> --out report.html
   python -m vieval card runs/<baseline> runs/<new>         # the block for the team's tracking doc
   python -m vieval review runs/<new> --out review.csv --n 30
   ```

   For people who want to browse every answer next to its image, compare runs or review in a
   browser: `python -m vieval serve --runs runs --bench bench` (127.0.0.1:8765, reached through an
   SSH tunnel; any other `--host` needs `--token-file` and TLS, `--tls-cert`/`--tls-key`).

## Stop and report instead of going on when

- the run stops with "structured outputs were not applied": the `--so-style` is wrong for this
  server;
- the run exits 3 or says *incomplete*: calls failed (`Errors` in Run health). `--max-errors 1%` tolerates
  1%; more, or more than 2% of answers unparsed, means the endpoint needs fixing first;
- the run refuses to start with "media over the base64 cap": send clips as files or over http
  (`--video-mode file` or `http`), or raise `--max-base64-mb` if the server and memory allow;
- the run warns "items name media not found on this machine", or answers say "media not found on this
  machine": the images or clips are not where the benchmark says (`vieval check` lists them);
- `Cut` is not 0: answers hit `max_tokens`, so raise it in the benchmark card;
- the two runs you compare were made on different items: different `--limit`, `--seed` or
  benchmark files. `report` pairs items by id; say so if there are few common items.

## What to report

- **The scoreboard:** the fair score and the official score per benchmark.
  - Fair applies the Vietnamese normalisations: NFC, tone placement, i/y, numbers.
  - Official is the benchmark's own scoring, comparable with published numbers.
  - Never mix the two in one comparison.
- **For each change between runs, the verdict from "Run against run".** A change that says "no
  evidence of a change" is noise; say so plainly, even when the points look large.
- **Where the points go.**
  - Large `+tone` or `+i/y` steps mean the official scorer marks right answers wrong.
  - A large `+diacritics only` means the model knows the answer but writes broken Vietnamese.
    That is a data and model issue for the training owners, not a scoring issue.
- **Language fidelity:** the share of Vietnamese answers, and any other-script leaks (Chinese
  characters).
- **Run health:** errors, unparsed answers, cut answers, and latency p50 and p95.

Hand data and training findings to the people who own the data and the model; don't propose
training changes yourself unless asked.
