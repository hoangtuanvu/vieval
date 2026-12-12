# vieval: evaluate vision-language models in Vietnamese

![One answer scored twice: the official score is 0 because the tone mark sits on another letter, the fair score is 1 because it is the same word; without its diacritics the answer scores 0 both ways](docs/assets/teaser/anim-1.gif)

Evaluate a vision-language model (VLM) on Vietnamese questions:
- public image, document and exam benchmarks;
- video QA;
- your own camera test sets.

It works with any OpenAI-compatible endpoint (vLLM, NIM, SGLang, TensorRT-LLM's `trtllm-serve`, a hosted API). The evaluation machine needs Python 3.10+ and nothing else, so it runs on an air-gapped GPU cluster as it is.

```bash
python -m vieval demo                      # the whole loop in two seconds, no GPU, no model
python -m vieval serve --runs demo-out/runs --bench demo-out/bench    # its web page: http://127.0.0.1:8765/
```

![The web page on the demo: one leaderboard with fair and official scores, where the points go, a native reader checking an answer, and two runs compared](docs/assets/teaser/anim-2.gif)

**What it gives a team that trains its own Vietnamese VLM:**
- **One command per checkpoint.** You get a scoreboard and a verdict for each benchmark, telling you whether the change is real or noise.
- **Scores that are fair to Vietnamese:**
  - the benchmark's official number, so you can compare with published results;
  - a fair number that stops penalising correct answers spelled in another accepted form;
  - every step in between, so you can see where the points go.
- **Checks no benchmark reports:**
  - does the model answer in Vietnamese;
  - does it leak Chinese characters or English words;
  - is it right in content but wrong in diacritics.
- **Your own test sets** plug in as a folder with a JSONL file. No code. Results can be broken down by event type or camera.
- **Video question answering**, TAR-style: one clip per question, sent the way the server reads it (file, base64 or http), and played in the web page.
- **Test sets whose answers are withheld** still run: such a benchmark is unscored, the report measures what needs no reference (answered, format, language, latency, cut answers), and a native reader judges the answers.
- **A progress card** for the team's tracking doc, and a sheet of the most informative answers for a native reviewer.
- **A web page for the whole team** (`python -m vieval serve`): a leaderboard, every answer next to its image, two runs compared item by item, new runs and a native reviewer. The package serves it itself, so it works on the cluster.

## Install

The evaluation side needs Python 3.10 or later and nothing else. vieval is on no package registry.

- **From the source, without installing:** `python3 -m vieval <command>` in the repository, or in an unpacked bundle.
- **As a package:** build the wheel once (`uv build --out-dir dist`), then `pip install --no-index --no-deps dist/vieval-<version>-py3-none-any.whl` in a virtual environment gives the `vieval` command.
- **On an air-gapped cluster:** one archive carries the code, the wheel and the benchmarks, and every file is checked on the other side (see "Benchmarks"). [docs/operations.md](docs/operations.md) covers the service, the container, upgrades and rollback.

## Why it exists

Evaluating a Vietnamese VLM with tools built for English goes wrong in five ways. Each module here addresses one of them.

1. **Two accepted spellings of the same word.**
   - Tone placement varies: *hòa* and *hoà*, *khỏe* and *khoẻ*, *thủy* and *thuỷ*.
   - i and y vary: *kỹ* and *kĩ*, *công ty* and *công ti*.
   - Decomposed and composed Unicode look identical on screen but differ as strings.
   - An exact-match scorer marks a correct answer wrong when the model and the annotator chose different forms. `vieval.text` normalises each of these on its own rung, and the report shows what each rung is worth. `census` measures, from the data alone, how much a benchmark's own references mix the forms.
2. **Scorers that read English only.**
   - Example: the official scorer of NVIDIA's TAR traffic-anomaly benchmark extracts "yes/no" and grades open answers with English BERTScore. Answers in Vietnamese ("Có", "Không") parse as nothing.
   - Measured on 420 TAR answers, that scorer put a right Vietnamese answer above a hard wrong one only 49% of the time. A multilingual scorer against translated references did it 99.5% of the time (the TAR experiments, 2026-12-07).
   - Here, closed answers use structured outputs and Vietnamese-aware parsing ("Đáp án: B", "Không có", "Vâng").
3. **Small test sets can't see small gains.**
   - A benchmark of 500 items cannot see a 2-point gain.
   - Every score carries a 95% interval, and every comparison between runs is a paired test on the same items.
   - `power` says in advance how big a change each benchmark can detect.
4. **Language mixing.** Many open models answer Vietnamese questions in a mix of Vietnamese, English and Chinese. The report measures it on every run.
5. **Air-gapped clusters.**
   - The evaluation side is standard-library Python, enforced by a test.
   - `pack` puts the code and the benchmarks into one archive with a SHA-256 per file.
   - `unpack` checks every file before it writes anything.

## Measured

The census and the first laptop runs (2026-12-09) come from `experiments/reference_runs.sh`; each GPU section gives its date and says how it was run. Every file behind these numbers is in `experiments/results/`.

### Official scorers that misjudge Vietnamese

- **MTVQA** (Vietnamese test subset, 884 questions).
  - The official `scripts/acc.py` lowercases both sides and removes "." from the model's answer, but not from the reference.
  - 190 of the 884 references (21.5%) contain a dot, so no answer can match them. The official ceiling is 78.5%.
  - In a laptop run of Qwen3-VL-2B on all 884 questions (`experiments/results/metrics_qwen3-vl-2b.json`), 51 answers were right and scored wrong. Examples:
    - "RD-2035 N1.E" and "www.vinid.net", each identical to its reference;
    - "Tôm chua cay" against "Tôm chua cay.".
  - VLMEvalKit and lmms-eval strip dots on both sides, so a published MTVQA-vi number depends on the tool that made it.
- **ViInfographicVQA.**
  - The paper defines ANLS. Its official code (`src/common/metrics.py`) scores `Levenshtein.ratio` instead, an insert/delete ratio.
  - Half of a two-part answer ("nam bộ" for "nam bộ, tây nguyên") gets 0 under ANLS and 0.5 under the code.
- **What vieval does about it:** both scorers are reproduced exactly as written (the official score), and the corrected score is reported beside each (the fair score).

### What the references' own spelling costs, before any model answers

This is `python -m vieval census`.
- A word spelled both ways means the benchmark's references themselves use both forms.
- The last column is a lower bound. A model that writes every word the way most references do still loses these items under exact match.

| Benchmark (split, items) | Decomposed-Unicode references | Words spelled both ways | Items lost by a per-word-consistent model |
|---|---|---|---|
| MTVQA-vi (test, 884) | 3 | 2 | 0.2%, plus 21.5% to the dot rule |
| ViInfographicVQA (single_test, 1,374) | 0 | 5 | 1.7% |
| ViTextVQA (test, 10,028) | 0 | 15 | 0.4% |
| ViOCRVQA (test, 18,601) | 44 | 27 | 1.3% |
| OpenViVQA (dev, 3,545) | 81 (2.3%) | 11 | 0.6% |

Examples: "kỹ" 549 times against "kĩ" 32 times, and "hóa" 192 against "hoá" 22 (ViOCRVQA); "ty" 40 against "ti" 1 (OpenViVQA).

### Zero-shot, six models of 4B parameters or fewer (GPU, 2026-12-09)

**How it was run.** vLLM 0.35.0 on one L40S, driven by `experiments/gpu_runs.sh`:
- 500 seeded items per benchmark, the same items for every model.
- Vietnamese prompts, greedy decoding, choice questions under a choice constraint.
- Images capped at about 600k pixels; Cosmos3-Edge needs `"do_resize": true` for the cap to apply.
- Thinking off where a model has it.

The metrics are in `experiments/results/gpu-2026-12-09/`.

| Model | MTVQA-vi (official / fair) | ViInfographicVQA (official code / ANLS) | VMMU (accuracy) | OpenViVQA dev (F1) |
|---|---|---|---|---|
| Qwen3-VL-4B-Instruct | 33.0 / 39.6 | 62.4 / 54.6 | 29.6 | 37.8 |
| Qwen3-VL-2B-Instruct | 27.4 / 32.8 | 56.6 / 50.2 | 28.0 | 46.8 |
| InternVL3.5-2B | 26.6 / 32.2 | 55.5 / 49.1 | 29.6 | 44.7 |
| LFM3-VL-2B | 24.4 / 29.4 | 58.9 / 52.8 | 26.2 | 42.5 |
| Gemma-4-E2B-it | 19.0 / 22.2 | 39.5 / 35.0 | 27.6 | 26.7 |
| Cosmos3-Edge | 9.0 / 9.8 | 29.5 / 23.6 | 25.0 | 22.0 |

**How to read the table:**
- **Intervals.** On 500 items a score carries about ±4 points.
- **VMMU.** On these 500 items every model sits near random, which is 25.9. On every item of the set, Qwen3-VL-4B is above it (next section).
- **Cosmos3-Edge.** On items whose reference is Vietnamese, it answers in Vietnamese 67% of the time on MTVQA-vi, against 80–85% for the others.
- **Answer length.** On OpenViVQA, 116–170 of the answers of Qwen3-VL-4B and Gemma-4-E2B ran past the 96-token limit. Token F1 punishes their longer answers, and Run health shows it.
- **Not measured.** Qwen3.5-4B did not start on vLLM 0.35.0 with these flags.

**The first laptop runs** (Apple silicon, 50–150 items, `experiments/results/`) ranked the models the same way, except on VMMU, where all three sat near random and Qwen3-VL-2B came out above Qwen3-VL-4B.

### Every item of the four sets, three models (GPU, 2026-12-10)

The settings of the table above without `--limit`: every item of the four sets, 8,326 per model, each one answered. The metrics, and a check of NeMo Gym against `vieval run` on the same server, are in `experiments/results/gpu-2026-12-10/`.

| Model, every item | MTVQA-vi (official / fair) | ViInfographicVQA (official code / ANLS) | VMMU (accuracy) | OpenViVQA dev (F1) |
|---|---|---|---|---|
| Qwen3-VL-4B-Instruct | 29.6 / 36.0 | 64.3 / 57.9 | 31.0 | 38.7 |
| Qwen3-VL-2B-Instruct | 26.0 / 32.0 | 56.7 / 50.4 | 24.4 | 47.3 |
| Cosmos3-Edge | 8.4 / 9.5 | 27.6 / 22.1 | 26.8 | 21.7 |

- **Intervals.** On every item a score carries about ±3.3 points on MTVQA-vi, ±2.6 on ViInfographicVQA, ±2.0 on VMMU and ±1.6 on OpenViVQA.
- **Against the 500 items.** Every score is within their ±4 points, and the models keep their order, except on VMMU, where Qwen3-VL-2B and Cosmos3-Edge, both near random, swap places.
- **VMMU, every item.** Random is 25.9. Qwen3-VL-4B is above it (31.0, 95% interval 29.3–32.8). Qwen3-VL-2B (24.4, 22.7–26.1) and Cosmos3-Edge (26.8, 25.0–28.5) cannot be told apart from it: their intervals hold 25.9.

### Video: TAR-Bench, English (GPU, 2026-12-10)

**How it was run.**
- **Hardware and software:** four L40S, one vLLM 0.35.0 server each; vieval installed from its wheel.
- **The set:** TAR-Bench's test set (AI City Challenge 2026 Track 3; its reference answers were released on 2026-12-07), with TAR's own English questions.
  - 79 of its 80 clips: YouTube age-restricts the source of the other one. That leaves 948 of the 960 items.
- **Settings:** 32 frames per clip, greedy decoding, closed items under a choice constraint.
- **TAR's own metrics** come from `experiments/tar_official.py`: the rules of TAR's `evaluate.py`, re-implemented, with BERTScore.

The metrics are in `experiments/results/gpu-2026-12-10-video/`.

| Model | Yes/no | Choice | Temporal (mIoU) | TAR, 9 tasks | TAR, 10 tasks |
|---|---|---|---|---|---|
| Qwen3-VL-8B-Instruct | 56.3 | 64.6 | 23.9 | 31.2 | 30.5 |
| Qwen3-VL-4B-Instruct | 54.4 | 54.4 | 20.2 | 29.9 | 29.0 |
| Qwen3-VL-2B-Instruct | 52.5 | 49.4 | 20.8 | 29.1 | 28.2 |
| Cosmos3-Edge | 52.5 | 68.4 | 14.9 | 31.5 | 29.9 |

**How to read the table:**
- **An outside check.** The TAR paper reports 30.9 for Qwen3-VL-8B-Instruct on the same ten tasks ([arXiv 2608.10317](https://arxiv.org/abs/2608.10317), Table 3). This run gives 30.5, with every task within 3.3 points.
- **vieval's closed scores are TAR's.**
  - On these runs, vieval's yes/no, choice and temporal scores equal TAR's rules on every answer.
  - With free-text answers the two part on 2 of 316 items: TAR leaves an unreadable temporal answer out of its mean, and vieval scores it 0.
- **The same scores by any path.** These all score within 0.2 points of each other, which is inside the run-to-run noise (a second identical run moved 0.08):
  - the clip sent as a file, in base64 or over http;
  - the same rows run through NeMo Gym.
- **Old codecs decode.** The 52 MPEG-4 Part 2 clips of TAR's dev set decode in vLLM 0.35: all 1,200 dev items were answered.
- **Cosmos3-Edge may not be zero-shot here.** The TAR paper lists its siblings Cosmos3-Nano and Cosmos3-Super as exposed to TAR in training.
- **English only.** These runs are in English. `from-tar --questions` scores a translated TAR-Bench the same way, with the closed items in either language.

### How big a change each set can detect

This is `python -m vieval power`, for a paired comparison at 80% power.

| Set | Items | ±95%, one run | Detectable change (10–25% of items disagree) |
|---|---|---|---|
| MTVQA-vi | 884 | 3.3 | 3.0–4.7 |
| ViInfographicVQA | 1,374 | 2.6 | 2.4–3.8 |
| VMMU, single-question | 2,523 | 2.0 | 1.8–2.8 |
| OpenViVQA dev | 3,545 | 1.6 | 1.5–2.4 |
| Your own set, 100 questions | 100 | 9.8 | 8.9–14.0 |
| Your own set, 400 questions | 400 | 4.9 | 4.4–7.0 |

### Framework coverage (checked in the frameworks' source)

- **VLMEvalKit and lmms-eval** include MTVQA and none of the other benchmarks above.
- **NeMo Evaluator** entered maintenance mode and is archived on 2026-12-30; NVIDIA recommends NeMo Gym for new evaluations. vieval's scorers are a NeMo Gym environment in `gym/` (see "NeMo Gym" below).
- **Video:** no public Vietnamese video QA benchmark was found. The closest is the Zalo AI Challenge 2025 RoadBuddy track (dashcam traffic QA), available only as third-party re-uploads under CC-BY-NC-4.0.

## Run it on your model

```bash
# 0. On the GPU server: serve the model (vLLM shown; any OpenAI-compatible server works)
vllm serve <model> --port 8000

# 1. What does this endpoint support? (images, structured outputs, the thinking switch)
python -m vieval doctor --server http://localhost:8000/v1

# 2. Benchmarks: public ones are prepared on a connected machine (see "Benchmarks"); yours with `new`
python -m vieval check bench/<name>

# 3. A smoke run on 20 items each, then the full run
python -m vieval run --server http://localhost:8000/v1 --bench bench/<a> --bench bench/<b> --limit 20 --out runs/smoke
python -m vieval run --server http://localhost:8000/v1 --bench bench/<a> --bench bench/<b> --out runs/ckpt-0100

# 4. Read out: the first run is the baseline
python -m vieval report runs/ckpt-0000 runs/ckpt-0100 --out report.html
python -m vieval card runs/ckpt-0000 runs/ckpt-0100          # Markdown for the tracking doc
python -m vieval review runs/ckpt-0100 --out review.csv       # 30 answers per benchmark for a native reader
```

- **API key:** an endpoint that needs one gets it from `VIEVAL_API_KEY` (or `NVIDIA_API_KEY`, `OPENAI_API_KEY`), sent to the `--server` address only. A key a server quotes back in an error is redacted from what the run keeps and prints.
- **Runs resume:** run the same command again after a stop, a crash or Ctrl-C. Answered items are not asked again; failed ones are.
- **Settings are recorded, and kept.** run.json records how the answers were generated (model, language, system prompt, extra body, structured-output style, thinking, max tokens per task, image and video modes, temperature, seed) and the SHA-256 of each benchmark's card and split. A resume under other settings, or after a benchmark file changed, is refused; `--allow-changed-settings` resumes anyway and records the change. `score` checks the benchmark files against those hashes: a change is a warning, and `score --strict` refuses.
- **A failed call is no answer, not a wrong one.** Its item is left out of the scores and of run-against-run pairs, and the run is *incomplete*: run.json, metrics.json, the report, the card and the web page all say so, with the counts. `--max-errors N` or `N%` (default 0) is how many items may end without an answer and the command still exit 0; above it, `run` exits 3. `finished` is set only when every item has an answer.
- **Retries:** a busy (429, 5xx) or unreachable server is retried `--retries` times (default 3), after the server's `Retry-After` or a jittered wait. A request left unanswered for `--timeout` seconds is retried once; an answer must also arrive in full within that time once it begins, and one over 64 MB is a failed call. After `--max-consecutive-failures` calls in a row (default 20) could not reach the endpoint, the run stops early, incomplete. No call follows a redirect.
- **Media missing on this machine:** before it sends anything, the run warns how many items name an image or clip that is not under the benchmark's folder (or its `media_root`), with the first paths. In file mode they are still asked, since the server reads the path itself; one the server fails is recorded at once as `media not found on this machine: <path>`, not retried and not counted toward `--max-consecutive-failures` (it still counts toward `--max-errors`). In base64 mode they fail without being sent. Media over http (`--media-base-url`) are not looked for here.
- **One process per run folder:** `run`, `score` and the web app's jobs hold `<out>/.vieval.lock` while they work. A second one refuses and names the holder (host, pid, start, command). A lock left by a process that is gone from this machine is taken over with a warning; `--break-lock` clears any other once you know its holder is gone.
- **Ctrl-C** stops a run at once: requests in flight are dropped, run.json says *interrupted*, and the command exits 130 (143 on SIGTERM) without a traceback.
- **Fixed items:** `--limit N` (1 or more) takes the same seeded subset every time, so runs compare item by item.
- **Structured outputs:** use `--so-style structured` (the default, for current vLLM), `guided` for vLLM before 0.12 (which removed the `guided_*` fields), or `none`.
- **Video:** see "Video" below.
- **Thinking:** `--thinking off` sends `chat_template_kwargs.enable_thinking=false`.
- **A run stops early if structured outputs are ignored.** If the server returns free text where a letter was required, the run stops at once instead of wasting an hour.

### Exit codes

Every command uses the same codes, so a script or a CI job can tell what happened:

| Code | Meaning |
|---|---|
| 0 | Done. For `run`: every item has an answer, or the failures stay within `--max-errors`. |
| 1 | A check found a problem: `check`, `verify`, `unpack`, `doctor`, `score --strict`, `health` (the server did not say ok). Also an unexpected error. |
| 2 | Refused, or stopped on a configuration problem; nothing more was sent. Bad arguments (a path that does not exist, a folder that is not a benchmark or a scored run, an unknown name), a server whose model list does not answer when no `--model` is given, a missing `prepare` extra, a run folder locked by another process, a folder holding another model's run or other settings, structured outputs the server ignores, a file written by a newer vieval, `serve` without the token or TLS it needs. Always one line on stderr, never a traceback; a refused run leaves no folder behind. |
| 3 | Incomplete: more items without an answer than `--max-errors` allows, or the endpoint stopped answering. Run the same command again to ask the rest. |
| 130 | Interrupted by Ctrl-C (143 by SIGTERM). Run the same command again to resume. |

A coding agent can run all of this from `skills/vi-vlm-eval/SKILL.md`.

### Video

An item with `"video": "<path>"` is one request with one `video_url` part, followed by the question. The server picks the frames. `--video-mode` says how the clip travels:
- `file` (the default): a `file://` URL the server reads itself. Start vLLM with `--allowed-local-media-path` set to a folder above the clips.
- `base64`: the clip's bytes in the request, for a server on another machine. Requests grow with the clip.
- `http`: `--media-base-url` plus the item's path, from any static file server next to the clips (`python -m http.server --directory /data/videos 8080`).

```bash
# vLLM with video (flags of recent vLLM; check them against your version)
vllm serve <model> --port 8000 --max-model-len 32768 \
    --allowed-local-media-path /data/videos \
    --limit-mm-per-prompt '{"image": 0, "video": 1}' \
    --media-io-kwargs '{"video": {"num_frames": 32}}'

# check that the server reads a clip the way the run will send it, then run
python -m vieval doctor --server http://localhost:8000/v1 --video /data/videos/<a clip>.mp4
python -m vieval run --server http://localhost:8000/v1 --bench bench/<video set> --limit 24 --out runs/smoke
```

- **A server for clips only** (`"image": 0` above) refuses doctor's red image. With `--video`, doctor goes on: it asks the structured-output and thinking checks without an image, and once the clip is read it marks image input `??` (the server reads no images, which is fine for a set of clips only) and exits 0. Without `--video`, it stops at `NO image input`.
- A model's own frame or fps settings go in each request with `--extra-body`, e.g. `'{"mm_processor_kwargs": {"fps": 2}}'` for the Qwen-VL family.
- Video answers are long: the TAR cards allow 1,024 tokens for open answers, and Run health counts the answers cut at that limit.

## Benchmarks without references (unscored)

Some test sets keep their answers back: a leaderboard scores them on its own server. vieval runs them anyway. The card says `"references": "withheld"` and the items carry `"answers": []`; `check` accepts that, and nothing else changes in the run.

Such a benchmark has no score. Every report, the progress card and the web pages call it **unscored (references withheld)** and show instead what needs no reference:
- **answered:** how many items got an answer, and how many calls failed;
- **parsed and valid**, for closed items: a scorer can read the answer (`parsed`), and it has exactly the requested form (`valid`): the yes/no word of the language asked in (Có/Không), a bare option letter, or one `{"start", "end"}` JSON span;
- **language:** whether text answers are in the language they were asked in, and any other script;
- **cut answers and latency.**

A native reader then judges the answers on the review page, which puts them right after the scorer's own doubtful cases; the run page shows how many the reader found right.

`"references": "partial"` mixes both: items without a reference are measured, the others scored, and the score says how many items it covers. A TAR set built in Vietnamese is one: its closed items need no translation, but an open item asked in Vietnamese has only TAR's English reference, so it is left unscored rather than scored by token overlap between two languages.

## Web platform

`python -m vieval serve` puts every run in a folder behind one web page. Like the rest of the tool it is standard-library Python. The page is plain HTML, CSS and JavaScript shipped inside the package: no CDN, no web font, no outside script, so it works on an air-gapped cluster.

```bash
python -m vieval serve --runs runs --bench bench      # then open http://127.0.0.1:8765/
# the runs are on a GPU server: tunnel from your laptop, then open http://localhost:8765/
ssh -L 8765:127.0.0.1:8765 <gpu-host>
```

| Page | What it shows |
|---|---|
| Leaderboard | Every run on every benchmark: the fair score with its 95% interval, the official score beside it, the number of items. An incomplete score says why under it, e.g. "12 with no clip or image on this machine". Shading compares the runs within a column. Sort by any column; tick two runs to compare them |
| Run | An incomplete run first lists why items have no answer, each reason with what to do: failed calls by kind (a clip or image not on this machine, refused by the server, no reply, an unusable reply, an address the page may not call, a request this machine could not send), then items not asked, or with no Gym rollout for a run imported from Gym. Per benchmark: the scoreboard, where the points go (raw → NFC → basic → tone → i/y → number, then right except for diacritics), language fidelity, run health, scores by task and by each meta field; an unscored benchmark shows what needs no reference instead. Then every answer next to its image, or a frame of its clip: filter by benchmark and by status (wrong, right, official ≠ fair, right except diacritics, language issue, unparsed, not in the requested form, no reference), search the question, reference and answer, and open one for the full-size image or the clip's player, the prompt sent and its score at each rung. A search typed without accents finds both spellings |
| Compare | The paired table (points, 95% interval, p, verdict, detectable change), then the items that flipped, both ways, with their images |
| Benchmarks | One card per benchmark folder: source, licence, splits, metrics and the official scoring in words. The census on demand, and how big a change each set can detect |
| New run | An endpoint the server registered, or a server on this machine; the model (from its `/v1/models`), structured outputs, thinking, benchmarks, items per benchmark, prompt language and run name. Doctor checks the endpoint first. The run answers and scores in the background while the page shows its progress; Stop stops it at once |
| Review | One answer at a time for a native reader, the most informative first (the order of `vieval review`), with its image or clip (k plays and pauses): Đúng, Sai or Khó hiểu (keys 1, 2, 3) and a note, saved to `<run>/review.json`. The run page then shows how often the reader agrees with the fair score and, on answers without a reference, how many the reader found right |
| Progress card | `vieval card` for the latest two runs, or any two, with a Copy button |

**Access and safety:**
- It listens on 127.0.0.1 by default; reach it through an SSH tunnel.
- Any other `--host` needs a token, and TLS:

  ```bash
  python -m vieval serve --runs runs --bench bench --host 0.0.0.0 \
      --token-file ~/.vieval-token --tls-cert cert.pem --tls-key key.pem
  ```

  The token comes from `--token-file` (keep it `chmod 600`) or the `VIEVAL_TOKEN` variable; `--token` works too, but shows in `ps`. The server never prints it. Open the page once as `https://<host>:8765/?token=<token>`: the server sets a session cookie (HttpOnly, SameSite=Strict, Secure under TLS) and sends the browser to the same address without the token. Pages, pictures, clips and the API then use that cookie; a script sends `Authorization: Bearer <token>`. No other address takes a token. Without TLS, `--insecure-http` says you accept the token crossing the network in clear.
- Without a token it answers only requests addressed to a loopback name, and takes only JSON posted from its own page.
- **Model servers.** The New run page reaches the endpoints you register, or an address on this machine, which gets no key:

  ```bash
  python -m vieval serve --runs runs --bench bench --endpoint gpu=http://gpu-7:8000/v1 --endpoints endpoints.json
  # endpoints.json: {"hosted": {"url": "https://api.example.com/v1", "key_env": "HOSTED_API_KEY"}}
  ```

  A key is read from the variable its entry names and sent to that endpoint's scheme, host and port only; the page never sees it, and no other key on the server leaves it (`VIEVAL_API_KEY` and its kin are for `vieval run`). The page's calls go direct, never through an `http_proxy`/`https_proxy` (an endpoint that needs a proxy is for `vieval run`), never follow a redirect, never reach a link-local or metadata address (checked again when they connect), and report a failed call by its status, never by the server's answer; the doctor quotes only the start of a model's answers.
- It handles at most 32 requests at once (more get a 503 with `Retry-After`; under TLS their connection is closed before the handshake). A client has 30 s to send a whole request (the TLS handshake included), and a connection that sends nothing for 30 s is closed.
- Pictures and clips are served only when a benchmark's items name them, inside its folder (or the card's `media_root`), never anything else. Clips answer byte-range requests, so the browser seeks without downloading the whole file; a clip missing from disk shows a placeholder and its path.
- The page never runs a shell command: a new run calls the same Python functions as `vieval run`, under the same run-folder lock.

**Running it as a service:**
- **Restarts.** Each job the page starts is written to `<run>/job.json`. On SIGTERM or Ctrl-C, `serve` stops its runs at once, waits up to 20 s for a scoring, marks each job interrupted and exits 0, its files whole. At the next start it lists the interrupted jobs, and `serve --resume-jobs` starts them again where they stopped.
- **Logs.** An access log on stderr (`--log-level`, `--log-format json` for one JSON object per line) that never holds a token, a cookie or a key; an audit log of jobs and review verdicts in `<runs>/vieval-audit.jsonl`. Behind a proxy that authenticates, `--user-header X-Remote-User` names the user.
- **Health.** `GET /healthz` needs no token and says ok, stopping or unavailable; `vieval health` probes it for a container. A probe that gets no answer says why for each address (connection refused, a certificate it does not trust...); `--cafile cert.pem` trusts the server's own certificate when the probe checks it, as it does for another host.
- **Limits.** `--max-jobs` (default 3), `--cache-mb` (default 256), `--max-base64-mb` (default 32).
- **Deployment.** `deploy/` holds a slim non-root Dockerfile, a hardened systemd unit, a compose example and an nginx configuration.

**Good to know:**
- Scores reload when a run's files change, so a run finished on the command line shows up without a restart.
- A run's scores read "out of date" only when its answers changed since it was scored: `metrics.json` records the SHA-256 of `predictions.jsonl`, so a run copied to another machine, whatever times the copy gave its files, reads as it did.
- A run moved to another machine still finds its benchmark by name under `--bench`.
- The page speaks English or Vietnamese (EN/VI in the corner) and follows the system's light or dark mode.

## Documentation

- [docs/configuration.md](docs/configuration.md): every command, flag and environment variable.
- [docs/api.md](docs/api.md): every route of the web app, with its access rule and statuses.
- [docs/operations.md](docs/operations.md): install (offline too), upgrade, backup, restart and resume, rollback, troubleshooting.
- [docs/reverse-proxy.md](docs/reverse-proxy.md): nginx in front, TLS termination, `--user-header`.
- [docs/quality.md](docs/quality.md): the reviews, the audit and the edge-case sweep, and what each found.
- [SECURITY.md](SECURITY.md): the threat model, what is and is not defended, how to report a problem.
- [CONTRIBUTING.md](CONTRIBUTING.md): the ground rules, the checks, how a change lands.
- [CHANGELOG.md](CHANGELOG.md) and, for the NeMo Gym environment, [gym/README.md](gym/README.md).

## Your own test set

```bash
python -m vieval new bench/camera-kpi        # a card and four example items to replace
python -m vieval check bench/camera-kpi      # missing media, bad letters, empty answers, duplicates, and what a run would stop on or score wrong
```

**The layout:**
- One folder per benchmark.
- `benchmark.json` is the card: source, licence, metrics, and the official scorer in words.
- `<split>.jsonl` holds one item per line.
- `media/` holds the images and videos.

**An item:**

```json
{"id": "camera-kpi/test/0007", "task": "yes_no", "question": "Có người đi xe máy trên vỉa hè không?",
 "image": "media/0007.jpg", "answers": ["Có"], "meta": {"camera": "cam-01", "event": "sidewalk"}}
```

**Tasks:**
- `short`: a word or phrase, scored with exact match, token F1, ANLS and containment.
- `choice`: a letter, with `choices` in the item.
- `yes_no`.
- `open`: a sentence, scored with token F1 by default.
- `temporal`: a `{"start", "end"}` span, scored with IoU.

`meta` is kept but never scored. `report --by event` breaks every score down by one of its fields.

Large video collections stay where they are: the card's `media_root` points at them.

**Optional fields:**
- `question_<lang>` on an item, e.g. `question_en`: the same question in another language. A run in that language (`--lang en`) asks it.
- `"prompts"` on the card: templates per language and task. `"{question}"` sends a question that carries its own answer instruction as it is, so vieval adds none. An item with no text in the run's language is then asked in its own language, constraints included.
- `"references"` on the card: `"withheld"` or `"partial"` (see "Benchmarks without references").

## Benchmarks

`python -m vieval list` shows the public benchmarks `prepare` knows. Prepare them on a connected machine, under each dataset's own licence:

```bash
pip install "./vieval-<version>-py3-none-any.whl[prepare]"   # vieval's wheel (uv build) with datasets, pillow, huggingface_hub: connected side only
python -m vieval prepare <name> --out bench
python -m vieval pack --bench bench/<name> --bench bench/camera-kpi --out vieval-bundle.tar.gz

# carry the .tar.gz across; on the offline side, the first time (the bundle holds the code):
mkdir -p /data/vieval && tar -xzf vieval-bundle.tar.gz -C /data/vieval
cd /data/vieval && python -m vieval verify .          # every file against the bundle's manifest (SHA-256)
# later bundles can carry data only (pack --no-code); unpack checks them before writing anything:
python -m vieval unpack data-bundle.tar.gz --to /data/vieval
python -m vieval verify /data/vieval                  # both bundles' files, and nothing they did not carry
```

Each bundle's manifest has a name of its own (`MANIFEST-<date>-<id>.json`), so a bundle unpacked into another's folder keeps both. `verify <folder>` checks every manifest it finds, and reports any file none of them lists inside `vieval/`, `wheels/` or a benchmark folder a bundle carried: a planted module, an extra split. A benchmark sent again in a later bundle is checked against the newest one. Python's own bytecode cache (`vieval/__pycache__`) must compile from the verified sources; if another Python wrote it, remove the `__pycache__` folders or verify with that Python. A folder from a bundle made before 0.1.0 (one `MANIFEST.json`) verifies the same way.

Notes on preparing:
- **Pinned.** Each public benchmark is pinned to a commit of its Hugging Face dataset repository (`vieval list` shows it). `prepare` downloads that commit, and the card records it (`prepared_from.revision`). The pins are the commits the 2026-12-09 reference runs were prepared from: prepared again by this vieval, a split file comes out byte-identical (its SHA-256 is in the card). A folder prepared before the pins records no revision in its card.
- Images are written as the dataset's original bytes, never re-encoded.
- `--text-only` skips the images. That is enough for `census` and `power`, not for a run.
- **TAR** (NVIDIA's traffic-anomaly video QA) joins with `from-tar`. It reads any file in TAR-Bench's test format:
  - a held-out dev set built from TAR's training annotations, with answers (scored);
  - TAR-Bench's test file, or a translation of it that keeps `question_en` beside `question`. Empty answers make the benchmark unscored.
  - `bcq` becomes `yes_no`, `mcq` becomes `choice`, and `temporal_localization` becomes `temporal`. The open-ended tasks become `open`.
  - TAR's questions carry their own answer instruction, so they are sent as given, never with a second one (`--prompts auto`).
  - `--lang vi` takes translated questions (`--questions`, or the file's own); an item without one stays English and is asked in English. `--lang en` takes the English ones. Translated items keep `question_en`.
  - `--name` names the benchmark (default: the output folder), so a Vietnamese and an English build can sit in one run.
  - The videos stay in place: `--videos` is the folder TAR's `video_id` paths resolve under. TAR-Bench's 80 test clips are cut from public YouTube videos by TAR's own script, under the challenge's terms; the dev set's TAD-benchmark clips come in one zip that TAR's `DOWNLOADING.md` points to.

  ```bash
  python -m vieval from-tar --gt <translated test file>.json --lang vi --videos /data/videos --out bench/tar-vi-test
  python -m vieval from-tar --gt <translated test file>.json --lang en --videos /data/videos --out bench/tar-en-test
  ```

  TAR released TAR-Bench's test answers on 2026-12-07 (repository revision 711227fb). With that file as `--gt` and translated questions as `--questions`, the closed items are scored in either language; the open ones need translated references (`--references`) or a reader.
  - **TAR's own metrics for a run**, BERTScore included, are computed by `experiments/tar_official.py`.
    - It re-implements the rules of TAR's `evaluate.py` and never runs TAR's code.
    - It needs `bert_score` and `transformers==4.57.0`, the version TAR pins. Without `--bertscore`, it scores the closed tasks with the standard library only.
    - It shows TAR's numbers beside vieval's, and counts the answers the two read differently.

    ```bash
    python experiments/tar_official.py --bench bench/tar-en-test --run runs/<run> --bertscore --out tar_official.json
    ```

## NeMo Gym

vieval's scoring also runs as a NeMo Gym environment, in `gym/` (pinned to nemo-gym 0.7.0): the `vieval_vqa` resources server and four benchmarks (MTVQA-vi, ViInfographicVQA, VMMU, OpenViVQA dev).
- A Gym row asks exactly what `vieval run` asks, and a Gym reward is vieval's own score (fair by default; official or train on request).
- Video items export too: one `input_video` part, which Gym's `vllm_model` sends to vLLM as the `video_url` part `vieval run` sends.
- Gym's rollouts come back as a vieval run folder, so `score`, `report`, `compare`, `card` and the web page work on them.

```bash
python -m vieval export-gym --bench bench/mtvqa-vi --out mtvqa_vi.jsonl --limit 500   # benchmark items -> Gym rows
python -m vieval import-gym results/rollouts.jsonl --out runs/<model>-gym --score     # Gym rollouts -> a run folder
```

`python -m vieval.gymio export|import` is the same command. A row asks what a default `vieval run` asks, the constraint on closed items included; the one difference is thinking, off in the rows where a default run sends no switch. `vieval compare` says when a Gym run and a vieval run were not generated alike. Setup, the four benchmarks, the measurement contract, the parity check (0 mismatches in 12,000 answers) and a check on a GPU against `vieval run` (2026-12-10): [gym/README.md](gym/README.md).

## What the report says

| Section | What it answers |
|---|---|
| Scoreboard | The fair score and its 95% interval, next to the benchmark's official scoring |
| Run against run | The paired change per benchmark: points, interval, p, verdict, and the smallest change this set can detect |
| Where the points go | The text items' metric at each rung: raw, NFC, basic, tone, i/y, number. Last comes "right except for diacritics" |
| Language fidelity | Among answers to Vietnamese references: the share in Vietnamese, mixed, English or another script, and the share of foreign words |
| Run health | Errors, missing and unparsed answers, ignored constraints, answers cut at `max_tokens`, latency p50/p95 |
| Answers without a reference | For items whose references are withheld: answered, closed answers parsed and in the requested form, text answers in the asked language, cut answers, latency |
| By task, By `<meta>` | The same, per task type and per value of a meta field |

How to read it:
- **Comparisons use the fair score.** The official one is shown so numbers still compare with published results.
- **"No evidence of a change" means noise,** however large the points look.
- **Runs not generated alike are flagged.** When two runs differ in structured outputs, thinking, prompt language, system prompt, temperature, extra body, or a benchmark's max tokens or prompts, the report, `compare`, the card and the web page say so: a change between them may come from those settings.

## Extend it

- **A public benchmark:** add one field map to `CATALOGUE` in `vieval/bench/__init__.py`. That map names the Hugging Face id, the split, the fields and the card. Anything unusual can be a callable.
- **A language:** the Vietnamese-specific parts are all in `vieval/text.py`:
  - the syllable grammar;
  - the tone and i/y rules;
  - the number words;
  - the yes/no and option words in `vieval/metrics.py`;
  - the prompts in `vieval/data.py` (`PROMPTS`).

  The runner, the statistics, the reports and the bundle are language-neutral.
- **An endpoint:** anything that serves `/v1/chat/completions` with `image_url` parts. Use `--extra-body` for server-specific fields.

## Files and formats

A run folder holds `run.json` (how the answers were generated, from which benchmark files, the status and the counts), `predictions.jsonl` (one answer per line, appended as they come), `scores.jsonl` and `metrics.json` (after `score`), `review.json` (a reader's verdicts) and, while a process works in it, `.vieval.lock`.

- **Written whole.** Every JSON file is written to a temporary file next to it, flushed to disk and renamed over the old one: a crash or a full disk leaves the old file or the new one, never half. `predictions.jsonl` is appended a line at a time; a line cut short is skipped, and its item asked again on resume.
- **Format policy (N-1).** `run.json`, `metrics.json`, `benchmark.json` and `review.json` say `"format": N` (1 today). vieval reads its own format and every older one; a file without a format is format 0 (vieval 0.1). A newer format is refused with *written by a newer vieval (format N); upgrade*, never misread. The format changes only when an older vieval would misread a file, and each release reads at least the format of the release before it (N-1), so an upgrade keeps reading last month's runs and benchmark folders. Upgrade the offline side first: a benchmark folder prepared by a newer vieval may carry a newer format.

## Status

- Tests:
  - `python -m pytest` runs 865 tests on synthetic data only, the runner and the web app against a simulated server, video and unscored benchmarks, failure handling, locks, TLS and the token, restarts and resumed jobs, the logs, the memory bounds, the deployment files and the docs included;
  - `tests/test_offline_contract.py` holds the standard-library promise.
- **Real runs:** all on vLLM with L40S GPUs, and the `doctor` checks were run against the same servers.
  - Six models on the image sets (2026-12-09 and 2026-12-10).
  - Four models on TAR-Bench video (2026-12-10), through every media mode and through NeMo Gym.
- **Not yet run:** TensorRT Edge-LLM on a Jetson. Its request field is supported (`--so-style trtedge`) but untested against a real server.
- **Reviewed:** two independent reviews, a production-readiness audit and a second pass (2026-12-09 and 2026-12-10), then an edge-case sweep by one agent per area (2026-12-11). Every finding is fixed and has a test; what each pass found is in [docs/quality.md](docs/quality.md).
- CI (`.gitlab-ci.yml`) lints and checks the format (ruff), checks types (mypy), runs the tests on Python 3.10, 3.12 and 3.13 with coverage and JUnit reports, runs GitLab's SAST and secret detection, runs the demo with bare Python, builds the wheel and the source archive, and on a tag `v<version>` packs the air-gap bundle with the wheel; a manual job tests the NeMo Gym server. On GitHub, `.github/workflows/ci.yml`
  runs the same checks, the demo, the build and, on a tag, the bundle.
- Version: one source, `__version__` in `vieval/__init__.py`; changes in CHANGELOG.md.
- Apache License 2.0 (`LICENSE`). `NOTICE.md` lists each public benchmark's own licence (some are non-commercial) and
  the teasers' typeface.
- Benchmarks, runs and bundles can hold licensed or partner data. They stay out of the repository (`.gitignore`).

## Sources

- TAR dataset card and scorer: https://huggingface.co/datasets/nvidia/PhysicalAI-Traffic-Anomaly-Reasoning
- vLLM structured outputs: https://docs.vllm.ai/en/latest/features/structured_outputs/
- ANLS: Biten et al., "Scene Text Visual Question Answering", ICCV 2019
- BLEU: Papineni et al., ACL 2002
