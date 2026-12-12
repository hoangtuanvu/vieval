# Video runs, 2026-12-10: TAR

- **Hardware:** four NVIDIA L40S (AWS g6e.12xlarge: 48 vCPU, 372 GB, driver 595).
- **Software:** one vLLM 0.35.0 server per GPU; vieval 1.0.0 (a development build before release 0.1.0), installed from its own wheel (`pip install --no-index`); nemo-gym 0.7.0.
- **Code:** main at 4e2fbca.
- **When:** 11:28–12:09 UTC.

Every file here is an aggregate. There are no answers, no questions, no clips, no logs and no paths.
- `metrics_<run>.json`: a run's metrics.json, unchanged.
- `tar_official.json`: TAR's own metrics for each run, from `experiments/tar_official.py`, with the dataset revision and the BERTScore versions.
- `agreement.json`: runs of one model compared answer by answer.
- `runs.json`: each run's counts, latency and throughput.

## The sets

- **TAR-Bench test, English.** The test set of AI City Challenge 2026 Track 3: 960 items over 80 clips.
  - **Source:** Hugging Face `nvidia/PhysicalAI-Traffic-Anomaly-Reasoning`, revision 711227fb, `test/test.json`. The reference answers were released on 2026-12-07; the annotations are CC-BY-4.0.
  - **How it was built:** `vieval from-tar --gt test/test.json --lang en`.
  - **One clip is missing here:** YouTube age-restricts its source video. Every run answered 948 of the 960 items, and the scores leave out the 12 items of that clip.
- **TAR dev, English.** 1,200 items over 100 clips, held out of TAR's training annotations.
  - The clips come from the TAD benchmark.
  - 52 of the 100 clips are MPEG-4 Part 2.

Every model ran with the same settings:
- **Questions:** TAR's, as written and in English. Each ends with its own answer instruction.
- **Decoding:** greedy, with closed items under a choice constraint (structured outputs).
- **Thinking:** off where the model has it (Cosmos3-Edge).
- **Video:** 32 frames per clip, sampled by vLLM; 32k context.
- **Load:** 8 workers per server.

`doctor --video` read a clip on all four servers before the runs.

## TAR-Bench test

TAR's own metrics, in percent, over 948 of the 960 items:

| Model | Yes/no | Choice | Temporal (mIoU) | Open, 7 tasks: BERTScore (TAR) | Open: token F1 (vieval) | TAR, 9 tasks | TAR, 10 tasks | Items/s |
|---|---|---|---|---|---|---|---|---|
| Qwen3-VL-8B-Instruct | 56.3 | 64.6 | 23.9 | 22.8 | 33.0 | 31.2 | 30.5 | 1.37 |
| Qwen3-VL-4B-Instruct | 54.4 | 54.4 | 20.2 | 23.0 | 32.1 | 29.9 | 29.0 | 1.75 |
| Qwen3-VL-2B-Instruct | 52.5 | 49.4 | 20.8 | 22.8 | 34.2 | 29.1 | 28.2 | 2.23 |
| Cosmos3-Edge | 52.5 | 68.4 | 14.9 | 23.3 | 25.7 | 31.5 | 29.9 | 2.06 |
| *Qwen3-VL-8B-Instruct, TAR paper* | *59.6* | *62.9* | *25.1* | *23.1* | – | *31.6* | *30.9* | – |

Qwen3-VL-8B task by task, beside the TAR paper's row (open-ended tasks in BERTScore F1):

| | bcq | bcq_openended | mcq | mcq_openended | open_qa | temporal_localization | temporal_description | causal_linkage | scene_description | video_summarization | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| This run | 56.3 | 38.8 | 64.6 | 31.4 | 28.6 | 23.9 | 10.3 | 24.0 | 21.4 | 5.4 | 30.5 |
| TAR paper, Table 3 | 59.6 | 39.0 | 62.9 | 32.0 | 28.8 | 25.1 | 11.2 | 24.3 | 21.9 | 4.3 | 30.9 |

**How to read the tables:**

- **An outside check.** The TAR paper ([arXiv 2608.10317](https://arxiv.org/abs/2608.10317), Table 3) reports 30.9 for Qwen3-VL-8B-Instruct.
  - Its setup: the pretrained model in direct-answer mode, VLMEvalKit on vLLM, and the mean of three runs. It does not state its frame sampling.
  - This run gives 30.5, and every task is within 3.3 points of the paper's. The largest gap is yes/no: 56.3 against 59.6, on 158 items.
- **vieval's closed scores are TAR's.**
  - **Structured runs:** vieval's yes/no, choice and temporal scores equal TAR's rules on every answer. That held in every run (0 of 316 closed answers read differently).
  - **Free text** (Qwen3-VL-2B, `--so-style none`): the two readings differ on 2 of 316 answers. Both were a JSON block without a start and an end (`{"mm:ss": "00:00:00"}`).
  - TAR leaves such answers out of its mean IoU (20.8 over 77 answers); vieval scores them 0 (20.2 over 79). A model that answers with unusable JSON loses nothing under TAR's rule.
- **The open tasks barely separate these models.**
  - BERTScore's mean over the seven open-ended tasks is 22.8–23.3 for all four, so the 9-task ranking comes from the closed tasks.
  - Token F1 spreads wider (25.7–34.2). It is low for Cosmos3-Edge, whose open answers are short (median 30 tokens, against 86–122 for the Qwen models).
  - TAR's README warns that BERTScore measures closeness to the reference wording, not causal correctness.
- **Intervals.**
  - The 79 clips come from 17 source videos, so the items are not independent.
  - vieval's paired comparison, which treats items as independent, finds Qwen3-VL-8B above Qwen3-VL-4B by 2.1 points [0.7, 3.4] on vieval's fair score. It finds no evidence of a change from 2B to 4B (−0.7 [−2.5, 1.2]).
  - Clustered by source video, the true intervals are wider.
- **Cosmos3-Edge may not be zero-shot here.**
  - The TAR paper lists Cosmos3-Nano and Cosmos3-Super as exposed to TAR during base-model training. Cosmos3-Edge's model card neither confirms nor rules this out for Edge.
  - Its choice accuracy (68.4) is the highest here, while it is last on the Vietnamese image sets (`../gpu-2026-12-10/`).
- **Not a leaderboard entry.** These are 948 of the 960 items. TAR asks results to name the revision, the split and the task set: here revision 711227fb, the test split, nine tasks (the challenge's leaderboard) and ten (the paper's research mean).
- **Throughput.**
  - Items per second are per server, with four servers sharing 48 vCPUs that also decode the video. The CPU load averaged 47 while all four ran.
  - An item costs the Qwen models about 12,100 prompt tokens (32 frames and the question) and Cosmos3-Edge about 24,100.

## TAR dev

| Model | Yes/no | Choice | Temporal (mIoU) | Open, 7 tasks: BERTScore (TAR) | Open: token F1 (vieval) | TAR, 9 tasks | TAR, 10 tasks | Items/s |
|---|---|---|---|---|---|---|---|---|
| Qwen3-VL-8B-Instruct | 78.5 | 90.0 | 46.2 | 25.6 | 34.4 | 38.7 | 39.4 | 1.56 |
| Qwen3-VL-4B-Instruct | 76.0 | 91.0 | 41.1 | 27.0 | 34.8 | 39.6 | 39.7 | 2.14 |
| Qwen3-VL-2B-Instruct | 68.5 | 76.0 | 43.6 | 23.9 | 30.4 | 34.6 | 35.5 | 2.99 |
| Cosmos3-Edge | 75.0 | 79.0 | 35.2 | 24.9 | 27.4 | 36.4 | 36.3 | 2.58 |

**How to read the table:**

- **MPEG-4 Part 2 clips decode.** Every model answered all 1,200 items. Browsers do not play the 52 MPEG-4 Part 2 clips, but vLLM 0.35 reads them.
- **Dev scores run higher than test for every model.** Its items come from TAR's training annotations; the test items were curated by people.
- **Comparisons.** On vieval's fair score, 4B is above 2B by 5.2 points [3.5, 6.9]. There is no evidence of a change from 4B to 8B (+0.5 [−0.7, 1.7]).

## One model, five ways

| Comparison | Same answer | Same score | Fair score, B − A | vieval compare |
|---|---|---|---|---|
| Qwen3-VL-4B: file, then file again | 61.5% | 62.6% | −0.08 | no evidence of a change |
| Qwen3-VL-4B: file, then base64 | 62.2% | 64.0% | −0.06 | no evidence of a change |
| Qwen3-VL-4B: file, then http | 60.9% | 62.4% | −0.16 | no evidence of a change |
| Qwen3-VL-2B: `vieval run`, then NeMo Gym | 72.3% | 73.8% | +0.01 | no evidence of a change (+0.0 [−0.3, 0.4]) |
| Qwen3-VL-2B: structured, then free text | 61.9% | 73.2% | −0.21 | warns: the settings differ |

**How to read the table:**

- **The floor.** vLLM's greedy decoding is not bit-reproducible under concurrent batching.
  - Two runs of the same requests (Qwen3-VL-4B, file mode, a fresh server each) gave the same answer 61.5% of the time.
  - By task: 100% on choice, 99.4% on yes/no, 97.5% on temporal, and 42.7% on open answers, whose median is 122 tokens.
  - The score moved by 0.08 points. TAR's 9-task mean was 29.9 and then 29.8.
- **The way a clip travels changes nothing measurable.** base64 and http sit at the floor: TAR's 9-task mean is 30.1 and 30.0, against 29.9 for file.
- **NeMo Gym.**
  - The path: rows from `vieval export-gym` (an `input_video` part per item) ran through `gym eval run` on the same server, and `vieval import-gym --score` brought them back.
  - Result: 37.4 against 37.4 on vieval's fair score, and 29.2 against 29.1 on TAR's 9-task mean.
- **The missing clip.**
  - **file and base64 modes:** vieval finds the clip missing before the run starts. Its 12 items end as error_kind `media`, with no retries.
  - **http mode:** vieval does not look on its own disk, because the media server holds the clips. The 12 end with the server's answer (HTTP 422, "Failed to fetch media from URL: HTTP 404"), as error_kind `request`.
- **Free text.** TAR's questions carry their own answer instruction, and Qwen3-VL-2B follows it. Its free-text answers score like the structured ones (TAR's 9-task mean: 28.6 against 29.1).
