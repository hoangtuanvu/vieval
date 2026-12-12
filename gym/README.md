# vieval in NeMo Gym

vieval's Vietnamese scoring as a NeMo Gym environment, with four public benchmarks:
- **the official score:** each benchmark's own scorer as written;
- **the fair score:** after Vietnamese normalisation;
- **language fidelity:** is the answer Vietnamese, and does another script leak in.

Why it is here:
- NeMo Evaluator is in maintenance mode (archived on 2026-12-30), and new evaluations move to NeMo Gym.
- Gym has no Vietnamese VLM benchmark, and its generic verifiers only apply NFKC and lowercase.
- A Gym run asks exactly what `vieval run` asks. Its rollouts import back into a vieval run folder, where `vieval score`, `report`, `compare` and the web page all work.

Pinned to **nemo-gym 0.7.0** (Python 3.13). Nothing here runs a training job.

```
gym/
  resources_servers/vieval_vqa/   the verifier: vieval's scoring behind Gym's /verify
  benchmarks/mtvqa_vi/            MTVQA, Vietnamese test subset (884)
  benchmarks/viinfographicvqa/    ViInfographicVQA, single-image test (1,374)
  benchmarks/vmmu/                VMMU (ViExam), single-question exam images (2,523)
  benchmarks/openvivqa_dev/       OpenViVQA, dev (3,545)
  tools/parity.py                 the Gym verifier against vieval's recorded scores
  tools/make_examples.py          the synthetic example rows and the verifier fixture
  tools/validate_examples.py      every committed example row through Gym's dataset validation, strictly
vieval/gymio.py                   stdlib only: export rows, score a Gym answer, import rollouts
```

## Setup

```bash
uv venv --python 3.13.14 ~/.venvs/vieval-gym
uv pip install --python ~/.venvs/vieval-gym/bin/python nemo-gym==0.7.0
export PATH=~/.venvs/vieval-gym/bin:$PATH      # the `gym` command
cd gym                                         # run every gym command from here
```

These are servers in your own repository, so four of Gym's rules apply:
- each server folder has an install marker (`requirements.txt`);
- every command takes `--search-dir .`;
- `--agent` takes the agent instance name (`vieval_vqa_simple_agent`, `mtvqa_vi_agent`, ...);
- benchmarks run with `--split benchmark`.

Run the commands from `gym/` (the reasons are under "NeMo Gym 0.7.0 against main's docs" below). Gym writes `cache/`, `results/`, `outputs/` and the venvs it builds there, and `.gitignore` keeps them out of git.

**On a fresh checkout** (the manual CI job): the server's tests, `gym env validate --resources-server vieval_vqa`, and `tools/validate_examples.py`. `gym env test <benchmark>` and `gym env validate <benchmark>` need the benchmark's prepared rows, which are dataset items and never committed: run them after step 1. `gym dataset collate --mode example_validation` drops a row it cannot read and still exits 0; `validate_examples.py` runs it on every committed example file and fails when a row was dropped.

## Prepare, check, run, import

```bash
# 1. Rows: vieval's own preparation (pinned revision) exported by vieval.gymio. Either reuse a folder
#    `python -m vieval prepare <name>` wrote, or let prepare.py download (network + vieval's prepare extra).
gym eval prepare --benchmark mtvqa_vi --search-dir . +prepare_script_args.from_bench=<bench>/mtvqa-vi
#    +prepare_script_args.limit=500 exports vieval's seeded subset; +prepare_script_args.media=data inlines images;
#    +prepare_script_args.structured=false drops the constraint on closed answers (vieval run --so-style none)

# 2. Gym's checks
gym env validate mtvqa_vi --search-dir .                    # manifest, wiring, every prepared row
gym env test mtvqa_vi --search-dir .                        # the verifier fixture (21 cases)
gym env test --resources-server vieval_vqa --search-dir .   # the server's own tests (every example row too)
python3 tools/validate_examples.py                          # Gym's dataset validation of the committed examples

# 3. A run (vLLM serves the model; images are file:// URLs, so start it with --allowed-local-media-path)
gym eval run --benchmark mtvqa_vi --search-dir . --split benchmark --model-type vllm_model \
    --model <model> --model-url http://<host>:8000/v1 --model-api-key dummy \
    --output results/mtvqa_vi/rollouts.jsonl

# 4. Back into vieval: run.json + predictions.jsonl, then everything vieval does
python3 -m vieval.gymio import results/mtvqa_vi/rollouts.jsonl --out ../runs/<model>-gym --score
python3 -m vieval compare ../runs/<model> ../runs/<model>-gym
```

- **One run, several benchmarks:** `--benchmark` repeats.
- **The import:**
  - It reads `rollouts.jsonl`. It reads `<stem>_materialized_inputs.jsonl` when a row lacks its `vieval` block, and `<stem>_failures.jsonl`, whose rows become error records.
  - A rollout whose model call failed is an error record too, as `vieval run` records a failed call: vLLM's 400 (context length, max tokens), which vllm_model turns into an empty completion cut for length without output tokens, and a response that says it failed. Such items are left out of the scores, and the run is *incomplete*.
  - run.json is the one `vieval run` writes (format, status, counts, the generation settings, each benchmark's files and max tokens), written whole under the run folder's lock. `--force` replaces a run: its `review.json` and `job.json`, about the old answers, are moved aside as `review.replaced-<time>.json` and `job.replaced-<time>.json`.
- **Comparing with a vieval run** (step 4): `vieval compare`, the report, the card and the web page's compare say when the two runs were not generated alike (structured outputs, thinking, prompt language, system prompt, temperature, a benchmark's max tokens or prompts), since a change between them may come from those. With the shipped rows and a default `vieval run`, the one difference is thinking (see the contract below); `vieval run --thinking off` asks what the rows ask.
  - One repeat becomes one run (`--repeat N`).
  - run.json records `"source": "nemo-gym"`, the rollout file's path and its SHA-256.
- **Exporting without prepare.py:** `python3 -m vieval export-gym --bench <folder> --out rows.jsonl [--limit N] [--media data] [--structured]`. `vieval import-gym` is the import; `python3 -m vieval.gymio export|import` are the same commands.
- **Subsets:** use vieval's seeded subset (`limit` at prepare or export) rather than `gym eval run --limit`. Gym's limit takes the first N rows, and the import then counts the rest as unanswered.

## Video

A video item (`"video": "<path>"`, your own set or `vieval from-tar`) exports like an image item. Its clip becomes one `input_video` part, after any images and before the prompt:

```json
{"type": "input_video", "video_url": "file:///data/videos/cam-1/0001.mp4"}
```

- **What vLLM gets:** NeMo Gym 0.7.0 adds `input_video` to the Responses input schema (`video_url` or `video`, a URL string or `{"url": ...}`), and the converter `vllm_model` uses sends it as the chat `video_url` part. That is the part `vieval run` sends, so vLLM picks the same frames (`--media-io-kwargs`) on both paths. The OpenAI Responses API itself has no video input.
- **file:// or data:** `--media file` (the default) needs vLLM's `--allowed-local-media-path` above the clips, as `vieval run --video-mode file` does. `--media data` puts each clip in its row as base64: rows grow by a third more than the clip, and a clip over 32 MB is refused.
- **A missing clip** gets no row, in either mode, and the export says how many it left out. NeMo Gym 0.7.0 stops a whole `gym eval run` at the first row the model server fails, so one such row would end the run there. The import counts those items as unanswered, as `vieval run` counts its failed calls.
- **No public video benchmark is wired here.** Export your folder, start the servers, and run the rows:

```bash
python3 -m vieval export-gym --bench <video bench> --out results/clips_rows.jsonl --structured
gym env start --resources-server vieval_vqa --search-dir . --model-type vllm_model \
    --model <model> --model-url http://<host>:8000/v1 --model-api-key dummy
gym eval run --no-serve --search-dir . --agent vieval_vqa_simple_agent \
    --input results/clips_rows.jsonl --output results/clips/rollouts.jsonl
python3 -m vieval import-gym results/clips/rollouts.jsonl --out ../runs/<model>-clips-gym --score
```

## The measurement contract, in short

| | |
|---|---|
| Prompt | the item's images (`input_image`) or its clip (`input_video`), then vieval's own Vietnamese template for the task (each benchmark's README quotes it) |
| Sampling | temperature 0; `max_output_tokens` from the benchmark card; thinking off (`chat_template_kwargs` in the request metadata, which Gym's vllm_model merges into the vLLM request). Do not pass `--temperature` or `--max-output-tokens`. |
| Constraint | closed items carry the structured-output constraint a default `vieval run` sends (`--so-style structured`; one rule for both, `vieval.run.resolve_so_style`): a choice among the option letters or Có/Không in `metadata.extra_body.structured_outputs`, a time span's JSON schema as `text.format`, which vllm_model sends as the `response_format` `vieval run` sends. `+prepare_script_args.structured=false`, or `export-gym --no-structured`, sends none, as `--so-style none`. `guided` and `trtedge` have no Gym form. |
| Against a default `vieval run` | the same prompt, constraint, temperature and max tokens; one difference: thinking is off in the rows, where a default run sends no thinking switch (`vieval run --thinking off` sends the same as the rows). `vieval compare` warns when two runs differ in any of these. |
| Harness | `simple_agent`, `max_steps: 1`, no tools, one repeat |
| Reward | [0, 1], higher is better. `reward_mode: eval` (the benchmark configs) is vieval's fair score. `official` is the benchmark's scorer as written. `train` never pays for containment. Diacritic folding is never paid. |
| Components | `accuracy_fair`, `accuracy_official`, `vi_fidelity`, `format_ok` (`reward_components` and `mean/<name>` in aggregate metrics); diagnostic `fold_only` |
| Headline | `mean/reward` |

## Parity

`tools/parity.py` takes each recorded prediction of a vieval run and wraps it as a Gym rollout. It verifies the rollout through the server's verifier and checks two rewards against the run's scores.jsonl: the `eval` reward must equal `fair`, and the `official` reward must equal `official`.

```bash
~/.venvs/vieval-gym/bin/python tools/parity.py --runs <runs folder> --bench <bench folder> [--report parity.json]
python3 tools/parity.py --via gymio --runs <runs folder> --bench <bench folder>     # no nemo-gym needed
```

Parity builds each row as `gym/benchmarks/*/prepare.py` ships it (`SHIPPED` in parity.py: Vietnamese, thinking off, closed answers constrained), and reports a run asked under other settings (`--so-style none`, `--lang en`) as not comparable with them instead of building rows to match it. Items with a clip are compared like the others: their rows carry the clip as an `input_video` part.

On the GPU baseline runs of 2026-12-09 it found 0 mismatches. That is 6 models × 4 benchmarks × 500 items, 12,000 answers, through both the server and `vieval.gymio`; those runs used vieval's default constraint, so their rows were the rows that ship now. Run it on new data before trusting a change to the scoring path; the data itself is never committed.

## On a GPU (2026-12-10)

nemo-gym 0.7.0 against vLLM 0.35.0 on one L40S, with Qwen3-VL-2B-Instruct on the 500-item subsets. The numbers are in `experiments/results/gpu-2026-12-10/`.

- **A Gym run and `vieval run` agree as closely as two runs of either tool.**
  - vLLM's greedy decoding is not bit-reproducible under concurrent batching. Two repeats inside one Gym run gave the same MTVQA-vi answer 96.6% of the time. Two `vieval run`s a day apart, with the same settings, agreed on 88–95% of the free-text answers and 99.4% of VMMU's one-letter answers.
  - Gym against `vieval run`, the same requests on the same server: 92.0% of MTVQA-vi answers, 94.2% of ViInfographicVQA and 87.6% of OpenViVQA were the same string. The fair scores differ by 0.4 points at most, the official ones by 0.5 (ViInfographicVQA).
  - With vieval's choice constraint on both sides, VMMU agrees on 99.8% of answers and to the decimal (28.2 each).
- **The choice constraint matters on VMMU.** This run's rows came from `prepare.py` before 0.1.0, when it wrote no constraint: they asked what `vieval run --so-style none --thinking off` asks, and on VMMU that cost this model 11.6 points (16.6 against 28.2), long free-form answers that miss the braces. The same items with the constraint (`vieval export-gym --structured`, then `gym env start` and `gym eval run --no-serve --input`) scored 28.2, as `vieval run` did. Since 0.1.0 the rows `prepare.py` writes carry the constraint by default (the contract above).
- **Per-row options reach vLLM.** vLLM's own request log (`--enable-log-requests` with `VLLM_REQUEST_BODY_LOG_LEVEL=INFO`) shows `"chat_template_kwargs":{"enable_thinking":false}` in every Gym request and `"structured_outputs":{"choice":[...]}` in the structured ones. vllm_model also forwards the row's `metadata` unchanged, and vLLM ignores it.
- **`limit` is vieval's subset.** `+prepare_script_args.limit=500` exported the same 500 items per benchmark as `vieval run --limit 500`, today and on 2026-12-09.
- **file:// or data:** The answers are the same within run-to-run noise. A data: row is about 500 times larger (310 MB for 500 MTVQA-vi rows). Gym copies it into the materialized inputs and into every rollout (833 MB of rollouts for 1,000 items), and the run took 71 s against 50 s.
- **Official against fair, after the fact.** `gym eval reverify` with `reward_mode=official` gives vieval's official score exactly on all four benchmarks, and the run's own rewards are vieval's fair scores. Reverify needs a model type and its keys, though it calls no model, and it waits 600 s for that model unless told not to:

```bash
gym eval reverify --benchmark mtvqa_vi --search-dir . --model-type vllm_model \
    --inputs results/x/rollouts_materialized_inputs.jsonl --rollouts results/x/rollouts.jsonl \
    --output results/x_official/rollouts.jsonl \
    ++policy_base_url=http://127.0.0.1:9/v1 ++policy_api_key=dummy ++policy_model_name=<model> \
    ++model_endpoint_readiness_timeout_seconds=0 \
    ++mtvqa_vi_resources_server.resources_servers.vieval_vqa.reward_mode=official
gym eval compare --baseline results/x/rollouts.jsonl --candidates results/x_official/rollouts.jsonl
```

- **`gym eval compare`** wants two repeats or more (`--num-repeats 2`). On the same MTVQA-vi answers, official against fair: −5.3 points [−7.1, −3.5], 27 items pass → fail. That is the reference-dot rule.
- **No latency in an imported run.** 0.7.0's rollouts carry no `ng_perf` and no `completed_at`, so `import-gym` records no per-item latency.
- **`gym eval prepare` installs `prepare_dependencies`** (datasets, pillow, huggingface_hub) into the Gym CLI's own environment, even with `from_bench`.
- **vllm_model's `uses_reasoning_parser`** (default true):
  - **Without `--reasoning-parser` on the vLLM side** (how vieval measures), true and false behave the same: on Qwen3-VL-2B, and on Cosmos3-Edge with thinking on. A template that opens `<think>` in the prompt leaves only `</think>` in the answer, so Gym makes no reasoning item either way. The verifier cuts at `</think>`, as vieval's runs do.
  - **With `--reasoning-parser qwen3`**, both work.
  - **With a parser that reads an answer without `</think>` as reasoning** (`deepseek_r1`) and a model that answers without think tags, the default true moves every answer into a reasoning item: 100 of 100 answers came back empty, the reward was 0, and nothing failed. False stops the run at the first answer, with an AssertionError in vllm_model.
  - **What works:** vLLM without a reasoning parser, with either setting. With a parser, use one that leaves untagged output as content, and keep true.
- **Thinking reaches the chat template.** For the same 30 MTVQA-vi rows on Cosmos3-Edge, vllm_model sent `enable_thinking` false, true and nothing. The answers had median lengths of 6, 217 and 128 tokens; 128 is the cap, which a template that thinks by default runs into.
- **Nothing is left running.** Gym's shutdown sends SIGINT to every server it started.
  - Observed: 15 `gym eval run`s and 5 `gym env start`s stopped with Ctrl-C. Two of the runs were stopped after 75 s, one by Ctrl-C to the process group and one by SIGTERM to gym alone; both kept their rollouts so far.
  - 30 s after any of the 20, no server and no Ray process was left. Ray's dashboard forkserver, one process and a zombie, outlived the command in 7 of them, for less than those 30 s.
  - **How to stop Gym:** with Ctrl-C or SIGTERM, never SIGKILL. Its servers share its process group and have no exit handler (Gym's own comment in `nemo_gym/cli/env.py`), so a killed Gym orphans them. `ray stop` in Gym's venv ends a Ray that stays.
- **Offline.** This was simulated with environment variables (`HF_HUB_OFFLINE=1`, `UV_OFFLINE=1`, no package index, proxies to a closed port), not an egress block.
  - **Prefetch first.** `gym env prefetch --benchmark mtvqa_vi --search-dir . --model-type vllm_model` needs the model's keys, though it starts nothing: add `++policy_base_url=... ++policy_api_key=... ++policy_model_name=...`.
  - **Then run with `++skip_venv_if_present=true`.** Gym's default start runs `uv venv --seed` for every server, even a prefetched one, and failed offline ("pip was not found in the cache"). With `++skip_venv_if_present=true` the run completed.
- **Video on a GPU.** A real video set ran end to end: `export-gym --structured`, `gym env start`, `gym eval run --no-serve --input` and `import-gym`. The closed answers matched `vieval run`'s on the same server. Long open answers drifted late, as long image answers do. That run found two bugs, both fixed since: the verifier refused a response that echoes a JSON-schema format, and the export wrote rows for missing clips. Gym 0.7.0 stops a whole run at the first rollout that fails.

## NeMo Gym 0.7.0 against main's docs

These notes come from `gym env init --benchmark vi_smoke --profile custom-gym-verifier` with the 0.7.0 CLI and from reading 0.7.0's code. The docs were read on Gym's main branch.

- **What the scaffold writes:**
  - It writes `requirements.txt` (`nemo-gym[dev]`), not `pyproject.toml` with a committed `uv.lock`.
  - The server's example is `example.jsonl` at the server root; there is no `data/` folder.
  - The benchmark side has `prompt.yaml` and `data/source.jsonl`.
- **Import paths:**
  - Server code imports from `nemo_gym.base_resources_server` and `nemo_gym.verifier_fixture`; main's docs use `nemo_gym.server_runtime` and `nemo_gym.verification`.
  - `is_nemo_gym_fastapi_entrypoint` lives in `nemo_gym.server_utils`, not `nemo_gym.utils`.
- **The manifest schema forbids unknown keys and lacks main's selection metadata.**
  - These keys fail validation in 0.7.0: `maintainers`, `capabilities`, `domains`, `overlaps_with`, `primary_metric`, `requirements` and `harbor_target`.
  - Each manifest here therefore keeps them as comments, ready for a later pin.
  - `modality` is a string (`text, image`), not main's list.
- **Local paths in a server venv are dropped.** From an installed (wheel) Gym, a server venv is built with `grep -v -F '../..' requirements.txt`, which drops every line holding `../..`, local editable paths included. A `pyproject.toml` is installed with `--no-sources`. Main's docs say local paths such as `-e ../..` are kept.
- **`gym eval prepare` reads paths from the working folder, not the search roots.**
  - It checks `prepare_script` against the working folder.
  - It requires `prepare()` to return exactly `jsonl_fpath` resolved against the working folder.
  - It passes `+prepare_script_args.<name>=<value>` to `prepare()`.
  - `gym env validate` does resolve through the search roots, so only the prepare step forces `cd gym`.
- **Gym writes into the working folder.** An installed Gym takes its working folder as the root for `cache/` (uv and Hugging Face caches), `results/` and Hydra's `outputs/`. It also builds the venvs for built-in servers (simple_agent, vllm_model, legacy_agent) under `responses_api_agents/` and similar folders there.
- **`gym env test --resources-server` runs pytest in the server folder.** pytest then climbs to the nearest configuration: vieval's `pyproject.toml` and the root `conftest.py`, which skips `gym/`. `gym/pytest.ini` stops that climb.
- **`gym env publish` treats `licensing: unknown` as an unfinished placeholder.** It refuses ViInfographicVQA, whose card states no licence. The other three pass the local publication check.
- **`gym eval run` serves and reads the input in separate commands.** It refuses `--input` while serving: start the servers with `gym env start`, then `gym eval run --no-serve --input ...`.
- **Per-row model options travel in `responses_create_params.metadata` as JSON strings.**
  - Gym's vllm_model merges `chat_template_kwargs` and `extra_body` from there into the vLLM request.
  - A top-level `chat_template_kwargs` cannot appear in a row: the request schema forbids extra keys.
  - `vieval.gymio export` sends vieval's choice constraint as `metadata.extra_body.structured_outputs`, by default (as `vieval run`); `--no-structured` drops it.
