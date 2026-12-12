# vieval_vqa: Vietnamese VQA scored by vieval

A NeMo Gym resources server whose `verify` scores an answer with vieval's own scoring code (`vieval.score.score_item`). The reward is the number `vieval score` reports for the same answer. Over the six GPU baseline runs (12,000 recorded answers on four benchmarks) the parity check found no difference: see `gym/tools/parity.py`.

## A row

`python -m vieval.gymio export` writes the rows (see `vieval/gymio.py`); each benchmark's `prepare.py` calls it. Rows are stateless: the `vieval` block carries everything scoring needs, so the verifier reads no benchmark folder.

```json
{"responses_create_params": {
   "input": [{"role": "user", "type": "message", "content": [
     {"type": "input_image", "image_url": "file:///.../media/0001.jpg", "detail": "auto"},
     {"type": "input_text", "text": "<question>\nHãy trả lời ngắn gọn bằng một từ hoặc một cụm từ."}]}],
   "temperature": 0.0, "max_output_tokens": 128,
   "metadata": {"chat_template_kwargs": "{\"enable_thinking\": false}"}},
 "vieval": {"benchmark": "mtvqa-vi", "id": "mtvqa-vi/test/VI_10-3", "task": "short", "lang": "vi",
            "question": "...", "references": ["..."], "choices": null,
            "scoring": {"metrics": ["substring", "exact", "f1", "anls"], "primary": "substring",
                        "primary_by_task": null, "official_metric": "mtvqa_acc",
                        "official_level": "basic", "fair_level": "number", "references": "complete"},
            "structured": false,
            "run": {"split": "test", "limit": null, "seed": 2026, "lang": "vi", "bench_path": "..."}}}
```

- **The prompt** is vieval's own template, so a Gym run asks what `vieval run` asks.
- **Images** travel as file:// URLs (vLLM needs `--allowed-local-media-path`) or inline as data: URLs.
- **A clip** is one `input_video` part (`{"type": "input_video", "video_url": "file:///..."}`), in the same two ways. Gym 0.7.0's vllm_model sends it to vLLM as the chat `video_url` part `vieval run` sends (see "Video" in gym/README.md). The verifier never reads media, so it scores video rows as it scores image rows.
- **`run`** is provenance for the importer; the verifier ignores it.
- `gym env schema --resources-server vieval_vqa --search-dir .` prints the schema (`task_data.py`).

## What verify does

1. **Reads the answer:**
   - the final assistant message's text;
   - reasoning items are skipped;
   - a `<think>…</think>` block is removed, the way vieval's runs remove it.
2. **Scores it with `score_item`**, on a one-item card built from the row's scoring fields:
   - the official score: the benchmark's own scorer as written;
   - the fair score: after NFC, case and punctuation, tone placement (hòa = hoà), i/y (kỹ = kĩ), and numbers and number words (mười một = 11);
   - closed answers are read the Vietnamese way: "không đúng" is a no, "Đáp án: B" is B.
3. **Returns the reward**, picked by `reward_mode` in the server config:

| reward_mode | reward |
|---|---|
| `eval` (default) | the fair primary score: vieval's `fair` |
| `official` | the official score as written: vieval's `official` (the fair score when an item has none) |
| `train` | the fair score of a metric that never pays for containment: the primary, or the card's first other string metric when the primary is `substring` (exact match on MTVQA) |

4. **Returns the multi-reward contract.** It comes in Gym's three forms: the scalar `reward`, the `reward_components` dict, and one top-level field per component, which Gym's aggregate metrics report as `mean/<name>`.

| component | meaning |
|---|---|
| `accuracy_fair` | the fair accuracy (in `train` mode, of the train metric) |
| `accuracy_official` | the official accuracy (in `train` mode, the train metric at the official level) |
| `vi_fidelity` | 1 when the answer is in the language the item expects and no other script (Han, kana, hangul, Thai, Cyrillic, U+FFFD) leaks in |
| `format_ok` | 1 when a closed answer parses (a letter, a yes/no) or an open answer is not empty |

5. **Returns diagnostics in `vieval_score`:**
   - the answer and the metric paid;
   - every normalisation rung of every string metric (`ladder`, `fold` included);
   - `fold_only`: right except for diacritics, also a top-level field;
   - the answer's language and the expected one, and script leaks;
   - the parsed letter or verdict, and whether a structured answer complied.

**What is never paid:**
- **`fold`** (diacritics stripped) is a diagnostic in every mode. A model paid for it learns to drop diacritics.
- **`contains`:** a row whose item would be scored on it is refused, in every mode.
- **`substring`**, MTVQA's own rule, is paid only in `eval` and `official`, which reproduce the benchmark. `train` never pays it.

**Edge cases:**
- An empty answer gets reward 0 and `format_ok` 0.
- An item without a reference is measured, not scored: reward 0 and `mask_sample: true`.
- **A failed model call is no answer, not a wrong one.** vllm_model turns vLLM's 400 (the prompt and max tokens exceed the context, or max tokens is invalid) into an empty completion cut for length without output tokens; a response can also say it failed (`status: "failed"`, an `error`). Either gets reward 0, `mask_sample: true` (Gym's means leave it out, as vieval's scores do), `failure_kind: agent_request_failed` and the reason in `failure_reason`. `vieval import-gym` records it as a failed call. A real truncation, which took tokens, stays an answer cut at max tokens.

## Files

| File | What |
|---|---|
| `app.py` | the server, `VievalVqaVerifier` (scoring without a web server) and `VERIFIER_FIXTURE` |
| `task_data.py` | the row schema (`TaskData`) |
| `configs/vieval_vqa.yaml` | the server with `simple_agent` (agent instance `vieval_vqa_simple_agent`) on `data/example.jsonl` |
| `requirements.txt` | the install marker: `nemo-gym[dev]` and vieval from this repository |
| `data/example.jsonl` | eight synthetic rows, two per benchmark |
| `tests/verifier_cases.jsonl` | the verifier fixture: 9 full-reward, 6 zero-reward and 6 malformed cases |
| `tests/test_app.py` | the fixture, the reward modes, the multi-reward contract, `/verify` over HTTP, the example rows, a video row through Gym's schema and converter |

- `data/example.jsonl` and `tests/verifier_cases.jsonl` come from `python3 gym/tools/make_examples.py`. The tests fail when they go stale.
- **vieval in the server venv:** NeMo Gym 0.7.0 builds the venv from a wheel install and drops every requirements line holding `../..`, so the `-e ../../..` line never lands. app.py then imports vieval from the checkout it lives in. vieval is standard library only, so nothing else is missing.

## Commands

From `gym/`:

```bash
gym env test --resources-server vieval_vqa --search-dir .     # this folder's tests, in the server's venv
gym env start --resources-server vieval_vqa --search-dir . --model-type vllm_model \
    --model <model> --model-url http://<host>:8000/v1 --model-api-key dummy
gym eval run --no-serve --search-dir . --agent vieval_vqa_simple_agent \
    --input resources_servers/vieval_vqa/data/example.jsonl --output results/vieval_vqa_example.jsonl
```

## Licensing

- **Code:** this server is part of vieval (this repository) and runs on NeMo Gym (Apache-2.0).
- **Data:** the committed rows are synthetic (made-up questions, one-colour images).
- **Benchmark licences** are in each benchmark's README under `gym/benchmarks/`.
