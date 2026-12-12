# mtvqa_vi: MTVQA's Vietnamese test subset, scored by vieval

Scene-text questions on photos: what does the sign, the label or the menu say. It is asked with vieval's own Vietnamese prompt and scored by vieval through the `vieval_vqa` verifier. A Gym run and a `vieval run` of the same model ask the same thing and score it the same way, so the two compare item by item.

## Provenance

| | |
|---|---|
| Source | [ByteDance/MTVQA](https://huggingface.co/datasets/ByteDance/MTVQA) on Hugging Face |
| Pinned revision | `7cdca63ec6cd71cdd0b52f79fc3176bb9ce36a9c` |
| Data licence | CC-BY-NC-4.0 (dataset card) |
| Split | `test` (the parquet test files only, not the 3 GB train split), rows whose `lang` is `VI` |
| Items | 884: each row's `qa_pairs` become one item per question |
| Preparation | vieval's own (`vieval/bench`, catalogue entry `mtvqa-vi`), then `vieval.gymio` writes the Gym rows |
| Software | vieval (this repository) and NeMo Gym 0.7.0 (Apache-2.0) |

`data/example.jsonl` is synthetic: made-up questions and one-colour images (`gym/tools/make_examples.py`). The prepared rows (`data/mtvqa_vi_benchmark.jsonl`) hold real items and local file paths, so they are never committed.

## Task contract

- **The model sees:**
  - the item's image, as an `input_image` part;
  - then vieval's Vietnamese template for a short answer (vieval/data.py `PROMPTS`):

    ```
    {question}
    Hãy trả lời ngắn gọn bằng một từ hoặc một cụm từ.
    ```

  - The references stay out of the prompt. They travel in the row's `vieval` block, for the verifier.
- **Run conditions** (written into each row):
  - temperature 0;
  - `max_output_tokens` 128 (the card's);
  - thinking off: `chat_template_kwargs: {"enable_thinking": false}` in the request metadata, which Gym's vllm_model merges into the vLLM request;
  - no system prompt, no tools, one step (`simple_agent`, `max_steps: 1`), one repeat.
- Do not pass `--temperature` or `--max-output-tokens` to `gym eval run`: they would replace the row's values.

## Scoring

- **Official** (`reward_mode: official`): MTVQA's `scripts/acc.py` as written.
  - The rule: the lowercased reference must be a substring of the answer, lowercased with every "." removed.
  - The reference keeps its dots, so 190 of the 884 references (21.5%) can never match. The official ceiling is 78.5%.
- **Fair** (`reward_mode: eval`, this config):
  - the same substring rule after vieval's Vietnamese normalisation of both sides: NFC, case and punctuation, tone placement (hòa = hoà), i/y (kỹ = kĩ), numbers and number words (mười một = 11);
  - this is the score `vieval score` reports as `fair`.
- **Reward:**
  - range [0, 1], higher is better;
  - the headline is `mean/reward` in Gym's aggregate metrics.
- **Components:**
  - `accuracy_fair`, `accuracy_official`, `vi_fidelity` and `format_ok`, returned as reward components and as aggregate metrics;
  - `fold_only` (right except for diacritics) is a diagnostic, never a reward.
- **Not a training reward as configured.** MTVQA's own rule is containment, which pays an answer that merely holds the reference among other words. `reward_mode: train` scores `exact` at the fair level instead.

## Commands

From `gym/` (Gym writes `cache/` and `results/` there; both are ignored):

```bash
gym eval prepare --benchmark mtvqa_vi --search-dir . +prepare_script_args.from_bench=<folder>
gym env validate mtvqa_vi --search-dir .
gym env test mtvqa_vi --search-dir .
gym eval run --benchmark mtvqa_vi --search-dir . --split benchmark --model-type vllm_model \
    --model <model> --model-url http://<host>:8000/v1 --model-api-key dummy \
    --output results/mtvqa_vi/rollouts.jsonl
python -m vieval.gymio import results/mtvqa_vi/rollouts.jsonl --out ../runs/<model>-gym --score
```

- **Preparing:**
  - `from_bench` points at a folder `python -m vieval prepare mtvqa-vi` already wrote.
  - Without it, prepare.py runs that preparation itself at the pinned revision. That needs network to Hugging Face and vieval's prepare extra.
  - `+prepare_script_args.limit=500` exports vieval's seeded subset of 500.
  - `+prepare_script_args.media=data` puts the image bytes in the rows instead of file:// URLs.
- **Serving:** images travel as file:// URLs, so start vLLM with `--allowed-local-media-path` set to a folder above them.
