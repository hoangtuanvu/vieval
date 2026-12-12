# viinfographicvqa: ViInfographicVQA's single-image test split, scored by vieval

Questions on Vietnamese infographics and documents: health notices, weather maps, economic charts. It is asked with vieval's own Vietnamese prompt and scored by vieval through the `vieval_vqa` verifier. A Gym run and a `vieval run` of the same model ask the same thing and score it the same way.

## Provenance

| | |
|---|---|
| Source | [VLAI-AIVN/ViInfographicVQA](https://huggingface.co/datasets/VLAI-AIVN/ViInfographicVQA) on Hugging Face (AAAI 2026) |
| Pinned revision | `587be24db1adaeef8e090f0699522cd99af147f8` |
| Data licence | `unknown`: the dataset card states none. `gym env publish` refuses the manifest until a licence is established. |
| Split | `single_test` (the parquet test file only, not the 13 GB train split) |
| Items | 1,374 |
| Preparation | vieval's own (`vieval/bench`, catalogue entry `viinfographicvqa`), then `vieval.gymio` writes the Gym rows |
| Software | vieval (this repository) and NeMo Gym 0.7.0 (Apache-2.0) |

`data/example.jsonl` is synthetic: made-up questions and one-colour images (`gym/tools/make_examples.py`). The prepared rows are never committed.

## Task contract

- **The model sees:**
  - the item's image, as an `input_image` part;
  - then vieval's Vietnamese template for a short answer:

    ```
    {question}
    Hãy trả lời ngắn gọn bằng một từ hoặc một cụm từ.
    ```

  - The references stay out of the prompt.
- **Run conditions** (written into each row):
  - temperature 0;
  - `max_output_tokens` 96 (the card's);
  - thinking off (`chat_template_kwargs` in the request metadata);
  - `simple_agent` with `max_steps: 1`, one repeat.
- Do not pass `--temperature` or `--max-output-tokens` to `gym eval run`.

## Scoring

- **Official** (`reward_mode: official`): the dataset's own code (`src/common/metrics.py`) as written.
  - The answer is lowercased and stripped, and loses quotes and a final ".".
  - The score is `Levenshtein.ratio`, an indel ratio rather than the edit distance of the paper's ANLS. It is kept when it reaches 0.5.
- **Fair** (`reward_mode: eval`, this config): standard ANLS (tau 0.5) after vieval's Vietnamese normalisation of both sides.
- **Reward:**
  - range [0, 1], higher is better;
  - partial credit is possible (ANLS);
  - the headline is `mean/reward`.
- **Components:** `accuracy_fair`, `accuracy_official`, `vi_fidelity` and `format_ok`. `fold_only` is a diagnostic, never a reward.
- **Train mode:** `reward_mode: train` keeps ANLS, which is not a containment metric, so it scores like `eval` here.

## Commands

From `gym/`:

```bash
gym eval prepare --benchmark viinfographicvqa --search-dir . +prepare_script_args.from_bench=<folder>
gym env validate viinfographicvqa --search-dir .
gym env test viinfographicvqa --search-dir .
gym eval run --benchmark viinfographicvqa --search-dir . --split benchmark --model-type vllm_model \
    --model <model> --model-url http://<host>:8000/v1 --model-api-key dummy \
    --output results/viinfographicvqa/rollouts.jsonl
python -m vieval.gymio import results/viinfographicvqa/rollouts.jsonl --out ../runs/<model>-gym --score
```

- `from_bench` points at a folder `python -m vieval prepare viinfographicvqa` already wrote.
- Without it, prepare.py prepares the dataset itself at the pinned revision (network and vieval's prepare extra).
- Images travel as file:// URLs: start vLLM with `--allowed-local-media-path` set to a folder above them, or prepare with `+prepare_script_args.media=data`.
