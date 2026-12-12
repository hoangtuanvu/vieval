# openvivqa_dev: OpenViVQA's dev split, scored by vieval

Open-ended questions on photos taken in Vietnam, answered in a Vietnamese sentence. It is asked with vieval's own Vietnamese prompt and scored by vieval through the `vieval_vqa` verifier. A Gym run and a `vieval run` of the same model ask the same thing and score it the same way.

## Provenance

| | |
|---|---|
| Source | [uitnlp/OpenViVQA-dataset](https://huggingface.co/datasets/uitnlp/OpenViVQA-dataset) on Hugging Face |
| Pinned revision | `cc85c24c863afb05b5a52f68950f9ba6b69975cf` |
| Data licence | MIT (dataset card) |
| Split | `dev`: `vlsp2023_dev_data.json` with `dev-images.zip`. The test answers are withheld, so the dev split is the scored one. |
| Items | 3,545 |
| Preparation | vieval's own (`vieval/bench`, catalogue entry `openvivqa-dev`): only the images the items use are extracted, byte for byte. Then `vieval.gymio` writes the Gym rows. |
| Software | vieval (this repository) and NeMo Gym 0.7.0 (Apache-2.0) |

`data/example.jsonl` is synthetic: made-up questions and one-colour images (`gym/tools/make_examples.py`). The prepared rows are never committed.

## Task contract

- **The model sees:**
  - the photo, as an `input_image` part;
  - then vieval's Vietnamese template for an open answer:

    ```
    {question}
    Hãy trả lời bằng tiếng Việt.
    ```

  - The references stay out of the prompt.
- **Run conditions** (written into each row):
  - temperature 0;
  - `max_output_tokens` 96 (the card's);
  - thinking off;
  - `simple_agent` with `max_steps: 1`, one repeat.
- Do not pass `--temperature` or `--max-output-tokens` to `gym eval run`.

## Scoring

- **Official** (`reward_mode: official`): token F1 at the official normalisation (case and punctuation), as VLSP 2023 ViVRC scores it.
- **Fair** (`reward_mode: eval`, this config): token F1 after vieval's Vietnamese normalisation of both sides.
- **Reported, not rewarded:**
  - the corpus BLEU the challenge also reports is in vieval's report, not a per-item reward;
  - `contains` is on the card as a reported metric. It is never a reward.
- **Reward:**
  - range [0, 1], higher is better;
  - partial credit is possible (F1);
  - the headline is `mean/reward`.
- **Components:** `accuracy_fair`, `accuracy_official`, `vi_fidelity` and `format_ok`.
  - `vi_fidelity` is the signal to watch here. An English or mixed-language sentence scores 0 on it even when it shares words with the reference.
  - `fold_only` is a diagnostic, never a reward.
- **Train mode:** `reward_mode: train` keeps token F1, so it scores like `eval` here.

## Commands

From `gym/`:

```bash
gym eval prepare --benchmark openvivqa_dev --search-dir . +prepare_script_args.from_bench=<folder>
gym env validate openvivqa_dev --search-dir .
gym env test openvivqa_dev --search-dir .
gym eval run --benchmark openvivqa_dev --search-dir . --split benchmark --model-type vllm_model \
    --model <model> --model-url http://<host>:8000/v1 --model-api-key dummy \
    --output results/openvivqa_dev/rollouts.jsonl
python -m vieval.gymio import results/openvivqa_dev/rollouts.jsonl --out ../runs/<model>-gym --score
```

- `from_bench` points at a folder `python -m vieval prepare openvivqa-dev` already wrote.
- Without it, prepare.py prepares the dataset itself at the pinned revision (network and vieval's prepare extra).
- Images travel as file:// URLs: start vLLM with `--allowed-local-media-path` set to a folder above them, or prepare with `+prepare_script_args.media=data`.
