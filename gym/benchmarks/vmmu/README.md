# vmmu: VMMU (ViExam) single-question exam images, scored by vieval

Vietnamese multiple-choice exam questions, each rendered as one image: mathematics, physics, chemistry, biology, geography, driving tests and IQ tests. It is scored by vieval through the `vieval_vqa` verifier. A Gym run and a `vieval run` of the same model ask the same thing and score it the same way.

## Provenance

| | |
|---|---|
| Source | [anvo25/vmmu](https://huggingface.co/datasets/anvo25/vmmu) on Hugging Face |
| Pinned revision | `9e2fce91c08df89871ec0ca66463d613a4bf122e` |
| Data licence | MIT (dataset card) |
| Split | `full_vqa`, rows whose `multiple_question` is false (one question per image) |
| Items | 2,523 |
| Preparation | vieval's own (`vieval/bench`, catalogue entry `vmmu`), then `vieval.gymio` writes the Gym rows |
| Software | vieval (this repository) and NeMo Gym 0.7.0 (Apache-2.0) |

`data/example.jsonl` is synthetic: a made-up instruction and one-colour images (`gym/tools/make_examples.py`). The prepared rows are never committed.

## Task contract

- **The model sees:**
  - the exam image, as an `input_image` part;
  - then the dataset's own Vietnamese instruction, sent as it is (the card's prompt is `{question}`). It asks for the chosen letter in braces, as in `{A}`.
  - The answer letter stays out of the prompt.
- **Run conditions** (written into each row):
  - temperature 0;
  - `max_output_tokens` 1024 (the card's: the model may reason before its letter);
  - thinking off;
  - `simple_agent` with `max_steps: 1`, one repeat.
- **A choice constraint**, as a default `vieval run` sends it (`--so-style structured`): the answer is one of the option letters (`metadata.extra_body.structured_outputs`), the bare letter, which the official and the fair readings both take as the answer. `+prepare_script_args.structured=false` drops it, as `vieval run --so-style none` does: the model then answers in its own words, and the official reading wants the letter in braces.
- Do not pass `--temperature` or `--max-output-tokens` to `gym eval run`.

## Scoring

- **Official** (`reward_mode: official`): accuracy, with the letter read the official way, from the last `{X}` in the answer. Under the constraint the answer is the letter itself, read as it is.
- **Fair** (`reward_mode: eval`, this config): accuracy, with the letter read the Vietnamese-aware way.
  - The reader accepts the last `{X}`, a letter after a label ("Đáp án: B", "Tôi chọn phương án C") or a bare letter ("B", "(B)").
  - A long answer without a label is not guessed.
- **Reward:**
  - 0 or 1, higher is better;
  - the headline is `mean/reward`.
- **Components:**
  - `accuracy_fair`, `accuracy_official`, `vi_fidelity` and `format_ok`;
  - `format_ok` is 1 when a letter parses.
- **Train mode:** `reward_mode: train` scores like `eval` (a closed task has no containment metric).

## Commands

From `gym/`:

```bash
gym eval prepare --benchmark vmmu --search-dir . +prepare_script_args.from_bench=<folder>
gym env validate vmmu --search-dir .
gym env test vmmu --search-dir .
gym eval run --benchmark vmmu --search-dir . --split benchmark --model-type vllm_model \
    --model <model> --model-url http://<host>:8000/v1 --model-api-key dummy \
    --output results/vmmu/rollouts.jsonl
python -m vieval.gymio import results/vmmu/rollouts.jsonl --out ../runs/<model>-gym --score
```

- `from_bench` points at a folder `python -m vieval prepare vmmu` already wrote.
- Without it, prepare.py prepares the dataset itself at the pinned revision (network and vieval's prepare extra).
- Images travel as file:// URLs: start vLLM with `--allowed-local-media-path` set to a folder above them, or prepare with `+prepare_script_args.media=data`.
