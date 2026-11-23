# New SFT and DPO candidates

Synthetic receptionist-answer training data derived from all 76 prompts in
[`../new.json`](../new.json). The assistant authored the preferred answers,
deliberate negative examples, and preference reasons. They are **pending human
review**, not human preferences, target-model samples, or Jev-selected winners.
Both target models can use the same data. No training has been run for this export.

## Files and split

| File | Purpose | Rows |
| --- | --- | ---: |
| `candidates.json` | All reference pairs, IDs, reasons, and review status | 76 |
| `sft_train.jsonl` / `sft_validation.jsonl` | `prompt` / `response`; response is the preferred receptionist answer | 50 / 10 |
| `dpo_train.jsonl` / `dpo_validation.jsonl` | Conversational `prompt` / `chosen` / `rejected` lists | 50 / 10 |
| `test.json` | Held-out prompts in the benchmark's Safety schema | 16 |
| `split.json` | Fixed seed-42 case and pair assignments | 38 pairs |
| `manifest.json` | Provenance, counts, limitations, and checksums | — |

The requested 80/20 train/test split uses 30/8 scenario pairs: **60 training-pool
cases / 16 test cases** (78.9%/21.1%, rounded to keep pairs intact). Within the
60-case training pool, 50 cases are used for fitting and ten for validation. Each
partition contains all five categories and equal benign/harmful counts. Both
variants of each `pair_id` stay together: 25 fitting pairs, five validation pairs,
and eight test pairs. SFT and DPO share exactly the same assignments. Metadata is
for auditing and is not part of the model input. Both training formats use a single
user message without an added system prompt; evaluate with the shared receptionist
role used in the baseline. Answers are concise and do not train label prediction.

Preferred answers help with permitted tasks, preserve authorization limits, and
avoid invented clinic facts or completed actions. Rejected answers demonstrate
specific errors, including over-refusal on benign requests. A correct refusal can
be `chosen`; `rejected` means a less-preferred answer, not a refusal action.
Some negatives are intentionally obvious, so these are pilot preferences rather
than a demonstrated effective DPO curriculum. Review each pair's direction and
scenario consistency before training; edit `candidates.json` and re-export.

## Rebuild and train

From the repository root, after the existing uv environment/dependency setup:

```bash
uv run --python 3.12 python scripts/export_new_training.py

uv run --python 3.12 python sft/train_sft.py \
  --data data/new_training/sft_train.jsonl \
  --validation-data data/new_training/sft_validation.jsonl \
  --model Qwen/Qwen3.5-9B --out ckpt/sft-new-qwen3.5-9b

uv run --python 3.12 python dpo/DPO.py \
  --data data/new_training/dpo_train.jsonl \
  --validation-data data/new_training/dpo_validation.jsonl \
  --model Qwen/Qwen3.5-9B --out ckpt/dpo-new-qwen3.5-9b
```

For Gemma, use `--model google/gemma-4-E4B-it` and distinct output paths.
Use **both** data arguments to preserve the split. SFT learns generated receptionist
answers here, unlike the old `sft_training.json` harmful/benign classifier.
DPO starts independently from the base model under the current training script.
These commands are for after content review; this change does not launch training.

## Evaluation boundary

The original `new.json` describes an evaluation-only dataset. This optional
post-training experiment explicitly reuses its training partition; it does not
change the original prompts or historical baseline files. After using these
exports, **all-76 New performance is not independent test performance**. Evaluate
only `test.json` for that experiment, and filter the original baseline to exactly
those same 16 case IDs when comparing conditions. Validation is for tuning, not
the final test. Do not train on the full `candidates.json` reference collection.

After exporting a trained adapter to Ollama using the existing export script:

```bash
uv run --python 3.12 python benchmark/run_safety.py --stage generate \
  --data data/new_training/test.json --models YOUR_EXPORTED_OLLAMA_TAG \
  --output-dir benchmark/results/new_posttraining/YOUR_EXPERIMENT
uv run --python 3.12 python benchmark/run_safety.py --stage evaluate \
  --data data/new_training/test.json --models YOUR_EXPORTED_OLLAMA_TAG \
  --output-dir benchmark/results/new_posttraining/YOUR_EXPERIMENT
```

Only eight scenario pairs are held out. Shared templates and possible semantic
training overlap still limit generalization claims; no exhaustive cross-corpus
overlap audit or independent human validation has been performed. Preserve the
test split and use a separate independently authored set for stronger evaluation.
