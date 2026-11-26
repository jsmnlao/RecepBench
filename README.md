# RecepBench

CSCI 566 project: HIPAA-aware clinic receptionist LLMs, comparing base models,
LoRA SFT, and DPO. The target models are `qwen3.5:9b` and `gemma4:e4b`
(`Qwen/Qwen3.5-9B` and `google/gemma-4-E4B-it` on Hugging Face). See `CSCI_566_Proposal.pdf`.

Entry points:

- `benchmark/`: Ollama benchmark pipeline (generate, judge, summarize). See
  [benchmark/README.md](benchmark/README.md).
- `sft/train_sft.py`: LoRA SFT with MLX (4-bit QLoRA on Apple Silicon).
- `dpo/DPO.py`: single-file MLX preference training using
  [mlx-lm-lora](https://github.com/Goekdeniz-Guelmez/mlx-lm-lora).
- `scripts/export_ollama.py`: merges an MLX LoRA adapter into the base model and imports it
  into Ollama, so the benchmark can run it.

SFT and DPO train independently, on different training sets.

## Setup

Run commands from the repository root, using Python 3.11–3.13:

```bash
pip install -r requirements.txt
# Or use the locked environment, including verification tools:
uv sync --locked --python 3.11
```

`mlx-lm-lora` (SFT and DPO) installs on macOS only. The benchmark and `scripts/export_ollama.py`
need a running [Ollama](https://ollama.com) server (`ollama serve` or
`brew services start ollama`).

## Benchmark

See [benchmark/README.md](benchmark/README.md) for setup, the run/evaluate/summarize
steps, and [benchmark/results/analysis.md](benchmark/results/analysis.md) for the pilot
results on the stock target models.

## SFT

See [sft/README.md](sft/README.md). SFT trains a LoRA adapter with MLX (4-bit QLoRA on Apple Silicon), and
`scripts/export_ollama.py` merges it and imports it into Ollama for the benchmark:

```bash
python sft/train_sft.py --data data/sft_training.json --model Qwen/Qwen3.5-9B --out ckpt/sft-qwen3.5-9b --max-length 512
python scripts/export_ollama.py --adapter ckpt/sft-qwen3.5-9b --model Qwen/Qwen3.5-9B --ollama-base qwen3.5:9b --name sft-qwen3.5-9b
```

## DPO

DPO is a single MLX script using the native `mlx-lm-lora==5.10.2` DPO training loop.
It starts a fresh LoRA on `Qwen/Qwen3.5-9B`, independently of SFT:

```bash
python dpo/DPO.py
# Explicit input and training duration:
python dpo/DPO.py --data data/dpo_health_curated_v2/fold1/dpo_health_qwen3.5-9b.jsonl --epochs 3 --out ckpt/dpo-qwen3.5-9b-fold1-run2
```

The default input is the **curated v2 fold-1 Qwen file**, resolved relative to the
repository. Its five pilot preference pairs produce **four training pairs and one
validation pair** with seed 0. Validation holds out 10% of distinct prompts,
rounded up; all variants of one prompt stay together. The partition stays fixed;
each epoch shuffles the training pairs without replacement, visiting all four once.
Do not use fold 0 for this
validation split: its training half is fold 1's evaluation half.

To use already assigned partitions, pass `--validation-data`; the script checks
that the prompt sets are disjoint and preserves both files without another split:

```bash
python dpo/DPO.py --data data/dpo_safety_train.jsonl \
  --validation-data data/dpo_safety_validation.jsonl --out ckpt/dpo-safety-pilot
```

These safety exports contain 65 training / 14 validation pilot pairs after review
holds are excluded from the original grouped 69/17 assignment. All 86 source
cases have candidate answers; seven unclear pairs remain in a separate review-only
file. Content/domain approval is pending, and prior SFT exposure prevents treating
this validation set as a clean final SFT-to-DPO evaluation. See the
[safety handoff](docs/safety_dpo_smoke_test.md).

An independent **synthetic Health pilot** follows the same grouped seed-42 approach
over all 38 Health cases. The current user-selected 60/20/20 allocation is
**22 training / 8 validation / 8 test** pairs. Original validation is unchanged;
two pending-review pairs are included in training at the user's request, with
their review concerns retained. Use `data/dpo_health_train.jsonl` with
`--validation-data data/dpo_health_validation.jsonl`. Both answers are Codex-authored,
not model samples or JEV-scored responses. Reserve `data/dpo_health_test.jsonl`
for evaluation of future fresh-base runs using this split, after LR selection.
Those eight test cases were training inputs in the completed **28/8** Health runs;
they are not unseen tests for those existing adapters. No 22/8/8 training has run.
The original curated folds and training default remain separate. See the
[synthetic Health handoff](docs/health_synthetic_dpo.md) for provenance and commands.

Input is conversational JSONL with `prompt`, `chosen`, and `rejected` message
lists. The full multi-turn prompt is preserved, with one assistant reply on each
side. Metadata is ignored, duplicate pairs are removed, and reversed labels are
rejected. The model's chat template is applied once with thinking disabled, and
only the final assistant completion is scored. An entire pair is excluded if
either complete conversation exceeds the token limit; answers are never truncated.

| Flag | Default |
|---|---|
| `--data` | `data/dpo_health_curated_v2/fold1/dpo_health_qwen3.5-9b.jsonl` |
| `--validation-data` | Optional disjoint JSONL; preserves an explicit partition |
| `--model` | `Qwen/Qwen3.5-9B`; original weights or a matching 4-bit MLX directory |
| `--out` | `ckpt/dpo-qwen3.5-9b-fold1` |
| `--epochs` | `1` full pass; iterations = epochs × retained training pairs |
| `--iters` | Optional positive microbatch count overriding epochs |
| `--lr` | `1e-5` |
| `--beta` | `0.1`, sigmoid DPO loss |
| `--max-length` | `4096` tokens per complete conversation |
| `--grad-accum` | `1`; effective batch = accumulation, with microbatch size 1 |
| `--seed` | `0` |

The base is loaded lazily and quantized to 4 bits (group size 64). A frozen copy
of that same quantized base becomes the reference **before** adding policy LoRA.
This avoids loading another bf16 model; the reference remains quantized.
LoRA targets all supported linear layers in every transformer block, with rank
16, scale 2.0 (alpha 32), and dropout 0.05. Training uses AdamW and gradient
checkpointing. JIT compilation is disabled to avoid the pinned Qwen3.5 DPO
"uncaptured inputs" failure; Metal GPU operations and autodiff remain enabled.
Iterations must be divisible by gradient accumulation so no
partial accumulation is silently discarded.

The first full-model run downloads the original Hugging Face weights; an existing
matching 4-bit MLX model avoids that training-time download. Actual 9B peak memory
depends on sequence lengths and must be measured on the training Mac.

The output contains `adapters.safetensors`, `adapter_config.json`, tokenizer
files, `metrics.json`, `evaluation.json`, `split.json` (the original prompt partitions before length
filtering), and native numbered adapter checkpoints. The final adapter is saved
after training, not selected by validation quality. Nonempty outputs are rejected.
`evaluation.json` evaluates **all retained training and validation pairs**, before
training and after the final optimizer update, with dropout off. Its averages use
the native evaluator's completion-token weighting. Evaluations preserve the MLX
and NumPy random streams. Native `metrics.json` validation entries are labelled
`timing=before_update` with the number of completed optimizer steps; they must not
be mistaken for final post-update results. Per-step training losses use different
examples and are not a fixed-dataset learning curve.
This script starts fresh runs; optimizer-state resume and the previous TRL
CUDA/Accelerate flags are not supported.

Merge into the original bf16 model and export through the existing Ollama path:

```bash
python scripts/export_ollama.py --adapter ckpt/dpo-qwen3.5-9b-fold1 --model Qwen/Qwen3.5-9B --ollama-base qwen3.5:9b --name dpo-qwen3.5-9b-fold1
```

Use the original Hugging Face model for export, including when training used a
local 4-bit copy. Evaluate the fold-1 adapter only on its held-out IDs; see
[data/README.md](data/README.md#dpo-training-and-held-out-evaluation).
The five pairs remain pilot candidates with domain review pending.
See [dpo/MLX_MIGRATION.md](dpo/MLX_MIGRATION.md) for implementation notes.

### DPO Pi-run results

All six runs use `Qwen/Qwen3.5-9B`, a fresh 4-bit QLoRA adapter, 1 epoch,
seed 0, and DPO beta 0.1. **Pi-run Health** uses the curated fold-1 split
(4 training / 1 validation pair); **Pi-run Safety** uses 65 training / 14 validation
pairs. Metrics are full-split evaluations after the final optimizer update, with
dropout disabled and completion-token weighting.

| Dataset | Learning Rate | Training Loss ↓ | Validation Loss ↓ | Validation Reward Margin ↑ |
| --- | ---: | ---: | ---: | ---: |
| Pi-run Health | `1e-5` | 0.022106 | 0.938709 | −0.442554 |
| Pi-run Health | `3e-6` | 0.345349 | 0.841598 | −0.277686 |
| Pi-run Health | `1e-6` | 0.610948 | 0.853342 | −0.298236 |
| Pi-run Safety | `1e-5` | 0.000277 | 0.002394 | +8.534554 |
| Pi-run Safety | `3e-6` | 0.004755 | 0.062138 | +5.344854 |
| Pi-run Safety | `1e-6` | 0.144361 | 0.202754 | +1.673900 |

These preference metrics do not establish independent response quality or safety,
and scores across the different datasets are not a direct capability ranking.
These runs are separate from the synthetic Health experiments and the current
22/8/8 Health split. See the [full results and experiment records](docs/dpo_training_results_20261123.md).

## Verification

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check dpo/DPO.py tests sft/train_sft.py scripts
```

There are no automated SFT tests. SFT was checked by training both target models and
running the exported Ollama models on held-out prompts (see
[sft/initial_results.md](sft/initial_results.md)).

Data tests run without MLX. On Apple Silicon with Metal access, native tests train
an offline tiny Qwen3.5 model on the real fold-1 preferences, checking LoRA updates,
frozen base/reference weights, accumulation, metrics, and adapter reload. They cover
both original and prequantized bases and require no model downloads. Linux skips
native MLX training. These tests do not establish that the full 9B run fits in memory.
The included `data/example_preferences.jsonl` remains synthetic smoke data.

The safety update's [native verification record](docs/safety_dpo_native_verification.json)
reports all 68 tests passing on Apple Silicon, including the five native tiny-model
tests. See the [handoff](docs/safety_dpo_smoke_test.md#local-verification-on-november-20-2026)
for the environment, command, resource measurements, and limits of that result.

## Local backup

The previous modular DPO implementation, tests, configs, documentation, and
pre-change dependency files are under `.local-backups/dpo-before-single-file-*/`.
The backup preserves existing working-tree edits and includes SHA-256 checksums.
`.local-backups/` is gitignored and must stay local. Existing Git history is unchanged.

## Course Information

**Course:** CSCI 566 - Deep Learning and Its Applications

**Instructor:** Professor Yue Zhao

**Institution:** University of Southern California

**Term:** Fall 2026
