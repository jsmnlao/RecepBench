# RecepBench

CSCI 566 project: HIPAA-aware clinic receptionist LLMs, comparing base models,
LoRA SFT, and DPO. The target models are `qwen3.5:9b` and `gemma4:e4b`
(`Qwen/Qwen3.5-9B` and `google/gemma-4-E4B-it` on Hugging Face). See `CSCI_566_Proposal.pdf`.

Entry points:

- `benchmark/`: Ollama benchmark pipeline (generate, judge, summarize). See
  [benchmark/README.md](benchmark/README.md).
- `sft/train_sft.py`: LoRA SFT with MLX (4-bit QLoRA on Apple Silicon).
- `dpo/DPO.py`: one-file preference training using the official
  [TRL DPOTrainer](https://huggingface.co/docs/trl/en/dpo_trainer).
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

`mlx-lm-lora` (SFT) installs on macOS only. The benchmark and `scripts/export_ollama.py`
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

> **Pending migration:** DPO still uses TRL and defaults to `Qwen/Qwen2.5-7B-Instruct`.
> It should move to MLX and the two target models, as SFT did. See
> [dpo/MLX_MIGRATION.md](dpo/MLX_MIGRATION.md).

TRL is pinned to 1.16.0 in both dependency declarations. The script uses the
unmodified `DPOTrainer`; TRL handles the objective, reference policy, tokenization,
evaluation, and checkpoints. There is no custom Trainer or YAML configuration layer.

Use one conversational preference pair per JSONL line:

```json
{"prompt":[{"role":"user","content":"What is 2 + 2?"}],"chosen":[{"role":"assistant","content":"4"}],"rejected":[{"role":"assistant","content":"5"}]}
```

`prompt` may include system/user/assistant history and must end with a user
message. Each completion contains one assistant message. Only text is supported.
Extra metadata is ignored, identical pairs are deduplicated, and contradictory
labels are rejected with line numbers. Keep benchmark scenarios out of training.

Train a fresh LoRA directly on `Qwen/Qwen2.5-7B-Instruct`, independently of SFT.
The default input is the included `data/example_preferences.jsonl`, resolved relative
to the repository so it also works when launching the script from another directory:

```bash
python dpo/DPO.py --out ckpt/dpo-lora
# Explicit model and data overrides:
python dpo/DPO.py --model Qwen/Qwen2.5-7B-Instruct --data data/example_preferences.jsonl --out ckpt/dpo-lora
```

`--model` accepts a Hugging Face model ID or a local model directory. DPO creates
its own LoRA adapter; no SFT run or adapter is required. TRL uses the frozen base
model with LoRA disabled as the reference policy throughout training.

The tokenizer defaults to `--model`. If it is stored separately, provide
`--tokenizer /path/to/matching-tokenizer`. It must have a chat template and either
a pad token or an EOS token; EOS is used for padding when necessary. Training and
inference must use the same tokenizer and chat template.

By default, 10% of distinct prompts are held out with seed 42. All pairs for the
same prompt remain together. To provide a separate validation file:

```bash
python dpo/DPO.py --data data/train_preferences.jsonl --validation-data data/validation_preferences.jsonl --out ckpt/dpo-lora
```

Explicit splits must have no overlapping prompts. Pairs exceeding `--max-length`
are excluded and counted before training, preserving both complete answers.

| Flag | Default |
|---|---|
| `--data` | Repository's `data/example_preferences.jsonl` |
| `--model` | `Qwen/Qwen2.5-7B-Instruct` |
| `--tokenizer` | Same as `--model` |
| `--out` | `ckpt/dpo-lora` |
| `--epochs` | `1` |
| `--lr` | `1e-5` |
| `--beta` | `0.1` |
| `--max-length` | `4096` tokens for prompt + completion |
| `--batch-size` | `1` pair per device per microbatch |
| `--grad-accum` | `8` |
| `--validation-fraction` | `0.1` |
| `--seed` | `42` |
| `--max-steps` | `-1`; a positive value overrides epochs for smoke tests |
| `--device` | `auto`: CUDA, then MPS, then CPU |
| `--precision` | BF16 on supported CUDA GPUs; FP32 otherwise |

Fresh LoRA uses rank 16, alpha 32, dropout 0.05, and `all-linear` target modules.
The loss is standard sigmoid DPO. Gradient checkpointing is enabled, validation
batch size is 1, and weights load explicitly in the selected precision.
The effective batch is `batch-size × grad-accum × worker count`.

For single-node multi-GPU training, let Accelerate launch the same script:

```bash
accelerate launch --multi_gpu --num_processes 4 --mixed_precision bf16 dpo/DPO.py --data data/example_preferences.jsonl --device cuda --precision bf16 --grad-accum 2 --out ckpt/dpo-lora
```

This example preserves the single-GPU effective batch of 8. Each GPU holds the
full base model. CUDA/DDP must be verified on the target cluster.

The output directory contains the final policy adapter, tokenizer, train/eval
metrics, Trainer state, and up to two epoch checkpoints. The reference uses the
original base model, so no separate reference adapter is exported. Reload the policy with
`PeftModel.from_pretrained(base_model, output_dir)`; the base model is still required.
The final export is the last trained policy. Validation reports preference metrics,
not generated-answer quality. Nonempty output directories are rejected.

The simplified script starts fresh runs. Custom resume, cross-run warm starts,
independent reevaluation, manifests, and the old CLI are retained only in the local
backup. Checkpoint files are native Trainer outputs, not a promise of supported
resume through this script. Nothing is uploaded to the Hub automatically.

## Verification

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check dpo/DPO.py tests sft/train_sft.py scripts
```

There are no automated SFT tests. SFT was checked by training both target models and
running the exported Ollama models on held-out prompts (see
[sft/initial_results.md](sft/initial_results.md)).

Tests run DPO directly on a tiny local model on CPU, using both the default example
preferences and an explicit data path. They verify LoRA updates, unchanged base
weights and reference outputs, tokenizer validation, metrics, checkpoints, and
reloading the exported adapter for inference. No SFT run or model download is needed.
These tests do not validate 7B GPU or multi-GPU training. The included
`data/example_preferences.jsonl` is synthetic smoke data, not benchmark training data.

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
