# RecepBench

A DPO training pipeline that accepts an external SFT checkpoint or LoRA adapter.
The same experiment runs on Apple MPS, one CUDA GPU, or single-node multi-GPU DDP.

## Setup

```bash
uv sync --locked --python 3.11
uv run recepbench --help
```

The lockfile fixes TRL 1.16.0 and the compatible training stack. Install separately
on macOS and Linux; a Mac virtual environment is not portable to a GPU cluster.
CUDA machines need a working NVIDIA driver and CUDA-enabled PyTorch. No CUDA-only
extensions, quantization packages, or external scoring services are required.

## Preference data

Use one conversational preference pair per JSONL line:

```json
{"prompt":[{"role":"user","content":"What is 2 + 2?"}],"chosen":[{"role":"assistant","content":"4"}],"rejected":[{"role":"assistant","content":"5"}]}
```

`prompt` can contain system, user, and assistant history and must end with a user
message. Each completion contains one assistant message. This first version
supports text, without tool calls or multimodal content.

```bash
uv run recepbench dpo validate --data data/example_preferences.jsonl
```

Validation needs no model and reports malformed rows with line numbers. Identical
rows are deduplicated; reversed labels for the same pair are rejected. The included
ten pairs are **synthetic smoke-test examples**, not a task training dataset.

## Train with your future SFT output

Edit `configs/experiment.yaml`:

```yaml
model:
  source: /absolute/path/to/sft-checkpoint
  kind: full
```

For an existing LoRA adapter:

```yaml
model:
  source: /absolute/path/to/sft-adapter
  kind: adapter
  base_source: /absolute/path/to/base-model
  tokenizer_source: /absolute/path/to/sft-tokenizer
```

`base_source` can be omitted when the adapter correctly identifies its base model.
`tokenizer_source` defaults to the checkpoint tokenizer, then the base tokenizer.
The tokenizer must include the correct SFT chat template; the pipeline does not
guess it. `revision`, `base_revision`, and `tokenizer_revision` can pin Hub inputs.
Existing adapters retain their own LoRA architecture; the `lora` section only
configures a newly added adapter for a full checkpoint.

Paths in an experiment are relative to the YAML file, with environment-variable
expansion. The CLI `--output-dir` override is relative to the current directory.
Set `data.train_file` and optionally `data.validation_file` to your actual data.
Without an explicit validation file, prompts are grouped before a seeded split.
Pairs exceeding the configured total token length are excluded and counted, not
silently truncated. Extra metadata columns are not passed to the model.

```bash
uv run recepbench dpo train --config configs/experiment.yaml --profile mps
uv run recepbench dpo evaluate --run-dir artifacts/dpo --profile mps
```

MPS uses FP32. To try a public small model before SFT is ready:

```bash
# Downloads Qwen2.5-0.5B-Instruct the first time; runs two optimizer steps.
uv run recepbench dpo train --config configs/smoke.yaml --profile mps
```

## Switch to a GPU cluster

The launcher runs on a single allocated Linux node. The scheduler is responsible
for reserving GPUs and setting their visibility; this project does not submit jobs
or implement multi-node rendezvous yet.

```bash
# Review the exact Accelerate command without requiring a GPU or loading a model.
uv run recepbench dpo launch --config configs/experiment.yaml \
  --profile cuda-ddp --num-processes 4 --dry-run

# A single CUDA GPU:
uv run recepbench dpo train --config configs/experiment.yaml --profile cuda-single

# Invoke once per allocated node/job, not once per GPU:
uv run recepbench dpo launch --config configs/experiment.yaml \
  --profile cuda-ddp --num-processes 4
```

CUDA profiles default to BF16. Use `--precision fp32` when the hardware does not
support BF16. `--per-device-batch-size` adjusts memory use without changing the
experiment's effective batch size. Precision is passed consistently to both the
launcher and Trainer.

```text
global_batch_size = pairs_per_GPU × GPU_count × gradient_accumulation_steps
```

With the default effective batch of 8 pairs, batch 1 uses accumulation 8 on one
device, 2 on four GPUs, and 1 on eight GPUs. Non-divisible configurations fail
before model loading. DDP replicates the base model on each GPU; its weights must
fit on each GPU. FSDP/DeepSpeed and multi-node execution are future extensions.

## Outputs and restarting

Each run stores:

- `final/`: policy adapter and tokenizer; the base checkpoint remains an external dependency.
- `reference/`: the immutable initial adapter, including the initial SFT adapter when provided.
- `train.jsonl`, `validation.jsonl`: the exact retained split.
- `initial_metrics.json`, `metrics.json`: initial/final validation loss, pair count,
  implicit reward accuracy, margin, and chosen/rejected rewards.
- `manifest.json`: resolved experiment/runtime, source revisions or local content
  fingerprints, data fingerprints, package versions, topology, and completion status.
- `checkpoint-N/`: policy plus optimizer, scheduler, RNG, and Trainer state.

Evaluation counts every validation pair once, including uneven distributed splits.
It measures held-out preference behavior, not generated-answer quality. The initial
loss should be approximately `log(2)` when policy and reference match; strict
reward accuracy is zero for ties.

```bash
# Exact continuation: original configuration, device profile, and world size.
uv run recepbench dpo train --config configs/experiment.yaml --profile mps \
  --resume artifacts/dpo/checkpoint-50

# Move weights to another environment, reset optimizer, preserve the original reference.
uv run recepbench dpo train --config configs/experiment.yaml --profile cuda-single \
  --output-dir artifacts/cuda-continuation --init-from-run artifacts/dpo
```

For DDP resume/warm start, pass the same options through `dpo launch`.
An existing output directory is protected from accidental overwrite. Keep the
referenced base checkpoint accessible and unchanged. Hub inputs are pinned to
resolved commits; local sources are checked using content fingerprints. Independent
evaluation uses the saved tokenizer and split rather than mutable source data.

## Verification

```bash
# Offline tiny-model tests; no pretrained model download.
uv run pytest -q -m "not distributed and not mps"
uv run pytest -q -m mps

# Two CPU/Gloo workers test the distributed path on a host allowing local sockets.
uv run pytest -q -m distributed
uv run ruff check src tests
```

The tests cover SFT adapter inputs, fixed references, adapter updates, reload,
checkpoint resume, cross-run warm starts, and evaluation with an uneven pair count.
Actual CUDA/BF16 behavior must also be verified on the target cluster.

See [architecture notes](docs/architecture.md) for subsystem boundaries.

## Course Information
**Course:** CSCI 566 - Deep Learning and Its Applications

**Instructor:** Professor Yue Zhao

**Institution:** University of Southern California

**Term:** Fall 2026
