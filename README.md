# RecepBench

CSCI 566 project: HIPAA-aware clinic receptionist LLMs, comparing a base model,
LoRA SFT, and DPO. See `CSCI_566_Proposal.pdf`.

Training entry points:

- `sft/train_sft.py`: supervised fine-tuning on reference replies.
- `DPO.py`: one-file preference training using the official
  [TRL DPOTrainer](https://huggingface.co/docs/trl/en/dpo_trainer).

## Setup

Run commands from the repository root, using Python 3.11–3.13:

```bash
pip install -r requirements.txt
# Or use the locked environment, including verification tools:
uv sync --locked --python 3.11
```

TRL is pinned to 1.16.0 in both dependency declarations. The script uses the
unmodified `DPOTrainer`; TRL handles the objective, reference policy, tokenization,
evaluation, and checkpoints. There is no custom Trainer or YAML configuration layer.

## SFT

See [sft/README.md](sft/README.md). SFT produces a LoRA adapter and its tokenizer:

```bash
python sft/train_sft.py --data data/sft.jsonl --out ckpt/sft-lora
```

## DPO

Use one conversational preference pair per JSONL line:

```json
{"prompt":[{"role":"user","content":"What is 2 + 2?"}],"chosen":[{"role":"assistant","content":"4"}],"rejected":[{"role":"assistant","content":"5"}]}
```

`prompt` may include system/user/assistant history and must end with a user
message. Each completion contains one assistant message. Only text is supported.
Extra metadata is ignored, identical pairs are deduplicated, and contradictory
labels are rejected with line numbers. Keep benchmark scenarios out of training.

Continue the current SFT adapter at `ckpt/sft-lora`, using the base model recorded
in its adapter config and the tokenizer exported by SFT:

```bash
python DPO.py --data data/dpo.jsonl --out ckpt/dpo-lora
```

To use another SFT run, pass `--adapter /path/to/your/sft-adapter`. The local
directory must contain `adapter_config.json` and adapter weights. A missing
adapter stops the run before model loading. DPO always continues these existing
SFT weights, retaining their LoRA configuration and using their initial values
as TRL's frozen reference.

The tokenizer defaults to the SFT adapter directory. If it is stored separately,
provide `--tokenizer /path/to/sft-tokenizer` from that same SFT run. Training and
inference must use the same chat template.

By default, 10% of distinct prompts are held out with seed 42. All pairs for the
same prompt remain together. To provide a separate validation file:

```bash
python DPO.py --data data/dpo.jsonl --validation-data data/dpo_validation.jsonl --adapter ckpt/sft-lora --out ckpt/dpo-lora
```

Explicit splits must have no overlapping prompts. Pairs exceeding `--max-length`
are excluded and counted before training, preserving both complete answers.

| Flag | Default |
|---|---|
| `--adapter` | `ckpt/sft-lora` |
| `--epochs` | `1` |
| `--lr` | `1e-5` |
| `--beta` | `0.1` |
| `--max-length` | `4096` tokens for prompt + completion |
| `--batch-size` | `1` pair per device per microbatch |
| `--grad-accum` | `8` |
| `--validation-fraction` | `0.1` |
| `--seed` | `42` |
| `--device` | `auto`: CUDA, then MPS, then CPU |
| `--precision` | BF16 on supported CUDA GPUs; FP32 otherwise |

The existing SFT adapter supplies the LoRA rank, alpha, dropout, and target modules.
The loss is standard sigmoid DPO. Gradient checkpointing is enabled, validation
batch size is 1, and weights load explicitly in the selected precision.
The effective batch is `batch-size × grad-accum × worker count`.

For single-node multi-GPU training, let Accelerate launch the same script:

```bash
accelerate launch --multi_gpu --num_processes 4 --mixed_precision bf16 DPO.py --data data/dpo.jsonl --adapter ckpt/sft-lora --device cuda --precision bf16 --grad-accum 2 --out ckpt/dpo-lora
```

This example preserves the single-GPU effective batch of 8. Each GPU holds the
full base model. CUDA/DDP must be verified on the target cluster.

The output directory contains the final policy adapter, tokenizer, train/eval
metrics, Trainer state, and up to two epoch checkpoints. TRL also saves its frozen
`ref/` adapter. Reload the policy explicitly with
`PeftModel.from_pretrained(base_model, output_dir)`; the base model is still required.
The final export is the last trained policy. Validation reports preference metrics,
not generated-answer quality. Nonempty output directories are rejected.

Every run compares the policy and reference against the actual input SFT weights
before training. After training, it verifies that the reference still matches SFT
and the policy has changed. Results are printed and saved to `sft_dpo_check.json`:

- `sft_adapter`: absolute path to the actual SFT input.
- `sft_weights_sha256`: fingerprint of its adapter tensors, normalized to FP32.
- `policy_starts_from_sft` and `reference_starts_from_sft`: must both be `true`.
- `reference_unchanged` and `policy_updated`: must both be `true`.

A failed check stops the run. The report remains available for post-training
failures. Adapter fingerprints compare values after FP32 normalization so PEFT's
dtype upcasting does not create a false mismatch.

The simplified script starts fresh runs. Custom resume, cross-run warm starts,
independent reevaluation, manifests, and the old CLI are retained only in the local
backup. Checkpoint files are native Trainer outputs, not a promise of supported
resume through this script. Nothing is uploaded to the Hub automatically.

## Verification

```bash
uv run pytest -q
uv run ruff check DPO.py tests
```

Tests execute the existing SFT script on a tiny local model with CPU runtime
overrides, then pass its actual trained adapter to DPO. They cover both the default
adapter path and an explicit path, verify the saved checks, and confirm that an
injected reference-weight change is rejected. No model downloads are needed. The included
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
