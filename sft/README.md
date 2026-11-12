# SFT

LoRA SFT of `Qwen/Qwen2.5-7B-Instruct` on reference replies.

Run from the repository root. Use `uv` to create a Python 3.12 environment and install the shared dependencies:

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

If `.venv` already exists with the dependencies installed, activate it with `source .venv/bin/activate`.

Start training on a GPU with bf16 support:

```bash
python sft/train_sft.py --data data/sft.jsonl --out ckpt/sft-lora   # single GPU, bf16
```

## Data

One JSON object per line, `{"prompt": str, "response": str}` (other keys are ignored). Each row is trained as a user
turn and an assistant turn through the model's chat template, with loss on the response only. 10% of rows are held
out for validation.

At eval time, send each prompt the same way: `[{"role": "user", "content": prompt}]` through the chat template
(`apply_chat_template(..., add_generation_prompt=True)`).

## Flags

| Flag | Default | Notes |
|---|---|---|
| `--data` | `data/sft.jsonl` | Training file. |
| `--model` | `Qwen/Qwen2.5-7B-Instruct` | Hugging Face ID or local path, e.g. a Gemma model. |
| `--out` | `ckpt/sft-lora` | Where the LoRA adapter is saved (small add-on weights, not a full model copy). |
| `--epochs` | `3` | Passes over the data. 2–3 suits a few hundred rows; more tends to memorize. |
| `--lr` | `1e-4` | Typical for LoRA. Try `5e-5` if validation loss is unstable or rises early. |
| `--max-length` | `4096` | Max tokens for prompt + response. Longer rows are cut, losing the end of the response, so check the longest rows fit. |

## Fixed settings

- **LoRA**: rank `r=16`, `lora_alpha=32` (scale, 2× rank by convention), dropout `0.05`, applied to all linear layers.
- **Batch**: 1 example per step, gradients accumulated over 16 steps, so the effective batch size is 16.
- **Learning rate schedule**: warm up over the first 3% of steps, then cosine decay toward zero.
- **Checkpoints**: validation loss is measured each epoch. The epoch with the lowest validation loss is kept and
  saved to `--out`.
- **TRL defaults**: bf16 precision and gradient checkpointing, both to save memory.

## Out of memory?

Lower `--max-length` first. If that isn't enough, the next step is 4-bit QLoRA, which isn't set up yet.

## Independent DPO experiment

DPO runs independently from this SFT script. It creates a fresh LoRA on the selected
model and reads conversational preference pairs from `data/example_preferences.jsonl`
by default:

```bash
python dpo/DPO.py --model Qwen/Qwen2.5-7B-Instruct --out ckpt/dpo-lora
```

The frozen base model serves as DPO's reference with LoRA disabled. See the root
[README](../README.md#dpo) for data format, flags, and verification commands.
