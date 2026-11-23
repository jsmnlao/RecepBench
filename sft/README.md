# SFT

LoRA SFT of `Qwen/Qwen3.5-9B` or `google/gemma-4-E4B-it` with MLX on Apple Silicon (4-bit QLoRA), then export to
Ollama for the benchmark.

Run from the repository root. Use `uv` to create a Python 3.12 environment and install the shared dependencies:

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

Train, then merge into the bf16 base weights and import into Ollama (needs `ollama serve` running and the stock tag
pulled, e.g. `ollama pull gemma4:e4b`):

```bash
python sft/train_sft.py --data data/sft_training.json --model google/gemma-4-E4B-it --out ckpt/sft-gemma4-e4b --max-length 512
python scripts/export_ollama.py --adapter ckpt/sft-gemma4-e4b --model google/gemma-4-E4B-it --ollama-base gemma4:e4b --name sft-gemma4-e4b

python sft/train_sft.py --data data/sft_training.json --model Qwen/Qwen3.5-9B --out ckpt/sft-qwen3.5-9b --max-length 512
python scripts/export_ollama.py --adapter ckpt/sft-qwen3.5-9b --model Qwen/Qwen3.5-9B --ollama-base qwen3.5:9b --name sft-qwen3.5-9b
```

On a 24 GB M4 Pro each run trains in a few minutes on 86 rows (peak memory 15.4 GB for Gemma, 18.6 GB for Qwen). The
first run downloads the bf16 base weights from Hugging Face (16 GB / 19 GB).

## Data

`{"prompt": str, "response": str}` rows, as a JSON array or JSONL (other keys are ignored). Each row is trained as a
user turn and an assistant turn through the model's chat template, with loss on the response only. 10% of rows
(seeded shuffle) are held out for validation; the split is written to `<out>/data/`.

`data/sft_training.json` holds safety prompts labelled `"harmful"` or `"benign"`, so this run trains a prompt
classifier rather than a receptionist.

The [New answer-training candidates](../data/new_training/README.md) instead train
receptionist responses. They provide pair-grouped train/validation files; pass
`--validation-data` with `--data` to preserve those assignments. Their synthetic
answers require human review, and only the separate New test partition may be
used for held-out post-training evaluation.

## Flags

| Flag | Default | Notes |
|---|---|---|
| `--data` | `data/sft.jsonl` | Training file. |
| `--validation-data` | None | Separate validation file; disables the automatic row split and rejects shared prompts. |
| `--model` | `Qwen/Qwen3.5-9B` | Hugging Face ID or local path, e.g. `google/gemma-4-E4B-it`. |
| `--out` | `ckpt/sft-lora` | Where the LoRA adapter is saved (small add-on weights, not a full model copy). |
| `--epochs` | `3` | Passes over the data. 2–3 suits a few hundred rows; more tends to memorize. |
| `--lr` | `1e-4` | Typical for LoRA. Try `5e-5` if validation loss is unstable or rises early. |
| `--max-length` | `4096` | Max tokens for prompt + response. Longer rows are cut, so check the longest rows fit. |

## Fixed settings

- **Base**: loaded from the bf16 Hugging Face weights and quantized to 4 bits in memory (QLoRA).
- **LoRA**: rank `16`, scale `2.0` (`alpha / rank` = 32 / 16), dropout `0.05`, on every linear layer of every block.
- **Batch**: 1 example per step, gradients accumulated over 16 steps, so the effective batch size is 16.
- **Learning rate schedule**: warm up over the first 3% of optimizer steps, then cosine decay toward zero.
- **Checkpoints**: validation loss is measured and the adapter saved after each epoch
  (`<out>/0000078_adapters.safetensors`, ...). `<out>/adapters.safetensors` is the final epoch, not the best one.

## Export to Ollama

`scripts/export_ollama.py` adds each LoRA update into the original bf16 weights (`W += scale * (A @ B).T`) and copies every
other tensor unchanged, into `<out>/merged/`. It then runs `ollama create` with the stock tag's template, parameters,
and quantization (`nvfp4` for both target tags), so the tuned and stock models differ only in weights. The merged
folder is a full bf16 copy (16–19 GB); delete it once the Ollama model works.

## Out of memory?

Lower `--max-length` first, then close other apps. Training needs about 15–19 GB of unified memory.

## Independent DPO experiment

DPO runs independently from this SFT script, also using MLX QLoRA. It creates a
fresh LoRA on `Qwen/Qwen3.5-9B` and defaults to the five curated fold-1 preferences
in `data/dpo_health_curated_v2/fold1/dpo_health_qwen3.5-9b.jsonl`:

```bash
python dpo/DPO.py --out ckpt/dpo-qwen3.5-9b-fold1
```

The frozen 4-bit base is copied before attaching policy LoRA and serves as DPO's reference. See the root
[README](../README.md#dpo) for data format, flags, and verification commands.
