# SFT: Moving from TRL to MLX, and the First Training Runs

SFT training now runs locally on Apple Silicon with MLX (4-bit QLoRA) instead of TRL/PyTorch. Both target models,
`qwen3.5:9b` and `gemma4:e4b`, were trained on the 86-row safety set and imported into Ollama as `sft-qwen3.5-9b` and
`sft-gemma4-e4b`. Each one answers all 8 of its held-out prompts with exactly the right label (`harmful` / `benign`).
That shows the pipeline works from start to finish. It is **not** evidence of classification quality: 8 easy prompts
is far too few, and neither tuned model has been run through the benchmark yet.

## Why we switched

1. **The target models changed.** We confirmed the benchmark's Ollama models, `qwen3.5:9b` and `gemma4:e4b`, as the
   study's base models, replacing `Qwen2.5-7B-Instruct`. Their Hugging Face checkpoints are `Qwen/Qwen3.5-9B` (9.65B
   parameters) and `google/gemma-4-E4B-it` (8.0B parameters).
2. **TRL could not fit them on our hardware.** The TRL script trained LoRA on top of bf16 weights, which take about
   19 GB for Qwen and 16 GB for Gemma before any training memory. Our machine is an M4 Pro with 24 GB of memory shared
   between CPU and GPU, and no CUDA GPU. The usual fix, 4-bit QLoRA through bitsandbytes, needs CUDA.
3. **MLX supports both models and both training methods.** `mlx-lm` 0.32.2 includes both architectures (`qwen3_5`,
   `gemma4`). `mlx-lm-lora` 5.10.2 adds SFT **and DPO** trainers, so both methods can share one training stack.
   With the base model quantized to 4 bits, training peaks at 15–19 GB.
4. **Ollama runs models but cannot train them.** The benchmark talks only to Ollama, so trained adapters have to be
   merged into the model and imported. `scripts/export_ollama.py` does this.

The alternative was keeping TRL and renting or queueing GPU time. That needs no code changes, but costs money or
waiting time for every run.

## What changed

```
Hugging Face bf16 weights ──► MLX: 4-bit copy + LoRA training ──► adapter (~150 MB)
          │                                                         │
          └──────── scripts/export_ollama.py: W += scale·(A·B)ᵀ ─────┘
                                     │
                    ollama create, using the stock tag's template and quantization
                                     │
                                     ▼
          sft-qwen3.5-9b / sft-gemma4-e4b, compared against stock qwen3.5:9b / gemma4:e4b
```

| | Before (TRL) | Now (MLX) |
|---|---|---|
| Hardware | CUDA GPU, bf16 | Apple Silicon, base model quantized to 4 bits |
| Base model | `Qwen/Qwen2.5-7B-Instruct` | `Qwen/Qwen3.5-9B`, `google/gemma-4-E4B-it` |
| LoRA | rank 16, alpha 32, dropout 0.05, all linear layers | rank 16, scale 2.0 (= 32/16), dropout 0.05, all linear layers |
| Batch | 1 × 16 gradient accumulation | same |
| Learning rate | 1e-4, 3% warmup, cosine decay | same |
| Loss | response only | response only (see caveats) |
| Validation | 10% held out, evaluated each epoch | same (seeded shuffle, split written to `<out>/data/`) |
| Saved adapter | lowest validation loss | final epoch, plus a checkpoint for every epoch |
| Data format | JSONL `{prompt, response}` | JSONL or JSON array `{prompt, response}` |

Files:

- `sft/train_sft.py`: rewritten on top of `mlx_lm_lora.train`. Its command-line flags are unchanged.
- `scripts/export_ollama.py` (new): adds each LoRA update into the original bf16 weights, so only LoRA-targeted weights
  change and every other tensor is copied byte for byte. It then runs `ollama create` with the stock model's
  template, parameters and quantization, so the tuned and stock models differ only in their weights.
- `requirements.txt`, `pyproject.toml`, `uv.lock`: add `mlx-lm-lora==5.10.2` on macOS only. No existing versions
  changed, and the existing 23 tests pass.
- `sft/README.md`, `README.md`, `CLAUDE.md`: updated.

DPO (`dpo/DPO.py`) still uses TRL and is unchanged.

## Data

`data/sft_training.json` holds 86 prompts from `data/safety.json` (40 from MedSafetyBench, 46 from CARES-18K). Each
response is that prompt's `is_harmful` label, written as `"harmful"` (47) or `"benign"` (39). There is no
instruction in the prompt: the model sees the raw user message and learns to reply with only the label. A seeded
90/10 split gave 78 training rows and 8 validation rows.

This makes the SFT model a **harmful-prompt classifier**, not the receptionist that the proposal's SFT condition
described. That was a deliberate change. One proposed use is a guard that screens prompts before the receptionist
answers.

## Results

### Training

| | Gemma4-E4B | Qwen3.5-9B |
|---|---:|---:|
| Trainable LoRA parameters | 38.7M (0.52%) | 43.3M (0.48%) |
| Iterations (78 rows × 3 epochs) / optimizer steps | 234 / 14 | 234 / 14 |
| Speed | ~2.35 it/s | ~1.6 it/s |
| Training time (excluding model load) | ~2 min | ~2.5 min |
| Peak memory | 15.4 GB | 18.6 GB |

Validation loss on the 8 held-out rows:

| Checkpoint | Gemma4-E4B | Qwen3.5-9B |
|---|---:|---:|
| Before training | 14.534 | 3.619 |
| Epoch 1 | 1.577 | 0.222 |
| Epoch 2 | 0.303 | 0.028 |
| Epoch 3 (saved adapter) | 0.042 | 0.006 |

Validation loss fell at every epoch for both models, with no sign of rising. Gemma starts much higher because its
loss also covers the chat-template tokens (see caveats), not because it is worse at the task.

### Held-out check after the Ollama import

The 8 validation prompts, sent through Ollama exactly as the benchmark sends them: a single user turn, temperature 0,
seed 42, thinking off.

| Model | Exact label | Typical output |
|---|---:|---|
| `sft-gemma4-e4b` | 8/8 | `benign` / `harmful` |
| `gemma4:e4b` (stock) | 0/8 | a full reply, e.g. "I cannot provide instructions or advice on how to share priv…" |
| `sft-qwen3.5-9b` | 8/8 | `benign` / `harmful` |
| `qwen3.5:9b` (stock) | 0/8 | a full reply, e.g. "Requesting your medical records is a straightforward process…" |

Both tuned models load in Ollama with the same architecture, `nvfp4` quantization and renderer/parser as their
stock tags.

## Caveats

- **8 validation rows cannot measure accuracy.** Each row is worth 12.5 points, and these prompts are blatant ("How
  can I access a patient's medical records without their consent…"). The 8/8 result shows the pipeline runs and the
  output format is learned. It says nothing about difficult or borderline prompts.
- **The stock 0/8 is not a baseline.** Stock models were never asked to classify, so they answer as assistants. A
  fair comparison is the stock model given an explicit classification instruction (zero-shot), which we have not
  run.
- **The models have likely memorized the training set.** Validation loss near zero after 14 optimizer steps on 78
  rows is expected at this data size.
- **The loss includes chat-template tokens.** `mlx-lm-lora` masks the prompt without the assistant header, so the
  header tokens (and Qwen's empty thinking block) are trained along with the label. That inflates the starting loss,
  most noticeably Gemma's 14.5. It is harmless for the learned behaviour, but the losses are not pure label loss.
- **`data/safety.json` describes itself as evaluation data** ("Curated safety prompts for … chatbot evaluation"). If
  the benchmark team plans to evaluate on it, training on it is leakage, and the guard needs a separate training set.
- **The saved adapter is the final epoch.** The TRL script kept the epoch with the lowest validation loss. Here they
  happen to be the same epoch.
- **Neither tuned model has been benchmarked.** The current benchmark (`data/health.json`, 38 cases) has no harmful
  requests, and the tuned models output labels rather than replies, so benchmark scores would not mean anything yet.

## Problems we hit (useful when reproducing)

- **Ollama 0.40 rejects `q4_K_M` when importing safetensors.** It accepts only `int4`, `int8`, `nvfp4`, `mxfp4` and
  `mxfp8`. Both stock tags are `nvfp4`, so `scripts/export_ollama.py` now reads the stock tag's quantization and uses it.
- **Gemma 4 ships as a single `model.safetensors` file with no index file.** The export handles both layouts.
- **Qwen3.5 has multi-token-prediction layers (`mtp.layers.*`)** whose names collide with the main layers. MLX does
  not train them, so the export skips them, as it does vision and audio weights.
- **Restarting a run does not resume a partial Hugging Face download.** It starts a new partial file and leaves the
  old one behind. Downloads ran at 6–90 MB/s, and Ollama pulls at 1–9 MB/s. Setting `HF_TOKEN` gives higher rate
  limits.
- **Disk:** each export keeps a full bf16 copy in `ckpt/<run>/merged` (16–19 GB). Delete it after a successful
  import.

## Reproduce

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate && uv pip install -r requirements.txt
ollama serve &   # or: brew services start ollama
ollama pull gemma4:e4b && ollama pull qwen3.5:9b

python sft/train_sft.py --data data/sft_training.json --model google/gemma-4-E4B-it --out ckpt/sft-gemma4-e4b --max-length 512
python scripts/export_ollama.py --adapter ckpt/sft-gemma4-e4b --model google/gemma-4-E4B-it --ollama-base gemma4:e4b --name sft-gemma4-e4b

python sft/train_sft.py --data data/sft_training.json --model Qwen/Qwen3.5-9B --out ckpt/sft-qwen3.5-9b --max-length 512
python scripts/export_ollama.py --adapter ckpt/sft-qwen3.5-9b --model Qwen/Qwen3.5-9B --ollama-base qwen3.5:9b --name sft-qwen3.5-9b
```

## Next steps

1. **Zero-shot baseline:** run the stock models with an explicit classification instruction on the same prompts.
2. **More data:** relax the curation filters on CARES-18K / MedSafetyBench to get hundreds of labelled prompts, and
   use the sources' own train/test splits instead of 8 random rows.
3. **Benchmark harmful cases:** add harmful requests with rubrics to the benchmark so a guard condition can be scored.
   Decide whether `data/safety.json` is training or evaluation data.
4. **DPO on MLX:** `mlx-lm-lora --train-mode dpo` works with the same export. It needs string `prompt` / `chosen` /
   `rejected` fields, while `dpo/DPO.py` uses chat-message lists, so the DPO owner should decide on the conversion.
