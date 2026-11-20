# DPO on MLX

`dpo/DPO.py` now replaces the former TRL entry point with one self-contained
MLX QLoRA script. It calls the native `mlx-lm-lora==5.10.2` `train_dpo` loop;
there is no custom Trainer, loss implementation, or configuration framework.

## Input and defaults

- Model: `Qwen/Qwen3.5-9B`, starting independently of SFT with a fresh adapter.
- Input: `data/dpo_health_curated_v2/fold1/dpo_health_qwen3.5-9b.jsonl`.
- Five pilot pairs, grouped by full prompt and split into four training / one
  validation pair with seed 0. All partitions stay within fold 1's training half.
- Optional `--validation-data` supplies an explicit disjoint JSONL validation file
  and disables that internal split. The safety task uses it to preserve its saved
  grouped partition; it does not change the HealthBench defaults or fold rules.
- One epoch, learning rate `1e-5`, sigmoid DPO with beta `0.1`,
  microbatch size 1, gradient accumulation 1, maximum length 4096.
- `--iters` overrides epochs. The iteration count must be divisible by
  `--grad-accum`; this prevents silently exporting an adapter with no update.

## Multi-turn data and reference

The upstream string-based DPO dataset wrapper cannot directly represent these
multi-turn prompts. The script therefore renders each original conversation with
the matching chat template once, with thinking disabled, then supplies token IDs
and prompt lengths directly to the native trainer. Only the final assistant
completion contributes to the preference scores. Prefix mismatches, identical
tokenized alternatives, and empty splits are rejected. Overlong pairs are excluded
whole rather than truncated.

Original weights are loaded lazily and quantized with MLX's model-aware
`quantize_model` (4 bits, group size 64). Existing matching 4-bit MLX models can
also be loaded. Parameters are evaluated one tensor at a time before cloning the
frozen, evaluation-mode reference. Policy LoRA is attached afterward: rank 16,
scale 2.0 (alpha 32), dropout 0.05, all supported linear layers in all blocks.
The reference uses the same quantized base; there is no second bf16 model load.
This quantized reference differs numerically from the former full-precision TRL
reference. Full 9B training peak memory still requires measurement.

The pinned MLX 0.32.4 / mlx-lm 0.32.2 / mlx-lm-lora 5.10.2 combination raises
"uncaptured inputs" in the compiled Qwen3.5 DPO step. This script disables JIT
compilation before training; native Metal operations and automatic differentiation
remain active. Native tests exercise this workaround without an environment override.

The upstream loop also recreates its batch iterator at every step. A small scoped
adapter keeps one native iterator throughout training and restores the original
factory afterward. Each epoch therefore uses a seeded permutation of all training
pairs without replacement; the train/validation partition stays fixed. Tests record
actual Metal batches over two epochs and check that each training pair appears once
per epoch.

Full-split evaluation is saved separately in `evaluation.json`, before training
and after the final optimizer update. It covers every retained pair, with the native
completion-token-weighted aggregation and dropout disabled. Both MLX and NumPy
PRNG states and the policy's mode are restored, including on evaluation errors.
Native validation in `metrics.json` is explicitly labelled `before_update` with
completed optimizer steps: the upstream loop validates before its numbered step.
Use the separate final evaluation for checkpoint comparisons, not the last native
validation or a sequence of losses from different training examples.

## Run and export

```bash
python dpo/DPO.py
python scripts/export_ollama.py --adapter ckpt/dpo-qwen3.5-9b-fold1 --model Qwen/Qwen3.5-9B --ollama-base qwen3.5:9b --name dpo-qwen3.5-9b-fold1
```

The first run downloads the base weights if uncached. Export always merges into
the original bf16 model, even if training used a local quantized copy.
Adapters, tokenizer files, prompt partitions, metrics, and numbered adapter
checkpoints are saved under `--out`. Outputs must be fresh; native adapter
checkpoints do not provide optimizer-state resume through this script.
The former TRL device, precision, batch-size, and Accelerate launch flags are removed.

Run `.venv/bin/python -m pytest -q` on an Apple Silicon Mac with Metal access for
native offline tiny-Qwen3.5 training and reload checks. Linux runs data and pipeline
tests and skips native MLX cases. Frozen preference files are never rewritten.
