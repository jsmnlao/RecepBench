# TODO: Move DPO to MLX

**For the DPO owner.** SFT has moved from TRL to MLX, and DPO should follow so that both methods train the same
models on the same stack. Nothing in `dpo/` has been changed yet. This note covers why, and what the move involves.

## Why

- **The target models changed.** We confirmed the benchmark's Ollama models as the study's base models:
  `qwen3.5:9b` (`Qwen/Qwen3.5-9B`) and `gemma4:e4b` (`google/gemma-4-E4B-it`). `dpo/DPO.py` still defaults to
  `Qwen/Qwen2.5-7B-Instruct`.
- **TRL doesn't fit locally.** bf16 LoRA needs 16–19 GB for the weights alone. Our training machine is a 24 GB Apple
  Silicon Mac, and bitsandbytes 4-bit QLoRA needs CUDA.
- **MLX already works for SFT.** `mlx-lm-lora` (already in `requirements.txt`) has a DPO trainer and supports both
  architectures. Trained adapters reach the benchmark through `scripts/export_ollama.py`. See
  [`sft/initial_results.md`](../sft/initial_results.md) for how the SFT move went.

## What needs to change

1. **Data format.** `mlx-lm-lora` DPO reads string fields: `{"prompt": str, "chosen": str, "rejected": str}`, with an
   optional `"system": str`. Our files use chat-message lists
   (`{"prompt": [{"role": "user", ...}], "chosen": [{"role": "assistant", ...}], ...}`), so they need converting,
   either in a small script or inside the training script. Multi-turn prompts won't fit the string format directly.
2. **Training script.** Following `sft/train_sft.py`, call `mlx_lm_lora.train.main({...})` with
   `"train_mode": "dpo"` and `"beta"` (default 0.1), plus the same LoRA settings as SFT for comparability: rank 16,
   scale 2.0, dropout 0.05, all layers. The data goes in a folder containing `train.jsonl` and `valid.jsonl`.
3. **Reference model and memory: the main problem.** Without `reference_model_path`, `mlx-lm-lora` loads a second,
   full **bf16** copy of `--model` as the frozen reference. That is 16–19 GB on top of the policy, which won't fit in
   24 GB. A likely fix, **not yet tested**:
   ```bash
   python -m mlx_lm convert --hf-path Qwen/Qwen3.5-9B -q --mlx-path ckpt/qwen3.5-9b-4bit
   ```
   Then pass that folder as both `model` and `reference_model_path`, without `load_in_4bits`. That gives a 4-bit
   policy and a 4-bit reference (about 11 GB together). The reference is then the 4-bit base, not the base with LoRA
   disabled as in TRL. This is mathematically the same reference, but quantized.
4. **Export.** Run `scripts/export_ollama.py --adapter <out> --model <HF id> --ollama-base <tag> --name dpo-...`
   unchanged. Point `--model` at the original Hugging Face ID, not the 4-bit copy, so the merge goes into the bf16
   weights.
5. **Tests and docs.** `tests/test_DPO.py:184` asserts the Qwen2.5 default, and other tests assume TRL's
   `DPOTrainer`. `CLAUDE.md` and the root `README.md` describe DPO as TRL-based, with a reference policy that disables
   LoRA. Update these together.

## Decided

- **SFT and DPO train independently, on different training sets.** DPO starts from the base model with a fresh LoRA,
  never from the SFT adapter. `data/sft_training.json` is SFT-only.
- `data/example_preferences.jsonl` is synthetic smoke-test data, so DPO still needs its own preference set.
