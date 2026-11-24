# RecepBench

CSCI 566 project: a benchmark for HIPAA-aware clinic receptionist LLMs and an
alignment study comparing training methods on two target models
(`qwen3.5:9b`, `gemma4:e4b`). See `CSCI_566_Proposal.pdf`.

## Layout

- `sft/train_sft.py`: LoRA SFT with MLX (4-bit QLoRA).
- `dpo/DPO.py`: single-file MLX QLoRA DPO, using `mlx-lm-lora`'s native training loop.
- `scripts/export_ollama.py`: merges a trained MLX LoRA adapter into the bf16 base and imports it into Ollama.
- `data/`: training JSONL; included example preferences are synthetic smoke data.
- `ckpt/`: local trained adapters, gitignored.
- `.local-backups/`: original DPO code and documentation; gitignored, never upload.

## Conventions

- Run scripts from the repository root.
- Target models are `Qwen/Qwen3.5-9B` and `google/gemma-4-E4B-it` (Ollama `qwen3.5:9b` / `gemma4:e4b` in
  the benchmark). SFT and DPO default to `Qwen/Qwen3.5-9B` with independent fresh LoRA adapters.
- SFT data: `{"prompt": str, "response": str}` per line.
- DPO data: conversational `prompt`, `chosen`, and `rejected` message lists.
- Run DPO with `python dpo/DPO.py`; its default input is
  `data/dpo_health_curated_v2/fold1/dpo_health_qwen3.5-9b.jsonl` (five pilot pairs).
- DPO accepts `--model`; its tokenizer must preserve full multi-turn chat history and the
  final assistant prefix. Do not flatten history into one user turn or apply the template twice.
- DPO accepts `--validation-data` for an explicit disjoint validation JSONL file; this
  preserves saved partitions instead of applying the default internal 90/10 split.
- Safety preferences use the whole 86-case source pool with a saved grouped 57/12/17
  train/validation/test assignment. Original safety source splits are provenance only.
  Export accepted pairs by partition; review holds and test cases never enter training
  or validation. Final splits: `data/{sft,dpo}_safety_final/` (`train.jsonl`,
  `validation.jsonl`, shared `test.json` for the benchmark).
- DPO quantizes the base once, then clones a frozen 4-bit reference before adding policy LoRA.
  It does not depend on SFT output. LoRA is rank 16, scale 2.0 (alpha 32), dropout 0.05.
- Verify with `.venv/bin/python -m pytest -q`; native MLX tests use an offline tiny Qwen3.5
  model on an Apple Silicon Mac with Metal access. Linux runs data tests and skips MLX training.
- Use the same tokenizer/chat template during training and inference.
- Keep DPO training/validation inside the selected fold's training half; never mix folds.
- Keep `requirements.txt`, `pyproject.toml`, and `uv.lock` consistent.
- Do not reintroduce the archived modular CLI or a custom Trainer subclass.
