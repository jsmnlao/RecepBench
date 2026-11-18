# RecepBench

CSCI 566 project: a benchmark for HIPAA-aware clinic receptionist LLMs and an
alignment study comparing training methods on two target models
(`qwen3.5:9b`, `gemma4:e4b`). See `CSCI_566_Proposal.pdf`.

## Layout

- `sft/train_sft.py`: LoRA SFT with MLX (4-bit QLoRA).
- `dpo/DPO.py`: single-file DPO, using official TRL `DPOTrainer` directly.
- `scripts/export_ollama.py`: merges a trained MLX LoRA adapter into the bf16 base and imports it into Ollama.
- `data/`: training JSONL; included example preferences are synthetic smoke data.
- `ckpt/`: local trained adapters, gitignored.
- `.local-backups/`: original DPO code and documentation; gitignored, never upload.

## Conventions

- Run scripts from the repository root.
- Target models are `Qwen/Qwen3.5-9B` and `google/gemma-4-E4B-it` (Ollama `qwen3.5:9b` / `gemma4:e4b` in
  the benchmark). SFT defaults to `Qwen/Qwen3.5-9B`; DPO still defaults to `Qwen/Qwen2.5-7B-Instruct`.
- SFT data: `{"prompt": str, "response": str}` per line.
- DPO data: conversational `prompt`, `chosen`, and `rejected` message lists.
- Run DPO with `python dpo/DPO.py`; it defaults to the repository's example preference data.
- DPO accepts `--model` and an optional matching `--tokenizer`; it does not depend on SFT output.
- DPO uses the frozen base model with LoRA disabled as its reference policy.
- Verify with `.venv/bin/python -m pytest -q`; tests use an offline tiny model without SFT.
- Use the same tokenizer/chat template during training and inference.
- Never include benchmark evaluation scenarios in training data.
- Keep `requirements.txt`, `pyproject.toml`, and `uv.lock` consistent.
- Do not reintroduce the archived modular CLI or a custom Trainer subclass.
