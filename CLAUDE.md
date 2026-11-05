# RecepBench

CSCI 566 project: a benchmark for HIPAA-aware clinic receptionist LLMs and an
alignment study comparing methods on one 7B model. See `CSCI_566_Proposal.pdf`.

## Layout

- `sft/train_sft.py`: LoRA SFT, condition (b).
- `DPO.py`: single-file DPO, condition (c), using official TRL `DPOTrainer` directly.
- `data/`: training JSONL; included example preferences are synthetic smoke data.
- `ckpt/`: local trained adapters, gitignored.
- `.local-backups/`: original DPO code and documentation; gitignored, never upload.

## Conventions

- Run scripts from the repository root.
- SFT defaults to `Qwen/Qwen2.5-7B-Instruct` with LoRA; DPO reads its base from the SFT adapter.
- SFT data: `{"prompt": str, "response": str}` per line.
- DPO data: conversational `prompt`, `chosen`, and `rejected` message lists.
- DPO defaults to the current `ckpt/sft-lora` output; a missing adapter must stop the run.
- Continue SFT with `python DPO.py --data data/dpo.jsonl` or explicitly select another SFT adapter.
- Check each run's `sft_dpo_check.json` for matching initial weights, fixed reference, and policy updates.
- Use the same tokenizer/chat template during training and inference.
- Never include benchmark evaluation scenarios in training data.
- Keep `requirements.txt`, `pyproject.toml`, and `uv.lock` consistent.
- Do not reintroduce the archived modular CLI or a custom Trainer subclass.
