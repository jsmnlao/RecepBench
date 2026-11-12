# RecepBench

CSCI 566 project: a benchmark for HIPAA-aware clinic receptionist LLMs and an
alignment study comparing methods on one 7B model. See `CSCI_566_Proposal.pdf`.

## Layout

- `sft/train_sft.py`: LoRA SFT, condition (b).
- `dpo/DPO.py`: single-file DPO, condition (c), using official TRL `DPOTrainer` directly.
- `data/`: training JSONL; included example preferences are synthetic smoke data.
- `ckpt/`: local trained adapters, gitignored.
- `.local-backups/`: original DPO code and documentation; gitignored, never upload.

## Conventions

- Run scripts from the repository root.
- SFT and DPO independently default to `Qwen/Qwen2.5-7B-Instruct` with fresh LoRA adapters.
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
