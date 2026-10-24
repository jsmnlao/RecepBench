# RecepBench

CSCI 566 project: a benchmark for HIPAA-aware clinic receptionist LLMs, plus an alignment study comparing training
methods on one 7B model. See `CSCI_566_Proposal.pdf`.

## Layout

```
data/   training data from the benchmark team, e.g. data/sft.jsonl
sft/    supervised fine-tuning, condition (b)
dpo/    DPO, condition (c)
ckpt/   trained adapters, one subdirectory per method, e.g. ckpt/sft-lora (gitignored)
```

Each method directory has its own `README.md` and `train_<method>.py`. Dependencies for all methods live in the
root `requirements.txt`, so every condition trains on the same library versions.

## Conventions

- Run scripts from the repo root: `python sft/train_sft.py --data data/sft.jsonl --out ckpt/sft-lora`.
- All methods use the same base model (`Qwen/Qwen2.5-7B-Instruct`) with LoRA, so results are comparable.
- SFT data is JSONL, one `{"prompt": str, "response": str}` per line.
- Prompts are sent as a single user turn through the model's chat template, in training and at eval.
- Training data never includes benchmark (eval) scenarios.
