"""LoRA SFT with MLX on Apple Silicon. Loss is on the response only.

Reads {"prompt": str, "response": str} rows (JSON array or JSONL), holds out 10% for validation,
and trains a LoRA adapter on a 4-bit copy of the base model (QLoRA). Merge it for Ollama with
scripts/export_ollama.py.

    python sft/train_sft.py --data data/sft_training.json --model google/gemma-4-E4B-it \
        --out ckpt/sft-gemma4-e4b
"""
import argparse
import json
import random
from pathlib import Path

from mlx_lm_lora.train import main as mlx_train

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/sft.jsonl")
p.add_argument("--model", default="Qwen/Qwen3.5-9B")
p.add_argument("--out", default="ckpt/sft-lora")
p.add_argument("--epochs", type=int, default=3)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--max-length", type=int, default=4096)
a = p.parse_args()

text = Path(a.data).read_text(encoding="utf-8")
if text.lstrip().startswith("["):
    rows = json.loads(text)
else:
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
rows = [{"prompt": r["prompt"], "completion": r["response"]} for r in rows]
random.Random(0).shuffle(rows)
n_valid = max(1, len(rows) // 10)

out = Path(a.out)
data_dir = out / "data"
data_dir.mkdir(parents=True, exist_ok=True)
for name, split in (("valid", rows[:n_valid]), ("train", rows[n_valid:])):
    lines = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in split)
    (data_dir / f"{name}.jsonl").write_text(lines)

n_train = len(rows) - n_valid
accum = 16
iters = a.epochs * n_train  # micro-batches of 1 row
steps = max(1, iters // accum)  # optimizer updates, which the LR schedule counts
mlx_train({
    "model": a.model,
    "load_in_4bits": True,
    "train": True,
    "train_mode": "sft",
    "data": str(data_dir),
    "adapter_path": str(out),
    "mask_prompt": True,
    "num_layers": -1,
    "lora_parameters": {"rank": 16, "scale": 2.0, "dropout": 0.05},  # scale = alpha/rank = 32/16
    "batch_size": 1,
    "gradient_accumulation_steps": accum,
    "iters": iters,
    "learning_rate": a.lr,
    "lr_schedule": {
        "name": "cosine_decay",
        "arguments": [a.lr, steps, 0.0],
        "warmup": int(0.03 * steps),
    },
    "max_seq_length": a.max_length,
    "grad_checkpoint": True,
    "val_batches": -1,
    "steps_per_eval": n_train,  # once per epoch
    "save_every": n_train,
    "steps_per_report": accum,
    "seed": 0,
    "fuse": False,  # scripts/export_ollama.py merges into bf16 weights, not the 4-bit copy
})
