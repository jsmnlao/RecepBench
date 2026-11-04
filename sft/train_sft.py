"""LoRA SFT for condition (b) on {"prompt": str, "response": str} rows. Loss is on the response only.

    python sft/train_sft.py --data data/sft.jsonl --out ckpt/sft-lora
"""
import argparse

from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/sft.jsonl")
p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
p.add_argument("--out", default="ckpt/sft-lora")
p.add_argument("--epochs", type=float, default=3)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--max-length", type=int, default=4096)
a = p.parse_args()

ds = load_dataset("json", data_files=a.data, split="train").select_columns(["prompt", "response"])
# Wrap as chat turns so training goes through the model's chat template, same as inference.
ds = ds.map(
    lambda r: {"prompt": [{"role": "user", "content": r["prompt"]}],
               "completion": [{"role": "assistant", "content": r["response"]}]},
    remove_columns=["prompt", "response"],
)
ds = ds.train_test_split(test_size=0.1, seed=0)

trainer = SFTTrainer(
    model=a.model,
    train_dataset=ds["train"],
    eval_dataset=ds["test"],
    peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM"),
    args=SFTConfig(
        output_dir=a.out,
        num_train_epochs=a.epochs,
        learning_rate=a.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,  # float < 1 = ratio of total steps
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        max_length=a.max_length,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        logging_steps=5,
        report_to="none",
    ),
)
trainer.train()
trainer.save_model()
