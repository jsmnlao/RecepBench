"""Merge New and Safety training data into the final SFT and DPO splits.

SFT  train = new_training/sft_train + dpo_safety_train (chosen as response)
     test  = new_training/sft_validation + dpo_safety_validation
DPO  train = new_training/dpo_train + dpo_safety_train
     test  = new_training/dpo_validation + dpo_safety_validation
Run from the repository root. Held Safety pairs are already absent from the DPO exports.
"""

import json
from pathlib import Path

DATA = Path("data")


def read(path, dataset):
    rows = [json.loads(line) for line in (DATA / path).read_text(encoding="utf-8").splitlines()
            if line.strip()]
    return [{**r, "metadata": {"dataset": dataset, **r["metadata"]}} for r in rows]


def dpo(path, dataset):
    rows = read(path, dataset)
    for r in rows:
        assert [m["role"] for m in r["prompt"]] == ["user"], r["metadata"]
        assert [m["role"] for m in r["chosen"]] == [m["role"] for m in r["rejected"]] == ["assistant"]
        assert r["chosen"] != r["rejected"], r["metadata"]
    return rows


def as_sft(rows):
    return [{"prompt": r["prompt"][0]["content"], "response": r["chosen"][0]["content"],
             "metadata": r["metadata"]} for r in rows]


def write(out, splits, key):
    for rows in splits.values():
        assert len({key(r) for r in rows}) == len(rows), "duplicate prompts"
    assert not {key(r) for r in splits["train"]} & {key(r) for r in splits["test"]}
    out.mkdir(exist_ok=True)
    for name, rows in splits.items():
        (out / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"{out}/{name}.jsonl: {len(rows)} rows")


safety = {"train": dpo("dpo_safety_train.jsonl", "safety"),
          "test": dpo("dpo_safety_validation.jsonl", "safety")}

write(DATA / "sft_safety_final", {
    "train": read("new_training/sft_train.jsonl", "new") + as_sft(safety["train"]),
    "test": read("new_training/sft_validation.jsonl", "new") + as_sft(safety["test"]),
}, key=lambda r: r["prompt"])

write(DATA / "dpo_safety_final", {
    "train": dpo("new_training/dpo_train.jsonl", "new") + safety["train"],
    "test": dpo("new_training/dpo_validation.jsonl", "new") + safety["test"],
}, key=lambda r: r["prompt"][0]["content"])
