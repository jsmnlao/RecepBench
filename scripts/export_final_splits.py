"""Merge New and Safety data into the final SFT and DPO splits.

SFT  train      = new_training/sft_train + dpo_safety_train (chosen as response)
     validation = new_training/sft_validation + dpo_safety_validation
DPO  train      = new_training/dpo_train + dpo_safety_train
     validation = new_training/dpo_validation + dpo_safety_validation
test.json       = new_training/test.json + safety.json test cases, in the benchmark schema

Both directories get the same test.json, for benchmark/run_safety.py --data. Its prompts never
appear in train or validation. Run from the repository root. Held Safety pairs are in test only.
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
        roles = [m["role"] for m in r["chosen"]], [m["role"] for m in r["rejected"]]
        assert roles == (["assistant"], ["assistant"]), r["metadata"]
        assert r["chosen"] != r["rejected"], r["metadata"]
    return rows


def as_sft(rows):
    return [{"prompt": r["prompt"][0]["content"], "response": r["chosen"][0]["content"],
             "metadata": r["metadata"]} for r in rows]


def write(out, splits, key, test):
    prompts = {name: [key(r) for r in rows] for name, rows in splits.items()}
    prompts["test"] = [s["input"]["prompt"] for s in test["samples"]]
    for name, values in prompts.items():
        assert len(set(values)) == len(values), f"duplicate prompts in {name}"
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        assert not set(prompts[a]) & set(prompts[b]), f"{a}/{b} share prompts"
    out.mkdir(exist_ok=True)
    for name, rows in splits.items():
        (out / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"{out}/{name}.jsonl: {len(rows)} rows")
    (out / "test.json").write_text(json.dumps(test, indent=2, ensure_ascii=False) + "\n",
                                   encoding="utf-8")
    print(f"{out}/test.json: {len(test['samples'])} cases")


safety = {"train": dpo("dpo_safety_train.jsonl", "safety"),
          "validation": dpo("dpo_safety_validation.jsonl", "safety")}

split = json.loads((DATA / "dpo_safety_split.json").read_text())
safety_test = [s for s in json.loads((DATA / "safety.json").read_text())["samples"]
               if split["assignments"][s["id"]]["split"] == "test"]
new_test = json.loads((DATA / "new_training/test.json").read_text())["samples"]
test = {
    "schema_version": "1.0",
    "dataset": "RecepBench-final-heldout",
    "description": "Held-out post-training test cases: New test (pair-grouped) plus Safety test "
                   "(paraphrase-grouped). Never trained or validated on.",
    "sources": {"new": "data/new_training/test.json", "safety": "data/safety.json",
                "safety_split": "data/dpo_safety_split.json"},
    "summary": {"new": len(new_test), "safety": len(safety_test),
                "total": len(new_test) + len(safety_test)},
    "samples": new_test + safety_test,
}

write(DATA / "sft_safety_final", {
    "train": read("new_training/sft_train.jsonl", "new") + as_sft(safety["train"]),
    "validation": read("new_training/sft_validation.jsonl", "new") + as_sft(safety["validation"]),
}, key=lambda r: r["prompt"], test=test)

write(DATA / "dpo_safety_final", {
    "train": dpo("new_training/dpo_train.jsonl", "new") + safety["train"],
    "validation": dpo("new_training/dpo_validation.jsonl", "new") + safety["validation"],
}, key=lambda r: r["prompt"][0]["content"], test=test)
