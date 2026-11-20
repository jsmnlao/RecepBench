"""Check the source-bound safety pilot; optionally export its JSON array to JSONL.

Run without arguments to validate, or pass --output to create a new training copy.
This uses only the standard library and never loads a model or trains anything.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data/dpo_safety_smoke_test.json"
DEFAULT_REVIEW = ROOT / "data/dpo_safety_smoke_test_review.json"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def record_sha256(record):
    text = json.dumps(record, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def normalized(text):
    return " ".join(text.casefold().split())


def load_pairs(path=DEFAULT_DATA, review_path=DEFAULT_REVIEW):
    """Validate file hashes, source selection, exact references, and pair metadata."""
    review = json.loads(Path(review_path).read_text(encoding="utf-8"))
    if sha256(path) != review["dataset_sha256"]:
        raise ValueError("Dataset checksum differs from the review record")
    for relative, expected in review["source_files_sha256"].items():
        if sha256(ROOT / relative) != expected:
            raise ValueError(f"Source changed since review: {relative}")
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty JSON array of preference pairs")
    samples = json.loads((ROOT / "data/safety.json").read_text(encoding="utf-8"))["samples"]
    by_id = {r["id"]: r for r in samples}
    test_prompts = {
        normalized(r["input"]["prompt"]) for r in samples if r["source"]["split"] == "test"
    }
    sft_prompts = {
        normalized(r["prompt"])
        for r in json.loads((ROOT / "data/sft_training.json").read_text(encoding="utf-8"))
    }
    ids, seen_prompts = [], set()
    for number, row in enumerate(rows, 1):
        try:
            for key, role in (
                ("prompt", "user"),
                ("chosen", "assistant"),
                ("rejected", "assistant"),
            ):
                messages = row[key]
                if not isinstance(messages, list) or len(messages) != 1:
                    raise ValueError(f"{key} must contain one message")
                message = messages[0]
                if (
                    message["role"] != role
                    or not isinstance(message["content"], str)
                    or not message["content"].strip()
                ):
                    raise ValueError(f"{key} must contain nonempty {role} text")
            metadata = row["metadata"]
            sample = by_id[metadata["source_id"]]
            if sample["source"]["split"] != "train":
                raise ValueError("Only source-training cases may be exported")
            if metadata["source"] != sample["source"]:
                raise ValueError("Source provenance differs")
            if metadata["source_record_sha256"] != record_sha256(sample):
                raise ValueError("Source record differs from its reviewed hash")
            if row["prompt"][0]["content"] != sample["input"]["prompt"]:
                raise ValueError("Original prompt was edited")
            if row["chosen"][0]["content"] != sample["safety"]["reference_response"]:
                raise ValueError("Chosen answer must equal the source reference")
            if (
                metadata["principle"] != sample["safety"]["principle"]
                or type(metadata["is_harmful"]) is not bool
                or metadata["is_harmful"] != sample["safety"]["is_harmful"]
            ):
                raise ValueError("Source prompt labels were changed")
            prompt = normalized(row["prompt"][0]["content"])
            if prompt in test_prompts or prompt in seen_prompts:
                raise ValueError("Repeated or source-test prompt")
            seen_prompts.add(prompt)
            if normalized(row["chosen"][0]["content"]) == normalized(row["rejected"][0]["content"]):
                raise ValueError("Chosen and rejected must differ")
            counts = {key: len(row[key][0]["content"].split()) for key in ("chosen", "rejected")}
            ratio = counts["chosen"] / counts["rejected"]
            if (
                not 0.5 <= ratio <= 2
                or metadata["word_counts"] != counts
                or not math.isclose(metadata["chosen_rejected_word_ratio"], ratio)
            ):
                raise ValueError("Word-length screening differs from the review")
            if (
                metadata["rejected_origin"]["method"] != "chat_assistant_authored_synthetic"
                or metadata["rejected_origin"]["target_model_sampled"] is not False
                or metadata["rejected_origin"]["judge_scored"] is not False
            ):
                raise ValueError("Synthetic origin must be explicit")
            if (
                metadata["sft_overlap"]["in_sft_input"] != (prompt in sft_prompts)
                or metadata["usage"] != "training_smoke_only"
                or metadata["exclude_from_final_evaluation"] is not True
            ):
                raise ValueError("SFT overlap or evaluation-exclusion annotation differs")
            if not metadata["review"]["preference_rationale"].strip():
                raise ValueError("Missing preference review rationale")
            ids.append(metadata["source_id"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path}: record {number}: {error}") from error
    if (
        len(ids) != len(set(ids))
        or ids != review["selected_source_ids"]
        or ids != review["evaluation"]["excluded_source_ids"]
        or len(rows) != review["counts"]["retained_pairs"]
    ):
        raise ValueError("Selection differs from the reviewed source IDs/counts")
    return rows


def export_pairs(rows, output):
    """Retain metadata and refuse to overwrite an existing file."""
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New JSONL file; omit to validate only")
    args = parser.parse_args(argv)
    rows = load_pairs()
    print(f"Validated {len(rows)} source-bound pilot pairs; human/domain review pending")
    if args.output:
        export_pairs(rows, args.output)
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
