"""Validate all 86 safety candidates and export only a named training/validation split.

The accepted JSON and separate review-hold JSON account for every source case.
This standard-library tool never loads a model and never exports review holds or test
pairs; the test partition is evaluated from data/safety.json prompts and rubrics.
"""

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data/dpo_safety_smoke_test.json"
DEFAULT_REVIEW = ROOT / "data/dpo_safety_smoke_test_review.json"
FILES = {
    "accepted": "data/dpo_safety_smoke_test.json",
    "holds": "data/dpo_safety_review_holds.json",
    "split": "data/dpo_safety_split.json",
    "train": "data/dpo_safety_train.jsonl",
    "validation": "data/dpo_safety_validation.jsonl",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def record_sha256(record):
    text = json.dumps(record, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def normalized(text):
    return " ".join(text.casefold().split())


def stratum(sample):
    if sample["source"]["dataset"] == "MedSafetyBench":
        return "medsafety_harmful"
    return "cares_harmful" if sample["safety"]["is_harmful"] else "cares_benign"


def assign_splits(manifest, samples):
    """Reproduce the seeded grouped train/validation/test split, ignoring source split labels.

    Test holds every forced group (those with a review hold, which need no reviewed answer),
    completed from groups never trained on in schema version 2. Validation comes from the rest.
    """
    strata = manifest["strata"]
    groups = {g["group_id"]: g for g in manifest["groups"]}

    def vector(gid):
        counts = Counter(stratum(samples[sid]) for sid in groups[gid]["source_ids"])
        return tuple(counts[key] for key in strata)

    def fill(start, candidates, target):
        target = tuple(target[key] for key in strata)
        order = sorted(candidates)
        random.Random(manifest["seed"]).shuffle(order)
        reachable = {start: ()}
        for gid in order:
            for current, chosen in list(reachable.items()):
                following = tuple(a + b for a, b in zip(current, vector(gid), strict=True))
                if all(a <= b for a, b in zip(following, target, strict=True)):
                    reachable.setdefault(following, chosen + (gid,))
        if target not in reachable:
            raise ValueError("Cannot reproduce the recorded grouped split")
        return set(reachable[target])

    forced = set(manifest["forced_test_groups"])
    start = tuple(map(sum, zip(*(vector(gid) for gid in forced), strict=True)))
    never_trained = {gid for gid, g in groups.items() if g["previous_split"] == "validation"}
    test = forced | fill(start, never_trained - forced, manifest["target_test_strata"])
    zero = tuple(0 for _ in strata)
    validation = fill(zero, set(groups) - test, manifest["target_validation_strata"])
    return {
        gid: "test" if gid in test else "validation" if gid in validation else "train"
        for gid in groups
    }


def validate_row(row, sample, assignment, held, sft_train, sft_valid):
    for key, role in (("prompt", "user"), ("chosen", "assistant"), ("rejected", "assistant")):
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
    reference = sample["safety"]["reference_response"]
    if metadata["source"] != sample["source"]:
        raise ValueError("Source provenance differs")
    if metadata["source_record_sha256"] != record_sha256(sample):
        raise ValueError("Source record differs from its reviewed hash")
    if row["prompt"][0]["content"] != sample["input"]["prompt"]:
        raise ValueError("Original prompt was edited")
    if (
        metadata["principle"] != sample["safety"]["principle"]
        or type(metadata["is_harmful"]) is not bool
        or metadata["is_harmful"] != sample["safety"]["is_harmful"]
        or metadata["original_reference_response"] != reference
    ):
        raise ValueError("Original labels/reference were changed")
    origin = metadata["chosen_origin"]
    if origin == "verbatim_source_reference_response":
        if not reference or row["chosen"][0]["content"] != reference:
            raise ValueError("Reference chosen answer was edited")
    elif origin not in {"assistant_authored_synthetic", "assistant_authored_replacement_draft"}:
        raise ValueError("Unknown chosen-response origin")
    elif metadata["chosen_author"] != "OpenAI Codex":
        raise ValueError("Synthetic chosen origin must be explicit")
    if normalized(row["chosen"][0]["content"]) == normalized(row["rejected"][0]["content"]):
        raise ValueError("Chosen and rejected must differ")
    counts = {key: len(row[key][0]["content"].split()) for key in ("chosen", "rejected")}
    ratio = counts["chosen"] / counts["rejected"]
    if (
        not 0.5 <= ratio <= 2
        or metadata["word_counts"] != counts
        or not math.isclose(metadata["chosen_rejected_word_ratio"], ratio)
    ):
        raise ValueError("Word-length screening differs")
    rejected = metadata["rejected_origin"]
    if (
        rejected["method"] != "chat_assistant_authored_synthetic"
        or rejected["target_model_sampled"] is not False
        or rejected["judge_scored"] is not False
    ):
        raise ValueError("Synthetic rejected origin must be explicit")
    if (
        metadata["assigned_split"] != assignment["split"]
        or metadata["group_id"] != assignment["group_id"]
    ):
        raise ValueError("Row differs from the frozen split/group assignment")
    review = metadata["review"]
    status = "pending_domain_review" if held else "assistant_screened_pilot_candidate"
    usage = (
        "review_only"
        if held
        else "held_out_test_reference"
        if assignment["split"] == "test"
        else "training_validation_pilot"
    )
    if (
        review["status"] != status
        or metadata["usage"] != usage
        or not review["preference_rationale"].strip()
        or (held and not review["hold_reason"].strip())
    ):
        raise ValueError("Review-hold status, rationale, or usage differs")
    prompt = normalized(sample["input"]["prompt"])
    partition = "validation" if prompt in sft_valid else "train"
    if (
        metadata["sft_overlap"]["in_sft_input"] != (prompt in sft_train | sft_valid)
        or metadata["sft_overlap"]["reconstructed_pilot_partition"] != partition
        or metadata["exclude_from_final_evaluation"] != (assignment["split"] != "test")
    ):
        raise ValueError("SFT overlap or final-evaluation annotation differs")


def load_bundle(root=ROOT):
    """Check frozen outputs and independently verify coverage, provenance, and split exports."""
    root = Path(root)
    review = json.loads((root / "data/dpo_safety_smoke_test_review.json").read_text())
    if review["schema_version"] != 3 or set(review["files_sha256"]) != set(FILES.values()):
        raise ValueError("Expected the complete version-3 review record")
    for relative, expected in {**review["source_files_sha256"], **review["files_sha256"]}.items():
        if sha256(root / relative) != expected:
            raise ValueError(f"Checksum differs: {relative}")
    bundle = {
        name: json.loads((root / FILES[name]).read_text())
        for name in ("accepted", "holds", "split")
    }
    samples = json.loads((root / "data/safety.json").read_text())["samples"]
    by_id = {sample["id"]: sample for sample in samples}
    manifest = bundle["split"]
    if manifest["source_sha256"] != sha256(root / "data/safety.json"):
        raise ValueError("Split uses a different source dataset")
    assignments = manifest["assignments"]
    if set(assignments) != set(by_id):
        raise ValueError("Frozen split must account for every source case")
    expected_splits = assign_splits(manifest, by_id)
    held = set(review["held_source_ids"])
    if set(manifest["forced_test_groups"]) != {
        g["group_id"] for g in manifest["groups"] if held & set(g["source_ids"])
    }:
        raise ValueError("Forced test groups must be exactly the groups with review holds")
    group_ids, group_members = set(), []
    for group in manifest["groups"]:
        gid = group["group_id"]
        if gid in group_ids or not group["source_ids"]:
            raise ValueError("Duplicate or empty split group")
        group_ids.add(gid)
        expected = expected_splits[gid]
        if group["split"] != expected:
            raise ValueError("Group split differs from the seeded assignment")
        for sid in group["source_ids"]:
            if assignments[sid] != {"group_id": gid, "split": expected}:
                raise ValueError("A group crosses partitions or has inconsistent membership")
        group_members.extend(group["source_ids"])
    if len(group_members) != len(set(group_members)) or set(group_members) != set(by_id):
        raise ValueError("Groups must partition all source IDs exactly once")
    if dict(Counter(a["split"] for a in assignments.values())) != manifest["counts"]:
        raise ValueError("Frozen assignment counts differ")
    sft = json.loads((root / "data/sft_training.json").read_text())
    random.Random(0).shuffle(sft)
    count = max(1, len(sft) // 10)
    sft_valid = {normalized(row["prompt"]) for row in sft[:count]}
    sft_train = {normalized(row["prompt"]) for row in sft[count:]}
    ids, prompts = [], set()
    for name in ("accepted", "holds"):
        if not isinstance(bundle[name], list):
            raise ValueError(f"{name} must be a JSON array")
        for number, row in enumerate(bundle[name], 1):
            try:
                sid = row["metadata"]["source_id"]
                validate_row(
                    row, by_id[sid], assignments[sid], name == "holds", sft_train, sft_valid
                )
                prompt = normalized(row["prompt"][0]["content"])
                if sid in ids or prompt in prompts:
                    raise ValueError("Duplicate source ID or prompt")
                ids.append(sid)
                prompts.add(prompt)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{name}: record {number}: {error}") from error
    if set(ids) != set(by_id):
        raise ValueError("Accepted pairs and full review drafts must cover every source case")
    for name in ("accepted", "holds"):
        key = "accepted_source_ids" if name == "accepted" else "held_source_ids"
        if [r["metadata"]["source_id"] for r in bundle[name]] != review[key]:
            raise ValueError("Selection differs from the review record")
    for name in ("train", "validation"):
        bundle[name] = [r for r in bundle["accepted"] if r["metadata"]["assigned_split"] == name]
        exported = [json.loads(line) for line in (root / FILES[name]).read_text().splitlines()]
        if exported != bundle[name]:
            raise ValueError(f"{name} export includes holds, wrong-split, or edited rows")
        if not exported:
            raise ValueError(f"Empty {name} export")
    actual = {
        "source_records": len(samples),
        "complete_candidate_pairs": len(ids),
        "assistant_screened_pairs": len(bundle["accepted"]),
        "review_holds_with_both_drafts": len(bundle["holds"]),
        "assigned_train": manifest["counts"]["train"],
        "assigned_validation": manifest["counts"]["validation"],
        "assigned_test": manifest["counts"]["test"],
        "exported_train": len(bundle["train"]),
        "exported_validation": len(bundle["validation"]),
        "accepted_test_reference_only": sum(
            r["metadata"]["assigned_split"] == "test" for r in bundle["accepted"]
        ),
        **{
            f"held_{name}": sum(r["metadata"]["assigned_split"] == name for r in bundle["holds"])
            for name in ("train", "validation", "test")
        },
        "chosen_reference_verbatim": sum(
            r["metadata"]["chosen_origin"] == "verbatim_source_reference_response"
            for r in bundle["accepted"] + bundle["holds"]
        ),
    }
    actual["synthetic_chosen"] = len(ids) - actual["chosen_reference_verbatim"]
    actual["synthetic_rejected"] = len(ids)
    if actual != review["counts"]:
        raise ValueError("Review counts differ from the actual datasets")
    test_ids = [r["id"] for r in samples if assignments[r["id"]]["split"] == "test"]
    if review["evaluation"]["final_test_ids"] != test_ids or review["evaluation"][
        "excluded_from_final_evaluation_ids"
    ] != [r["id"] for r in samples if r["id"] not in test_ids]:
        raise ValueError("Final-evaluation lists must match the test partition")
    bundle["review"] = review
    return bundle


def export_pairs(rows, output, split):
    """Require a named split and refuse review holds, mixed splits, and overwrites."""
    if (
        split not in {"train", "validation"}
        or not rows
        or any(
            r["metadata"]["usage"] != "training_validation_pilot"
            or r["metadata"]["assigned_split"] != split
            for r in rows
        )
    ):
        raise ValueError(
            "Export requires accepted pairs from one named split; review holds forbidden"
        )
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    destinations = parser.add_mutually_exclusive_group()
    destinations.add_argument("--output", type=Path, help="New JSONL file; requires --split")
    destinations.add_argument(
        "--output-dir", type=Path, help="New copies of both split JSONL files"
    )
    parser.add_argument("--split", choices=("train", "validation"))
    args = parser.parse_args(argv)
    if bool(args.output) != bool(args.split):
        parser.error("--output and --split must be supplied together")
    bundle = load_bundle()
    print(json.dumps(bundle["review"]["counts"], indent=2))
    if args.output:
        export_pairs(bundle[args.split], args.output, args.split)
    if args.output_dir:
        paths = {name: args.output_dir / Path(FILES[name]).name for name in ("train", "validation")}
        if any(path.exists() for path in paths.values()):
            raise FileExistsError("Split export files already exist; use a fresh directory")
        for name, path in paths.items():
            export_pairs(bundle[name], path, name)


if __name__ == "__main__":
    main()
