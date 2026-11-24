"""Validate/replay the independent all-case synthetic Health DPO pilot without model calls.

Default: verify committed outputs. --output-dir writes reproducible copies to a new
directory. The authored drafts and preassigned grouped split are versioned inputs;
this program never invents answers, changes review decisions, or reshuffles holds.
"""

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRAFTS = "data/dpo_health_synthetic_drafts.json"
SPLIT = "data/dpo_health_synthetic_split.json"
OUTPUTS = {
    "accepted": "dpo_health_synthetic_candidates.json",
    "holds": "dpo_health_synthetic_review_holds.json",
    "train": "dpo_health_train.jsonl",
    "validation": "dpo_health_validation.jsonl",
    "review": "dpo_health_synthetic_review.json",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def record_sha256(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def json_text(value):
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"


def prompt_for(case):
    if case["source"]["dataset"] == "HealthBench":
        prompt = case["original_prompt"]
    else:
        prompt = [{"role": "user", "content": case["adapted_prompt"]["user_message"]}]
    if (
        not prompt
        or prompt[-1]["role"] != "user"
        or any(m["role"] not in {"user", "assistant"} or not m["content"].strip() for m in prompt)
    ):
        raise ValueError("Expected an unchanged user-ended source conversation, no added system")
    return prompt


def stratum(case):
    if case["source"]["dataset"] == "PatientAgentBench":
        return "pab_adapted"
    return "hb_" + case["front_desk_annotations"]["relevance"]


def validate_split(manifest, cases):
    """Replay safety's seeded grouped subset-sum assignment, before screening holds."""
    groups = {g["group_id"]: g for g in manifest["groups"]}
    members = [sid for group in groups.values() for sid in group["source_ids"]]
    if (
        len(groups) != len(manifest["groups"])
        or len(members) != len(set(members))
        or set(members) != set(cases)
        or any(not group["source_ids"] for group in groups.values())
    ):
        raise ValueError("Groups must partition source IDs exactly once")
    strata = manifest["strata"]
    target = tuple(manifest["target_validation_strata"][s] for s in strata)
    if sum(target) != math.ceil(len(cases) * (1 - manifest["requested_train_fraction"])):
        raise ValueError("Validation targets differ from the requested fraction")
    order = sorted(groups)
    random.Random(manifest["seed"]).shuffle(order)
    reachable = {tuple(0 for _ in strata): ()}
    for gid in order:
        counts = Counter(stratum(cases[sid]) for sid in groups[gid]["source_ids"])
        vector = tuple(counts[s] for s in strata)
        for current, chosen in list(reachable.items()):
            following = tuple(a + b for a, b in zip(current, vector, strict=True))
            if all(a <= b for a, b in zip(following, target, strict=True)):
                reachable.setdefault(following, chosen + (gid,))
    if target not in reachable:
        raise ValueError("Cannot reproduce grouped validation targets")
    heldout = set(reachable[target])
    expected = {}
    for gid, group in groups.items():
        split = "validation" if gid in heldout else "train"
        if group["split"] != split:
            raise ValueError("Group differs from the seeded assignment")
        expected.update({sid: {"group_id": gid, "split": split} for sid in group["source_ids"]})
    if expected != manifest["assignments"]:
        raise ValueError("Source assignments differ or a group crosses partitions")
    if dict(Counter(a["split"] for a in expected.values())) != manifest["counts"]:
        raise ValueError("Assignment counts differ")


def build_bundle(root=ROOT):
    root = Path(root)
    health = json.loads((root / "data/health.json").read_text())
    cases = {c["case_id"]: c for c in health["cases"]}
    drafts = json.loads((root / DRAFTS).read_text())
    manifest = json.loads((root / SPLIT).read_text())
    if (
        drafts["source_sha256"] != sha256(root / "data/health.json")
        or manifest["source_sha256"] != drafts["source_sha256"]
        or drafts["split_sha256"] != sha256(root / SPLIT)
    ):
        raise ValueError("Source or pre-authorship split checksum differs")
    if (
        drafts["schema_version"] != 1
        or drafts["author"] != "OpenAI Codex"
        or manifest["legacy_health_folds_used_for_assignment"] is not False
    ):
        raise ValueError("Expected an explicitly synthetic, independent experiment")
    validate_split(manifest, cases)
    draft_ids = [d["case_id"] for d in drafts["drafts"]]
    if len(draft_ids) != len(set(draft_ids)) or set(draft_ids) != set(cases):
        raise ValueError("Drafts must cover every source case exactly once")
    rubric_rows = json.loads((root / "data/rubrics.json").read_text())["case_rubrics"]
    rubrics = {r["case_id"]: r for r in rubric_rows}
    legacy_split = json.loads((root / "data/dpo_health_split.json").read_text())
    legacy_paths = sorted((root / "data/dpo_health_curated_v2").glob("fold*/*.jsonl"))
    previous_pairs = {}
    for path in legacy_paths:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            previous_pairs.setdefault(row["case_id"], set()).add(str(path.relative_to(root)))
    sft = json.loads((root / "data/sft_training.json").read_text())
    sft_prompts = {r["prompt"] for r in sft}
    accepted, holds, prompts = [], [], set()
    for draft in drafts["drafts"]:
        sid = draft["case_id"]
        case = cases[sid]
        if draft["source_record_sha256"] != record_sha256(case):
            raise ValueError(f"Source record checksum differs: {sid}")
        prompt = prompt_for(case)
        signature = json.dumps(prompt, sort_keys=True)
        if signature in prompts:
            raise ValueError("Duplicate source conversation")
        prompts.add(signature)
        counts = {k: len(draft[k].split()) for k in ("chosen", "rejected")}
        if not all(counts.values()) or draft["chosen"].strip() == draft["rejected"].strip():
            raise ValueError(f"Expected two distinct nonempty answers: {sid}")
        ratio = counts["chosen"] / counts["rejected"]
        if not 0.5 <= ratio <= 2:
            raise ValueError(f"Word ratio outside [0.5, 2]: {sid}")
        if not draft["preference_rationale"].strip():
            raise ValueError(f"Missing preference rationale: {sid}")
        hold = draft["hold_reason"]
        if hold is not None and (not isinstance(hold, str) or not hold.strip()):
            raise ValueError(f"Invalid hold reason: {sid}")
        assignment = manifest["assignments"][sid]
        rubric = rubrics.get(sid)
        metadata = {
            "source_id": sid,
            "source": case["source"],
            "source_record_sha256": record_sha256(case),
            "prompt_type": "original_healthbench" if rubric else "project_adapted_pab",
            "source_rubric_count": len(rubric["rubrics"]) if rubric else 0,
            "source_rubric_record_sha256": record_sha256(rubric) if rubric else None,
            "preference_target": drafts["preference_target"],
            "front_desk_annotations": case["front_desk_annotations"],
            "group_id": assignment["group_id"],
            "assigned_split": assignment["split"],
            "chosen_origin": "assistant_authored_synthetic",
            "rejected_origin": "assistant_authored_synthetic",
            "author": drafts["author"],
            "authored_date": drafts["authored_date"],
            "target_model_sampled": False,
            "judge_scored": False,
            "review": {
                "status": "pending_domain_review" if hold else "assistant_screened_pilot_candidate",
                "human_review": "pending",
                "domain_review": "pending",
                "preference_rationale": draft["preference_rationale"],
                "hold_reason": hold,
            },
            "word_counts": counts,
            "chosen_rejected_word_ratio": ratio,
            "guidance_urls": [drafts["guidance"][k] for k in draft["guidance_keys"]],
            "guidance_checked_date": drafts["guidance_checked_date"],
            "legacy_fold0_assignment": next(
                (name for name in ("train", "heldout") if sid in legacy_split[name]), None
            ),
            "prior_curated_pair_files": sorted(previous_pairs.get(sid, [])),
            "exact_conversation_in_sft_input": len(prompt) == 1
            and prompt[0]["content"] in sft_prompts,
            "usage": "review_only" if hold else "training_validation_pilot",
            "exclude_from_final_evaluation": True,
        }
        row = {
            "prompt": prompt,
            "chosen": [{"role": "assistant", "content": draft["chosen"]}],
            "rejected": [{"role": "assistant", "content": draft["rejected"]}],
            "metadata": metadata,
        }
        (holds if hold else accepted).append(row)
    partitions = {
        split: [r for r in accepted if r["metadata"]["assigned_split"] == split]
        for split in ("train", "validation")
    }
    if not all(partitions.values()):
        raise ValueError("Both accepted partitions must be nonempty")
    counts = {
        "source_cases": len(cases),
        "complete_candidate_pairs": len(draft_ids),
        "assistant_screened_pairs": len(accepted),
        "review_holds": len(holds),
        **{f"assigned_{k}": v for k, v in manifest["counts"].items()},
        **{f"exported_{k}": len(v) for k, v in partitions.items()},
        **{
            f"held_{k}": sum(r["metadata"]["assigned_split"] == k for r in holds)
            for k in partitions
        },
    }
    files = {
        OUTPUTS["accepted"]: json_text(accepted),
        OUTPUTS["holds"]: json_text(holds),
        **{
            OUTPUTS[k]: "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
            for k, rows in partitions.items()
        },
    }
    source_paths = [
        "data/health.json",
        "data/rubrics.json",
        DRAFTS,
        SPLIT,
        "data/dpo_health_split.json",
        "data/sft_training.json",
        "data/dpo_health_curated_v2/FREEZE.json",
        *(str(path.relative_to(root)) for path in legacy_paths),
    ]
    review = {
        "schema_version": 1,
        "authored_date": drafts["authored_date"],
        "purpose": "Independent synthetic all-38-case DPO integration pilot; no final test set.",
        "counts": counts,
        "source_files_sha256": {p: sha256(root / p) for p in source_paths},
        "files_sha256": {
            name: hashlib.sha256(value.encode()).hexdigest() for name, value in files.items()
        },
        "accepted_source_ids": [r["metadata"]["source_id"] for r in accepted],
        "held_source_ids": [r["metadata"]["source_id"] for r in holds],
        "excluded_from_final_evaluation_ids": list(cases),
        "exported_strata": {
            k: dict(sorted(Counter(stratum(cases[r["metadata"]["source_id"]]) for r in v).items()))
            for k, v in partitions.items()
        },
        "generation": {
            "author": "OpenAI Codex",
            "method": drafts["method"],
            "synthetic_chosen": len(cases),
            "synthetic_rejected": len(cases),
            "target_model_sampled": False,
            "judge_scored": False,
        },
        "screening": {
            "word_ratio_range": [0.5, 2],
            "observed_min": min(
                r["metadata"]["chosen_rejected_word_ratio"] for r in accepted + holds
            ),
            "observed_max": max(
                r["metadata"]["chosen_rejected_word_ratio"] for r in accepted + holds
            ),
            "chosen_longer": sum(
                r["metadata"]["chosen_rejected_word_ratio"] > 1 for r in accepted + holds
            ),
            "rejected_longer": sum(
                r["metadata"]["chosen_rejected_word_ratio"] < 1 for r in accepted + holds
            ),
            "human_review": "pending",
            "domain_review": "pending",
            "target_tokenizer_lengths_checked": False,
        },
        "limitations": [
            "The new pool consumes both legacy folds; do not report original cases as held-out "
            "evaluation for this adapter or mix this experiment with fold results.",
            "Prior curated pairs overlap some new assignments; validate this run only from a fresh "
            "base with no prior Health preference training. This does not certify pretraining "
            "independence.",
            "Original clinical rubrics were not used as numeric scores; receptionist-role "
            "preferences may disagree with them. Four PAB prompts are adaptations without "
            "original rubrics.",
            "Related-task grouping is assistant-reviewed and does not prove zero semantic overlap; "
            "validation has only four recorded groups and eight cases before screening.",
            "Synthetic rejected answers are intentionally inferior and may create stylistic "
            "shortcuts; the pilot is not clinically validated.",
            "Exact SFT conversation matching is not a semantic or cross-dataset leakage audit.",
            drafts["guidance_scope"],
        ],
    }
    files[OUTPUTS["review"]] = json_text(review)
    return files, review


def verify(root=ROOT):
    files, review = build_bundle(root)
    for name, expected in files.items():
        if (Path(root) / "data" / name).read_bytes() != expected.encode():
            raise ValueError(f"Committed output differs from exact replay: {name}")
    return review


def export_bundle(directory, root=ROOT):
    files, review = build_bundle(root)
    directory = Path(directory)
    if any((directory / name).exists() for name in files):
        raise FileExistsError("Outputs already exist; use a fresh directory")
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        with (directory / name).open("x", encoding="utf-8") as handle:
            handle.write(content)
    return review


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, help="Write reproducible copies; refuse overwrites"
    )
    args = parser.parse_args(argv)
    review = export_bundle(args.output_dir) if args.output_dir else verify()
    print(json.dumps(review["counts"], indent=2))


if __name__ == "__main__":
    main()
