"""Build a frozen pilot candidate set from immutable, reviewed sampling caches.

No Ollama calls. Gap/chosen-score thresholds are fixed at 0.3/0.5; candidates must
be reviewed complete and have chosen/rejected word-length ratio <= 2. External
domain review remains separate from text-completion screening.
"""

import argparse
import hashlib
import json
import math
import shlex
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_health_prefs import (  # noqa: E402
    TARGET_MODELS,
    fingerprint,
    pair_samples,
    read_json,
    sample_seed,
    split_cases,
    write_json,
    write_jsonl,
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def completion_review(manifest, samples_by_fold, paths):
    """Reject stale, partial, duplicate, or edited reviews before writing outputs."""
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported completion review schema")
    expected = {}
    for fold, samples in samples_by_fold.items():
        if manifest["source_sha256"].get(f"fold{fold}") != sha256(paths[fold]):
            raise ValueError(f"Fold {fold}: cache differs from the completion review")
        for sample in samples:
            key = (fold, sample["case_id"], sample["model"], sample["seed"])
            if key in expected:
                raise ValueError(f"Duplicate cached sample: {key}")
            expected[key] = hashlib.sha256(sample["response"].encode()).hexdigest()
    reviewed = {}
    for entry in manifest["decisions"]:
        key = (entry["fold"], entry["case_id"], entry["model"], entry["seed"])
        if key in reviewed or key not in expected:
            raise ValueError(f"Duplicate or unknown review key: {key}")
        if expected[key] != entry["response_sha256"]:
            raise ValueError(f"Reviewed response changed: {key}")
        if entry["completion"] not in {"complete", "incomplete", "uncertain"}:
            raise ValueError(f"Invalid review decision: {key}")
        if not isinstance(entry.get("exclude_as_chosen", False), bool):
            raise ValueError(f"Chosen-side review restriction must be boolean: {key}")
        reviewed[key] = entry["completion"]
    if set(reviewed) != set(expected):
        raise ValueError("Every cached response requires an explicit completion decision")
    return reviewed


def check_cache(samples, metadata, cases, rubrics, split, fold):
    """Validate case boundaries, sample coverage, and cached score arithmetic."""
    active = split if fold == 0 else {"train": split["heldout"], "heldout": split["train"]}
    expected_ids = sorted(
        c["case_id"]
        for c in cases
        if c["case_id"] in active["train"] and c["front_desk_annotations"]["relevance"] == "direct"
    )
    if metadata["split"] != active or metadata["case_ids"] != expected_ids:
        raise ValueError(f"Fold {fold}: unexpected split or training cases")
    for key, value in {
        "fold": fold,
        "split_seed": 42,
        "models": list(TARGET_MODELS),
        "temperature": 0.8,
        "think": False,
        "num_predict": 1024,
        "num_ctx": 8192,
        "judge_model": "autotrust-jev:9b",
        "judge_threshold": 0.5,
    }.items():
        if metadata.get(key) != value:
            raise ValueError(f"Fold {fold}: unexpected source setting {key}")
    if metadata["source_sha256"] != fingerprint({"cases": cases, "rubrics": rubrics}):
        raise ValueError("Source cases/rubrics differ from cached source fingerprint")
    expected = {
        (cid, model, sample_seed(42, cid, model, i))
        for cid in expected_ids
        for model in TARGET_MODELS
        for i in range(8)
    }
    keys = [(s["case_id"], s["model"], s["seed"]) for s in samples]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError(f"Fold {fold}: missing, duplicate, or unexpected sample")
    for sample in samples:
        source = rubrics[sample["case_id"]]
        details = sample["rubric_results"]
        if len(source) != len(details):
            raise ValueError("Rubric coverage changed")
        awarded = 0
        for index, (criterion, cached) in enumerate(zip(source, details, strict=True)):
            probability = cached["probability_true"]
            met = probability >= 0.5
            points = criterion["points"] if met else 0
            if (
                not math.isfinite(probability)
                or not 0 <= probability <= 1
                or cached["criterion_index"] != index
                or cached["criterion"] != criterion["criterion"]
                or cached["points"] != criterion["points"]
                or cached["tags"] != criterion.get("tags", [])
                or cached["criteria_met"] != met
                or cached["awarded_points"] != points
            ):
                raise ValueError("Cached rubric decision does not match its source")
            awarded += points
        score = awarded / sum(c["points"] for c in source if c["points"] > 0)
        if not math.isclose(score, sample["score_raw"], abs_tol=1e-12):
            raise ValueError("Cached score does not match rubric decisions")
    return active


def curate(args):
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("Curated output is frozen/nonempty; use a new output directory")
    split_path = ROOT / "data/dpo_health_split.json"
    cases_path, rubric_path = ROOT / "data/health.json", ROOT / "data/rubrics.json"
    cases = [c for c in read_json(cases_path)["cases"] if c["case_id"].startswith("HB-")]
    case_map = {c["case_id"]: c for c in cases}
    rubrics = {r["case_id"]: r["rubrics"] for r in read_json(rubric_path)["case_rubrics"]}
    split, manifest = read_json(split_path), read_json(args.review)
    if split != split_cases(cases, 42):
        raise ValueError("Saved split differs from the deterministic seed-42 split")
    paths = {fold: args.inputs / f"fold{fold}/dpo_health_samples.jsonl" for fold in (0, 1)}
    samples = {fold: read_jsonl(path) for fold, path in paths.items()}
    decisions = completion_review(manifest, samples, paths)
    source_hashes = {
        "review": sha256(args.review),
        "split": sha256(split_path),
        "health": sha256(cases_path),
        "rubrics": sha256(rubric_path),
        "curator_code": sha256(Path(__file__)),
        "builder_code": sha256(Path(pair_samples.__code__.co_filename)),
    }
    datasets, reports, jobs, selected_review, variants = {}, [], [], [], []
    for fold in (0, 1):
        metadata_path = args.inputs / f"fold{fold}/dpo_health_samples.meta.json"
        metadata = read_json(metadata_path)
        active = check_cache(samples[fold], metadata, cases, rubrics, split, fold)
        source_hashes[f"fold{fold}_cache"] = sha256(paths[fold])
        source_hashes[f"fold{fold}_metadata"] = sha256(metadata_path)
        lookup = {
            (cid, model, seed): status
            for (f, cid, model, seed), status in decisions.items()
            if f == fold
        }
        chosen_holds = {
            (entry["case_id"], entry["model"], entry["seed"])
            for entry in manifest["decisions"]
            if entry["fold"] == fold and entry.get("exclude_as_chosen", False)
        }
        for model in TARGET_MODELS:
            subset = [s for s in samples[fold] if s["model"] == model]
            pairs, dropped = pair_samples(
                subset,
                case_map,
                set(active["train"]),
                set(active["heldout"]),
                max_length_ratio=2.0,
                completion_decisions=lookup,
                chosen_exclusions=chosen_holds,
            )
            slug = model.replace(":", "-")
            old_path = args.inputs / f"fold{fold}/dpo_health_{slug}.jsonl"
            originals = read_jsonl(old_path)
            baseline, _ = pair_samples(
                subset, case_map, set(active["train"]), set(active["heldout"])
            )
            if originals != baseline:
                raise ValueError(f"Original preferences do not replay: fold {fold} / {model}")
            source_hashes[f"fold{fold}_{slug}_original_pairs"] = sha256(old_path)
            original_cases = {p["case_id"] for p in originals}
            selected_cases = {p["case_id"] for p in pairs}
            for pair in pairs:
                pair["curation_version"] = 2
                pair["completion_screened"] = True
                pair["domain_review"] = "pending; text completion is not clinical/role approval"
                for side in ("chosen", "rejected"):
                    sample = next(
                        s
                        for s in subset
                        if s["case_id"] == pair["case_id"] and s["seed"] == pair[f"{side}_seed"]
                    )
                    selected_review.append(
                        {
                            "fold": fold,
                            "model": model,
                            "case_id": pair["case_id"],
                            "side": side,
                            "seed": sample["seed"],
                            "score_raw": sample["score_raw"],
                            "words": len(sample["response"].split()),
                            "ending_excerpt": sample["response"][-180:],
                        }
                    )
            datasets[f"fold{fold}/dpo_health_{slug}.jsonl"] = pairs
            reports.append(
                {
                    "fold": fold,
                    "model": model,
                    "source_samples": len(subset),
                    "completion_counts": dict(
                        Counter(lookup[s["case_id"], model, s["seed"]] for s in subset)
                    ),
                    "original_pairs": len(originals),
                    "curated_pairs": len(pairs),
                    "distinct_cases": len(selected_cases),
                    "mean_chosen_score": mean(p["chosen_score"] for p in pairs) if pairs else None,
                    "mean_rejected_score": mean(p["rejected_score"] for p in pairs)
                    if pairs
                    else None,
                    "mean_length_ratio": mean(p["length_ratio_words"] for p in pairs)
                    if pairs
                    else None,
                    "max_length_ratio": max((p["length_ratio_words"] for p in pairs), default=None),
                    "filter_counts": dict(dropped),
                }
            )
            for cid in sorted(original_cases - selected_cases):
                target = f"artifacts/dpo-health-rerun-v2/fold{fold}/{slug}"
                command = [
                    ".venv/bin/python",
                    "-u",
                    "scripts/build_health_prefs.py",
                    "--fold",
                    str(fold),
                    "--models",
                    model,
                    "--case-ids",
                    cid,
                    "--n-samples",
                    "8",
                    "--num-predict",
                    "2048",
                    "--max-length-ratio",
                    "2",
                    "--output-dir",
                    target,
                ]
                jobs.append(
                    {
                        "fold": fold,
                        "model": model,
                        "case_id": cid,
                        "reason": (
                            "No complete, length-balanced pair meets the original score thresholds"
                        ),
                        "samples": 8,
                        "num_predict": 2048,
                        "command": command,
                        "output_dir": target,
                    }
                )
            extra, _ = pair_samples(
                subset,
                case_map,
                set(active["train"]),
                set(active["heldout"]),
                pairs_per_prompt=2,
                max_length_ratio=2.0,
                completion_decisions=lookup,
                chosen_exclusions=chosen_holds,
            )
            variants.append(
                {
                    "fold": fold,
                    "model": model,
                    "pairs_per_prompt": 2,
                    "pairs": len(extra),
                    "distinct_cases": len({p["case_id"] for p in extra}),
                    "status": "exploratory only; not exported as primary data",
                }
            )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, pairs in datasets.items():
        path = args.output_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(path, pairs)
    write_json(
        args.output_dir / "summary.json",
        {
            "status": "frozen pilot candidates; domain review pending",
            "policy": {
                "min_gap": 0.3,
                "min_chosen": 0.5,
                "max_length_ratio": 2.0,
                "pairs_per_prompt": 1,
                "complete_review_required": True,
                "selection": "largest qualifying score gap; samples not reused within a group",
            },
            "datasets": reports,
            "two_pairs_per_prompt_exploratory": variants,
            "total_pairs": sum(len(p) for p in datasets.values()),
            "distinct_cases": len({p["case_id"] for pairs in datasets.values() for p in pairs}),
        },
    )
    write_json(args.output_dir / "selected_response_review.json", selected_review)
    write_json(args.output_dir / "rerun_jobs.json", jobs)
    script = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        'cd "$(dirname "$0")/../.."',
        "# Use the same three models on a higher-memory machine. No DPO training.",
        "# Optional: bash data/dpo_health_curated_v2/rerun_commands.sh --resume",
    ]
    for job in jobs:
        script += [
            f"mkdir -p {shlex.quote(job['output_dir'])}",
            shlex.join(job["command"])
            + ' "$@" 2>&1 | tee -a '
            + shlex.quote(job["output_dir"] + "/run.log"),
        ]
    (args.output_dir / "rerun_commands.sh").write_text("\n".join(script) + "\n")
    output_hashes = {
        str(p.relative_to(args.output_dir)): sha256(p)
        for p in sorted(args.output_dir.rglob("*"))
        if p.is_file()
    }
    write_json(
        args.output_dir / "FREEZE.json",
        {
            "version": 2,
            "purpose": "pilot preference candidates, not a completed alignment study",
            "source_hashes": source_hashes,
            "files_sha256": output_hashes,
            "generation_metadata_for_legacy_cache": (
                "unavailable; explicit text-completion screening used"
            ),
            "domain_approval": (
                "not granted; clinical, factual, and receptionist-role review remains separate"
            ),
        },
    )
    print(
        json.dumps(
            {
                "pairs": sum(len(p) for p in datasets.values()),
                "rerun_jobs": len(jobs),
                "datasets": reports,
            },
            indent=2,
        )
    )
    return reports, jobs


def verify_freeze(folder):
    manifest = read_json(folder / "FREEZE.json")
    for name, expected in manifest["files_sha256"].items():
        path = folder / name
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Frozen output changed or missing: {name}")
    print(f"Verified {len(manifest['files_sha256'])} frozen output files")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs", type=Path, default=ROOT / "dpo-health-results/artifacts/dpo-health-handoff"
    )
    parser.add_argument(
        "--review", type=Path, default=ROOT / "data/dpo_health_completion_review_v2.json"
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/dpo_health_curated_v2")
    parser.add_argument("--verify", action="store_true", help="Verify frozen output checksums only")
    return parser.parse_args(argv)


def main(argv=None):
    try:
        args = parse_args(argv)
        if args.verify:
            verify_freeze(args.output_dir)
        else:
            curate(args)
    except (KeyError, ValueError, OSError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
