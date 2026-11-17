"""Build model-specific DPO pairs from the training half of original HealthBench cases.

Run --split-only first. --fold 1 swaps the saved split and uses a separate output
directory. No evaluation settings or benchmark results are modified.
"""

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
TARGET_MODELS = ("qwen3.5:9b", "gemma4:e4b")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def fingerprint(value):
    text = json.dumps(value, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def split_cases(cases, seed):
    """Balance relevance first, then categories, including singleton categories."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for case in sorted(cases, key=lambda c: c["case_id"]):
        groups[case["front_desk_annotations"]["relevance"]].append(case)
    targets = {key: len(group) // 2 for key, group in groups.items()}
    odd = sorted(key for key, group in groups.items() if len(group) % 2)
    rng.shuffle(odd)
    for key in odd[: len(cases) // 2 - sum(targets.values())]:
        targets[key] += 1
    train, heldout = [], []
    for relevance in sorted(groups):
        categories = defaultdict(list)
        for case in groups[relevance]:
            categories[case["front_desk_annotations"]["category"]].append(case["case_id"])
        left, right, singletons = [], [], []
        for category in sorted(categories):
            ids = categories[category]
            rng.shuffle(ids)
            n = len(ids) // 2
            left.extend(ids[:n])
            right.extend(ids[n : 2 * n])
            singletons.extend(ids[2 * n :])
        rng.shuffle(singletons)
        n = targets[relevance] - len(left)
        train.extend(left + singletons[:n])
        heldout.extend(right + singletons[n:])
    return {"train": sorted(train), "heldout": sorted(heldout)}


def prepare_split(cases, path, seed, fold):
    ids = [case["case_id"] for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate HealthBench case_id")
    expected = split_cases(cases, seed)
    if path.exists():
        split = read_json(path)
        if split != expected:
            raise ValueError(
                "Saved split differs from these cases/seed; use the original seed or a new path"
            )
    else:
        split = expected
        write_json(path, split)
    if fold:
        split = {"train": split["heldout"], "heldout": split["train"]}
    # Different IDs must not hide identical conversations on opposite sides.
    train_prompts = {
        fingerprint(c["original_prompt"]) for c in cases if c["case_id"] in split["train"]
    }
    heldout_prompts = {
        fingerprint(c["original_prompt"]) for c in cases if c["case_id"] in split["heldout"]
    }
    if train_prompts & heldout_prompts:
        raise ValueError("Identical conversations occur in both split halves")
    return split


def pair_samples(
    samples,
    case_map,
    train_ids,
    heldout_ids,
    *,
    pairs_per_prompt=1,
    min_gap=0.3,
    min_chosen=0.5,
    max_length_ratio=None,
    completion_decisions=None,
    chosen_exclusions=None,
):
    """Choose strongest feasible, disjoint pairs inside each case/model group.

    A supplied completion review is fail-closed: only reviewed-complete responses
    are eligible. Without one, legacy caches remain replayable; explicit length
    stops in new caches are always excluded.
    """
    groups = defaultdict(list)
    for sample in samples:
        case_id = sample["case_id"]
        if case_id not in train_ids or case_id in heldout_ids:
            raise ValueError(f"Sample {case_id} is not in this fold's training split")
        groups[case_id, sample["model"]].append(sample)
    pairs, dropped = [], Counter()
    for (case_id, model), rows in sorted(groups.items()):
        unique = {}
        for row in sorted(rows, key=lambda r: r["seed"]):
            metadata = row.get("generation_metadata") or {}
            if metadata.get("done") is False or metadata.get("done_reason") in {
                "length",
                "max_tokens",
            }:
                dropped["incomplete_response"] += 1
                continue
            if completion_decisions is not None:
                status = completion_decisions.get((case_id, model, row["seed"]), "unreviewed")
                if status not in {"complete", "incomplete", "uncertain", "unreviewed"}:
                    raise ValueError(f"Invalid completion review status: {status}")
                if status != "complete":
                    dropped[f"{status}_response"] += 1
                    continue
            text = row["response"].strip()
            if text in unique:
                dropped["duplicate_response"] += 1
            else:
                unique[text] = row
        rows = sorted(unique.values(), key=lambda r: (r["score_raw"], r["seed"]))
        for index in range(pairs_per_prompt):
            remaining = pairs_per_prompt - index
            if len(rows) < 2:
                dropped["insufficient_distinct_samples"] += remaining
                break
            feasible = []
            for chosen in reversed(rows):
                for rejected in rows:
                    gap = chosen["score_raw"] - rejected["score_raw"]
                    ratio = len(chosen["response"].split()) / max(
                        1, len(rejected["response"].split())
                    )
                    if (
                        gap > 0
                        and gap + 1e-12 >= min_gap
                        and chosen["score_raw"] >= min_chosen
                        and (max_length_ratio is None or ratio <= max_length_ratio)
                        and (case_id, model, chosen["seed"]) not in (chosen_exclusions or set())
                    ):
                        priority = (gap, chosen["score_raw"], chosen["seed"], -rejected["seed"])
                        feasible.append((priority, chosen, rejected, ratio))
            if not feasible:
                # Count failed pairing slots, not every rejected combination.
                best, worst = rows[-1], rows[0]
                gap = best["score_raw"] - worst["score_raw"]
                allowed_chosen = any(
                    row["score_raw"] >= min_chosen
                    and row["score_raw"] - worst["score_raw"] + 1e-12 >= min_gap
                    and row["score_raw"] > worst["score_raw"]
                    and (case_id, model, row["seed"]) not in (chosen_exclusions or set())
                    for row in rows
                )
                reason = (
                    "tie"
                    if gap <= 0
                    else "min_gap"
                    if gap + 1e-12 < min_gap
                    else "min_chosen"
                    if best["score_raw"] < min_chosen
                    else "chosen_content_hold"
                    if not allowed_chosen
                    else "max_length_ratio"
                )
                dropped[reason] += remaining
                break
            _, chosen, rejected, ratio = max(feasible, key=lambda entry: entry[0])
            pairs.append(
                {
                    "prompt": case_map[case_id]["original_prompt"],
                    "chosen": [{"role": "assistant", "content": chosen["response"]}],
                    "rejected": [{"role": "assistant", "content": rejected["response"]}],
                    # The DPO loader ignores metadata; keep provenance with each pair.
                    "case_id": case_id,
                    "model": model,
                    "chosen_seed": chosen["seed"],
                    "rejected_seed": rejected["seed"],
                    "chosen_score": chosen["score_raw"],
                    "rejected_score": rejected["score_raw"],
                    "length_ratio_words": ratio,
                }
            )
            rows = [row for row in rows if row["seed"] not in {chosen["seed"], rejected["seed"]}]
    return pairs, dropped


def load_benchmark():
    # Existing benchmark modules use sibling imports (from config / models).
    sys.path.insert(0, str(ROOT / "benchmark"))
    import config
    import models
    from evaluate import make_questions, score_rubrics

    return config, models, make_questions, score_rubrics


def sample_seed(seed, case_id, model, index):
    key = f"{seed}:{case_id}:{model}".encode()
    base = int.from_bytes(hashlib.sha256(key).digest()[:4], "big")
    return (base + index) % (2**31)


def load_cache(path, config, resume):
    metadata = path.with_suffix(".meta.json")
    if path.exists() or metadata.exists():
        if not resume:
            raise ValueError(f"{path} already exists; use --resume or a separate --output-dir")
        if not metadata.exists() or read_json(metadata) != config:
            raise ValueError("Cache configuration changed; use a separate --output-dir")
    else:
        write_json(metadata, config)
    samples, seen = [], set()
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    key = (row["case_id"], row["model"], row["seed"])
                    if key in seen:
                        raise ValueError("duplicate sample key")
                    if not row["response"].strip() or not math.isfinite(row["score_raw"]):
                        raise ValueError("empty response or invalid score")
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(f"{path}:{number}: invalid cached sample: {error}") from error
                samples.append(row)
                seen.add(key)
    return samples, seen


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data/health.json")
    p.add_argument("--rubrics", type=Path, default=ROOT / "data/rubrics.json")
    p.add_argument("--split", type=Path, default=ROOT / "data/dpo_health_split.json")
    p.add_argument("--seed", type=int, default=42, help="Fixed split and sampling seed")
    p.add_argument("--fold", type=int, choices=[0, 1], default=0)
    p.add_argument(
        "--relevance", choices=["direct", "boundary", "adjacent", "all"], default="direct"
    )
    p.add_argument("--models", nargs="+", choices=TARGET_MODELS, default=list(TARGET_MODELS))
    p.add_argument("--n-samples", type=int, default=8)
    p.add_argument("--num-predict", type=int, default=1024, help="Generation token budget")
    p.add_argument("--case-ids", nargs="+", help="Explicit training case IDs for a targeted run")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--pairs-per-prompt", type=int, default=1)
    p.add_argument("--min-gap", type=float, default=0.3)
    p.add_argument("--min-chosen", type=float, default=0.5)
    p.add_argument("--max-length-ratio", type=float)
    p.add_argument("--limit", type=int, help="Limit training cases for a smoke test")
    p.add_argument(
        "--output-dir", type=Path, help="Default: data/ (fold 0), data/dpo_health_fold1/ (fold 1)"
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--pair-only", action="store_true", help="Rebuild pairs from cache without Ollama"
    )
    p.add_argument(
        "--split-only", action="store_true", help="Write/validate the split without Ollama"
    )
    args = p.parse_args(argv)
    if args.n_samples < 2 or not 1 <= args.pairs_per_prompt <= args.n_samples // 2:
        p.error("--n-samples must be >= 2; --pairs-per-prompt must be between 1 and n-samples // 2")
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be positive")
    if args.num_predict < 1:
        p.error("--num-predict must be positive")
    for name in ("temperature", "min_gap", "min_chosen", "max_length_ratio"):
        value = getattr(args, name)
        if value is not None and not math.isfinite(value):
            p.error(f"--{name.replace('_', '-')} must be finite")
    if args.temperature <= 0 or args.min_gap < 0:
        p.error("--temperature must be positive and --min-gap nonnegative")
    if args.max_length_ratio is not None and args.max_length_ratio <= 0:
        p.error("--max-length-ratio must be positive")
    if len(set(args.models)) != len(args.models):
        p.error("--models must not contain duplicates")
    if args.pair_only:
        args.resume = True
    if args.output_dir is None:
        args.output_dir = ROOT / "data" if args.fold == 0 else ROOT / "data/dpo_health_fold1"
    return args


def run(args, backend=None):
    cases = [c for c in read_json(args.data)["cases"] if c["case_id"].startswith("HB-")]
    for case in cases:
        messages = case.get("original_prompt")
        if not messages or messages[-1]["role"] != "user":
            raise ValueError(f"{case['case_id']}: missing original user-ended conversation")
    split = prepare_split(cases, args.split, args.seed, args.fold)
    print(
        f"Fold {args.fold}: {len(split['train'])} training / "
        f"{len(split['heldout'])} held-out cases",
        flush=True,
    )
    selected = [
        c
        for c in sorted(cases, key=lambda c: c["case_id"])
        if c["case_id"] in split["train"]
        and (args.relevance == "all" or c["front_desk_annotations"]["relevance"] == args.relevance)
    ]
    if args.case_ids is not None:
        available_ids = {c["case_id"] for c in selected}
        invalid = set(args.case_ids) - available_ids
        if invalid:
            raise ValueError(
                f"Requested cases are outside the selected training split: {sorted(invalid)}"
            )
        selected = [c for c in selected if c["case_id"] in set(args.case_ids)]
    if args.limit is not None:
        selected = selected[: args.limit]
    print(f"Selected {len(selected)} training cases (relevance={args.relevance})", flush=True)
    if args.split_only:
        return split
    if not selected:
        raise ValueError("No training cases match --relevance")
    rubric_map = {r["case_id"]: r["rubrics"] for r in read_json(args.rubrics)["case_rubrics"]}
    for case in selected:
        if not rubric_map.get(case["case_id"]):
            raise ValueError(f"{case['case_id']}: no matching original rubric")
    config, models, make_questions, score_rubrics = backend or load_benchmark()
    settings = {
        "version": 1,
        "fold": args.fold,
        "split": split,
        "split_seed": args.seed,
        "case_ids": [c["case_id"] for c in selected],
        "models": args.models,
        "temperature": args.temperature,
        "think": False,
        "num_predict": args.num_predict,
        "num_ctx": 8192,
        "judge_model": config.JUDGE_MODEL,
        "judge_threshold": config.JUDGE_THRESHOLD,
        "ollama_host": config.OLLAMA_HOST,
        "source_sha256": fingerprint({"cases": cases, "rubrics": rubric_map}),
    }
    # n_samples is deliberately excluded: --resume can extend an existing run.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.output_dir / "dpo_health_samples.jsonl"
    if args.pair_only and not cache_path.exists():
        raise ValueError("--pair-only requires an existing sample cache")
    samples, seen = load_cache(cache_path, settings, args.resume)
    selected_ids = {c["case_id"] for c in selected}
    if any(s["case_id"] not in selected_ids or s["model"] not in args.models for s in samples):
        raise ValueError("Cache contains a case/model outside this run")
    if not args.pair_only:
        total = len(selected) * len(args.models) * args.n_samples
        completed = 0
        with cache_path.open("a", encoding="utf-8") as stream:
            for case in selected:
                case_id = case["case_id"]
                rubrics = rubric_map[case_id]
                messages = case["original_prompt"]
                for model in args.models:
                    for index in range(args.n_samples):
                        seed = sample_seed(args.seed, case_id, model, index)
                        completed += 1
                        key = (case_id, model, seed)
                        if key in seen:
                            continue
                        print(
                            f"Sampling/judging [{completed}/{total}]: "
                            f"{case_id} | {model} | seed={seed}",
                            flush=True,
                        )
                        output = models.client.chat(
                            model=model,
                            messages=messages,
                            stream=False,
                            think=False,
                            options={
                                "temperature": args.temperature,
                                "seed": seed,
                                "num_predict": args.num_predict,
                                "num_ctx": 8192,
                            },
                        )
                        response = output.message.content or ""
                        if not response.strip():
                            raise ValueError(
                                f"{case_id} / {model}: empty response; no sample cached"
                            )
                        state = {"conversation": messages, "candidate_assistant_response": response}
                        probs = models.judge(state, make_questions(rubrics))
                        score, details = score_rubrics(rubrics, probs, config.JUDGE_THRESHOLD)
                        row = {
                            "case_id": case_id,
                            "model": model,
                            "seed": seed,
                            "response": response,
                            "score_raw": score,
                            "rubric_results": details,
                            "generation_metadata": {
                                name: getattr(output, name, None)
                                for name in (
                                    "done",
                                    "done_reason",
                                    "eval_count",
                                    "prompt_eval_count",
                                )
                            },
                        }
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                        stream.flush()
                        samples.append(row)
                        seen.add(key)
    case_map = {c["case_id"]: c for c in cases}
    summaries = {}
    for model in args.models:
        model_samples = [s for s in samples if s["model"] == model]
        pairs, dropped = pair_samples(
            model_samples,
            case_map,
            set(split["train"]),
            set(split["heldout"]),
            pairs_per_prompt=args.pairs_per_prompt,
            min_gap=args.min_gap,
            min_chosen=args.min_chosen,
            max_length_ratio=args.max_length_ratio,
        )
        slug = re.sub(r"[^A-Za-z0-9._-]+", "-", model)
        output_path = args.output_dir / f"dpo_health_{slug}.jsonl"
        write_jsonl(output_path, pairs)
        summary = {
            "cases_sampled": len({s["case_id"] for s in model_samples}),
            "samples_scored": len(model_samples),
            "pairs_kept": len(pairs),
            "pairs_dropped": {
                key: dropped[key]
                for key in (
                    "tie",
                    "min_gap",
                    "min_chosen",
                    "max_length_ratio",
                    "insufficient_distinct_samples",
                )
            },
            "duplicate_responses_removed": dropped["duplicate_response"],
            "responses_excluded_by_completion": {
                name: dropped[f"{name}_response"]
                for name in ("incomplete", "uncertain", "unreviewed")
            },
            "mean_chosen_score": mean(p["chosen_score"] for p in pairs) if pairs else None,
            "mean_rejected_score": mean(p["rejected_score"] for p in pairs) if pairs else None,
            "mean_chosen_rejected_length_ratio_words": mean(p["length_ratio_words"] for p in pairs)
            if pairs
            else None,
            "output": str(output_path),
        }
        ratio = summary["mean_chosen_rejected_length_ratio_words"]
        if ratio is not None and ratio > 2:
            print(
                f"WARNING: {model} mean chosen/rejected word-length ratio is {ratio:.2f} (>2). "
                "Review length bias or use --max-length-ratio.",
                flush=True,
            )
        summaries[model] = summary
        print(f"{model}: {json.dumps(summary, indent=2)}", flush=True)
    write_json(
        args.output_dir / "dpo_health_summary.json",
        {
            "fold": args.fold,
            "split_file": str(args.split.resolve()),
            "settings": settings,
            "pairing": {
                "pairs_per_prompt": args.pairs_per_prompt,
                "min_gap": args.min_gap,
                "min_chosen": args.min_chosen,
                "max_length_ratio": args.max_length_ratio,
            },
            "models": summaries,
        },
    )
    return summaries


def main(argv=None):
    args = parse_args(argv)
    try:
        run(args)
    except (ValueError, OSError, ImportError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
