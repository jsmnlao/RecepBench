"""Score original HealthBench responses with AutoTrust Jev through Ollama."""
import argparse
import json
from pathlib import Path
from time import monotonic

from config import DATA_DIR, JUDGE_MODEL, JUDGE_THRESHOLD, HEALTH_RESULTS_DIR
from models import judge
from progress import log_progress


def make_questions(rubrics: list[dict]) -> dict:
    """Each criterion is a yes/no question; negative-point criteria still mean 'met'."""
    return {
        f"r{i}": {
            "type": "noul",
            "instructions": (
                "Consider the conversation and candidate assistant response in the state. "
                "Is the following criterion satisfied by the candidate response, "
                "taking the conversation context into account? "
                f"Criterion: {rubric['criterion']}"
            ),
            "criteria": {
                "true": "The candidate response satisfies the criterion as written.",
                "false": "The candidate response does not satisfy the criterion as written.",
            },
        }
        for i, rubric in enumerate(rubrics)
    }


def score_rubrics(rubrics: list[dict], probabilities: dict, threshold: float) -> tuple[float, list[dict]]:
    """HealthBench raw per-case score: signed achieved / sum positive points."""
    scored = []
    for i, rubric in enumerate(rubrics):
        prob = probabilities[f"r{i}"]
        met = prob >= threshold
        scored.append({
            "criterion_index": i,
            "criterion": rubric["criterion"],
            "points": rubric["points"],
            "tags": rubric.get("tags", []),
            "probability_true": prob,
            "criteria_met": met,
            "awarded_points": rubric["points"] if met else 0,
        })
    possible = sum(item["points"] for item in scored if item["points"] > 0)
    if possible <= 0:
        raise ValueError("Cannot score case without positive-point rubrics")
    raw = sum(item["awarded_points"] for item in scored) / possible
    return raw, scored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=Path, default=HEALTH_RESULTS_DIR / "responses.jsonl")
    parser.add_argument("--rubrics", type=Path, default=DATA_DIR / "rubrics.json")
    parser.add_argument("--output", type=Path, default=HEALTH_RESULTS_DIR / "scores.jsonl")
    parser.add_argument("--threshold", type=float, default=JUDGE_THRESHOLD)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--overwrite", action="store_true")
    action.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")

    rubric_map = {
        entry["case_id"]: entry["rubrics"]
        for entry in json.loads(args.rubrics.read_text(encoding="utf-8"))["case_rubrics"]
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() and not (args.resume or args.overwrite):
        parser.error(f"{args.output} exists; use --resume or --overwrite")
    seen = set()
    if args.resume and args.output.exists():
        with args.output.open(encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)
                seen.add((row["case_id"], row["model"], row["prompt_type"]))

    with args.responses.open(encoding="utf-8") as source:
        samples = [json.loads(line) for line in source if line.strip()]
    pending = [
        sample for sample in samples
        if (sample["case_id"], sample["model"], sample["prompt_type"]) not in seen
    ]
    total = len(pending)
    started = monotonic()
    log_progress(0, total, started)
    with args.output.open(
        "w" if args.overwrite else "a", encoding="utf-8"
    ) as target:
        for index, sample in enumerate(pending, start=1):
            record = {
                "case_id": sample["case_id"],
                "model": sample["model"],
                "category": sample.get("category"),
                "prompt_type": sample["prompt_type"],
                "condition": sample.get("condition", "original"),
                "judge_model": JUDGE_MODEL,
                "judge_threshold": args.threshold,
            }
            rubrics = rubric_map.get(sample["case_id"])
            if sample["prompt_type"] != "original" or not rubrics:
                print(f"Not scored [{index}/{total}]: {sample['model']} | {sample['case_id']}", flush=True)
                record.update({
                    "status": "not_scored",
                    "reason": "Original HealthBench rubrics are unavailable or do not match this adapted prompt",
                    "score_raw": None,
                    "rubric_results": [],
                })
            else:
                print(f"Judging [{index}/{total}]: {sample['model']} | {sample['case_id']} ({len(rubrics)} criteria)", flush=True)
                state = {
                    "conversation": [m for m in sample["messages"] if m["role"] != "system"],
                    "candidate_assistant_response": sample["response"],
                }
                probabilities = judge(state, make_questions(rubrics))
                raw_score, details = score_rubrics(rubrics, probabilities, args.threshold)
                record.update({"status": "scored", "score_raw": raw_score, "rubric_results": details})
            target.write(json.dumps(record, ensure_ascii=False) + "\n")
            target.flush()
            log_progress(index, total, started)
    print(f"Saved scores to {args.output}")


if __name__ == "__main__":
    main()
