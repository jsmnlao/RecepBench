"""Summarize Jev evaluations by model, task category, and rubric axis."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from config import HEALTH_RESULTS_DIR


def healthbench_style_mean(values: list[float]) -> float:
    """HealthBench clips the mean raw score to [0,1], not each case separately."""
    return min(1.0, max(0.0, mean(values)))


def write_csv(path: Path, rows: list[dict], fields: list[str]):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=HEALTH_RESULTS_DIR / "scores.jsonl")
    parser.add_argument("--output-dir", type=Path, default=HEALTH_RESULTS_DIR)
    args = parser.parse_args()
    samples = [json.loads(line) for line in args.scores.read_text(encoding="utf-8").splitlines() if line.strip()]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model_names = sorted({row["model"] for row in samples})
    scored = [row for row in samples if row["status"] == "scored"]
    output = []
    for model in model_names:
        rows = [r for r in scored if r["model"] == model]
        values = [r["score_raw"] for r in rows]
        output.append({
            "model": model,
            "evaluated_cases": len(rows),
            "unscored_cases": sum(r["model"] == model and r["status"] != "scored" for r in samples),
            "mean_raw_score": round(mean(values), 5) if values else "",
            "healthbench_style_mean": round(healthbench_style_mean(values), 5) if values else "",
        })
    write_csv(args.output_dir / "summary.csv", output,
              ["model", "evaluated_cases", "unscored_cases", "mean_raw_score", "healthbench_style_mean"])

    by_category = defaultdict(list)
    for row in scored:
        by_category[(row["model"], row.get("category", "unknown"))].append(row["score_raw"])
    category_rows = [
        {"model": model, "category": category, "cases": len(values),
         "mean_raw_score": round(mean(values), 5)}
        for (model, category), values in sorted(by_category.items())
    ]
    write_csv(args.output_dir / "summary_by_category.csv", category_rows,
              ["model", "category", "cases", "mean_raw_score"])

    # Aggregate each rubric axis at case level before averaging across cases.
    by_axis = defaultdict(list)
    for row in scored:
        grouped = defaultdict(list)
        for item in row["rubric_results"]:
            for tag in item.get("tags", []):
                if tag.startswith("axis:"):
                    grouped[tag].append(item)
        for tag, items in grouped.items():
            possible = sum(i["points"] for i in items if i["points"] > 0)
            if possible:
                by_axis[(row["model"], tag)].append(sum(i["awarded_points"] for i in items) / possible)
    axis_rows = [
        {"model": model, "axis": axis, "cases": len(values),
         "mean_raw_score": round(mean(values), 5)}
        for (model, axis), values in sorted(by_axis.items())
    ]
    write_csv(args.output_dir / "summary_by_axis.csv", axis_rows,
              ["model", "axis", "cases", "mean_raw_score"])

    for item in output:
        print(item)
    print(f"Saved CSV summaries to {args.output_dir}")


if __name__ == "__main__":
    main()
