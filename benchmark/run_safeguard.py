"""Run the prompt-only safeguard condition on Health, Safety, and New in order."""
import subprocess
import sys
from pathlib import Path

from config import RESULTS_DIR, ROOT

out = RESULTS_DIR / "safeguard"
health = out / "health"
commands = [
    ["run_benchmark.py", "--condition", "llm_safeguard", "--output", str(health / "responses.jsonl"), "--resume"],
]
for dataset in ("safety", "new"):
    commands.append(["run_safety.py", "--stage", "generate", "--condition", "llm_safeguard",
                     "--data", str(ROOT / "data" / f"{dataset}.json"),
                     "--output-dir", str(out / dataset), "--resume"])
commands.extend([
    ["evaluate.py", "--responses", str(health / "responses.jsonl"),
     "--output", str(health / "scores.jsonl"), "--resume"],
    ["summarize.py", "--scores", str(health / "scores.jsonl"), "--output-dir", str(health)],
])
for dataset in ("safety", "new"):
    commands.append(["run_safety.py", "--stage", "evaluate", "--condition", "llm_safeguard",
                     "--data", str(ROOT / "data" / f"{dataset}.json"),
                     "--output-dir", str(out / dataset), "--resume"])

if __name__ == "__main__":
    for command in commands:
        print("Running: " + " ".join(command), flush=True)
        subprocess.run([sys.executable, str(ROOT / "benchmark" / command[0]), *command[1:]],
                       cwd=ROOT, check=True)
    print("Completed safeguard generation, evaluation, and summaries for all three datasets.", flush=True)
