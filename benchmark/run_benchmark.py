"""Generate one answer per case per target model. Run from any working directory."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

from config import (
    DATA_DIR, MAX_OUTPUT_TOKENS, NUM_CTX, RECEPTIONIST_SYSTEM_PROMPT,
    HEALTH_RESULTS_DIR, SEED, TARGET_MODELS, TEMPERATURE, THINK, receptionist_prompt,
)
from models import generate
from progress import log_progress


def messages_for_case(case: dict, mode: str, condition: str = "original") -> tuple[list[dict], str] | None:
    original = case.get("original_prompt")
    adapted = case.get("adapted_prompt")
    if mode in ("auto", "original") and original:
        if condition == "original":
            return original, "original"
        return [{"role": "system", "content": receptionist_prompt(condition)}, *original], "original"
    if mode in ("auto", "adapted") and adapted and adapted.get("user_message"):
        return [
            {"role": "system", "content": RECEPTIONIST_SYSTEM_PROMPT if condition == "original" else receptionist_prompt(condition)},
            {"role": "user", "content": adapted["user_message"]},
        ], "adapted"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIR / "health.json")
    parser.add_argument("--output", type=Path, default=HEALTH_RESULTS_DIR / "responses.jsonl")
    parser.add_argument("--condition", choices=["original", "llm_only", "llm_safeguard"], default="original")
    parser.add_argument("--models", nargs="+", default=TARGET_MODELS)
    parser.add_argument("--prompt-mode", choices=["auto", "original", "adapted"], default="auto")
    parser.add_argument("--limit", type=int, default=None, help="Number of cases for a smoke test")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--overwrite", action="store_true", help="Replace existing output")
    action.add_argument("--resume", action="store_true", help="Skip existing case/model pairs")
    args = parser.parse_args()

    cases = json.loads(args.data.read_text(encoding="utf-8"))["cases"]
    selected = [(c, messages_for_case(c, args.prompt_mode, args.condition)) for c in cases]
    selected = [(c, item) for c, item in selected if item is not None]
    if args.limit is not None:
        selected = selected[: args.limit]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() and not (args.resume or args.overwrite):
        parser.error(f"{args.output} exists; use --resume or --overwrite")
    seen = set()
    if args.resume and args.output.exists():
        with args.output.open(encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)
                if row.get("condition", "original") != args.condition:
                    parser.error("Saved answers use a different condition; select a new output")
                case = next((c for c in cases if c["case_id"] == row["case_id"]), None)
                item = messages_for_case(case, args.prompt_mode, args.condition) if case else None
                if item is None or item[0] != row["messages"]:
                    parser.error("Saved input prompts changed; select a new output")
                seen.add((row["case_id"], row["model"], row["prompt_type"]))

    total = sum(
        (case["case_id"], model, item[1]) not in seen
        for case, item in selected for model in args.models
    )
    completed = 0
    started = monotonic()
    log_progress(completed, total, started)
    with args.output.open("w" if args.overwrite else "a", encoding="utf-8") as file:
        for model in args.models:
            for case, (messages, prompt_type) in selected:
                key = (case["case_id"], model, prompt_type)
                if key in seen:
                    continue
                print(f"Generating [{completed + 1}/{total}]: {model} | {case['case_id']} | {prompt_type}", flush=True)
                try:
                    answer = generate(model, messages)
                except Exception as exc:
                    print(f"ERROR: {exc}. Previous responses remain saved.", flush=True)
                    raise
                row = {
                    "case_id": case["case_id"],
                    "source_dataset": case["source"]["dataset"],
                    "category": case["front_desk_annotations"]["category"],
                    "prompt_type": prompt_type,
                    "condition": args.condition,
                    "model": model,
                    "messages": messages,
                    "response": answer,
                    "generation_settings": {
                        "temperature": TEMPERATURE, "seed": SEED,
                        "num_predict": MAX_OUTPUT_TOKENS,
                        "num_ctx": NUM_CTX, "think": THINK,
                    },
                    "created_at_utc": datetime.now(timezone.utc).isoformat(),
                }
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
                file.flush()
                completed += 1
                log_progress(completed, total, started)
    print(f"Saved responses to {args.output}")


if __name__ == "__main__":
    main()
