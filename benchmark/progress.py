"""Plain-text progress logs for generation and evaluation."""
from time import monotonic


def log_progress(completed: int, total: int, started: float):
    elapsed = monotonic() - started
    percent = 100 * completed / total if total else 100
    remaining = f"{elapsed / completed * (total - completed):.0f}s" if completed else "unknown"
    print(
        f"Progress: {completed}/{total} ({percent:.1f}%) | "
        f"Elapsed: {elapsed:.0f}s | ETA: {remaining}",
        flush=True,
    )
