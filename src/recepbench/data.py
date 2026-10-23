"""Model-independent validation and leakage-safe preference splitting."""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

Pair = dict[str, list[dict[str, str]]]


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def fingerprint(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def prompt_id(pair: Pair) -> str:
    return fingerprint(pair["prompt"])


def validate_pair(raw: Any) -> Pair:
    if not isinstance(raw, dict):
        raise ValueError("Each row must be a JSON object")
    pair = {}
    for key in ("prompt", "chosen", "rejected"):
        messages = raw.get(key)
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"{key} must be a nonempty message list")
        clean = []
        for message in messages:
            if not isinstance(message, dict):
                raise ValueError(f"{key} messages must be objects")
            role, content = message.get("role"), message.get("content")
            if role not in {"system", "user", "assistant"}:
                raise ValueError(f"{key} has an unsupported role: {role!r}")
            if not isinstance(content, str) or not content.strip():
                raise ValueError(f"{key} content must be nonempty text")
            clean.append({"role": role, "content": content})
        pair[key] = clean
    if pair["prompt"][-1]["role"] != "user":
        raise ValueError("prompt must end with a user message")
    for key in ("chosen", "rejected"):
        if len(pair[key]) != 1 or pair[key][0]["role"] != "assistant":
            raise ValueError(f"{key} must contain one assistant completion")
    if pair["chosen"] == pair["rejected"]:
        raise ValueError("chosen and rejected must differ")
    return pair


def read_pairs(path: str | Path) -> tuple[list[Pair], dict[str, Any]]:
    path = Path(path)
    pairs, seen, preferences = [], set(), set()
    rows, duplicates = 0, 0
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            rows += 1
            try:
                pair = validate_pair(json.loads(line))
                signature = fingerprint(pair)
                ordered = (prompt_id(pair), canonical(pair["chosen"]), canonical(pair["rejected"]))
                if (ordered[0], ordered[2], ordered[1]) in preferences:
                    raise ValueError("Preference contradicts an earlier row")
                if signature in seen:
                    duplicates += 1
                    continue
                preferences.add(ordered)
                seen.add(signature)
                pairs.append(pair)
            except (ValueError, TypeError) as error:
                raise ValueError(f"{path}:{number}: {error}") from error
    if not pairs:
        raise ValueError(f"{path}: no preference pairs found")
    return pairs, {
        "path": str(path.resolve()),
        "input_rows": rows,
        "unique_pairs": len(pairs),
        "duplicate_rows_removed": duplicates,
        "unique_prompts": len({prompt_id(pair) for pair in pairs}),
        "fingerprint": fingerprint(pairs),
    }


def split_pairs(
    train: list[Pair], validation: list[Pair] | None, fraction: float, seed: int
) -> tuple[list[Pair], list[Pair]]:
    if validation is not None:
        overlap = {prompt_id(pair) for pair in train} & {prompt_id(pair) for pair in validation}
        if overlap:
            raise ValueError(f"Train and validation share {len(overlap)} prompts")
        return train, validation
    groups = sorted({prompt_id(pair) for pair in train})
    if len(groups) < 2:
        raise ValueError("Automatic splitting requires at least two unique prompts")
    random.Random(seed).shuffle(groups)
    count = min(len(groups) - 1, max(1, math.ceil(len(groups) * fraction)))
    held_out = set(groups[:count])
    return (
        [pair for pair in train if prompt_id(pair) not in held_out],
        [pair for pair in train if prompt_id(pair) in held_out],
    )


def write_pairs(path: str | Path, pairs: list[Pair]) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        for pair in pairs:
            handle.write(canonical(pair) + "\n")


def filter_lengths(pairs: list[Pair], tokenizer: Any, max_length: int) -> tuple[list[Pair], int]:
    # Preserve complete preference comparisons rather than silently truncating their difference.
    kept = []
    for pair in pairs:
        tokenized = [
            tokenizer.apply_chat_template(pair["prompt"] + pair[key], tokenize=True)
            for key in ("chosen", "rejected")
        ]
        if tokenized[0] == tokenized[1]:
            raise ValueError("chosen and rejected become identical after tokenization")
        if max(map(len, tokenized)) <= max_length:
            kept.append(pair)
    if not kept:
        raise ValueError(
            f"No pairs remain at max_length={max_length}; inspect the data or raise it"
        )
    return kept, len(pairs) - len(kept)
