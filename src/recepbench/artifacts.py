"""Run manifests and immutable source identities."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import tempfile
from importlib.metadata import version
from pathlib import Path
from typing import Any


def write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_json(path: str | Path) -> Any:
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def directory_fingerprint(path: str | Path) -> str:
    digest = hashlib.sha256()
    path = Path(path)
    for file in sorted(p for p in path.rglob("*") if p.is_file() and ".cache" not in p.parts):
        digest.update(str(file.relative_to(path)).encode())
        with file.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _snapshot(source: str, revision: str | None, tokenizer_only: bool = False) -> Path:
    from huggingface_hub import snapshot_download

    patterns = ["*.json", "tokenizer*", "*.model", "merges.txt", "vocab.*", "*.jinja", "*.tiktoken"]
    if not tokenizer_only:
        patterns.extend(["*.safetensors", "pytorch_model*.bin", "adapter_model.bin"])
    return Path(snapshot_download(repo_id=source, revision=revision, allow_patterns=patterns))


def materialize(
    source: str, revision: str | None = None, tokenizer_only: bool = False
) -> dict[str, Any]:
    path = Path(source).expanduser()
    if path.is_dir():
        return {
            "kind": "local",
            "source": str(path.resolve()),
            "sha256": directory_fingerprint(path),
        }
    if path.is_absolute() or source.startswith((".", "~")):
        raise ValueError(f"Local model directory does not exist: {source}")
    snapshot = _snapshot(source, revision, tokenizer_only)
    return {
        "kind": "hub",
        "source": source,
        "revision": snapshot.name,
        "tokenizer_only": tokenizer_only,
    }


def source_path(identity: dict[str, Any]) -> str:
    if identity["kind"] == "local":
        path = identity["source"]
        if directory_fingerprint(path) != identity["sha256"]:
            raise ValueError(f"Local model source has changed: {path}")
        return path
    return str(
        _snapshot(identity["source"], identity["revision"], identity.get("tokenizer_only", False))
    )


def environment_info() -> dict[str, Any]:
    import torch

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            name: version(name)
            for name in (
                "recepbench",
                "torch",
                "transformers",
                "trl",
                "peft",
                "datasets",
                "accelerate",
            )
        },
        "cuda": torch.version.cuda,
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    }
