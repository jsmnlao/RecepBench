"""Configuration shared by local workers and cluster launchers."""

from __future__ import annotations

import dataclasses
import math
import os
from pathlib import Path
from typing import Any

import yaml


@dataclasses.dataclass
class ModelConfig:
    source: str | None = None
    kind: str = "full"
    revision: str | None = None
    base_source: str | None = None
    base_revision: str | None = None
    tokenizer_source: str | None = None
    tokenizer_revision: str | None = None


@dataclasses.dataclass
class DataConfig:
    train_file: str = ""
    validation_file: str | None = None
    validation_fraction: float = 0.1


@dataclasses.dataclass
class LoraConfig:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.0
    target_modules: str | list[str] = "all-linear"


@dataclasses.dataclass
class TrainingConfig:
    beta: float = 0.1
    learning_rate: float = 1e-5
    global_batch_size: int = 8
    max_length: int = 512
    num_train_epochs: float = 1.0
    max_steps: int = -1
    logging_steps: int = 10
    save_steps: int = 50
    seed: int = 42
    gradient_checkpointing: bool = True


@dataclasses.dataclass
class Experiment:
    model: ModelConfig
    data: DataConfig
    lora: LoraConfig
    training: TrainingConfig
    output_dir: str

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class RuntimeProfile:
    name: str
    device: str
    precision: str = "fp32"
    strategy: str = "single"
    per_device_batch_size: int = 1

    def accumulation(self, global_batch: int, world_size: int) -> int:
        divisor = self.per_device_batch_size * world_size
        if global_batch <= 0 or global_batch % divisor:
            raise ValueError(
                f"global_batch_size={global_batch} must be divisible by "
                f"per_device_batch_size × world_size = {divisor}"
            )
        return global_batch // divisor


PROFILES = {
    "mps": RuntimeProfile("mps", "mps"),
    "cuda-single": RuntimeProfile("cuda-single", "cuda", "bf16"),
    "cuda-ddp": RuntimeProfile("cuda-ddp", "cuda", "bf16", "ddp"),
    "cpu": RuntimeProfile("cpu", "cpu"),
    "cpu-ddp": RuntimeProfile("cpu-ddp", "cpu", "fp32", "ddp"),
}


def get_profile(
    name: str, precision: str | None = None, per_device_batch_size: int | None = None
) -> RuntimeProfile:
    if name not in PROFILES:
        raise ValueError(f"Unknown profile {name!r}; choose from {', '.join(PROFILES)}")
    profile = PROFILES[name]
    profile = dataclasses.replace(
        profile,
        precision=precision or profile.precision,
        per_device_batch_size=(
            per_device_batch_size
            if per_device_batch_size is not None
            else profile.per_device_batch_size
        ),
    )
    if profile.precision not in {"fp32", "bf16"}:
        raise ValueError("Supported precisions are fp32 and bf16")
    if profile.device != "cuda" and profile.precision != "fp32":
        raise ValueError("MPS and CPU profiles require fp32")
    if profile.per_device_batch_size < 1:
        raise ValueError("per_device_batch_size must be positive")
    return profile


def _local_path(value: str, directory: Path) -> str:
    path = Path(os.path.expandvars(value)).expanduser()
    return str((directory / path).resolve())


def model_location(value: str | None, directory: Path) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Model and tokenizer sources must be nonempty strings or null")
    expanded = os.path.expandvars(value)
    if expanded.startswith(("/", ".", "~")) or (directory / expanded).exists():
        return _local_path(expanded, directory)
    return expanded  # A Hugging Face repository identifier.


def _number(value: Any, name: str, integer: bool = False) -> int | float:
    try:
        if isinstance(value, bool):
            raise ValueError
        numeric = float(value)
        if not math.isfinite(numeric) or (integer and not numeric.is_integer()):
            raise ValueError
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a finite {'integer' if integer else 'number'}") from error
    return int(numeric) if integer else numeric


def load_experiment(path: str | Path, output_dir: str | None = None) -> Experiment:
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError("Experiment YAML must be a mapping")
    unknown = set(raw) - {"model", "data", "lora", "training", "output_dir"}
    if unknown:
        raise ValueError(f"Unknown experiment settings: {sorted(unknown)}")
    try:
        experiment = Experiment(
            model=ModelConfig(**raw.get("model", {})),
            data=DataConfig(**raw.get("data", {})),
            lora=LoraConfig(**raw.get("lora", {})),
            training=TrainingConfig(**raw.get("training", {})),
            output_dir=_local_path(raw.get("output_dir", "../artifacts/dpo"), path.parent),
        )
    except TypeError as error:
        raise ValueError(f"Invalid experiment setting: {error}") from error
    if output_dir is not None:
        experiment.output_dir = str(Path(output_dir).expanduser().resolve())
    if experiment.model.kind not in ("full", "adapter"):
        raise ValueError("model.kind must be full or adapter")
    for field in ("source", "base_source", "tokenizer_source"):
        setattr(
            experiment.model, field, model_location(getattr(experiment.model, field), path.parent)
        )
    if not experiment.data.train_file:
        raise ValueError("data.train_file is required")
    experiment.data.train_file = _local_path(experiment.data.train_file, path.parent)
    if experiment.data.validation_file:
        experiment.data.validation_file = _local_path(experiment.data.validation_file, path.parent)
    experiment.data.validation_fraction = _number(
        experiment.data.validation_fraction, "data.validation_fraction"
    )
    if not 0 < experiment.data.validation_fraction < 1:
        raise ValueError("data.validation_fraction must be between zero and one")
    train = experiment.training
    for field in ("beta", "learning_rate", "num_train_epochs"):
        setattr(train, field, _number(getattr(train, field), f"training.{field}"))
    for field in (
        "global_batch_size",
        "max_length",
        "max_steps",
        "logging_steps",
        "save_steps",
        "seed",
    ):
        setattr(train, field, _number(getattr(train, field), f"training.{field}", integer=True))
    if not isinstance(train.gradient_checkpointing, bool):
        raise ValueError("training.gradient_checkpointing must be a boolean")
    if train.beta <= 0 or train.learning_rate <= 0:
        raise ValueError("beta and learning_rate must be positive")
    for field in ("global_batch_size", "max_length", "logging_steps", "save_steps"):
        if getattr(train, field) < 1:
            raise ValueError(f"training.{field} must be positive")
    if train.max_steps != -1 and train.max_steps < 1:
        raise ValueError("training.max_steps must be -1 or positive")
    if train.num_train_epochs <= 0:
        raise ValueError("training.num_train_epochs must be positive")
    for field in ("r", "alpha"):
        setattr(
            experiment.lora,
            field,
            _number(getattr(experiment.lora, field), f"lora.{field}", integer=True),
        )
    experiment.lora.dropout = _number(experiment.lora.dropout, "lora.dropout")
    if experiment.lora.r < 1 or experiment.lora.alpha < 1:
        raise ValueError("LoRA r and alpha must be positive")
    if not 0 <= experiment.lora.dropout < 1:
        raise ValueError("LoRA dropout must be between zero (inclusive) and one")
    return experiment


def check_runtime(profile: RuntimeProfile) -> int:
    import torch

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if profile.strategy == "ddp" and world_size < 2:
        raise ValueError("DDP requires multiple workers; use dpo launch or torchrun")
    if profile.strategy == "single" and world_size != 1:
        raise ValueError("A single-device profile cannot run inside a distributed job")
    if profile.device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is not available; explicitly select another profile")
    if profile.device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is not available; use a CUDA-enabled PyTorch installation")
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if local_rank >= torch.cuda.device_count():
            raise ValueError("LOCAL_RANK exceeds the number of visible CUDA devices")
        torch.cuda.set_device(local_rank)
        if profile.precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise ValueError("This GPU does not support BF16; explicitly pass --precision fp32")
    expected = "bf16" if profile.precision == "bf16" else "no"
    actual = os.environ.get("ACCELERATE_MIXED_PRECISION")
    if actual is not None and actual != expected:
        raise ValueError(f"Launcher precision {actual!r} conflicts with profile {expected!r}")
    return world_size
