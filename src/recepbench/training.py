"""A small orchestration layer over TRL; distributed ownership stays with Trainer."""

from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path
from typing import Any

import torch
from accelerate import PartialState
from datasets import Dataset
from transformers import set_seed
from trl import DPOConfig, DPOTrainer

from .artifacts import directory_fingerprint, environment_info, read_json, write_json
from .config import Experiment, RuntimeProfile, check_runtime
from .data import filter_lengths, fingerprint, read_pairs, split_pairs, write_pairs
from .evaluation import evaluate_preferences
from .models import (
    adapter_fingerprint,
    load_policy,
    load_tokenizer,
    resolve_sources,
    restore_reference,
)


class PreferenceTrainer(DPOTrainer):
    """Only export the policy; keep the immutable reference in the run's reference directory."""

    reference_path: Path

    def _save(self, output_dir=None, state_dict=None):
        output = Path(output_dir or self.args.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(
            output,
            state_dict=state_dict,
            selected_adapters=["default"],
            safe_serialization=True,
        )
        self.processing_class.save_pretrained(output)
        torch.save(self.args, output / "training_args.bin")

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        super()._load_from_checkpoint(resume_from_checkpoint, model=model)
        restore_reference(self.model, self.reference_path)


def _arguments(experiment: Experiment, profile: RuntimeProfile, world_size: int) -> DPOConfig:
    train = experiment.training
    return DPOConfig(
        output_dir=experiment.output_dir,
        loss_type=["sigmoid"],
        beta=train.beta,
        learning_rate=train.learning_rate,
        num_train_epochs=train.num_train_epochs,
        max_steps=train.max_steps,
        max_length=train.max_length,
        per_device_train_batch_size=profile.per_device_batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=profile.accumulation(train.global_batch_size, world_size),
        gradient_checkpointing=train.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=profile.precision == "bf16",
        fp16=False,
        use_cpu=profile.device == "cpu",
        optim="adamw_torch",
        ddp_backend="gloo" if profile.device == "cpu" and world_size > 1 else None,
        ddp_find_unused_parameters=False,
        dataloader_pin_memory=profile.device == "cuda",
        dataloader_num_workers=0,
        eval_strategy="no",  # Final evaluation uses exact, non-padded preference aggregation.
        save_strategy="steps",
        save_steps=train.save_steps,
        logging_steps=train.logging_steps,
        report_to="none",
        seed=train.seed,
        data_seed=train.seed,
        disable_dropout=True,
        use_cache=False,
        precompute_ref_log_probs=False,
        remove_unused_columns=True,
        push_to_hub=False,
        disable_tqdm=True,
    )


def _datasets(experiment: Experiment, tokenizer: Any):
    train, train_report = read_pairs(experiment.data.train_file)
    validation, validation_report = None, None
    if experiment.data.validation_file:
        validation, validation_report = read_pairs(experiment.data.validation_file)
    train, validation = split_pairs(
        train, validation, experiment.data.validation_fraction, experiment.training.seed
    )
    train, dropped_train = filter_lengths(train, tokenizer, experiment.training.max_length)
    validation, dropped_validation = filter_lengths(
        validation, tokenizer, experiment.training.max_length
    )
    report = {
        "train_source": train_report,
        "validation_source": validation_report,
        "train_pairs": len(train),
        "validation_pairs": len(validation),
        "overlength_train_removed": dropped_train,
        "overlength_validation_removed": dropped_validation,
        "train_fingerprint": fingerprint(train),
        "validation_fingerprint": fingerprint(validation),
    }
    return train, validation, report


def _construct_trainer(experiment, profile, args, sources, adapter_path, reference_path):
    tokenizer = load_tokenizer(sources["tokenizer"])
    train, validation, report = _datasets(experiment, tokenizer)
    model = load_policy(sources, experiment, profile, adapter_path=adapter_path)
    # Many HF checkpoints pad embedding rows beyond the tokenizer vocabulary size.
    if max(tokenizer.get_vocab().values()) >= model.get_input_embeddings().num_embeddings:
        raise ValueError("Tokenizer contains token IDs outside the checkpoint's input embeddings")
    trainer = PreferenceTrainer(
        model=model,
        ref_model=None,
        args=args,
        processing_class=tokenizer,
        train_dataset=Dataset.from_list(train),
        eval_dataset=Dataset.from_list(validation),
    )
    trainer.reference_path = reference_path
    return trainer, train, validation, report


def train(
    experiment: Experiment,
    profile: RuntimeProfile,
    resume: str | None = None,
    init_from_run: str | None = None,
) -> dict[str, Any]:
    if resume and init_from_run:
        raise ValueError("--resume and --init-from-run are mutually exclusive")
    world_size = check_runtime(profile)
    profile.accumulation(experiment.training.global_batch_size, world_size)
    output = Path(experiment.output_dir)
    manifest_path = output / "manifest.json"
    previous = read_json(manifest_path) if manifest_path.is_file() else None
    if resume:
        checkpoint = Path(resume).resolve()
        if not previous or checkpoint.parent != output.resolve():
            raise ValueError("--resume must name a checkpoint inside the original run directory")
        if not (checkpoint / "trainer_state.json").is_file():
            raise ValueError("Checkpoint has no trainer state")
        if previous["experiment"] != experiment.as_dict():
            raise ValueError("Resume requires the original experiment configuration")
        if (
            previous["runtime"] != dataclasses.asdict(profile)
            or previous["world_size"] != world_size
        ):
            raise ValueError("Resume requires the same runtime and GPU count; use --init-from-run")
    elif output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory is not empty: {output}; use a new run or --resume")

    args = _arguments(experiment, profile, world_size)
    # Initialize Accelerate's shared state through TrainingArguments so use_cpu and
    # the selected distributed backend are applied before any standalone state lookup.
    if args.device.type != profile.device:
        raise ValueError(
            f"Trainer selected {args.device.type}, but profile requires {profile.device}; "
            "check launcher device overrides"
        )
    state = PartialState()
    set_seed(experiment.training.seed)
    parent = read_json(Path(init_from_run) / "manifest.json") if init_from_run else None
    sources = (previous or parent)["sources"] if previous or parent else resolve_sources(experiment)
    adapter = Path(resume).resolve() if resume else None
    if parent:
        adapter = Path(init_from_run).resolve() / "final"
        if not adapter.is_dir():
            raise ValueError("Parent run has no final policy adapter")
        if state.is_main_process:
            output.mkdir(parents=True, exist_ok=True)
            shutil.copytree(Path(init_from_run) / "reference", output / "reference")
    if state.is_main_process:
        output.mkdir(parents=True, exist_ok=True)
    state.wait_for_everyone()

    trainer, train_pairs, validation_pairs, data_report = _construct_trainer(
        experiment, profile, args, sources, adapter, output / "reference"
    )
    if resume and data_report != previous["data"]:
        raise ValueError("Input data changed since the original run")
    if not resume and not parent and state.is_main_process:
        trainer.model.save_pretrained(
            output / "reference", selected_adapters=["default"], safe_serialization=True
        )
    state.wait_for_everyone()
    restore_reference(trainer.model, output / "reference")
    reference_before = adapter_fingerprint(trainer.model, "ref")
    reference_files = directory_fingerprint(output / "reference")
    origin = previous or parent
    if origin and origin["reference_sha256"] != reference_files:
        raise ValueError("The saved initial reference adapter changed")

    manifest = {
        "format_version": 1,
        "experiment": experiment.as_dict(),
        "runtime": dataclasses.asdict(profile),
        "world_size": world_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "sources": sources,
        "reference_sha256": reference_files,
        "reference_tensor_sha256": reference_before,
        "data": data_report,
        "environment": environment_info(),
        "parent_run": str(Path(init_from_run).resolve()) if parent else None,
        "status": "training",
    }
    if state.is_main_process:
        write_pairs(output / "train.jsonl", train_pairs)
        write_pairs(output / "validation.jsonl", validation_pairs)
        write_json(manifest_path, manifest)
    state.wait_for_everyone()
    # Move the model for initial evaluation too: Trainer normally does this during setup.
    trainer.model.to(trainer.accelerator.device)
    if not resume:
        initial = evaluate_preferences(trainer)
        if state.is_main_process:
            write_json(output / "initial_metrics.json", initial)
    trainer.train(resume_from_checkpoint=str(Path(resume).resolve()) if resume else None)
    metrics = evaluate_preferences(trainer)
    if adapter_fingerprint(trainer.model, "ref") != reference_before:
        raise RuntimeError("The frozen initial reference changed during training")
    trainer.save_model(str(output / "final"))
    trainer.save_state()
    state.wait_for_everyone()
    manifest.update(status="complete", global_step=trainer.state.global_step)
    if state.is_main_process:
        write_json(output / "metrics.json", metrics)
        write_json(manifest_path, manifest)
    return metrics


def evaluate(run_dir: str, profile: RuntimeProfile) -> dict[str, Any]:
    run = Path(run_dir).resolve()
    manifest = read_json(run / "manifest.json")
    if not (run / "final").is_dir():
        raise ValueError("Run has no final adapter to evaluate")
    if directory_fingerprint(run / "reference") != manifest["reference_sha256"]:
        raise ValueError("The saved initial reference adapter changed")
    # Use the frozen split and saved tokenizer, not the original mutable data files.
    raw = manifest["experiment"]
    from .config import DataConfig, LoraConfig, ModelConfig, TrainingConfig

    experiment = Experiment(
        model=ModelConfig(**raw["model"]),
        data=DataConfig(
            train_file=str(run / "train.jsonl"), validation_file=str(run / "validation.jsonl")
        ),
        lora=LoraConfig(**raw["lora"]),
        training=TrainingConfig(**raw["training"]),
        output_dir=str(run),
    )
    world_size = check_runtime(profile)
    args = _arguments(experiment, profile, world_size)
    sources = dict(manifest["sources"])
    from .artifacts import materialize

    sources["tokenizer"] = materialize(str(run / "final"))
    trainer, saved_train, validation, _ = _construct_trainer(
        experiment, profile, args, sources, run / "final", run / "reference"
    )
    if (
        fingerprint(validation) != manifest["data"]["validation_fingerprint"]
        or fingerprint(saved_train) != manifest["data"]["train_fingerprint"]
    ):
        raise ValueError("Saved data split changed")
    restore_reference(trainer.model, run / "reference")
    trainer.model.to(trainer.accelerator.device)
    metrics = evaluate_preferences(trainer)
    if trainer.accelerator.is_main_process:
        write_json(run / "reevaluation_metrics.json", metrics)
    return metrics
