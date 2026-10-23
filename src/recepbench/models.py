"""Hugging Face and LoRA inputs, independent of the SFT implementation."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, PeftConfig, PeftModel, get_peft_model
from peft.utils import get_peft_model_state_dict
from transformers import AutoModelForCausalLM, AutoTokenizer

from .artifacts import materialize, source_path
from .config import Experiment, RuntimeProfile, model_location


def resolve_sources(experiment: Experiment) -> dict[str, Any]:
    model = experiment.model
    if not model.source:
        raise ValueError("model.source is required for training; supply an HF model or checkpoint")
    policy = materialize(model.source, model.revision)
    if model.kind == "adapter":
        adapter_path = source_path(policy)
        adapter_config = PeftConfig.from_pretrained(adapter_path)
        if adapter_config.peft_type != "LORA":
            raise ValueError("The adapter input must be a LoRA adapter")
        base = model.base_source or model_location(
            adapter_config.base_model_name_or_path, Path(adapter_path)
        )
        if not base:
            raise ValueError("An adapter requires model.base_source or base_model_name_or_path")
        base_identity = materialize(base, model.base_revision or adapter_config.revision)
    else:
        base_identity = policy
    if model.tokenizer_source:
        tokenizer = materialize(
            model.tokenizer_source, model.tokenizer_revision, tokenizer_only=True
        )
    elif (
        model.kind == "adapter" and (Path(source_path(policy)) / "tokenizer_config.json").is_file()
    ):
        tokenizer = policy
    else:
        tokenizer = base_identity
    return {"base": base_identity, "input_policy": policy, "tokenizer": tokenizer}


def load_tokenizer(identity: dict[str, Any]) -> Any:
    tokenizer = AutoTokenizer.from_pretrained(source_path(identity), trust_remote_code=False)
    if not tokenizer.chat_template:
        raise ValueError("Tokenizer has no chat_template; provide model.tokenizer_source from SFT")
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise ValueError("Tokenizer requires a pad token or an EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def load_policy(
    sources: dict[str, Any],
    experiment: Experiment,
    profile: RuntimeProfile,
    adapter_path: str | Path | None = None,
) -> PeftModel:
    dtype = torch.bfloat16 if profile.precision == "bf16" else torch.float32
    base = AutoModelForCausalLM.from_pretrained(
        source_path(sources["base"]),
        dtype=dtype,
        attn_implementation="eager",
        trust_remote_code=False,
    )
    if adapter_path is not None or experiment.model.kind == "adapter":
        location = str(adapter_path) if adapter_path else source_path(sources["input_policy"])
        return PeftModel.from_pretrained(base, location, is_trainable=True)
    lora = experiment.lora
    return get_peft_model(
        base,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=lora.r,
            lora_alpha=lora.alpha,
            lora_dropout=lora.dropout,
            target_modules=lora.target_modules,
        ),
    )


def restore_reference(model: PeftModel, path: str | Path) -> None:
    # TRL initially clones the incoming policy. On resume/warm start, restore the original
    # reference instead of accidentally using the already optimized policy as the baseline.
    if "ref" not in model.peft_config:
        raise RuntimeError("TRL did not create the required frozen reference adapter")
    model.load_adapter(str(path), adapter_name="ref", is_trainable=False, torch_device="cpu")
    model.set_adapter("default")
    for name, parameter in model.named_parameters():
        if ".ref." in name:
            parameter.requires_grad_(False)


def adapter_fingerprint(model: PeftModel, name: str) -> str:
    digest = hashlib.sha256()
    for key, tensor in sorted(get_peft_model_state_dict(model, adapter_name=name).items()):
        digest.update(key.encode())
        digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()
