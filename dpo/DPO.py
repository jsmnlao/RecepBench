"""LoRA DPO with TRL. Run from the repository root; see README.md for examples."""

import argparse
import hashlib
import json
import math
import os
import random
from pathlib import Path

import torch
from datasets import Dataset
from peft import PeftConfig, PeftModel
from peft.utils import get_peft_model_state_dict, load_peft_weights
from transformers import AutoModelForCausalLM, AutoTokenizer

# Hugging Face TRL supplies the official DPO training configuration and trainer.
from trl import DPOConfig, DPOTrainer


def weights_digest(weights):
    """Compare adapter tensors across disk/CPU/GPU without retaining extra model copies."""
    digest = hashlib.sha256()
    for name, tensor in sorted(weights.items()):
        # PEFT may upcast stored adapter weights; compare their FP32 values consistently.
        tensor = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
        digest.update(name.encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def prompt_key(pair):
    # Canonical JSON groups identical prompts even when dictionary key order differs.
    return json.dumps(pair["prompt"], sort_keys=True, ensure_ascii=False)


def read_pairs(path):
    """Read text-only conversational pairs, dropping duplicates and extra columns."""
    pairs, seen = [], set()
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                pair = {}
                # Keep only the prompt and two candidate replies; ignore row metadata.
                for key in ("prompt", "chosen", "rejected"):
                    messages = raw[key]
                    if not isinstance(messages, list) or not messages:
                        raise ValueError(f"{key} must be a nonempty message list")
                    for message in messages:
                        if (
                            not isinstance(message, dict)
                            or message.get("role") not in {"system", "user", "assistant"}
                            or not isinstance(message.get("content"), str)
                            or not message["content"].strip()
                        ):
                            raise ValueError(f"{key} requires role/content text messages")
                    pair[key] = [{"role": m["role"], "content": m["content"]} for m in messages]
                # Each pair extends a user-ended conversation with one assistant reply.
                if pair["prompt"][-1]["role"] != "user":
                    raise ValueError("prompt must end with a user message")
                for key in ("chosen", "rejected"):
                    if len(pair[key]) != 1 or pair[key][0]["role"] != "assistant":
                        raise ValueError(f"{key} must contain one assistant message")
                if pair["chosen"] == pair["rejected"]:
                    raise ValueError("chosen and rejected must differ")
                # Reject reversed labels for an existing pair, and skip exact duplicates.
                signature = tuple(json.dumps(pair[k], sort_keys=True) for k in pair)
                if (signature[0], signature[2], signature[1]) in seen:
                    raise ValueError("preference contradicts an earlier row")
                if signature not in seen:
                    pairs.append(pair)
                    seen.add(signature)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{number}: {error}") from error
    if not pairs:
        raise ValueError(f"{path}: no preference pairs found")
    return Dataset.from_list(pairs)


def split_data(data, validation_path, fraction, seed):
    """Keep every occurrence of a prompt in the same split."""
    if validation_path:
        validation = read_pairs(validation_path)
        # A supplied validation file must not reuse any training prompt.
        if {prompt_key(p) for p in data} & {prompt_key(p) for p in validation}:
            raise ValueError("Training and validation data share prompts")
        return data, validation
    # Split unique prompts rather than rows to keep all reply variants together.
    prompts = sorted({prompt_key(pair) for pair in data})
    if len(prompts) < 2:
        raise ValueError("Automatic validation splitting needs at least two distinct prompts")
    random.Random(seed).shuffle(prompts)
    # Keep at least one distinct prompt in both training and validation.
    count = min(len(prompts) - 1, max(1, math.ceil(len(prompts) * fraction)))
    held_out = set(prompts[:count])
    train_indices, validation_indices = [], []
    for index, pair in enumerate(data):
        (validation_indices if prompt_key(pair) in held_out else train_indices).append(index)
    return data.select(train_indices), data.select(validation_indices)


def filter_lengths(data, tokenizer, max_length):
    def keep(pair):
        # Measure both complete conversations with the model's training chat template.
        # return_dict=False returns token IDs, so len() counts tokens, not dictionary keys.
        tokens = [
            tokenizer.apply_chat_template(
                pair["prompt"] + pair[key], tokenize=True, return_dict=False
            )
            for key in ("chosen", "rejected")
        ]
        # Text differences that disappear after tokenization provide no preference signal.
        if tokens[0] == tokens[1]:
            raise ValueError("chosen and rejected become identical after tokenization")
        # Drop the entire pair if either reply would be truncated.
        return max(map(len, tokens)) <= max_length

    kept = data.filter(keep, desc="Checking complete pair lengths")
    print(f"Pairs: kept {len(kept)}, excluded {len(data) - len(kept)} overlength", flush=True)
    if not len(kept):
        raise ValueError("No pairs fit --max-length; inspect the data or increase the limit")
    return kept


def parse_args(argv=None):
    # Expose common experiment settings as CLI flags instead of a separate YAML file.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/dpo.jsonl")
    parser.add_argument("--validation-data")
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--adapter", default="ckpt/sft-lora", help="Local adapter produced by SFT")
    parser.add_argument("--tokenizer", help="Matching tokenizer; defaults to the SFT adapter")
    parser.add_argument("--out", default="ckpt/dpo-lora")
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=1, help="Pairs per device per microbatch")
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=-1, help="Override epochs for smoke tests")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--precision", choices=("fp32", "bf16"))
    args = parser.parse_args(argv)
    if not 0 < args.validation_fraction < 1:
        parser.error("--validation-fraction must be between zero and one")
    for name in ("epochs", "lr", "beta", "max_length", "batch_size", "grad_accum"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive and finite")
    if args.max_steps != -1 and args.max_steps < 1:
        parser.error("--max-steps must be -1 or positive")
    return args


def main(argv=None):
    args = parse_args(argv)

    # 1. Protect existing outputs and select the training device and precision.
    output = Path(args.out)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Output is not empty: {output}; use a new --out directory")
    # Always start from the actual SFT output; a missing adapter must stop the run.
    adapter_path = Path(args.adapter).expanduser().resolve()
    if not (adapter_path / "adapter_config.json").is_file() or not any(
        (adapter_path / filename).is_file()
        for filename in ("adapter_model.safetensors", "adapter_model.bin")
    ):
        raise ValueError(
            f"SFT adapter not found at {adapter_path}. "
            "Run sft/train_sft.py first, or pass --adapter /path/to/your/sft-adapter."
        )
    device = args.device
    if device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
    if device == "cuda":
        # Accelerate assigns LOCAL_RANK so each distributed worker selects its own GPU.
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    # Use BF16 only on supported CUDA GPUs; this script uses FP32 on MPS and CPU.
    bf16_supported = device == "cuda" and torch.cuda.is_bf16_supported()
    bf16 = args.precision == "bf16" if args.precision else bf16_supported
    if bf16 and not bf16_supported:
        raise ValueError("BF16 requires a supported CUDA GPU; use --precision fp32")
    # 2. Configure TRL's standard sigmoid DPO objective and native training loop.
    config = DPOConfig(
        output_dir=str(output),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        beta=args.beta,  # Scale policy/reference log-probability ratios in the DPO loss.
        loss_type=["sigmoid"],
        max_length=args.max_length,
        # Effective batch size = per-device batch size * accumulation steps * workers.
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,  # Recompute activations to reduce memory use.
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bf16,
        fp16=False,
        use_cpu=device == "cpu",
        dataloader_pin_memory=device == "cuda",
        ddp_find_unused_parameters=False,
        # Evaluate and checkpoint each epoch; the final export uses the last policy.
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        logging_steps=5,
        seed=args.seed,
        data_seed=args.seed,
        report_to="none",
        push_to_hub=False,
    )
    if config.device.type != device:
        raise ValueError(f"Trainer selected {config.device.type}, but --device requires {device}")

    # 3. Resolve the base model and the tokenizer used during SFT.
    adapter_config = PeftConfig.from_pretrained(adapter_path)
    if adapter_config.peft_type != "LORA":
        raise ValueError("--adapter must be a LoRA adapter")
    model_source = adapter_config.base_model_name_or_path
    if not model_source:
        raise ValueError("The SFT adapter config must identify its base model")
    # Use the tokenizer exported by SFT, including its original chat template.
    if not args.tokenizer and not (adapter_path / "tokenizer_config.json").is_file():
        raise ValueError("The SFT tokenizer is missing; supply --tokenizer from that SFT run")
    tokenizer_source = args.tokenizer or str(adapter_path)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, trust_remote_code=False)
    if not tokenizer.chat_template:
        raise ValueError("Tokenizer has no chat template; supply --tokenizer from SFT")
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    if tokenizer.pad_token is None:
        raise ValueError("Tokenizer needs a pad token or EOS token")

    # 4. Split by prompt and filter complete pairs before loading the large base model.
    train, validation = split_data(
        read_pairs(args.data), args.validation_data, args.validation_fraction, args.seed
    )
    train = filter_lengths(train, tokenizer, args.max_length)
    validation = filter_lengths(validation, tokenizer, args.max_length)
    model = AutoModelForCausalLM.from_pretrained(
        model_source,
        revision=adapter_config.revision,
        dtype=torch.bfloat16 if bf16 else torch.float32,
        device_map=None,  # Leave training device placement and DDP wrapping to Trainer.
        trust_remote_code=False,
    )

    # 5. Load the existing SFT weights. TRL clones them into its frozen reference adapter.
    sft_digest = weights_digest(load_peft_weights(str(adapter_path), device="cpu"))
    model = PeftModel.from_pretrained(model, adapter_path, is_trainable=True)

    # 6. Build Hugging Face's DPOTrainer with the model, tokenizer, and preference splits.
    trainer = DPOTrainer(
        model=model,
        ref_model=None,  # TRL derives the fixed reference from the initial policy.
        args=config,
        processing_class=tokenizer,
        train_dataset=train,
        eval_dataset=validation,
    )
    # Compare the actual input file with both adapters before taking any optimizer step.
    checks = {
        "sft_adapter": str(adapter_path),
        "base_model": model_source,
        "tokenizer": tokenizer_source,
        "sft_weights_sha256": sft_digest,
        "policy_starts_from_sft": weights_digest(get_peft_model_state_dict(model)) == sft_digest,
        "reference_starts_from_sft": weights_digest(
            get_peft_model_state_dict(model, adapter_name="ref")
        )
        == sft_digest,
    }
    if not checks["policy_starts_from_sft"] or not checks["reference_starts_from_sft"]:
        raise RuntimeError("Initial policy/reference weights do not match the input SFT adapter")
    if trainer.is_world_process_zero():
        print(f"SFT adapter: {adapter_path}", flush=True)
        print("Before DPO: policy and reference both match the input SFT weights", flush=True)
    # Trainer handles forward/backward passes and optimizer steps for the LoRA weights.
    result = trainer.train()

    # Verify the reference stayed fixed and the policy changed relative to this SFT input.
    checks["reference_unchanged"] = (
        weights_digest(get_peft_model_state_dict(model, adapter_name="ref")) == sft_digest
    )
    checks["policy_updated"] = weights_digest(get_peft_model_state_dict(model)) != sft_digest
    if trainer.is_world_process_zero():
        (output / "sft_dpo_check.json").write_text(json.dumps(checks, indent=2) + "\n")
        print(json.dumps(checks, indent=2), flush=True)
    if not checks["reference_unchanged"]:
        raise RuntimeError("The reference changed from the input SFT weights during DPO")
    if not checks["policy_updated"]:
        raise RuntimeError("DPO did not update the policy; inspect training settings and gradients")

    # Save preference metrics, adapter weights, tokenizer, and native Trainer state.
    # PEFT exports adapters; reloading still requires the original base model.
    trainer.save_metrics("train", result.metrics)
    trainer.save_metrics("eval", trainer.evaluate())
    trainer.save_model()
    trainer.save_state()


if __name__ == "__main__":
    main()
