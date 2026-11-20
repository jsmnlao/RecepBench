"""Single-file MLX QLoRA DPO; defaults to the five curated fold-1 Qwen preferences."""

import argparse
import copy
import json
import math
import random
from pathlib import Path

DEFAULT_DATA = Path(__file__).resolve().parents[1] / (
    "data/dpo_health_curated_v2/fold1/dpo_health_qwen3.5-9b.jsonl"
)


def read_pairs(path):
    """Read conversational JSONL without importing MLX; preserve multi-turn prompts."""
    rows, seen = [], set()
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            row = {key: raw[key] for key in ("prompt", "chosen", "rejected")}
            for messages in row.values():
                if not isinstance(messages, list) or not messages or any(
                    m["role"] not in ("system", "user", "assistant")
                    or not isinstance(m["content"], str) or not m["content"].strip()
                    for m in messages
                ):
                    raise ValueError("Expected nonempty role/content message lists")
            if row["prompt"][-1]["role"] != "user" or any(
                len(row[k]) != 1 or row[k][0]["role"] != "assistant"
                for k in ("chosen", "rejected")
            ) or row["chosen"] == row["rejected"]:
                raise ValueError("Expected a user-ended prompt and two different assistant replies")
            signature = tuple(json.dumps(v, sort_keys=True) for v in row.values())
            if (signature[0], signature[2], signature[1]) in seen:
                raise ValueError("Preference contradicts an earlier row")
            if signature not in seen:
                rows.append(row)
                seen.add(signature)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path}:{number}: {error}") from error
    if not rows:
        raise ValueError(f"{path}: no preference pairs found")
    return rows


def encode_pairs(rows, tokenizer, max_length):
    """Use native chat tokens once; only the final assistant completion is scored."""
    encoded = []
    for row in rows:
        def render(messages, generation=False):
            return tokenizer.apply_chat_template(
                messages, tokenize=True, return_dict=False,
                add_generation_prompt=generation, enable_thinking=False,
            )
        prompt = render(row["prompt"], True)
        pair = {k: render(row["prompt"] + row[k]) for k in ("chosen", "rejected")}
        if not prompt or any(v[:len(prompt)] != prompt or len(v) <= len(prompt)
                             for v in pair.values()):
            raise ValueError("Chat template must preserve the complete generation prompt prefix")
        if pair["chosen"] == pair["rejected"]:
            raise ValueError("Chosen and rejected are identical after tokenization")
        if max(map(len, pair.values())) <= max_length:
            encoded.append({**pair, "chosen_prompt_length": len(prompt),
                            "rejected_prompt_length": len(prompt)})
    print(f"Pairs: kept {len(encoded)}, excluded {len(rows) - len(encoded)} overlength")
    if not encoded:
        raise ValueError("No complete pairs fit --max-length")
    return encoded


def split_pairs(rows, validation_rows=None, seed=0):
    """Use explicit disjoint validation rows, or preserve the default 90/10 split."""
    def key(row):
        return json.dumps(row["prompt"], sort_keys=True)

    if validation_rows is not None:
        if not rows or not validation_rows:
            raise ValueError("Explicit training and validation data must both be nonempty")
        if {key(row) for row in rows} & {key(row) for row in validation_rows}:
            raise ValueError("Training and validation data share prompts")
        return [rows, validation_rows]
    prompts = sorted({key(row) for row in rows})
    if len(prompts) < 2:
        raise ValueError("Need at least two distinct prompts for training and validation")
    random.Random(seed).shuffle(prompts)
    heldout = set(prompts[:max(1, math.ceil(len(prompts) * 0.1))])
    return [[row for row in rows if (key(row) in heldout) == valid]
            for valid in (False, True)]


def evaluate_pairs(model, reference, dataset, beta, max_length):
    """Evaluate every pair with the native token-weighted metric, without changing RNGs."""
    import mlx.core as mx
    import numpy as np
    from mlx_lm_lora.trainer import dpo_trainer as trainer

    training, mlx_rng = model.training, mx.random.state[0].tolist()
    numpy_rng = np.random.get_state()
    try:
        loss, rewards, tokens, values = trainer.evaluate_dpo(
            model=model, ref_model=reference, dataset=dataset, batch_size=1, num_batches=-1,
            beta=beta, delta=50.0, max_seq_length=max_length, loss_type="sigmoid",
        )
        if not all(math.isfinite(v) for v in (loss, *rewards, *values.values())):
            raise ValueError("Non-finite full-split evaluation")
        return {"loss": loss, "chosen_reward": rewards[0], "rejected_reward": rewards[1],
                **values, "pairs": len(dataset), "completion_tokens": int(tokens.item()),
                "weighting": "completion_tokens"}
    finally:
        model.train(training)
        # MLX 0.32's state sentinel is read-only; seed restores its two-word PRNG key.
        mx.random.seed((mlx_rng[0] << 32) | mlx_rng[1])
        np.random.set_state(numpy_rng)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument(
        "--validation-data", help="Separate JSONL validation file; disables auto-splitting"
    )
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--out", default="ckpt/dpo-qwen3.5-9b-fold1")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--iters", type=int, help="Override epochs with this many microbatches")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--max-length", type=int, default=4096)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    if any(not math.isfinite(v) or v <= 0 for v in
           (a.epochs, a.iters or 1, a.lr, a.beta, a.max_length, a.grad_accum)) or a.iters == 0:
        p.error("Training settings must be positive and finite")
    out = Path(a.out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f"Output is not empty: {out}; use a new --out")
    rows = read_pairs(a.data)
    validation = read_pairs(a.validation_data) if a.validation_data else None
    splits = split_pairs(rows, validation, a.seed)

    # Keep data loading/help usable on Linux; GPU imports belong only to training.
    import mlx.core as mx
    import mlx.optimizers as optim
    import numpy as np
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.callbacks import TrainingCallback
    from mlx_lm.tuner.utils import linear_to_lora_layers
    from mlx_lm.utils import load, quantize_model
    from mlx_lm_lora.trainer import dpo_trainer as trainer

    mx.random.seed(a.seed)
    np.random.seed(a.seed)
    model, tokenizer, config = load(a.model, lazy=True, return_config=True)
    if not tokenizer.chat_template:
        raise ValueError("The model tokenizer must have a chat template")
    train, valid = [encode_pairs(split, tokenizer, a.max_length) for split in splits]
    iters = a.iters or a.epochs * len(train)
    if iters % a.grad_accum:
        raise ValueError("Iterations must be divisible by --grad-accum; reduce accumulation")
    if not config.get("quantization"):
        model, _ = quantize_model(model, config, group_size=64, bits=4)
    if any(getattr(m, "bits", 4) != 4 for _, m in model.named_modules()):
        raise ValueError("Use an unquantized base or a 4-bit MLX model")
    # Materialize one tensor at a time before cloning; do not load a second bf16 base.
    for _, value in tree_flatten(model.parameters()):
        mx.eval(value)
    reference = copy.deepcopy(model).freeze().eval()
    model.freeze()
    lora = {"rank": 16, "scale": 2.0, "dropout": 0.05}
    linear_to_lora_layers(model, -1, lora)
    out.mkdir(parents=True, exist_ok=True)
    (out / "adapter_config.json").write_text(json.dumps(
        {**vars(a), "train_mode": "dpo", "num_layers": -1, "lora_parameters": lora}, indent=2))
    (out / "split.json").write_text(json.dumps(
        dict(zip(("train", "valid"), splits, strict=True)), indent=2))
    tokenizer.save_pretrained(out)
    metrics, callback = {"train": [], "valid": []}, TrainingCallback()
    callback.on_train_loss_report = metrics["train"].append
    callback.on_val_loss_report = lambda row: metrics["valid"].append({
        **row, "timing": "before_update",
        "optimizer_steps": (row["iteration"] - 1) // a.grad_accum,
    })
    mx.disable_compile()  # Pinned Qwen3.5 DPO JIT raises "uncaptured inputs"; Metal stays active.
    evaluation = {}
    def evaluate(phase, steps):
        evaluation[phase] = {"optimizer_steps": steps, **{
            name: evaluate_pairs(model, reference, data, a.beta, a.max_length)
            for name, data in (("train", train), ("valid", valid))
        }}
        (out / "evaluation.json").write_text(json.dumps(evaluation, indent=2, allow_nan=False))
    evaluate("before", 0)
    # Upstream recreates the iterator each step; reuse it to visit every pair each epoch.
    original_batches = trainer.iterate_dpo_batches
    batches = original_batches(train, 1, a.max_length, train=True)
    def iterate(*args, **kwargs):
        return batches if kwargs.get("train") else original_batches(*args, **kwargs)
    trainer.iterate_dpo_batches = iterate
    try:
        trainer.train_dpo(model=model, ref_model=reference,
                  optimizer=optim.AdamW(learning_rate=a.lr),
                  train_dataset=train, val_dataset=valid, training_callback=callback,
                  args=trainer.DPOTrainingArgs(batch_size=1, iters=iters, beta=a.beta,
                      gradient_accumulation_steps=a.grad_accum, max_seq_length=a.max_length,
                      grad_checkpoint=True, val_batches=-1, steps_per_report=1,
                      steps_per_eval=len(train), steps_per_save=len(train),
                      adapter_file=out / "adapters.safetensors"))
    finally:
        trainer.iterate_dpo_batches = original_batches
    evaluate("after", iters // a.grad_accum)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=lambda v: v.item()))


if __name__ == "__main__":
    main()
