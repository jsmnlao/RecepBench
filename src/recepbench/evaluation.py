"""Exact, pair-weighted evaluation without distributed sampler padding."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as functional


@contextmanager
def _adapter(model: Any, name: str):
    previous = model.active_adapter
    model.set_adapter(name)
    try:
        yield
    finally:
        model.set_adapter(previous)


def evaluate_preferences(trainer: Any) -> dict[str, float | int]:
    """Each validation pair is scored once, even when its count is not divisible by ranks."""
    accelerator = trainer.accelerator
    model = accelerator.unwrap_model(trainer.model)
    was_training = model.training
    model.eval()
    totals = [0.0] * 6  # loss, accuracy, margin, chosen reward, rejected reward, pairs
    try:
        with torch.no_grad():
            for index in range(
                accelerator.process_index, len(trainer.eval_dataset), accelerator.num_processes
            ):
                batch = trainer.data_collator([trainer.eval_dataset[index]])
                batch = {key: value.to(accelerator.device) for key, value in batch.items()}
                mask = batch.pop("completion_mask")
                batch.pop("ref_chosen_logps", None)
                batch.pop("ref_rejected_logps", None)
                labels = batch["input_ids"].masked_fill(mask == 0, -100)
                scores = {}
                for name in ("default", "ref"):
                    with _adapter(model, name), accelerator.autocast():
                        output = model(**batch, labels=labels, use_cache=False, fused_lm_head=True)
                    scores[name] = output.log_probs.float().sum(dim=1)
                rewards = trainer.beta * (scores["default"] - scores["ref"])
                chosen, rejected = rewards[0], rewards[1]
                margin = chosen - rejected
                values = [
                    functional.softplus(-margin).item(),
                    float(margin.item() > 0),
                    margin.item(),
                    chosen.item(),
                    rejected.item(),
                    1.0,
                ]
                totals = [total + value for total, value in zip(totals, values, strict=True)]
    finally:
        model.train(was_training)
    if dist.is_available() and dist.is_initialized():
        tensor = torch.tensor(totals, dtype=torch.float64, device=accelerator.device)
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        totals = tensor.cpu().tolist()
    count = int(totals[-1])
    if count != len(trainer.eval_dataset):
        raise RuntimeError("Validation count differs from the number of unique evaluation pairs")
    names = ["loss", "rewards/accuracies", "rewards/margins", "rewards/chosen", "rewards/rejected"]
    return {
        **{name: value / count for name, value in zip(names, totals[:-1], strict=True)},
        "pairs": count,
    }
