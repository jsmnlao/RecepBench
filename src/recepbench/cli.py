"""Console entry points; data validation does not import the training stack."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from .config import PROFILES, get_profile, load_experiment


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="recepbench")
    areas = root.add_subparsers(dest="area", required=True)
    commands = areas.add_parser("dpo", help="Preference optimization pipeline").add_subparsers(
        dest="command", required=True
    )
    validate = commands.add_parser("validate", help="Validate conversational preference JSONL")
    validate.add_argument("--data", required=True)
    validate.add_argument("--report", help="Optional JSON report destination")
    for command in ("train", "launch"):
        item = commands.add_parser(command)
        item.add_argument("--config", required=True)
        item.add_argument(
            "--profile", choices=PROFILES, default="mps" if command == "train" else "cuda-ddp"
        )
        item.add_argument("--precision", choices=("fp32", "bf16"))
        item.add_argument("--per-device-batch-size", type=int)
        item.add_argument("--output-dir")
        starts = item.add_mutually_exclusive_group()
        starts.add_argument("--resume", help="Checkpoint directory in this run")
        starts.add_argument(
            "--init-from-run", help="New optimizer, existing policy and original reference"
        )
        if command == "launch":
            item.add_argument("--num-processes", required=True, type=int)
            item.add_argument("--dry-run", action="store_true")
    evaluate = commands.add_parser("evaluate", help="Re-evaluate the saved validation split")
    evaluate.add_argument("--run-dir", required=True)
    evaluate.add_argument("--profile", choices=PROFILES, default="mps")
    evaluate.add_argument("--precision", choices=("fp32", "bf16"))
    evaluate.add_argument("--per-device-batch-size", type=int)
    return root


def launch_command(args: argparse.Namespace) -> list[str]:
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise ValueError("Launch once per job, not once per already-started GPU worker")
    profile = get_profile(args.profile, args.precision, args.per_device_batch_size)
    if profile.name != "cuda-ddp":
        raise ValueError("The cluster launcher currently supports the cuda-ddp profile")
    if args.num_processes < 2:
        raise ValueError("DDP launch requires at least two processes")
    experiment = load_experiment(args.config, args.output_dir)
    profile.accumulation(experiment.training.global_batch_size, args.num_processes)
    precision = "bf16" if profile.precision == "bf16" else "no"
    command = [
        sys.executable,
        "-m",
        "accelerate.commands.launch",
        "--multi_gpu",
        "--num_machines",
        "1",
        "--num_processes",
        str(args.num_processes),
        "--mixed_precision",
        precision,
        "--num_cpu_threads_per_process",
        "1",
        "--module",
        "recepbench",
        "dpo",
        "train",
        "--config",
        str(Path(args.config).resolve()),
        "--profile",
        profile.name,
        "--precision",
        profile.precision,
        "--per-device-batch-size",
        str(profile.per_device_batch_size),
    ]
    for flag, value in (
        ("--output-dir", args.output_dir),
        ("--resume", args.resume),
        ("--init-from-run", args.init_from_run),
    ):
        if value:
            command.extend([flag, str(Path(value).resolve())])
    return command


def main(argv: list[str] | None = None) -> int:
    argument_parser = parser()
    args = argument_parser.parse_args(argv)
    try:
        if args.command == "validate":
            from .artifacts import write_json
            from .data import read_pairs

            _, report = read_pairs(args.data)
            if args.report:
                write_json(args.report, report)
            print(json.dumps(report, indent=2, ensure_ascii=False))
            return 0
        if args.command == "launch":
            command = launch_command(args)
            print(shlex.join(command), flush=True)
            if args.dry_run:
                return 0
            import torch

            if not torch.cuda.is_available() or args.num_processes > torch.cuda.device_count():
                raise ValueError("Requested processes exceed the available CUDA GPUs")
            return subprocess.run(command, check=False).returncode
        from .training import evaluate, train

        profile = get_profile(args.profile, args.precision, args.per_device_batch_size)
        if args.command == "train":
            result = train(
                load_experiment(args.config, args.output_dir),
                profile,
                resume=args.resume,
                init_from_run=args.init_from_run,
            )
        else:
            result = evaluate(args.run_dir, profile)
        if int(os.environ.get("RANK", "0")) == 0:
            print(json.dumps(result, indent=2))
        return 0
    except (ValueError, OSError) as error:
        argument_parser.exit(2, f"error: {error}\n")
