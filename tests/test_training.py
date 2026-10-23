import math
import os
import socket
import subprocess
import sys

import pytest
import yaml

from recepbench.artifacts import directory_fingerprint, read_json


def run_cli(*args, timeout=180):
    environment = {**os.environ, "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "1"}
    result = subprocess.run(
        [sys.executable, "-m", "recepbench", "dpo", *args],
        env=environment,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    return result


def test_train_reload_resume_and_warm_start(experiment_file):
    run = experiment_file.parent / "run"
    run_cli("train", "--config", str(experiment_file), "--profile", "cpu")
    manifest = read_json(run / "manifest.json")
    initial = read_json(run / "initial_metrics.json")
    metrics = read_json(run / "metrics.json")
    assert initial["loss"] == pytest.approx(math.log(2), abs=1e-6)
    assert initial["rewards/margins"] == pytest.approx(0, abs=1e-6)
    assert metrics["pairs"] == 3
    assert metrics["rewards/margins"] > 0
    assert manifest["global_step"] == 2
    reference = directory_fingerprint(run / "reference")
    assert not (run / "checkpoint-1" / "ref").exists()

    run_cli("evaluate", "--run-dir", str(run), "--profile", "cpu")
    reloaded = read_json(run / "reevaluation_metrics.json")
    assert reloaded == pytest.approx(metrics, abs=1e-6)

    run_cli(
        "train",
        "--config",
        str(experiment_file),
        "--profile",
        "cpu",
        "--resume",
        str(run / "checkpoint-1"),
    )
    resumed = read_json(run / "metrics.json")
    assert resumed == pytest.approx(metrics, abs=1e-6)
    assert directory_fingerprint(run / "reference") == reference

    child = experiment_file.parent / "child"
    run_cli(
        "train",
        "--config",
        str(experiment_file),
        "--profile",
        "cpu",
        "--output-dir",
        str(child),
        "--init-from-run",
        str(run),
    )
    assert directory_fingerprint(child / "reference") == reference
    assert read_json(child / "initial_metrics.json") == pytest.approx(metrics, abs=1e-6)


def test_existing_sft_adapter(experiment_file, tiny_model):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(tiny_model)
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=2, lora_alpha=4))
    # Nonzero adapter weights ensure the reference includes the SFT adapter, not just the base.
    import torch

    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_B" in name:
                parameter.fill_(0.1)
    adapter = experiment_file.parent / "sft-adapter"
    model.save_pretrained(adapter)
    config = yaml.safe_load(experiment_file.read_text())
    config["model"] = {
        "source": str(adapter),
        "kind": "adapter",
        "base_source": str(tiny_model),
    }
    config["output_dir"] = "adapter-run"
    experiment_file.write_text(yaml.safe_dump(config))
    run_cli("train", "--config", str(experiment_file), "--profile", "cpu")
    run = experiment_file.parent / "adapter-run"
    assert read_json(run / "initial_metrics.json")["rewards/margins"] == pytest.approx(0, abs=1e-6)
    assert (run / "reference" / "adapter_model.safetensors").is_file()


@pytest.mark.mps
def test_mps_training_and_reload(experiment_file):
    import torch

    if not torch.backends.mps.is_available():
        pytest.skip("MPS is unavailable")
    run_cli("train", "--config", str(experiment_file), "--profile", "mps")
    run = experiment_file.parent / "run"
    run_cli("evaluate", "--run-dir", str(run), "--profile", "mps")
    assert read_json(run / "reevaluation_metrics.json") == pytest.approx(
        read_json(run / "metrics.json"), abs=1e-5
    )


@pytest.mark.distributed
def test_two_worker_evaluation_and_update(experiment_file):
    # Gloo exercises rank handling and uneven (3-pair) validation without requiring CUDA.
    run_cli("train", "--config", str(experiment_file), "--profile", "cpu")
    single = read_json(experiment_file.parent / "run" / "metrics.json")
    distributed = experiment_file.parent / "distributed"
    # Static IPv4 rendezvous avoids hostname/reverse-DNS assumptions on macOS.
    with socket.socket() as channel:
        channel.bind(("127.0.0.1", 0))
        port = channel.getsockname()[1]
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--master-addr",
        "127.0.0.1",
        "--master-port",
        str(port),
        "--nnodes",
        "1",
        "--nproc-per-node",
        "2",
        "--module",
        "recepbench",
        "dpo",
        "train",
        "--config",
        str(experiment_file),
        "--profile",
        "cpu-ddp",
        "--output-dir",
        str(distributed),
    ]
    environment = {**os.environ, "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "1"}
    if sys.platform == "darwin":
        environment["GLOO_SOCKET_IFNAME"] = "lo0"
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=180,
        env=environment,
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    multiple = read_json(distributed / "metrics.json")
    assert multiple["pairs"] == 3
    assert multiple == pytest.approx(single, abs=2e-4)
    assert read_json(distributed / "manifest.json")["gradient_accumulation_steps"] == 2
    import torch
    from safetensors.torch import load_file

    single_weights = load_file(
        experiment_file.parent / "run" / "final" / "adapter_model.safetensors"
    )
    ddp_weights = load_file(distributed / "final" / "adapter_model.safetensors")
    assert single_weights.keys() == ddp_weights.keys()
    for name in single_weights:
        torch.testing.assert_close(single_weights[name], ddp_weights[name], atol=1e-5, rtol=1e-4)
