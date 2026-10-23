import argparse
import subprocess
import sys

import pytest

from recepbench.cli import launch_command, main
from recepbench.config import get_profile, load_experiment


def test_batch_scaling_and_launcher(experiment_file):
    args = argparse.Namespace(
        config=str(experiment_file),
        profile="cuda-ddp",
        precision="fp32",
        per_device_batch_size=1,
        output_dir=None,
        resume=None,
        init_from_run=None,
        num_processes=2,
    )
    command = launch_command(args)
    assert command[0] == sys.executable
    assert command[command.index("--mixed_precision") + 1] == "no"
    assert command[command.index("--num_processes") + 1] == "2"
    assert get_profile("cuda-ddp").accumulation(8, 4) == 2
    with pytest.raises(ValueError, match="divisible"):
        get_profile("cuda-ddp").accumulation(3, 2)
    with pytest.raises(ValueError, match="require fp32"):
        get_profile("mps", "bf16")


def test_config_relative_paths_and_validation(experiment_file):
    experiment = load_experiment(experiment_file)
    assert experiment.data.train_file == str(experiment_file.parent / "train.jsonl")
    assert main(["dpo", "validate", "--data", experiment.data.train_file]) == 0
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from recepbench.cli import main; import sys; "
            f"main(['dpo','validate','--data',{experiment.data.train_file!r}]); "
            "assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
