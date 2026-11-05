import copy
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from peft import PeftModel
from safetensors.torch import load_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GPT2Config,
    GPT2LMHeadModel,
    PreTrainedTokenizerFast,
)

import DPO
from DPO import filter_lengths, main, prompt_key, read_pairs, split_data


def pair(index=0):
    return {
        "prompt": [{"role": "user", "content": f"question {index}"}],
        "chosen": [{"role": "assistant", "content": "good"}],
        "rejected": [{"role": "assistant", "content": "bad"}],
    }


def write_pairs(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def run_python(arguments, cwd=None, extra_env=None):
    return subprocess.run(
        [sys.executable, *arguments],
        cwd=cwd,
        env={
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "OMP_NUM_THREADS": "1",
            **(extra_env or {}),
        },
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.fixture(scope="session")
def tiny_model(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-model")
    words = ["[UNK]", "[PAD]", "[EOS]", "<user>", "<assistant>", "question", "good", "bad"]
    words += list(map(str, range(20)))
    backend = Tokenizer(WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        eos_token="[EOS]",
        additional_special_tokens=["<user>", "<assistant>"],
    )
    tokenizer.chat_template = (
        "{% for message in messages %}"
        "{{ '<' + message['role'] + '> ' + message['content'] + ' ' + eos_token + ' ' }}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{ '<assistant> ' }}{% endif %}"
    )
    tokenizer.save_pretrained(path)
    torch.manual_seed(123)
    GPT2LMHeadModel(
        GPT2Config(
            vocab_size=len(tokenizer) + 3,
            n_positions=64,
            n_embd=16,
            n_layer=1,
            n_head=2,
            bos_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            resid_pdrop=0,
            embd_pdrop=0,
            attn_pdrop=0,
        )
    ).save_pretrained(path)
    return path


@pytest.fixture(scope="session")
def sft_adapter(tmp_path_factory, tiny_model):
    """Train the real SFT script and use its exported weights as the DPO input."""
    work = tmp_path_factory.mktemp("sft")
    source = write_pairs(
        work / "sft.jsonl", [{"prompt": f"question {i}", "response": "good"} for i in range(10)]
    )
    output = work / "adapter"
    # Override only runtime settings so the existing GPU-oriented SFT script runs on CPU.
    wrapper = """
import runpy
import sys
import trl
original = trl.SFTConfig
def cpu_config(*args, **kwargs):
    kwargs.update(bf16=False, fp16=False, use_cpu=True, max_steps=2,
                  gradient_accumulation_steps=1, per_device_eval_batch_size=1,
                  dataloader_pin_memory=False)
    return original(*args, **kwargs)
trl.SFTConfig = cpu_config
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
    result = run_python(
        [
            "-c",
            wrapper,
            str(Path(__file__).resolve().parents[1] / "sft/train_sft.py"),
            "--model",
            str(tiny_model),
            "--data",
            str(source),
            "--out",
            str(output),
            "--epochs",
            "1",
            "--max-length",
            "32",
        ],
        extra_env={"HF_DATASETS_CACHE": str(work / "datasets-cache")},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    weights = load_file(output / "adapter_model.safetensors")
    assert any(torch.count_nonzero(value) for key, value in weights.items() if "lora_B" in key)
    return output


def test_deduplicate_and_reject_reversed_labels(tmp_path):
    source = write_pairs(tmp_path / "pairs.jsonl", [{**pair(), "metadata": "ignore"}, pair()])
    data = read_pairs(source)
    assert len(data) == 1
    assert set(data.column_names) == {"prompt", "chosen", "rejected"}
    reversed_pair = pair()
    reversed_pair["chosen"], reversed_pair["rejected"] = pair()["rejected"], pair()["chosen"]
    write_pairs(source, [pair(), reversed_pair])
    with pytest.raises(ValueError, match=r"pairs.jsonl:2:.*contradicts"):
        read_pairs(source)


@pytest.mark.parametrize("row", [{}, [], {**pair(), "chosen": []}])
def test_invalid_pairs_have_line_numbers(tmp_path, row):
    source = write_pairs(tmp_path / "pairs.jsonl", [pair(), row])
    with pytest.raises(ValueError, match="pairs.jsonl:2:"):
        read_pairs(source)


def test_prompt_groups_and_explicit_overlap(tmp_path):
    alternate = copy.deepcopy(pair())
    alternate["chosen"][0]["content"] = "good 1"
    source = write_pairs(tmp_path / "pairs.jsonl", [pair(i) for i in range(8)] + [alternate])
    data = read_pairs(source)
    train, validation = split_data(data, None, 0.25, 42)
    assert len(train) + len(validation) == len(data)
    assert not {prompt_key(p) for p in train} & {prompt_key(p) for p in validation}
    assert validation.to_list() == split_data(data, None, 0.25, 42)[1].to_list()
    with pytest.raises(ValueError, match="share prompts"):
        split_data(data, source, 0.25, 42)


def test_overlength_pairs_are_excluded_whole(tmp_path, tiny_model):
    long_pair = copy.deepcopy(pair(1))
    long_pair["chosen"][0]["content"] = "good " * 100
    source = write_pairs(tmp_path / "pairs.jsonl", [pair(), long_pair])
    tokenizer = AutoTokenizer.from_pretrained(tiny_model)
    data = read_pairs(source)
    kept = filter_lengths(data, tokenizer, 32)
    assert kept.to_list() == [pair()]
    with pytest.raises(ValueError, match="No pairs fit"):
        filter_lengths(data, tokenizer, 1)


def test_existing_output_is_protected(tmp_path):
    marker = tmp_path / "keep.txt"
    marker.write_text("existing run")
    with pytest.raises(ValueError, match="Output is not empty"):
        main(["--out", str(tmp_path)])
    assert marker.read_text() == "existing run"


def test_missing_current_sft_adapter_stops_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="SFT adapter not found.*ckpt/sft-lora"):
        main(["--out", str(tmp_path / "run")])
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("use_default", [False, True])
def test_train_export_and_reload(tmp_path, tiny_model, sft_adapter, use_default):
    source = write_pairs(tmp_path / "pairs.jsonl", [pair(i) for i in range(8)])
    output = tmp_path / "run"
    base_hash = hashlib.sha256((tiny_model / "model.safetensors").read_bytes()).hexdigest()
    adapter = sft_adapter
    model_args = ["--adapter", str(adapter)]
    if use_default:
        # Exercise the same default directory used by the project's SFT command.
        adapter = tmp_path / "ckpt/sft-lora"
        shutil.copytree(sft_adapter, adapter)
        model_args = []
    initial = load_file(adapter / "adapter_model.safetensors")
    command = [
        str(Path(__file__).resolve().parents[1] / "DPO.py"),
        "--data",
        str(source),
        "--out",
        str(output),
        "--device",
        "cpu",
        "--precision",
        "fp32",
        "--max-length",
        "32",
        "--max-steps",
        "2",
        "--grad-accum",
        "1",
        "--lr",
        "0.01",
        *model_args,
    ]
    result = run_python(command, cwd=tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    metrics = json.loads((output / "eval_results.json").read_text())
    assert math.isfinite(metrics["eval_loss"])
    assert (output / "trainer_state.json").is_file()
    assert list(output.glob("checkpoint-*/trainer_state.json"))
    final = load_file(output / "adapter_model.safetensors")
    reference = load_file(output / "ref" / "adapter_model.safetensors")
    assert set(initial) == set(reference) == set(final)
    assert all(torch.equal(initial[key], reference[key]) for key in initial)
    assert any(not torch.equal(initial[key], final[key]) for key in initial)
    checks = json.loads((output / "sft_dpo_check.json").read_text())
    assert checks["sft_adapter"] == str(adapter.resolve())
    for check in (
        "policy_starts_from_sft",
        "reference_starts_from_sft",
        "reference_unchanged",
        "policy_updated",
    ):
        assert checks[check] is True
    assert hashlib.sha256((tiny_model / "model.safetensors").read_bytes()).hexdigest() == base_hash
    reloaded = PeftModel.from_pretrained(
        AutoModelForCausalLM.from_pretrained(tiny_model), output
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(output)
    with torch.no_grad():
        assert torch.isfinite(reloaded(**tokenizer("question 1", return_tensors="pt")).logits).all()


def test_reference_change_is_detected(tmp_path, sft_adapter, monkeypatch):
    original_trainer = DPO.DPOTrainer

    def tampering_trainer(**kwargs):
        trainer = original_trainer(**kwargs)
        original_train = trainer.train

        def train_and_change_reference():
            result = original_train()
            with torch.no_grad():
                parameter = next(
                    p for name, p in trainer.model.named_parameters() if ".ref." in name
                )
                parameter.add_(1)
            return result

        trainer.train = train_and_change_reference
        return trainer

    monkeypatch.setattr(DPO, "DPOTrainer", tampering_trainer)
    source = write_pairs(tmp_path / "pairs.jsonl", [pair(i) for i in range(8)])
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="reference changed"):
        main(
            [
                "--adapter",
                str(sft_adapter),
                "--data",
                str(source),
                "--out",
                str(output),
                "--device",
                "cpu",
                "--precision",
                "fp32",
                "--max-length",
                "32",
                "--max-steps",
                "1",
                "--grad-accum",
                "1",
            ]
        )
    checks = json.loads((output / "sft_dpo_check.json").read_text())
    assert checks["reference_starts_from_sft"] is True
    assert checks["reference_unchanged"] is False
