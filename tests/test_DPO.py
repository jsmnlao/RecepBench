import copy
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from peft import PeftModel
from peft.utils import get_peft_model_state_dict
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

from dpo import DPO
from dpo.DPO import filter_lengths, main, parse_args, prompt_key, read_pairs, split_data

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_DATA = ROOT / "data/example_preferences.jsonl"


@pytest.fixture(autouse=True)
def offline_runtime(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous_threads)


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
    words = [
        "[UNK]", "[PAD]", "[EOS]", "<system>", "<user>", "<assistant>",
        "question", "good", "bad",
    ]
    words += list(map(str, range(20)))
    # Cover the real example data so its preferences never collapse to unknown tokens.
    words += sorted(
        {
            word
            for row in read_pairs(EXAMPLE_DATA)
            for messages in row.values()
            for message in messages
            for word in message["content"].split()
        }
        - set(words)
    )
    backend = Tokenizer(WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        eos_token="[EOS]",
        additional_special_tokens=["<system>", "<user>", "<assistant>"],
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


def test_cli_defaults_are_independent_of_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = parse_args([])
    assert args.model == "Qwen/Qwen2.5-7B-Instruct"
    assert Path(args.data) == EXAMPLE_DATA
    assert args.tokenizer is None
    assert not hasattr(args, "adapter")


@pytest.mark.parametrize(
    "arguments",
    [
        ["--adapter", "unused"],
        ["--validation-fraction", "0"],
        ["--validation-fraction", "nan"],
        ["--lr", "nan"],
        ["--beta", "0"],
        ["--max-length", "0"],
        ["--grad-accum", "0"],
        ["--max-steps", "0"],
    ],
)
def test_invalid_cli_arguments(arguments):
    with pytest.raises(SystemExit) as error:
        parse_args(arguments)
    assert error.value.code == 2


def test_bf16_requires_cuda(tmp_path):
    with pytest.raises(ValueError, match="BF16 requires a supported CUDA GPU"):
        main(["--out", str(tmp_path / "run"), "--device", "cpu", "--precision", "bf16"])


def training_args(model, output):
    return [
        "--model", str(model),
        "--out", str(output),
        "--device", "cpu",
        "--precision", "fp32",
        "--max-length", "64",
        "--max-steps", "2",
        "--grad-accum", "1",
        "--lr", "0.01",
    ]


@pytest.mark.parametrize("missing", ["chat_template", "padding"])
def test_invalid_tokenizer_fails_before_model_loading(tmp_path, tiny_model, monkeypatch, missing):
    tokenizer = AutoTokenizer.from_pretrained(tiny_model)
    if missing == "chat_template":
        tokenizer.chat_template = None
        message = "Tokenizer has no chat template"
    else:
        tokenizer.pad_token = None
        tokenizer.eos_token = None
        message = "Tokenizer needs a pad token or EOS token"
    source = tmp_path / "tokenizer"
    tokenizer.save_pretrained(source)

    def unexpected_model_load(*args, **kwargs):
        pytest.fail("Invalid tokenizer should be rejected before loading the model")

    monkeypatch.setattr(DPO.AutoModelForCausalLM, "from_pretrained", unexpected_model_load)
    with pytest.raises(ValueError, match=message):
        main([*training_args(tiny_model, tmp_path / "run"), "--tokenizer", str(source)])


def test_tokenization_cannot_erase_preference(tmp_path, tiny_model):
    row = pair()
    row["chosen"][0]["content"] = "unknown-alpha"
    row["rejected"][0]["content"] = "unknown-beta"
    data = read_pairs(write_pairs(tmp_path / "pairs.jsonl", [row]))
    with pytest.raises(ValueError, match="identical after tokenization"):
        filter_lengths(data, AutoTokenizer.from_pretrained(tiny_model), 64)


@pytest.mark.parametrize("use_default_data", [False, True])
def test_train_export_and_reload(tmp_path, tiny_model, use_default_data):
    output = tmp_path / "run"
    base_hash = hashlib.sha256((tiny_model / "model.safetensors").read_bytes()).hexdigest()
    arguments = training_args(tiny_model, output)
    if not use_default_data:
        source = write_pairs(tmp_path / "pairs.jsonl", [pair(i) for i in range(8)])
        # Also exercise a separate tokenizer and the EOS fallback for missing padding.
        tokenizer = AutoTokenizer.from_pretrained(tiny_model)
        tokenizer.pad_token = None
        tokenizer.save_pretrained(tmp_path / "tokenizer")
        arguments += ["--data", str(source), "--tokenizer", str(tmp_path / "tokenizer")]
    result = run_python([str(ROOT / "dpo/DPO.py"), *arguments], cwd=tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert not (tmp_path / "ckpt/sft-lora").exists()
    for split, metric in (("train", "train_loss"), ("eval", "eval_loss")):
        metrics = json.loads((output / f"{split}_results.json").read_text())
        assert math.isfinite(metrics[metric])
    state = json.loads((output / "trainer_state.json").read_text())
    assert state["global_step"] == 2
    assert list(output.glob("checkpoint-*/trainer_state.json"))
    final = load_file(output / "adapter_model.safetensors")
    # Fresh LoRA B matrices start at zero, so nonzero values prove actual updates.
    assert any(torch.count_nonzero(value) for key, value in final.items() if "lora_B" in key)
    assert not (output / "ref").exists()
    assert not (output / "sft_dpo_check.json").exists()
    assert hashlib.sha256((tiny_model / "model.safetensors").read_bytes()).hexdigest() == base_hash
    reloaded = PeftModel.from_pretrained(
        AutoModelForCausalLM.from_pretrained(tiny_model), output
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(output)
    assert tokenizer.chat_template
    if not use_default_data:
        assert tokenizer.pad_token_id == tokenizer.eos_token_id
    config = reloaded.peft_config["default"]
    assert (config.r, config.lora_alpha, config.lora_dropout) == (16, 32, 0.05)
    messages = read_pairs(EXAMPLE_DATA)[0]["prompt"]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_tensors="pt", return_dict=True
    )
    with torch.no_grad():
        assert torch.isfinite(reloaded(**inputs).logits).all()


def test_training_only_updates_lora_and_preserves_reference(tmp_path, tiny_model, monkeypatch):
    original_trainer = DPO.DPOTrainer
    observed = {}

    def inspected_trainer(**kwargs):
        trainer = original_trainer(**kwargs)
        model = trainer.model
        assert trainer.ref_model is None
        assert set(model.peft_config) == {"default"}
        base_parameters = {
            name: parameter for name, parameter in model.named_parameters() if "lora_" not in name
        }
        assert all(not parameter.requires_grad for parameter in base_parameters.values())
        initial_base = {
            name: parameter.detach().clone() for name, parameter in base_parameters.items()
        }
        initial_adapter = {
            name: value.detach().clone() for name, value in get_peft_model_state_dict(model).items()
        }
        inputs = trainer.processing_class("question 1 good", return_tensors="pt").to(
            trainer.accelerator.device
        )

        def reference_logits():
            model.eval()
            with torch.no_grad(), model.disable_adapter():
                return model(**inputs).logits.detach().clone()

        initial_reference = reference_logits()
        original_train = trainer.train

        def train_and_check():
            result = original_train()
            assert all(
                torch.equal(initial_base[name], parameter)
                for name, parameter in base_parameters.items()
            )
            assert any(
                not torch.equal(initial_adapter[name], value)
                for name, value in get_peft_model_state_dict(model).items()
            )
            assert torch.equal(initial_reference, reference_logits())
            with torch.no_grad():
                assert not torch.equal(initial_reference, model(**inputs).logits)
            observed["checked"] = True
            return result

        trainer.train = train_and_check
        return trainer

    monkeypatch.setattr(DPO, "DPOTrainer", inspected_trainer)
    main(training_args(tiny_model, tmp_path / "run"))
    assert observed["checked"]
