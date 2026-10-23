from pathlib import Path

import pytest
import yaml

from recepbench.data import write_pairs


@pytest.fixture
def pair():
    return {
        "prompt": [{"role": "user", "content": "question 0"}],
        "chosen": [{"role": "assistant", "content": "good"}],
        "rejected": [{"role": "assistant", "content": "bad"}],
    }


@pytest.fixture(scope="session")
def tiny_model(tmp_path_factory):
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    path = tmp_path_factory.mktemp("tiny-model")
    words = [
        "[UNK]",
        "[PAD]",
        "[EOS]",
        "<user>",
        "<assistant>",
        "<system>",
        "question",
        "good",
        "bad",
        *map(str, range(20)),
    ]
    backend = Tokenizer(WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        eos_token="[EOS]",
        additional_special_tokens=["<user>", "<assistant>", "<system>"],
    )
    tokenizer.chat_template = (
        "{% for message in messages %}"
        "{{ '<' + message['role'] + '> ' + message['content'] + ' ' + eos_token + ' ' }}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{ '<assistant> ' }}{% endif %}"
    )
    tokenizer.save_pretrained(path)
    torch.manual_seed(123)
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=len(tokenizer) + 3,  # Exercise checkpoints with padded embedding tables.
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
    )
    model.save_pretrained(path)
    return path


@pytest.fixture
def experiment_file(tmp_path, tiny_model):
    pairs = [
        {
            "prompt": [{"role": "user", "content": f"question {i}"}],
            "chosen": [{"role": "assistant", "content": "good"}],
            "rejected": [{"role": "assistant", "content": "bad"}],
        }
        for i in range(11)
    ]
    write_pairs(tmp_path / "train.jsonl", pairs[:8])
    write_pairs(tmp_path / "validation.jsonl", pairs[8:])
    config = {
        "model": {"source": str(tiny_model), "kind": "full"},
        "data": {"train_file": "train.jsonl", "validation_file": "validation.jsonl"},
        "lora": {"r": 2, "alpha": 4},
        "training": {
            "global_batch_size": 4,
            "max_length": 32,
            "max_steps": 2,
            "learning_rate": 0.01,
            "logging_steps": 1,
            "save_steps": 1,
        },
        "output_dir": "run",
    }
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def read_config(path: Path):
    return yaml.safe_load(path.read_text())
