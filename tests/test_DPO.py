import copy
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from dpo import DPO

ROOT = Path(__file__).resolve().parents[1]


def pair(index=0):
    return {
        "prompt": [{"role": "user", "content": f"question {index}"}],
        "chosen": [{"role": "assistant", "content": "good"}],
        "rejected": [{"role": "assistant", "content": "bad"}],
    }


def write_pairs(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


class ChatTokenizer:
    def apply_chat_template(self, messages, add_generation_prompt=False, **kwargs):
        assert kwargs == {"tokenize": True, "return_dict": False, "enable_thinking": False}
        text = "".join(f"<{m['role']}>{m['content']}<end>" for m in messages)
        return list((text + ("<assistant>" if add_generation_prompt else "")).encode())


def test_default_is_curated_fold1_and_preserves_multi_turn_history():
    expected = ROOT / "data/dpo_health_curated_v2/fold1/dpo_health_qwen3.5-9b.jsonl"
    assert DPO.DEFAULT_DATA == expected
    rows = DPO.read_pairs(expected)
    assert len(rows) == 5
    assert max(len(r["prompt"]) for r in rows) == 7
    original = [json.loads(line) for line in expected.read_text().splitlines()]
    split = json.loads((ROOT / "data/dpo_health_split.json").read_text())
    assert {r["case_id"] for r in original} <= set(split["heldout"])  # Fold 1 swaps halves.
    frozen = json.loads((expected.parents[1] / "FREEZE.json").read_text())
    assert hashlib.sha256(expected.read_bytes()).hexdigest() in frozen["files_sha256"].values()


def test_deduplicate_and_reject_reversed_labels(tmp_path):
    path = write_pairs(tmp_path / "pairs.jsonl", [{**pair(), "metadata": "ignore"}, pair()])
    assert DPO.read_pairs(path) == [pair()]
    opposite = pair()
    opposite["chosen"], opposite["rejected"] = opposite["rejected"], opposite["chosen"]
    write_pairs(path, [pair(), opposite])
    with pytest.raises(ValueError, match="pairs.jsonl:2:.*contradicts"):
        DPO.read_pairs(path)


@pytest.mark.parametrize(
    "row",
    [
        {},
        [],
        {**pair(), "chosen": []},
        {**pair(), "chosen": ["bad schema"]},
        {**pair(), "rejected": [{"role": "user", "content": "bad"}]},
        {**pair(), "chosen": pair()["rejected"]},
    ],
)
def test_invalid_pairs_have_source_line_numbers(tmp_path, row):
    path = write_pairs(tmp_path / "pairs.jsonl", [pair(), row])
    with pytest.raises(ValueError, match="pairs.jsonl:2:"):
        DPO.read_pairs(path)


def test_empty_data_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="no preference pairs"):
        DPO.read_pairs(write_pairs(tmp_path / "pairs.jsonl", []))


def test_multi_turn_history_and_response_only_mask():
    row = pair()
    row["prompt"] = [
        {"role": "system", "content": "context"},
        {"role": "user", "content": "previous question"},
        {"role": "assistant", "content": "previous answer"},
        *row["prompt"],
    ]
    tok = ChatTokenizer()
    result = DPO.encode_pairs([row], tok, 4096)[0]
    prefix = tok.apply_chat_template(
        row["prompt"],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=False,
        enable_thinking=False,
    )
    for key in ("chosen", "rejected"):
        assert result[key][: len(prefix)] == prefix
        assert result[key + "_prompt_length"] == len(prefix)
        assert bytes(result[key][len(prefix) :]).decode() == row[key][0]["content"] + "<end>"


def test_overlength_pairs_are_removed_without_truncation():
    long = pair(1)
    long["chosen"][0]["content"] *= 100
    tok = ChatTokenizer()
    assert DPO.encode_pairs([pair(), long], tok, 80) == DPO.encode_pairs([pair()], tok, 80)
    with pytest.raises(ValueError, match="No complete pairs fit"):
        DPO.encode_pairs([long], tok, 80)


def test_generation_prefix_mismatch_is_rejected():
    class BrokenTemplate(ChatTokenizer):
        def apply_chat_template(self, messages, add_generation_prompt=False, **kwargs):
            result = super().apply_chat_template(messages, add_generation_prompt, **kwargs)
            return result + [1] if add_generation_prompt else result

    with pytest.raises(ValueError, match="generation prompt prefix"):
        DPO.encode_pairs([pair()], BrokenTemplate(), 4096)


def test_tokenization_must_preserve_preference():
    class CollapsingTokenizer(ChatTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            messages = copy.deepcopy(messages)
            if messages[-1]["role"] == "assistant":
                messages[-1]["content"] = "same"
            return super().apply_chat_template(messages, **kwargs)

    with pytest.raises(ValueError, match="identical after tokenization"):
        DPO.encode_pairs([pair()], CollapsingTokenizer(), 4096)


@pytest.mark.parametrize(
    "arguments",
    [
        ["--epochs", "0"],
        ["--iters", "0"],
        ["--iters", "-1"],
        ["--lr", "nan"],
        ["--lr", "inf"],
        ["--beta", "0"],
        ["--max-length", "0"],
        ["--grad-accum", "0"],
    ],
)
def test_invalid_cli_arguments(arguments):
    with pytest.raises(SystemExit) as error:
        DPO.main(arguments)
    assert error.value.code == 2


def test_existing_output_is_protected(tmp_path):
    marker = tmp_path / "keep.txt"
    marker.write_text("existing run")
    with pytest.raises(ValueError, match="Output is not empty"):
        DPO.main(["--out", str(tmp_path)])
    assert marker.read_text() == "existing run"


def test_defaults_resolve_independently_of_cwd(tmp_path, monkeypatch):
    class ObservedDefault(Exception):
        pass

    def read(path):
        assert Path(path) == DPO.DEFAULT_DATA
        raise ObservedDefault

    monkeypatch.setattr(DPO, "read_pairs", read)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ObservedDefault):
        DPO.main([])


def test_one_prompt_cannot_be_split(tmp_path):
    path = write_pairs(tmp_path / "pairs.jsonl", [pair()])
    with pytest.raises(ValueError, match="two distinct prompts"):
        DPO.main(["--data", str(path), "--out", str(tmp_path / "run")])


def test_cli_help_needs_no_mlx_device(tmp_path):
    result = subprocess.run(
        [sys.executable, str(ROOT / "dpo/DPO.py"), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "--data" in result.stdout and "--iters" in result.stdout


@pytest.fixture
def tiny_model(tmp_path):
    if sys.platform != "darwin" or importlib.util.find_spec("mlx") is None:
        pytest.skip("Native MLX training requires an Apple Silicon Mac with MLX installed")
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.models.qwen3_5 import Model, ModelArgs
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast

    rows = DPO.read_pairs(DPO.DEFAULT_DATA)
    special = ["[UNK]", "[PAD]", "[EOS]", "<system>", "<user>", "<assistant>"]
    words = special + sorted(
        {w for r in rows for messages in r.values() for m in messages for w in m["content"].split()}
        - set(special)
    )
    backend = Tokenizer(WordLevel(dict(zip(words, range(len(words)), strict=True)), "[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        eos_token="[EOS]",
    )
    tok.chat_template = (
        "{% for m in messages %}{{ '<' + m['role'] + '> ' + m['content'] + ' [EOS] ' }}"
        "{% endfor %}{% if add_generation_prompt %}{{ '<assistant> ' }}{% endif %}"
    )
    path = tmp_path / "tiny-qwen3.5"
    path.mkdir()
    tok.save_pretrained(path)
    text = {
        "model_type": "qwen3_5_text",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "linear_num_value_heads": 4,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "full_attention_interval": 2,
        "vocab_size": math.ceil(len(words) / 64) * 64,
        "tie_word_embeddings": True,
    }
    config = {"model_type": "qwen3_5", "text_config": text}
    mx.random.seed(123)
    model = Model(ModelArgs.from_dict(config))
    mx.save_safetensors(str(path / "model.safetensors"), dict(tree_flatten(model.parameters())))
    (path / "config.json").write_text(json.dumps(config))
    layer_type, original_call = type(model.layers[0]), type(model.layers[0]).__call__
    yield path
    layer_type.__call__ = original_call


@pytest.mark.parametrize("prequantized,accumulation", [(False, 1), (True, 2)])
def test_native_mlx_train_reference_export_and_reload(
    tmp_path,
    tiny_model,
    monkeypatch,
    prequantized,
    accumulation,
):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm import utils
    from mlx_lm.tuner.utils import load_adapters
    from mlx_lm_lora.trainer import dpo_trainer

    real_load, real_train = utils.load, dpo_trainer.train_dpo
    real_batches = dpo_trainer.iterate_dpo_batches
    if prequantized:
        base, tok, cfg = real_load(str(tiny_model), return_config=True)
        base, cfg = utils.quantize_model(base, cfg, group_size=64, bits=4)
        mx.save_safetensors(
            str(tiny_model / "model.safetensors"), dict(tree_flatten(base.parameters()))
        )
        (tiny_model / "config.json").write_text(json.dumps(cfg))
    source_hash = hashlib.sha256((tiny_model / "model.safetensors").read_bytes()).hexdigest()
    observed = {}
    iterations = 8 if prequantized else 4

    def recording_batches(*args, **kwargs):
        for batch in real_batches(*args, **kwargs):
            if kwargs.get("train"):
                observed.setdefault("order", []).append(tuple(batch[0][0].tolist()))
            yield batch

    def local_load(model, **kwargs):
        assert model == "Qwen/Qwen3.5-9B"  # Check the actual CLI default without downloading.
        return real_load(str(tiny_model), **kwargs)

    def inspect_training(**kwargs):
        model, ref, opt = kwargs["model"], kwargs["ref_model"], kwargs["optimizer"]
        initial = json.loads((out / "evaluation.json").read_text())
        assert initial["before"]["optimizer_steps"] == 0 and "after" not in initial
        assert not ref.training and not tree_flatten(ref.trainable_parameters())
        assert len(kwargs["train_dataset"]) == 4 and len(kwargs["val_dataset"]) == 1
        observed["expected"] = {
            tuple(r["chosen"] + [0] * max(0, len(r["rejected"]) - len(r["chosen"])))
            for r in kwargs["train_dataset"]
        }
        import numpy as np

        sorted_rows = sorted(kwargs["train_dataset"], key=lambda r: len(r["chosen"]))
        observed["seed0_order"] = [
            tuple(r["chosen"] + [0] * max(0, len(r["rejected"]) - len(r["chosen"])))
            for i in np.random.RandomState(0).permutation(4) for r in [sorted_rows[i]]
        ]
        trainable = dict(tree_flatten(model.trainable_parameters()))
        assert trainable and all(k.endswith((".lora_a", ".lora_b")) for k in trainable)
        assert any(getattr(m, "bits", None) == 4 for _, m in ref.named_modules())
        base = {k: mx.array(v) for k, v in tree_flatten(model.parameters()) if k not in trainable}
        reference = {k: mx.array(v) for k, v in tree_flatten(ref.parameters())}
        before = {k: mx.array(v) for k, v in trainable.items()}
        mx.eval(base, reference, before)
        probe = mx.array([[3, 4, 5]])
        reference_logits = ref(probe)
        assert mx.array_equal(model.eval()(probe), reference_logits).item()
        mx.eval(reference_logits)
        real_train(**kwargs)
        assert opt.step.item() == iterations // accumulation
        assert mx.array_equal(ref(probe), reference_logits).item()
        assert all(
            mx.array_equal(v, dict(tree_flatten(ref.parameters()))[k]).item()
            for k, v in reference.items()
        )
        assert all(
            mx.array_equal(v, dict(tree_flatten(model.parameters()))[k]).item()
            for k, v in base.items()
        )
        assert any(
            not mx.array_equal(v, dict(tree_flatten(model.trainable_parameters()))[k]).item()
            for k, v in before.items()
        )
        model.eval()
        observed["logits"] = model(mx.array([[3, 4, 5]])).tolist()

    monkeypatch.setattr(utils, "load", local_load)
    monkeypatch.setattr(dpo_trainer, "train_dpo", inspect_training)
    monkeypatch.setattr(dpo_trainer, "iterate_dpo_batches", recording_batches)
    out = tmp_path / "run"
    arguments = ["--out", str(out), "--grad-accum", str(accumulation)]
    if prequantized:
        arguments += ["--iters", str(iterations)]
    DPO.main(arguments)
    assert dpo_trainer.iterate_dpo_batches is recording_batches
    assert len(observed["order"]) == iterations
    assert observed["order"][:4] == observed["seed0_order"]
    for start in range(0, iterations, 4):
        assert set(observed["order"][start : start + 4]) == observed["expected"]
    if not prequantized:
        assert (out / "0000004_adapters.safetensors").exists()
    cfg = json.loads((out / "adapter_config.json").read_text())
    assert cfg["seed"] == 0
    assert cfg["lora_parameters"] == {"rank": 16, "scale": 2.0, "dropout": 0.05}
    assert cfg["num_layers"] == -1 and cfg["train_mode"] == "dpo"
    splits = json.loads((out / "split.json").read_text())
    assert not {json.dumps(r["prompt"]) for r in splits["train"]} & {
        json.dumps(r["prompt"]) for r in splits["valid"]
    }
    metrics = json.loads((out / "metrics.json").read_text())
    assert len(metrics["train"]) == iterations and metrics["valid"]
    assert all(math.isfinite(m["train_loss"]) for m in metrics["train"])
    assert all(math.isfinite(m["val_loss"]) for m in metrics["valid"])
    assert all(m["timing"] == "before_update" for m in metrics["valid"])
    assert all(m["optimizer_steps"] == (m["iteration"] - 1) // accumulation
               for m in metrics["valid"])
    evaluation = json.loads((out / "evaluation.json").read_text())
    assert evaluation["after"]["optimizer_steps"] == iterations // accumulation
    for phase in ("before", "after"):
        for split, count in (("train", 4), ("valid", 1)):
            values = evaluation[phase][split]
            assert values["pairs"] == count and math.isfinite(values["loss"])
            assert values["completion_tokens"] > 0
    assert evaluation["before"]["train"]["loss"] == pytest.approx(math.log(2), abs=1e-6)
    assert evaluation["before"]["valid"]["margins"] == 0
    assert (
        hashlib.sha256((tiny_model / "model.safetensors").read_bytes()).hexdigest() == source_hash
    )
    weights = mx.load(str(out / "adapters.safetensors"))
    assert any(mx.any(v != 0).item() for k, v in weights.items() if k.endswith(".lora_b"))
    reloaded, tok, cfg = real_load(str(tiny_model), return_config=True)
    if not cfg.get("quantization"):
        reloaded, _ = utils.quantize_model(reloaded, cfg, group_size=64, bits=4)
    reloaded = load_adapters(reloaded, str(out)).eval()
    assert mx.allclose(
        reloaded(mx.array([[3, 4, 5]])),
        mx.array(observed["logits"]),
        atol=1e-5,
    ).item()
    assert tok.chat_template and (out / "tokenizer_config.json").exists()


@pytest.mark.parametrize("training,fail", [(True, False), (False, True)])
def test_evaluation_preserves_random_streams_and_mode(tiny_model, monkeypatch, training, fail):
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np
    from mlx_lm_lora.trainer import dpo_trainer

    model = nn.Linear(2, 2).train(training)
    mx.random.seed(7)
    mx.eval(mx.random.uniform(shape=(3,)))  # Restore an advanced key, not just a seed.
    np.random.seed(7)
    np.random.random(3)
    expected_mlx = [v.tolist() for v in mx.random.state]
    expected_numpy = np.random.get_state()

    def consuming_evaluation(**kwargs):
        model.eval()
        mx.eval(mx.random.uniform(shape=(3,)))
        np.random.random(3)
        if fail:
            raise RuntimeError("evaluation failed")
        return 0.69, [0.0, 0.0], mx.array(12), {"margins": 0.0}

    monkeypatch.setattr(dpo_trainer, "evaluate_dpo", consuming_evaluation)
    if fail:
        with pytest.raises(RuntimeError, match="evaluation failed"):
            DPO.evaluate_pairs(model, None, [pair()], 0.1, 4096)
    else:
        assert DPO.evaluate_pairs(model, None, [pair()], 0.1, 4096)["pairs"] == 1
    assert model.training is training
    assert [v.tolist() for v in mx.random.state] == expected_mlx
    actual_numpy = np.random.get_state()
    assert actual_numpy[0] == expected_numpy[0]
    assert np.array_equal(actual_numpy[1], expected_numpy[1])
    assert actual_numpy[2:] == expected_numpy[2:]


def test_accumulation_cannot_silently_skip_updates(tmp_path, tiny_model, monkeypatch):
    from mlx_lm import utils

    original = utils.load
    monkeypatch.setattr(utils, "load", lambda *a, **kw: original(str(tiny_model), **kw))
    with pytest.raises(ValueError, match="divisible"):
        DPO.main(["--out", str(tmp_path / "run"), "--iters", "2", "--grad-accum", "8"])
    assert not (tmp_path / "run").exists()
