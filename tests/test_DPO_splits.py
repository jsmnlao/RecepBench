"""Explicit validation inputs must be respected before any MLX/model initialization."""

import json

import pytest

from dpo import DPO


def pair(index):
    return {
        "prompt": [{"role": "user", "content": f"question {index}"}],
        "chosen": [{"role": "assistant", "content": "A useful answer."}],
        "rejected": [{"role": "assistant", "content": "A worse answer."}],
    }


@pytest.mark.parametrize("seed", [0, 42])
def test_explicit_validation_is_preserved_without_an_additional_split(seed):
    train, valid = [pair(i) for i in range(8)], [pair(8), pair(9)]
    assert DPO.split_pairs(train, valid, seed) == [train, valid]
    assert DPO.split_pairs([pair(0)], [pair(1)], seed) == [[pair(0)], [pair(1)]]


def test_explicit_validation_rejects_shared_prompts_even_with_different_answers():
    overlap = pair(0)
    overlap["chosen"][0]["content"] = "Different completion, same prompt."
    with pytest.raises(ValueError, match="share prompts"):
        DPO.split_pairs([pair(0)], [overlap])


@pytest.mark.parametrize("train,valid", [([], [pair(0)]), ([pair(0)], [])])
def test_explicit_validation_requires_both_partitions(train, valid):
    with pytest.raises(ValueError, match="nonempty"):
        DPO.split_pairs(train, valid)


def test_default_health_behavior_still_uses_its_internal_validation():
    rows = DPO.read_pairs(DPO.DEFAULT_DATA)
    train, valid = DPO.split_pairs(rows)
    assert len(train) == 4 and len(valid) == 1
    reversed_train, reversed_valid = DPO.split_pairs(list(reversed(rows)))
    for original, reversed_partition in ((train, reversed_train), (valid, reversed_valid)):
        assert {json.dumps(r, sort_keys=True) for r in original} == {
            json.dumps(r, sort_keys=True) for r in reversed_partition
        }
    assert {json.dumps(r["prompt"]) for r in train}.isdisjoint(
        json.dumps(r["prompt"]) for r in valid
    )


def test_cli_reads_the_supplied_validation_before_loading_mlx(tmp_path, monkeypatch):
    train_path, valid_path = tmp_path / "train.jsonl", tmp_path / "valid.jsonl"
    train_path.write_text(json.dumps(pair(0)) + "\n")
    valid_path.write_text(json.dumps(pair(1)) + "\n")

    class ObservedSplit(Exception):
        pass

    def inspect(rows, validation_rows, seed):
        assert rows == [pair(0)] and validation_rows == [pair(1)] and seed == 0
        raise ObservedSplit

    monkeypatch.setattr(DPO, "split_pairs", inspect)
    with pytest.raises(ObservedSplit):
        DPO.main(
            [
                "--data",
                str(train_path),
                "--validation-data",
                str(valid_path),
                "--out",
                str(tmp_path / "run"),
            ]
        )
    assert not (tmp_path / "run").exists()
