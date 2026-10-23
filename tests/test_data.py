import copy
import json

import pytest

from recepbench.data import prompt_id, read_pairs, split_pairs, write_pairs


def test_line_numbers_and_conflicting_preferences(tmp_path, pair):
    reversed_pair = {**pair, "chosen": pair["rejected"], "rejected": pair["chosen"]}
    path = tmp_path / "pairs.jsonl"
    write_pairs(path, [pair, reversed_pair])
    with pytest.raises(ValueError, match=r"pairs.jsonl:2: Preference contradicts"):
        read_pairs(path)
    path.write_text(json.dumps(pair) + '\n{"prompt": []}\n')
    with pytest.raises(ValueError, match=r"pairs.jsonl:2: prompt"):
        read_pairs(path)


def test_duplicates_and_grouped_reproducible_split(tmp_path, pair):
    pairs = []
    for i in range(10):
        example = copy.deepcopy(pair)
        example["prompt"][0]["content"] = f"question {i}"
        pairs.append(example)
        alternate = copy.deepcopy(example)
        alternate["chosen"][0]["content"] = "another good answer"
        pairs.append(alternate)
    path = tmp_path / "pairs.jsonl"
    write_pairs(path, [*pairs, pairs[0]])
    clean, report = read_pairs(path)
    assert report["duplicate_rows_removed"] == 1
    train, validation = split_pairs(clean, None, 0.2, 42)
    assert not {prompt_id(p) for p in train} & {prompt_id(p) for p in validation}
    assert (train, validation) == split_pairs(clean, None, 0.2, 42)
    assert len(train) + len(validation) == len(clean)
    with pytest.raises(ValueError, match="share"):
        split_pairs(train, [train[0]], 0.2, 42)
