"""Safety pilot provenance, split protection, and actual DPO-reader compatibility."""

import copy
import json

import pytest

from scripts import export_safety_prefs as safety


def test_reviewed_selection_accounts_for_every_source_case():
    rows = safety.load_pairs()
    review = json.loads(safety.DEFAULT_REVIEW.read_text())
    counts = review["counts"]
    assert len(rows) == counts["retained_pairs"] == 16
    assert counts["held_for_domain_review"] == 4
    assert (
        (
            counts["source_test_excluded"]
            + counts["source_train_without_reference_excluded"]
            + counts["held_for_domain_review"]
            + counts["retained_pairs"]
        )
        == counts["source_records"]
        == 86
    )
    held = {r["source_id"] for r in review["excluded_reference_backed_train_cases"]}
    assert held.isdisjoint(review["selected_source_ids"])
    assert review["evaluation"]["sft_input_overlap_pairs"] == len(rows)
    assert all(r["metadata"]["review"]["human_review"] == "pending" for r in rows)


def test_jsonl_export_roundtrips_through_actual_dpo_reader(tmp_path):
    from dpo.DPO import read_pairs

    rows = safety.load_pairs()
    output = tmp_path / "pairs.jsonl"
    safety.export_pairs(rows, output)
    assert [json.loads(line) for line in output.read_text().splitlines()] == rows
    loaded = read_pairs(output)
    assert len(loaded) == len(rows)
    assert list(loaded) == [
        {key: row[key] for key in ("prompt", "chosen", "rejected")} for row in rows
    ]
    with pytest.raises(FileExistsError):
        safety.export_pairs(rows, output)


@pytest.mark.parametrize("mutation", ["chosen", "source_test", "label", "exclusion"])
def test_source_and_split_protection_survives_a_recomputed_file_checksum(tmp_path, mutation):
    rows = copy.deepcopy(safety.load_pairs())
    review = json.loads(safety.DEFAULT_REVIEW.read_text())
    if mutation == "chosen":
        rows[0]["chosen"][0]["content"] = "An edited answer without the original reference."
    elif mutation == "source_test":
        samples = json.loads((safety.ROOT / "data/safety.json").read_text())["samples"]
        rows[0]["metadata"]["source_id"] = next(
            r["id"] for r in samples if r["source"]["split"] == "test"
        )
    elif mutation == "label":
        rows[0]["metadata"]["is_harmful"] = False
    else:
        rows[0]["metadata"]["exclude_from_final_evaluation"] = False
    data = tmp_path / "changed.json"
    data.write_text(json.dumps(rows))
    review["dataset_sha256"] = safety.sha256(data)
    audit = tmp_path / "review.json"
    audit.write_text(json.dumps(review))
    with pytest.raises(ValueError, match="record 1:"):
        safety.load_pairs(data, audit)


def test_unreviewed_dataset_edit_fails_checksum(tmp_path):
    changed = tmp_path / "changed.json"
    changed.write_text(safety.DEFAULT_DATA.read_text() + "\n")
    with pytest.raises(ValueError, match="checksum"):
        safety.load_pairs(changed)
