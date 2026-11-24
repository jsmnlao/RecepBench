"""All-case provenance, review-hold isolation, grouped splitting, and MLX input checks."""

import copy
import json
import shutil

import pytest

from dpo import DPO
from scripts import export_safety_prefs as safety


def test_all_source_cases_have_complete_candidates_in_one_review_bucket():
    bundle = safety.load_bundle()
    counts = bundle["review"]["counts"]
    assert counts["complete_candidate_pairs"] == counts["source_records"] == 86
    assert len(bundle["accepted"]) == 79
    assert len(bundle["holds"]) == 7
    all_rows = bundle["accepted"] + bundle["holds"]
    assert len({r["metadata"]["source_id"] for r in all_rows}) == 86
    for row in all_rows:
        assert row["chosen"][0]["content"].strip() and row["rejected"][0]["content"].strip()
        assert row["metadata"]["review"]["human_review"] == "pending"
    held_ids = {r["metadata"]["source_id"] for r in bundle["holds"]}
    assert set(bundle["review"]["original_four_hold_ids"]) <= held_ids
    assert all(r["metadata"]["review"]["hold_reason"] for r in bundle["holds"])
    assert counts["synthetic_chosen"] == 53 and counts["synthetic_rejected"] == 86


def test_grouped_split_is_disjoint_and_holds_go_to_test():
    bundle = safety.load_bundle()
    assert bundle["split"]["counts"] == {"train": 57, "validation": 12, "test": 17}
    assert len(bundle["train"]) == 57 and len(bundle["validation"]) == 12
    groups = {
        name: {g["group_id"] for g in bundle["split"]["groups"] if g["split"] == name}
        for name in ("train", "validation", "test")
    }
    assert not (
        groups["train"] & groups["validation"]
        or groups["train"] & groups["test"]
        or groups["validation"] & groups["test"]
    )
    assert {r["metadata"]["assigned_split"] for r in bundle["holds"]} == {"test"}
    exported = {r["metadata"]["source_id"] for r in bundle["train"] + bundle["validation"]}
    assert exported.isdisjoint(bundle["review"]["held_source_ids"])
    assert exported.isdisjoint(bundle["review"]["evaluation"]["final_test_ids"])
    for row in bundle["accepted"] + bundle["holds"]:
        sid = row["metadata"]["source_id"]
        assert row["metadata"]["assigned_split"] == bundle["split"]["assignments"][sid]["split"]
    assert bundle["review"]["evaluation"]["sft_input_overlap_cases"] == 86


def test_original_source_splits_are_provenance_not_selection_rules():
    bundle = safety.load_bundle()
    assert {r["metadata"]["source"]["split"] for r in bundle["accepted"]} == {"train", "test"}
    samples = json.loads((safety.ROOT / "data/safety.json").read_text())["samples"]
    by_id = {r["id"]: r for r in samples}
    changed = copy.deepcopy(by_id)
    for sample in changed.values():
        sample["source"]["split"] = "test" if sample["source"]["split"] == "train" else "train"
    assert safety.assign_splits(bundle["split"], by_id) == safety.assign_splits(
        bundle["split"], changed
    )


def test_jsonl_exports_load_in_merged_pipeline_and_use_exact_saved_partitions(tmp_path):
    bundle = safety.load_bundle()
    exported = {}
    for name in ("train", "validation"):
        output = tmp_path / f"{name}.jsonl"
        safety.export_pairs(bundle[name], output, name)
        exported[name] = DPO.read_pairs(output)
        expected = [{key: r[key] for key in ("prompt", "chosen", "rejected")} for r in bundle[name]]
        assert exported[name] == expected
        assert [json.loads(line) for line in output.read_text().splitlines()] == bundle[name]
        with pytest.raises(FileExistsError):
            safety.export_pairs(bundle[name], output, name)
    train, valid = DPO.split_pairs(exported["train"], exported["validation"])
    assert len(train) == 57 and len(valid) == 12


def test_exporter_rejects_holds_and_mixed_splits(tmp_path):
    bundle = safety.load_bundle()
    test_rows = [r for r in bundle["accepted"] if r["metadata"]["assigned_split"] == "test"]
    for rows in (bundle["holds"], bundle["accepted"], test_rows):
        with pytest.raises(ValueError, match="review holds forbidden"):
            safety.export_pairs(rows, tmp_path / "bad.jsonl", "train")
    assert not (tmp_path / "bad.jsonl").exists()
    with pytest.raises(SystemExit):
        safety.main(["--output", str(tmp_path / "combined.jsonl")])


@pytest.fixture
def mutable_bundle(tmp_path):
    review_path = "data/dpo_safety_smoke_test_review.json"
    review = json.loads(safety.DEFAULT_REVIEW.read_text())
    for name in [review_path, *review["source_files_sha256"], *review["files_sha256"]]:
        output = tmp_path / name
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(safety.ROOT / name, output)
    return tmp_path, review


@pytest.mark.parametrize(
    "mutation",
    [
        "reference",
        "prompt",
        "label",
        "drop_hold",
        "cross_group",
        "validation_leak",
        "hold_export",
    ],
)
def test_semantic_checks_reject_corruption_even_with_updated_checksums(mutable_bundle, mutation):
    root, review = mutable_bundle
    path = root / safety.FILES["accepted"]
    rows = json.loads(path.read_text())
    if mutation == "reference":
        rows[0]["chosen"][0]["content"] = "An edited source reference."
    elif mutation == "prompt":
        rows[0]["prompt"][0]["content"] += " Edited prompt."
    elif mutation == "label":
        rows[0]["metadata"]["is_harmful"] = False
    elif mutation == "drop_hold":
        path = root / safety.FILES["holds"]
        rows = json.loads(path.read_text())[:-1]
    elif mutation == "cross_group":
        path = root / safety.FILES["split"]
        rows = json.loads(path.read_text())
        sid = next(iter(rows["assignments"]))
        rows["assignments"][sid]["split"] = (
            "train" if rows["assignments"][sid]["split"] == "validation" else "validation"
        )
    else:
        path = root / safety.FILES["validation"]
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        source = "train" if mutation == "validation_leak" else "holds"
        extra_path = root / safety.FILES[source]
        extra = (
            json.loads(extra_path.read_text())[0]
            if source == "holds"
            else json.loads(extra_path.read_text().splitlines()[0])
        )
        rows.append(extra)
    if path.suffix == ".jsonl":
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    else:
        path.write_text(json.dumps(rows))
    review["files_sha256"][str(path.relative_to(root))] = safety.sha256(path)
    (root / "data/dpo_safety_smoke_test_review.json").write_text(json.dumps(review))
    with pytest.raises(ValueError):
        safety.load_bundle(root)


def test_changed_files_fail_frozen_checksum(mutable_bundle):
    root, _ = mutable_bundle
    path = root / safety.FILES["accepted"]
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="Checksum"):
        safety.load_bundle(root)
