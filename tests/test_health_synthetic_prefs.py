"""Source preservation, frozen group assignment, review isolation, and DPO input checks."""

import copy
import json
import shutil

import pytest

from dpo import DPO
from scripts import build_health_synthetic_prefs as health


def rows(name):
    path = health.ROOT / "data" / health.OUTPUTS[name]
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines()]
    return json.loads(path.read_text())


def test_every_case_has_a_complete_source_preserving_pair_in_one_review_bucket():
    review = health.verify()
    source = json.loads((health.ROOT / "data/health.json").read_text())["cases"]
    by_id = {c["case_id"]: c for c in source}
    candidates = rows("accepted") + rows("holds")
    assert len(candidates) == len(by_id) == 38
    assert len({r["metadata"]["source_id"] for r in candidates}) == 38
    assert review["counts"]["exported_train"] == 28
    assert review["counts"]["exported_validation"] == 8
    assert len(rows("accepted")) == 36 and len(rows("holds")) == 2
    for row in candidates:
        metadata = row["metadata"]
        case = by_id[metadata["source_id"]]
        if case["source"]["dataset"] == "HealthBench":
            assert row["prompt"] == case["original_prompt"]
            assert metadata["source_rubric_count"] > 0
            assert metadata["prompt_type"] == "original_healthbench"
        else:
            assert row["prompt"] == [
                {"role": "user", "content": case["adapted_prompt"]["user_message"]}
            ]
            assert metadata["source_rubric_count"] == 0
            assert metadata["source_rubric_record_sha256"] is None
            assert metadata["prompt_type"] == "project_adapted_pab"
        assert len(row["chosen"]) == len(row["rejected"]) == 1
        assert row["chosen"][0]["content"].strip() != row["rejected"][0]["content"].strip()
        assert (
            metadata["chosen_origin"]
            == metadata["rejected_origin"]
            == "assistant_authored_synthetic"
        )
        assert metadata["target_model_sampled"] is metadata["judge_scored"] is False
        assert (
            metadata["review"]["human_review"] == metadata["review"]["domain_review"] == "pending"
        )
        assert metadata["exclude_from_final_evaluation"] is True
    assert any(len(r["prompt"]) == 9 for r in candidates)  # Full billing conversation survives.


def test_grouped_partitions_preserve_holds_and_load_without_another_split():
    manifest = json.loads((health.ROOT / health.SPLIT).read_text())
    assert manifest["counts"] == {"train": 30, "validation": 8}
    train, valid = rows("train"), rows("validation")
    train_groups = {r["metadata"]["group_id"] for r in train}
    assert train_groups.isdisjoint(r["metadata"]["group_id"] for r in valid)
    all_ids = {r["metadata"]["source_id"] for r in train + valid}
    held = rows("holds")
    assert all_ids.isdisjoint(r["metadata"]["source_id"] for r in held)
    for row in train + valid + held:
        meta = row["metadata"]
        assert manifest["assignments"][meta["source_id"]] == {
            "group_id": meta["group_id"],
            "split": meta["assigned_split"],
        }
    assert all(r["metadata"]["review"]["hold_reason"] for r in held)
    assert all(r["metadata"]["usage"] == "review_only" for r in held)
    loaded = [
        DPO.read_pairs(health.ROOT / "data" / health.OUTPUTS[k]) for k in ("train", "validation")
    ]
    assert list(map(len, DPO.split_pairs(*loaded))) == [28, 8]
    assert DPO.split_pairs(*loaded) == loaded


def test_replay_is_byte_exact_and_refuses_overwrites(tmp_path):
    health.export_bundle(tmp_path)
    for name in health.OUTPUTS.values():
        assert (tmp_path / name).read_bytes() == (health.ROOT / "data" / name).read_bytes()
    with pytest.raises(FileExistsError):
        health.export_bundle(tmp_path)


@pytest.fixture
def mutable_source(tmp_path):
    review = health.verify()
    for relative in review["source_files_sha256"]:
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(health.ROOT / relative, destination)
    return tmp_path


@pytest.mark.parametrize(
    "mutation", ["missing", "duplicate", "empty", "identical", "ratio", "origin"]
)
def test_invalid_or_unbound_drafts_cannot_be_exported(mutable_source, mutation):
    path = mutable_source / health.DRAFTS
    authored = json.loads(path.read_text())
    if mutation == "missing":
        authored["drafts"].pop()
    elif mutation == "duplicate":
        authored["drafts"].append(copy.deepcopy(authored["drafts"][0]))
    elif mutation == "origin":
        authored["author"] = "Unknown generator"
    else:
        draft = authored["drafts"][0]
        draft["chosen"] = {"empty": " ", "identical": draft["rejected"], "ratio": "One."}[mutation]
    path.write_text(json.dumps(authored))
    with pytest.raises(ValueError):
        health.build_bundle(mutable_source)


def test_reassigned_group_fails_even_when_draft_split_hash_is_updated(
    mutable_source,
):
    split_path = mutable_source / health.SPLIT
    manifest = json.loads(split_path.read_text())
    sid = next(iter(manifest["assignments"]))
    manifest["assignments"][sid]["split"] = "validation"
    split_path.write_text(json.dumps(manifest))
    path = mutable_source / health.DRAFTS
    authored = json.loads(path.read_text())
    authored["split_sha256"] = health.sha256(split_path)
    path.write_text(json.dumps(authored))
    with pytest.raises(ValueError, match="assignments differ"):
        health.build_bundle(mutable_source)


def test_export_tampering_including_a_review_hold_is_detected(mutable_source):
    health.export_bundle(mutable_source / "data", root=mutable_source)
    path = mutable_source / "data" / health.OUTPUTS["train"]
    with path.open("a") as handle:
        handle.write(json.dumps(rows("holds")[0]) + "\n")
    with pytest.raises(ValueError, match="exact replay"):
        health.verify(mutable_source)


def test_source_edits_require_explicit_reauthoring(mutable_source):
    path = mutable_source / "data/health.json"
    source = json.loads(path.read_text())
    source["cases"][0]["original_prompt"][-1]["content"] += " Changed question."
    path.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="checksum differs"):
        health.build_bundle(mutable_source)


def test_legacy_fold_membership_is_only_provenance_and_legacy_default_is_unchanged():
    health.verify()
    assert (
        DPO.DEFAULT_DATA
        == health.ROOT / "data/dpo_health_curated_v2/fold1/dpo_health_qwen3.5-9b.jsonl"
    )
    assert list(map(len, DPO.split_pairs(DPO.read_pairs(DPO.DEFAULT_DATA)))) == [4, 1]
    all_rows = rows("accepted") + rows("holds")
    assert {r["metadata"]["legacy_fold0_assignment"] for r in all_rows} == {
        "train",
        "heldout",
        None,
    }
