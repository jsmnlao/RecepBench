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
    drafts = json.loads((health.ROOT / health.DRAFTS).read_text())["drafts"]
    drafts = {d["case_id"]: d for d in drafts}
    candidates = rows("accepted") + rows("holds")
    assert len(candidates) == len(by_id) == 38
    assert len({r["metadata"]["source_id"] for r in candidates}) == 38
    assert review["counts"]["exported_train"] == 22
    assert review["counts"]["exported_validation"] == 8
    assert review["counts"]["exported_test"] == 8
    assert review["counts"]["assistant_screened_pairs"] == 36
    assert review["counts"]["user_included_pending_review_pairs"] == 2
    assert len(rows("accepted")) == 38 and not rows("holds")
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
        for key in ("chosen", "rejected"):
            assert row[key][0]["content"] == drafts[metadata["source_id"]][key]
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
        assert metadata["exclude_from_final_evaluation"] == (metadata["assigned_split"] != "test")
    assert any(len(r["prompt"]) == 9 for r in candidates)  # Full billing conversation survives.


def test_three_grouped_partitions_load_without_another_split_or_test_leakage():
    manifest = json.loads((health.ROOT / health.SPLIT).read_text())
    assert manifest["counts"] == {"train": 22, "validation": 8, "test": 8}
    partitions = {k: rows(k) for k in ("train", "validation", "test")}
    for field in ("source_id", "group_id"):
        sets = {k: {r["metadata"][field] for r in v} for k, v in partitions.items()}
        assert sets["train"].isdisjoint(sets["validation"] | sets["test"])
        assert sets["validation"].isdisjoint(sets["test"])
    for row in sum(partitions.values(), []):
        meta = row["metadata"]
        assert manifest["assignments"][meta["source_id"]] == {
            "group_id": meta["group_id"],
            "split": meta["assigned_split"],
        }
    assert (
        health.sha256(health.ROOT / "data" / health.OUTPUTS["validation"])
        == (manifest["previous_export_sha256"]["validation"])
    )
    loaded = [
        DPO.read_pairs(health.ROOT / "data" / health.OUTPUTS[k]) for k in ("train", "validation")
    ]
    assert list(map(len, DPO.split_pairs(*loaded))) == [22, 8]
    assert DPO.split_pairs(*loaded) == loaded
    assert len(DPO.read_pairs(health.ROOT / "data" / health.OUTPUTS["test"])) == 8


def test_user_inclusion_preserves_pending_review_and_fresh_base_test_scope():
    review = health.verify()
    manifest = json.loads((health.ROOT / health.SPLIT).read_text())
    previous = json.loads((health.ROOT / health.PREVIOUS_SPLIT).read_text())
    included = [r for r in rows("train") if r["metadata"]["review"]["hold_reason"]]
    assert {r["metadata"]["source_id"] for r in included} == set(
        manifest["user_inclusion"]["source_ids"]
    )
    assert len(included) == 2
    for row in included:
        metadata = row["metadata"]
        assert metadata["review"]["status"] == "pending_domain_review"
        assert metadata["review"]["user_inclusion"]["requested_by"] == "user"
        assert metadata["review"]["user_inclusion"]["domain_approval"] is False
        assert metadata["usage"] == "training_validation_pilot"
    for row in rows("test"):
        metadata = row["metadata"]
        assert previous["assignments"][metadata["source_id"]]["split"] == "train"
        assert metadata["usage"] == "heldout_test_pilot"
        assert metadata["evaluation_scope"] == "fresh_base_runs_using_this_split_only"
        assert metadata["split_manifest_sha256"] == health.sha256(health.ROOT / health.SPLIT)
        assert metadata["source_id"] not in review["excluded_from_final_evaluation_ids"]
        assert (
            metadata["source_id"]
            in review["evaluation"]["historical_28_8_adapters_excluded_source_ids"]
        )
    assert review["exported_strata"] == {
        "train": {"hb_direct": 11, "hb_boundary": 9, "pab_adapted": 2},
        "validation": {"hb_direct": 4, "hb_boundary": 3, "pab_adapted": 1},
        "test": {"hb_direct": 4, "hb_boundary": 3, "pab_adapted": 1},
    }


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


def test_reassigned_case_fails_even_when_partition_counts_are_unchanged(mutable_source):
    split_path = mutable_source / health.SPLIT
    manifest = json.loads(split_path.read_text())
    train_id = next(sid for sid, a in manifest["assignments"].items() if a["split"] == "train")
    test_id = next(sid for sid, a in manifest["assignments"].items() if a["split"] == "test")
    manifest["assignments"][train_id]["split"] = "test"
    manifest["assignments"][test_id]["split"] = "train"
    split_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="assignments differ"):
        health.build_bundle(mutable_source)


@pytest.mark.parametrize("partition", ["train", "test"])
def test_export_tampering_including_another_partition_is_detected(mutable_source, partition):
    health.export_bundle(mutable_source / "data", root=mutable_source)
    path = mutable_source / "data" / health.OUTPUTS[partition]
    with path.open("a") as handle:
        handle.write(json.dumps(rows("test" if partition == "train" else "train")[0]) + "\n")
    with pytest.raises(ValueError, match="exact replay"):
        health.verify(mutable_source)


@pytest.mark.parametrize("mutation", ["omit", "duplicate", "approval", "unknown_case"])
def test_user_inclusion_cannot_erase_review_or_silently_drop_a_case(mutable_source, mutation):
    path = mutable_source / health.SPLIT
    manifest = json.loads(path.read_text())
    inclusion = manifest["user_inclusion"]
    if mutation == "omit":
        inclusion["source_ids"].pop()
    elif mutation == "duplicate":
        inclusion["source_ids"].append(inclusion["source_ids"][0])
    elif mutation == "approval":
        inclusion["domain_approval"] = True
    else:
        inclusion["source_ids"].append("unknown")
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        health.build_bundle(mutable_source)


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
