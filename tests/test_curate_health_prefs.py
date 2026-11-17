"""Offline curation integrity, isolation, and frozen-output checks."""

import copy
import hashlib
import json
from types import SimpleNamespace

import pytest

from scripts import curate_health_prefs as curator
from scripts.build_health_prefs import (
    TARGET_MODELS,
    fingerprint,
    pair_samples,
    sample_seed,
    split_cases,
)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def write_lines(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(value) + "\n" for value in values))


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(curator, "ROOT", tmp_path)
    cases = [
        {
            "case_id": f"HB-{i}",
            "original_prompt": [{"role": "user", "content": f"question {i}"}],
            "front_desk_annotations": {"relevance": "direct", "category": "records"},
        }
        for i in range(4)
    ]
    split = split_cases(cases, 42)
    rubrics = {c["case_id"]: [{"criterion": "Helpful", "points": 1, "tags": []}] for c in cases}
    write(tmp_path / "data/health.json", {"cases": cases})
    write(tmp_path / "data/dpo_health_split.json", split)
    write(
        tmp_path / "data/rubrics.json",
        {"case_rubrics": [{"case_id": key, "rubrics": value} for key, value in rubrics.items()]},
    )
    decisions, sources = [], {}
    for fold in (0, 1):
        active = split if fold == 0 else {"train": split["heldout"], "heldout": split["train"]}
        samples = []
        for cid in active["train"]:
            for model in TARGET_MODELS:
                for index in range(8):
                    met = index >= 4
                    response = f"Response number {index}."
                    seed = sample_seed(42, cid, model, index)
                    samples.append(
                        {
                            "case_id": cid,
                            "model": model,
                            "seed": seed,
                            "response": response,
                            "score_raw": int(met),
                            "rubric_results": [
                                {
                                    "criterion_index": 0,
                                    "criterion": "Helpful",
                                    "points": 1,
                                    "tags": [],
                                    "probability_true": 0.9 if met else 0.1,
                                    "criteria_met": met,
                                    "awarded_points": int(met),
                                }
                            ],
                        }
                    )
                    decisions.append(
                        {
                            "fold": fold,
                            "case_id": cid,
                            "model": model,
                            "seed": seed,
                            "response_sha256": hashlib.sha256(response.encode()).hexdigest(),
                            "completion": "complete",
                        }
                    )
        folder = tmp_path / f"inputs/fold{fold}"
        path = folder / "dpo_health_samples.jsonl"
        write_lines(path, samples)
        sources[f"fold{fold}"] = curator.sha256(path)
        write(
            folder / "dpo_health_samples.meta.json",
            {
                "fold": fold,
                "split_seed": 42,
                "models": list(TARGET_MODELS),
                "case_ids": active["train"],
                "split": active,
                "temperature": 0.8,
                "think": False,
                "num_predict": 1024,
                "num_ctx": 8192,
                "judge_model": "autotrust-jev:9b",
                "judge_threshold": 0.5,
                "source_sha256": fingerprint({"cases": cases, "rubrics": rubrics}),
            },
        )
        for model in TARGET_MODELS:
            pairs, _ = pair_samples(
                [s for s in samples if s["model"] == model],
                {c["case_id"]: c for c in cases},
                set(active["train"]),
                set(active["heldout"]),
            )
            write_lines(folder / f"dpo_health_{model.replace(':', '-')}.jsonl", pairs)
    review = {"schema_version": 1, "source_sha256": sources, "decisions": decisions}
    write(tmp_path / "review.json", review)
    args = SimpleNamespace(
        inputs=tmp_path / "inputs", review=tmp_path / "review.json", output_dir=tmp_path / "curated"
    )
    return args, review, split


def test_curated_data_preserves_sources_is_loadable_and_freezes_outputs(fixture):
    from dpo.DPO import read_pairs

    args, _, split = fixture
    before = {p: curator.sha256(p) for p in args.inputs.rglob("*") if p.is_file()}
    reports, jobs = curator.curate(args)
    assert not jobs and sum(r["curated_pairs"] for r in reports) == 8
    for fold in (0, 1):
        heldout = set(split["heldout" if fold == 0 else "train"])
        for model in TARGET_MODELS:
            path = args.output_dir / f"fold{fold}/dpo_health_{model.replace(':', '-')}.jsonl"
            assert len(read_pairs(path)) == 2
            pairs = curator.read_jsonl(path)
            assert all(p["case_id"] not in heldout and p["model"] == model for p in pairs)
            assert all(p["length_ratio_words"] <= 2 for p in pairs)
    assert before == {p: curator.sha256(p) for p in before}
    curator.verify_freeze(args.output_dir)
    with pytest.raises(ValueError, match="frozen/nonempty"):
        curator.curate(args)
    summary = args.output_dir / "summary.json"
    summary.write_text("changed")
    with pytest.raises(ValueError, match="Frozen output changed"):
        curator.verify_freeze(args.output_dir)


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "hash", "cache"])
def test_review_cannot_be_incomplete_stale_or_tampered(fixture, mutation):
    args, review, _ = fixture
    altered = copy.deepcopy(review)
    if mutation == "missing":
        altered["decisions"].pop()
    elif mutation == "duplicate":
        altered["decisions"].append(altered["decisions"][0])
    elif mutation == "hash":
        altered["decisions"][0]["response_sha256"] = "wrong"
    else:
        altered["source_sha256"]["fold0"] = "wrong"
    write(args.review, altered)
    with pytest.raises(ValueError):
        curator.curate(args)
    assert not args.output_dir.exists()


def test_unresolved_case_produces_only_targeted_training_rerun(fixture):
    args, review, split = fixture
    cid = split["heldout"][0]  # Training in fold 1 only.
    for entry in review["decisions"]:
        if entry["fold"] == 1 and entry["case_id"] == cid and entry["model"] == TARGET_MODELS[1]:
            entry["completion"] = "incomplete"
    write(args.review, review)
    _, jobs = curator.curate(args)
    assert len(jobs) == 1
    assert jobs[0]["case_id"] == cid and jobs[0]["fold"] == 1
    assert jobs[0]["model"] == TARGET_MODELS[1]
    command = jobs[0]["command"]
    assert command[command.index("--num-predict") + 1] == "2048"
    assert command[command.index("--case-ids") + 1] == cid
