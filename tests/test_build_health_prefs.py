"""Offline checks: no model downloads and no Ollama calls."""

import json
from collections import Counter
from types import SimpleNamespace

import pytest

from scripts.build_health_prefs import (
    TARGET_MODELS,
    load_benchmark,
    pair_samples,
    parse_args,
    prepare_split,
    run,
    split_cases,
)


def cases():
    return [
        {
            "case_id": f"HB-{i}",
            "original_prompt": [
                {"role": "user", "content": f"question {i}"},
                {"role": "assistant", "content": "Earlier answer"},
                {"role": "user", "content": "Please explain the next step"},
            ],
            "front_desk_annotations": {
                "relevance": "direct" if i < 4 else "boundary",
                "category": f"category-{i // 2}",
            },
        }
        for i in range(8)
    ]


def sample(score, seed, response=None, case_id="HB-0", model=TARGET_MODELS[0]):
    return {
        "case_id": case_id,
        "model": model,
        "seed": seed,
        "score_raw": score,
        "response": response or f"response {seed}",
    }


@pytest.mark.parametrize(
    ("scores", "options", "reason"),
    [
        ([0.7, 0.5], {}, "min_gap"),
        ([0.4, 0.0], {}, "min_chosen"),
        ([0.8, 0.8], {"min_gap": 0}, "tie"),
        ([0.8, 0.1], {"max_length_ratio": 0.9}, "max_length_ratio"),
    ],
)
def test_pair_filters(scores, options, reason):
    rows = [sample(scores[0], 1), sample(scores[1], 2)]
    pairs, dropped = pair_samples(rows, {"HB-0": cases()[0]}, {"HB-0"}, {"HB-1"}, **options)
    assert pairs == []
    assert dropped[reason] == 1


def test_pairs_stay_within_model_and_prompt():
    rows = [sample(0.9, 1, model=TARGET_MODELS[0]), sample(0.0, 2, model=TARGET_MODELS[1])]
    pairs, _ = pair_samples(rows, {"HB-0": cases()[0]}, {"HB-0"}, set())
    assert pairs == []  # The two models cannot supply opposite sides of one pair.
    rows += [sample(0.1, 3, model=TARGET_MODELS[0]), sample(0.8, 4, model=TARGET_MODELS[1])]
    pairs, _ = pair_samples(rows, {"HB-0": cases()[0]}, {"HB-0"}, set())
    assert len(pairs) == 2
    assert {p["model"]: (p["chosen_seed"], p["rejected_seed"]) for p in pairs} == {
        TARGET_MODELS[0]: (1, 3),
        TARGET_MODELS[1]: (4, 2),
    }
    assert all(p["prompt"] == cases()[0]["original_prompt"] for p in pairs)


def test_distinct_nonoverlapping_top_bottom_pairs():
    rows = [sample(score, i) for i, score in enumerate([0.0, 0.1, 0.8, 0.9])]
    rows.append(sample(0.9, 10, response="response 3"))
    pairs, dropped = pair_samples(rows, {"HB-0": cases()[0]}, {"HB-0"}, set(), pairs_per_prompt=2)
    assert [(p["chosen_seed"], p["rejected_seed"]) for p in pairs] == [(3, 0), (2, 1)]
    assert dropped["duplicate_response"] == 1


def test_heldout_samples_are_rejected():
    with pytest.raises(ValueError, match="not in this fold's training split"):
        pair_samples([sample(0.9, 1, case_id="HB-1")], {}, {"HB-0"}, {"HB-1"})


def test_length_filter_selects_alternative_instead_of_dropping_prompt():
    source = [sample(0.9, 3, "a " * 10), sample(0.1, 1, "b b"), sample(0.2, 2, "c " * 6)]
    pairs, dropped = pair_samples(source, {"HB-0": cases()[0]}, {"HB-0"}, set(), max_length_ratio=2)
    assert len(pairs) == 1
    assert (pairs[0]["chosen_seed"], pairs[0]["rejected_seed"]) == (3, 2)
    assert pairs[0]["length_ratio_words"] <= 2
    assert dropped["max_length_ratio"] == 0


def test_completion_review_is_required_and_length_stops_cannot_be_overridden():
    source = [sample(0.95, 4), sample(0.9, 3), sample(0.8, 2), sample(0.1, 1)]
    source[0]["generation_metadata"] = {"done_reason": "length"}
    review = {
        ("HB-0", TARGET_MODELS[0], 4): "complete",
        ("HB-0", TARGET_MODELS[0], 3): "uncertain",
        ("HB-0", TARGET_MODELS[0], 2): "complete",
        ("HB-0", TARGET_MODELS[0], 1): "complete",
    }
    pairs, dropped = pair_samples(
        source, {"HB-0": cases()[0]}, {"HB-0"}, set(), completion_decisions=review
    )
    assert [(p["chosen_seed"], p["rejected_seed"]) for p in pairs] == [(2, 1)]
    assert dropped["incomplete_response"] == dropped["uncertain_response"] == 1
    pairs, dropped = pair_samples(
        source[-2:], {"HB-0": cases()[0]}, {"HB-0"}, set(), completion_decisions={}
    )
    assert not pairs and dropped["unreviewed_response"] == 2


def test_content_hold_excludes_chosen_without_rewriting_responses():
    source = [
        sample(0.95, 3, "Unqualified assurance."),
        sample(0.8, 2, "A conditional answer."),
        sample(0.1, 1, "Low score."),
    ]
    holds = {("HB-0", TARGET_MODELS[0], 3)}
    pairs, _ = pair_samples(source, {"HB-0": cases()[0]}, {"HB-0"}, set(), chosen_exclusions=holds)
    assert [(p["chosen_seed"], p["rejected_seed"]) for p in pairs] == [(2, 1)]
    assert pairs[0]["chosen"][0]["content"] == "A conditional answer."
    pairs, dropped = pair_samples(
        [source[0], source[-1]], {"HB-0": cases()[0]}, {"HB-0"}, set(), chosen_exclusions=holds
    )
    assert not pairs and dropped["chosen_content_hold"] == 1


def test_saved_split_is_balanced_reproducible_and_swapped(tmp_path):
    source = cases()
    expected = split_cases(source, 42)
    assert expected == split_cases(list(reversed(source)), 42)
    path = tmp_path / "split.json"
    split = prepare_split(source, path, 42, 0)
    original_bytes = path.read_bytes()
    swapped = prepare_split(source, path, 42, 1)
    assert len(split["train"]) == len(split["heldout"]) == 4
    assert set(split["train"]).isdisjoint(split["heldout"])
    assert swapped == {"train": split["heldout"], "heldout": split["train"]}
    assert path.read_bytes() == original_bytes
    for side in split.values():
        selected = [c for c in source if c["case_id"] in side]
        assert Counter(c["front_desk_annotations"]["relevance"] for c in selected) == {
            "direct": 2,
            "boundary": 2,
        }


def test_mocked_pipeline_resume_and_dpo_loader(tmp_path, monkeypatch):
    # Reuse the production rubric-question/scoring functions; only the LLM calls are mocked.
    config, models, make_questions, score_rubrics = load_benchmark()
    calls, judged = [], []

    def chat(**kwargs):
        calls.append(kwargs)
        text = "Good response" if len(calls) % 2 else "Bad response"
        return SimpleNamespace(
            message=SimpleNamespace(content=text),
            done=True,
            done_reason="stop",
            eval_count=12,
            prompt_eval_count=30,
        )

    def judge(state, questions):
        judged.append(state)
        assert list(questions) == ["r0"]
        return {"r0": 0.9 if state["candidate_assistant_response"].startswith("Good") else 0.1}

    monkeypatch.setattr(models.client, "chat", chat)
    monkeypatch.setattr(models, "judge", judge)
    source = cases()
    # PAB and adapted prompts cannot enter generation.
    source[0]["adapted_prompt"] = {"user_message": "DO NOT USE"}
    data = tmp_path / "health.json"
    data.write_text(json.dumps({"cases": source + [{"case_id": "PAB-1"}]}))
    rubrics = tmp_path / "rubrics.json"
    rubrics.write_text(
        json.dumps(
            {
                "case_rubrics": [
                    {"case_id": c["case_id"], "rubrics": [{"criterion": "Helpful", "points": 1}]}
                    for c in source
                ]
            }
        )
    )
    argv = [
        "--data",
        str(data),
        "--rubrics",
        str(rubrics),
        "--split",
        str(tmp_path / "split.json"),
        "--output-dir",
        str(tmp_path / "out"),
        "--n-samples",
        "2",
        "--limit",
        "2",
    ]
    summary = run(parse_args(argv))
    assert len(calls) == len(judged) == 8
    split = json.loads((tmp_path / "split.json").read_text())
    heldout = set(split["heldout"])
    original_messages = [c["original_prompt"] for c in source if c["case_id"] in split["train"]]
    assert all(call["messages"] in original_messages for call in calls)
    assert all(not call["think"] and call["options"]["temperature"] == 0.8 for call in calls)
    assert config.TEMPERATURE == 0 and config.SEED == 42
    assert len({call["options"]["seed"] for call in calls}) == 8
    assert all(state["conversation"] in original_messages for state in judged)
    for model, stats in summary.items():
        assert stats["pairs_kept"] == 2
        path = tmp_path / "out" / ("dpo_health_" + model.replace(":", "-") + ".jsonl")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert all(r["case_id"] not in heldout and r["model"] == model for r in rows)
        # Exercise the actual training-data reader without training or downloading weights.
        from dpo.DPO import read_pairs

        assert len(read_pairs(path)) == 2
    cache = tmp_path / "out/dpo_health_samples.jsonl"
    saved = cache.read_bytes()
    first = json.loads(saved.splitlines()[0])
    assert first["generation_metadata"] == {
        "done": True,
        "done_reason": "stop",
        "eval_count": 12,
        "prompt_eval_count": 30,
    }
    run(parse_args(argv + ["--resume"]))
    assert len(calls) == 8 and cache.read_bytes() == saved
    run(parse_args(argv + ["--pair-only", "--min-gap", "0.5"]))
    assert len(calls) == 8
    with pytest.raises(ValueError, match="configuration changed"):
        run(parse_args(argv + ["--resume", "--temperature", "0.9"]))
    with pytest.raises(ValueError, match="configuration changed"):
        run(parse_args(argv + ["--resume", "--fold", "1"]))
    with pytest.raises(ValueError, match="configuration changed"):
        run(parse_args(argv + ["--resume", "--num-predict", "2048"]))
    with pytest.raises(ValueError, match="outside the selected training split"):
        run(parse_args(argv + ["--case-ids", next(iter(heldout))]))
    selected = next(c["case_id"] for c in source if c["original_prompt"] == calls[0]["messages"])
    target_args = argv + [
        "--models",
        TARGET_MODELS[0],
        "--case-ids",
        selected,
        "--num-predict",
        "2048",
        "--output-dir",
        str(tmp_path / "targeted"),
    ]
    run(parse_args(target_args))
    assert len(calls) == 10
    assert all(c["options"]["num_predict"] == 2048 for c in calls[-2:])
    assert all(c["model"] == TARGET_MODELS[0] for c in calls[-2:])
    assert all(c["messages"] == calls[0]["messages"] for c in calls[-2:])
