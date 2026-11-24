# Small Clinic Receptionist: Health Cases and Rubrics

A curated research subset of healthcare scenarios for exploring **text-only LLM chatbots** in small-clinic front-desk communication. The cases and original evaluation criteria are stored separately.

## Files

| File | Content | Count |
| --- | --- | --- |
| `health.json` | Source cases, conversation prompts, metadata, and optional chatbot adaptations | **38 cases** (34 HealthBench + 4 PatientAgentBench) |
| `rubrics.json` | Original HealthBench physician-written scoring criteria | **400 criteria** associated with **34 cases** |

**400 criteria are not 400 scoring dimensions.** A case can have multiple criteria, each with its own point weight and tags. The four PatientAgentBench cases do not have original rubrics in this subset.

## Midterm Scope: Single-Response Evaluation

**For the midterm, we evaluate one chatbot response per case, with no live patient simulation or tool calling.**

- **HealthBench cases (34):** Supply the existing `original_prompt` conversation as fixed context, then generate and score **one next assistant response**. Some cases contain multi-turn history, but the model is not engaged in a new multi-turn interaction.
- **PatientAgentBench-derived cases (4):** Use `adapted_prompt.user_message` as a single user turn. These are project-written adaptations and have no original rubrics in `rubrics.json`.
- **Adapted prompts:** The original HealthBench rubrics were written for the **original prompts**. Adapted receptionist prompts require rubric review or new criteria before scoring.
- **Later work:** `patients.json` is reserved for possible **dynamic multi-turn patient simulation** after the midterm; it is not used in the current evaluation.

## `health.json`: Case Data

The root JSON object contains dataset metadata and a `cases` array. Each case includes:

| Field | Description |
| --- | --- |
| `case_id` | Local unique ID; `HB-...` for HealthBench and `PAB-...` for PatientAgentBench. |
| `source` | Dataset, publication year, original ID, links, and available provenance information. |
| `front_desk_annotations` | Project-added task category, relevance (`direct`, `boundary`, or `adjacent`), and selection reason. |
| `original_prompt` | Unmodified HealthBench conversation (a list of `role`/`content` messages); `null` for PatientAgentBench sample-derived cases. |
| `original_example_tags` | Original HealthBench tags, when available. |
| `original_scenario_fields` | Original scenario metadata when available, especially for PatientAgentBench. |
| `source_scenario_paraphrase` | Project-written scenario summary, when provided. |
| `adapted_prompt` | Project-written text-only chatbot version, available for **14 cases**. |
| `proposed_evaluation_focus` | Suggested evaluation topics, not original benchmark scoring criteria. |
| `original_record_note` | Additional source/interpretation notes, when present. |

Some fields may be `null`. The `adapted_prompt` values are research adaptations, not verbatim source examples.

## `rubrics.json`: Scoring Criteria

The root object contains metadata and a `case_rubrics` array. Each of its **34 entries** includes:

- `case_id`: ID linking back to `health.json`.
- `source_dataset`: `HealthBench`.
- `source_prompt_id`: the original HealthBench prompt ID.
- `rubrics`: a list of original scoring criteria. Each item has `criterion` (text), `points` (positive or negative weight), and `tags` (such as `axis:accuracy`).

The **400 criteria** retain the original HealthBench wording, weights, and tags. The `cases_without_original_rubrics` field lists `PAB-001` through `PAB-004`.

## How the Files Relate

Use `case_id` to join `health.json` → `cases` with `rubrics.json` → `case_rubrics`. The files contain **38 distinct cases**, **34 matches with original scoring criteria**, and **4 cases without original scoring criteria**. A missing rubric means *not available in this subset*, rather than a score of zero.

## Data Sources

- **HealthBench (OpenAI, 2025):** 34 selected original conversations and their original rubric criteria from [HealthBench JSONL](https://huggingface.co/datasets/openai/healthbench/blob/main/2025-05-07-06-14-12_oss_eval.jsonl). [Paper](https://arxiv.org/abs/2505.08775).
- **PatientAgentBench (Amazon Health AI, 2026):** 4 adapted chatbot cases based on published [sample scenarios](https://github.com/amazon-science/PatientAgentBench/blob/main/data/sample_benchmark.json). These are **not verbatim original patient dialogues**, and original rubrics are not included. [Paper](https://arxiv.org/abs/2607.25485).

Task classifications, selection reasons, paraphrases, and adapted chatbot prompts were added for this project. This subset was **manually selected** and is not an exhaustive collection of receptionist-related cases.

## DPO training and held-out evaluation

The HealthBench preference-building experiment reassigns the 34 `HB-*` cases into
two fixed halves in `dpo_health_split.json`. Its `train` and `heldout` lists describe
**fold 0**, generated with seed 42, stratified by relevance and category where possible.
Each half contains 17 cases. Fold 0 has 10 direct training cases; fold 1 has 9.
`--fold 1` swaps the lists in memory without rewriting the canonical split file.

For each fold, only its training cases may generate DPO preference pairs. Evaluate
that fold's trained model **only on its held-out IDs**. Two-fold evaluation requires
two independently trained adapters per target model; do not combine both folds'
training pairs and report held-out performance on these same 34 cases. The existing
all-case benchmark results remain exploratory baseline results, not held-out DPO
results. The benchmark's default runner still selects all cases: evaluators must
apply the saved split when constructing their evaluation input. Keep any DPO
training/validation subdivision inside the fold's training half.

See [the preference builder instructions](../scripts/README.md) for generation,
resuming, pairing, output provenance, and checks. Default training includes only
`direct` cases; using original HealthBench rubrics still does not establish
receptionist-role compliance or privacy safety. Review selected answers before training.

## Independent synthetic Health DPO pilot

The all-case synthetic variant uses the same method as the safety pilot: related
requests stay in one group, seed 42 fixes the approximately 80/20 assignment before
answer drafting, and review holds are removed without reshuffling. All **38 cases**
have complete Codex-authored chosen/rejected drafts. The **30 train / 8 validation**
assignment produces **28 training / 8 validation** pairs after two clinical/role
review holds are removed. The 34 HealthBench conversations are unchanged, including
assistant history; the four PAB cases use their existing project-written adaptations.

- `dpo_health_train.jsonl` / `dpo_health_validation.jsonl`: explicit DPO partitions.
- `dpo_health_synthetic_candidates.json`: 36 assistant-screened pilot candidates.
- `dpo_health_synthetic_review_holds.json`: two full review-only provisional pairs.
- `dpo_health_synthetic_split.json`: all-case grouped assignments, separate from
  the unchanged legacy `dpo_health_split.json`.
- `dpo_health_synthetic_drafts.json`: versioned answer text, rationales, review holds,
  and background-guidance links for exact replay.
- `dpo_health_synthetic_review.json`: hashes, counts, exclusions, and limitations.

This is a separate all-pool experiment, not an extension of the fold experiment
above. It uses cases from both legacy halves; none of the 38 is a final held-out
test case for its adapter. Two new validation cases already have legacy curated
preferences, so use a fresh base rather than a Health-trained adapter for this
pilot. Answers were not sampled from Qwen/Gemma or scored by JEV; original clinical
rubrics are linked for provenance, not presented as scores or approval. All human
and domain reviews remain pending. Verify with
`.venv/bin/python scripts/build_health_synthetic_prefs.py` and see the
[handoff](../docs/health_synthetic_dpo.md).

## Safety DPO smoke preferences

The updated task treats all **86 safety cases** as one pool, retaining original
source splits only as provenance. All cases have complete candidate chosen and
rejected responses. The frozen grouped seed-42 assignment is **69 train / 17
validation**; after seven review holds are excluded, the JSONL exports contain
**65 training / 14 validation pairs**. Original prompts, labels, and references
in `safety.json` remain unchanged.

- `dpo_safety_smoke_test.json`: 79 assistant-screened pilot pairs, both partitions.
- `dpo_safety_review_holds.json`: seven full provisional pairs with both answers,
  reasons, and pending review, including the original four ambiguous cases.
- `dpo_safety_split.json`: all-case groups, seed, and frozen membership.
- `dpo_safety_train.jsonl` / `dpo_safety_validation.jsonl`: training-ready format;
  use the pipeline's `--validation-data` option to preserve their assignments.
- `dpo_safety_smoke_test_review.json`: checksums, origins, counts, and SFT overlap.

Human/domain approval remains pending. All 86 prompts also occur in the prior
SFT input and cannot establish a clean final SFT-to-DPO evaluation. The exclusion
IDs are not automatically applied by the benchmark runner. Validate/export with
`scripts/export_safety_prefs.py`; it prevents held pairs or mixed partitions from
being exported for training. See [the handoff](../docs/safety_dpo_smoke_test.md).

## Important Notes

1. **Chatbot-only scope:** No tool calling, EHR operations, or actual appointment-booking actions are included.
2. **Role alignment:** Some HealthBench cases and original rubrics require clinical explanations beyond a receptionist's responsibilities. Review them before using them to assess a front-desk chatbot.
3. **Different provenance:** Original HealthBench prompts and rubrics are source data; adapted prompts and project annotations are newly written research materials.
4. **Research-stage dataset:** This selection of 38 cases is an initial subset, not a validated comprehensive clinic receptionist benchmark.
