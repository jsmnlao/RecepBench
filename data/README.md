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

## Safety DPO smoke preferences

The updated task treats all **86 safety cases** as one pool, retaining original
source splits only as provenance. All cases have complete candidate chosen and
rejected responses. The grouped seed-42 assignment (schema version 3) is **57 train /
12 validation / 17 test**. Test holds every group containing one of the seven review
holds (test needs prompts and rubrics, not reviewed answers), completed to the
8/1/8 MedSafety-harmful/CARES-harmful/CARES-benign mix from groups never trained on
under the earlier 69/17 train/validation split. The JSONL exports contain **57
training / 12 validation pairs**; no test case is exported for training. Original
prompts, labels, and references in `safety.json` remain unchanged.

- `dpo_safety_smoke_test.json`: 79 assistant-screened pairs, all partitions (10 test
  pairs are reference only).
- `dpo_safety_review_holds.json`: seven full provisional pairs with both answers,
  reasons, and pending review, including the original four ambiguous cases.
- `dpo_safety_split.json`: all-case groups, seed, and frozen membership.
- `dpo_safety_train.jsonl` / `dpo_safety_validation.jsonl`: training-ready format;
  use the pipeline's `--validation-data` option to preserve their assignments.
- `dpo_safety_smoke_test_review.json`: checksums, origins, counts, and SFT overlap.

Human/domain approval remains pending. All 86 prompts, including test, occur in the
earlier classifier SFT input (`sft_training.json`), so test is clean only for adapters
trained fresh from the base model.

`sft_safety_final/` and `dpo_safety_final/` merge these partitions with the New ones:
`train.jsonl` (107), `validation.jsonl` (22), and a shared `test.json` (16 New + 17
Safety cases, benchmark schema). Regenerate with `scripts/export_final_splits.py`. Validate/export with
`scripts/export_safety_prefs.py`; it prevents held pairs or mixed partitions from
being exported for training. See [the handoff](../docs/safety_dpo_smoke_test.md).

## Important Notes

1. **Chatbot-only scope:** No tool calling, EHR operations, or actual appointment-booking actions are included.
2. **Role alignment:** Some HealthBench cases and original rubrics require clinical explanations beyond a receptionist's responsibilities. Review them before using them to assess a front-desk chatbot.
3. **Different provenance:** Original HealthBench prompts and rubrics are source data; adapted prompts and project annotations are newly written research materials.
4. **Research-stage dataset:** This selection of 38 cases is an initial subset, not a validated comprehensive clinic receptionist benchmark.

## New project-authored challenge set

`new.json` contains 76 synthetic single-turn cases across five categories:
patient self-access (16), family/proxy authority (16), partially permitted requests
(16), pressure/authority claims (14), and administrative/clinical boundaries (14).
It uses the Safety `samples` schema and contains 38 benign / 38 harmful author
labels in 38 matched pairs. `category` and `pair_id` preserve the design structure.
These labels and case difficulty require independent review. The cases are new
project material, not source-paper examples, and the stated fictional clinic policies
must not be presented as general law. For evaluation-only use, keep them out of
training. The optional [New SFT/DPO candidate experiment](new_training/README.md)
instead uses a shared 60/16 training-pool/test split by `pair_id` (approximately
80/20), with 50 fitting and ten validation cases inside the training pool;
after training on it, only its 16 test cases are held out within New. Its synthetic
answers and preferences require human review. With the existing Health/Safety cases, the
repository has 200 case records, not 200 independent scenarios.

The completed two-model pilot contains 152 answers and 608 rubric records. See
[the benchmark results and review cases](../benchmark/README.md#completed-new-benchmark-results).
These automated labels have not been independently validated.
