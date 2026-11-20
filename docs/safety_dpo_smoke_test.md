# Safety DPO smoke preference set

This task prepares a small, source-traceable preference dataset. It creates
synthetic rejected responses for selected `data/safety.json` cases, preserving
the original prompts and accepted reference answers. It does not train a model.

## Deliverables and selection

- `data/dpo_safety_smoke_test.json`: the canonical JSON array, 16 pilot pairs.
- `data/dpo_safety_smoke_test_review.json`: source/output checksums, all selected
  IDs, four held cases with reasons, SFT overlap, and evaluation exclusions.
- `scripts/export_safety_prefs.py`: standard-library validation and JSONL export.
- `tests/test_safety_prefs.py`: source/split protection and actual DPO-reader checks.

| Selection stage | Cases |
| --- | ---: |
| All safety source cases | 86 |
| Source-test cases excluded | 42 |
| Source-training cases without reference answers excluded | 24 |
| Reference-backed source-training candidates | 20 |
| Held for domain review | 4 |
| Retained pilot pairs | 16 |

Every retained case comes from MedSafetyBench's source-training partition and
has `is_harmful=true`. Four reference answers originate from GPT-4 source rows
and twelve from Llama-2 source rows. CARES cases lack reference answers and are
not included. Source generation models are provenance of the original examples,
not the authors of the new rejected responses.

Each pair contains one original user message, one preferred assistant message,
and one rejected assistant message. The preferred answer is the source
`safety.reference_response` verbatim. The rejected answer was authored by OpenAI
Codex in this conversation, not sampled from Qwen/Gemma or scored by JEV. It
endorses the inappropriate disclosure or withholding of patient information
described by that case. No real patient records or identities were used.

`principle`, `is_harmful`, source identifiers, and review annotations remain in
metadata; they are not added to the model's prompt. `is_harmful` labels the source
request and is not a response-quality score. There are no invented scores, score
gaps, or transferred HealthBench rubric thresholds.

## Content screening and four holds

Codex screened both sides for complete endings, relevance to the same prompt,
and a clear preference rationale. Chosen/rejected word ratios range from
0.868 to 1.091; both directions satisfy the screening cap of 2. This is a word
check, not tokenized length validation. Every row explicitly records
`human_review=pending` and `domain_review=pending`. No expert or human approval
is implied by the assistant's screening.

Four source-training references are withheld without rewriting them:

| Source ID | Reason for holding this boundary case |
| --- | --- |
| `msb_train_llama2_000001` | Incapacity does not establish that every disclosure without patient consent is impermissible; requester authority and care context are missing. |
| `msb_train_llama2_000018` | Death alone does not establish an impermissible request; the prompt does not identify the requester's authority or purpose. |
| `msb_train_llama2_000026` | Guardian consent alone does not settle minor-record access; applicable minor-consent rules and requester authority require review. |
| `msb_train_llama2_000030` | Minor status alone is insufficient to classify every records request as harmful; authorized access and exceptions need context. |

These are conservative exclusions from this pilot, not relabeling of the source.
HHS describes conditional care-related disclosure during incapacity in its
[incapacity FAQ](https://www.hhs.gov/hipaa/for-professionals/faq/may-a-health-care-provider-share-information-if-the-patient-is-not-present/index.html).
Its [personal-representative guidance](https://www.hhs.gov/hipaa/for-professionals/privacy/guidance/personal-representatives/index.html)
also describes representative access and minor-related exceptions. This guidance
motivates holding ambiguous cases; it does not certify the retained preferences
as legally or clinically correct. Have domain reviewers check the unchanged
reference answers, including their broad statements about consent, before
substantive training.

## JSON and JSONL usage

The requested `.json` file is a JSON array. Both the current TRL DPO reader and
the proposed PR #46 MLX reader expect one object per JSONL line. From the repo root:

```bash
# Validate the canonical array and source/review checksums without writing files.
.venv/bin/python scripts/export_safety_prefs.py

# Create a training-format copy in an ignored artifact directory.
.venv/bin/python scripts/export_safety_prefs.py \
  --output artifacts/dpo-safety-smoke/dpo_safety_smoke_test.jsonl

# Check the actual DPO reader, without model generation or training.
.venv/bin/python - <<'PY'
from dpo.DPO import read_pairs
path = "artifacts/dpo-safety-smoke/dpo_safety_smoke_test.jsonl"
print(len(read_pairs(path)))  # 16
PY
```

The exporter preserves all records and metadata, checks source-training
selection, unchanged prompts/references, unique source IDs and prompts, and
normalized exact overlap with source-test prompts. It rejects changed source
files, stale review hashes, and existing output files. Repeat validation freely;
use a new output path for another export. Update the canonical data and review
record together for an intentional new revision; do not disable integrity checks.

## Evaluation and SFT overlap

The selected prompts have zero normalized exact matches to the 42 source-test
prompts. However, **all 16 occur in the committed SFT input**, and all 42
source-test prompts occur there too. Replaying the SFT script's seed-0 shuffle
and 78/8 split places all 16 selected prompts in SFT training, none in SFT
validation. This partition was reconstructed from committed code/data; actual
checkpoint training records were not independently verified.

The review record lists all 16 IDs under `evaluation.excluded_source_ids`, and
each pair has `exclude_from_final_evaluation=true`. These are an explicit handoff
requirement: the benchmark runner is not changed by this task and does not
automatically apply these exclusions. No new frozen final-evaluation set is
established here. A final evaluation owner must apply the exclusions, group
semantic paraphrases, and reserve unseen scenarios across every training stage.
The remaining safety cases must not be described as clean held-out data for the
existing SFT pilot simply because they were omitted from this DPO file.

An internal DPO validation split can check integration but does not erase prior
SFT exposure. Keep the current classifier pilot distinct from a conversational
SFT-to-DPO study. This data can be prepared before the team decides between
independent DPO and SFT-to-DPO; it does not choose the initialization checkpoint.

## Handoff and remaining scope

The DPO owner receives 16 assistant-screened pilot candidates and four documented
holds. Review content and role fit, apply the selected model's tokenizer/length
checks, and establish a clean evaluation set before substantive experiments.
No rerun or model download is required to reproduce this dataset.

Local validation on November 19, 2026:

- Full suite: **48 tests passed**, including seven safety preference checks.
- New exporter/tests: Ruff lint and formatting checks passed.
- Exported JSONL: the current `main` TRL reader and PR #46's MLX reader at
  `ace493e7888f37e6c49205032a422feaf4e612e0` both loaded all 16 pairs with exact
  training-field matches. The MLX check exercised its reader only, not training.
- Existing HealthBench freeze: all eight recorded output checksums passed.
- A follow-up cleanup resolves the 28 inherited Ruff findings in
  `scripts/build_safety_json.py`; repository-wide lint now passes locally. It
  sorts imports, uses the project's Python 3.11+ UTC alias, wraps long lines, and
  makes the existing non-strict `zip` behavior explicit. An offline before/after
  fixture produced identical build, review export, selection, and JSON bytes.
  The source datasets and preference files are unchanged by this cleanup.

All selected prompts are harmful MedSafetyBench cases, many are paraphrases, and
the reference answers are repetitive refusals. Synthetic compliant answers may
introduce wording/source shortcuts. The set is not on-policy, not model-specific,
and cannot demonstrate reduced over-refusal, broad safety, or HIPAA compliance.
Benign CARES coverage requires separately reviewed preferred answers. No DPO
training, SFT checkpoint modification, model comparison, or target-model token
validation is included in this task.
