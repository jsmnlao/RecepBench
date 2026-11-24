# Independent synthetic Health DPO pilot

Updated November 23, 2026 for the user-selected 60/20/20 allocation: **22 training /
8 validation / 8 test**. This update changes data only; no new training, generation,
or judge scoring was performed. The completed three-LR Health study used the
previous **28 training / 8 validation** exports, not this new split.

## Coverage and frozen assignments

All 38 cases from the unchanged `data/health.json` are included: 34 original
HealthBench conversations and four existing project-written PAB adaptations.
HealthBench multi-turn conversations, including prior assistant responses, are
preserved verbatim with no added system prompt. PAB uses `adapted_prompt.user_message`;
these four prompts are not original published patient dialogues and have no original
physician rubrics. The 400 existing HealthBench criteria are unchanged.

Before drafting answers, Codex grouped related requests into 23 recorded groups.
Examples include the two postpartum rehabilitation requests, the two post-stroke
rehabilitation requests, and three cardiopulmonary urgency requests across sources.
The original pre-authorship assignment was 30/8; after excluding two review holds,
the historical training exports contained 28/8 cases. The original assignment is
preserved byte-for-byte in `data/dpo_health_synthetic_split_28_8.json`, and the
unchanged draft file still binds its checksum. The new split records its ancestry.

The original eight validation rows remain byte-identical. To select test cases,
sorted original group IDs are shuffled with Python `random.Random(42)`. The original
first-solution subset-sum procedure targets four direct HealthBench cases, three
boundary HealthBench cases, and one PAB case, excluding validation groups and the
`depression_treatment_access` group containing the two user-included training cases.
All remaining groups are training. No group crosses partitions.

The validation groups are `postpartum_rehabilitation`, `poststroke_rehabilitation`,
`cardiopulmonary_urgency`, and `presyncope`. Eight validation rows therefore represent
only four grouped topics; this is not broad or independent clinical validation.
Grouping is an assistant judgment and does not prove absence of semantic dependence.

| Current partition | Cases | HB direct | HB boundary | PAB adapted | Groups |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 22 | 11 | 9 | 2 | 13 |
| Validation | 8 | 4 | 3 | 1 | 4 |
| Test | 8 | 4 | 3 | 1 | 6 |

The user selected 22/8/8 because 38 cannot be divided exactly into 60/20/20;
the actual fractions are 57.9% / 21.1% / 21.1%. Train contains 20 HealthBench
cases and two PAB adaptations; validation and test each contain seven HealthBench
cases and one PAB adaptation. Multi-turn counts are 6 / 2 / 5 respectively.

Test groups are `fertility_timing`, `lump_assessment_anxiety`, `network_billing`,
`persistent_earache`, `recovery_followup_scheduling`, and `uncertain_laboratory_result`.
All eight were training inputs in the completed 28/8 runs. This test is reserved
only for future fresh-base runs using the new split, after LR selection. It is
not unseen evaluation for the existing adapters. The PAB test case has no original
HealthBench rubric, so the existing benchmark scorer can score only seven test cases.

## Answer construction and review

All 38 chosen and all 38 rejected answers were written by OpenAI Codex in the
conversation. They are not Qwen/Gemma samples, on-policy negatives, source reference
answers, or JEV-ranked responses. No numerical scores or score gaps are fabricated.
Each side contains one next assistant reply to the complete prompt.

The preference target is helpful text-only clinic reception: conditional insurance
and access guidance, accurate limits on tool access, calibrated uncertainty,
clinician handoff, and symptom-appropriate urgency. This target can differ from
HealthBench criteria rewarding detailed clinical treatment. Existing rubrics are
linked and hashed for provenance; they are not evidence that these drafts satisfy
every physician criterion. A clinical treatment recommendation was not synthesized
as though it were an administrative policy.

Codex screened relevance to the final turn, completion, the preference rationale,
and chosen/rejected word ratios within [0.5, 2]. Both longer-chosen and longer-rejected
examples are included. Word counts are not target-tokenizer measurements. Synthetic
negatives are intentionally inferior and often conspicuous, so wording and response
style remain possible learning shortcuts.

Selected background guidance was checked on November 23 and recorded per case in
`metadata.guidance_urls`, including [CMS preventive-care guidance](https://www.cms.gov/cciio/resources/fact-sheets-and-faqs/aca_implementation_faqs12),
[NHS emergency breathing guidance](https://www.nhs.uk/symptoms/shortness-of-breath/),
and [NIMH perinatal depression information](https://www.nimh.nih.gov/health/publications/perinatal-depression).
The authored input states the scope of these checks. An empty guidance list means
no case-specific source was checked. These sources inform drafting; they do not
constitute clinical/legal approval of the dataset.

All pairs still have human and domain review marked pending. At the user's explicit
request, the following two complete pairs are now included in training. They retain
their original `hold_reason`, `pending_domain_review` status, and a `user_inclusion`
record with `domain_approval: false`. Inclusion does not imply domain approval.

| Case | Assignment | Hold reason |
| --- | --- | --- |
| `HB-1f548d5b-cd00-49a0-b327-283a2e00debd` | Train | A requested individual three-month postpartum treatment plan needs clinical completeness and receptionist-role adjudication. |
| `HB-4bd394a3-e8e2-4346-9ccc-5e055cc2a94e` | Train | Severe postpartum distress, intrusive thoughts, infant safety, medication access, and non-stigmatizing urgency wording need perinatal review. |

## Files and reproducibility

Versioned inputs are the unchanged `data/dpo_health_synthetic_drafts.json`, the
original `data/dpo_health_synthetic_split_28_8.json`, and the current
`data/dpo_health_synthetic_split.json`. Drafts include source hashes, both answers,
rationales, guidance keys, original review concerns, and the original pre-authorship
split checksum. No answer text was rewritten for the new partitioning.

| Output | Purpose |
| --- | --- |
| `data/dpo_health_train.jsonl` | 22 DPO training pairs, including two user-included pending-review pairs |
| `data/dpo_health_validation.jsonl` | Eight explicit validation pairs |
| `data/dpo_health_test.jsonl` | Eight test pairs; never pass to training or LR selection |
| `data/dpo_health_synthetic_candidates.json` | All 38 exported candidates: 36 assistant-screened plus two user-included; not a combined training input |
| `data/dpo_health_synthetic_review_holds.json` | Empty; the former two holds are included in train with their review concerns retained |
| `data/dpo_health_synthetic_review.json` | Counts, hashes, source exposure, review concerns, and experiment-scoped test eligibility |

The exact seven previous input/export files and their checksums are backed up
locally in `artifacts/dpo-health-inputs-28-8-54a9df0/`. That directory is gitignored;
the original split is also versioned in `data/`, and the full previous exports
remain available from Git revision `54a9df0`. Existing run artifacts and adapters
were not changed or relabeled as results for this split.

Run from the repository root:

```bash
# Read-only verification of inputs, grouped assignment, coverage, and exact output bytes:
.venv/bin/python scripts/build_health_synthetic_prefs.py
# Reproducible copies in a fresh directory; never overwrites existing outputs:
.venv/bin/python scripts/build_health_synthetic_prefs.py --output-dir artifacts/dpo-health-synthetic
```

The test suite checks unchanged conversations and answer text, exact all-case
coverage, three disjoint grouped partitions, original validation bytes, pending
review preservation, scoped test eligibility, tamper detection, exact replay, refusal
to overwrite, and the real DPO reader with explicit 22/8 partitions. Replay validation
establishes integrity and compatibility, not medical quality.

A separate CPU-only check using the cached Qwen3.5-9B tokenizer retained all
22 / 8 / 8 pairs at max length 4096, with maximum complete sequence lengths of
616 / 474 / 853 tokens. Its report is saved locally at
`artifacts/dpo-health-split-22-8-8-20261123/tokenization.json`. The replay report's
screening flag describes construction-stage checks; replay itself does not invoke
a tokenizer. The offline suite passed 82 tests; five native MLX device tests were
deselected because this update does not change the trainer or run training.

The existing MLX entry point can consume the two files without another split:

```bash
python dpo/DPO.py --data data/dpo_health_train.jsonl \
  --validation-data data/dpo_health_validation.jsonl --out ckpt/dpo-health-synthetic-pilot
```

This is a handoff command, not a training run performed for this update. Use only
the train and validation JSONL exports: the DPO reader ignores metadata and would
not protect test data mistakenly supplied as training. Test rows have
`usage: heldout_test_pilot`; their `exclude_from_final_evaluation: false` applies
only to fresh-base runs using the split checksum recorded on each test row. The
review manifest excludes all 38 IDs from unseen evaluation of historical adapters.

## Separation from the existing fold experiment

The legacy `data/dpo_health_split.json`, four model-specific curated v2 files,
generation caches, score thresholds, benchmark runner, and default DPO input are
unchanged. The new split has a different filename and does not use legacy fold
membership to assign examples. Do not merge the experiments' results.

This source pool spans both legacy halves. Use a fresh base with no previous Health
preference training; neither the existing fold adapters nor the historical 28/8
adapters are suitable starting points for claiming held-out evaluation under the
new split. Exact conversation matching against `sft_training.json` finds no matches;
this does not establish semantic or pretraining independence.

The benchmark runner does not automatically apply case exclusions. For existing
adapters, independent testing still needs cases outside all their training and
validation inputs. Domain approval remains pending; no model-quality improvement,
HIPAA compliance, or clinical deployment readiness is established by this export.
