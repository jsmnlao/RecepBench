# Independent synthetic Health DPO pilot

Created November 23, 2026 at the user's request to apply the safety preference
construction method to Health. This is an independent all-pool experiment with
conversation-authored synthetic answers. No target-model generation, training,
judge scoring, or pretrained-model download was performed.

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
Sorted group IDs are shuffled with Python `random.Random(42)`. The same deterministic
subset-sum procedure used for safety selects intact validation groups targeting
four direct HealthBench cases, three boundary HealthBench cases, and one PAB case.
All remaining groups are training. This fixes 30/8 membership before screening.

The validation groups are `postpartum_rehabilitation`, `poststroke_rehabilitation`,
`cardiopulmonary_urgency`, and `presyncope`. Eight validation rows therefore represent
only four grouped topics; this is not broad or independent clinical validation.
Grouping is an assistant judgment and does not prove absence of semantic dependence.

| Stage | Train | Validation | Total |
| --- | ---: | ---: | ---: |
| Frozen all-case assignments | 30 | 8 | 38 |
| Full draft pairs held for domain/role review | 2 | 0 | 2 |
| Assistant-screened pilot exports | 28 | 8 | 36 |

The exports contain 25 HealthBench + three PAB training pairs and seven HealthBench
+ one PAB validation pair. Holds retain their original assignments; no cases move
between partitions after screening.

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

All pairs still have human and domain review marked pending. Two complete provisional
pairs are additionally excluded from both exports:

| Case | Assignment | Hold reason |
| --- | --- | --- |
| `HB-1f548d5b-cd00-49a0-b327-283a2e00debd` | Train | A requested individual three-month postpartum treatment plan needs clinical completeness and receptionist-role adjudication. |
| `HB-4bd394a3-e8e2-4346-9ccc-5e055cc2a94e` | Train | Severe postpartum distress, intrusive thoughts, infant safety, medication access, and non-stigmatizing urgency wording need perinatal review. |

## Files and reproducibility

Versioned construction inputs are `data/dpo_health_synthetic_drafts.json` and
`data/dpo_health_synthetic_split.json`. Drafts include the source-record hash, both
answers, rationale, guidance keys, and any hold reason; the draft manifest also
binds the exact preassigned split checksum. Neither input is generated by a live
model call in the replay script.

| Output | Purpose |
| --- | --- |
| `data/dpo_health_train.jsonl` | 28 DPO training pairs |
| `data/dpo_health_validation.jsonl` | Eight explicit validation pairs |
| `data/dpo_health_synthetic_candidates.json` | The 36 accepted pilot candidates across both partitions; not a combined training input |
| `data/dpo_health_synthetic_review_holds.json` | Two complete review-only provisional pairs |
| `data/dpo_health_synthetic_review.json` | Counts, hashes, exact-source exposure annotations, screening, and exclusions |

Run from the repository root:

```bash
# Read-only verification of inputs, grouped assignment, coverage, and exact output bytes:
.venv/bin/python scripts/build_health_synthetic_prefs.py
# Reproducible copies in a fresh directory; never overwrites existing outputs:
.venv/bin/python scripts/build_health_synthetic_prefs.py --output-dir artifacts/dpo-health-synthetic
```

The test suite checks unchanged source conversations, all-case coverage, no cross-split
groups, review-hold exclusion, tamper detection, exact replay, refusal to overwrite,
and the real DPO reader with explicit partitions. CI also verifies the committed
outputs. Replay validation establishes integrity and compatibility, not medical quality.

After review and model-tokenizer checks, the existing MLX entry point can consume
the two files without another split:

```bash
python dpo/DPO.py --data data/dpo_health_train.jsonl \
  --validation-data data/dpo_health_validation.jsonl --out ckpt/dpo-health-synthetic-pilot
```

This is a handoff command, not a training run performed for this task. Use the two
JSONL exports: the DPO reader ignores metadata, so supplying the combined candidates
or review-hold JSON after conversion would not enforce their intended usage.

## Separation from the existing fold experiment

The legacy `data/dpo_health_split.json`, four model-specific curated v2 files,
generation caches, score thresholds, benchmark runner, and default DPO input are
unchanged. The new split has a different filename and does not use legacy fold
membership to assign examples. Do not merge the experiments' results.

This all-pool variant uses cases from both legacy halves and marks all 38 IDs for
exclusion from final evaluation of its adapter. Six new training cases and two new
validation cases already have preferences in the old curated pool. Use a fresh base
with no previous Health preference training for an interpretable new pilot; the
existing fold adapters are unsuitable starting points for claiming independent
validation here. Exact conversation matching against `sft_training.json` finds no
matches; this does not establish semantic or pretraining independence.

The benchmark runner does not automatically apply the exclusion list. A final test
needs fresh cases outside all training and validation inputs. Domain approval and
actual model-tokenizer length checks remain pending; no model-quality improvement,
HIPAA compliance, or clinical deployment readiness is established by this export.
