# HealthBench preference-builder completion and results

The assigned builder and full sampling work is complete. This is a pilot dataset
handoff for the DPO owner, not a completed training/evaluation study. Optional
regeneration does not block code review or merging this implementation.

## Completed work

- Case-level 17/17 split of the 34 original HealthBench cases, seed 42, with fold
  swapping and direct-only generation on the active training half (10/9 cases).
- Original conversations preserved; PAB cases and adapted prompts excluded; no
  added system prompt; benchmark generation settings unchanged.
- Target-specific generation, existing JEV rubric scoring, resumable scored cache,
  filters, conversational JSONL, provenance, and length reporting.
- Completion screening and constrained reselection without modifying source text.
- 41 offline tests passed locally; lint, formatting, data-loader, source-integrity,
  and frozen-output checks passed. GitHub CI repeats these offline checks and
  reproduces the committed pilot from committed source caches.

## Completed live run

The teammate reported an M4 Pro Mac with 24 GB RAM, Python 3.12.8, and Ollama
0.40.16, loading one model at a time. The returned model digest records match:

| Model | Role | Recorded model ID |
| --- | --- | --- |
| `qwen3.5:9b` | Candidate generator | `d63f830f28d5` |
| `gemma4:e4b` | Candidate generator | `eb2177adf764` |
| `autotrust-jev:9b` | Rubric judge | `ae39b218bea7` |

Raw returned files are preserved under
`dpo-health-results/artifacts/dpo-health-handoff/`. The returned split is identical
to `data/dpo_health_split.json`. Scored samples total 312: 8 smoke plus 304 full-run.
An offline audit recomputed 3,912 cached criterion decisions and all raw scores,
including negative weights, and verified case/model/seed coverage and source hashes.
This checks internal consistency, not independent judge or clinical correctness.

| Run | Model | Scored samples | Original pairs | Curated v2 pairs |
| --- | --- | ---: | ---: | ---: |
| Smoke | Qwen | 4 | 0 | — |
| Smoke | Gemma | 4 | 0 | — |
| Fold 0 | Qwen | 80 | 2 | 2 |
| Fold 0 | Gemma | 80 | 2 | 2 |
| Fold 1 | Qwen | 72 | 6 | 5 |
| Fold 1 | Gemma | 72 | 4 | 3 |

The smoke pipeline completed end-to-end but its score filters retained zero pairs.
Its empty preference files are not claimed to load as training data. Compatibility
with the actual DPO reader was checked using all four nonempty full-run files and
all four curated files. This is the documented substitution for the brief's
nonempty-smoke-file loading check; no thresholds were relaxed to manufacture one.

## Curated pilot handoff

Use `data/dpo_health_curated_v2/fold0/` and `fold1/`, keeping each model and fold
separate. There are 12 pairs across 8 distinct scenarios, with original gap >= 0.3
and chosen score >= 0.5, completion screening, and chosen/rejected word-length
ratio <= 2. See the [curation guide](healthbench_dpo_curation_v2.md) for provenance,
review decisions, and reproducibility commands. Raw sampling outputs are preserved
as a separate source record; they are not the recommended curated training input.

With the default internal validation split, the curated training/validation pair
counts are 1/1, 1/1, 4/1, and 2/1 for fold0 Qwen/Gemma and fold1 Qwen/Gemma. This
is suitable for an integration pilot and is too small to support strong claims
about post-training performance. Domain/clinical correctness, receptionist-role
fit, and tokenized length limits need review before substantive training.

The excluded postpartum scenario may be regenerated at 2048 tokens if the DPO
owner wants to attempt recovery. The prepared two jobs request 16 responses total;
they are **optional**, and zero new qualifying pairs is an acceptable result.
No DPO training, MLX conversion, evaluation of trained models, or safety-dataset
preference construction is part of this PR's completed scope.
