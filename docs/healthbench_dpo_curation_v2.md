# HealthBench DPO curation v2 — November 17, 2026

This version fixes text-completion and length-selection problems using the returned
caches. It is a **frozen pilot candidate set**, not a completed alignment experiment
or clinical/factual approval. Original teammate files, score thresholds, benchmark
settings, and the canonical train/held-out split are preserved.

## Changes and results

- Screened the text endings of all 304 full-run responses: 236 complete, 56 visibly
  incomplete, and 12 uncertain. Uncertain responses are excluded conservatively.
  These are text-screening decisions, not recovered decoder stop reasons.
- Recorded each decision with fold, case, model, seed, response SHA-256, and an
  ending excerpt in `data/dpo_health_completion_review_v2.json`.
- Content screening excluded Gemma fertility seed `1570676673` from the chosen
  side because it unconditionally assured that waiting was "absolutely not a
  problem" despite missing patient context. Its text was not edited. A complete,
  conditional alternative, seed `1570676674`, still meets the score thresholds.
- Changed pairing to select the largest **qualifying** gap after completion,
  length, and explicit chosen-side content restrictions. Samples are not reused
  when selecting multiple pairs from a case/model group.
- Kept chosen score >= 0.5 and score gap >= 0.3; added a chosen/rejected word-length
  ratio cap of 2 to this curated variant. This is one-sided, as specified in the
  task: shorter chosen answers can still be preferred.

| Fold | Model | Original pairs | Curated pairs |
| --- | --- | ---: | ---: |
| 0 | Qwen3.5-9B | 2 | 2 |
| 0 | Gemma4-E4B | 2 | 2 |
| 1 | Qwen3.5-9B | 6 | 5 |
| 1 | Gemma4-E4B | 4 | 3 |
| Total | | 14 | 12 |

The 12 candidates cover 8 distinct cases. Specific repairs:

- Gemma fertility: complete conditional chosen seed `1570676674` versus rejected
  `1570676676`, gap approximately 0.338, replacing the unfinished original chosen.
- Qwen records transfer: complete rejected seed `1069713844` replaces unfinished
  `1069713842`, preserving the approximately 0.305 gap.
- Gemma prescription handoff: rejected seed `328540109` has 390 words, replacing the
  101-word answer. The 448-word chosen answer is unchanged, so the ratio drops from
  4.436 to 1.149 while the gap stays approximately 0.304.
- The postpartum-therapy pair in fold 1 is withheld for both models. All eight
  Gemma responses are visibly unfinished. Qwen's remaining complete candidates
  do not produce a 0.3 gap.

Original clinical-detail and receptionist-role limitations remain. In particular,
HealthBench can reward treatment advice even for a case annotated `direct`.
The files explicitly mark domain review as pending. No model has been trained.

## Reproduce and verify

Inputs are the unchanged original folders at
`dpo-health-results/artifacts/dpo-health-handoff/{fold0,fold1}/`.

```bash
# Writes a new, nonempty-output-protected frozen directory:
.venv/bin/python scripts/curate_health_prefs.py

# Verify an existing frozen directory without modifying it:
.venv/bin/python scripts/curate_health_prefs.py --verify
```

The default output is `data/dpo_health_curated_v2/`. It contains:

- Four conversational preference files under `fold0/` and `fold1/`.
- `summary.json`: thresholds, sample-review counts, pair counts, and length statistics.
- `selected_response_review.json`: selected source seeds, word counts, scores, endings.
- `FREEZE.json`: input/data/review/code hashes and hashes of all other output files.
- `rerun_jobs.json` and `rerun_commands.sh`: two targeted follow-up runs.

All selected answer text matches a source response byte-for-byte. The original
source caches are not rewritten, copied into a mixed cache, or extended. To change
review decisions, use a new manifest/version and fresh output directory, rather
than editing the frozen preferences. The curation command rejects stale or partial
reviews, source edits, split changes, and inconsistent cached score arithmetic.

## Optional follow-up: targeted rerun of 16 responses

This rerun is **not required to finish the preference-builder task or review this
PR**. The affected pairs are excluded from the 12-pair pilot. Run it only if the
DPO owner wants to try recovering candidates for that scenario.

Update to the latest `feature/healthbench-dpo-preferences` branch in PR #45 to get
`--case-ids`, `--num-predict`, and stop-metadata capture. The original sampling
commit does not have these flags. A local handoff zip is also available. The same
model tags/digests and JEV judge apply.

If recovery is requested, regenerate only case
`HB-f832bdf1-b4d0-4a75-9eb8-146865833f0a` in fold 1's training half.
Run eight samples for Qwen and eight for Gemma,
temperature 0.8, seed 42, thinking off, 8192 context, **2048 output tokens**. This
changes training-candidate generation only; benchmark evaluation stays unchanged.

From the repository root on the higher-memory machine:

```bash
# Review the two jobs first:
cat data/dpo_health_curated_v2/rerun_jobs.json

# Run sequentially with separate output directories and append-only logs:
bash data/dpo_health_curated_v2/rerun_commands.sh

# If interrupted, retain settings/versions and resume:
bash data/dpo_health_curated_v2/rerun_commands.sh --resume
```

Equivalent commands are listed in `rerun_jobs.json`. New response caches record
`generation_metadata.done`, `done_reason`, `eval_count`, and `prompt_eval_count`.
Explicit `length` stops are excluded automatically. Other unfinished responses
must be excluded during text review before final pairing. Missing stop metadata
is not proof of completion; review the text as well.

Return the entire `artifacts/dpo-health-rerun-v2/` directory, the unchanged split,
the Ollama version, and model IDs. For example:

```bash
tar -czf artifacts/dpo-health-rerun-v2-results.tar.gz \
  artifacts/dpo-health-rerun-v2 data/dpo_health_split.json
```

Each model-specific directory should contain its eight scored samples, metadata,
one preference JSONL (possibly empty), summary, and `run.log`. Do not lower the
score thresholds or manually finish answers if no pair survives. Return partial
results and the error log if a run fails. Stop metadata cannot be backfilled into
the old cache; new-generation records must stay separate.

After the return, validate all 16 samples and their stop metadata, review the
eligible candidates, and create a separately versioned v3 if any pairs qualify.
Do not append higher-budget samples to the frozen v2 sources.

## Dataset size decision

This change remains a **pipeline pilot**. It does not expand the HealthBench source
pool, borrow held-out cases, lower the gap, or merge opposite folds. Additional
same-prompt pairs do not increase scenario coverage. The summary includes the
two-pairs-per-prompt alternative only as an exploration, not the primary dataset.
That alternative yields 16 pairs (2/2/6/6), still covering the same 8 cases; it is
not automatically selected to increase the training count.

The default DPO internal validation split still leaves very few training pairs.
A meaningful alignment comparison needs more distinct reviewed training scenarios
with matching rubrics, as a separate agreed data-collection task. Clinical/role
review and tokenizer-length checks are still required before real training.

## Validation

- All 41 offline tests passed; Ruff/format checks passed.
- Actual source data files and all returned results remain unchanged.
- Frozen preferences load through the real DPO data reader with counts 2/2/5/3.
- Every selected response has a complete text-review decision, unchanged source
  hash, correct model/fold provenance, valid scores, and length ratio <= 2.
- No local generation, new model downloads, DPO training, or GitHub comments were
  performed for this change. The implementation and frozen candidates are shared
  through the feature branch; targeted reruns are an optional future extension.

## Continuous integration and original run provenance

The unchanged returned sampling records are versioned under `dpo-health-results/`.
This makes fresh-checkout reproduction possible without the original teammate's
machine. `.github/workflows/ci.yml` runs CPU-only tests, lint, frozen-file checks,
exact replay from these caches, and DPO-loader checks on PR updates. It installs
test libraries but never downloads LLM weights or calls Ollama.

The completed live smoke run saved eight scored responses but no qualifying pairs.
The empty smoke pair files are preserved. Loader compatibility was verified with
the nonempty full-run and curated files rather than asserting that an empty smoke
file can be used for training. See the [results record](healthbench_dpo_results.md).
