# HealthBench DPO handoff status

Updated November 17, 2026. Branch: `feature/healthbench-dpo-preferences`;
[PR #45](https://github.com/jsmnlao/RecepBench/pull/45).

## Completed scope

The preference builder, teammate's live sampling/scoring, offline audit, and
cached-response curation are complete. Implementation commits `53a6f44` and
`fe77032` contain the builder and quality fixes. The review-preparation update adds
offline CI, unchanged returned run records, and current results documentation.
See [results and limitations](healthbench_dpo_results.md).

- 41 offline tests pass. CI runs tests, lint, frozen-file verification, exact
  cache replay, and actual DPO-loader checks without Ollama or LLM downloads.
- The canonical split is unchanged: 17/17 cases, seed 42; direct training cases
  are 10/9 in folds 0/1. Never combine folds or target models.
- Original returned records are versioned in `dpo-health-results/`: 312 scored
  responses, including 8 smoke responses, and 14 original pairs. Smoke retained
  zero pairs; loader compatibility was checked with nonempty full-run files.
- `data/dpo_health_completion_review_v2.json` screens all 304 full-run responses:
  236 complete, 56 incomplete, 12 uncertain. Review decisions bind to source hashes.
- Frozen `data/dpo_health_curated_v2/` contains 12 pilot pairs across 8 scenarios:
  fold0 Qwen/Gemma 2/2; fold1 Qwen/Gemma 5/3. Gap >= 0.3, chosen score >= 0.5,
  chosen/rejected word-length ratio <= 2, unchanged response text.
- Gemma fertility seed 1570676673 remains excluded as chosen because of
  unqualified reassurance; the conditional answer 1570676674 is used instead.
- Stop/token metadata and targeted-generation flags are implemented for future
  runs. Original caches lack this metadata; completion was screened from text.

## Next action: DPO-owner review

Request review from `wenyenhsu`, author of the DPO implementation. Review the
implementation, source-bound curation decisions, clinical/receptionist-role fit,
and tokenizer-length limits before training. With default internal validation,
the four training/validation counts are 1/1, 1/1, 4/1, and 2/1. This is an
integration pilot, not evidence of improved model behavior.

Marking the PR ready and requesting review does not merge it. Substantive DPO
training, a larger reviewed scenario pool, MLX conversion, and evaluation of
trained models remain outside this builder task.

## Optional recovery only

The excluded fold1 postpartum case
`HB-f832bdf1-b4d0-4a75-9eb8-146865833f0a` can be regenerated if the DPO owner
wants additional candidates. The prepared commands request 8 responses/model at
2048 tokens in fresh output directories; no full-dataset rerun is needed.
This is not required for review or merging the completed builder.

See the [curation guide](healthbench_dpo_curation_v2.md) and optional
[request template](healthbench_dpo_rerun_request.md). If new outputs are returned,
validate model/fold/source provenance and stop reasons, then produce a separate
v3. The current curator intentionally validates the original 1024-token full-run
caches; do not mix new records into them or overwrite v2 hashes.

Do not manually finish responses, relax thresholds to increase counts, run new
inference on the 8 GiB source Mac, or overwrite the frozen v2 files.
