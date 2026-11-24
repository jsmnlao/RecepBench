# HealthBench DPO preference builder

`build_health_prefs.py` samples and judges new responses, then pairs better and worse
responses **within each original prompt and target model**. It does not train a model.
It reuses the benchmark's JEV questions, scoring, and threshold. Existing benchmark
responses/results and generation defaults are unchanged. No new dependencies are required.

For running on a teammate's machine and returning the results, see the
[handoff guide](../docs/healthbench_dpo_handoff.md).

## Split and scope

From the repository root, with the shared dependencies installed:

```bash
.venv/bin/python scripts/build_health_prefs.py --split-only
```

This writes/validates `data/dpo_health_split.json` (seed 42). It assigns the 34 original
HealthBench cases to 17 training and 17 held-out IDs. Categories are divided as evenly
as possible within each relevance stratum; singleton categories cannot appear in both halves.
By default only the 10 `direct` training cases in fold 0 are sampled. PAB cases and
adapted prompts are excluded. Original multi-turn conversations are preserved and no
system prompt is added. See [the evaluation boundary](../data/README.md#dpo-training-and-held-out-evaluation).

## Live smoke test

Needs a running Ollama server with `qwen3.5:9b`, `gemma4:e4b`, and `autotrust-jev:9b`.
Set `OLLAMA_HOST` before running if the server is remote. Use a separate directory
so smoke-test settings cannot be mixed with the full run:

```bash
.venv/bin/python scripts/build_health_prefs.py --limit 2 --n-samples 2 \
  --output-dir artifacts/dpo-health-smoke
```

This makes eight generation/judging calls in total (2 cases × 2 samples × 2 models).
Two samples can legitimately yield **zero** qualifying pairs; do not weaken filters
or manufacture preferences to make a smoke test pass. To check a nonempty file with
the existing DPO reader without loading model weights:

```bash
.venv/bin/python - <<'PY'
from dpo.DPO import read_pairs
path = "artifacts/dpo-health-smoke/dpo_health_qwen3.5-9b.jsonl"
print(f"Loaded {len(read_pairs(path))} preference pairs")
PY
```

The DPO trainer's automatic validation split requires at least two distinct prompts
with retained pairs; a small smoke test may not provide that. Data-loader validation
does not start DPO training or download model weights.

## Full run and second fold

```bash
.venv/bin/python scripts/build_health_prefs.py
# Resume after interruption, or extend from 8 to 12 samples per case:
.venv/bin/python scripts/build_health_prefs.py --resume --n-samples 12
# Independent second fold, with separate output paths:
.venv/bin/python scripts/build_health_prefs.py --fold 1
```

Defaults: 8 samples, temperature 0.8, unique deterministic seed per case/model/sample,
thinking off, 1,024 output tokens, 8,192 context tokens. Fold 0 needs 160 responses
judged; fold 1 needs 144. Scoring is the slow part. `--models` can restrict a new run
to one target, and `--limit` limits the selected training cases.

For a targeted regeneration, `--case-ids HB-...` selects explicit cases inside the
active training half, and `--num-predict 2048` increases the generation budget.
The default budget remains 1024; benchmark evaluation settings are unchanged.
Always use a fresh output directory for a changed budget or case selection. New
cache rows record `generation_metadata.done`, `done_reason`, `eval_count`, and
`prompt_eval_count`. Explicit length stops are excluded from pairing. Original
returned caches have no such metadata; it cannot be reconstructed retrospectively.

Each model produces `dpo_health_qwen3.5-9b.jsonl` or `dpo_health_gemma4-e4b.jsonl`.
Each line has conversational `prompt`, `chosen`, and `rejected` lists, plus provenance
(`case_id`, model, seeds, scores, word-length ratio). The DPO loader ignores these
extra fields. Outputs default to `data/` for fold 0 and `data/dpo_health_fold1/` for
fold 1; use a different `--output-dir` for any independent experiment.

The scored-sample cache is `dpo_health_samples.jsonl`, with a matching `.meta.json`
recording the split, selected cases, source fingerprint, model tags, server, generation
settings, and judge configuration. Cache rows include rubric-level judgments. A
successfully scored sample is flushed immediately. Resume skips its `(case_id, model,
seed)` key. Changed data/settings require a new directory; increasing `--n-samples`
is allowed. All cached samples are used when pairing. Keep the same Ollama model
versions throughout a run; tags and server URLs alone cannot detect replaced weights.

## Pair selection and reporting

Default: choose the qualifying distinct-response pair with the largest score gap,
chosen score ≥ 0.5 and gap ≥ 0.3. Ties and identical replies are excluded. Apply the
optional length filter **before** selection so a valid alternative can replace an
imbalanced extreme pair. `--pairs-per-prompt k` repeats selection without reusing
samples within the case/model group. It cannot exceed half of `--n-samples`.
Additional distinct responses can still be insufficient after deduplication.

To change pairing thresholds without calling Ollama:

```bash
.venv/bin/python scripts/build_health_prefs.py --pair-only --min-gap 0.4 \
  --min-chosen 0.6 --max-length-ratio 2
```

For smoke/custom runs, repeat their `--output-dir`, `--limit`, model, temperature,
and split arguments. Pairing rewrites pair files and the summary, preserving cached
samples. No scored outputs are overwritten unless `--resume`/`--pair-only` was requested.

Stdout and `dpo_health_summary.json` report cases sampled, sample/pair counts,
rejection reasons, mean chosen/rejected scores, and mean of per-pair chosen/rejected
word-count ratios. A ratio above 2 triggers a warning; `--max-length-ratio` optionally
filters pairs. Counts for score/length filters are mutually exclusive, in order:
tie, gap, chosen score, length ratio. Duplicate removals and missing distinct samples
are reported separately. One pair per case permits at most 10/9 pairs per model
in folds 0/1; actual counts may be lower or zero.

Inspect selected responses against their rubric judgments before training. Rubric
scores favor completeness and may reward clinical details even in direct cases.
This is a small pilot, not validated privacy preference annotation.

## Offline checks

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check scripts/build_health_prefs.py tests/test_build_health_prefs.py
```

The mocked pipeline test uses the real rubric-scoring functions and DPO reader,
checks original conversations and held-out exclusion, and verifies cache resumption
and configuration protection. It never calls Ollama. Safety-prompt preference pairs,
MLX string conversion, and DPO training are outside this builder's scope.

GitHub Actions runs the offline tests and lint on PR updates, verifies frozen
outputs, reproduces them from the versioned returned caches, and checks the actual
DPO data loader. CI uses CPU libraries and requires no Ollama server or model weights.

## Reviewed cache curation

`curate_health_prefs.py` creates a separately frozen pilot candidate set from the
returned original caches. See [the v2 review and rerun guide](../docs/healthbench_dpo_curation_v2.md).
It requires a source-bound completion decision for every response, holds the gap
at 0.3 and minimum chosen score at 0.5, caps chosen/rejected word length at 2, and
respects explicit chosen-side content exclusions. No original text is edited.

```bash
.venv/bin/python scripts/curate_health_prefs.py
.venv/bin/python scripts/curate_health_prefs.py --verify
```

Inputs default to `dpo-health-results/artifacts/dpo-health-handoff`. Outputs default
to `data/dpo_health_curated_v2/` and refuse overwriting. The completion review is
`data/dpo_health_completion_review_v2.json`. Completion screening is separate from
clinical/factual approval; the small dataset remains a pipeline pilot.

## Safety JSON-to-JSONL split exports

All 86 safety cases now have complete candidates: 79 assistant-screened pilot
pairs and seven full pairs held for review. The canonical accepted JSON contains
both partitions; the held pairs are in a separate review-only file. The frozen
69/17 assignment becomes 65 training / 14 validation exports after screening,
without reshuffling. Original source train/test labels are provenance only.

```bash
.venv/bin/python scripts/export_safety_prefs.py
.venv/bin/python scripts/export_safety_prefs.py --output-dir artifacts/dpo-safety-v2
# Or a single partition; --output without --split is intentionally rejected.
.venv/bin/python scripts/export_safety_prefs.py --split validation \
  --output artifacts/dpo-safety-v2-validation.jsonl
```

The exporter checks source/output hashes, all-case coverage, verbatim references
or explicit synthetic origins, grouped membership, exact split JSONL contents,
and review-hold isolation. It refuses overwrites and requires no models or new
dependencies. Use the committed `data/dpo_safety_train.jsonl` with
`--validation-data data/dpo_safety_validation.jsonl` in the merged DPO pipeline.
Human/domain approval and target-tokenizer checks remain pending. See
[the handoff](../docs/safety_dpo_smoke_test.md) for seven held cases, SFT overlap,
final-evaluation exclusions, provenance, and limitations.

## Independent synthetic Health split exports

`build_health_synthetic_prefs.py` replays a separately versioned, all-38-case Health
pilot using the safety approach. Codex authored both answers per case; this tool
does not call a generator or judge. It preserves original HealthBench multi-turn
prompts and existing PAB adaptations. The current user-selected 60/20/20 split
exports **22 training / 8 validation / 8 test** pairs, preserving the original
validation file byte-for-byte. Two formerly held pairs are included in training
at the user's request, retaining their pending domain review and original concerns.

```bash
# Read-only exact replay of all committed outputs:
.venv/bin/python scripts/build_health_synthetic_prefs.py
# Reproducible copies; existing outputs are refused:
.venv/bin/python scripts/build_health_synthetic_prefs.py --output-dir artifacts/dpo-health-synthetic
```

Versioned inputs are `data/dpo_health_synthetic_drafts.json` and
`data/dpo_health_synthetic_split.json`, bound to `health.json`. The unchanged drafts
remain bound to the archived original `data/dpo_health_synthetic_split_28_8.json`.
The script validates source hashes, all-case coverage, disjoint grouped assignments,
word balance, original validation bytes, and user-inclusion provenance.
Use `data/dpo_health_train.jsonl` with
`--validation-data data/dpo_health_validation.jsonl` to retain the explicit split.
Keep `data/dpo_health_test.jsonl` out of training and LR selection. Its cases were
training inputs in the historical 28/8 runs, so it is reserved only for future
fresh-base runs using this split. No new training was performed for this change.
The legacy model-generated folds, score thresholds, and DPO default are unchanged.
See [the synthetic Health handoff](../docs/health_synthetic_dpo.md).
