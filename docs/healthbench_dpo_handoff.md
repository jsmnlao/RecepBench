# HealthBench DPO preference generation: teammate handoff

This is the historical, pre-run sampling handoff. Sampling and curation are now
complete: see the [current results](healthbench_dpo_results.md) and
[v2 curation guide](healthbench_dpo_curation_v2.md). The rerun is optional.
The instructions and 32-test status below describe the original handoff, not the
current 41-test, 12-pair pilot status.

The code is ready for a live run. Please run the smoke test and the two sampling
folds on a machine with enough memory, then return the cached samples, preferences,
summaries, and logs. We will validate and review the returned data before training.

## What is already done

- Branch: `feature/healthbench-dpo-preferences`, based on `main` commit
  `81807a9793d12e1f2e17a437b600b31bcc99d57a`, shared in draft PR #45. The original
  handoff was prepared as a local source zip; use the latest branch for subsequent
  fixes and the v2 guide above for the targeted rerun.
- Implemented `scripts/build_health_prefs.py`: original conversations, configurable
  sampling, existing JEV rubric scoring, resumable cache, model-specific pairing,
  score filters, provenance, and length-bias reporting.
- Saved `data/dpo_health_split.json`: 34 HB cases, 17/17 split, seed 42. Fold 0 has
  10 direct training cases; fold 1 has 9. `--fold 1` swaps the same canonical halves.
- All 32 offline tests passed, including the mocked end-to-end pipeline, actual
  rubric scorer, DPO data loader, model separation, held-out exclusion, and resume.
  Ruff and whitespace checks passed.
- Installed Ollama 0.40.16 and downloaded all three models locally. Live execution
  failed because the source Mac has 8 GiB RAM: Ollama reported 4.8 GiB available,
  while Qwen needs 7.1 GiB and JEV needs 10.4 GiB. This is a runtime limitation.
- **No real scored samples or preference pairs have been generated.**
- Benchmark evaluation settings/results and dependency declarations are unchanged.

## Files being handed over

Extract `RecepBench-healthbench-dpo-handoff.zip` as a separate working copy. It
contains the repository source/data plus the local builder, split, tests, and docs.
It includes a file-checksum manifest and the downloaded model inventory for reference.
It excludes `.git`, `.venv`, local settings/credentials, runtime caches, and model weights.
Do not overlay it on another checkout with uncommitted work.

Important files:

- `scripts/build_health_prefs.py`, `scripts/README.md`
- `tests/test_build_health_prefs.py`
- `data/dpo_health_split.json`, `data/README.md`
- Existing `data/health.json`, `data/rubrics.json`, benchmark modules, and `dpo/DPO.py`

## 1. Prepare the environment and models

Run from the extracted repository root. Use Python **3.11–3.13**; the example
assumes `python3` is one of these versions. Create a new environment rather than
copying the source machine's `.venv`:

```bash
python3 --version
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt pytest ruff
.venv/bin/python -m pytest -q
```

Use Ollama 0.40.16 or a compatible newer version. Check available models:

```bash
ollama --version
ollama list
```

Required tags and roles:

| Tag | Role | Downloaded model ID on source Mac |
| --- | --- | --- |
| `qwen3.5:9b` | Generate candidate responses | `d63f830f28d5` |
| `gemma4:e4b` | Generate candidate responses | `eb2177adf764` |
| `autotrust-jev:9b` | Judge candidates against original rubrics | `ae39b218bea7` |

The experiment compares two target models; JEV is the separate scoring model.
If any tag is missing, pull it. If already installed, compare IDs before updating;
record differences rather than silently changing a working experiment.

```bash
ollama pull qwen3.5:9b
ollama pull gemma4:e4b
ollama pull autotrust-jev:9b
```

If an Ollama server is not already running, start it in a separate terminal:

```bash
OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=1 ollama serve
```

Use one loaded model at a time. A 24 GB Apple Silicon Mac is a candidate based on
the team's previous runs, but check that each model actually loads before the full run.
Do not disable memory checks, change quantization, substitute models, or change the judge.
For a remote server, set `OLLAMA_HOST` consistently for all commands in that run.

Create a return directory and record the environment:

```bash
mkdir -p artifacts/dpo-health-handoff
ollama --version > artifacts/dpo-health-handoff/ollama-version.txt
.venv/bin/python - <<'PY'
from pathlib import Path
from ollama import Client
Path("artifacts/dpo-health-handoff/models.json").write_text(
    Client().list().model_dump_json(indent=2) + "\n", encoding="utf-8"
)
PY
```

## 2. Validate the split and run the live smoke test

```bash
.venv/bin/python scripts/build_health_prefs.py --split-only
```

This must report 17 training / 17 held-out cases and 10 selected direct training
cases for fold 0. Keep the supplied split and seed; do not generate a new split.

For bash/zsh, preserve the Python exit status when logging through `tee`:

```bash
set -o pipefail
.venv/bin/python -u scripts/build_health_prefs.py --limit 2 --n-samples 2 \
  --output-dir artifacts/dpo-health-handoff/smoke \
  2>&1 | tee artifacts/dpo-health-handoff/smoke.log
```

Success means all **8 scored samples** are saved and a summary plus both model
preference files are written. Zero retained pairs can be valid with only two samples;
do not relax thresholds just to obtain pairs. If generation or scoring fails, stop
and return the exact error/log before launching the full run.

## 3. Run the full sampling folds

After the smoke test succeeds, run these sequentially. They use separate directories
and never reuse the smoke cache. Defaults are eight samples per case/model and one
best-versus-worst pair per prompt/model.

```bash
.venv/bin/python -u scripts/build_health_prefs.py --fold 0 \
  --output-dir artifacts/dpo-health-handoff/fold0 \
  2>&1 | tee artifacts/dpo-health-handoff/fold0.log

.venv/bin/python -u scripts/build_health_prefs.py --fold 1 \
  --output-dir artifacts/dpo-health-handoff/fold1 \
  2>&1 | tee artifacts/dpo-health-handoff/fold1.log
```

Expected completed sample counts, with both target models and default settings:

| Fold | Direct training cases | Scored samples total | Maximum retained pairs per model |
| --- | ---: | ---: | ---: |
| 0 | 10 | 160 | 10 |
| 1 | 9 | 144 | 9 |

Actual retained pairs may be fewer or zero. The filter requires chosen score >= 0.5
and chosen-minus-rejected score >= 0.3. Ties and identical responses are excluded.
Length-ratio warnings should be reported, not silently addressed by changing settings.

If interrupted, repeat the **same fold/output/settings** with `--resume`, keeping
the model versions, server URL, split, and data unchanged. Use a different log name
so the original failure is retained. For example:

```bash
.venv/bin/python -u scripts/build_health_prefs.py --fold 0 --resume \
  --output-dir artifacts/dpo-health-handoff/fold0 \
  2>&1 | tee artifacts/dpo-health-handoff/fold0-resume.log
```

## 4. Return these outputs before handing back

Send the **whole `artifacts/dpo-health-handoff/` directory**, including smoke output,
both fold directories, model/version records, and logs. Each completed fold must contain:

```text
dpo_health_samples.jsonl
dpo_health_samples.meta.json
dpo_health_qwen3.5-9b.jsonl
dpo_health_gemma4-e4b.jsonl
dpo_health_summary.json
```

The scored cache and metadata are essential: they let us inspect rubric decisions
and rebuild preferences locally without re-running the expensive model calls.
Return `data/dpo_health_split.json` too, even though it should be unchanged.

For example, archive only the results and split from the repository root:

```bash
tar -czf artifacts/dpo-health-results.tar.gz \
  artifacts/dpo-health-handoff data/dpo_health_split.json
```

Include a short message with:

- Which folds completed and the model tags/IDs and Ollama version used.
- Cases/samples/pairs per model and fold, as reported by the summaries.
- Any errors, resumes, long-response warnings, or changes made.
- If a run failed, the partial cache and logs; do not discard completed scored samples.

No DPO training, MLX conversion, held-out model evaluation, or GitHub publishing is
needed for this handoff. Do not combine the folds into a single training dataset:
each eventual fold-specific adapter must be evaluated only on its opposite half.
Keep evaluation scenarios out of that fold's training and internal validation.

## What we will do after receiving the results

We will check cache completeness, uniqueness, source/model provenance, held-out
exclusion, and score calculations. We will verify nonempty preference files through
the actual DPO data loader, review chosen/rejected examples and length bias, and
report final pair counts. Any threshold changes or additional sampling will be
discussed using the returned caches. We will then hand validated preferences to the
DPO training owner and retain the split for held-out evaluation.
