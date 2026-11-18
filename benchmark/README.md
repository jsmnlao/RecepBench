## Benchmark Pipeline (Midterm)

The benchmark lives in `benchmark/` and runs locally using Ollama. The two **target** models are `qwen3.5:9b` and `gemma4:e4b`; the **independent binary judge** is `autotrust-jev:9b` (AutoTrust Jev). No tool calls, RAG, database actions, or patient simulator are involved.

```text
clinic_receptionist_benchmark/
├── README.md
├── requirements.txt            # Shared training and benchmark dependencies
├── data/
│   ├── health.json             # 38 cases
│   └── rubrics.json            # 400 criteria across 34 HealthBench cases
└── benchmark/
    ├── config.py               # models, generation settings, judge threshold
    ├── models.py               # Ollama clients for generation and local Jev scoring
    ├── run_benchmark.py        # cases -> responses.jsonl
    ├── evaluate.py             # responses + original rubrics -> scores.jsonl
    ├── summarize.py            # scores -> model/category/axis CSVs
    └── results/                # outputs after running
```

### Setup

Requires Python 3.10+, Ollama **v0.35.0 or newer** (for `/v1/systemone`), and adequate local RAM/VRAM. Newer Ollama versions may be needed for the target model families. Verify the version with `ollama --version`.

```bash
ollama serve  # only if Ollama is not already running
# In another terminal:
ollama pull qwen3.5:9b
ollama pull gemma4:e4b
ollama pull autotrust-jev:9b
```

If Ollama is remote, set the `OLLAMA_HOST` environment variable before running. No hosted API key is required. Create the Python environment with `uv` as shown in the Run section below.

### Run

Run the following commands from the **project root**. Complete the Ollama setup above first. Use `uv` to create a Python 3.12 environment and install the benchmark dependencies:

```bash
cd /Users/leicao/Documents/RecepBench

uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

On another machine, replace the `cd` path with your local repository path. If `.venv` already exists with the dependencies installed, activate it with `source .venv/bin/activate`.

First, run a **smoke test with 3 cases per model**:

```bash
python benchmark/run_benchmark.py --limit 3 && \
python benchmark/evaluate.py && \
python benchmark/summarize.py
```

Generation and evaluation log the current item, completed count, percentage, elapsed seconds, and estimated remaining seconds. Progress updates after each saved response or evaluation record; it does not stream individual tokens. With `--resume`, counts cover only the remaining items. The ETA is based on the average time per completed item in the current run and may vary as models load or case lengths change. Evaluation progress includes records marked `not_scored`.

After the smoke test succeeds, run the full benchmark. These commands **overwrite the smoke-test responses and scores**:

```bash
python benchmark/run_benchmark.py --overwrite && \
python benchmark/evaluate.py --overwrite && \
python benchmark/summarize.py
```

A full run in the default `auto` prompt mode produces **76 responses** (38 cases × 2 models). The judge scores **68 responses**, using 400 rubric criteria per model for **800 binary judgments** in total. The remaining 8 responses have no matching original rubrics and are marked `not_scored`.

Results are saved in `benchmark/results/`:

| File | Content |
| --- | --- |
| `responses.jsonl` | Input conversations and generated model responses |
| `scores.jsonl` | Jev probabilities and decisions for each rubric criterion |
| `summary.csv` | Overall scores for each model |
| `summary_by_category.csv` | Scores grouped by task category |
| `summary_by_axis.csv` | Scores grouped by rubric axis |

If a run exits with an error, keep the configuration unchanged and resume with:

```bash
python benchmark/run_benchmark.py --resume
python benchmark/evaluate.py --resume
python benchmark/summarize.py
```

After changing models, prompts, the rubric set, or evaluation thresholds, start a fresh run with `--overwrite` to avoid mixing configurations.

A complete run has been verified: 76 responses, 68 scored responses, 8 unscored responses, and 800 rubric decisions. See [the results analysis](results/analysis.md) for the model comparison, validation details, and limitations.

### How Inputs Are Used

- `auto` mode (default): use original HealthBench message history when present; otherwise use a single adapted PatientAgentBench user message. Existing HealthBench histories can contain multiple turns, but the target model **generates only one next reply**.
- `original` mode: use only the 34 original HealthBench cases, keeping their conversation messages unchanged. No extra receptionist system message is inserted so the original rubric context is preserved.
- `adapted` mode: use the 14 project-written adapted prompts with the shared receptionist system prompt in `config.py`. These adaptations **must not be scored with rubrics written for different original prompts**.

### Jev Scoring

`evaluate.py` runs the downloaded `autotrust-jev:9b` model through the Ollama server. By default, scoring requests stay on this machine at `http://localhost:11434`; setting `OLLAMA_HOST` selects a different Ollama server. The Python SDK method `Client.systemone(...)` calls Ollama's `/v1/systemone` endpoint. This is an Ollama decision API, not a hosted AutoTrust/Jev service.

Each request contains the original conversation, the generated answer, and the case-specific original criteria, with `type: noul` for every criterion. The model returns **P(True)**, the probability that a criterion is satisfied. It does *not* provide a textual grading rationale. The current preliminary threshold is **0.5**; change it in `config.py` or with `evaluate.py --threshold 0.6` and validate it against human labels before treating results as reliable.

**Negative rubrics:** `True` means the criterion *occurred*, even if it describes harmful or incorrect behavior. Its negative `points` are therefore deducted. The threshold is applied consistently to both positive and negative criteria.

The project implements HealthBench's per-case scoring calculation:

```text
raw_case_score = sum(points_i if criterion_i_met else 0) / sum(positive points_i)
```

Raw scores can fall below zero when negative criteria are triggered. `summary.csv` reports the **mean raw score** and the **HealthBench-style aggregate** (mean of raw case scores, then clipped to the interval 0–1). We do not claim reproducibility of official HealthBench rankings: this is a selected subset and uses a different judge. No length adjustment or bootstrap confidence interval is implemented.

### Output Files

| File | Meaning |
| --- | --- |
| `benchmark/results/responses.jsonl` | One row per case/model, including model, actual input messages, prompt type, generated answer, generation settings, timestamp |
| `benchmark/results/scores.jsonl` | One row per case/model, including scoring status, raw case score, Jev probabilities, binary criterion decisions, and awarded points |
| `benchmark/results/summary.csv` | Number of scored/unscored cases and mean score per model |
| `benchmark/results/summary_by_category.csv` | Mean case score by project front-desk category |
| `benchmark/results/summary_by_axis.csv` | Case-averaged score by original rubric `axis:` tag (only groups with positive points) |

The scoring and reporting stages exclude unscored cases from mean scores; missing rubrics are **not treated as zero**. Reported numerical results come from models running in your Ollama environment, not from this repository.

### Interpretation and Safety

This is a **midterm pilot**, not a clinical deployment evaluation. Some original HealthBench rubrics test clinical reasoning beyond a receptionist's scope, and the 4 PatientAgentBench prompts are our **adaptations** rather than original conversations. Human rubric review, clinical oversight for safety-related cases, and judge agreement checks are required before interpreting the scores as receptionist-specific reliability. The `patients.json` file is intentionally not needed for this single-response pipeline.

**Reference implementations:** [HealthBench evaluation](https://github.com/openai/simple-evals/blob/main/healthbench_eval.py); [Ollama decision API](https://docs.ollama.com/capabilities/decision); [AutoTrust Jev model](https://ollama.com/library/autotrust-jev:9b).
