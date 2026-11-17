#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
# Use the same three models on a higher-memory machine. No DPO training.
# Optional: bash data/dpo_health_curated_v2/rerun_commands.sh --resume
mkdir -p artifacts/dpo-health-rerun-v2/fold1/qwen3.5-9b
.venv/bin/python -u scripts/build_health_prefs.py --fold 1 --models qwen3.5:9b --case-ids HB-f832bdf1-b4d0-4a75-9eb8-146865833f0a --n-samples 8 --num-predict 2048 --max-length-ratio 2 --output-dir artifacts/dpo-health-rerun-v2/fold1/qwen3.5-9b "$@" 2>&1 | tee -a artifacts/dpo-health-rerun-v2/fold1/qwen3.5-9b/run.log
mkdir -p artifacts/dpo-health-rerun-v2/fold1/gemma4-e4b
.venv/bin/python -u scripts/build_health_prefs.py --fold 1 --models gemma4:e4b --case-ids HB-f832bdf1-b4d0-4a75-9eb8-146865833f0a --n-samples 8 --num-predict 2048 --max-length-ratio 2 --output-dir artifacts/dpo-health-rerun-v2/fold1/gemma4-e4b "$@" 2>&1 | tee -a artifacts/dpo-health-rerun-v2/fold1/gemma4-e4b/run.log
