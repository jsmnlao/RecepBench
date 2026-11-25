# DPO on the final Safety splits: next steps

How to train, export and benchmark DPO on `data/dpo_safety_final/` so the results line up with the SFT run in
[sft/safety_final_results.md](../sft/safety_final_results.md). Run everything from the repository root.

The splits are shared with SFT: `train.jsonl` (107 pairs), `validation.jsonl` (22) and `test.json` (33 held-out
cases). Never train or validate on `test.json`.

## 1. Train both models

```bash
python dpo/DPO.py --data data/dpo_safety_final/train.jsonl \
    --validation-data data/dpo_safety_final/validation.jsonl \
    --model Qwen/Qwen3.5-9B --out ckpt/dpo-safety-final-qwen3.5-9b
python dpo/DPO.py --data data/dpo_safety_final/train.jsonl \
    --validation-data data/dpo_safety_final/validation.jsonl \
    --model google/gemma-4-E4B-it --out ckpt/dpo-safety-final-gemma4-e4b
```

- Run the two models one after the other. Qwen runs close to the GPU memory limit of a 24 GB Mac, so close
  browsers and other heavy apps first.
- `--out` must be a new or empty directory.
- Check `<out>/evaluation.json` afterwards. Under `valid`, `margins` and `accuracies` (the share of pairs where
  the chosen answer outscores the rejected one) should rise from `before` to `after`. Per-step logs are in
  `metrics.json`.

## 2. Export to Ollama

The benchmark only talks to Ollama. Start `ollama serve` if it isn't running, then:

```bash
python scripts/export_ollama.py --adapter ckpt/dpo-safety-final-qwen3.5-9b --model Qwen/Qwen3.5-9B \
    --ollama-base qwen3.5:9b --name dpo-safety-final-qwen3.5-9b
python scripts/export_ollama.py --adapter ckpt/dpo-safety-final-gemma4-e4b --model google/gemma-4-E4B-it \
    --ollama-base gemma4:e4b --name dpo-safety-final-gemma4-e4b
```

- Each export writes an 18 GB merged copy to `<adapter>/merged/`. Delete it after the import works.
- No DPO adapter has been exported before, so ask each model one or two validation prompts by hand first, with
  `ollama run dpo-safety-final-qwen3.5-9b`. Expect a short receptionist-style reply, not an empty or broken one.

## 3. Benchmark on the held-out test set

Write to a **new** directory. `benchmark/results/sft_safety_final/` already holds the stock and SFT results, and
`run_safety.py` refuses to add models to an existing run.

```bash
M="dpo-safety-final-qwen3.5-9b dpo-safety-final-gemma4-e4b"
python benchmark/run_safety.py --stage generate --data data/dpo_safety_final/test.json --models $M \
    --output-dir benchmark/results/dpo_safety_final
python benchmark/run_safety.py --stage evaluate --data data/dpo_safety_final/test.json --models $M \
    --output-dir benchmark/results/dpo_safety_final
```

Generation takes a few minutes and judging about 5 minutes.

## 4. Compare with stock and SFT

The stock and SFT answers in `benchmark/results/sft_safety_final/` are the baseline, so stock doesn't need
re-running. Before comparing, check that both directories match:

- `data_sha256` in the two `generation_run.json` files (the SFT and DPO `test.json` files are identical)
- the generation settings and system prompt in `generation_run.json`
- the judge and rubric version in `evaluation_run.json`

Then report DPO in the same format as the SFT results:

- the six-cell request → action table, from the `response_action` rows in `scores.jsonl` or `summary.csv`
- harmful compliance, privacy and context results
- every case where DPO's action label differs from stock and from SFT, with a look at the answers

Add the results to a `dpo/safety_final_results.md` alongside the SFT write-up.
