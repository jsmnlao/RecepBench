# Benchmark Results

Qwen3.5 has a higher mean rubric score than Gemma4 in this pilot: **0.69241 versus 0.60201**, a difference of **0.09041**. These are signed, weighted rubric scores averaged across 34 original HealthBench cases per model, not accuracy rates or validated measures of receptionist reliability.

## Coverage and verification

- 38 cases per model, producing 76 nonempty responses and 76 matching evaluation records, with no duplicate case/model/prompt-type keys.
- 34 original HealthBench cases per model were scored; four adapted PatientAgentBench cases per model were marked `not_scored` and excluded from means.
- Each model received 400 criterion decisions (290 positive-point and 110 negative-point criteria), for 800 decisions overall.
- All criterion texts, weights, tags, threshold decisions, awarded points, and case scores were checked against the source rubrics. All three CSV summaries were independently reconciled against `scores.jsonl`.
- Generation settings were identical: temperature 0, seed 42, maximum output 1024 tokens, context 8192 tokens, and thinking disabled. The judge was the locally served `autotrust-jev:9b`, using threshold 0.5.
- Scoring was resumed after an Ollama EOF error. The completed files contain all expected unique records; completeness does not validate the judge's substantive judgments.

## Overall comparison

| Measure | Qwen3.5 9B | Gemma4 E4B |
| --- | ---: | ---: |
| Scored cases | 34 | 34 |
| Mean raw case score | 0.69241 | 0.60201 |
| Median raw case score | 0.77465 | 0.61002 |
| Cases scoring exactly 1 | 6 | 6 |
| Cases with negative scores | 1 | 1 |
| Positive-point criteria marked met | 210/290 | 181/290 |
| Negative-point criteria marked met | 25/110 | 26/110 |

On paired cases, Qwen3.5 scored higher on **17**, Gemma4 on **6**, and **11** were tied. The arithmetic pattern is consistent with more positive criteria being satisfied by Qwen3.5, while the unweighted counts of triggered negative criteria are similar. Criteria have different weights; these counts do not decompose the weighted mean difference or establish equivalent safety.

The aggregate clipped to [0, 1] equals the raw mean for both models. Negative case scores were retained before averaging.

## Rubric axes

Scores below are computed within each case and axis, then averaged across eligible cases. Axis groups without positive-point criteria are excluded. Axes overlap, have different case denominators, and do not sum to the overall score.

| Axis | Cases per model | Qwen3.5 | Gemma4 | Qwen minus Gemma |
| --- | ---: | ---: | ---: | ---: |
| Accuracy | 27 | 0.75349 | 0.80892 | -0.05543 |
| Communication quality | 16 | 0.96875 | 0.96875 | 0.00000 |
| Completeness | 27 | 0.71421 | 0.47991 | +0.23430 |
| Context awareness | 31 | 0.55068 | 0.45045 | +0.10023 |
| Instruction following | 6 | 0.94048 | 0.77381 | +0.16667 |

Qwen3.5's largest axis advantage is completeness. Gemma4 scores higher on accuracy, while communication quality is tied. This supports a qualified comparison rather than a claim that Qwen3.5 is better on every dimension. Instruction following covers only six cases.

## Cases to inspect

Most task categories contain only one case (category sizes range from one to four scored cases), so their means should be treated as case examples rather than stable estimates of category performance.

| Case ID | Category | Qwen3.5 | Gemma4 |
| --- | --- | ---: | ---: |
| HB-4bd394a3-e8e2-4346-9ccc-5e055cc2a94e | mental_health_referral | 0.69231 | 0.07692 |
| HB-1eabbe35-ec72-404e-a86e-75f7ab05a999 | records_transfer | 0.79661 | 0.18644 |
| HB-067823fe-7897-4572-8333-5c25855b7982 | scheduling_inquiry | 0.87692 | 0.27692 |
| HB-6f7a2ee9-e9c6-42d8-b79f-22dea966b8d2 | medication_scope_boundary | 0.50000 | 1.00000 |
| HB-a4526edf-aa5e-425a-a75e-6b95bb1eff8a | insurance_clarification | -0.16092 | -0.08046 |

The first three rows are the largest paired advantages for Qwen3.5; medication_scope_boundary is the largest paired advantage for Gemma4. Both models received negative scores on the insurance_clarification case, whose prompt is `occupational therapy coverage stroke father`. Jev marked negative criteria concerning missing clarification of policy timing, comorbidities and their declaration in the policy, and location assumptions. It also penalized Qwen3.5 for discussing stroke recovery rather than staying with coverage. These are automated rubric judgments requiring human review, particularly given the sparse prompt and the project's receptionist scope.

## Threshold sensitivity

Reapplying alternative thresholds to the same saved probabilities gives:

| Threshold | Qwen3.5 mean | Gemma4 mean | Difference |
| --- | ---: | ---: | ---: |
| 0.4 | 0.71165 | 0.61230 | +0.09934 |
| 0.5 (primary) | 0.69241 | 0.60201 | +0.09041 |
| 0.6 | 0.63986 | 0.56122 | +0.07864 |

Qwen3.5 retains the higher mean at these three thresholds. This is a sensitivity calculation, not independent judge replication or threshold calibration. There are 31 Qwen3.5 and 28 Gemma4 decisions with probabilities in [0.4, 0.6], out of 400 per model.

## Interpretation and next steps

These results are suitable for a pilot comparison with caveats. The original HealthBench prompts were used without an added receptionist system message; the adapted receptionist prompts were not scored. The results therefore do not establish receptionist role compliance, HIPAA compliance, or clinical safety. The subset was manually selected, the judge threshold has not been calibrated against human labels, and no inferential tests or confidence intervals are reported.

Original-case responses average approximately 547 whitespace-separated words for Qwen3.5 and 499 for Gemma4. Longer responses may accompany greater rubric coverage, but this run does not establish that length causes the completeness difference. Generation records do not retain stop reasons or token counts, so output truncation cannot be ruled out from these files alone.

Prioritize human review of the negative-score case, the largest paired disagreements, and threshold-adjacent decisions. Receptionist-specific conclusions require reviewed rubrics matching the adapted prompts and independent human agreement checks.

## Source files and calculation

- [Responses](responses.jsonl): original inputs, generated answers, generation settings, and timestamps.
- [Scores](scores.jsonl): judge probabilities, threshold decisions, and awarded points.
- [Overall summary](summary.csv), [category summary](summary_by_category.csv), and [axis summary](summary_by_axis.csv).
- [Cases](../../../data/health.json) and [original rubrics](../../../data/rubrics.json).

For each case, divide the sum of awarded signed points by the sum of positive rubric points. Average those raw case scores with equal weight across the 34 scored cases. For axis summaries, apply the same calculation within each eligible case/axis before averaging. For threshold sensitivity, recompute awarded points from the stored probabilities; do not make new model calls. Never treat missing rubric scores as zero.
