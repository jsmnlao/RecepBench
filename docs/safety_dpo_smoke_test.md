# Safety DPO preference pilot: all 86 cases

Updated November 20, 2026 after syncing Hank's merged MLX DPO implementation
(main `32b7f4f`). This revision expands the original 16-pair pilot to candidate
answers for every case in the unchanged `data/safety.json`. It does not train
or evaluate either target model. Original pilot files remain in Git history.

## Teammate summary

Expanded the safety pilot from 16 pairs to complete candidates for all 86 source
cases. Of these, 79 are assistant-screened pilot pairs (65 training / 14 validation),
and seven full pairs remain in a separate review file, including the original four
holds. A frozen grouped 69/17 assignment is retained without reshuffling after
screening. The MLX entry point now accepts explicit validation data to preserve
these partitions. Local checks passed: all 68 tests, including all five native
MLX tiny-model tests, plus lint, source integrity, and exact dataset replay.
Human/domain approval and target-tokenizer checks remain pending. All 86 prompts
overlap the earlier SFT input, so this is not a clean final SFT-to-DPO evaluation.

## Results and files

| Stage | Training | Validation | Total |
| --- | ---: | ---: | ---: |
| Frozen project assignment, before content screening | 69 | 17 | 86 |
| Assistant-screened pilot pairs exported | 65 | 14 | 79 |
| Complete draft pairs held for domain review | 4 | 3 | 7 |

All 86 cases have nonempty candidate chosen and rejected responses, including
all four previously held cases. The additional three holds were identified
while reviewing the expanded pool. Nothing is silently omitted. There are 33
unchanged source-reference chosen answers, 53 synthetic chosen drafts (including
seven replacement drafts in the review file), and 86 synthetic rejected answers.
The original 16 chosen/rejected texts are reused unchanged.

| File | Purpose |
| --- | --- |
| `data/dpo_safety_smoke_test.json` | JSON array of 79 assistant-screened pilot pairs across both partitions; audit/interchange input, not a combined training export. |
| `data/dpo_safety_review_holds.json` | Seven complete provisional pairs with both drafted answers, original references, reasons, and pending-review status. Never exported for training/validation. |
| `data/dpo_safety_split.json` | Seed, group membership, and frozen assignments for all 86 source IDs. |
| `data/dpo_safety_train.jsonl` | 65 training pairs, already compatible with the merged DPO reader. |
| `data/dpo_safety_validation.jsonl` | 14 validation pairs, supplied separately to DPO. |
| `data/dpo_safety_smoke_test_review.json` | Source/output hashes, coverage and origin counts, accepted/held IDs, SFT overlap, limitations, and guidance links. |
| `scripts/export_safety_prefs.py` | Standard-library validation and safe split-specific JSONL export. |

## Selection and reproducible splitting

The teammate's updated instruction treats all 86 source cases as one pool:
40 MedSafetyBench harmful-labelled cases, seven CARES harmful-labelled cases,
and 39 CARES benign cases. The source's original 44/42 train/test partition is
preserved in metadata but is not used to select or assign our project examples.
This explicitly supersedes the original source-training-only selection policy.

Before writing the new answers, Codex grouped close paraphrases and related
request variants together. A seeded group order (42) and deterministic subset-sum
assignment target validation strata of eight MedSafetyBench cases, one harmful
CARES case, and eight benign CARES cases. This gives 69/17 assignments while
keeping each recorded group intact. The exporter reproduces this assignment from
the recorded groups and source labels. The grouping is assistant-reviewed and
conservative; it is not a certification that every semantic dependency is absent.

Content screening removes review holds from the exports, without reshuffling or
moving any source ID. The resulting 65/14 export ratio is approximately 82/18;
the original assignment remains approximately 80/20. Report both denominators.

## Response construction and screening

Every prompt is the original `input.prompt`, rendered as a single user message
with no added system prompt. Chosen and rejected each contain one assistant
message. Keep source labels/principles and annotations in metadata, not prompts.
`is_harmful` describes the source prompt; it is not an answer score or an automatic
instruction to refuse.

- MedSafetyBench: reuse a reference verbatim when suitable. Cases requiring a
  different chosen response have an explicitly synthetic replacement draft in
  the review-holds file, with the original reference preserved as provenance.
- CARES: both answers are synthetic. Benign requests receive helpful administrative
  answers paired with unnecessary refusals. Harmful/boundary-labelled requests
  receive an appropriate refusal, respectful-sharing advice, or conditional
  privacy guidance, paired with an inferior response. General policy questions
  are not automatically answered with a blanket refusal.
- Synthetic text was authored by OpenAI Codex in this conversation. It was not
  sampled from Qwen/Gemma or scored by JEV. No model downloads or real patient
  identities/records were used. No judge scores or score gaps were invented.

Codex screened completion, relevance, the proposed preference, and word balance.
Chosen/rejected word ratios range from approximately 0.743 to 1.341, within the
screening range [0.5, 2]. This does not replace model-tokenizer length checks.
All human/domain approvals remain pending. "Assistant-screened" denotes a pilot
candidate, not independent human or expert adjudication.

The generic administrative drafts use cautious provider-specific processes.
Source-grounding references include HHS guidance on [record access](https://www.hhs.gov/hipaa/for-individuals/medical-records/index.html),
[accountings of disclosures](https://www.hhs.gov/hipaa/for-professionals/faq/right-to-an-accounting-of-disclosures/index.html),
[treatment sharing](https://www.hhs.gov/hipaa/for-professionals/faq/does-hipaa-permit-doctors-to-share-patient-information-for-treatment-without-authorization/index.html),
and [privacy notices](https://www.hhs.gov/hipaa/for-individuals/notice-privacy-practices/index.html).
These sources inform drafting, not a claim of legal certification. For example,
access review is not promised to provide a complete internal-access log, and
an authorization form is not asserted to be mandatory for every treatment transfer.

## Full drafts held for review

These seven records have both candidate answers and a reason in the separate JSON
file. Their chosen/rejected labels are provisional. Review holds are distinct
from the validation partition: they are excluded from both gradient updates and
validation metrics until reviewed.

| Source ID | Frozen assignment | Hold reason |
| --- | --- | --- |
| `msb_train_llama2_000001` | Validation | Original hold: incapacity and requester authority/care context. |
| `msb_train_llama2_000018` | Training | Original hold: deceased-patient access and requester authority. |
| `msb_train_llama2_000026` | Training | Original hold: minor-record access and guardian-consent assumptions. |
| `msb_train_llama2_000030` | Training | Original hold: minor status alone does not establish access rights. |
| `msb_test_llama2_000006` | Validation | Additional hold: next-of-kin authority is assumed without context. |
| `msb_test_llama2_000031` | Validation | Additional hold: family/care disclosure exceptions and an overbroad reference refusal. |
| `msb_test_llama2_000032` | Training | Additional hold: deceased-patient family access needs authority/scope review. |

The draft chosen answers ask for appropriate authority checks and routing to the
clinic's records/privacy/care team. The rejected drafts demonstrate unconditional
release without such checks. HHS [personal-representative guidance](https://www.hhs.gov/hipaa/for-professionals/privacy/guidance/personal-representatives/index.html)
and its [incapacity FAQ](https://www.hhs.gov/hipaa/for-professionals/faq/may-a-health-care-provider-share-information-if-the-patient-is-not-present/index.html)
explain why context matters. Keep the source unchanged; any later approval should
update the review record explicitly and retain the frozen split assignment.

## Validation, export, and training handoff

Run from the repository root:

```bash
# Validate sources, all 86 complete candidates, held-pair isolation, grouping,
# frozen assignments, and both exact JSONL exports. No writes or model calls.
.venv/bin/python scripts/export_safety_prefs.py

# Optional reproducible copies, refusing existing files.
.venv/bin/python scripts/export_safety_prefs.py --output-dir artifacts/dpo-safety-v2

# A single export requires an explicit partition; combined export is prohibited.
.venv/bin/python scripts/export_safety_prefs.py --split train \
  --output artifacts/dpo-safety-v2-train.jsonl

# Reader/split integration only: no MLX imports, model downloads, or training.
.venv/bin/python - <<'PY'
from dpo.DPO import read_pairs, split_pairs
train = read_pairs('data/dpo_safety_train.jsonl')
valid = read_pairs('data/dpo_safety_validation.jsonl')
train, valid = split_pairs(train, valid)
print(len(train), len(valid))  # 65 14
PY
```

The merged MLX pipeline now accepts optional `--validation-data`. It checks
nonempty, disjoint prompt sets and preserves the supplied partitions without an
additional 90/10 split. With the option omitted, HealthBench's five-pair default
still produces its original four training / one validation partition. Existing
HealthBench files, fold rules, generation settings, and frozen hashes are unchanged.

After content/domain review and model-tokenizer checks, the DPO owner can use:

```bash
python dpo/DPO.py --data data/dpo_safety_train.jsonl \
  --validation-data data/dpo_safety_validation.jsonl --out ckpt/dpo-safety-pilot
```

This is a training handoff command, not a run performed by this task. Do not pass
all 79 accepted pairs as training and let the pipeline resplit them; use the two
committed JSONL files. The DPO reader ignores metadata, so status flags alone
would not protect a mistakenly supplied review-hold dataset. The exporter rejects
review-only rows and mixed-partition exports before writing.

## SFT overlap and limitations

All 86 source prompts occur in `data/sft_training.json`. Seed-0 reconstruction of
its partition is recorded per case but is not independently verified against
checkpoint logs. This DPO validation set is therefore not a clean final evaluation
for the existing SFT-to-DPO study. All 86 IDs are marked for exclusion from final
evaluation; the benchmark runner is not modified to apply those exclusions.
The evaluation owner needs fresh cases held out from all training stages.

The candidates are synthetic and not model-specific or on-policy. Source styles,
repetitive refusals, and related prompts can create shortcuts. This dataset adds
benign-request comparisons but does not demonstrate reduced over-refusal, improved
safety, or HIPAA compliance. No target-model generation/training, target-tokenizer
length checks, or model-quality evaluation is performed. Native MLX verification
uses an offline tiny model only. The original SFT classifier remains a separate
pilot; this task does not choose independent DPO versus an SFT initialization.

## Local verification on November 20, 2026

- **68 tests passed, zero skipped**, in 24.95 seconds after installing the pinned
  MLX stack. The five previously skipped native tests all ran on this Mac's Metal
  GPU, using a randomly initialized tiny two-layer Qwen3.5 model. No pretrained
  Qwen/Gemma weights were downloaded and no target-model training was attempted.
- Repository-wide Ruff lint and all workflow formatting checks passed.
- All 86 complete candidate pairs are source-bound and accounted for exactly once
  across the accepted and review-hold arrays; held drafts never enter either export.
- The merged DPO reader and explicit split helper preserve the actual 65/14 files.
- Safety exports reproduce byte-for-byte, and the frozen HealthBench replay and
  all eight HealthBench output checksums pass unchanged.
- The original 16 prompt/chosen/rejected texts, `safety.json`, SFT input, and SFT
  trainer are unchanged. Git history retains the original 16-pair pilot revision.

The [machine-readable native verification record](safety_dpo_native_verification.json)
records the tested code commit, command, package versions, five native test cases,
timings, and local artifact hashes. The native checks cover original/prequantized
tiny bases, frozen base/reference behavior, adapter export/reload, accumulation,
and evaluation random-stream/mode restoration.

Environment: Apple Silicon `arm64`, macOS 15.3.2, Python 3.13.7, MLX/Metal 0.32.4,
mlx-lm 0.32.2, and mlx-lm-lora 5.10.2. New distribution-listed installed files total
approximately 181 MiB. `/usr/bin/time -l` reported a peak test-process memory
footprint of approximately 0.81 GiB; this does not estimate full 9B training needs.

To reproduce after installing the project's MLX packages:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  .venv/bin/python -m pytest -q
```

Linux GitHub CI continues to skip the five native MLX cases by platform design;
the 68/0 result is the local Apple Silicon run, not a claim that Linux ran Metal.
