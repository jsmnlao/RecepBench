# Current Health DPO partitions

This folder retains its earlier `dpo_health_28_8` name, but contains the current
user-selected **22/8/8** split, not the historical 28/8 inputs.

| File | Pairs | Canonical copy |
| --- | ---: | --- |
| `train.jsonl` | 22 | `../dpo_health_train.jsonl` |
| `val.jsonl` | 8 | `../dpo_health_validation.jsonl` |
| `test.jsonl` | 8 | `../dpo_health_test.jsonl` |

All three files are byte-identical to their canonical copies. All 38 cases occur
exactly once, and related-case groups do not cross partitions. The two original
pending-review cases are included in train with their review concerns retained.

Use only train and val as DPO training inputs. Test is reserved for future
fresh-base runs using this split, after LR selection; its cases were training
inputs in the completed historical 28/8 runs.

Historical 28/8 inputs remain available in Git revision `54a9df0` and in the local
backup at `../../artifacts/dpo-health-inputs-28-8-54a9df0/`.
