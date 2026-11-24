# 目前資料與 DPO 實驗索引

原始盤點日期：2026-11-23T16:16:05.055474-08:00。後續依使用者要求將 Health 資料改切為 22／8／8；本次資料更新沒有啟動新訓練、生成或 judge。

目前兩份 pilot 的輸出合計為 87 對 training、22 對 validation、8 對 test，另有 Safety 7 對待審未匯出；Health 另有 2 對待審案例已依使用者要求納入 train，原審核疑點仍保留。可用分區輸出共 117 對。既有訓練結果使用 Safety 65／14 與 Health 舊版 28／8；Health 新版 22／8／8 尚未訓練。舊版 curated HealthBench 實驗另行保留，不能加進這個獨立樣本總數。

## 原始資料

| 資料 | 數量 | 檔案／用途 |
| --- | ---: | --- |
| Safety | 86 題 | [safety.json](/Users/godhanko/github/RecepBench/data/safety.json)；DPO Safety 的來源池 |
| Health | 38 題 | [health.json](/Users/godhanko/github/RecepBench/data/health.json)；34 題 HealthBench＋4 題專案改寫 PAB |
| Health 原始 rubrics | 400 條，對應 34 題 | [rubrics.json](/Users/godhanko/github/RecepBench/data/rubrics.json)；4 題 PAB 改寫無原始 physician rubric |
| SFT 輸入 | 86 筆 | [sft_training.json](/Users/godhanko/github/RecepBench/data/sft_training.json)；獨立 SFT 輸入，Safety 來源 prompt 與其重疊 |
| Patient profiles | 10 筆 | [patients.json](/Users/godhanko/github/RecepBench/data/patients.json)；後續模擬用，未用於本輪 DPO |

## 目前匯出的 DPO 資料

| 資料 | 原始池 | Train | Validation | Test | 另存待審未匯出 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Safety | 86 | 65 | 14 | 0 | 7 |
| 新版 synthetic Health | 38 | 22 | 8 | 8 | 0 |

Safety 篩選前固定分區為 69／17，排除待審後為 65／14，這次沒有修改。Health 全部 38 題改為使用者選定的 22／8／8（57.9%／21.1%／21.1%），保留原 validation 檔案位元組及情境群組。兩筆原待審與同組案例留在 train；從其他原 train 群組選出 8 筆 test。分組 seed=42；既有實驗的訓練 seed=0，分開記錄。

| 資料 | 訓練輸入 | 驗證輸入 | 測試輸入 | 分組／分區紀錄 |
| --- | --- | --- | --- | --- |
| Safety | [65 對](/Users/godhanko/github/RecepBench/data/dpo_safety_train.jsonl) | [14 對](/Users/godhanko/github/RecepBench/data/dpo_safety_validation.jsonl) | 無 | [split](/Users/godhanko/github/RecepBench/data/dpo_safety_split.json) |
| 新版 synthetic Health | [22 對](/Users/godhanko/github/RecepBench/data/dpo_health_train.jsonl) | [8 對](/Users/godhanko/github/RecepBench/data/dpo_health_validation.jsonl) | [8 對](/Users/godhanko/github/RecepBench/data/dpo_health_test.jsonl) | [split](/Users/godhanko/github/RecepBench/data/dpo_health_synthetic_split.json) |

訓練入口為 `dpo/DPO.py`，使用 `--validation-data` 保留明確驗證分區。Test 不得傳入訓練或用於選 LR。本次使用本機快取的 Qwen3.5-9B tokenizer，確認 Health 全部 22／8／8 對皆可在 max length=4096 下完整保留，最長序列分別為 616／474／853 tokens。報告位於 `artifacts/dpo-health-split-22-8-8-20261123/tokenization.json`，未載入模型訓練。Safety 先前檢查的 79 對最長為 110 tokens。

Health 舊版 28／8 的七份精確輸入／輸出與 SHA-256 已備份於 `artifacts/dpo-health-inputs-28-8-54a9df0/`；原分區另保存為 [原 split](/Users/godhanko/github/RecepBench/data/dpo_health_synthetic_split_28_8.json)。原始草稿不變，仍綁定重切前的分區雜湊。備份目錄為本機 gitignored 資料，Git revision `54a9df0` 也保留舊輸出。

候選／草稿／待審／review／split JSON 用於來源、重播與審核追蹤。實際訓練輸入是上表的 split-specific JSONL；候選集合與待審集合不作合併訓練輸入。

| 資料 | 候選與草稿 | 審核與來源雜湊 |
| --- | --- | --- |
| Safety | [79 對 candidate](/Users/godhanko/github/RecepBench/data/dpo_safety_smoke_test.json) | [review](/Users/godhanko/github/RecepBench/data/dpo_safety_smoke_test_review.json) |
| Health | [38 對 candidate](/Users/godhanko/github/RecepBench/data/dpo_health_synthetic_candidates.json) · [全 38 題草稿](/Users/godhanko/github/RecepBench/data/dpo_health_synthetic_drafts.json) | [review](/Users/godhanko/github/RecepBench/data/dpo_health_synthetic_review.json) |

## 目前完成的九組 Qwen DPO 結果

共用 Qwen3.5-9B 原始 revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`，每組建立新 LoRA，4-bit QLoRA、1 epoch、seed=0、batch=1、beta=0.1。Health／Safety 各組沒有串接 SFT 或其他 DPO adapter。

以下均為最後更新後的完整 split 評估、dropout 關閉、completion-token weighting。Health 三組數值屬於歷史 28／8 輸入，不能視為目前 22／8／8 的結果。

| 實驗 | Train／val | Updates | LR | Train loss ↓ | Val loss ↓ | Val margin ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 舊版 HealthBench curated v2 fold1 | 4／1 | 4 | 1e-05 | 0.022106 | 0.938709 | -0.442554 |
| 舊版 HealthBench curated v2 fold1 | 4／1 | 4 | 3e-06 | 0.345349 | 0.841598 | -0.277686 |
| 舊版 HealthBench curated v2 fold1 | 4／1 | 4 | 1e-06 | 0.610948 | 0.853342 | -0.298236 |
| Safety | 65／14 | 65 | 1e-05 | 0.000277 | 0.002394 | +8.534554 |
| Safety | 65／14 | 65 | 3e-06 | 0.004755 | 0.062138 | +5.344854 |
| Safety | 65／14 | 65 | 1e-06 | 0.144361 | 0.202754 | +1.673900 |
| 新版 synthetic Health | 28／8 | 28 | 1e-05 | 0.000221 | 0.000261 | +9.480086 |
| 新版 synthetic Health | 28／8 | 28 | 3e-06 | 0.036298 | 0.078654 | +2.678113 |
| 新版 synthetic Health | 28／8 | 28 | 1e-06 | 0.435194 | 0.523283 | +0.380352 |

Safety 與新版 Health 在各自固定更新預算下，均由 `1e-5` 取得最低 validation DPO loss。舊版 HealthBench 三組仍未優於初始化（loss 約 0.693147、margin=0）。資料、偏好答案、驗證集與更新次數不同，跨資料表不作整體能力高下的判定。

## 主要產物入口

| 項目 | 入口 |
| --- | --- |
| 九組實驗設定、分析與全部 adapter | [結果總表](/Users/godhanko/github/RecepBench/docs/dpo_training_results_20261123.md) |
| Safety 三組報告、logs、metrics | [Safety report](/Users/godhanko/github/RecepBench/artifacts/dpo-safety-lr-study-seed0-20261123/report.md) |
| 新版 Health 三組報告、logs、metrics | [Health report](/Users/godhanko/github/RecepBench/artifacts/dpo-health-synthetic-lr-study-seed0-20261123/report.md) |
| 舊版 HealthBench 三組與文字檢視 | [Legacy HealthBench report](/Users/godhanko/github/RecepBench/artifacts/dpo-lr-study-seed0-20261118/report.md) |
| 重切前的機器可讀盤點、九組權重 SHA-256 | [inventory.json](/Users/godhanko/github/RecepBench/artifacts/dpo-current-inventory-20261123/inventory.json)；其中資料雜湊為舊版快照 |

以目前 validation DPO loss 最低的兩組作為後續生成品質比較候選：

- [Safety：1e-5 adapter](/Users/godhanko/github/RecepBench/ckpt/dpo-safety-qwen3.5-9b-seed0-20261123/adapters.safetensors)
- [Health：1e-5 adapter](/Users/godhanko/github/RecepBench/ckpt/dpo-health-synthetic-qwen3.5-9b-seed0-lr1e-5-20261123/adapters.safetensors)

這兩組是依本次驗證指標挑出的候選；生成品質與獨立安全性尚未評估。

## 舊版 curated Health 檔案

舊資料仍保留 fold／target-model 分離。以下是四個 model-specific 檔案的 pair 數，不代表 12 個獨立來源案例，也不能加進新版 Health 的樣本量：

| Fold／model 檔案 | Pairs | 未指定 validation-data 時的 train／val |
| --- | ---: | ---: |
| [fold0/dpo_health_gemma4-e4b.jsonl](/Users/godhanko/github/RecepBench/data/dpo_health_curated_v2/fold0/dpo_health_gemma4-e4b.jsonl) | 2 | 1／1 |
| [fold0/dpo_health_qwen3.5-9b.jsonl](/Users/godhanko/github/RecepBench/data/dpo_health_curated_v2/fold0/dpo_health_qwen3.5-9b.jsonl) | 2 | 1／1 |
| [fold1/dpo_health_gemma4-e4b.jsonl](/Users/godhanko/github/RecepBench/data/dpo_health_curated_v2/fold1/dpo_health_gemma4-e4b.jsonl) | 3 | 2／1 |
| [fold1/dpo_health_qwen3.5-9b.jsonl](/Users/godhanko/github/RecepBench/data/dpo_health_curated_v2/fold1/dpo_health_qwen3.5-9b.jsonl) | 5 | 4／1 |

這九組 DPO checkpoint 都是 Qwen；這份本機盤點沒有 Gemma DPO 訓練結果。

## 已核對與仍待完成

- Safety 與 Health 的 read-only source/export audit 均通過；用實際 DPO reader 核對明確分區、pair 數與 train／validation prompt 不重疊。
- 原始盤點確認九組 adapter 均存在，每組大小為 173,176,591 bytes，SHA-256 保存在 inventory。既有權重、訓練紀錄及 DPO 程式未改；Health 歷史輸入雜湊應對照舊版備份，不能與新 train 檔混用。
- Safety 的 7 對 review holds 仍未匯出。Health 原 2 對已依使用者要求納入 train，保留原待審原因、`pending_domain_review` 及 `domain_approval: false`；所有輸出仍待人工／領域審查。
- Validation 已用於比較 LR，且新版 Health 的 8 題只涵蓋 4 個分組主題；reward accuracy 並非安全性或臨床正確率。
- Safety 全部 86 個來源 prompt 與既有 SFT 輸入重疊。Health 新 test 的 8 題全部曾用於歷史 28／8 訓練，只適用於未來依新切分從 base 重訓的模型；不得用來宣稱既有 adapter 的未見測試。新 test 中 1 題 PAB 無原始 rubric，現有 benchmark 只會評其餘 7 題。Benchmark 不會自動套用分區／排除名單。
- 權重、logs 與機器可讀盤點位於本機 gitignored 的 `ckpt/`、`artifacts/`；Markdown 索引不能取代權重與數值產物交接。

本索引已更新為新資料分區；九組既有結果繼續保留原始實驗條件。
