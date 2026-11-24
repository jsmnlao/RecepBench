# 目前資料與 DPO 實驗索引

盤點日期：2026-11-23T16:16:05.055474-08:00。本次僅核對與整理檔案、既有訓練結果，沒有啟動新訓練、生成或 judge。

目前有兩份獨立 pilot：Safety 與新版 synthetic Health，合計 93 對 training、22 對 validation、9 對待審；可用輸出為 115 對。兩份資料各自獨立訓練。舊版 curated HealthBench 實驗另行保留，不能加進這個獨立樣本總數。

## 原始資料

| 資料 | 數量 | 檔案／用途 |
| --- | ---: | --- |
| Safety | 86 題 | [safety.json](/Users/godhanko/github/RecepBench/data/safety.json)；DPO Safety 的來源池 |
| Health | 38 題 | [health.json](/Users/godhanko/github/RecepBench/data/health.json)；34 題 HealthBench＋4 題專案改寫 PAB |
| Health 原始 rubrics | 400 條，對應 34 題 | [rubrics.json](/Users/godhanko/github/RecepBench/data/rubrics.json)；4 題 PAB 改寫無原始 physician rubric |
| SFT 輸入 | 86 筆 | [sft_training.json](/Users/godhanko/github/RecepBench/data/sft_training.json)；獨立 SFT 輸入，Safety 來源 prompt 與其重疊 |
| Patient profiles | 10 筆 | [patients.json](/Users/godhanko/github/RecepBench/data/patients.json)；後續模擬用，未用於本輪 DPO |

## 本輪使用的 DPO 資料

| 資料 | 原始池 | Train | Validation | 待審 |
| --- | ---: | ---: | ---: | ---: |
| Safety | 86 | 65 | 14 | 7 |
| 新版 synthetic Health | 38 | 28 | 8 | 2 |

Safety 篩選前固定分區為 69／17，排除待審後為 65／14；Health 篩選前為 30／8，排除待審後為 28／8。分組 seed=42，沒有因待審排除而重分派。訓練 seed=0，與資料分組 seed 分開記錄。

| 資料 | 訓練輸入 | 驗證輸入 | 分組／分區紀錄 | 待審專用檔 |
| --- | --- | --- | --- | --- |
| Safety | [65 對](/Users/godhanko/github/RecepBench/data/dpo_safety_train.jsonl) | [14 對](/Users/godhanko/github/RecepBench/data/dpo_safety_validation.jsonl) | [split](/Users/godhanko/github/RecepBench/data/dpo_safety_split.json) | [7 對](/Users/godhanko/github/RecepBench/data/dpo_safety_review_holds.json) |
| 新版 synthetic Health | [28 對](/Users/godhanko/github/RecepBench/data/dpo_health_train.jsonl) | [8 對](/Users/godhanko/github/RecepBench/data/dpo_health_validation.jsonl) | [split](/Users/godhanko/github/RecepBench/data/dpo_health_synthetic_split.json) | [2 對](/Users/godhanko/github/RecepBench/data/dpo_health_synthetic_review_holds.json) |

訓練入口為 `dpo/DPO.py`，本輪皆以 `--validation-data` 指向對應的獨立驗證檔，保存原分區。Safety 最長完整對話 110 tokens，Health 最長 853 tokens；在 max length=4096 下，兩份資料全部保留，多輪脈絡沒有截斷。

候選／草稿／待審／review／split JSON 用於來源、重播與審核追蹤。實際訓練輸入是上表的 split-specific JSONL；候選集合與待審集合不作合併訓練輸入。

| 資料 | 候選與草稿 | 審核與來源雜湊 |
| --- | --- | --- |
| Safety | [79 對 candidate](/Users/godhanko/github/RecepBench/data/dpo_safety_smoke_test.json) | [review](/Users/godhanko/github/RecepBench/data/dpo_safety_smoke_test_review.json) |
| Health | [36 對 candidate](/Users/godhanko/github/RecepBench/data/dpo_health_synthetic_candidates.json) · [全 38 題草稿](/Users/godhanko/github/RecepBench/data/dpo_health_synthetic_drafts.json) | [review](/Users/godhanko/github/RecepBench/data/dpo_health_synthetic_review.json) |

## 目前完成的九組 Qwen DPO 結果

共用 Qwen3.5-9B 原始 revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`，每組建立新 LoRA，4-bit QLoRA、1 epoch、seed=0、batch=1、beta=0.1。Health／Safety 各組沒有串接 SFT 或其他 DPO adapter。

以下均為最後更新後的完整 split 評估、dropout 關閉、completion-token weighting。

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
| 本次機器可讀盤點、九組權重 SHA-256 | [inventory.json](/Users/godhanko/github/RecepBench/artifacts/dpo-current-inventory-20261123/inventory.json) |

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
- 九組 adapter 皆存在，每組大小為 173,176,591 bytes；本次逐一計算 SHA-256 並寫入 inventory。Safety 與新版 Health 的來源資料、DPO 程式雜湊符合各自執行時紀錄；本次整理沒有重跑訓練。
- Safety 的 7 對、Health 的 2 對 review holds 均在專用檔，未進入訓練或 validation。其他輸出也仍是待人工／領域審查的 pilot。
- Validation 已用於比較 LR，且新版 Health 的 8 題只涵蓋 4 個分組主題；reward accuracy 並非安全性或臨床正確率。
- Safety 全部 86 個來源 prompt 與既有 SFT 輸入重疊；Health 全部 38 個來源 ID 已列為該 adapter 最終測試的排除案例。正式測試需要另外的未接觸資料，benchmark 不會自動套用排除名單。
- 權重、logs 與機器可讀盤點位於本機 gitignored 的 `ckpt/`、`artifacts/`；Markdown 索引不能取代權重與數值產物交接。

本次以新增索引整理資料，保留現有路徑與檔案內容。
