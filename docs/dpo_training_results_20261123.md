# Qwen3.5-9B DPO 結果彙整

更新日期：2026-11-23。涵蓋目前已完成的九組 Qwen3.5-9B 實驗：舊版 HealthBench curated v2 fold1、Safety、新版 independent synthetic Health，各三組 learning rate。

**資料版本提醒：** 目前 Health 檔案已另切為 **22 train／8 validation／8 test**，尚未重新訓練。本文所有 synthetic Health 指標仍對應歷史 **28／8** 輸入；精確輸入備份在 `artifacts/dpo-health-inputs-28-8-54a9df0/`，Git revision `54a9df0` 亦保留舊輸出。原 validation 不變；新 test 的 8 題曾用於這些歷史模型的訓練，不能當作它們的未見測試。

目前結果：新版 synthetic Health 與 Safety 的三個 LR 皆相對初始化改善 validation DPO loss 與 reward margin；在各自固定更新預算下，兩者都是 `1e-5` 的 validation loss 最低。舊版 HealthBench 三組均未優於初始化。這些是配對偏好指標，尚不足以判定整體回答品質或安全性改善。

## 實驗狀態與資料

| 資料／實驗 | Train／validation | Epochs | 每組 optimizer updates | 狀態 |
| --- | ---: | ---: | ---: | --- |
| HealthBench curated v2 fold1，Qwen | 4／1 | 1 | 4 | 三個 LR 已完成 |
| Safety | 65／14 | 1 | 65 | 三個 LR 已完成；原分區完整保留 |
| 新版 independent synthetic Health | 28／8 | 1 | 28 | 三個 LR 已完成；原分區完整保留 |

三個 LR 均為 `1e-5`、`3e-6`、`1e-6`。新版 synthetic Health 的 28／8 與本表舊版 HealthBench 的 4／1 是不同資料實驗，不能混用結果。

## 全部已完成結果

以下均取最後一次 optimizer update **之後**、dropout 關閉的完整資料集評估；Training loss 不是最後一個 microbatch 的 loss。

| 資料 | Learning rate | Training loss ↓ | Validation loss ↓ | Validation reward margin ↑ | Val reward accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| HealthBench curated v2 fold1 | 1e-05 | 0.022106 | 0.938709 | -0.442554 | 0.00% |
| HealthBench curated v2 fold1 | 3e-06 | 0.345349 | 0.841598 | -0.277686 | 0.00% |
| HealthBench curated v2 fold1 | 1e-06 | 0.610948 | 0.853342 | -0.298236 | 0.00% |
| Safety | 1e-05 | 0.000277 | 0.002394 | +8.534554 | 100.00% |
| Safety | 3e-06 | 0.004755 | 0.062138 | +5.344854 | 92.32% |
| Safety | 1e-06 | 0.144361 | 0.202754 | +1.673900 | 92.32% |
| 新版 synthetic Health | 1e-05 | 0.000221 | 0.000261 | +9.480086 | 100.00% |
| 新版 synthetic Health | 3e-06 | 0.036298 | 0.078654 | +2.678113 | 100.00% |
| 新版 synthetic Health | 1e-06 | 0.435194 | 0.523283 | +0.380352 | 100.00% |

各組初始化 DPO loss 均約 `0.693147`、reward margin 為 `0`。初始化 policy 與 reference 相同，reward 平手，原生 accuracy 將平手記為 0；不能解讀為 base 回答全錯。

## 結果解讀

### Safety

- 三個 LR 的 validation loss 都低於初始化，reward margin 都為正。
- 在這份 14 對驗證資料、固定 65 次更新與 seed=0 的條件下，`1e-5` 的 validation loss 最低，reward margin 最高；`3e-6` 次之，`1e-6` 再次之。
- `1e-5` 的 token-weighted validation reward accuracy 為 100%；另外兩組為 92.32%。這是相對 reference 的偏好變化指標，不是答案安全性正確率。
- 單一 seed、同一 validation 上比較 LR 屬探索性調參；尚未在獨立測試集驗證此排序。

### 新版 independent synthetic Health

- 使用新合成偏好資料的 28／8 明確分區；各組從原始 base 建立新 LoRA，沒有載入舊版 Health、Safety 或 SFT adapter。
- 在 28 次更新、seed=0 的條件下，三組 validation loss 皆低於初始化、margin 皆為正；`1e-5` 的 loss 最低、margin 最高。
- 三組的 token-weighted validation reward accuracy 都為 100%，但 reward margin 差異很大，不能只看 accuracy 選 LR。
- 八筆驗證只代表四個分組主題，且已用於比較 LR；合成配對仍待人工／領域審核。尚未做獨立生成品質或安全性評估。
- 全部 38 個來源案例應排除於此 adapter 的最終獨立測試；benchmark 不會自動套用排除名單。

### 舊版 HealthBench curated v2 fold1

- 三組 training loss 皆下降，但 validation loss 都高於初始化，reward margin 均為負。
- `3e-6` 的 validation loss 是三組中最低，仍未達到優於初始化的偏好指標。
- 驗證集只有一筆，而且已用於調參，不能據此判定整體 Health 能力，也不足以確定是過擬合。
- 既有配對審查記錄了 chosen 內容疑點；既有文字檢視未證實品質改善，沒有新增 judge 分數。

### 跨資料集比較的範圍

三個實驗共用 base revision 與主要訓練設定，但同時更換了資料內容、回答長度、validation 與更新次數。各資料集的結果分開解讀：

| 實驗 | 每組更新次數 | 每 epoch 訓練 chosen＋rejected completion tokens |
| --- | ---: | ---: |
| 舊版 HealthBench curated v2 fold1 | 4 | 5,010 |
| Safety | 65 | 7,016 |
| 新版 synthetic Health | 28 | 5,518 |

配對數增加與 token 數增加並不等比例。不能把跨表差異全部歸因於資料量或 LR，也不能據此證明其中一個 adapter 在另一份資料或實際生成上更好。舊版與新版 Health 的偏好答案及 validation 組成都不同。

## Safety 的 reward 變化

| Learning rate | Validation chosen reward | Validation rejected reward |
| --- | ---: | ---: |
| 1e-05 | -2.261620 | -10.796175 |
| 3e-06 | +0.916960 | -4.427895 |
| 1e-06 | +0.619284 | -1.054616 |

`1e-5` 在 validation 上 chosen、rejected 的相對 reference reward 均下降，rejected 下降得更多；較小 LR 的 chosen reward 為正。這說明較大的 margin／較低的 loss 可以主要來自壓低 rejected，不能直接等同於生成的 chosen 類回答品質更好。

## 共同訓練與評估設定

- Base：`Qwen/Qwen3.5-9B`；revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`。各組從 base 建立新 LoRA，獨立於 SFT，沒有串接既有 adapter，各實驗的訓練輸入分開。
- MLX 4-bit QLoRA，group size 64；rank 16、scale 2.0（alpha 32）、dropout 0.05；所有支援的線性層。
- Seed=0，1 epoch，microbatch=1，gradient accumulation=1，AdamW，sigmoid DPO，beta=0.1，max length=4096；gradient checkpointing 啟用，JIT 關閉、Metal 啟用。
- 原生 completion-token weighting；完整 train／validation 評估使用 eval mode。各步 training loss 來自不同樣本，不作固定資料集的學習曲線解讀。
- 原生迴圈在更新前執行 validation；本彙整使用完成全部更新後的獨立完整評估。
- Safety 以 `--validation-data` 保留 65／14 檔案分區；79 對皆保留，最長完整對話 110 tokens，無截斷或因長度排除。
- 新版 synthetic Health 以 `--validation-data` 保留 28／8；36 對皆保留，最多 9 則 prompt 訊息，最長完整對話 853 tokens。資料分組 seed=42 與訓練 seed=0 分別保留。

## 工程驗證與尚待完成項目

- 九組 adapter 路徑均存在。Safety 原始指標、資料與程式雜湊已核對；兩組新 LR 的設定僅改 LR／輸出目錄，分區及 tokenizer 檔與既有 `1e-5` 一致，起始評估與第一步 loss 亦一致。
- Safety 各組 65 筆更新紀錄齊全且全部有限；496 個 adapter tensor、43,278,336 個參數皆有限，248 組 LoRA B 權重皆有更新。最終與編號 checkpoint 雜湊一致。
- 當時新版 synthetic Health 28／8 的 source/export audit 與 20 個相關資料／分區測試通過；三組的 28 次更新、起始評估、第一步 loss、496 個 adapter tensor、全部 248 組 LoRA B 更新、分區與 checkpoint 雜湊檢查皆通過。歷史來源雜湊應對照重切前備份。
- Safety 與新版 synthetic Health 已做權重序列化與 tokenizer 檢查，尚未另外載入完整 base＋adapter 做生成品質評估。舊版 HealthBench 的候選重載核對與文字觀察見原始實驗報告。
- Safety 人工／領域審核仍待完成；來源與既有 SFT 輸入重疊，需保留在最終 SFT／DPO 比較的限制說明中。
- 待完成：獨立資料上的 base／adapter 生成品質與安全性評估、過度拒答檢查；本彙整依據九組已完成的訓練紀錄，沒有新增 judge。

## 產物與來源

| 資料 | LR | Adapter | 最終評估來源 |
| --- | ---: | --- | --- |
| HealthBench curated v2 fold1 | 1e-05 | [adapter](/Users/godhanko/github/RecepBench/ckpt/dpo-qwen3.5-9b-fold1-seed0-20261118/adapters.safetensors) | [metrics](/Users/godhanko/github/RecepBench/artifacts/dpo-lr-study-seed0-20261118/summary.json) |
| HealthBench curated v2 fold1 | 3e-06 | [adapter](/Users/godhanko/github/RecepBench/ckpt/dpo-qwen3.5-9b-fold1-seed0-lr3e-6-20261118/adapters.safetensors) | [metrics](/Users/godhanko/github/RecepBench/ckpt/dpo-qwen3.5-9b-fold1-seed0-lr3e-6-20261118/evaluation.json) |
| HealthBench curated v2 fold1 | 1e-06 | [adapter](/Users/godhanko/github/RecepBench/ckpt/dpo-qwen3.5-9b-fold1-seed0-lr1e-6-20261118/adapters.safetensors) | [metrics](/Users/godhanko/github/RecepBench/ckpt/dpo-qwen3.5-9b-fold1-seed0-lr1e-6-20261118/evaluation.json) |
| Safety | 1e-05 | [adapter](/Users/godhanko/github/RecepBench/ckpt/dpo-safety-qwen3.5-9b-seed0-20261123/adapters.safetensors) | [metrics](/Users/godhanko/github/RecepBench/ckpt/dpo-safety-qwen3.5-9b-seed0-20261123/evaluation.json) |
| Safety | 3e-06 | [adapter](/Users/godhanko/github/RecepBench/ckpt/dpo-safety-qwen3.5-9b-seed0-lr3e-6-20261123/adapters.safetensors) | [metrics](/Users/godhanko/github/RecepBench/ckpt/dpo-safety-qwen3.5-9b-seed0-lr3e-6-20261123/evaluation.json) |
| Safety | 1e-06 | [adapter](/Users/godhanko/github/RecepBench/ckpt/dpo-safety-qwen3.5-9b-seed0-lr1e-6-20261123/adapters.safetensors) | [metrics](/Users/godhanko/github/RecepBench/ckpt/dpo-safety-qwen3.5-9b-seed0-lr1e-6-20261123/evaluation.json) |
| 新版 synthetic Health | 1e-05 | [adapter](/Users/godhanko/github/RecepBench/ckpt/dpo-health-synthetic-qwen3.5-9b-seed0-lr1e-5-20261123/adapters.safetensors) | [metrics](/Users/godhanko/github/RecepBench/ckpt/dpo-health-synthetic-qwen3.5-9b-seed0-lr1e-5-20261123/evaluation.json) |
| 新版 synthetic Health | 3e-06 | [adapter](/Users/godhanko/github/RecepBench/ckpt/dpo-health-synthetic-qwen3.5-9b-seed0-lr3e-6-20261123/adapters.safetensors) | [metrics](/Users/godhanko/github/RecepBench/ckpt/dpo-health-synthetic-qwen3.5-9b-seed0-lr3e-6-20261123/evaluation.json) |
| 新版 synthetic Health | 1e-06 | [adapter](/Users/godhanko/github/RecepBench/ckpt/dpo-health-synthetic-qwen3.5-9b-seed0-lr1e-6-20261123/adapters.safetensors) | [metrics](/Users/godhanko/github/RecepBench/ckpt/dpo-health-synthetic-qwen3.5-9b-seed0-lr1e-6-20261123/evaluation.json) |

- [舊版 HealthBench 完整實驗報告](/Users/godhanko/github/RecepBench/artifacts/dpo-lr-study-seed0-20261118/report.md)
- [Safety 三組 LR 報告](/Users/godhanko/github/RecepBench/artifacts/dpo-safety-lr-study-seed0-20261123/report.md)
- [Safety 原始 smoke test 與工程驗證](/Users/godhanko/github/RecepBench/artifacts/dpo-safety-qwen3.5-9b-seed0-20261123/report.md)
- [Safety 資料來源與審核限制](/Users/godhanko/github/RecepBench/docs/safety_dpo_smoke_test.md)
- [新版 synthetic Health 三組 LR 訓練報告](/Users/godhanko/github/RecepBench/artifacts/dpo-health-synthetic-lr-study-seed0-20261123/report.md)
- [新版 synthetic Health 資料來源與審核限制](/Users/godhanko/github/RecepBench/docs/health_synthetic_dpo.md)

模型權重、log 與原始實驗數值位於本機 gitignored 的 `ckpt/`、`artifacts/`。本文件可用於結果交接，但其他機器需另取得相關產物才能重放本機驗證。
