# AI CUP 2026 秋季賽 — 圍棋棋力與風格預測競賽 競賽一：從圍棋棋譜集辨識玩家

TEAM_10935。最終提交（sub26）：Public 0.8528、Private 0.8468（第 34 名，共 139 隊）。

方法概要：用序列 Transformer（SeqStyle）把每盤棋嵌入成 256 維風格向量，以對比學習（SupCon）加「集合損失」
（訓練時把同一人的棋拆成 1–3 盤查詢對其餘候選，直接模擬比賽的少盤對多盤）訓練。
每位候選的平均指紋和查詢比對，加上同色比對、少盤題的「逐盤最像」與 CSLS 校正，多個模型等權融合。

## 1. 環境

- Windows 11、Python 3.12.10、CUDA 12.8；GPU：NVIDIA RTX 5070（12 GB）
- 套件：`pip install -r requirements.txt`（torch 2.11、numpy 2.4、scipy 1.17、scikit-learn 1.9、pandas 3.0、numba 0.68）；
  下載外部資料另需 `py7zr`、`curl`、bash。

## 2. 目錄

```
src/       程式（全部指令都在這裡執行）
models/    本隊訓練的模型權重（附 b1、x1、x2 的 *_best.pt）
cache/     中間產物（執行時產生，不附）
external/  Fox 外部棋譜（執行 fox_download.sh 產生，不附）
aicup2026_go_training_v1.1/training/                                 官方訓練集（需自行下載，不附）
aicup2026_player_identification_v2_tests_20261108_fix_readme/tests/  官方測試集（需自行下載，不附）
```

依競賽規定，訓練資料與由訓練資料產生的中間檔都不上傳。

## 3. 模型

SeqStyle（`nn2.py`）：每手一個 token（位置、手數、己方/對方、顏色、吃子、氣、讓子，加 7×7 局部棋盤 patch 嵌入），
6 層 Transformer（d = 256、8 頭、最多 256 手），輸出 [CLS、平均、注意力池化] 串接後投影成 256 維，約 557 萬參數。
`train2.py` 訓練，損失為 SupCon（溫度 0.07）加集合損失（`--setloss`）。

本倉庫附的權重：

| 檔案 | 設定 | 新題型單一模型（本地 val2） |
|---|---|---|
| `models/b1_best.pt` | SupCon + 集合損失，官方資料（不含保留驗證玩家） | 0.693 |
| `models/x1_best.pt` | b1 設定 + Fox 外部玩家佔抽樣一半 | 0.715 |
| `models/x2_best.pt` | x1 換種子 | 0.703 |

最終提交另外用到 b2、b4、b5、fb1、fb2、fb3、f1–f3、c1–c6，這些權重已在賽後清理時刪除，可依下表參數重新訓練
（隨機性使結果不會逐位元相同）。

| 模型 | `train2.py --name <模型>` 的參數（未列出的用預設值：`--steps 40000 --bs 128 --lr 5e-4 --T 256 --d 256 --layers 6 --kper 4 --temp 0.07 --drop 0.1`） |
|---|---|
| c1 | （全用預設值） |
| c2 | `--bs 256 --lr 0.0007` |
| c3 | `--bs 256 --d 384 --layers 8` |
| c4 | `--bs 256 --lr 0.0007 --drop 0.2 --crop 0.5` |
| c5 | `--steps 60000 --bs 256 --lr 0.0007 --drop 0.2 --crop 0.5` |
| c6 | `--bs 256 --d 384 --layers 8 --drop 0.2 --crop 0.5 --seed 6` |
| f1 | `--bs 256 --lr 0.0007 --all_players --drop 0.2 --crop 0.5` |
| f2 | `--steps 60000 --bs 256 --lr 0.0007 --all_players --drop 0.2 --crop 0.5` |
| f3 | `--bs 256 --lr 0.0007 --all_players --drop 0.2 --crop 0.5 --seed 3` |
| b1 | `--bs 384 --lr 0.0007 --kper 6 --drop 0.2 --crop 0.5 --seed 11 --setloss 1.0` |
| b2 | `--bs 384 --lr 0.0007 --kper 8 --drop 0.2 --crop 0.5 --seed 12 --setloss 1.0` |
| b4 | `--bs 384 --lr 0.0007 --kper 6 --drop 0.2 --crop 0.5 --seed 14 --setloss 3.0` |
| b5 | `--steps 80000 --bs 384 --lr 0.0007 --kper 6 --drop 0.2 --crop 0.5 --seed 15 --setloss 1.0` |
| fb1 | `--bs 384 --lr 0.0007 --all_players --kper 6 --drop 0.2 --crop 0.5 --seed 21 --setloss 1.0` |
| fb2 | `--bs 384 --lr 0.0007 --all_players --kper 8 --drop 0.2 --crop 0.5 --seed 22 --setloss 1.0` |
| fb3 | `--bs 384 --lr 0.0007 --all_players --kper 6 --drop 0.2 --crop 0.5 --seed 23 --setloss 1.0` |
| x1 | `--bs 384 --lr 0.0007 --kper 6 --drop 0.2 --crop 0.5 --seed 11 --setloss 1.0 --data train_fox --fox_share 0.5` |
| x2 | `--bs 384 --lr 0.0007 --kper 6 --drop 0.2 --crop 0.5 --seed 12 --setloss 1.0 --data train_fox --fox_share 0.5` |

`--all_players` 的模型（f、fb 系列）連保留的驗證玩家也拿來訓練，只能線上評估。

## 4. 重現最終提交（依序執行，皆在 `src/` 下）

| 步驟 | 指令 | 輸出 |
|---|---|---|
| 1 資料轉檔 | `python prep.py` | `cache/train.npz`、測試候選與查詢 |
| 2 本地驗證集 | `python make_val.py` | `cache/val.npz`（val1 原題型、val2 新題型）、`holdout_players.npy` |
| 3 TF-IDF 基準 | `python run_tfidf2.py` | `cache/sims/tfidf_*.npy`、`pid_*.npy` |
| 4 外部資料（x1、x2 用） | `bash fox_download.sh 6d 5d 1k 5k`<br>`python fox_prep.py` | `external/fox/`、`cache/train_fox.npz` |
| 5 訓練 | `python train2.py --name <模型> <上表參數>` | `models/<模型>_{best,last}.pt` |
| 6 相似度 | `python nn_sims.py ../models/<模型>_best.pt <模型> --test`（fb1–fb3 用 `_last.pt`） | `cache/sims/<模型>_{val1,val2,pub,pub2,priv,priv2}.npy` |
| 7 單盤大驗證集 | `python g1_exp.py b1 b2 b4 b5` | `cache/g1/val1g.npz` 等 |
| 8 同色比對 | `python sims_color.py b1 b2 b4 b5 fb1:last fb2:last fb3:last x1 x2` | `cache/sims/<模型>_sc_*.npy` |
| 9 逐盤最像 | `python sims_max.py b1 b2 b4 b5 fb1:last fb2:last fb3:last x1 x2` | `cache/sims/<模型>_mx_*.npy` |
| 10 融合輸出 | 見下方 | `submissions/sub26_b7_mx2g_fox12.csv` |

```
python ensemble2.py ../submissions/sub26_b7_mx2g_fox12.csv --new b1 b2 b4 b5 fb1 fb2 fb3 --old f1 f2 f3 c1 c2 c3 c4 c5 c6 --wb 1.0 --sc 0.3 --mx 0.5 --mxn 2 --fewx x1,x2
```

- 新題型（候選 600 人 × 10 盤，查詢 1/2/3/5 盤）：b1、b2、b4、b5、fb1、fb2、fb3 七個集合損失模型等權；每個模型為平均指紋 + 0.3 同色比對，經 CSLS 校正；1–2 盤題再加 0.5 ×「逐盤最像」並加入 x1、x2。
- 原題型（候選 400 人 × 100 盤，查詢 5–20 盤）：f1–f3、c1–c6 九個模型 + 0.1 TF-IDF，再做一對一配對。
- `g23_exp.py`：2、3 盤題的大驗證集，用來決定「逐盤最像」延伸到 2 盤題。

## 5. 重要模組

- `prep.py`、`common.py`：讀取官方 CSV、解析 SGF、棋局快取與計分。
- `board.py`、`seqfeat.py`：Numba 加速的圍棋規則重播與每手特徵（吃子、氣、7×7 局部棋盤）。
- `nn2.py`：SeqStyle Transformer 與批次嵌入 `embed2`。`nn.py`：CosFace 損失。
- `train2.py`：SupCon + 集合損失訓練，`--data train_fox --fox_share` 加入外部玩家。
- `feats.py`、`baseline.py`、`tfidf2.py`、`run_tfidf2.py`：TF-IDF 統計基準與 CSLS。
- `nn_sims.py`、`sims_color.py`、`sims_max.py`：平均指紋、同色比對、逐盤最像三種相似度。
- `ensemble2.py`、`submit_baseline.py`：融合與輸出提交檔。

## 6. 外部資源

- Fox 野狐圍棋棋譜：GitHub featurecat/go-dataset（GPL-3.0），下載 6d、5d、1k、5k 四個段位，篩選後 58,400 位玩家、約 287 萬盤，只用於 x1、x2。
- 未使用預訓練模型。

## 7. 開發紀錄

[`docs/競賽流程.md`](docs/競賽流程.md)：11/13～11/24 每天做了什麼、為什麼、結果如何，包括所有淘汰的實驗與模型、線上分數走勢與賽後檢討。
