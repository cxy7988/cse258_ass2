# CSE 258 Assignment 2：Twitch 直播推荐

给定用户的观看历史和某一时刻正在直播的主播，对在线主播排序，预测用户接下来看谁。

测试集结果（NDCG@10）：baseline（REP，最近 32 条历史）.479，最好的单模型 LiveRec .610，融合 5 个模型 .629，**融合 + 重排 .652**。完整结果、消融和注意事项见 [results/SUMMARY.md](results/SUMMARY.md)。

## 目录

```
├── live_rec/             核心代码（库）
├── data/                 数据
├── results/              所有结果
├── server/               在 UCSD DSMLP 上跑 GPU 任务的脚本
├── *.py / *.sh           各步骤的运行脚本
├── Assignment 2.pdf      作业说明
├── recsys21b.pdf         参考论文
└── agent.md              给 AI 助手的规则（GPU 用完要释放）
```

### `live_rec/`

| 文件 | 作用 |
|---|---|
| `data.py` | 读数据；算出每个时间步有哪些主播在线；时间切分 |
| `seqdata.py` | 为每条记录取最近 32 条历史，按时间步组成训练 batch |
| `evaluation.py` | 排序与指标（Hit@1、Hit@10、Hit@10‑new、Hit@10‑rep、NDCG@10） |
| `baselines.py` | REP（个人历史）、POP、POP‑live、MF‑BPR |
| `classic.py` | FPMC、TF-IDF、Jaccard |
| `models.py` | 神经网络模型：GRU4Rec、NARM、SASRec、FMLP‑Rec、RepeatNet、LiveRec、DIN、LightGCN |
| `zoo.py` | 载入训练好的模型，给（查询，在线主播）打分 |
| `stack.py` | 处理导出的分数：名次、指标、按查询标准化 |
| `rerank_data.py` | 重排的候选池和特征 |

### 运行脚本

| 文件 | 作用 |
|---|---|
| `check_eval.py` | 用暴力方法核对评估代码 |
| `tune_baselines.py` | 用 REP 选滑动窗口，调 MF‑BPR |
| `run_models.py` | 训练 8 个神经网络模型，在 val 上早停 |
| `run_tune.py` | 试几个模型的其他超参 |
| `export_scores.py` | 把模型在 rerank / val / test 上的分数存成数组 |
| `fusion.py` | 融合模型：权重在 train_rerank 拟合，成员在 val 上选 |
| `rerank_models.py` | 训练 11 个重排模型，在 val 上比较 |
| `tune_rerank.py` | 调重排模型，做集成 |
| `ablate_rerank.py` | 重排的特征和候选池消融 |
| `run_ablation.sh` | 基础模型消融（历史长度、时间信息、不过滤主播） |
| `run_stage2.sh` | 依次跑融合、重排、调优、消融 |
| `check_classic.py`、`tune_classic.py`、`final_classic.py` | FPMC / TF-IDF / Jaccard：核对、val 调参、最终评估（不进融合和重排） |
| `final_eval.py` | 最终评估；`test` 的结果已存在时拒绝重跑 |

### `data/`

| 文件 | 内容 |
|---|---|
| `100k_a_filtered.csv` | 过滤后的全部记录（Git LFS）；代码默认读它 |
| `100k_a_filtered_split/` | 上面的数据按时间切成的 4 份 |
| `DataDescription.docx` | 数据说明 |

列依次为 `user, stream, streamer, start, stop`，没有表头；时间单位是 10 分钟一步。过滤规则是去掉交互少于 5 次的用户和少于 3 次的主播。未过滤的 `100k_a.csv` 不在仓库里，只有 `run_ablation.sh` 的"不过滤主播"实验需要它。

| 切分 | 时间步 | 条数 | 用途 |
|---|---|---|---|
| train_main | 0–5715 | 2,695,414 | 训练基础模型 |
| train_rerank | 5716–5859 | 73,475 | 训练融合和重排 |
| val | 5860–6003 | 72,707 | 选模型、早停 |
| test | 6004–6147 | 74,370 | 最终评估 |

### `results/`

| 文件 | 内容 |
|---|---|
| `SUMMARY.md` | 结果总结，先看这个 |
| `final_test.csv`、`final_val.csv` | 所有模型的最终指标；`*_bootstrap.csv` 是差值的置信区间，`*_ranks.npz` 是每个查询的名次 |
| `final_*_classic.csv`、`chosen_classic.json`、`val_tuning_sim.csv`、`val_tuning_fpmc.csv` | FPMC、TF-IDF、Jaccard 的结果、选中的配置和调参记录 |
| `models/` | 每个基础模型的 val 指标和逐轮记录（SLIST、iALS 已弃用，只留下指标） |
| `models_abl/`、`tune/` | 基础模型消融、调优结果 |
| `val_window.csv` | 滑动窗口 8/16/24/32 的比较 |
| `fusion.json`、`fusion_val.csv` | 融合的成员、权重和 val 指标 |
| `rerank_base.json` | 重排用到的 9 个基础模型 |
| `rerank/` | 重排的 val 指标、消融；`*.npy` 是 val 预测（LFS） |
| `ckpt/` | 训练好的模型（LFS） |
| `scores/` | 各模型的分数数组（LFS，约 5.6 GB） |
| `logs/` | 运行日志 |
| `archive_11models/` | 删掉 SLIST 和 iALS 之前的结果 |

## 下载

权重和分数合计约 6.6 GB，用 Git LFS 存放。只要代码和表格：

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/cxy7988/cse258_ass2.git
```

之后按需下载，比如只要数据和权重：

```bash
git lfs pull --include "data/*,results/ckpt/*"
```

## 运行

```bash
pip install -r requirements.txt
```

从头复现的顺序（有 GPU 时自动使用 CUDA 或 Apple MPS）：

1. `python check_eval.py`
2. `python tune_baselines.py`
3. `python run_models.py`
4. `python export_scores.py rerank LiveRec RepeatNet DIN FMLP-Rec SASRec NARM GRU4Rec LightGCN MF-BPR`，再把 `rerank` 换成 `val`、`test` 各跑一次
5. `./run_stage2.sh`
6. `python final_eval.py val`，然后 `python final_eval.py test`
7. `python tune_classic.py`，然后 `python final_classic.py val`、`python final_classic.py test`（依赖第 6 步的名次文件）
