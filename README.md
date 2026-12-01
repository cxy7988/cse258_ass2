# CSE 258 Assignment 2：Twitch 下一个主播推荐

任务 1：给定用户的观看历史，预测其下一个会看的主播。

## 目录结构

| 路径 | 说明 |
|---|---|
| `Assignment 2.pdf` | 作业说明 |
| `data_split/` | 按时间切分好的数据（见下） |
| `task1_split.py` | 任务 1 的模型、调参和测试 |
| `export_split.py` | 由原始 `100k_a.csv` 重新生成 `data_split/` |
| `task1_split_results/` | `task1_split.py` 的输出，说明见该目录的 README |

`100k_a.csv`（109 MB）超过 GitHub 单文件上限，不在仓库里。没有它时，`task1_split.py` 会自动读取 `data_split/`；只有 `export_split.py` 必须有它。

## 数据切分

按开始时间排序，时间单位推断为 10 分钟（待对照数据集官方说明确认）。

| 文件 | 记录数 | 开始时间步 |
|---|---|---|
| `train.csv.gz` | 2,441,054 | 0–4993 |
| `val.csv.gz` | 304,897 | 4994–5570 |
| `test.csv.gz` | 305,782 | 5571–6147 |
| `val_cases.csv.gz` | 64,621 | 验证题目：每个用户在验证时段的第一条记录 |
| `test_cases.csv.gz` | 63,745 | 测试题目：每个用户在测试时段的第一条记录 |

列：`user_id, stream_id, streamer, start, stop, row`。列名为推断所加（原文件无表头），`row` 是原文件行号（从 0 开始）。读取：`pd.read_csv('data_split/train.csv.gz')`。

## 评估约定

- 用 train 训练、val 调参（选 NDCG@10 最高的参数）；再用 train + val 重训，在测试题目上评估。
- 测试集不用于调参或选模型。
- 在训练时出现过的全部主播中排序，不过滤用户看过的主播（重复观看也是有效答案）。
- 新用户或推荐不足 10 个时，用全局热门补足；训练中没出现过的主播记为未命中。
- 指标：Hit@1、Hit@10、NDCG@10、MRR@10，并按“看过 / 没看过的主播”分别报告 Hit@10。
- baseline 为个人历史：按观看次数排序，次数相同时最近看过的优先。

## 运行

依赖：`numpy pandas scipy numba torch implicit`

```bash
export OPENBLAS_NUM_THREADS=1
python3 task1_split.py tune
python3 task1_split.py test
```
