# task1_split_results

`task1_split.py` 的输出目录。协议见上级目录的 `README.md`。

| 文件 | 何时生成 | 内容 |
|---|---|---|
| `best_params.json` | `tune` 全部跑完后 | 每个模型在验证集上 NDCG@10 最高的参数 |
| `tuning_log.json` | `tune` 全部跑完后 | 每组参数的验证集指标 |
| `test.csv` | `test` 跑完后 | 各模型的测试集指标和耗时（秒） |
| `vs_baseline.csv` | `test` 跑完后 | 各模型与个人历史的 NDCG@10 之差，及 95% 配对 bootstrap 置信区间（按用户重采样 1000 次） |

## 指标列

- `hit1`、`hit10`：真实主播排在第 1 名 / 前 10 名的比例
- `ndcg10`、`mrr10`：考虑名次的指标，只算前 10 名
- `hit10_repeat`：答案是用户看过的主播时的 Hit@10
- `hit10_new`：答案是用户没看过的主播时的 Hit@10（含训练中未出现的主播）

## 模型

Popularity（全局热门）、Personal history（个人历史，baseline）、Recency（最近观看）、Markov chain（上一个主播的转移）、ItemCF、ALS、BPR、FPMC。前四个没有需要调的参数。
