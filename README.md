# PN-SIURec

[![tests](https://github.com/anfulin9-code/PN-SIURec/actions/workflows/test.yml/badge.svg)](https://github.com/anfulin9-code/PN-SIURec/actions/workflows/test.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

本仓库是调研报告《图协同推荐中的偏好邻域保持均匀性学习》的配套预研代码。它使用 LightGCN 作为图推荐主干，在 `SIURec-Lite` 逐层全局均匀性对照上，研究可靠偏好邻域保护、动态 false-neighbor 分离和物品侧分散预算能否缓解伪邻域污染。

> **研究边界：**这是合成 PN-Stress 环境中的机制预研，不是完整 SIURec 官方复现，也不是公开真实数据集上的 SOTA 结果。`SIURec-Lite` 未实现原论文的伪交互和一次性多目标权重搜索。

## V2 实验协议

新版实验不再依赖一张固定合成图和五次训练重复，而采用：

- 低/中/高三档污染，模型超参数保持一致；
- 5 个独立数据生成种子 × 每图 3 个训练种子；
- 5 种方法，共 `3 × 5 × 5 × 3 = 225` 次训练；
- 先在每张图内平均训练重复，再以 5 张独立图为统计单位；
- 同时报告配对差值、95% 置信区间、配对 t 检验与 Holm 多重检验校正；
- BPR 训练和 Top-K 评估统一使用点积打分；
- 区分含噪训练观察偏好的 `Observed-PrefJSD` 与合成真实偏好的 `Clean-PrefJSD`；
- 每个用户的训练交互数在中心值上下浮动，使证据收缩和可靠性门控真正产生用户差异；
- 验证脚本只检查数据完整性和数值有效性，不把“PN 必须胜出”写成通过条件。

## 方法与消融

| 方法 | 训练目标/操作 | 用途 |
|---|---|---|
| `lightgcn` | LightGCN + BPR | 基础图协同过滤 |
| `siurec_lite` | BPR + 各传播层用户/物品全局均匀性 | 无差别逐层排斥对照 |
| `neighbor_residual` | BPR + 固定可靠邻域残差 | 控制训练期主题侧信息本身的作用 |
| `pn_relation` | 自适应邻域残差 + 逐层保护/分离 | 检验关系约束及其覆盖坍缩风险 |
| `pn_siurec` | `pn_relation` + 物品侧分散预算 | 完整受控预研方案 |

PN 方法使用按证据量和偏好集中度门控的用户级残差。逐层调度中，浅层保护权重较高，深层 false-neighbor 分离权重较高。动态分离在每层随机候选池内挖掘“嵌入近、训练偏好远”的困难用户；无有效候选的锚点被跳过。

## 主要结果

以下均值先在每张图内平均 3 个训练种子，再跨 5 张图汇总。完整结果见 [`results/summary.csv`](results/summary.csv)，配对统计见 [`results/paired_statistics.csv`](results/paired_statistics.csv)。

| 污染 | 方法 | Recall@20 | NDCG@20 | Coverage@20 | Clean-PrefJSD↓ | 邻域保持↑ | 伪邻居率↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| 低 | SIURec-Lite | 0.1869 | 0.1112 | 0.5779 | 0.0433 | 0.2572 | 0.0007 |
| 低 | PN-SIURec | 0.1875 | 0.1117 | 0.5516 | 0.0448 | 0.5656 | 0.0017 |
| 中 | SIURec-Lite | 0.1734 | 0.1031 | 0.7331 | 0.0549 | 0.2177 | 0.0170 |
| 中 | PN-SIURec | 0.1758 | 0.1053 | 0.6192 | 0.0492 | 0.6115 | 0.0036 |
| 高 | SIURec-Lite | 0.0594 | 0.0356 | 0.9008 | 0.3538 | 0.0887 | 0.2760 |
| 高 | PN-SIURec | 0.0973 | 0.0590 | 0.8023 | 0.2357 | 0.5084 | 0.0818 |

高污染下，PN-SIURec 相对 SIURec-Lite 的 Recall 和 NDCG 分别提高 63.87% 和 65.64%，Clean-PrefJSD 降低 33.40%；三项 95% 置信区间均不跨 0，且 Holm 校正后 `p < 1e-5`。但 Coverage 下降 10.93%，TailExposure 也较低，说明结果是排序/真实偏好恢复与全局多样性的 Pareto 折中，而不是全面胜出。

低污染下排序没有显著差异；中污染下 Recall/NDCG 只有小幅且不显著的平均提升。收益随污染增强而放大，支持“PN 是针对伪邻域污染的结构化修正，而非通用增强模块”这一限定结论。

相对 `pn_relation`，高污染下完整 PN-SIURec 将 Coverage 从 0.3282 恢复到 0.8023，同时提高 Recall/NDCG，说明物品侧分散不是装饰性正则，而是避免关系约束造成覆盖坍缩的必要组成。

## 安装

需要 Python 3.10 或更高版本：

```bash
git clone https://github.com/anfulin9-code/PN-SIURec.git
cd PN-SIURec
python -m venv .venv
python -m pip install -r requirements.txt
```

Windows PowerShell 激活环境：

```powershell
.\.venv\Scripts\Activate.ps1
```

## 复现

快速测试：

```bash
pytest -q
```

单个组合：

```bash
python run_experiment.py --config configs/stress_high.yaml --method pn_siurec --data-seeds 3101 --train-seeds 2024
```

完整 225 次实验、层级汇总和完整性验证：

```bash
python scripts/run_all.py
```

输出包括：

- `results/raw/*_runs.csv`：225 次逐运行指标；
- `results/raw/*_metadata.json`：配置、方法、种子和软件环境；
- `results/summary_by_data_seed.csv`：每张图内平均训练重复后的结果；
- `results/summary.csv`：跨 5 张图的均值与标准差；
- `results/paired_statistics.csv`：配对差值、95% CI、原始 p 值和 Holm 校正 p 值。

## 指标口径

- `recall` / `ndcg`：测试集全物品 Top-20 排序，测试时屏蔽训练和验证物品；
- `coverage`：所有用户推荐列表覆盖的物品比例；
- `tail_exposure`：推荐位置中训练度数最低 20% 物品的比例；
- `pref_jsd_observed`：推荐主题分布与含噪训练观察偏好的 JSD；
- `pref_jsd_clean`：推荐主题分布与合成潜在真实偏好的 JSD，仅用于评估；
- `neighbor_retention`：嵌入近邻与训练期可靠偏好邻域的重合程度；
- `false_neighbor_rate`：嵌入近邻中训练偏好相似度低于阈值的比例。

详细方法、统计单位和结果解释分别见 [`docs/method.md`](docs/method.md)、[`docs/reproducibility.md`](docs/reproducibility.md) 和 [`docs/results_notes.md`](docs/results_notes.md)。

## 仍未解决的问题

本实验仍使用合成主题和 `SIURec-Lite`，机制指标也由训练期偏好关系定义。正式研究仍需在 SIURec 官方代码和 Gowalla、Yelp2018、Amazon-Book 等公开数据上验证，并加入主题侧信息公平对照、运行成本和超参数敏感性分析。

本项目采用 [MIT License](LICENSE)。作者：安富麟。
