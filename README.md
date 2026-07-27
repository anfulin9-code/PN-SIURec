# PN-SIURec

[![tests](https://github.com/anfulin9-code/PN-SIURec/actions/workflows/test.yml/badge.svg)](https://github.com/anfulin9-code/PN-SIURec/actions/workflows/test.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

本仓库是调研报告《图协同推荐中的偏好邻域保持均匀性学习》的配套代码，用于复现报告中的 **PN-Stress 受控机制实验**。代码以 LightGCN 为图推荐主干，将逐层全局均匀性对照 `SIURec-Lite` 与偏好邻域保护、动态 false-neighbor 分离和物品侧分散联合起来。

> **研究边界：** 这是合成压力环境中的机制预研，不是 SIURec 官方完整复现，也不是 Gowalla、Yelp2018 或 Amazon-Book 上的 SOTA 结果。`SIURec-Lite` 未实现原论文的伪交互矩阵和一次性多目标权重搜索。

上传压缩包未包含生成原调研报告数值表的旧版训练代码。经清理后的仓库可以从零稳定生成当前 `results/summary.csv`，但不能诚实地声称逐数复现旧表；差异和可支持结论见 [报告数值对齐说明](docs/report_alignment.md)。

## 方法与对照

| 方法 | 训练目标/操作 | 用途 |
|---|---|---|
| `lightgcn` | LightGCN + BPR | 基础图协同过滤对照 |
| `siurec_lite` | BPR + 各传播层用户/物品全局均匀性 | 检验无差别逐层排斥 |
| `neighbor_smooth` | BPR + 可靠邻域残差 + 有上限的邻域保护 | 检验简单邻域平滑是否已足够 |
| `pn_siurec` | BPR + 邻域保护 + 动态混淆分离 + 物品侧均匀性 | 完整受控预研方案 |

可靠邻域只由训练交互统计得到：用户主题分布经过平滑和证据收缩，再保留互惠 Top-k 关系。动态分离只在偏好相似度低于阈值的候选中寻找嵌入最近者；若某个锚点没有有效候选，该锚点不会产生分离损失。

实现细节见 [方法说明](docs/method.md)。

## 仓库结构

```text
configs/                 中等/高污染两种实验配置
src/pn_siurec/           数据、模型、损失、指标和训练实现
scripts/run_all.py       双设置 × 四方法 × 五种子的完整入口
scripts/verify_results.py 运行完整性、数值边界和预注册趋势检查
tests/                   数据隔离、损失边界和端到端训练测试
results/reference/       seed=2024 的单次参考结果
results/summary.csv      本仓库验证环境生成的五种子汇总
run_experiment.py        单设置/单方法实验入口
```

## 安装

需要 Python 3.10 或更高版本。建议使用独立虚拟环境：

```bash
git clone https://github.com/anfulin9-code/PN-SIURec.git
cd PN-SIURec
python -m venv .venv
```

Windows PowerShell：

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Linux / macOS：

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

如需与本次验证环境保持一致，可安装 `requirements-verified.txt`。该文件记录 Python 3.12.13 / Windows CPU 环境中实际通过测试和完整实验的顶层依赖版本。

## 三层复现流程

### 1. 快速测试

```bash
python -m pip install pytest
pytest -q
```

测试覆盖训练/验证/测试物品互斥、互惠邻域、无有效混淆候选时的损失边界，以及四种方法在最小配置上的端到端训练。

### 2. 单种子实验

```bash
python run_experiment.py --config configs/stress_high.yaml --method pn_siurec --seeds 2024
```

原始指标写入 `results/raw/high_runs.csv`，配置、软件版本和设备信息写入 `results/raw/high_metadata.json`。

### 3. 报告使用的完整预研

```bash
python scripts/run_all.py
```

该命令依次运行中等/高污染设置、四种方法和 2024—2028 五个训练种子，共 40 次训练；随后生成 `results/summary.csv` 并执行以下预注册检查：

- 40 次运行无缺失、无重复，所有指标均为有限值并位于 `[0, 1]`；
- 高污染下 PN-SIURec 的 Recall、NDCG 和邻域保持率高于 SIURec-Lite；
- 高污染下 PN-SIURec 的伪邻居率低于 SIURec-Lite；
- PN-SIURec 相比 NeighborSmooth 恢复 Coverage 与 TailExposure。

## 指标口径

- `recall` / `ndcg`：测试集 Top-K 排序指标；
- `coverage`：所有用户推荐列表覆盖的物品比例；
- `tail_exposure`：推荐位置中训练度数最低 20% 物品的比例；
- `pref_jsd`：推荐主题分布与**训练交互观察偏好分布**之间的 Jensen-Shannon 散度；
- `neighbor_retention`：嵌入近邻与训练期可靠偏好邻域的重合程度；
- `false_neighbor_rate`：嵌入近邻中偏好相似度低于可靠邻域阈值（默认 0.50）的比例。训练时混淆候选使用单独的 `false_neighbor_threshold`（默认 0.40）。

相对提升可以超过 100%，但指标原始值始终位于 `[0, 1]`。例如邻域保持率从 0.15 提高到 0.32，绝对增加约 0.17（17 个百分点），相对增幅约 113%。

## 数据隔离与可复现性

1. 数据生成种子固定为 2026，训练种子固定为 2024—2028；
2. 训练、验证和测试物品按用户严格互斥；
3. 可靠邻域只读取训练交互导出的主题计数，不读取验证/测试物品；
4. 测试阶段同时屏蔽训练和验证物品；
5. 每次运行保存完整配置与 Python、NumPy、Pandas、PyYAML、SciPy、PyTorch 版本；
6. CPU 为默认和已验证设备；不同操作系统/指令集可能造成最后几位小数差异。

完整说明见 [复现实验说明](docs/reproducibility.md) 和 [参考结果说明](docs/results_notes.md)。

## 引用与许可

如在调研或后续研究中使用本仓库，请使用 [CITATION.cff](CITATION.cff) 中的元数据。本项目采用 [MIT License](LICENSE)。

作者：安富麟，长江大学未来技术学院人工智能专业。
