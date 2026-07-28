# 报告—代码对齐说明

## 当前权威版本

2026-07-28 的 V2 实验替代了旧版单一数据图、五训练种子结果。更新后的调研报告应只引用：

- `results/summary.csv`；
- `results/summary_by_data_seed.csv`；
- `results/paired_statistics.csv`；
- `results/raw/` 中的225次逐运行结果。

旧报告中“高污染PrefJSD改善14.18%”“Recall提高67.32%”“NDCG提高62.52%”以及旧配对p值均不再使用。

## V2 解决的主要问题

1. 使用五个独立数据生成种子，而非只改变同一图上的训练随机性；
2. 新增低污染设置，形成低—中—高剂量响应；
3. 训练交互数按用户变化，使证据收缩和可靠性门控不再恒定；
4. 区分Observed-PrefJSD与Clean-PrefJSD；
5. 统一BPR训练和Top-K点积评估；
6. 新增NeighborResidual与PN-Relation消融；
7. 以数据图为统计单位，并报告95% CI与Holm校正；
8. 提交逐运行原始CSV，验证脚本只检查数据有效性，不硬编码预期趋势。

## 仍然存在的边界

当前代码仍是SIURec-Lite上的合成机制预研。正式论文贡献仍需要完整SIURec、真实公开数据、侧信息公平基线、成本分析和超参数敏感性实验。
