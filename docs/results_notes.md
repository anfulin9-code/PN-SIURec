# 参考结果说明

`results/reference/` 保存当前代码在 seed=2024 下的单种子完整输出，用于快速检查环境是否能从数据生成、训练执行到评估。`results/summary.csv` 是 2026-07-27 在已验证 Windows CPU 环境中重新运行 40 次训练得到的五种子均值与样本标准差。

## 五种子验证均值

| 设置 | 方法 | Recall@20 | NDCG@20 | Coverage | TailExposure | PrefJSD | NeighborRetention | FalseNeighborRate |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| high | LightGCN | 0.0542 | 0.0347 | 0.8773 | 0.0343 | 0.1636 | 0.1043 | 0.2690 |
| high | SIURec-Lite | 0.0605 | 0.0393 | 0.9973 | 0.1761 | 0.1638 | 0.1119 | 0.2825 |
| high | NeighborSmooth | 0.1044 | 0.0645 | 0.8070 | 0.0245 | 0.1646 | 0.3965 | 0.0566 |
| high | PN-SIURec | 0.1243 | 0.0770 | 0.9322 | 0.0896 | 0.1793 | 0.5204 | 0.0322 |
| medium | LightGCN | 0.1817 | 0.1086 | 0.8892 | 0.0916 | 0.2032 | 0.3417 | 0.0057 |
| medium | SIURec-Lite | 0.1817 | 0.1089 | 0.9368 | 0.1296 | 0.2024 | 0.2857 | 0.0113 |
| medium | NeighborSmooth | 0.1834 | 0.1097 | 0.8542 | 0.0860 | 0.2080 | 0.6138 | 0.0020 |
| medium | PN-SIURec | 0.1863 | 0.1105 | 0.9080 | 0.1053 | 0.2047 | 0.6362 | 0.0049 |

未四舍五入的数值和标准差以 `results/summary.csv` 为准。

## 当前代码支持的结论

- 高污染下，PN-SIURec 相对 SIURec-Lite 的 Recall/NDCG 均明显提高；
- 邻域保持率提高，伪邻居率降低，方向在五个种子上稳定；
- NeighborSmooth 已是强排序基线，但完整 PN-SIURec 恢复了 Coverage 和 TailExposure；
- 中等污染下 NDCG 增益收缩到约 1.44%，支持“条件性收益”而非无条件改进；
- 按训练期观察偏好计算的 PrefJSD 没有改善，因此当前代码不支持“校准同时提升”的结论。

## 如何重新生成

```bash
python scripts/run_all.py
```

最后应看到：

```text
verification passed: 40 runs are complete and all preregistered trends hold
```

PyTorch、CPU 指令集和操作系统差异可能影响最后几位小数；完整运行组合和预注册方向必须保持一致。
