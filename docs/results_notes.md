# V2 结果说明

本结果于 2026-07-28 在 Windows CPU 环境中运行。225次训练全部完成，8项测试通过，完整性验证通过。

## 1. PN-SIURec 相对 SIURec-Lite

| 污染 | Recall变化 | NDCG变化 | Clean-PrefJSD变化 | Coverage变化 | 解释 |
|---|---:|---:|---:|---:|---|
| 低 | +0.0005，p=0.629 | +0.0005，p=0.382 | +0.0015，Holm p=0.059 | −0.0263，p=0.376 | 排序无可辨别收益 |
| 中 | +0.0024，p=0.363 | +0.0022，p=0.122 | −0.0056，Holm p=0.097 | −0.1139，Holm p=0.002 | 几何改善，排序收益不显著且覆盖有代价 |
| 高 | +0.0379，Holm p<1e−5 | +0.0234，Holm p<1e−5 | −0.1182，Holm p<1e−5 | −0.0985，Holm p=0.001 | 强污染下显著恢复排序和干净偏好，但不全面胜出 |

高污染的相对变化为 Recall +63.87%、NDCG +65.64%、Clean-PrefJSD −33.40%、NeighborRetention +473.31%、FalseNeighborRate −70.37%、Coverage −10.93%。五张独立图上的方向一致。

Observed-PrefJSD 在高污染下差值仅 +0.0002，95% CI 为 `[−0.0073, 0.0078]`，Holm p=0.936；因此不能声称观察偏好校准改善或恶化。Clean-PrefJSD 的显著改善说明旧版单一PrefJSD口径确实混淆了“贴合含噪训练分布”和“恢复生成真实偏好”。

## 2. 物品侧分散消融

高污染下，PN-Relation 的 Coverage 只有0.3282、Recall为0.0425；加入物品侧分散后，完整PN-SIURec达到0.8023和0.0973。相对PN-Relation，Coverage增加0.4741、Recall增加0.0547，五张图方向一致，Holm校正后均显著。

完整PN的FalseNeighborRate为0.0818，高于PN-Relation的0.0444。这说明物品侧分散通过放松过强局部收缩恢复候选空间，同时牺牲部分极致的伪邻居压缩，构成可解释的Pareto移动。

## 3. 结论边界

- 低污染下PN没有排序优势，且Clean-PrefJSD略差；
- 中污染下排序只呈小幅趋势，不可写成显著提升；
- 高污染下排序、干净偏好恢复和局部邻域修复均稳定提升；
- 相对SIURec-Lite，完整PN仍损失Coverage与TailExposure；
- 结果支持“针对强伪邻域污染的结构化修正”，不支持“通用替代SIURec”。

详细数值以 `results/summary.csv` 和 `results/paired_statistics.csv` 为准。
