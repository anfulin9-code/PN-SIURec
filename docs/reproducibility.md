# 复现实验说明

## 1. 已验证环境

- Windows 11，Python 3.12.13；
- NumPy 2.5.1，Pandas 3.0.5，PyYAML 6.0.3；
- PyTorch 2.13.0+cpu，SciPy 1.18.0；
- pytest 9.1.1；
- 默认使用 CPU。

宽松兼容范围在 `requirements.txt` 中，实际验证版本在 `requirements-verified.txt` 中。

## 2. 安装与测试

```bash
python -m venv .venv
python -m pip install -r requirements-verified.txt
pytest -q
```

## 3. 单个组合

```bash
python run_experiment.py --config configs/stress_high.yaml --method pn_siurec --data-seeds 3101 --train-seeds 2024
```

## 4. 完整 V2 预研

```bash
python scripts/run_all.py
```

完整流程运行三档污染、五种方法、五个数据生成种子和每图三个训练种子，共 225 次训练。随后：

1. `summarize_results.py` 先按“设置—方法—数据种子”平均三个训练重复；
2. 再跨五张独立图计算均值和样本标准差；
3. 对预定义方法对进行图级配对 t 检验、95% CI 和 Holm 校正；
4. `verify_results.py` 只验证225个组合完整、唯一、有限且位于 `[0,1]`，不检查结果方向。

## 5. 输出文件

- `results/raw/<setting>_runs.csv`：逐运行结果；
- `results/raw/<setting>_metadata.json`：配置、种子、设备和软件版本；
- `results/summary_by_data_seed.csv`：75行图级统计单位；
- `results/summary.csv`：15个“设置—方法”汇总；
- `results/paired_statistics.csv`：配对差值、相对变化、95% CI、原始与Holm校正p值。

## 6. 统计解释

五张独立数据图是推断单位；同一图上的三个训练种子只用于降低优化随机性。这样避免把共享同一数据图的重复训练误当作独立样本。由于图级样本仍只有5，报告同时给出效应量、置信区间和五张图的方向一致性，并把统计结果限定为合成环境内部证据。

指标较多，因此同一“设置—处理—基线”内使用 Holm 方法校正八个指标。原始 p 值保留用于复核，正式文字结论优先参考 Holm 校正结果与95% CI。

## 7. 复现判定

相同依赖和 CPU 环境应产生相同或仅有最后几位差异的结果。科学验证不以“PN必须胜出”为程序通过条件；若结果方向改变，完整性验证仍应通过，研究结论则必须随结果更新。

## 8. 边界

该实验是合成机制压力测试。Clean-PrefJSD使用生成器的潜在真实偏好，仅用于评估，不进入训练。结果不能替代公开真实数据和完整SIURec官方代码验证。
