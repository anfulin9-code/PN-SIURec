# 复现实验说明

## 1. 已验证环境

- Windows 11，Python 3.12.13；
- NumPy 2.5.1，Pandas 3.0.5，PyYAML 6.0.3；
- PyTorch 2.13.0+cpu，SciPy 1.18.0；
- pytest 9.1.1；
- 默认使用 CPU。

宽松兼容范围在 `requirements.txt` 中，实际验证版本在 `requirements-verified.txt` 中。CUDA 环境可以传入 `--device cuda`，但 GPU 内核和硬件差异可能影响最后几位小数；本仓库参考结果以 CPU 为准。

## 2. 安装与测试

```bash
python -m venv .venv
python -m pip install -r requirements-verified.txt
pytest -q
```

若使用虚拟环境，请先激活它，或把上面的 `python` 替换为虚拟环境中的解释器路径。

## 3. 单次检查

```bash
python run_experiment.py --config configs/stress_high.yaml --method pn_siurec --seeds 2024
```

每个设置产生两个文件：

- `results/raw/<setting>_runs.csv`：逐方法、逐种子的原始指标；
- `results/raw/<setting>_metadata.json`：配置绝对路径、完整参数、设备和软件版本。

## 4. 完整预研

```bash
python scripts/run_all.py
```

完整命令运行中等污染和高污染两组设置，每种方法使用 2024—2028 五个训练种子，共 40 次训练。随后：

1. `scripts/summarize_results.py` 生成扁平列名的 `results/summary.csv`；
2. `scripts/verify_results.py` 检查运行完整性、数值范围与高污染下的预注册机制趋势；
3. 任一检查失败时命令以非零状态退出。

也可单独验证已有结果：

```bash
python scripts/verify_results.py results/raw/medium_runs.csv results/raw/high_runs.csv
```

## 5. 复现判定

在同一依赖版本和 CPU 环境中，相同种子应得到相同或仅有最后几位差异的结果。跨操作系统或 PyTorch 版本时，不建议用逐位相等判断；应同时满足：

- 40 个设置—方法—种子组合完整；
- 所有指标为有限值并位于 `[0, 1]`；
- 高污染下 PN-SIURec 的排序和邻域指标明显优于 SIURec-Lite；
- NeighborSmooth 的排序可以较强，但 Coverage/TailExposure 低于完整 PN-SIURec；
- 中等污染下收益明显收缩，不能解释为无条件改进。

## 6. 结果解释边界

该实验用于检验“全局均匀性在伪邻域污染下是否会破坏局部偏好结构”。`pref_jsd` 比较推荐主题分布与仅由训练交互统计的观察偏好分布；验证/测试交互不会参与该统计。实验不是公开真实数据基准，也不能用于声称超过现有 SOTA。
