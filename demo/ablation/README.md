# 25 s 消融实验

环境：`conda activate mujoco_warp_rl`。以下命令在仓库根目录执行。运行入口保留在 `demo/run_ablation_b0_b3_paper_v3.py`，本目录集中放置消融的绘图、report 和专项分析工具。

## 运行

```bash
python -B demo/run_ablation_b0_b3_paper_v3.py --output results/ablation_25s_new
```

默认 `circle_with_noise` 场景，从 0 s 预抓取到 25 s 结束，17–25 s 同时执行圆轨迹和基座滤波白噪声。四组共用 Primary、初始状态、任务参考和匹配扰动：

| 组 | 接触残差驱动的导纳 | 本地 EEF P/D |
|---|---|---|
| B0 | 开 | 开 |
| B1 | 关 | 关 |
| B2 | 开 | 关 |
| B3 | 关 | 开 |

每组完整运行 25,000 个物理步，包含 8,500 步预抓取和 16,500 帧闭环数据。正式窗口为 `[17000,25000)`。主要文件为 `raw/B*/closed_loop.npz`、`pregrasp_timeseries.npz`、`step_ledger.npz` 和 `run_status.json`；`disturbance/`、`configs/`、`source_snapshot/` 保存本次扰动、参数与源码。

可选参数：

```bash
# 只运行 B0、B2，停止在全局 17.6 s，用于调试
python -B demo/run_ablation_b0_b3_paper_v3.py --groups B0 B2 \
  --duration 17.6 --output results/ablation_debug_new

# 只冻结配置并生成预检输入，不做物理积分
python -B demo/run_ablation_b0_b3_paper_v3.py --prepare-only \
  --output results/ablation_prepared_new

# 执行尚无轨迹的已准备目录
python -B demo/run_ablation_b0_b3_paper_v3.py --run-prepared \
  --output results/ablation_prepared_new
```

显式输出目录必须为空；省略 `--output` 时创建独立时间标记目录。`--scenario legacy_36s` 保留旧分段场景，当前论文使用默认 25 s 场景。

## 单独画图与 report

```bash
# 默认读取当前 rounded 25 s 消融数据
python -B demo/ablation/plot.py
python -B demo/ablation/report.py

# 读取本次新运行的数据
python -B demo/ablation/plot.py --data results/ablation_25s_new \
  --output results/ablation_figures_new
python -B demo/ablation/report.py --data results/ablation_25s_new \
  --output results/ablation_report_new
```

默认输入为 `results/ablation_b0_b3_rounded_25s_20261109`。省略 `--output` 时，在 `results/ablation_plot/` 或 `results/ablation_report/` 下创建时间标记目录；显式输出需为新的空目录。两种入口独立读取 RAW，不要求先 report 再 plot，也不运行仿真。

`plot.py` 生成消融内部力/力矩柱图与位置跟踪曲线。`report.py` 输出 `ablation_phase_metrics.csv/.md`、逐臂指标、执行成本、安全统计、相对变化、交互项和 `REPORT_zh.md`。`INPUT_PROVENANCE.json` 记录输入 SHA256 前后不变及零物理积分。

这些入口已统一使用载荷 COM 的位置 RMS、Peak、误差时序及 3 mm 阈值统计，向量误差为实际 COM 减期望 COM。固定 body→COM 偏移从 RAW 的实际 COM 与刚体姿态恢复并核验，再分别运输到实际和期望位姿；不使用几何原点误差替代。`POSITION_EVALUATION.json` 保存评价定义，`figures_data/circle_position_timeseries.npz` 同时保存误差范数和三维 COM 误差。

当前 rounded 25 s 数据的 B0/B1/B2/B3 位置 RMS 为 0.8172/2.1500/2.1567/0.8166 mm。B3 是位置列最小值；B0 在几乎相同的跟踪精度下减小内部力/力矩。此次位置修正保留原接触 wrench、抓持矩阵和测量时序，B3 内力矩仍为 1.0827 N·m。完整修正表与英文论文替换内容见 [COM 修正报告](../../results/paper_com_corrected_20261114/COM_CORRECTIONS.md)。

## 统一复合任务评价

以下为额外同时统一接触测量相位与当前 EEF 力矩运输的补充流程，独立于上方正式 COM 位置评价；不得用它的内力数值替换本次仅修正位置后的主表。

```bash
python -B demo/ablation/plot_composite.py --strict
python -B demo/ablation/report_composite.py --strict

python -B demo/ablation/report_composite.py \
  --data results/ablation_25s_new --peer-data results/comparison_25s_new \
  --output results/composite_evaluation_new --strict
```

补充入口默认读取 `results/circle_with_noise_20261108/ablation`，使用共同输出包 `results/paper_composite_experiments_20261109`，不同于上方 rounded 数据默认值。统一窗口为 `[17,25)` s；report 输出表 II、机制增量与交互分析，plot 输出完整 8 s 的复合响应图。输入或分析源码变更时选择新输出目录。

完整指标、共享结果包和参数见 [统一评价说明](../../analysis/README_composite_evaluation.md)。当前排版后的论文图统一使用 [论文绘图入口](../paper/plot_four_paper_figures.py)，用法和尺寸配置见 [主 README](../../README.md)。

## 专项工具

`demo/ablation/demo_primary_reaching_lpf_ab.py` 是保留的 Primary reaching 低通开关专项 A/B 工具，采用其自身的历史任务与输入，不属于当前 B0–B3 25 s 正式实验。选项用 `python -B demo/ablation/demo_primary_reaching_lpf_ab.py --help` 查看。
