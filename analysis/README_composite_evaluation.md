# 第五章复合运输实验：统一评价补充流程

2026-11-14 起，常用 `plot.py` / `report.py` 和四张论文图入口已统一使用 COM 位置评价，见 [主 README](../README.md)。本文工具还会额外统一 Observer 包相位和 wrench 运输，独立于该位置修正；其内力数值不可混入仅修正位置后的正式表 II–IV。

六个入口已分别归入 `demo/ablation/`、`demo/comparison/` 和 `demo/generalization/`。每个实验的 `report_composite.py` 负责数值报告和表格，`plot_composite.py` 负责图件；共用的指标、审计和渲染实现位于 `analysis/composite_*.py`，保证三类实验使用同一评价定义。

| 实验 | report 脚本 | 画图脚本 | 正式输出 |
|---|---|---|---|
| V-B 消融 | `demo/ablation/report_composite.py` | `demo/ablation/plot_composite.py` | 表 II、图5、机制增量/交互分析 |
| V-C 对比 | `demo/comparison/report_composite.py` | `demo/comparison/plot_composite.py` | 表 III、图6、B0/CoMLA 一致性 |
| V-D 泛化 | `demo/generalization/report_composite.py` | `demo/generalization/plot_composite.py` | 表 IV、图7、逐臂诊断 |

只读取已经完成的真实复合任务归档，不运行控制器，不推进仿真，不修改原始结果。画图入口自行重算指标，**不需要先执行 report**；report 也不依赖已生成的图件。缺失/失败案例保留 `NOT_AVAILABLE`/`FAIL` 和诊断，正式表格不填造指标。

## 执行

在仓库根目录执行，使用 `mujoco_warp_rl` 环境。默认输入为 `results/circle_with_noise_20261108/{ablation,comparison,generalization}`，默认统一输出为 `results/paper_composite_experiments_20261109`。

```bash
conda activate mujoco_warp_rl

python -B demo/ablation/plot_composite.py --strict
python -B demo/comparison/plot_composite.py --strict
python -B demo/generalization/plot_composite.py --strict

python -B demo/ablation/report_composite.py --strict
python -B demo/comparison/report_composite.py --strict
python -B demo/generalization/report_composite.py --strict
```

六个命令可以任意顺序单独执行。每个 report 入口都会汇总当前输出中已有的实验报告；收齐三类 report 后，总报告自动完整。先画图再生成报告时，总体验证也会包含三张图的状态。

自定义输入与输出示例：

```bash
python -B demo/ablation/report_composite.py \
  --data results/circle_with_noise_20261108/ablation \
  --peer-data results/circle_with_noise_20261108/comparison \
  --output results/paper_composite_custom --strict

python -B demo/comparison/plot_composite.py \
  --data results/circle_with_noise_20261108/comparison \
  --output results/paper_composite_custom --max-points 0 --strict
```

- `--data`：对应实验的完整归档目录，只读；拒绝 `legacy_36s` 分阶段任务。
- `--output`：空目录，或这六个脚本创建的同一结果包。不能与源码/输入归档重叠；每个入口支持共享输出目录。
- `--peer-data`：消融/对比的一致性检查输入。默认取输入目录旁的 `comparison`/`ablation`；泛化不需要。不会从已有表格复制 B0/CoMLA 数值。
- `--max-points`：仅影响图5/6的显示点数。默认4000，按时间桶取三个信号各自 min/max 索引并集，保存显示索引，保留极值；`0` 显示完整8000点。无平滑。
- `--strict`：先保存可用结果和诊断；遇到 `FAIL` 或 `NOT_AVAILABLE` 时返回非零退出码。

同一结果包会核对重复重算的指标/时序完全一致，并冻结分析源码版本。输入或分析代码变更后，请换一个新输出目录。原始 RAW 全程做 SHA256 校验，禁止覆盖历史归档。

## 评价口径

正式窗口固定为任务 `[17,25)` s，包括冻结的首尾各0.5s扰动渐入/渐出；图上时间为 `t-17`。这是圆轨迹与基座滤波白噪声同时执行的8s连续任务，不拼接旧 Circle/Disturbance。

统一使用物理 COM 位置误差、SO(3) 姿态误差、正式 Observer 的完整三维接触广义力和当前抓持几何。各组都选择 `t-1ms` 已完成测量包，将力矩搬运到当前 EEF 后构造 `P_I=I-pinv(G)G`；不减期望 Internal，不替换成 weld 反力。泛化原日志为刚完成的 t 包，因此只在离线评价中取上一帧以统一相位。旧消融/泛化 body-origin 位置指标不能直接与本报告 COM 指标混用。

时间 RMS 按真实采样持续时间加权，Internal 按臂归一化，torque-rate 来自实际 applied torque 的相邻真实时刻差分并按6n关节归一化，不跨断点。所有指标先用完整数据计算，画图下采样不影响表格。

消融/对比真实预抓取从0s开始，泛化从8.5s现场IK闭链初态开始；泛化抓持几何与平移噪声幅值标定也有差异。报告明确披露这些条件，不能把三张表所有行当作完全相同条件的排名。`PASS` 表示归档及数值执行校验通过，不表示所有组都满足3mm/2deg跟踪参考。

## 输出

```text
paper_composite_experiments_20261109/
├── report/
│   ├── CoMLA_composite_experiment_report.md
│   ├── ablation_report.md / comparison_report.md / generalization_report.md
│   ├── experiment_configuration.md
│   ├── validation_summary.json
│   └── figure_descriptions.md
├── tables/
│   ├── table_II_ablation.csv / .json
│   ├── table_III_external_comparison.csv / .json
│   ├── table_IV_generalization.csv / .json
│   └── all_metrics_full_precision.json
├── figures/
│   ├── fig5_ablation_composite.png / .pdf / .svg
│   ├── fig6_external_composite.png / .pdf / .svg
│   ├── fig7_grasp_configurations.png / .pdf / .svg
│   └── 各图 manifest、显示索引及四构型原始渲染
├── diagnostics/
│   ├── per_arm_internal_rms.csv
│   ├── controller_configuration_audit.json
│   ├── common_internal_projection_audit.json
│   ├── matched_disturbance_audit.json
│   ├── B0_CoMLA_consistency.json
│   ├── simulation_validity.json
│   └── 消融变化/交互及单类诊断
├── data/
│   ├── RAW_ARCHIVE_MANIFEST.json
│   ├── timeseries/（完整8000点评价时序，全精度）
│   ├── *_metrics_full_precision.json
│   └── analysis_source_snapshot/
├── REPRODUCE.md
└── manifest.json
```

CSV/JSON 保留原始浮点精度，报告展示时适度舍入。原始全程 RAW 不重复复制到结果包，通过归档清单引用并保留 SHA256；8000点评价时序另存为 NPZ，包含载荷状态、扰动参考/实际广义力、基座运动、Observer/Internal 和实际扭矩/扭矩率。`manifest.json` 记录六个任务的状态、输入/产物/分析源码哈希及零物理积分步。

图5/6使用 Matplotlib 输出350dpi PNG以及矢量 PDF/SVG。图7在独立 MuJoCo 渲染进程中载入四份冻结模型和任务20s的真实 qpos，使用统一相机和尺度，调用 `mj_forward` 恢复几何，每个构型一次；`mj_step`/`mj_step1`/`mj_step2` 均被禁用。图7的 PDF/SVG 内含真实栅格渲染及可编辑文字。原模型、网格、纹理、姿态索引和相机均记录在图件清单，不加载 checkpoint/pickle，也不访问论文 LaTeX 项目。

验证命令：

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python -B -m pytest tests/test_composite_paper.py -q -p no:cacheprovider
```
