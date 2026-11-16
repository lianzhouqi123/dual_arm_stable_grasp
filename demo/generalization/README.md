# 25 s 泛化实验

环境：`conda activate mujoco_warp_rl`。以下命令在仓库根目录执行。运行入口为 `demo/demo_ch5_4_generalization.py`；绘图、report 与逐臂内力矩图归在本目录。

## 运行

```bash
python -B demo/demo_ch5_4_generalization.py --run-all --headless \
  --output results/generalization_25s_new
```

默认场景 `circle_with_noise`：任务 17–25 s 同时跟踪圆轨迹和施加滤波白噪声，25 s 结束。现场生成当前模型、抓持几何和闭链 IK 初态，以静止状态从任务时刻 8.5 s 开始；每个完整构型执行 16,500 个 1 ms 物理步，不继承其他实验权重或初态。

| 构型 | 臂数 | 抓持布局 |
|---|---|---|
| G1 | 2 | 双臂，夹角 140° |
| G2 | 3 | 绕载荷圆板轴线等间隔 120° |
| G3 | 3 | 非对称：0°、90°、220° |
| G4 | 4 | 绕载荷圆板轴线等间隔 90° |

正式窗口为任务 `[17,25)` s。抓持对称性围绕圆板几何轴定义，载荷 COM 存在偏移。泛化的随机平移序列保留有限时段标准差标定，与消融/对比的理论稳态标定不同。

```bash
# 选择部分构型，打开实时窗口
python -B demo/demo_ch5_4_generalization.py --run-all --viewer \
  --case G1 G3 --output results/generalization_viewer_new

# 短调试：全局任务时间到 17.6 s 停止
python -B demo/demo_ch5_4_generalization.py --run-all --headless \
  --case G1 --duration 17.6 --output results/generalization_debug_new

# 仅准备模型、IK 初态和冻结输入，无物理积分
python -B demo/demo_ch5_4_generalization.py --prepare-only --headless \
  --output results/generalization_prepared_new
```

顶部 `ENABLE_LIVE_VIEWER`、`SCENES_TO_SIMULATE`、`EXPERIMENT_SCENARIO`、`RUN_MODE`、`OUTPUT_DIRECTORY` 控制无参数直接启动的行为。命令行有参数时按 CLI 解析；建议显式指定 `--run-all` 或 `--prepare-only`。输出目录使用新目录，原始数据在 `raw/G*_RAW.npz`，状态在 `logs/G*_STATUS.json`，本次配置、模型和初态在 `inputs/`。

## 单独画图与 report

```bash
python -B demo/generalization/plot.py
python -B demo/generalization/report.py

python -B demo/generalization/plot.py --data results/generalization_25s_new \
  --output results/generalization_figures_new
python -B demo/generalization/report.py --data results/generalization_25s_new \
  --output results/generalization_report_new
```

默认输入为 `results/generalization_rounded_25s_20261109`。默认输出分别在 `results/generalization_plot/`、`results/generalization_report/` 下新建时间标记目录，显式 `--output` 需为空。plot 不依赖先执行 report，两者都只读取已有 RAW。

`report.py` 输出主表、`tables/TABLE_5_4_PER_ARM_INTERNAL.csv`、执行成本、峰值与有效性、扰动审计和中文报告。`plot.py` 重算所需数值图，并复用输入包中已有的场景图，不加载 MuJoCo 模型或推进仿真。两者的正式位置 RMS、Peak、误差曲线及 3 mm 阈值统计统一使用载荷 COM，向量误差为实际 COM 减期望 COM；实际和期望位姿分别旋转同一个固定 body→COM 偏移。评价定义保存在 `POSITION_EVALUATION.json`，完整 COM 时序在 `figures_data/G*_COM_TRACKING.npz`。

当前 rounded 25 s 数据的 G1–G4 位置 RMS 为 1.9973/0.7427/0.8258/0.6793 mm，Peak 为 4.0370/1.9326/2.1096/1.4796 mm。姿态、抓持映射、接触 wrench、Observer 时序以及逐臂内部力/力矩统计保持原约定。论文修正表和详细说明见 [COM 修正报告](../../results/paper_com_corrected_20261114/COM_CORRECTIONS.md)。

单独画逐臂内部力矩柱图：

```bash
python -B demo/generalization/plot_per_arm_internal_moment.py \
  --data results/generalization_rounded_25s_20261109 \
  --output results/generalization_per_arm_plot_new
```

这里 `--data` 指向包含 `tables/TABLE_5_4_PER_ARM_INTERNAL.csv` 的包，也可指向上方新生成的 report 包。此独立脚本使用自身顶部排版参数；当前论文的内力/内力矩合并图由 [统一论文绘图入口](../paper/plot_four_paper_figures.py) 配置。

统一论文入口输出 `FIG_5_4_PER_ARM_INTERNAL.pdf/.png`，尺寸为 **70 × 50 mm**。上方内力子图读取 `force_rms_N`，纵轴范围 0–6 N；下方内力矩子图读取 `moment_rms_Nm`，纵轴范围 0–3 N·m。均统计完整 17–25 s 窗口，各构型按真实臂数绘制，使用同一配色、柱宽和字体。上下子图间距为 3 mm，共用顶部 Arm 1–4 图例，仅底部显示 G1–G4 和 “Grasp configuration”。尺寸、毫米边距、间距和两类纵轴由 `GENERALIZATION_INTERNAL_CONFIG` 统一设置。

## 统一复合任务评价

```bash
python -B demo/generalization/plot_composite.py --strict
python -B demo/generalization/report_composite.py --strict

python -B demo/generalization/report_composite.py \
  --data results/generalization_25s_new \
  --output results/composite_evaluation_new --strict
```

默认输入为 `results/circle_with_noise_20261108/generalization`，默认共享输出为 `results/paper_composite_experiments_20261109`。report 生成统一 COM/Observer/Internal 口径的表 IV、逐臂统计及诊断，plot 生成四构型场景图。场景图在隔离渲染进程中仅恢复归档几何并调用 `mj_forward`，不做物理积分。

泛化原日志为当前完成测量包；此补充流程额外在离线阶段取上一帧并搬运到当前 EEF，独立于本次正式 COM 位置修正，其内力数值不能混入上方主表。完整输出和参数见 [统一评价说明](../../analysis/README_composite_evaluation.md)。主 demo、三组实验及论文绘图的常用入口见 [主 README](../../README.md)。
