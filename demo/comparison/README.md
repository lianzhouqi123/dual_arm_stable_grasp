# 25 s 三方法对比实验

主运行入口保留在 `demo/demo_ch5_3_comparative_studies.py`；本目录放置对比实验的 plot、report 以及通信专项工具。以下命令均在仓库根目录执行。

环境为`mujoco_warp_rl`。生产控制器、Observer和模型不变；三组使用同一冻结扰动，从0秒开始运行。顶部`EXPERIMENT_SCENARIO="circle_with_noise"`默认在17–25s同时跟踪circle和施加滤波白噪声，25s结束；改为`"legacy_36s"`保留原36s任务。命令行`--scenario`可临时覆盖。

默认只运行实验、保存 RAW、运行状态和本次配置；不自动复算论文指标、绘图、生成报告或运行资格测试。输入由当前源码和 `configs/` 生成，不读取其他 `results/` 文件。Liu/Carriero 参数由源码中的固定值封存到本次输出。

```bash
conda activate mujoco_warp_rl
python -B demo/demo_ch5_3_comparative_studies.py --methods Proposed Liu Carriero --headless \
  --out results/ch5_3_circle_with_noise_new
```

非空输出目录会自动增加运行ID；不覆盖已有实验。全部输入/源码在启动前封存，worker执行封存入口。`--seed`只能确认已冻结的扰动seed=20261025；初始化seed=20261027。`--methods`可选子集，但缺失方法不会被填成零，完整三方法验收需要三个真实运行。

短接管检查不进入正式表：

```bash
python -B demo/demo_ch5_3_comparative_studies.py --duration 8.62 --out results/ch5_3_preflight_new
```

可以先`--prepare-only`封存，再用同一输出目录和`--resume-prepared`执行；只能对尚无轨迹的已准备目录运行。

## 独立 plot 与 report

```bash
python -B demo/comparison/plot.py
python -B demo/comparison/report.py

python -B demo/comparison/plot.py --data results/comparison_25s_new \
  --output results/comparison_figures_new
python -B demo/comparison/report.py --data results/comparison_25s_new \
  --output results/comparison_report_new
```

默认输入为 `results/comparison_rounded_25s_c0_20261109`。省略输出时，在 `results/comparison_plot/` 或 `results/comparison_report/` 下创建时间标记目录；显式输出必须是新的空目录。plot 可独立执行，不要求先生成 report。默认生成跟踪–Internal 取舍、四行响应、位置/姿态、执行成本等图；report 独立重算阶段主表、逐臂/执行指标、相对变化、通信与恢复诊断及中文报告。

纯后处理、出图和验证也可由原运行入口调用，以下针对已有结果包原位更新分析产物，不推进物理仿真：

```bash
python -B demo/demo_ch5_3_comparative_studies.py --out results/ch5_3_comparative_studies_20261030 --mode postprocess
python -B demo/demo_ch5_3_comparative_studies.py --out results/ch5_3_comparative_studies_20261030 --mode plot
python -B demo/demo_ch5_3_comparative_studies.py --out results/ch5_3_comparative_studies_20261030 --mode verify
```

完全独立的复算器只依赖NumPy/SciPy，不导入控制器或MuJoCo：

```bash
python -B -m analysis.ch5_3_independent_metrics --out results/ch5_3_comparative_studies_20261030
python -B -m analysis.ch5_3_independent_metrics --out results/ch5_3_comparative_studies_20261030 --verify
python -B -m analysis.ch5_3_paper_figures --out results/ch5_3_comparative_studies_20261030
```

正式Force/Moment含每臂归一化；位置以COM为参考，向量误差为实际COM减期望COM，RMS/Peak/曲线用其范数；torque-rate以真实actuator_force连续差分，含窗口前一帧。消融与泛化现已采用同一COM位置口径。当前Table III的18个主要数值在论文四位小数精度下保持原值。精确定义与控制器适配见输出audit/comparison_conditions.md和baseline_fidelity_and_adaptation.md。

当前生产G2–G5的Secondary Relative/REF1和Common投影关闭，Primary保留100Hz协调；入口不会为了任务文字重新开启旧机制。评价Observer独立于控制器，统一完成包协议，延迟与力矩参考点搬运显式记录。原历史字段保留作诊断，正式评价字段见RAW_SCHEMA。

## 统一复合任务评价与专项工具

```bash
python -B demo/comparison/plot_composite.py --strict
python -B demo/comparison/report_composite.py --strict

python -B demo/comparison/report_composite.py \
  --data results/comparison_25s_new --peer-data results/ablation_25s_new \
  --output results/composite_evaluation_new --strict
```

统一评价补充入口默认读取 `results/circle_with_noise_20261108/comparison`，默认共享输出 `results/paper_composite_experiments_20261109`。它与消融/泛化采用共同 COM、测量包相位和当前 EEF 力矩搬运定义，输出表 III、完整 8 s 响应、B0/CoMLA 一致性及诊断；参数和共享输出包见 [统一评价说明](../../analysis/README_composite_evaluation.md)。

Carriero 有限参数整定入口为 `demo/comparison/run_carriero_communication_study.py`，详细步骤见 [通信研究说明](README_carriero_communication_study.md)。当前论文图使用 [demo/paper/plot_four_paper_figures.py](../paper/plot_four_paper_figures.py)，配置用法见 [主 README](../../README.md)。
