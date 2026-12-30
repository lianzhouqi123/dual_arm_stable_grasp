# 双臂协作搬运：演示、25 s 实验与论文绘图

使用 Python 环境 `mujoco_warp_rl_v2611`，以下命令均在仓库根目录执行：

```bash
conda activate mujoco_warp_rl_v2611
```

## 目录与入口

`demo/` 包含双臂主 demo、四臂 G4 demo，以及消融、对比、泛化三个实验 demo。各实验的绘图、report 和详细说明放在对应子目录。

```text
demo/
├── demo_local_fullband_admittance_full_demo.py  # 主可视化演示
├── demo_comla_g4.py                            # G4 四臂 P0 / B3-C
├── run_ablation_b0_b3_paper_v3.py               # 25 s 消融实验
├── demo_ch5_3_comparative_studies.py            # 25 s 三方法对比
├── demo_ch5_4_generalization.py                # 25 s 泛化实验
├── ablation/        # 消融 plot、report、专项工具和 README.md
├── comparison/      # 对比 plot、report、通信研究和 README.md
├── generalization/  # 泛化 plot、report、逐臂内力矩图和 README.md
├── visualization/   # 主 demo 的阶段恢复与依赖说明
├── paper/
│   └── plot_four_paper_figures.py              # 统一绘制当前四张论文图
├── tools/           # 三类实验的批量后处理工具
└── _*/              # 实验运行后端与共享场景定义
```

## 主可视化 demo

入口：[demo/demo_local_fullband_admittance_full_demo.py](demo/demo_local_fullband_admittance_full_demo.py)。完整 25 s 任务默认运行固定 P0。Primary 以 100 Hz 通信，各臂按 1 ms 周期使用本地测量、因果 Observer、末端 P/D 和 RBF。B3-C 关闭导纳参考的执行，P0 在此基础上增加六轴虚拟速度反馈及线力通道的上一拍请求修正。附加力矩只在执行保护前加入一次。

双臂和 G4 使用 Python 3.11、MuJoCo 3.11.0、Pinocchio 4.1.0。本机已在 `~/.local/share/comla/py311` 配好独立依赖，这两个脚本直接运行时优先加载。换机时可在已有环境中安装这些版本，也可在项目根目录执行以下命令单独安装。自定义路径用 `COMLA_PACKAGES` 指定。测试或导入模块时需先在进程中加载相同版本。

```bash
python -m pip install --target "$HOME/.local/share/comla/py311" --no-deps mujoco==3.11.0
python -m pip install --target "$HOME/.local/share/comla/py311" pin==4.1.0 numpy==2.4.6
```

使用现有环境提供的其余依赖。控制器见 [comla_p0.py](developsuit/controllers/comla_p0.py)，本地测量重建见 [comla_observer.py](developsuit/runtime/comla_observer.py)。两种任务均可仅用 `demo/`、`developsuit/` 和 `configs/` 生成场景并运行，不需要历史仿真数据。

```bash
# 打开 MuJoCo 窗口，从零运行完整 25 s 任务
python -B demo/demo_local_fullband_admittance_full_demo.py --viewer

# 无窗口运行相同任务
python -B demo/demo_local_fullband_admittance_full_demo.py --headless

# 相同扰动的 B3-C 对照、P0 无扰基线和旧 B0 演示
python -B demo/demo_local_fullband_admittance_full_demo.py --headless --controller B3-C
python -B demo/demo_local_fullband_admittance_full_demo.py --headless --disturbance-scale 0
python -B demo/demo_local_fullband_admittance_full_demo.py --headless --controller B0

# 四臂，按原 G4 流程从 8.5 s 抓持状态启动。去掉 --viewer 可无窗口运行
python -B demo/demo_comla_g4.py --viewer --controller P0 --disturbance-scale 1

# 显式指定场景、运行名称和输出父目录
python -B demo/demo_local_fullband_admittance_full_demo.py \
  --headless --scenario circle_with_noise --start-mode full \
  --run-name trial_25s \
  --out results/local_fullband_admittance_full_demo \
  --fig-dir fig/local_fullband_admittance_full_demo
```

默认场景为 `circle_with_noise`：0–8.5 s 预抓取，之后闭环接管、抬升和稳定，17–25 s 同时执行 YZ 平面圆轨迹与六轴低通随机基座参考扰动，25 s 结束。圆轨迹半径 25 mm、周期 2 s。直接运行文件默认显示窗口；服务器使用 `--headless`。

P0 和 B3-C 的 `--disturbance-scale` 默认 1，可选 0、0.625、1、1.3 等。六维弹簧平衡点扰动设计尺度为 (0.48, 0.48, 0.518) mm 和 (0.20, 0.21, 0.23) mrad。双臂可通过 `--noise-seed` 更换扰动种子，默认 20261025。G4 固定主种子及原平移样本校准流程。旧 B0 保留原 10 mm 设置，旧 36 s、阶段记录和回放仍使用 B0，旧检查点缺少 P0 数字状态。

P0 的闭环记录新增 `p0_mu`、`p0_request`、`p0_torque` 和虚拟状态等字段。P0/B3-C 的 `weld_contact_world` 和 `weld_internal_world` 为物理步后读取的抓点世界系旋量及其内部投影，仅供评价。对每个控制器分别运行同配置的倍率 0 基线，两条记录的 `weld_internal_world[-8000:, :, :3]` 相减，对 XYZ 范数平方按时间和机械臂取平均再开根号，即附加内力 RMS。原有双臂绘图字段沿用原口径。G4 输出到 `results/comla_g4/`，可通过 `--out` 指定独立的新目录。

脚本顶部集中提供运行参数：

| 参数 | 用途 |
|---|---|
| `EXPERIMENT_SCENARIO`、`START_MODE` | 当前默认 `circle_with_noise`、`full`，即从零运行完整 25 s |
| `ENABLE_LIVE_VIEWER` | 无命令行覆盖时是否打开窗口；`--viewer` / `--headless` 优先 |
| `HF_M`、`HF_D`、`HF_LINEAR_K` | 六维线性导纳参数 |
| `LOCAL_EEF_KP`、`LOCAL_EEF_KD`、`NTSMC_*` | 本地运动反馈与 Primary 参数；脚本会校验实际控制路径配置 |
| `DISTURBANCE_MODE`、`WHITE_NOISE_*` | 扰动类型、截止频率、标准差、种子、限幅与首尾包络 |
| `OUTPUT_DIRECTORY`、`FIG_DIRECTORY` | 数据与图片的输出父目录 |
| `SAVE_TIMESERIES`、`SAVE_PLOTS` | 时间序列和运行诊断图的保存开关 |

默认数据写入 `results/local_fullband_admittance_full_demo/<run-name>/`，图片写入 `fig/local_fullband_admittance_full_demo/<run-name>/`。未指定名称时自动使用时间标记；已有同名运行拒绝覆盖。输出包括 `closed_loop_timeseries.npz`、`generated_task_schedule.npz`、`generated_base_disturbance.npz`、`run_parameters.json`、`run_audit.json`、阶段指标及诊断图。

默认使用 `--fast-mode`；`--audit-mode` 切换记录方式，控制律相同。旧 36 s 场景、阶段初态记录与恢复的完整用法见 [主 demo 详细说明](demo/visualization/README.md)，控制模块与静态资源见 [依赖说明](demo/visualization/DEPENDENCIES.md)。

## 原有三组 25 s 论文实验（独立入口，保留原算法）

三个实验 demo 顶部默认 `EXPERIMENT_SCENARIO="circle_with_noise"`。正式评价窗口统一为任务 `[17,25)` s，共 8,000 个 1 ms 样本。下面使用新的输出目录；这些运行入口保存 RAW、配置和运行状态，绘图与报告由独立入口完成。

```bash
# B0–B3 消融实验
python -B demo/run_ablation_b0_b3_paper_v3.py --output results/ablation_25s_new

# Proposed / Liu / Carriero 对比实验
python -B demo/demo_ch5_3_comparative_studies.py --out results/comparison_25s_new

# G1–G4 泛化实验，默认无窗口运行全部构型
python -B demo/demo_ch5_4_generalization.py --run-all --headless \
  --output results/generalization_25s_new
```

消融用 `--groups B0 B2` 选择子集，对比用 `--methods Proposed Liu`，泛化用 `--case G1 G3`。短调试可加 `--duration 17.6`，它表示在全局任务时刻 17.6 s 停止；正式实验省略该参数。各入口支持 `--prepare-only`，泛化用它替换 `--run-all`。

消融和对比从 0 s 完成真实预抓取，每次完整运行 25,000 个物理步；泛化现场求解闭链 IK，以静止状态从任务时刻 8.5 s 开始，运行 16,500 个物理步。泛化的初始化和扰动幅值标定与前两类不同，具体条件分别见各实验说明。

| 实验 | 详细说明 | RAW / 运行状态 |
|---|---|---|
| 消融 | [demo/ablation/README.md](demo/ablation/README.md) | `raw/B*/closed_loop.npz`、`raw/B*/run_status.json` |
| 对比 | [demo/comparison/README.md](demo/comparison/README.md) | `raw/{Proposed,Liu,Carriero}_raw.npz`、`audit/*_run_status.json` |
| 泛化 | [demo/generalization/README.md](demo/generalization/README.md) | `raw/G*_RAW.npz`、`logs/G*_STATUS.json` |

## 单个实验的 plot 与 report

默认命令如下，默认输入是与当前论文绘图一致的三套 `rounded_25s_20261109` 数据；每次在 `results/` 中创建独立时间标记输出目录。

```bash
python -B demo/ablation/plot.py
python -B demo/ablation/report.py
python -B demo/comparison/plot.py
python -B demo/comparison/report.py
python -B demo/generalization/plot.py
python -B demo/generalization/report.py
```

处理新实验时加 `--data <实验结果目录>`；需要指定产物位置时加 `--output <新的空目录>`。plot 不要求先执行 report。详细产物、参数、统一 COM 评价工具及专项脚本见上述各实验 README。

三组实验的正式位置 RMS、Peak、误差时序和位置阈值统计均使用**载荷质心 COM**。向量误差为实际 COM 减期望 COM；实际和期望 body 位姿分别用各自姿态旋转同一个固定 body→COM 偏移。姿态仍使用 SO(3) 相对旋转角；接触 wrench、抓持映射、内力矩参考点和测量时序保持各实验原约定，位置评价修正不改变内部力/力矩。

当前英文论文的修正数据与报告在 [COM_CORRECTIONS.md](results/paper_com_corrected_20261114/COM_CORRECTIONS.md)，表 II–IV 的 CSV、LaTeX 及完整精度 JSON 在 [tables/](results/paper_com_corrected_20261114/tables/)。B0/CoMLA 的位置 RMS 统一为 0.8172 mm，B3 为 0.8166 mm。旧归档中的 body-origin 位置表保留为历史记录，正式论文使用新复算结果。

Table II 已增加姿态 RMS $E_R$，最新的 [五列表格及数据来源](results/paper_table_II_with_ER_20261116/README.md) 包含 CSV、LaTeX 和完整精度 JSON；数值来自同一 17–25 s 消融归档，无需重跑实验。批量导出入口也已包含该列。

一次重新生成三组实验的完整图表、报告和论文表格：

```bash
python -B demo/tools/postprocess_all_experiments.py --output results/paper_com_corrected_new
```

## 当前四张论文图

统一入口：[demo/paper/plot_four_paper_figures.py](demo/paper/plot_four_paper_figures.py)。同时生成四张图，其中泛化逐臂内部力和内部力矩合并为上下两个子图，共用顶部图例与底部横轴标签。

```bash
python -B demo/paper/plot_four_paper_figures.py
```

该脚本使用文件顶部的配置字典，不提供命令行参数。默认输入和输出如下：

| 顶部变量 | 默认目录 |
|---|---|
| `ABLATION_DATA_DIR` | `results/ablation_b0_b3_rounded_25s_20261109` |
| `COMPARISON_DATA_DIR` | `results/comparison_rounded_25s_c0_20261109` |
| `GENERALIZATION_DATA_DIR` | `results/generalization_rounded_25s_20261109` |
| `OUTPUT_DIR` | `fig/paper` |

以上路径相对于仓库根目录。处理新实验时，把三个 `*_DATA_DIR` 改为本次实验的完整结果目录，例如前面的 `results/ablation_25s_new`、`results/comparison_25s_new` 和 `results/generalization_25s_new`，再运行同一命令。输出不能与输入实验包重叠。

| 图 | 输出文件名（PDF 和 PNG 各一份） | 当前尺寸 |
|---|---|---|
| 消融位置跟踪 | `fig_ablation_position_tracking` | 70 × 30 mm |
| 消融内部力 / 力矩 | `fig_ablation_internal` | 70 × 30 mm |
| 三方法对比响应 | `fig_5_3_disturbance_response` | 70 × 70 mm |
| 泛化逐臂内部力 / 力矩（上下子图） | `FIG_5_4_PER_ARM_INTERNAL` | 70 × 50 mm |

位置跟踪与对比响应均使用 COM 误差，显示任务 17–21 s 的原始 1 kHz 数据，横轴平移为 0–4 s；消融位置图纵轴固定 0–6 mm，并显式标出 0、2、4、6。消融和泛化柱图统计完整 17–25 s 窗口。

绘图外观分别由 `ABLATION_POSITION_CONFIG`、`ABLATION_INTERNAL_CONFIG`、`COMPARISON_RESPONSE_CONFIG`、`GENERALIZATION_INTERNAL_CONFIG` 控制。泛化合并图上方读取 `force_rms_N`，纵轴为 0–6 N；下方读取 `moment_rms_Nm`，纵轴为 0–3 N·m。两子图共用逐臂颜色、柱宽和字体，间距为 3 mm，仅显示一份 Arm 1–4 图例及底部 “Grasp configuration” 标签。

| 字段 | 含义与修改方式 |
|---|---|
| `width_mm`、`height_mm` | 最终 PDF/PNG 画布的毫米尺寸 |
| `margins_mm` | 按 **左、右、下、上** 排列的固定毫米边距。只改 `height_mm` 时，保留四周留白并压缩子图绘图区 |
| `subplot_gap_mm` | 对比图及泛化图上下子图之间的固定毫米间距 |
| `wspace` | 消融内力图两列之间的相对间距 |
| `legend_offset_mm` | 图例锚点相对坐标轴顶部的毫米偏移；正值向上、负值向内 |
| `x_limits`、`x_ticks`、`y_limits`、`y_ticks` | 对应图中的显示范围和刻度；泛化力矩使用 `y_limits_Nm`、`y_ticks_Nm`，内力使用 `y_limits_N`、`y_ticks_N` |
| `colors` / `arm_colors`、`line_width`、`font_*` 等 | 方法颜色、逐臂颜色、线宽与字体；每张图独立配置 |
| `dpi` | PNG 输出分辨率，当前为 1200；PDF 保留矢量文字、曲线和柱形 |

消融位置图的当前左边距为 7.5 mm；其余固定留白沿用已确认设置。修改这些字典后重新运行即可，通常不需要修改底层绘图模块。

脚本在临时目录复算消融/对比所需指标。泛化优先读取输入包的 `tables/TABLE_5_4_PER_ARM_INTERNAL.csv`；新实验只有 RAW 时，在临时目录离线生成该表再绘图。无需先运行各实验 report，原始数据目录保持不变。

`fig/paper/PAPER_FIGURES_MANIFEST.json` 保存本次输入目录、全部绘图配置、图片大小及 SHA256、输入完整性和零物理积分记录。重复运行会更新统一输出目录中的四组 PDF/PNG 和清单；如需保留不同排版版本，先将 `OUTPUT_DIR` 改为新的目录。

## 代码与其他说明

实验共享后端保留在 `demo/_ablation_b/`、`demo/_ablation_paper_v3/`、`demo/_comparison/`、`demo/_ch5_3/`；时序与任务场景定义位于 `demo/_shared/experiment_scenarios.py`。控制器、物理模型和资源位于 `developsuit/` 与 `configs/`。

三类实验另有同时统一 Observer 测量相位与 wrench 参考点运输的补充流程，见 [统一评价说明](analysis/README_composite_evaluation.md)。该补充流程独立于本次 COM 位置修正，内力统计不得混用。跨实验批量后处理见 [工具说明](demo/tools/README.md)。论文 V-A 配置与既有参数审计文档仍保留在仓库根目录，按各自注明的运行归档使用。
