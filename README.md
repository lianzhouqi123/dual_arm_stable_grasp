# 当前演示、实验与论文入口

Python 环境：`conda activate mujoco_warp_rl`。以下命令均在仓库根目录执行。

`demo_local_fullband_admittance_full_demo.py` 是最新方案演示入口。生产控制路径、控制参数和模型保持原样；本次只删除该文件三个未使用的导入。

## 保留的 11 个入口

| 用途 | 入口 | 功能 |
|---|---|---|
| 最新方案演示 | `demo_local_fullband_admittance_full_demo.py` | 当前 G2–G5 Primary+A4、本地 EEF P/D、原 RBF；阶段演示和记录见[阶段说明](README_local_fullband_start_modes.md) |
| 消融：运行 | `run_ablation_b0_b3_paper_v3.py` | 10 Hz / 10 mm，B0–B3 四组从零运行，自动重算、绘图、report 和校验 |
| 消融：绘图 | `plot_ablation_b0_b3_paper_v3.py` | 读取既有 RAW，重算指标并画 Internal 柱图和位置误差曲线 |
| 消融：report | `postprocess_ablation_b0_b3_paper_v3.py` | 读取既有 RAW，输出主表、每臂指标、执行成本、安全统计、相对变化、交互项及中文报告 |
| 对比：运行 | `demo_ch5_3_comparative_studies.py` | Proposed / Liu / Carriero 正式三方法；自动独立复算、图表、report 和校验 |
| 对比：绘图 | `plot_ch5_3_comparative_studies.py` | 跟踪–Internal 取舍、扰动响应、位置/姿态及执行成本图 |
| 对比：report | `report_ch5_3_comparative_studies.py` | 独立重算阶段表、相对变化、每臂/执行指标、通信与恢复诊断及中文报告 |
| 泛化：运行 | `demo_ch5_4_generalization.py` | 顶部超参数选择 viewer 和 G1–G4 场景；默认全仿，读取合法冻结初态后运行任务、重算、渲染、report 和校验 |
| 泛化：绘图 | `plot_ch5_4_generalization.py` | 重算扰动响应/PSD 图，复制原实验场景图，不加载模型或推进仿真 |
| 泛化：report | `report_ch5_4_generalization.py` | 主表、每臂指标、执行成本、有效性、扰动审计及中文报告 |
| 论文图表总入口 | `demo_paper_figures.py` | 一次读取上述三种实验的既有数据，分别生成全部数值图表和报告；物理步数为 0 |

绘图入口会从 RAW 重算所需表格，不要求先运行 report。独立绘图/report 和论文总入口都拒绝导入仿真器、控制运行模块；不读取原生 checkpoint。输入数据先后做 SHA256 校验，输出必须使用新的空目录，与输入及源码隔离。

## 跑实验

```bash
python -B demo/run_ablation_b0_b3_paper_v3.py --output results/ablation_new
python -B demo/demo_ch5_3_comparative_studies.py --out results/comparison_new
python -B demo/demo_ch5_4_generalization.py --run-all --output results/generalization_new
```

泛化 demo 的 `ENABLE_LIVE_VIEWER` 和 `SCENES_TO_SIMULATE` 在文件开头修改；也可用 `--viewer/--headless` 与 `--case G1 G3` 临时覆盖。调试时在 `developsuit/ch5_4_generalization/run.py` 中 `if idx == LIFT_START_TICK` 下的 `pass` 行打断点；`LIFT_START_TICK=9500` 是 lift 的第一个 tick，停下时尚未执行 lift 控制计算。

三个运行入口均支持 `--prepare-only`；泛化入口用该选项替换 `--run-all`。准备模式只冻结、检查输入，不执行物理积分。对比运行的更多选项见 `--help` 和[三方法说明](README_CH5_3_zh.md)。

消融和对比从 0 s 预抓取开始；泛化从原合法 8.5 s 初态开始。它们不应被描述为完全相同的初始化协议。泛化的平移扰动增加有限序列幅值标定，与消融/对比的理论稳态标定有区别，不能将跨实验结果直接排名。

## 只画图、生成 report

所有独立绘图/report 入口都使用 `--data` 指定已有实验目录，`--output` 指定新的输出目录。省略 `--output` 时自动创建带时间戳的目录。**消融旧独立脚本的 `--output` 不再表示输入目录。**

```bash
python -B demo/plot_ablation_b0_b3_paper_v3.py --data results/ablation_new --output results/ablation_figures_new
python -B demo/postprocess_ablation_b0_b3_paper_v3.py --data results/ablation_new --output results/ablation_report_new
python -B demo/plot_ch5_3_comparative_studies.py --data results/comparison_new --output results/comparison_figures_new
python -B demo/report_ch5_3_comparative_studies.py --data results/comparison_new --output results/comparison_report_new
python -B demo/plot_ch5_4_generalization.py --data results/generalization_new --output results/generalization_figures_new
python -B demo/report_ch5_4_generalization.py --data results/generalization_new --output results/generalization_report_new
```

论文总入口的三个默认输入：

| 类别 | 默认已有数据 |
|---|---|
| 消融 | `results/ablation_b0_b3_g2g5_paper_v3` |
| 对比 | `results/ch5_3_comparative_studies_20261030` |
| 泛化 | `results/ch5_4_a4_generalization_10hz10mm_v1` |

```bash
# 直接处理目前三套正式数据，输出到新的带时间戳目录
python -B demo/demo_paper_figures.py

# 处理新实验数据
python -B demo/demo_paper_figures.py \
  --ablation-data results/ablation_new \
  --comparison-data results/comparison_new \
  --generalization-data results/generalization_new \
  --output results/paper_new
```

输出分为 `ablation/`、`comparison/`、`generalization/`，包含 CSV/Markdown 表、PDF/PNG 图及 report。`PAPER_MANIFEST.json` 保存输入与分析源码哈希；每组 `INPUT_PROVENANCE.json` 记录输入前后不变、物理步数 0。泛化 `figures/REUSED_SCENES.json` 区分复用的场景图与本次新绘制的数值图。离线报告引用原运行状态，不重新认证清理后的工作区源码。

## 实际依赖与归档

- `_ablation_b/`：最新方案的实验配置、共享运行后端、快照验证；已移除旧 A 系列评价/报告后端及隐式历史后端加载。
- `_ablation_paper_v3/`：四组消融的冻结、记录、独立指标、图、报告、资格核验。
- `_comparison/`：三方法共享测量适配、记录、运行和限制监测；旧五方法冻结/评价入口与 Caccavale 执行分支已归档。
- `_ch5_3/`、`analysis/ch5_3_*.py`：正式三方法管线及独立重算。历史终期证据审查工具保留在 `analysis/`。
- `developsuit/ch5_4_generalization/`：泛化的配置、运行、数值评价、报告、场景渲染及验证。独立论文入口只使用数值评价/报告模块。
- `analysis/offline.py`、`analysis/paper_results.py`：离线导入隔离、只读数据保护及统一论文输出。

仍被运行快照、原冻结参数或模型实际使用的共享模块与历史输入保留。尤其消融运行使用原冻结 MONITOR_ONLY 白名单文件以保持历史资格，不能把其依赖按名称任意删除。主演示详细依赖见[依赖说明](DEPENDENCIES_local_fullband_admittance_full_demo.md)。

旧入口、失败方案、专项诊断、旧测试及本次清理前源码副本位于 [archive/demo_retired_20261030](../archive/demo_retired_20261030/README.md)。原文件路径、归档位置、SHA256 见其 `MANIFEST.json`。历史 `results/`、冻结源码及证据 ZIP 保持原样。

当前正式消融和限制监测测试迁移至 `tests/demo/`，不放在 `demo/` 内；运行入口中的测试路径及快照清单已同步调整。历史数据包含清理前源码哈希，针对它们的旧“当前工作区必须完全不变”检查预期会报告本次整理，历史证据应使用各自冻结快照复核。
