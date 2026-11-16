# 低频通信审查与Carriero有限参数整定

入口：`demo/comparison/run_carriero_communication_study.py`。使用环境 `mujoco_warp_rl`。

```bash
conda activate mujoco_warp_rl

# 第一阶段：只读审查、零物理积分接口测试、冻结候选和选择规则
python -B demo/comparison/run_carriero_communication_study.py --stage audit --output results/carriero_study_new

# 第二阶段：按已冻结规则运行候选、冻结选择，再运行独立扰动验证并生成报告
python -B demo/comparison/run_carriero_communication_study.py --resume --output results/carriero_study_new

# 第三阶段：仅从已有RAW重新生成报告
python -B demo/comparison/run_carriero_communication_study.py --stage report --output results/carriero_study_new
```

省略 `--output` 时为 `results/carriero_communication_tuning_20261109`。默认历史输入为 `results/circle_with_noise_20261108/comparison`，可用 `--history` 显式指定。历史复用要求关键控制器/模型/冻结参数相同，并校验原始数据、完整任务、实际输入、初始q/dq和通信记录；不从旧表格复制性能数值。默认以4个独立进程运行，可用 `--workers 1` 串行。

本研究恰好五种Carriero配置：C0原始；C1/C2将名义速度PI尺度从20rad/s提高到40/80rad/s；C3/C4分别在40/80rad/s下再令上层KP×4、KD×2。k0、通信、Observer、控制结构不变。参数只在新运行的隔离进程内注入；生产源码和原始参数文件不改。原始CoMLA、Liu和Carriero C0训练成绩引用已验证完整闭环归档，新增C1–C4运行同种子任务。

先按位置峰值≤3mm、姿态峰值≤2°筛选。在合格组中，选择Force、Moment、实际力矩率相对C0之比的等权均值得分最低者。若没有候选达标，按最大峰值违约比选取并明确标记未达标。随后在seed=20261109的独立扰动下验证所选配置，同时运行C0、CoMLA和Liu作为对照；不会根据独立验证结果再选参。训练seed=20261025，场景和完整评价窗口[17,25)s保持不变。

源码和实际日志审查确认三种方法均满足每方向通信≤100Hz、本地控制≤1kHz；现有接口不需要适配。CoMLA为同tick消息+5ms平滑，基线为1ms传输+ZOH，Liu另有25Hz修正保持。基线使用上一Euler几何缓存、当前q/dq；这些差异保留并披露。预先冻结的已知任务参考不等于未来实际状态；禁止读取未来物理状态、未来扰动或高频邻臂真值。

主要结果：

- `audit/communication_review.md/.json`、`interface_probes.json`：只读审查、实际缓存方程重建、隔离测试。
- `STUDY_PLAN_FROZEN.json`：运行前冻结的五候选、种子、阈值、选择规则及原始来源哈希。
- `SELECTION_FROZEN.json`：独立验证之前冻结的选择。
- `runs/*/raw/`：全部新增真实闭环原始数据；失败尝试与完整状态一并保留。
- `tables/candidates.csv/.json`：五候选完整精度指标。
- `tables/independent_validation.csv/.json`：独立序列C0、所选参数、CoMLA和Liu。
- `tables/formal_external_comparison.csv/.json`：独立序列的三方法正式对比。
- `report/communication_and_carriero_tuning_report.md`：中文完整报告与论文V-C可用段落。
- `diagnostics/`：统一指标、实际增益方程、匹配条件、原参数保持不变、有效性及输入哈希。
- `manifest.json`、`analysis_source_snapshot/`：所有产物及分析源码版本。

report/plot的统一指标仍由 `analysis/composite_metrics.py` 计算。图件不是本轮整定的必需产物；三类统一评价入口现已分别归入 `demo/ablation/`、`demo/comparison/`、`demo/generalization/`，正式历史结果保持原样。

测试：`python -B -m pytest tests/test_carriero_tuning.py -q`。接口探针使用合成局部输入验证因果性，物理积分步数0，绝不会作为实验性能数据使用。
