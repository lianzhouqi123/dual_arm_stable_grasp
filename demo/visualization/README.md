# B0 / G2-G5 Primary+A4：完整运行与阶段恢复

入口：`demo/demo_local_fullband_admittance_full_demo.py`，Python 环境 `mujoco_warp_rl_v2611`。

完整 25 s 主 demo 已默认使用 P0。启动与参数见[项目说明](../../README.md)。下述 B0 流程可用 `--controller B0` 选择，旧 36 s 及阶段恢复继续使用 B0。

B0 控制方法为 G2-G5 Primary + 线性功率对偶本地导纳 + 本地 EEF P/D。gF=1，Secondary 无 REF1/Relative/Common 投影；Primary 保留 100 Hz 协调，本地 A4 以 1 kHz 执行。每 tick 的运动学来自当前状态 scratch，正式 Observer 保留上一物理步测量。

在文件前部设置 `START_MODE`：

任务场景由同一文件前部的 `EXPERIMENT_SCENARIO` 选择，也可用命令行 `--scenario` 临时覆盖：

| 值 | 行为 |
|---|---|
| `"circle_with_noise"`（默认） | 从零运行 0–25 s；17–25 s 同时跟踪 circle 并施加两台基座的独立滤波白噪声；正式阶段指标只统计 `circle`。 |
| `"legacy_36s"` | 保留原 0–36 s 任务；正式阶段指标分别统计 `circle` 和 `disturbance`。 |

新场景的扰动与圆轨迹共享同一个 `[17,25)` s 阶段，不再执行旧任务的独立 disturbance 和 recovery 阶段。两种场景仍使用同一预抓取、控制器、模型和绘图入口。

| 值 | 行为 |
|---|---|
| `"full"` | 按 `EXPERIMENT_SCENARIO` 从零执行完整任务。 |
| `"record"` | 仅用于 `legacy_36s`：从零执行 0–36 s，在 Circle 和 Disturbance 首个控制步**之前**保存完整初态。 |
| `"circle"` | 加载 Circle 初态，仅执行原时间轴的 17–25 s，共 8,000 步。 |
| `"disturbance"` | 仅用于 `legacy_36s`：加载 Disturbance 初态，仅执行 26–32 s，共 6,000 步。 |

两个阶段的实际区间按 `PHASE_NAMES`、`PHASE_DURATIONS_S` 计算。每一步仍是真实 1 ms MuJoCo 积分。阶段模式不运行预抓取或其他阶段，不用历史轨迹替代当前闭环。

## 使用

```bash
conda activate mujoco_warp_rl
python demo/demo_local_fullband_admittance_full_demo.py --headless --scenario legacy_36s --start-mode record
```

直接运行新的 25 s 复合任务：

```bash
python demo/demo_local_fullband_admittance_full_demo.py --headless --scenario circle_with_noise
```

然后修改顶部控制参数，将 `START_MODE` 设为 `"circle"` 或 `"disturbance"` 后照常启动。也可通过命令行覆盖启动模式：

```bash
python demo/demo_local_fullband_admittance_full_demo.py --start-mode circle --viewer
python demo/demo_local_fullband_admittance_full_demo.py --start-mode disturbance --headless
```

`STAGE_STATE_DIRECTORY` 是初态集合的父目录；每次 record 在其下建立独立的运行名称子目录，包含 `circle.pkl.gz`、`disturbance.pkl.gz` 和 `manifest.json`。只有完整 record 成功后才更新 `LATEST.json`。已有快照不覆盖。

`STAGE_STATE_SET = "latest"` 使用最近完成的 record；也可填写某次 record 的运行名称，固定同一组初态进行多次调参。对应命令行选项为 `--state-dir`、`--state-set`。第一次使用阶段模式前需要有一组完整 record。

## 恢复内容与当前参数

保存并恢复完整原生 `MjData`，包括 qpos/qvel、warmstart、ctrl、约束激活、传感器与加速度缓存、原全局时间，以及：

- Primary reaching 滤波历史和 tick；
- 两臂 RBF 权重、更新/投影计数及虚拟关节参考速度积分；
- A4 导纳 x/v/a、上一残差和 1 kHz tick；
- B0 控制组标识；旧 REF1 及其他消融组的快照不能恢复为 B0；
- COMM100 packet 与平滑历史；
- 正式 Observer 的已完成测量包、因果加速度历史及计数；
- 绘图 Observer 的独立采样历史、上一执行力矩和随机数状态。

恢复过程不插入新的测量，也不重新初始化 RBF/导纳积分。MuJoCo 窗口初始化内部自带的 `mj_forward` 完成后，会在锁内恢复原生缓存，再进入首个控制步，因此保留原 Observer 约 1 ms 缓存相位。

当前顶部参数和当前 RBF 配置先用于创建新控制器，再将保存的动态历史恢复进去。导纳 M/D/K 及现有有效 Primary/reaching/RBF 参数使用**当前值**；A4 固定线性恢复、gF=1、本地冻结 P/D，不被旧配置覆盖。任务参考和扰动由保存的 anchor 及当前任务参数重新生成。

模型、质量/COM/抓取标定、RBF 基函数中心/宽度/归一化若发生变化，需要重新 record，避免旧历史改变含义。A4 位移/速度经验值仅用于监测，不阻断恢复或裁剪状态；RBF 权重边界仍必须容纳保存权重。旧控制器快照必须重新 record，程序不会静默迁移旧 REF1 历史。原有控制时钟和配置合法性检查继续生效。

阶段调参结果对应“保存参数形成的阶段初态 + 当前参数的后续闭环”，与用新参数从零运行形成的历史有所区别。

## 图、指标与参数记录

四种模式均在独立结果和图片目录中输出当前运行的时间序列、16 张图及阶段指标。阶段图使用原全局时间，只覆盖所选阶段；新场景的阶段指标只包含 `circle`，旧场景包含 `circle` 与 `disturbance`。

- `run_parameters.json`：当前生效的顶部参数与启动模式。
- `checkpoint_source.json`：加载的文件、校验值、保存时参数及与当前参数的差异。
- `run_audit.json`：本次实际物理步数、区间、控制参数和指标；阶段模式的步数不包含历史。
- `phase_metrics.json` / 图片目录的 `phase_metrics.md`：阶段跟踪、Internal Force/Moment 指标。
- `closed_loop_timeseries.npz`、`terminal_state.npz`：本次真实闭环数据与结束状态。

保存与加载阶段初态使用默认快速模式。

## Disturbance 扰动模式

顶部的 `DISTURBANCE_MODE` 是唯一的模式开关：

| 值 | 施加内容 |
|---|---|
| `"white_noise"` | 默认。两台底座独立的六维白噪声，经因果二阶低通后施加。 |
| `"sine"` | 仅原六维正弦，不叠加 burst 或白噪声。 |
| `"burst"` | 仅原 29 秒附近的短时 X 方向扰动，不叠加正弦。 |
| `"none"` | 无基座扰动。 |

四种模式互斥，扰动只在所选场景的 `DISTURBANCE_START_S` 至 `DISTURBANCE_END_S` 内生效；新场景为 17–25 s，旧场景为 26–32 s。
沿用原六维机械臂基座／柔性安装座参考通道，位置与角度参考通过原安装座刚度转换为物理广义力；
不往传感器、载荷或控制器输出中添加噪声。

白噪声参数均在 demo 前部：

- `WHITE_NOISE_TRANSLATION_STD_MM = 10.0`，对应 `WHITE_NOISE_STD_M_RAD = (0.01, 0.01, 0.01, 0.004, 0.004, 0.005)`：低通后、限幅和包络前的稳态目标标准差，依次为 x/y/z/Rx/Ry/Rz，即 10/10/10 mm 和 4/4/5 mrad。
- `WHITE_NOISE_CUTOFF_HZ = 10.0`：因果二阶 Butterworth 低通截止频率。
- `WHITE_NOISE_SEED`：可复现的种子；两底座派生独立随机数流，各轴独立采样。修改截止频率或阶段时长不会改变对应阶段的原始白噪声前缀。
- `WHITE_NOISE_RAMP_S = 0.5`：首尾五次平滑淡入淡出。
- `WHITE_NOISE_CLIP_SIGMA = 3.0`：滤波输出限制在 ±3σ；默认平移峰值不超过 30/30/30 mm，转动不超过 12/12/15 mrad。

原始白噪声按滤波器理论噪声增益缩放，并以独立的历史噪声预热滤波状态。
不使用本次未来样本的实际 RMS 来归一化；有限时长、限幅与包络会使实际标准差与目标略有差异。

`generated_base_disturbance.npz` 保存标准白噪声、物理单位输入、滤波输出、包络和最终注入量；
`base_disturbance_summary.json` 保存两底座各轴的实际标准差和峰值。
完整任务参考仍保存在 `generated_task_schedule.npz`。

日常运行命令和四张论文图配置见 [主 README](../../README.md)，运行模块见 [依赖说明](DEPENDENCIES.md)。
