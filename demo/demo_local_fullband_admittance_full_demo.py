#!/usr/bin/env python3
"""CoMLA P0 / B0 / G2-G5 Primary + A4 linear power-dual local EEF P/D control.

Primary communicates at 100 Hz; each arm runs A4 at 1 kHz. The default full
run starts from zero. ``EXPERIMENT_SCENARIO`` selects the legacy 36 s task or
the 25 s task that combines circle tracking with base disturbance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT,):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

if __name__ == "__main__":
    from demo._shared.comla_environment import activate
    activate()

import mujoco
import numpy as np
from developsuit.controllers.comla_p0 import P0Feedback, BASE_STD, ORIGINAL_STD, ALPHA, GAIN, POLE, BETA
from developsuit.utils.comla_wrenches import weld_measurement
from developsuit.runtime import comla_pregrasp
from developsuit.runtime.comla_observer import CausalAdapter, LocalObserver

# ============================================================
# B0 / G2-G5冻结参数；六维轴序 [x, y, z, Rx, Ry, Rz]
# “冻结”是研究比较基线，不表示已获得实物部署或充分鲁棒性资格。
# ============================================================

# A. 仿真时钟、任务阶段与运行模式
FAST_MODE = True  # B0正式执行路径；记录16张图及本地A4诊断量
CONTROL_DT = 0.001  # 真实MuJoCo积分与本地控制周期，s；严格每次推进1ms
LEGACY_SCENARIO = "legacy_36s"
CIRCLE_WITH_NOISE_SCENARIO = "circle_with_noise"
SCENARIOS = (CIRCLE_WITH_NOISE_SCENARIO, LEGACY_SCENARIO)
EXPERIMENT_SCENARIO = CIRCLE_WITH_NOISE_SCENARIO  # 选择25s复合任务或原36s任务
FULL_TASK_DURATION_S = 36.0  # 旧任务完整时间轴；新任务从同一轨迹前缀截断到25s
SIM_DURATION_S = 25.0 if EXPERIMENT_SCENARIO == CIRCLE_WITH_NOISE_SCENARIO else FULL_TASK_DURATION_S
PREGRASP_DURATION_S = 8.5  # 从零完成hold/align/close后建立grasp weld，s
ACTIVE_START_TICK = 8500  # Primary/本地导纳在焊接后接管的全局tick
LOCAL_CONTROL_RATE_HZ = 1000.0  # 每臂本地控制频率，Hz
COMM_RATE_HZ = 100.0  # 仅Primary跨臂运动测量通信
COMM_PERIOD_TICKS = 10  # 原100Hz通信间隔，tick
COMM_SMOOTH_TICKS = 5  # 原Primary跨臂测量包因果平滑长度，tick
RANDOM_SEED = 20260917  # 原初态与控制器随机数种子
PHASE_NAMES = ("hold", "align", "close", "weld_hold", "lift", "final_hold", "circle", "compliance_release", "disturbance", "recovery")
PHASE_DURATIONS_S = (1.0, 6.0, 1.5, 1.0, 5.0, 2.5, 8.0, 1.0, 6.0, 4.0)  # 完整旧时间轴共36秒
START_MODE = "full"  # full：按EXPERIMENT_SCENARIO从零运行；circle/disturbance/record为旧阶段工具
STAGE_STATE_DIRECTORY = ROOT / "results/local_fullband_admittance_full_demo/stage_start_states"
STAGE_STATE_SET = "latest"  # latest：最近完整record；也可填写record运行的run-name来固定初态
# 阶段模式保留MuJoCo、RBF权重/积分、reaching、A4导纳x/v/a及正式Observer缓存。
# 当前顶部控制参数重新生效，不用保存时的增益覆盖它们；快照/当前参数分别写入当次结果。


def _scenario_settings(scenario):
    if scenario == CIRCLE_WITH_NOISE_SCENARIO:
        return dict(name=scenario, duration_s=25.0, stop_tick=25000,
                    disturbance_start_s=17.0, disturbance_end_s=25.0,
                    evaluation_phases=("circle",))
    if scenario == LEGACY_SCENARIO:
        return dict(name=scenario, duration_s=FULL_TASK_DURATION_S,
                    stop_tick=round(FULL_TASK_DURATION_S / CONTROL_DT),
                    disturbance_start_s=26.0, disturbance_end_s=32.0,
                    evaluation_phases=("circle", "disturbance"))
    raise ValueError(f"未知任务场景：{scenario}；可选 {SCENARIOS}")


_DEFAULT_SCENARIO_SETTINGS = _scenario_settings(EXPERIMENT_SCENARIO)

# B. A4线性六维功率对偶导纳；位移/速度经验界只监测，不裁剪
LF_ENABLED = False  # 不创建LF优化器、不提交LF target、不增加LF直接力矩
LOCAL_ADMITTANCE_ENABLED = True  # 启用每臂独立的本地六维导纳
LOCAL_HIGHPASS_ENABLED = False  # 不将4Hz高通残差用于驱动
ADMITTANCE_INPUT_MODE = "FULL"  # 驱动力=-diag(I,J_left(rho)).T @ 完整本臂接触残差
ADMITTANCE_FORCE_FEEDBACK_GAIN_MULTIPLIER = 1.0  # A4功率对偶输入，g_F=1
HF_INPUT_SIGN = -1.0  # 原Physical Contact Residual到导纳驱动力的符号
HF_RHO = 0.60  # 原非线性恢复阈值；不是R75消融版本
HF_DISPLACEMENT_M_RAD = (4e-4, 4e-4, 4e-4, 2e-3, 2e-3, 2e-3)  # 历史位移经验值，仅监测，不参与A4积分或执行裁剪
# 监测界按两位有效数字记录；不参与A4积分、裁剪或控制决策。
HF_VELOCITY_M_S_RAD_S = (0.0050, 0.0050, 0.0050, 0.025, 0.025, 0.025)  # 历史速度经验值，仅监测
HF_WRENCH_SCALE = (0.8552789194578617, 0.22215505787083498, 0.070353471219154, 0.042639166479500945, 0.1021145914120186, 0.0669240316753308)  # 冻结六轴wrench标度
# HF_M = (27.080585144940695, 7.034066692376577, 2.2275928053974465, 0.270015676076608, 0.646648204313714, 0.42380138146636387)  # 原虚拟质量/转动惯量
# HF_D = (6806.0933877006855, 1767.8537796504727, 559.8551354100877, 67.86234114530824, 162.52041985031963, 106.51290452767473)  # 原六轴阻尼
HF_NONLINEAR_STIFFNESS_ENABLED = False  # True：原非线性恢复力；False：纯线性恢复力=HF_LINEAR_K*x
# 六轴值按 [x,y,z,Rx,Ry,Rz]；活动导纳参数采用两位有效数字，优先落在0/5。
HF_M = (27.0, 7.0, 2.2, 0.27, 0.65, 0.42)
HF_D = (900.0, 230.0, 75.0, 9.0, 21.0, 14.0)
HF_LINEAR_K = (21000.0, 5500.0, 1800.0, 210.0, 510.0, 340.0)
HF_K0 = (27000.0, 6900.0, 2200.0, 270.0, 640.0, 420.0)  # 仅非线性兼容模式；正式A4保持线性模式
HF_KE = (240000.0, 62000.0, 20000.0, 2400.0, 5700.0, 3800.0)  # 非线性模式兼容参数；正式B0不启用
# 导纳方程：HF_M*xdd + HF_D*xd + HF_LINEAR_K*x = -J_xi.T @ residual。
# 非线性参数仅为历史导入兼容保留，正式B0禁止开启非线性恢复势。
# 线性模式：有效k0=HF_LINEAR_K、ke=0；切换不重算M/D，也不改变位移/速度上限。

# B2. 旧REF1参数名称仅为历史工具兼容保留；A4执行增益在共用控制模块冻结。
REF1_ENABLED = False
REF1_NATURAL_HZ = 2.5
REF1_POSITION_GAIN_MULTIPLIER = 1.8
REF1_VELOCITY_GAIN_MULTIPLIER = 1.8
CONTROL_VARIANT = "A4_LINEAR_POWER_DUAL_G1_LOCAL_EEF_PD_1KHZ_G2G5"
REFERENCE_CONSTRAINT_POLICY = "MONITOR_ONLY"
LOCAL_EEF_KP = (440.0,) * 6
LOCAL_EEF_KD = (70.0,) * 6

# C1. 旧R1配置仅为历史导入兼容保留；B0不创建资格/恢复节点
R1_ENABLED = False  # False：旁路资格/同步接管/恢复，HF从接管首步直接gamma=1；不关闭HF
R1_C2_CHECKS_ENABLED = False  # B0虚拟参考经验界仅监测；无端点硬裁剪
# 两个开关独立：仅关闭R1_ENABLED时，C2仍按本开关检查。均只在运行开始时配置，不支持中途切换。
# --audit-mode使用同一B0控制律，采用分块记录。

# C2. R1资格、渐进接管及恢复参数
R1_QUALIFY_SAMPLES = 10  # 原连续合法样本资格要求
R1_RAMP_DURATION_S = 0.200  # 原渐进接管时长，s
R1_RECOVERY_DURATION_S = 0.050  # 原C2回零时长，s
R1_CONTACT_MIN_FORCE_N = 0.05  # 原本臂接触资格力阈值，N
R1_CONTACT_MAX_WRENCH = (50.0, 50.0, 50.0, 5.0, 5.0, 5.0)  # 原资格wrench范围，N/Nm
R1_QUALIFIED_PHASES = ("weld_hold", "lift", "final_hold", "circle", "compliance_release", "disturbance", "recovery")  # 允许接触资格有效的任务阶段

# C3. R1时间相位与C2检查的数值容差（非控制增益；默认等于原实现）
R1_OBSERVER_PHASE_TOLERANCE_S = 1e-9  # 正式Observer测量及其名义补偿均为t-1ms；首步为fresh例外
R1_C2_RELATIVE_TOLERANCE = 64 * np.finfo(float).eps  # p/v全区间上限=HF位移/速度上限*(1+本容差)
R1_RECOVERY_CLOCK_TOLERANCE_S = 1e-15  # 恢复时长与整数个1ms控制步的一致性容差，s
# 包版本2、双方sender/tick、上一tick资格样本及同一epoch是固定协议，沿用100Hz，不设放宽开关。
# Bernstein仅为C2的等价认证算法；控制器中的C2_CERTIFICATE_ENABLED=False仍会执行原求根检查。

# C4. 独立于R1开关的全局运行保护与任务评价
JOINT_TORQUE_LIMIT_NM = 80.0  # 原运行时硬保护阈值；不是新增力矩裁剪器
TASK_TRANSLATION_TOLERANCE_M = 0.003  # 原任务评价容差，m；仅评价/绘图，不新增hard stop
TASK_ROTATION_TOLERANCE_RAD = float(np.deg2rad(2.0))  # 原任务评价容差，rad

# D. Primary Common PD、物体惯量NTSMC与原RBF执行
# G1已在正式Primary中生效：self加速度用“抓取点世界位置-COM”传递；名义O→EEF参考独立生成。
PRIMARY_KP = (8.0, 2000.0, 2000.0, 4.0, 4.0, 4.0)  # 原Common位置/姿态增益
PRIMARY_KD = (5.0, 30.0, 30.0, 2.0, 2.0, 2.0)  # 原Common线速度/角速度增益
NTSMC_ALPHA = 0.6  # 原terminal幂指数
NTSMC_EPSILON = 0.05  # 原terminal正则化常数
NTSMC_ERROR_SCALE = (0.01, 0.01, 0.01, 0.1, 0.1, 0.1)
NTSMC_LAMBDA_1 = (1.4, 60.0, 60.0, 1.7, 1.7, 1.7)
NTSMC_LAMBDA_2 = (0.07, 3.1, 3.1, 0.09, 0.09, 0.09)
NTSMC_KR = (5.0, 30.0, 30.0, 2.0, 2.0, 2.0)
NTSMC_KS = (0.005, 0.15, 0.15, 0.0025, 0.0025, 0.0025)
NTSMC_PHI = (0.02, 0.05, 0.05, 0.06, 0.06, 0.06)
SELF_REACH_CUTOFF_HZ = 3.0  # 原Primary self-inertia reaching路径低通，不是导纳输入滤波
SELF_JACOBIAN_DAMPING = 0.03  # 原Primary加速度求解阻尼
PRIMARY_VIRTUAL_REFERENCE_KAPPA = 2.0  # s^-1；固定虚拟速度参考回注，不改变最终加速度命令
NOMINAL_PAYLOAD_INERTIA_KG_M2 = (0.02, 0.02, 0.02)  # 原Primary名义物体惯量
RBF_CONFIG_PATH = ROOT / "configs/rbf_v3_frozen_config.json"  # 原逐关节增益/中心/宽度/归一化配置；权重从零在线初始化
CALIBRATION_PATH = ROOT / "configs/rbf_v3_grasp_calibration.json"  # 原质量、COM、抓取几何静态标定

# E. 36秒任务与双基座扰动（每次仅选择一种；不是传感器噪声）
TRAJECTORY_TYPE = "circle"  # 世界YZ平面圆轨迹
CIRCLE_RADIUS_M = 0.025  # 圆半径，m
CIRCLE_PERIOD_S = 2.0  # 圆周期，s
LIFT_HEIGHT_M = 0.10  # 抬升高度，m
DISTURBANCE_MODE = "white_noise"  # white_noise：独立六维低通白噪声；sine：原正弦；burst：仅原短脉冲；none：无扰动
DISTURBANCE_FREQUENCY_HZ = 1.0  # 仅sine模式：mount正弦扰动频率，Hz
DISTURBANCE_START_S = _DEFAULT_SCENARIO_SETTINGS["disturbance_start_s"]  # 随场景选择，s
DISTURBANCE_END_S = _DEFAULT_SCENARIO_SETTINGS["disturbance_end_s"]  # 随场景选择，s
DISTURBANCE_AMPLITUDE = (0.012, 0.008, 0.010, 0.04, 0.04, 0.05)  # 仅sine模式：六轴参考幅值，m/rad
WHITE_NOISE_SEED = 20261025  # 两台底座派生独立随机数流；六轴各自采样，固定种子便于比较参数
WHITE_NOISE_CUTOFF_HZ = 10.0  # 扰动超参数：因果二阶Butterworth低通截止频率，Hz
WHITE_NOISE_TRANSLATION_STD_MM = 10.0  # 扰动超参数：X/Y/Z三轴低通后稳态目标标准差，mm
WHITE_NOISE_STD_M_RAD = (WHITE_NOISE_TRANSLATION_STD_MM * 1e-3,) * 3 + (0.004, 0.004, 0.005)  # [x,y,z,Rx,Ry,Rz]，m/rad；转动轴单独用rad设置
WHITE_NOISE_RAMP_S = 0.5  # 阶段首尾五次平滑淡入/淡出，s
WHITE_NOISE_CLIP_SIGMA = 3.0  # 低通输出峰值限制为±3σ，再乘首尾包络
# σ指限幅和首尾包络之前的平稳滤波输出；原始白噪声幅值按滤波器增益补偿，不按本次样本RMS归一化。
# BURST_*仅在DISTURBANCE_MODE="burst"时生效，不与正弦或六维白噪声叠加。
BURST_START_S = 29.0  # 两侧mount的x参考增量开始时刻，s
BURST_SEED = 20261012  # 原固定种子，不读取归档扰动数组
BURST_CUTOFF_HZ = 20.0  # 原参考随机序列的一阶滤波频率，Hz
BURST_SIGMA_M = 0.00012  # 原稳态目标RMS，m
BURST_TOTAL_SAMPLES = 500  # 原生成序列长度，后250点为0
BURST_ACTIVE_SAMPLES = 250  # 原有效burst长度，tick
BURST_RAMP_SAMPLES = 20  # 原两端五次平滑包络长度，tick

# F. 原从零预抓取与被动环境参数
PREGRASP_KP = 6500.0  # 原关节计算力矩位置增益
PREGRASP_DAMPING_RATIO = 0.32  # 原非夹爪关节阻尼比
PREGRASP_GRIPPER_CLOSED = -0.4  # 原闭爪目标，rad
PREGRASP_GRIPPER_KP = 18.0  # 原夹爪位置增益
PREGRASP_GRIPPER_KD = 0.9  # 原夹爪阻尼
PREGRASP_IK_TCP_M = 0.3612  # 原RM65 TCP长度，m；几何标定值，不作增益舍入
PREGRASP_ARM_QPOS_DEG = (0.0, -40.0, -120.0, 0.0, 70.0, 0.0)
PREGRASP_BASE_QPOS = ((-1.0, 0.0, 0.0), (1.0, 0.0, np.pi))
MOUNT_STIFFNESS = (50000.0, 50000.0, 70000.0, 5000.0, 5000.0, 4000.0)  # 原MJCF被动刚度，禁止改模型
XML_PATH = ROOT / "developsuit/assets/robots/mobile_robot.xml"
# 底盘外观XYZ缩放：developsuit/assets/robots/omni_chassis_assets.xml中的mesh scale；两台机器人共用。

# G. 正式评价（仅仿真后统计，不参与在线控制）
INTERNAL_MOMENT_WEIGHT = 4.523821833545546  # 原完整12D Physical Internal的Moment权重
# 原Common/Internal势阱仅用于原评价接口，不在线优化、不改变Primary。
COMMON_SOFT_WELL = (0.0004747360246577246, 0.0002730348294760557, 0.0004311883449993698, 0.019961308949485012, 0.0015406911760730952, 0.002233523134438545)  # 以下四组静态评价标度由冻结参数精确填写，非历史轨迹
COMMON_HARD_WELL = (0.0009216107337679949, 0.000823913997424283, 0.0020525340632215894, 0.027211633775407574, 0.002269230160504479, 0.0037805744883252393)
INTERNAL_SOFT_WELL = (6.295956737642162, 1.6843413992661496, 0.21503975246811868, 0.2987013615214263, 0.7296415995702394, 1.386967924328001)
INTERNAL_HARD_WELL = (9.303907752266765, 3.0064845594039453, 2.276106806929663, 0.47324671300075527, 1.9983375453518304, 2.1712766692261076)
EVALUATION_PHASES = _DEFAULT_SCENARIO_SETTINGS["evaluation_phases"]  # 当前任务实际统计的阶段
TAKEOVER_EVALUATION_PHASE = "weld_hold"  # 抓持接管8.5–9.5s单独给峰值，不混入正式阶段RMS

# H. 显示、数据和图片；每次运行自动新建时间标记子目录
ENABLE_LIVE_VIEWER = True  # 与参考demo相同，默认显示；服务器验证用--headless
SAVE_TIMESERIES = True  # 保存当次预抓取及完整闭链逐1ms数据
SAVE_PLOTS = True  # 正常结束或异常停止后，均尽量用本次已有数据绘图
PLOT_DPI = 160  # PNG分辨率
PLOT_FONT = "Noto Sans CJK SC"  # 中文字体；未安装时绘图函数会尝试其他中文字体
CHUNK_SIZE = 1000  # 审计模式/禁用快速预分配时的数据分块长度，tick
FAST_PREALLOCATE_LOG = True  # 快速模式预分配全部27500步绘图字段，仿真结束时一次压缩保存
OUTPUT_DIRECTORY = ROOT / "results/local_fullband_admittance_full_demo"
FIG_DIRECTORY = ROOT / "fig/local_fullband_admittance_full_demo"


from developsuit.runtime.local_fullband_runtime import ExperimentRuntime, frozen  # noqa: E402
from developsuit.controllers.local_admittance_primitives import HFParameters, RHO  # noqa: E402
from developsuit.utils.local_fullband_task import FrozenPotential, noise_burst  # noqa: E402
from developsuit.controllers.local_fullband_admittance_fast import (  # noqa: E402
    FastFullBandAdmittanceController, FastPlotRecorder, finish_plot_variables,
)
from developsuit.utils.plot_array_recorder import PlotArrayRecorder  # noqa: E402
from developsuit.controllers.local_admittance_r1_settings import R1Settings  # noqa: E402
from developsuit.controllers.relative_admittance_reference import RelativeReferenceSettings  # noqa: E402
from developsuit.utils.fullband_phase_metrics import calculate_phase_metrics, write_phase_metrics_markdown  # noqa: E402
from developsuit.p4_s3b.observer import GraspRotationMeasurementAdapter  # noqa: E402
from developsuit.runtime import local_fullband_checkpoint as stage_checkpoint  # noqa: E402
from developsuit.utils.base_disturbance import filtered_white_noise  # noqa: E402



def _json_safe(value):
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(v) for v in value]
    return value


def _write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(_json_safe(value), ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")


def _pack(rows):
    return {key: np.asarray([row[key] for row in rows]) for key in rows[0]} if rows else {}


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _phase_window(name):
    phase = PHASE_NAMES.index(name)
    return tuple(round(sum(PHASE_DURATIONS_S[:i]) / CONTROL_DT) for i in (phase, phase + 1))


def _resolve_stage_state(directory, state_set, phase):
    directory = Path(directory).resolve()
    if state_set == "latest":
        latest = directory / "LATEST.json"
        if not latest.is_file():
            raise ValueError(f"尚无阶段初态，请先设置START_MODE='record'完整运行一次：{directory}")
        state_set = json.loads(latest.read_text())["state_set"]
    if Path(state_set).name != state_set or state_set in (".", ".."):
        raise ValueError("STAGE_STATE_SET必须为latest或单个record运行名称")
    bundle = directory / state_set
    manifest = json.loads((bundle / "manifest.json").read_text())
    if not manifest["completed"] or manifest["mujoco_version"] != mujoco.__version__:
        raise ValueError("阶段初态记录尚未完成或MuJoCo版本不一致，请重新record")
    entry = manifest["states"][phase]
    path = bundle / entry["file"]
    if path.parent != bundle or Path(entry["file"]).name != entry["file"]:
        raise ValueError("阶段快照路径无效")
    state = stage_checkpoint.load(path, expected_sha256=entry["sha256"])
    if state["phase"] != phase or state["global_index"] != _phase_window(phase)[0]:
        raise ValueError("当前阶段起点与保存状态不一致，请恢复原时间轴或重新record")
    return state, dict(path=str(path), sha256=entry["sha256"], state_set=state_set,
                       saved_parameters=state["parameters"], provenance=state["provenance"])


def _restored_viewer(env, environment):
    # launch_passive内部会mj_forward；保留原始completed-sample缓存，避免改Observer相位。
    completed_sample = mujoco.MjData(env.model)
    mujoco.mj_copyData(completed_sample, env.model, env.data)
    before = set(threading.enumerate())
    try:
        env.viewer = mujoco.viewer.launch_passive(env.model, env.data)
    finally:
        environment["viewer_threads"].extend(t for t in threading.enumerate() if t not in before)
    for name, value in frozen._viewer_camera().items():
        setattr(env.viewer.cam, name, value)
    env.viewer.sync()
    with env.viewer.lock():
        mujoco.mj_copyData(env.data, env.model, completed_sample)


def _hf_parameters():
    """参数显式独立赋值；不因容差变化隐式重算M/D/K或速度帽。"""
    params = HFParameters(np.asarray(HF_WRENCH_SCALE),
                          displacement=np.asarray(HF_DISPLACEMENT_M_RAD),
                          input_sign=HF_INPUT_SIGN, dt=CONTROL_DT)
    stiffness = HF_K0 if HF_NONLINEAR_STIFFNESS_ENABLED else HF_LINEAR_K
    nonlinear = HF_KE if HF_NONLINEAR_STIFFNESS_ENABLED else np.zeros(6)
    for name, value in (("M", HF_M), ("D", HF_D), ("k0", stiffness), ("ke", nonlinear),
                        ("velocity", HF_VELOCITY_M_S_RAD_S)):
        setattr(params, name, np.asarray(value, dtype=float).copy())
    if any(np.asarray(getattr(params, name)).shape != (6,) or
           not np.all(np.isfinite(getattr(params, name))) or
           np.any(getattr(params, name) <= 0)
           for name in ("M", "D", "k0", "velocity", "displacement", "wrench_scale")):
        raise ValueError("六轴导纳参数必须为有限正数")
    if params.ke.shape != (6,) or not np.isfinite(params.ke).all() or np.any(params.ke < 0):
        raise ValueError("六轴非线性恢复系数必须为有限非负数")
    return params


def _r1_settings():
    """顶部R1变量转为不可变的逐运行配置，避免修改历史实验模块全局值。"""
    settings = R1Settings(enabled=R1_ENABLED, c2_checks_enabled=R1_C2_CHECKS_ENABLED,
        qualify_samples=R1_QUALIFY_SAMPLES, ramp_duration_s=R1_RAMP_DURATION_S,
        recovery_duration_s=R1_RECOVERY_DURATION_S, contact_min_force_n=R1_CONTACT_MIN_FORCE_N,
        contact_max_wrench=R1_CONTACT_MAX_WRENCH, qualified_phases=R1_QUALIFIED_PHASES,
        observer_phase_tolerance_s=R1_OBSERVER_PHASE_TOLERANCE_S,
        c2_relative_tolerance=R1_C2_RELATIVE_TOLERANCE,
        recovery_clock_tolerance_s=R1_RECOVERY_CLOCK_TOLERANCE_S)
    settings.validate(CONTROL_DT)
    if not set(settings.qualified_phases).issubset(PHASE_NAMES):
        raise ValueError("R1允许阶段包含未知任务阶段")
    return settings


def _validate_r1_mode(use_fast):
    return _r1_settings()


def _ref1_settings():
    return RelativeReferenceSettings(natural_hz=REF1_NATURAL_HZ,
        position_gain_multiplier=REF1_POSITION_GAIN_MULTIPLIER,
        velocity_gain_multiplier=REF1_VELOCITY_GAIN_MULTIPLIER,
        dt=CONTROL_DT, communication_ticks=COMM_PERIOD_TICKS)


def _validate_disturbance(scenario=None):
    scenario = EXPERIMENT_SCENARIO if scenario is None else scenario
    scenario_config = _scenario_settings(scenario)
    if DISTURBANCE_MODE not in ("white_noise", "sine", "burst", "none"):
        raise ValueError("DISTURBANCE_MODE必须为white_noise/sine/burst/none")
    start, end = scenario_config["disturbance_start_s"], scenario_config["disturbance_end_s"]
    if not (np.isfinite([start, end]).all() and 0 <= start < end <= scenario_config["duration_s"]):
        raise ValueError("扰动时间窗口必须位于所选任务时间轴内")
    if DISTURBANCE_MODE == "sine":
        amplitude = np.asarray(DISTURBANCE_AMPLITUDE)
        if (amplitude.shape != (6,) or not np.isfinite(amplitude).all() or np.any(amplitude < 0) or
                not np.isfinite(DISTURBANCE_FREQUENCY_HZ) or DISTURBANCE_FREQUENCY_HZ <= 0):
            raise ValueError("正弦扰动幅值/频率无效")


def _configure(scenario=None):
    """仅在本进程同步顶部参数；不改任何生产源文件或历史实验。"""
    scenario = EXPERIMENT_SCENARIO if scenario is None else scenario
    scenario_config = _scenario_settings(scenario)
    if PRIMARY_VIRTUAL_REFERENCE_KAPPA != 2.0 or R1_ENABLED or R1_C2_CHECKS_ENABLED:
        raise ValueError("正式入口固定 kappa=2 s^-1、R1=OFF、C2=OFF")
    if (scenario_config["duration_s"] not in (25.0, FULL_TASK_DURATION_S) or
            CONTROL_DT != .001 or ACTIVE_START_TICK != 8500 or
            LF_ENABLED or not LOCAL_ADMITTANCE_ENABLED or LOCAL_HIGHPASS_ENABLED or
            ADMITTANCE_INPUT_MODE != "FULL"):
        raise ValueError("本demo固定为25/36秒、1ms、无协同LF的全频带导纳研究基线")
    if REF1_ENABLED or HF_NONLINEAR_STIFFNESS_ENABLED or ADMITTANCE_FORCE_FEEDBACK_GAIN_MULTIPLIER != 1.:
        raise ValueError("B0固定线性功率对偶导纳、g_F=1、无REF1")
    if HF_RHO != RHO:
        raise ValueError("非线性恢复阈值rho必须与冻结实现一致")
    _r1_settings()
    _ref1_settings()
    _validate_disturbance(scenario)
    if not np.isfinite(ADMITTANCE_FORCE_FEEDBACK_GAIN_MULTIPLIER) or ADMITTANCE_FORCE_FEEDBACK_GAIN_MULTIPLIER <= 0:
        raise ValueError("导纳力反馈倍率必须为有限正数")
    if (not np.isclose(sum(PHASE_DURATIONS_S), FULL_TASK_DURATION_S) or
            not np.isclose(sum(PHASE_DURATIONS_S[:3]), PREGRASP_DURATION_S)):
        raise ValueError("任务阶段时长不匹配")
    if CONTROL_DT * LOCAL_CONTROL_RATE_HZ != 1 or COMM_PERIOD_TICKS * CONTROL_DT * COMM_RATE_HZ != 1:
        raise ValueError("控制/通信时钟不匹配")
    for name in ("NTSMC_ALPHA", "NTSMC_EPSILON", "NTSMC_ERROR_SCALE", "NTSMC_LAMBDA_1",
                 "NTSMC_LAMBDA_2", "NTSMC_KR", "NTSMC_KS", "NTSMC_PHI",
                 "SELF_REACH_CUTOFF_HZ", "SELF_JACOBIAN_DAMPING", "NOMINAL_PAYLOAD_INERTIA_KG_M2"):
        setattr(frozen, name, globals()[name])
    for name, value in zip(("KP_X", "KP_Y", "KP_Z", "KP_RX", "KP_RY", "KP_RZ",
                            "KD_X", "KD_Y", "KD_Z", "KD_RX", "KD_RY", "KD_RZ"),
                           (*PRIMARY_KP, *PRIMARY_KD)):
        setattr(frozen, name, value)
    # The frozen generator always builds the canonical 36 s schedule; the
    # selected scenario is truncated after generation by _build_schedule.
    for name, value in dict(CONTROL_DT=CONTROL_DT, SIM_DURATION=FULL_TASK_DURATION_S,
            ACTIVE_START_INDEX=ACTIVE_START_TICK, TAKEOVER_INDEX=ACTIVE_START_TICK,
            RANDOM_SEED=RANDOM_SEED, PHASE_NAMES=PHASE_NAMES, PHASE_DURATIONS_S=PHASE_DURATIONS_S,
            COMM_RATE_HZ=COMM_RATE_HZ, COMM_DT=1 / COMM_RATE_HZ, COMM_PERIOD_TICKS=COMM_PERIOD_TICKS,
            COMM_SMOOTH_TICKS=COMM_SMOOTH_TICKS, COMM_SMOOTH_TIME=CONTROL_DT * COMM_SMOOTH_TICKS,
            CIRCLE_RADIUS_M=CIRCLE_RADIUS_M, CIRCLE_PERIOD_S=CIRCLE_PERIOD_S, LIFT_HEIGHT_M=LIFT_HEIGHT_M,
            DISTURBANCE_FREQUENCY_HZ=DISTURBANCE_FREQUENCY_HZ,
            DISTURBANCE_START_TIME_S=scenario_config["disturbance_start_s"],
            DISTURBANCE_END_TIME_S=scenario_config["disturbance_end_s"],
            DISTURBANCE_DURATION_S=scenario_config["disturbance_end_s"] - scenario_config["disturbance_start_s"],
            DISTURBANCE_AMPLITUDE=DISTURBANCE_AMPLITUDE, MOUNT_STIFFNESS_N_M=MOUNT_STIFFNESS,
            PREGRASP_KP=PREGRASP_KP, PREGRASP_DAMPING_RATIO=PREGRASP_DAMPING_RATIO,
            GRIPPER_CLOSED=PREGRASP_GRIPPER_CLOSED, GRIPPER_TORQUE_KP=PREGRASP_GRIPPER_KP,
            GRIPPER_TORQUE_KD=PREGRASP_GRIPPER_KD, PREGRASP_IK_TCP_M=PREGRASP_IK_TCP_M,
            PREGRASP_DEFAULT_ARM_QPOS_DEG=PREGRASP_ARM_QPOS_DEG, PREGRASP_DEFAULT_BASE_QPOS=PREGRASP_BASE_QPOS).items():
        setattr(frozen, name, value)
    frozen._StandalonePregraspEnv.DEFAULT_ARM_QPOS = np.deg2rad(PREGRASP_ARM_QPOS_DEG)
    frozen._StandalonePregraspEnv.DEFAULT_BASE_QPOS = tuple(np.asarray(x) for x in PREGRASP_BASE_QPOS)
    if frozen.JOINT_TORQUE_LIMIT_NM != JOINT_TORQUE_LIMIT_NM:
        raise ValueError("原力矩安全规则不匹配")
    calibration = frozen._load_calibration(CALIBRATION_PATH)
    rbf = json.loads(RBF_CONFIG_PATH.read_text())
    frozen._validate_rbf_v3_configuration(rbf)
    rbf["virtual_reference_kappa"] = PRIMARY_VIRTUAL_REFERENCE_KAPPA
    well = FrozenPotential(*(np.asarray(x) for x in
        (COMMON_SOFT_WELL, COMMON_HARD_WELL, INTERNAL_SOFT_WELL, INTERNAL_HARD_WELL)))
    return _hf_parameters(), calibration, rbf, well


def _build_schedule(anchor_pose, scenario=LEGACY_SCENARIO, *, noise_seed=None, scale=None):
    """由本次anchor生成所选任务；默认旧场景以兼容历史调用方。"""
    scenario_config = _scenario_settings(scenario)
    _validate_disturbance(scenario)
    previous_duration = frozen.SIM_DURATION
    frozen.SIM_DURATION = FULL_TASK_DURATION_S
    try:
        schedule = frozen._build_task_schedule(anchor_pose, TRAJECTORY_TYPE)
    finally:
        frozen.SIM_DURATION = previous_duration
    if scenario == CIRCLE_WITH_NOISE_SCENARIO:
        schedule = {key: value[:scenario_config["stop_tick"]].copy() for key, value in schedule.items()}
    # 清空冻结生成器的正弦，随后只填一种模式，避免旧正弦/burst与新白噪声混合。
    reference = schedule["mount_reference"]
    reference.fill(0.)
    lo, hi = (round(t / CONTROL_DT) for t in
              (scenario_config["disturbance_start_s"], scenario_config["disturbance_end_s"]))
    details = {}
    if DISTURBANCE_MODE == "white_noise":
        details = filtered_white_noise(seed=WHITE_NOISE_SEED if noise_seed is None else noise_seed, dt=CONTROL_DT, count=hi-lo,
            std_m_rad=WHITE_NOISE_STD_M_RAD if scale is None else ORIGINAL_STD, cutoff_hz=WHITE_NOISE_CUTOFF_HZ,
            ramp_s=WHITE_NOISE_RAMP_S, clip_sigma=WHITE_NOISE_CLIP_SIGMA)
        if scale is not None:
            # Preserve the validated filter, clip and envelope rounding order.
            ratio = scale * BASE_STD / ORIGINAL_STD
            for key in ("injected", "filtered", "raw_input", "stationary_target_std_m_rad",
                        "applied_plateau_std_m_rad", "applied_peak_m_rad", "raw_input_std_m_rad",
                        "initial_filter_state", "filtered_realized_std_m_rad"):
                if key in details:
                    details[key] = details[key] * ratio
        reference[lo:hi] = details["injected"]
    elif DISTURBANCE_MODE == "sine":
        elapsed = np.arange(hi-lo) * CONTROL_DT
        reference[lo:hi] = (np.sin(2*np.pi*DISTURBANCE_FREQUENCY_HZ*elapsed)[:, None, None]
                            * np.asarray(DISTURBANCE_AMPLITUDE)[None, None, :])
    elif DISTURBANCE_MODE == "burst":
        burst = noise_burst(seed=BURST_SEED, fc=BURST_CUTOFF_HZ, fs=LOCAL_CONTROL_RATE_HZ,
                            sigma=BURST_SIGMA_M, count=BURST_TOTAL_SAMPLES,
                            burst_steps=BURST_ACTIVE_SAMPLES, ramp_steps=BURST_RAMP_SAMPLES)
        start = round(BURST_START_S / CONTROL_DT)
        if start < lo or start + BURST_TOTAL_SAMPLES > hi:
            raise ValueError("burst必须完整位于disturbance窗口内")
        reference[start:start + BURST_TOTAL_SAMPLES, :, 0] = burst["injected"][:, None]
        details["burst_record"] = burst
    details.update(mode=DISTURBANCE_MODE, start_index=lo, end_index_exclusive=hi,
                   injected=reference[lo:hi].copy())
    return schedule, details


def _disturbance_summary(details):
    injected = details["injected"]
    return dict(mode=details["mode"], start_s=details["start_index"] * CONTROL_DT,
        end_s=details["end_index_exclusive"] * CONTROL_DT,
        axis_order=["x", "y", "z", "Rx", "Ry", "Rz"], translation_units="m", rotation_units="rad",
        applied_std_m_rad=np.std(injected, axis=0), applied_peak_m_rad=np.max(abs(injected), axis=0),
        **{key: details[key] for key in ("stationary_target_std_m_rad", "applied_plateau_std_m_rad",
           "cutoff_Hz", "filter_order", "seed", "ramp_s", "clip_sigma", "clipped_fraction") if key in details})


def _attach_fullband(runtime, params, well, *, fast_mode=None,
                     relative_reference_settings=None, force_feedback_gain_multiplier=1.):
    """主demo与B0使用同一A4控制器和执行接口。"""
    if relative_reference_settings is not None or force_feedback_gain_multiplier != 1.:
        raise ValueError("B0固定无REF1、g_F=1")
    return FastFullBandAdmittanceController.attach_a4(runtime, params, group="B0")


class ChunkWriter:
    """仅缓存/读取本次生成的分块；控制循环不从文件读取状态。"""
    def __init__(self, output, postprocess=None):
        self.output, self.rows, self.parts, self.count = output, [], [], 0
        self.postprocess = postprocess

    def append(self, row):
        self.rows.append(row)
        self.count += 1
        if len(self.rows) >= CHUNK_SIZE:
            self.flush()

    def flush(self):
        if not self.rows:
            return
        path = self.output / "chunks" / f"rows_{self.count - len(self.rows):05d}_{self.count:05d}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **_pack(self.rows))
        self.parts.append(path)
        self.rows = []

    def combine(self):
        self.flush()
        if not self.parts:
            return {}
        chunks = []
        for path in self.parts:
            with np.load(path, allow_pickle=False) as archive:
                chunks.append({key: archive[key] for key in archive.files})
        result = {key: np.concatenate([part[key] for part in chunks]) for key in chunks[0]}
        if self.postprocess is not None:
            result = self.postprocess(result)
        if SAVE_TIMESERIES:
            np.savez_compressed(self.output / "closed_loop_timeseries.npz", **result)
        return result


@contextmanager
def _live_only_guard(output):
    """禁止运行中mj_setState及历史时序读取；入口快照只经专用加载器恢复一次。"""
    original_load, original_state = np.load, mujoco.mj_setState
    own_chunks = (output / "chunks").resolve()
    def no_restore(*args, **kwargs):
        raise RuntimeError("运行中禁止mj_setState；阶段初态仅在入口通过专用加载器恢复")
    def own_data_only(path, *args, **kwargs):
        if not isinstance(path, (str, Path)) or not Path(path).resolve().is_relative_to(own_chunks):
            raise RuntimeError(f"本demo禁止读取历史时序：{path}")
        return original_load(path, *args, **kwargs)
    np.load, mujoco.mj_setState = own_data_only, no_restore
    try:
        yield
    finally:
        np.load, mujoco.mj_setState = original_load, original_state


def _sample(runtime, well):
    # 两种模式均使用当前运行的fresh记录与正式Physical Internal分解。
    return FastPlotRecorder.step(runtime)


def _metrics(arrays):
    if not arrays:
        return {}
    w = np.tile([1, 1, 1, INTERNAL_MOMENT_WEIGHT, INTERNAL_MOMENT_WEIGHT, INTERNAL_MOMENT_WEIGHT], 2)
    fi = arrays["F_I_phys"]
    error = arrays["object_error"]
    return dict(samples=len(arrays["time"]),
        full_12D_Internal_integral=float(.5 * CONTROL_DT * np.sum((fi * w) ** 2)),
        force_integral=float(.5 * CONTROL_DT * np.sum(fi[:, [0, 1, 2, 6, 7, 8]] ** 2)),
        weighted_moment_integral=float(.5 * CONTROL_DT * np.sum((fi[:, [3, 4, 5, 9, 10, 11]] * INTERNAL_MOMENT_WEIGHT) ** 2)),
        payload_position_peak_m=float(np.linalg.norm(error[:, :3], axis=1).max()),
        payload_orientation_peak_rad=float(np.linalg.norm(error[:, 3:], axis=1).max()),
        Common_integral=float(CONTROL_DT * arrays["V_C"].sum()),
        torque_rate_RMS_Nm_s=float(np.sqrt(np.mean(arrays["applied_rate"] ** 2))),
        max_virtual_displacement_fraction=float(np.max(abs(arrays["hf_x"]) / np.asarray(HF_DISPLACEMENT_M_RAD))),
        note="原完整12D加权成本；不是SI能量/焦耳。仅固定1ms离散仿真。")


def _close_environment_and_join_viewer(env, viewer_threads):
    """close只发退出请求；等待本次创建的GUI线程完成GL资源销毁再返回。

    MuJoCo 3.11 launch_passive的渲染线程是daemon；不join就退出Python，
    glfw的atexit terminate可能与仍在运行的render_loop/destroy并发。
    只等待环境创建时新增的线程，不触碰已有线程，也不依赖固定sleep。
    """
    started = time.perf_counter()
    env.close()
    for worker in viewer_threads:
        if worker is threading.current_thread():
            raise RuntimeError("不能在窗口线程中等待其自身退出")
        worker.join()
    return dict(tracked_threads=[t.name for t in viewer_threads],
                all_threads_stopped=all(not t.is_alive() for t in viewer_threads),
                elapsed_s=time.perf_counter()-started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--viewer", action="store_true", help="显示MuJoCo窗口")
    display.add_argument("--headless", action="store_true", help="无窗口真实闭环仿真")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--fast-mode", dest="fast_mode", action="store_true", help="快速模式：相同控制，精简审计与记录（默认）")
    modes.add_argument("--audit-mode", dest="fast_mode", action="store_false", help="相同B0控制律，使用分块记录")
    parser.set_defaults(fast_mode=FAST_MODE)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIRECTORY, help="当次数据目录的父目录")
    parser.add_argument("--fig-dir", type=Path, default=FIG_DIRECTORY, help="当次图片目录的父目录")
    parser.add_argument("--run-name", default=None, help="可选运行名称；默认时间标记，拒绝覆盖已存在的运行")
    parser.add_argument("--scenario", choices=SCENARIOS, default=EXPERIMENT_SCENARIO,
                        help="任务场景：circle_with_noise为17–25s圆轨迹与基座白噪声同时执行；legacy_36s为原36s任务")
    parser.add_argument("--start-mode", choices=("full", "circle", "disturbance", "record"), default=START_MODE,
                        help="覆盖顶部START_MODE：完整运行、单阶段或完整运行并记录初态")
    parser.add_argument("--state-dir", type=Path, default=STAGE_STATE_DIRECTORY, help="阶段初态集合的父目录")
    parser.add_argument("--state-set", default=STAGE_STATE_SET, help="latest或指定record运行名称")
    parser.add_argument("--controller", choices=("P0", "B3-C", "B0"),
                        help="25秒完整任务默认P0，旧任务及阶段回放默认B0")
    parser.add_argument("--disturbance-scale", type=float, default=None, help="P0/B3-C六维扰动倍率，默认1")
    parser.add_argument("--noise-seed", type=int, default=WHITE_NOISE_SEED)
    args = parser.parse_args()
    supported = args.scenario == CIRCLE_WITH_NOISE_SCENARIO and args.start_mode == "full"
    scheme = args.controller or ("P0" if supported else "B0")
    causal = scheme != "B0"
    scale = 1.0 if args.disturbance_scale is None else args.disturbance_scale
    if causal and not supported:
        parser.error("P0/B3-C 使用完整 circle_with_noise 任务，旧检查点缺少数字历史")
    if not causal and args.disturbance_scale is not None:
        parser.error("--disturbance-scale 用于 P0/B3-C")
    if not np.isfinite(scale) or scale < 0 or args.noise_seed < 0:
        parser.error("扰动倍率和种子必须为非负有限值")
    if causal and mujoco.__version__ != "3.11.0":
        parser.error("因果观测器需要 MuJoCo 3.11.0，见 README")
    if causal and DISTURBANCE_MODE != "white_noise":
        parser.error("P0/B3-C 使用六维白噪声，零扰动指定 --disturbance-scale 0")
    noise_std = BASE_STD * scale if causal else WHITE_NOISE_STD_M_RAD
    seed = 20261027 if causal else RANDOM_SEED
    scenario = args.scenario
    scenario_config = _scenario_settings(scenario)
    if args.start_mode not in ("full", "circle", "disturbance", "record"):
        parser.error("START_MODE必须为full/circle/disturbance/record")
    if scenario == CIRCLE_WITH_NOISE_SCENARIO and args.start_mode in ("disturbance", "record"):
        parser.error("circle_with_noise只有一个17–25s复合阶段；请使用--start-mode full或circle")
    if args.start_mode != "full" and not args.fast_mode:
        parser.error("阶段初态记录/加载需要--fast-mode")
    if not args.fast_mode and (REF1_ENABLED or ADMITTANCE_FORCE_FEEDBACK_GAIN_MULTIPLIER != 1.):
        parser.error("当前REF1/联合增益配置需要--fast-mode；原审计对照需关闭REF1并将g_F设为1")
    _validate_r1_mode(args.fast_mode)  # 在真实预抓取之前拒绝审计模式中不支持的配置。
    run_name = args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if Path(run_name).name != run_name or run_name in (".", ".."):
        parser.error("run-name必须是单个目录名称")
    output, fig_dir = args.out.resolve() / run_name, args.fig_dir.resolve() / run_name
    if output.exists() or fig_dir.exists():
        parser.error("运行目录已存在；请使用新run-name，避免覆盖之前结果")
    if output == fig_dir or output.is_relative_to(fig_dir) or fig_dir.is_relative_to(output):
        parser.error("数据与图片目录必须彼此独立")
    viewer = True if args.viewer else False if args.headless else ENABLE_LIVE_VIEWER
    stage_only = args.start_mode in ("circle", "disturbance")
    run_begin, run_end = (_phase_window(args.start_mode) if stage_only else
                          (0, scenario_config["stop_tick"]))
    control_begin = max(ACTIVE_START_TICK, run_begin)
    description = (f"{args.start_mode}阶段 {run_begin * CONTROL_DT:g}–{run_end * CONTROL_DT:g}秒"
                   if stage_only else
                   ("circle+基座扰动复合任务 25秒" if scenario == CIRCLE_WITH_NOISE_SCENARIO else "完整36秒"))
    loaded_state, checkpoint_source = None, None
    if stage_only:
        try:
            loaded_state, checkpoint_source = _resolve_stage_state(args.state_dir, args.state_set, args.start_mode)
        except (ValueError, FileNotFoundError, KeyError) as exc:
            parser.error(str(exc))
    output.mkdir(parents=True)
    fig_dir.mkdir(parents=True)
    params, calibration, rbf, well = _configure(scenario)
    run_parameters = {key: value for key, value in globals().copy().items()
        if key.isupper() and key != "FAST_MODE" and isinstance(value, (str, int, float, bool, tuple, Path))}
    if causal:
        run_parameters.update(CONTROL_VARIANT=scheme, WHITE_NOISE_TRANSLATION_STD_MM=(noise_std[:3]*1000).tolist())
    if scheme == "P0":
        run_parameters.update(P0_ALPHA=ALPHA, P0_GAIN=GAIN, P0_POLE=POLE, P0_BETA=BETA)
    run_parameters.update(CONTROLLER=scheme, RANDOM_SEED=seed, WHITE_NOISE_SEED=args.noise_seed,
                          WHITE_NOISE_STD_M_RAD=noise_std, DISTURBANCE_SCALE=scale if causal else None,
                          EXPERIMENT_SCENARIO=scenario, SIM_DURATION_S=scenario_config["duration_s"],
                          TASK_DURATION_S=scenario_config["duration_s"], TASK_STOP_TICK=scenario_config["stop_tick"],
                          DISTURBANCE_START_S=scenario_config["disturbance_start_s"],
                          DISTURBANCE_END_S=scenario_config["disturbance_end_s"],
                          EVALUATION_PHASES=scenario_config["evaluation_phases"],
                          FAST_MODE=args.fast_mode, START_MODE=args.start_mode,
                          STAGE_STATE_DIRECTORY=args.state_dir.resolve(), STAGE_STATE_SET=args.state_set)
    _write_json(output / "run_parameters.json", run_parameters)
    if checkpoint_source is not None:
        current = _json_safe(run_parameters)
        ignored = {"START_MODE", "STAGE_STATE_DIRECTORY", "STAGE_STATE_SET", "ENABLE_LIVE_VIEWER", "OUTPUT_DIRECTORY", "FIG_DIRECTORY"}
        saved_parameters = checkpoint_source["saved_parameters"]
        checkpoint_source["parameter_changes"] = {key: dict(saved=saved_parameters.get(key), current=current.get(key))
            for key in sorted(saved_parameters.keys() | current.keys())
            if key not in ignored and saved_parameters.get(key) != current.get(key)}
        _write_json(output / "checkpoint_source.json", checkpoint_source)
    source_paths = [Path(__file__), XML_PATH, RBF_CONFIG_PATH, CALIBRATION_PATH,
                    ROOT / "developsuit/assets/robots/omni_chassis_assets.xml",
                    ROOT / "developsuit/assets/robots/meshes/omni_chassis/omni_chassis.obj",
                    ROOT / "developsuit/assets/robots/meshes/omni_chassis/omni_chassis_palette.png",
                    ROOT / "developsuit/controllers/local_admittance_primitives.py",
                    ROOT / "developsuit/controllers/a4_local_admittance.py",
                    ROOT / "developsuit/controllers/local_admittance_r1_reference.py",
                    ROOT / "developsuit/controllers/local_fullband_admittance_reference.py",
                    ROOT / "developsuit/runtime/local_fullband_runtime.py",
                    ROOT / "developsuit/runtime/local_fullband_plant.py",
                    ROOT / "developsuit/runtime/local_fullband_checkpoint.py",
                    ROOT / "developsuit/utils/local_fullband_task.py",
                    ROOT / "developsuit/utils/base_disturbance.py",
                    ROOT / "developsuit/controllers/local_fullband_admittance_fast.py",
                    ROOT / "developsuit/controllers/relative_admittance_reference.py",
                    ROOT / "developsuit/controllers/local_admittance_r1_settings.py",
                    ROOT / "developsuit/controllers/c2_interval_bounds.py",
                    ROOT / "developsuit/controllers/tick_dynamics_cache.py",
                    ROOT / "developsuit/controllers/fixed_shape_numerics.py",
                    ROOT / "developsuit/utils/plot_array_recorder.py",
                    ROOT / "developsuit/utils/fullband_phase_metrics.py",
                    ROOT / "developsuit/controllers/rbf_v3.py",
                    ROOT / "developsuit/utils/eef_contact_wrench_observer.py",
                    ROOT / "developsuit/p4_s3b/observer.py"]
    if causal:
        source_paths.extend(ROOT / "developsuit" / name for name in (
            "controllers/comla_p0.py", "runtime/comla_observer.py", "runtime/comla_pregrasp.py",
            "runtime/local_observer_kinematics.py", "utils/comla_wrenches.py"))
    sources = {str(path.relative_to(ROOT)): _sha(path) for path in source_paths}
    _write_json(output / "source_hashes.json", sources)
    postprocess = lambda z: finish_plot_variables(z, well)
    if args.fast_mode and FAST_PREALLOCATE_LOG:
        writer = PlotArrayRecorder(output, run_end-control_begin,
            postprocess=postprocess, save_timeseries=SAVE_TIMESERIES)
    else:
        writer = ChunkWriter(output, postprocess)
    pre_rows, arrays, schedule = [], {}, None
    disturbance_summary = {}
    environment = {"env": None, "steps": 0, "global_index": run_begin, "viewer_threads": []}
    record_directory = args.state_dir.resolve() / run_name if args.start_mode == "record" else None
    record_manifest = dict(completed=False, run_name=run_name, mujoco_version=mujoco.__version__,
                           parameters=_json_safe(run_parameters), states={})
    if record_directory is not None:
        record_directory.mkdir(parents=True, exist_ok=False)
    runtime = None
    completed, error, plot_error, control_ms = False, None, None, []
    phase_evaluation, phase_evaluation_text, evaluation_error = {}, "", None
    original_init, original_pre_step = frozen._StandalonePregraspEnv.__init__, frozen._StandalonePregraspEnv.step
    original_mj_step = mujoco.mj_step
    started = time.perf_counter()
    pre_wall_s = closed_loop_wall_s = None

    def initialize(env, *call_args, **call_kwargs):
        # 此构造器唯一会创建Python工作线程的路径是passive viewer。
        # 捕获线程对象，不依赖MuJoCo私有字段、线程名或is_running的退出请求标志。
        before = set(threading.enumerate())
        try:
            original_init(env, *call_args, **call_kwargs)
        finally:
            environment["viewer_threads"].extend(t for t in threading.enumerate() if t not in before)
        environment["env"] = env  # 第一物理步之前绑定唯一plant

    def advance(model, data, *call_args, **call_kwargs):
        env = environment["env"]
        if env is None or data is not env.data:
            raise RuntimeError("禁止第二plant或预测/回放积分")
        if call_kwargs.get("nstep", 1) != 1 or call_args and call_args[0] != 1:
            raise RuntimeError("每次只能推进一个1ms物理步")
        if environment["global_index"] >= run_end:
            raise RuntimeError("当前运行区间的物理积分预算超出")
        original_mj_step(model, data, *call_args, **call_kwargs)
        environment["steps"] += 1
        environment["global_index"] += 1

    def record_pre_step(env, target):
        index = environment["global_index"]
        joint = env._id(mujoco.mjtObj.mjOBJ_JOINT, frozen.OBJECT_FREEJOINT)
        address = int(env.model.jnt_qposadr[joint])
        row = dict(time=float(env.data.time), global_index=index,
                   qpos=env.data.qpos.copy(), qvel_full=env.data.qvel.copy(),
                   object_pose=env.data.qpos[address:address + 7].copy())
        (comla_pregrasp.step if causal else original_pre_step)(env, target)
        row["tau_applied"] = env.data.ctrl[np.concatenate(env.arm_actuator_ids)].copy()
        pre_rows.append(row)
        if index % 1000 == 999:
            print(f"预抓取：{environment['steps'] * CONTROL_DT:.1f}/{scenario_config['duration_s']:.1f}s", flush=True)

    try:
        with _live_only_guard(output):
            np.random.seed(seed)
            random.seed(seed)
            frozen._StandalonePregraspEnv.__init__ = initialize
            frozen._StandalonePregraspEnv.step = record_pre_step
            mujoco.mj_step = advance
            if stage_only:
                env = frozen._StandalonePregraspEnv(XML_PATH, enable_viewer=False, mismatch=None)
                anchor_pose = loaded_state["anchor_pose"]
                previous_tau = loaded_state["common_history"]["previous"]
                _write_json(output / "pregrasp_audit.json", dict(skipped=True,
                    reason="恢复已记录的阶段初态，本次不执行预抓取", source=checkpoint_source["path"]))
            else:
                _, initial, pre_audit, env = frozen._run_precontroller_from_zero(
                    XML_PATH, enable_viewer=viewer, mismatch=frozen.plant_mismatch_spec(
                        enabled=False, branch="R3", seed=frozen.PLANT_MISMATCH_SEED),
                    measurement_adapter_type=CausalAdapter if causal else GraspRotationMeasurementAdapter,
                    grasp_targets=comla_pregrasp.targets() if causal else None,
                    task_anchor=comla_pregrasp.TASK_ANCHOR if causal else None)
                _write_json(output / "pregrasp_audit.json", pre_audit)
                pre_wall_s = time.perf_counter() - started
                if environment["steps"] != ACTIVE_START_TICK:
                    raise RuntimeError("预抓取不是从零实际积分8500步")
                anchor_pose, previous_tau = initial["anchor_pose"], initial["previous_tau"]
            schedule, disturbance = _build_schedule(anchor_pose, scenario=scenario, noise_seed=args.noise_seed,
                                                    scale=scale if causal else None)
            np.savez_compressed(output / "generated_task_schedule.npz", **schedule)
            np.savez_compressed(output / "generated_base_disturbance.npz", **{
                key: value for key, value in disturbance.items() if not isinstance(value, dict)})
            disturbance_summary = _disturbance_summary(disturbance)
            _write_json(output / "base_disturbance_summary.json", disturbance_summary)
            if "burst_record" in disturbance:
                np.savez_compressed(output / "generated_physical_burst.npz", **{
                    key: value for key, value in disturbance["burst_record"].items() if not isinstance(value, dict)})
            runtime = ExperimentRuntime(frozen._setup(XML_PATH, existing_env=env), schedule,
                calibration, rbf, previous_tau)
            if causal:
                FastFullBandAdmittanceController.attach_a4(runtime, params, group="B3")
                runtime.causal_observer = LocalObserver(runtime)
                if scheme == "P0":
                    runtime.p0_feedback = P0Feedback(calibration["grasps"])
            else:
                _attach_fullband(runtime, params, well, fast_mode=args.fast_mode)
            if stage_only:
                stage_checkpoint.restore(runtime, loaded_state, smoothing_ticks=COMM_SMOOTH_TICKS)
                if viewer:
                    _restored_viewer(env, environment)
            print(f"启动模式：{args.start_mode}；本次执行{description}", flush=True)
            print(f"disturbance扰动模式：{DISTURBANCE_MODE}（仅一种模式）", flush=True)
            if DISTURBANCE_MODE == "white_noise":
                print(f"六维低通白噪声：σ={noise_std} m/rad，截止{WHITE_NOISE_CUTOFF_HZ:g}Hz；两底座独立采样", flush=True)
            print(f"控制执行模式：{'快速模式' if args.fast_mode else '本地审计模式'}", flush=True)
            print(f"{scheme}/G2-G5：Primary {COMM_RATE_HZ:g}Hz协调 + 每臂A4 {LOCAL_CONTROL_RATE_HZ:g}Hz；"
                  f"g_F=1，K_P={LOCAL_EEF_KP[0]:.7g}，K_D={LOCAL_EEF_KD[0]:.7g}", flush=True)
            print(f"线性功率对偶导纳；虚拟参考界={REFERENCE_CONSTRAINT_POLICY}；当前状态运动学快照", flush=True)
            closed_start = time.perf_counter()
            recording_epochs = {_phase_window(name)[0]: name for name in ("circle", "disturbance")}
            for index in range(control_begin, run_end):
                if index != environment["global_index"]:
                    raise RuntimeError("全局tick与真实plant步数不一致")
                if record_directory is not None and index in recording_epochs:
                    phase = recording_epochs[index]
                    state = stage_checkpoint.capture(runtime, phase=phase, anchor_pose=anchor_pose,
                        parameters=_json_safe(run_parameters), provenance=dict(run_name=run_name,
                            result_directory=str(output), source_hashes=sources))
                    path = record_directory / f"{phase}.pkl.gz"
                    digest = stage_checkpoint.save(path, state)
                    record_manifest["states"][phase] = dict(file=path.name, sha256=digest,
                        global_index=index, simulation_time_s=float(runtime.data.time))
                    _write_json(record_directory / "manifest.json", record_manifest)
                    print(f"已记录{phase}阶段开始状态：{path}", flush=True)
                tick_start = time.perf_counter()
                row = _sample(runtime, well)
                if causal:
                    row.update(weld_measurement(runtime.model, runtime.data, runtime.setup["equality_ids"]))
                control_ms.append(1000 * (time.perf_counter() - tick_start))
                writer.append(row)
                if runtime.offset + ACTIVE_START_TICK != environment["global_index"]:
                    raise RuntimeError("本地控制器与物理时钟不一致")
                if environment["global_index"] % 1000 == 0:
                    print(f"实时闭环：{environment['global_index'] * CONTROL_DT:.1f}/{run_end * CONTROL_DT:.1f}s", flush=True)
                if env.viewer is not None:
                    env.viewer.sync()
            closed_loop_wall_s = time.perf_counter() - closed_start
            arrays = writer.combine()
            completed = (environment["steps"] == run_end-run_begin and len(arrays["time"]) == run_end-control_begin
                         and len(pre_rows) == (0 if stage_only else ACTIVE_START_TICK))
            if not completed:
                raise RuntimeError("当前运行区间的任务步数不匹配")
            if record_directory is not None:
                if set(record_manifest["states"]) != {"circle", "disturbance"}:
                    raise RuntimeError("未记录完整的两个阶段开始状态")
                record_manifest["completed"] = True
                _write_json(record_directory / "manifest.json", record_manifest)
                latest = args.state_dir.resolve() / "LATEST.json"
                temporary = latest.with_suffix(".tmp")
                _write_json(temporary, dict(state_set=run_name, manifest=str(record_directory / "manifest.json")))
                temporary.replace(latest)
    except BaseException as exc:
        error = repr(exc)
        _write_json(output / "failure.json", dict(error=error, traceback=traceback.format_exc(),
            physical_steps=environment["steps"], logged_closed_loop_steps=writer.count))
    finally:
        frozen._StandalonePregraspEnv.__init__, frozen._StandalonePregraspEnv.step = original_init, original_pre_step
        mujoco.mj_step = original_mj_step
        pre = _pack(pre_rows)
        if SAVE_TIMESERIES and pre:
            np.savez_compressed(output / "pregrasp_timeseries.npz", **pre)
        if not arrays and writer.count:
            arrays = writer.combine()
        if runtime is not None:
            _write_json(output / "R1_events.json", [dict(arm=arm, events=n.events,
                recovery_history=[], segments=[]) for arm, n in enumerate(runtime.hf_nodes)])
            np.savez_compressed(output / "terminal_state.npz", qpos=runtime.data.qpos,
                qvel=runtime.data.qvel, qacc_warmstart=runtime.data.qacc_warmstart,
                ctrl=runtime.data.ctrl, time=runtime.data.time)
        if SAVE_PLOTS:
            try:
                _plot_results(pre, arrays, schedule, fig_dir, run_name, completed,
                              run_description=description, run_interval=(run_begin, run_end))
            except Exception as exc:
                plot_error = repr(exc)
                _write_json(output / "plot_failure.json", dict(error=plot_error, traceback=traceback.format_exc()))
        try:
            # 只读取本次内存时序，物理积分结束后计算；快速/审计模式统一口径。
            phase_evaluation = calculate_phase_metrics(arrays, schedule, PHASE_NAMES, CONTROL_DT,
                phases=(args.start_mode,) if stage_only else scenario_config["evaluation_phases"],
                takeover_phase=TAKEOVER_EVALUATION_PHASE)
            phase_evaluation.update(scenario=scenario, scenario_duration_s=scenario_config["duration_s"],
                                    run_mode=args.start_mode, run_description=description,
                                    run_interval_s=[run_begin * CONTROL_DT, run_end * CONTROL_DT])
            _write_json(output / "phase_metrics.json", phase_evaluation)
            phase_evaluation_text = write_phase_metrics_markdown(phase_evaluation, fig_dir, run_name, completed)
        except Exception as exc:
            evaluation_error = repr(exc)
            _write_json(output / "phase_metrics_failure.json", dict(error=evaluation_error, traceback=traceback.format_exc()))
        unchanged = all(_sha(ROOT / path) == digest for path, digest in sources.items())
        audit = dict(demo=scheme if causal else CONTROL_VARIANT, run_name=run_name, scenario=scenario,
            scenario_duration_s=scenario_config["duration_s"],
            execution_mode="FAST" if args.fast_mode else "AUDIT",
            start_mode=args.start_mode, run_description=description,
            planned_interval_s=[run_begin * CONTROL_DT, run_end * CONTROL_DT],
            completed=completed and error is None, error=error, plot_error=plot_error,
            evaluation_error=evaluation_error, phase_metrics=phase_evaluation,
            simulation_source=("restored native stage initial state/history; current parameters and freshly generated task; live MuJoCo closed loop"
                               if stage_only else "from-zero live MuJoCo plant; generated task/burst; no trajectory replay"),
            physical_steps=environment["steps"], pregrasp_samples=len(pre_rows), closed_loop_samples=writer.count,
            simulated_end_time_s=float(environment["env"].data.time) if environment["env"] else None,
            loaded_simulation_checkpoints=int(stage_only), loaded_trajectory_logs=0,
            checkpoint_source=checkpoint_source, recorded_state_directory=record_directory,
            base_disturbance=disturbance_summary,
            physical_steps_include_history=False, global_end_index=environment["global_index"],
            controller=dict(variant=scheme if causal else CONTROL_VARIANT, ablation=scheme, LF=False,
                input=("T @ own causal wrench residual" if causal else "-J_xi.T @ own full6D Physical Contact Residual"), input_sign=HF_INPUT_SIGN,
                local_KP=LOCAL_EEF_KP, local_KD=LOCAL_EEF_KD,
                reference_constraint_policy=REFERENCE_CONSTRAINT_POLICY,
                state_clipping=False, secondary_relative=False, common_projection=False,
                governor=False, accepted_age_gate=False, kinematic_snapshot_fix=True,
                G1_mapping="world grasp point minus estimated payload COM",
                force_feedback_gain_multiplier=ADMITTANCE_FORCE_FEEDBACK_GAIN_MULTIPLIER,
                REF1_enabled=REF1_ENABLED, REF1_natural_Hz=REF1_NATURAL_HZ,
                REF1_position_gain_multiplier=REF1_POSITION_GAIN_MULTIPLIER,
                REF1_velocity_gain_multiplier=REF1_VELOCITY_GAIN_MULTIPLIER,
                stiffness_mode="nonlinear" if HF_NONLINEAR_STIFFNESS_ENABLED else "linear",
                nonlinear_stiffness_enabled=HF_NONLINEAR_STIFFNESS_ENABLED,
                linear_stiffness=HF_LINEAR_K,
                highpass=False, rho=HF_RHO, M=params.M, D=params.D, k0=params.k0, ke=params.ke,
                displacement=params.displacement, velocity=params.velocity, R1_ramp_s=R1_RAMP_DURATION_S,
                R1_enabled=R1_ENABLED, R1_C2_checks_enabled=R1_C2_CHECKS_ENABLED,
                R1_recovery_s=R1_RECOVERY_DURATION_S, local_rate_Hz=LOCAL_CONTROL_RATE_HZ,
                communication_rate_Hz=COMM_RATE_HZ, reaching_filter_Hz=SELF_REACH_CUTOFF_HZ,
                virtual_reference_kappa=PRIMARY_VIRTUAL_REFERENCE_KAPPA,
                observer="P4-S3b LocalGraspCalibratedWrenchEstimator",
                measurement_adapter="P4-S3b GraspRotationMeasurementAdapter",
                sensor_processing="arm-local packet, acceleration proxy and grasp-relative rotation proxy; no rawFT or weld truth feedback"),
            metrics=_metrics(arrays), wall_time_s=time.perf_counter() - started,
            pregrasp_wall_s=pre_wall_s, closed_loop_wall_s=closed_loop_wall_s,
            control_tick_ms_mean=float(np.mean(control_ms)) if control_ms else None,
            control_tick_ms_p50=float(np.median(control_ms)) if control_ms else None,
            control_tick_ms_p95=float(np.percentile(control_ms, 95)) if control_ms else None,
            figure_directory=fig_dir, figure_files=sorted(p.name for p in fig_dir.glob("*.png")),
            sources_unchanged=unchanged,
            scope="研究基线；不等同鲁棒性验证、连续时间证明或实物实时部署资格")
        _write_json(output / "run_audit.json", audit)
        _write_json(fig_dir / "run_source.json", dict(run_name=run_name, data_directory=output,
            generated_from_current_run=True, completed=audit["completed"],
            physical_steps=environment["steps"], closed_loop_samples=writer.count,
            timeseries_sha256=_sha(output / "closed_loop_timeseries.npz") if (output / "closed_loop_timeseries.npz").exists() else None))
        if environment["env"] is not None:
            shutdown = _close_environment_and_join_viewer(environment["env"], environment["viewer_threads"])
            _write_json(output / "viewer_shutdown.json", shutdown)
    if phase_evaluation_text:
        print(phase_evaluation_text, flush=True)
    print(json.dumps(_json_safe(dict(completed=completed, physical_steps=environment["steps"],
        result_directory=output, figure_directory=fig_dir, error=error, plot_error=plot_error,
        evaluation_error=evaluation_error)), ensure_ascii=False, indent=2), flush=True)
    if error is not None or plot_error is not None or evaluation_error is not None or not completed:
        raise RuntimeError(error or plot_error or evaluation_error or "任务未完成")


def _plot_results(pre, z, schedule, directory, run_name, completed, *, run_description=None, run_interval=None):
    """仅消费当前main传入的内存数组；没有任何历史文件读取或回放入口。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from scipy.spatial.transform import Rotation
    from scipy.signal import periodogram

    available = {font.name for font in font_manager.fontManager.ttflist}
    fonts = [name for name in (PLOT_FONT, "Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Sans CJK TC", "Noto Serif CJK JP", "WenQuanYi Zen Hei", "SimHei") if name in available]
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": fonts + ["DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 10})
    directory.mkdir(parents=True, exist_ok=True)
    status = (run_description or "完整36秒") if completed else "提前停止：仅本次已有数据"
    paths = []
    names = ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz")

    def save(fig, filename):
        for axis in fig.axes:
            axis.grid(alpha=.22)
            if axis.get_legend_handles_labels()[0]:
                axis.legend(fontsize=8, loc="best")
        fig.suptitle(f"{status} | {run_name}", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, .97))
        path = directory / filename
        fig.savefig(path, dpi=PLOT_DPI)
        plt.close(fig)
        paths.append(filename)

    # 预抓取与闭链均为本次incoming时刻；参考在焊接前未定义，不伪造跟踪误差。
    full_time, full_pose = [], []
    if pre:
        full_time.append(pre["time"])
        full_pose.append(pre["object_pose"])
    if z:
        full_time.append(z["time"])
        full_pose.append(z["object_pose"])
    if not full_time:
        _write_json(directory / "plot_manifest.json", dict(run_name=run_name,
            source="current run arrays", images=[], reason="在首个样本前停止"))
        return
    full_time, full_pose = np.concatenate(full_time), np.concatenate(full_pose)
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    for j, axis in enumerate(axes):
        axis.plot(full_time, full_pose[:, j], label="实际载荷位置（本次仿真）")
        if z:
            axis.plot(z["time"], z["desired_pose"][:, j], "--", label="期望位置（抓持后）")
        if pre:
            axis.axvline(PREGRASP_DURATION_S, color="gray", ls=":", label="grasp weld / 接管")
        axis.set(ylabel=f"{('X', 'Y', 'Z')[j]} / m")
    axes[-1].set(xlabel="仿真时间 / s")
    save(fig, "01_payload_position.png")
    if not z:
        _write_json(directory / "plot_manifest.json", dict(run_name=run_name,
            source="current run arrays", images=paths, pregrasp_samples=len(pre.get("time", [])), closed_loop_samples=0))
        return

    t, error = z["time"], z["object_error"]
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), sharex=True)
    for j in range(3):
        axes[j, 0].plot(t, error[:, j] * 1000, label="原定义位置误差")
        axes[j, 1].plot(t, np.rad2deg(error[:, j + 3]), label="原定义姿态误差")
        axes[j, 0].set(ylabel=f"{('X', 'Y', 'Z')[j]}误差 / mm")
        axes[j, 1].set(ylabel=f"{('Rx', 'Ry', 'Rz')[j]}误差 / °")
    for axis in axes[-1]:
        axis.set(xlabel="仿真时间 / s")
    save(fig, "02_payload_position_orientation_error.png")

    fig = plt.figure(figsize=(14, 6))
    axis = fig.add_subplot(121, projection="3d")
    axis.plot(z["object_pose"][:, 0], z["object_pose"][:, 1], z["object_pose"][:, 2], label="实际轨迹")
    axis.plot(z["desired_pose"][:, 0], z["desired_pose"][:, 1], z["desired_pose"][:, 2], "--", label="期望轨迹")
    axis.set(xlabel="X / m", ylabel="Y / m", zlabel="Z / m", title="载荷三维轨迹（抓持后）")
    axis = fig.add_subplot(122)
    axis.plot(z["object_pose"][:, 1], z["object_pose"][:, 2], label="实际YZ轨迹")
    axis.plot(z["desired_pose"][:, 1], z["desired_pose"][:, 2], "--", label="期望YZ轨迹")
    axis.set(xlabel="Y / m", ylabel="Z / m", title="圆轨迹与抬升"); axis.set_aspect("equal", adjustable="box")
    save(fig, "03_payload_trajectory.png")

    # 接触wrench由正式Physical Observer计算，在相同EEF作用点旋转到世界轴。
    rotations = Rotation.from_quat(z["object_pose"][:, [4, 5, 6, 3]]).as_matrix()
    contact = np.einsum("nij,nakj->naki", rotations, z["F_contact"].reshape(-1, 2, 2, 3)).reshape(-1, 2, 6)
    internal = z["F_I_phys"].reshape(-1, 2, 6)  # 正式物体坐标轴、两侧实际EEF作用点
    preload = np.einsum("nij,nj->ni", z["P_I"], z["desired_preload_body"].reshape(-1, 12)).reshape(-1, 2, 6)

    def twelve_axes(values, filename, title, labels, scale=None, bounds=None, other=None, other_label=None):
        fig, axes = plt.subplots(6, 2, figsize=(16, 16), sharex=True)
        scale = np.ones(6) if scale is None else np.asarray(scale)
        for j in range(6):
            for arm in range(2):
                axis = axes[j, arm]
                axis.plot(t, values[:, arm, j] * scale[j], label=labels[j])
                if other is not None:
                    axis.plot(t, other[:, arm, j] * scale[j], "--", label=other_label)
                if bounds is not None:
                    axis.axhline(bounds[j] * scale[j], color="tab:red", ls=":", label="原虚拟边界")
                    axis.axhline(-bounds[j] * scale[j], color="tab:red", ls=":")
                axis.set(ylabel=labels[j], title=f"机械臂{arm + 1}：{title}")
        for axis in axes[-1]:
            axis.set(xlabel="仿真时间 / s")
        save(fig, filename)

    wrench_labels = [f"{name} / {'N' if j < 3 else 'N·m'}" for j, name in enumerate(names)]
    twelve_axes(contact, "04_eef_physical_contact_wrench.png", "实际EEF接触wrench（世界轴）", wrench_labels)
    twelve_axes(internal, "05_physical_internal_wrench.png", "完整Physical Internal（物体轴）",
                wrench_labels, other=preload, other_label="必要预载的Internal投影（非零目标）")

    weight = np.tile([1, 1, 1, INTERNAL_MOMENT_WEIGHT, INTERNAL_MOMENT_WEIGHT, INTERNAL_MOMENT_WEIGHT], 2)
    f_cost = .5 * np.sum(z["F_I_phys"][:, [0, 1, 2, 6, 7, 8]] ** 2, axis=1)
    m_cost = .5 * np.sum((z["F_I_phys"][:, [3, 4, 5, 9, 10, 11]] * INTERNAL_MOMENT_WEIGHT) ** 2, axis=1)
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    axes[0].plot(t, f_cost + m_cost, label="完整12D瞬时加权成本")
    axes[1].plot(t, np.cumsum(f_cost + m_cost) * CONTROL_DT, label="累计完整JI（不是焦耳）")
    axes[2].plot(t, np.cumsum(f_cost) * CONTROL_DT, label="Force积分")
    axes[2].plot(t, np.cumsum(m_cost) * CONTROL_DT, label="加权Moment积分")
    for axis in axes: axis.set(xlabel="仿真时间 / s", ylabel="冻结评价成本")
    save(fig, "06_internal_integral_force_moment.png")

    twelve_axes(z["hf_x"], "07_compliance_displacement.png", "本地柔顺虚拟位移",
        [f"{name} / {'μm' if j < 3 else 'mrad'}" for j, name in enumerate(("x", "y", "z", "Rx", "Ry", "Rz"))],
        scale=[1e6] * 3 + [1e3] * 3, bounds=HF_DISPLACEMENT_M_RAD)
    twelve_axes(z["hf_v"], "08_compliance_velocity.png", "本地柔顺虚拟速度",
        [f"{name} / {'mm/s' if j < 3 else 'mrad/s'}" for j, name in enumerate(("vx", "vy", "vz", "ωx", "ωy", "ωz"))],
        scale=[1e3] * 6, bounds=HF_VELOCITY_M_S_RAD_S)
    twelve_axes(z["hf_acceleration"], "09_compliance_acceleration.png", "本地柔顺虚拟加速度（无独立固定加速度帽）",
        [f"{name} / {'m/s²' if j < 3 else 'rad/s²'}" for j, name in enumerate(("ax", "ay", "az", "αx", "αy", "αz"))])
    twelve_axes(z["hf_residual"], "10_residual_and_fullband_drive.png", "本臂完整接触残差与实际驱动",
                wrench_labels, other=z["hf_force"], other_label="实际驱动 -J_xi^T residual")

    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    for arm in range(2):
        axes[0].step(t, z["lifecycle_state"][:, arm], where="post", label=f"机械臂{arm + 1} 本地A4")
        axes[1].plot(t, z["lifecycle_gamma"][:, arm], label=f"机械臂{arm + 1}接管系数")
    axes[0].set(yticks=range(5), yticklabels=["未启用", "资格确认", "渐进接管", "ACTIVE", "恢复"], ylabel="A4状态（ACTIVE）")
    axes[1].set(ylabel="A4输入倍率（1）")
    axes[2].plot(t, np.linalg.norm(z["e_internal"], axis=1), label="原必要预载坐标偏差范数（混合标度）")
    axes[2].set(ylabel="原预载偏差指标")
    axes[3].plot(t, np.linalg.norm(error[:, :3], axis=1) / TASK_TRANSLATION_TOLERANCE_M, label="位置范数/3mm")
    axes[3].plot(t, np.linalg.norm(error[:, 3:], axis=1) / TASK_ROTATION_TOLERANCE_RAD, label="姿态范数/2°")
    axes[3].plot(t, z["h_C_ratio"], label="原Common硬势阱占用")
    axes[3].axhline(1, color="tab:red", ls=":", label="原评价边界；非新增hard stop")
    axes[3].set(xlabel="仿真时间 / s", ylabel="任务/势阱占用")
    save(fig, "11_R1_preload_and_Common.png")

    fig, axes = plt.subplots(2, 2, figsize=(16, 9), sharex=True)
    for arm in range(2):
        for j in range(6):
            axes[0, arm].plot(t, z["tau_applied"][:, arm * 6 + j], label=f"关节{j + 1}")
            axes[1, arm].plot(t, z["applied_rate"][:, arm * 6 + j], label=f"关节{j + 1}")
        axes[0, arm].set(title=f"机械臂{arm + 1}实际执行力矩", ylabel="N·m")
        axes[1, arm].set(title=f"机械臂{arm + 1}实际力矩变化率", xlabel="仿真时间 / s", ylabel="N·m/s")
    save(fig, "12_applied_torque_and_rate.png")

    actual, reference = z["actual_eef_pose_fresh"], z["hf_applied_reference_pose"]
    fig, axes = plt.subplots(3, 2, figsize=(16, 10), sharex=True)
    for j in range(3):
        for arm in range(2):
            axes[j, arm].plot(t, actual[:, arm, j], label="本次真实EEF位置")
            axes[j, arm].plot(t, reference[:, arm, j], "--", label="A4本地EEF参考")
            axes[j, arm].set(title=f"机械臂{arm + 1}", ylabel=f"{('X', 'Y', 'Z')[j]} / m")
    for axis in axes[-1]: axis.set(xlabel="仿真时间 / s")
    save(fig, "13_actual_EEF_reference_motion.png")

    fig, axes = plt.subplots(2, 2, figsize=(15, 8), sharex=True)
    for arm in range(2):
        delta_r = (Rotation.from_quat(actual[:, arm, [4, 5, 6, 3]]) *
                   Rotation.from_quat(reference[:, arm, [4, 5, 6, 3]]).inv()).as_rotvec()
        axes[0, arm].plot(t, np.linalg.norm(actual[:, arm, :3] - reference[:, arm, :3], axis=1) * 1e3,
                          label="真实EEF与最终参考的平移差")
        axes[1, arm].plot(t, np.rad2deg(np.linalg.norm(delta_r, axis=1)), label="真实EEF与最终参考的姿态差")
        axes[0, arm].set(title=f"机械臂{arm + 1}", ylabel="mm")
        axes[1, arm].set(ylabel="°", xlabel="仿真时间 / s")
    save(fig, "14_EEF_tracking_error.png")

    if schedule is not None:
        interval = run_interval or (0, len(schedule["time"]))
        selection = slice(*interval)
        fig, axes = plt.subplots(6, 1, figsize=(14, 13), sharex=True)
        for j, axis in enumerate(axes):
            for arm in range(2):
                axis.plot(schedule["time"][selection], schedule["mount_reference"][selection, arm, j], label=f"基座{arm + 1}参考")
            axis.set(ylabel=f"{('x', 'y', 'z', 'Rx', 'Ry', 'Rz')[j]} / {'m' if j < 3 else 'rad'}")
        axes[-1].set(xlabel="仿真时间 / s")
        save(fig, "15_generated_mount_disturbance.png")

    if len(t) >= 1000:
        frequency, psd = periodogram(z["F_I_world"], fs=LOCAL_CONTROL_RATE_HZ, window="hann",
                                    detrend="constant", scaling="density", axis=0)
        fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
        axes[0].loglog(frequency[1:], np.sum(psd[:, [0, 1, 2, 6, 7, 8]], axis=1)[1:], label="Internal Force功率谱")
        axes[1].loglog(frequency[1:], np.sum(psd[:, [3, 4, 5, 9, 10, 11]], axis=1)[1:], label="Internal Moment功率谱")
        axes[0].set(ylabel="N²/Hz", title="本次抓持区间：周期Hann、去均值单边PSD；非噪声鲁棒性证明")
        axes[1].set(xlabel="频率 / Hz", ylabel="(N·m)²/Hz")
        save(fig, "16_physical_Internal_spectrum.png")

    _write_json(directory / "plot_manifest.json", dict(run_name=run_name, source="current run arrays only",
        generated_from_current_run=True, completed=completed, pregrasp_samples=len(pre.get("time", [])),
        closed_loop_samples=len(t), images=paths, valid_contact_interval_s=[float(t[0]), float(t[-1])],
        note="抓持前无定义的接触/内力不填零；原必要预载单独显示；未从历史数据生成任何曲线。"))


if __name__ == "__main__":
    main()
