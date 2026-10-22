#!/usr/bin/env python3
"""Primary + 每臂全频带六维导纳 + R1：从零真实仿真36秒，结束后绘制当次结果。

运行：python demo/demo_local_fullband_admittance_full_demo.py --headless
显示：python demo/demo_local_fullband_admittance_full_demo.py --viewer
默认使用快速模式；--audit-mode 保留本地导纳/R1候选与恢复审计，独立于历史实验。
本文件不加载历史轨迹或仿真快照；每次运行使用独立的结果/图片子目录。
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

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT,):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

# ============================================================
# 冻结研究基线超参数；六维轴序均为 [x, y, z, Rx, Ry, Rz]
# “冻结”是研究比较基线，不表示已获得实物部署或充分鲁棒性资格。
# ============================================================

# A. 仿真时钟、任务阶段与运行模式
FAST_MODE = True  # 快速模式：控制方案相同，移除非控制审计；仅记录现有16张图所需数据
CONTROL_DT = 0.001  # 真实MuJoCo积分与本地控制周期，s；严格每次推进1ms
SIM_DURATION_S = 36.0  # 完整任务总时长，s；不提供缩短任务或回放模式
PREGRASP_DURATION_S = 8.5  # 从零完成hold/align/close后建立grasp weld，s
ACTIVE_START_TICK = 8500  # Primary/本地导纳在焊接后接管的全局tick
LOCAL_CONTROL_RATE_HZ = 1000.0  # 每臂本地控制频率，Hz
COMM_RATE_HZ = 100.0  # 保留原Primary通信与R1资格包；不是LF协同控制
COMM_PERIOD_TICKS = 10  # 原100Hz通信间隔，tick
COMM_SMOOTH_TICKS = 5  # 原Primary跨臂测量包因果平滑长度，tick
RANDOM_SEED = 20260917  # 原初态与控制器随机数种子
PHASE_NAMES = ("hold", "align", "close", "weld_hold", "lift", "final_hold", "circle", "compliance_release", "disturbance", "recovery")
PHASE_DURATIONS_S = (1.0, 6.0, 1.5, 1.0, 5.0, 2.5, 8.0, 1.0, 6.0, 4.0)  # 共36秒

# B. 控制结构：关闭协同LF，使用完整本地Physical Contact Residual
LF_ENABLED = False  # 不创建LF优化器、不提交LF target、不增加LF直接力矩
LOCAL_ADMITTANCE_ENABLED = True  # 启用每臂独立的本地六维导纳
LOCAL_HIGHPASS_ENABLED = False  # 不将4Hz高通残差用于驱动
ADMITTANCE_INPUT_MODE = "FULL"  # 驱动力=-gamma_R1*完整本臂补偿后接触残差
HF_INPUT_SIGN = -1.0  # 原Physical Contact Residual到导纳驱动力的符号
HF_RHO = 0.60  # 原非线性恢复阈值；不是R75消融版本
HF_DISPLACEMENT_M_RAD = (4e-5, 4e-5, 4e-5, 2e-4, 2e-4, 2e-4)  # 40μm / 0.2mrad
HF_VELOCITY_M_S_RAD_S = (0.00502654824574367, 0.00502654824574367, 0.00502654824574367, 0.025132741228718346, 0.025132741228718346, 0.025132741228718346)  # 原绝对速度帽，独立显式保存
HF_WRENCH_SCALE = (0.8552789194578617, 0.22215505787083498, 0.070353471219154, 0.042639166479500945, 0.1021145914120186, 0.0669240316753308)  # 冻结六轴wrench标度
HF_M = (27.080585144940695, 7.034066692376577, 2.2275928053974465, 0.270015676076608, 0.646648204313714, 0.42380138146636387)  # 原虚拟质量/转动惯量
HF_D = (6806.0933877006855, 1767.8537796504727, 559.8551354100877, 67.86234114530824, 162.52041985031963, 106.51290452767473)  # 原六轴阻尼
HF_K0 = (26727.466233058178, 6942.345558463592, 2198.545975598563, 266.49479049688085, 638.2161963251161, 418.2751979708175)  # 原基础恢复刚度
HF_KE = (240547.1960975236, 62481.11002617233, 19786.91378038707, 2398.4531144719276, 5743.9457669260455, 3764.476781737357)  # 原非线性恢复系数，ke=9*k0

# C1. R1开关（当前保留用户的False；冻结研究基线为True）
R1_ENABLED = False  # False：旁路资格/同步接管/恢复，HF从接管首步直接gamma=1；不关闭HF
R1_C2_CHECKS_ENABLED = False  # False：跳过HF与恢复桥的连续区间p/v检查；端点限位及有限性检查仍保留
# 两个开关独立：仅关闭R1_ENABLED时，C2仍按本开关检查。均只在运行开始时配置，不支持中途切换。
# --audit-mode仅支持原冻结R1配置；修改开关/检查参数时请使用默认快速模式。

# C2. R1资格、渐进接管及恢复参数
R1_QUALIFY_SAMPLES = 10  # 原连续合法样本资格要求
R1_RAMP_DURATION_S = 0.200  # 原渐进接管时长，s
R1_RECOVERY_DURATION_S = 0.050  # 原C2回零时长，s
R1_CONTACT_MIN_FORCE_N = 0.05  # 原本臂接触资格力阈值，N
R1_CONTACT_MAX_WRENCH = (50.0, 50.0, 50.0, 5.0, 5.0, 5.0)  # 原资格wrench范围，N/Nm
R1_QUALIFIED_PHASES = ("weld_hold", "lift", "final_hold", "circle", "compliance_release", "disturbance", "recovery")  # 允许接触资格有效的任务阶段

# C3. R1时间相位与C2检查的数值容差（非控制增益；默认等于原实现）
R1_OBSERVER_PHASE_TOLERANCE_S = 1e-9  # 正式Observer原始F/T为t-1ms、名义补偿为t；首步为fresh例外
R1_C2_RELATIVE_TOLERANCE = 64 * np.finfo(float).eps  # p/v全区间上限=HF位移/速度上限*(1+本容差)
R1_RECOVERY_CLOCK_TOLERANCE_S = 1e-15  # 恢复时长与整数个1ms控制步的一致性容差，s
# 包版本2、双方sender/tick、上一tick资格样本及同一epoch是固定协议，沿用100Hz，不设放宽开关。
# Bernstein仅为C2的等价认证算法；控制器中的C2_CERTIFICATE_ENABLED=False仍会执行原求根检查。

# C4. 独立于R1开关的全局运行保护与任务评价
JOINT_TORQUE_LIMIT_NM = 80.0  # 原运行时硬保护阈值；不是新增力矩裁剪器
TASK_TRANSLATION_TOLERANCE_M = 0.003  # 原任务评价容差，m；仅评价/绘图，不新增hard stop
TASK_ROTATION_TOLERANCE_RAD = float(np.deg2rad(2.0))  # 原任务评价容差，rad

# D. Primary Common PD、物体惯量NTSMC与原RBF执行
PRIMARY_KP = (8.0, 2000.0, 2000.0, 4.0, 4.0, 4.0)  # 原Common位置/姿态增益
PRIMARY_KD = (5.0, 29.0, 29.0, 2.0, 2.0, 2.0)  # 原Common线速度/角速度增益
NTSMC_ALPHA = 0.6  # 原terminal幂指数
NTSMC_EPSILON = 0.05  # 原terminal正则化常数
NTSMC_ERROR_SCALE = (0.01, 0.01, 0.01, 0.1, 0.1, 0.1)
NTSMC_LAMBDA_1 = (1.36, 58.62068965517242, 58.62068965517242, 1.7, 1.7, 1.7)
NTSMC_LAMBDA_2 = (0.07241011603854196, 3.121125691316464, 3.121125691316464, 0.09051264504817744, 0.09051264504817744, 0.09051264504817744)
NTSMC_KR = (5.0, 29.0, 29.0, 2.0, 2.0, 2.0)
NTSMC_KS = (0.005, 0.15, 0.15, 0.0025, 0.0025, 0.0025)
NTSMC_PHI = (0.02, 0.05, 0.05, 0.06, 0.06, 0.06)
SELF_REACH_CUTOFF_HZ = 3.0  # 原Primary self-inertia reaching路径低通，不是导纳输入滤波
SELF_JACOBIAN_DAMPING = 0.03  # 原Primary加速度求解阻尼
NOMINAL_PAYLOAD_INERTIA_KG_M2 = (0.02, 0.02, 0.02)  # 原Primary名义物体惯量
RBF_CONFIG_PATH = ROOT / "configs/rbf_v3_frozen_config.json"  # 原逐关节增益/中心/宽度/归一化配置；权重从零在线初始化
CALIBRATION_PATH = ROOT / "configs/rbf_v3_grasp_calibration.json"  # 原质量、COM、抓取几何静态标定

# E. 原36秒任务、双基座扰动及固定物理burst（不是传感器噪声）
TRAJECTORY_TYPE = "circle"  # 世界YZ平面圆轨迹
CIRCLE_RADIUS_M = 0.025  # 圆半径，m
CIRCLE_PERIOD_S = 2.0  # 圆周期，s
LIFT_HEIGHT_M = 0.10  # 抬升高度，m
DISTURBANCE_FREQUENCY_HZ = 1.0  # 原mount正弦扰动频率，Hz
DISTURBANCE_START_S = 26.0  # 扰动开始，s
DISTURBANCE_END_S = 32.0  # 扰动结束，s
DISTURBANCE_AMPLITUDE = (0.012, 0.008, 0.010, 0.04, 0.04, 0.05)  # 六轴参考幅值，m/rad
BURST_ENABLED = True  # 保留F0/H1原29秒附近物理burst；在本次运行中重新生成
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
PREGRASP_IK_TCP_M = 0.3612  # 原RM65 TCP长度，m
PREGRASP_ARM_QPOS_DEG = (0.0, -40.0, -120.0, 0.0, 70.0, 0.0)
PREGRASP_BASE_QPOS = ((-1.0, 0.0, 0.0), (1.0, 0.0, np.pi))
MOUNT_STIFFNESS = (50000.0, 50000.0, 70000.0, 5000.0, 5000.0, 4000.0)  # 原MJCF被动刚度，禁止改模型
XML_PATH = ROOT / "developsuit/assets/robots/mobile_robot.xml"

# G. 正式评价（仅仿真后统计，不参与在线控制）
INTERNAL_MOMENT_WEIGHT = 4.523821833545546  # 原完整12D Physical Internal的Moment权重
# 原Common/Internal势阱仅用于原评价接口，不在线优化、不改变Primary。
COMMON_SOFT_WELL = (0.0004747360246577246, 0.0002730348294760557, 0.0004311883449993698, 0.019961308949485012, 0.0015406911760730952, 0.002233523134438545)  # 以下四组静态评价标度由冻结参数精确填写，非历史轨迹
COMMON_HARD_WELL = (0.0009216107337679949, 0.000823913997424283, 0.0020525340632215894, 0.027211633775407574, 0.002269230160504479, 0.0037805744883252393)
INTERNAL_SOFT_WELL = (6.295956737642162, 1.6843413992661496, 0.21503975246811868, 0.2987013615214263, 0.7296415995702394, 1.386967924328001)
INTERNAL_HARD_WELL = (9.303907752266765, 3.0064845594039453, 2.276106806929663, 0.47324671300075527, 1.9983375453518304, 2.1712766692261076)
EVALUATION_PHASES = ("circle", "disturbance")  # 结束后分别评价：位置/姿态RMS及每臂Internal Force/Moment RMS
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
from developsuit.controllers.local_admittance_r1_reference import LifecycleRecovery  # noqa: E402
from developsuit.controllers.local_fullband_admittance_reference import FilteredInputHF1  # noqa: E402
from developsuit.utils.local_fullband_task import FrozenPotential, noise_burst  # noqa: E402
from developsuit.controllers.local_fullband_admittance_fast import (  # noqa: E402
    FastFullBandAdmittanceController, FastPlotRecorder, finish_plot_variables,
)
from developsuit.utils.plot_array_recorder import PlotArrayRecorder  # noqa: E402
from developsuit.controllers.local_admittance_r1_settings import R1Settings, DEFAULT_R1_SETTINGS  # noqa: E402
from developsuit.utils.fullband_phase_metrics import calculate_phase_metrics, write_phase_metrics_markdown  # noqa: E402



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


def _hf_parameters():
    """参数显式独立赋值；不因容差变化隐式重算M/D/K或速度帽。"""
    params = HFParameters(np.asarray(HF_WRENCH_SCALE),
                          displacement=np.asarray(HF_DISPLACEMENT_M_RAD),
                          input_sign=HF_INPUT_SIGN, dt=CONTROL_DT)
    for name, value in (("M", HF_M), ("D", HF_D), ("k0", HF_K0), ("ke", HF_KE),
                        ("velocity", HF_VELOCITY_M_S_RAD_S)):
        setattr(params, name, np.asarray(value, dtype=float).copy())
    if any(np.asarray(getattr(params, name)).shape != (6,) or
           not np.all(np.isfinite(getattr(params, name))) or
           np.any(getattr(params, name) <= 0)
           for name in ("M", "D", "k0", "ke", "velocity", "displacement", "wrench_scale")):
        raise ValueError("六轴导纳参数必须为有限正数")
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
    settings = _r1_settings()
    if not use_fast and settings != DEFAULT_R1_SETTINGS:
        raise ValueError("本地参考审计模式仅支持冻结R1配置；R1开关和自定义检查参数请使用--fast-mode")
    return settings


def _configure():
    """仅在本进程同步顶部参数；不改任何生产源文件或历史实验。"""
    if (SIM_DURATION_S != 36.0 or CONTROL_DT != .001 or ACTIVE_START_TICK != 8500 or
            LF_ENABLED or not LOCAL_ADMITTANCE_ENABLED or LOCAL_HIGHPASS_ENABLED or
            ADMITTANCE_INPUT_MODE != "FULL"):
        raise ValueError("本demo固定为36秒、1ms、无协同LF的全频带导纳研究基线")
    if HF_RHO != RHO:
        raise ValueError("非线性恢复阈值rho必须与冻结实现一致")
    _r1_settings()
    if not np.isclose(sum(PHASE_DURATIONS_S), SIM_DURATION_S) or not np.isclose(sum(PHASE_DURATIONS_S[:3]), PREGRASP_DURATION_S):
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
    for name, value in dict(CONTROL_DT=CONTROL_DT, SIM_DURATION=SIM_DURATION_S,
            ACTIVE_START_INDEX=ACTIVE_START_TICK, TAKEOVER_INDEX=ACTIVE_START_TICK,
            RANDOM_SEED=RANDOM_SEED, PHASE_NAMES=PHASE_NAMES, PHASE_DURATIONS_S=PHASE_DURATIONS_S,
            COMM_RATE_HZ=COMM_RATE_HZ, COMM_DT=1 / COMM_RATE_HZ, COMM_PERIOD_TICKS=COMM_PERIOD_TICKS,
            COMM_SMOOTH_TICKS=COMM_SMOOTH_TICKS, COMM_SMOOTH_TIME=CONTROL_DT * COMM_SMOOTH_TICKS,
            CIRCLE_RADIUS_M=CIRCLE_RADIUS_M, CIRCLE_PERIOD_S=CIRCLE_PERIOD_S, LIFT_HEIGHT_M=LIFT_HEIGHT_M,
            DISTURBANCE_FREQUENCY_HZ=DISTURBANCE_FREQUENCY_HZ, DISTURBANCE_START_TIME_S=DISTURBANCE_START_S,
            DISTURBANCE_END_TIME_S=DISTURBANCE_END_S, DISTURBANCE_DURATION_S=DISTURBANCE_END_S - DISTURBANCE_START_S,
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
    well = FrozenPotential(*(np.asarray(x) for x in
        (COMMON_SOFT_WELL, COMMON_HARD_WELL, INTERNAL_SOFT_WELL, INTERNAL_HARD_WELL)))
    return _hf_parameters(), calibration, rbf, well


def _build_schedule(anchor_pose):
    """由本次预抓取的anchor重新计算名义轨迹及物理扰动，绝不读历史时序。"""
    schedule = frozen._build_task_schedule(anchor_pose, TRAJECTORY_TYPE)
    burst = None
    if BURST_ENABLED:
        burst = noise_burst(seed=BURST_SEED, fc=BURST_CUTOFF_HZ, fs=LOCAL_CONTROL_RATE_HZ,
                            sigma=BURST_SIGMA_M, count=BURST_TOTAL_SAMPLES,
                            burst_steps=BURST_ACTIVE_SAMPLES, ramp_steps=BURST_RAMP_SAMPLES)
        start = round(BURST_START_S / CONTROL_DT)
        schedule["mount_reference"][start:start + BURST_TOTAL_SAMPLES, :, 0] += burst["injected"][:, None]
    return schedule, burst


def _attach_fullband(runtime, params, well, *, fast_mode=None):
    """从零创建本地HF与R1，保留已初始化的Primary/Observer；没有快照移植。"""
    use_fast = FAST_MODE if fast_mode is None else fast_mode
    settings = _validate_r1_mode(use_fast)
    runtime = FastFullBandAdmittanceController.attach(runtime, params, r1_settings=settings)
    if not use_fast:
        # 相同Primary/Observer/通信/记录路径；仅HF/R1核心保留详细候选与恢复审计。
        # 每臂参数已独立复制，无需引入历史LF运行框架或做深拷贝。
        runtime.hf_nodes = [LifecycleRecovery(FilteredInputHF1(node.parameters, filter_mode="FULL"), arm)
                            for arm, node in enumerate(runtime.hf_nodes)]
    return runtime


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
    """在整个真实运行中拒绝快照恢复及外部NPZ读取；只允许合并本次数据块。"""
    original_load, original_state = np.load, mujoco.mj_setState
    own_chunks = (output / "chunks").resolve()
    def no_restore(*args, **kwargs):
        raise RuntimeError("本demo禁止加载或恢复历史仿真快照")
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
    display.add_argument("--headless", action="store_true", help="无窗口完整36秒仿真")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--fast-mode", dest="fast_mode", action="store_true", help="快速模式：相同控制，精简审计与记录（默认）")
    modes.add_argument("--audit-mode", dest="fast_mode", action="store_false", help="本地导纳/R1详细审计模式：用于研究对照")
    parser.set_defaults(fast_mode=FAST_MODE)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIRECTORY, help="当次数据目录的父目录")
    parser.add_argument("--fig-dir", type=Path, default=FIG_DIRECTORY, help="当次图片目录的父目录")
    parser.add_argument("--run-name", default=None, help="可选运行名称；默认时间标记，拒绝覆盖已存在的运行")
    args = parser.parse_args()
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
    output.mkdir(parents=True)
    fig_dir.mkdir(parents=True)
    params, calibration, rbf, well = _configure()
    _write_json(output / "run_parameters.json", {key: value for key, value in globals().copy().items()
        if key.isupper() and key != "FAST_MODE" and isinstance(value, (str, int, float, bool, tuple, Path))}
        | {"FAST_MODE": args.fast_mode})
    source_paths = [Path(__file__), XML_PATH, RBF_CONFIG_PATH, CALIBRATION_PATH,
                    ROOT / "developsuit/controllers/local_admittance_primitives.py",
                    ROOT / "developsuit/controllers/local_admittance_r1_reference.py",
                    ROOT / "developsuit/controllers/local_fullband_admittance_reference.py",
                    ROOT / "developsuit/runtime/local_fullband_runtime.py",
                    ROOT / "developsuit/runtime/local_fullband_plant.py",
                    ROOT / "developsuit/utils/local_fullband_task.py",
                    ROOT / "developsuit/controllers/local_fullband_admittance_fast.py",
                    ROOT / "developsuit/controllers/local_admittance_r1_settings.py",
                    ROOT / "developsuit/controllers/c2_interval_bounds.py",
                    ROOT / "developsuit/controllers/tick_dynamics_cache.py",
                    ROOT / "developsuit/controllers/fixed_shape_numerics.py",
                    ROOT / "developsuit/utils/plot_array_recorder.py",
                    ROOT / "developsuit/utils/fullband_phase_metrics.py",
                    ROOT / "developsuit/controllers/rbf_v3.py",
                    ROOT / "developsuit/utils/eef_contact_wrench_observer.py"]
    sources = {str(path.relative_to(ROOT)): _sha(path) for path in source_paths}
    _write_json(output / "source_hashes.json", sources)
    postprocess = lambda z: finish_plot_variables(z, well)
    if args.fast_mode and FAST_PREALLOCATE_LOG:
        writer = PlotArrayRecorder(output, round((SIM_DURATION_S-PREGRASP_DURATION_S)/CONTROL_DT),
            postprocess=postprocess, save_timeseries=SAVE_TIMESERIES)
    else:
        writer = ChunkWriter(output, postprocess)
    pre_rows, arrays, schedule = [], {}, None
    environment = {"env": None, "steps": 0, "viewer_threads": []}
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
        if environment["steps"] >= round(SIM_DURATION_S / CONTROL_DT):
            raise RuntimeError("36秒物理积分预算超出")
        original_mj_step(model, data, *call_args, **call_kwargs)
        environment["steps"] += 1

    def record_pre_step(env, target):
        index = environment["steps"]
        joint = env._id(mujoco.mjtObj.mjOBJ_JOINT, frozen.OBJECT_FREEJOINT)
        address = int(env.model.jnt_qposadr[joint])
        row = dict(time=float(env.data.time), global_index=index,
                   qpos=env.data.qpos.copy(), qvel_full=env.data.qvel.copy(),
                   object_pose=env.data.qpos[address:address + 7].copy())
        original_pre_step(env, target)
        row["tau_applied"] = env.data.ctrl[np.concatenate(env.arm_actuator_ids)].copy()
        pre_rows.append(row)
        if index % 1000 == 999:
            print(f"预抓取：{environment['steps'] * CONTROL_DT:.1f}/{SIM_DURATION_S:.1f}s", flush=True)

    try:
        with _live_only_guard(output):
            np.random.seed(RANDOM_SEED)
            random.seed(RANDOM_SEED)
            frozen._StandalonePregraspEnv.__init__ = initialize
            frozen._StandalonePregraspEnv.step = record_pre_step
            mujoco.mj_step = advance
            _, initial, pre_audit, env = frozen._run_precontroller_from_zero(
                XML_PATH, enable_viewer=viewer, mismatch=frozen.plant_mismatch_spec(
                    enabled=False, branch="R3", seed=frozen.PLANT_MISMATCH_SEED))
            _write_json(output / "pregrasp_audit.json", pre_audit)
            pre_wall_s = time.perf_counter() - started
            if environment["steps"] != ACTIVE_START_TICK:
                raise RuntimeError("预抓取不是从零实际积分8500步")
            schedule, burst = _build_schedule(initial["anchor_pose"])
            np.savez_compressed(output / "generated_task_schedule.npz", **schedule)
            if burst is not None:
                np.savez_compressed(output / "generated_physical_burst.npz", **{
                    key: value for key, value in burst.items() if not isinstance(value, dict)})
            runtime = ExperimentRuntime(frozen._setup(XML_PATH, existing_env=env), schedule,
                calibration, rbf, initial["previous_tau"])
            _attach_fullband(runtime, params, well, fast_mode=args.fast_mode)
            print(f"控制执行模式：{'快速模式' if args.fast_mode else '本地审计模式'}", flush=True)
            print(f"R1生命周期：{'启用' if R1_ENABLED else '旁路（gamma=1）'}；"
                  f"C2连续区间检查：{'启用' if R1_C2_CHECKS_ENABLED else '关闭'}", flush=True)
            closed_start = time.perf_counter()
            for index in range(ACTIVE_START_TICK, round(SIM_DURATION_S / CONTROL_DT)):
                if index != environment["steps"]:
                    raise RuntimeError("全局tick与真实plant步数不一致")
                tick_start = time.perf_counter()
                row = _sample(runtime, well)
                control_ms.append(1000 * (time.perf_counter() - tick_start))
                writer.append(row)
                if runtime.offset + ACTIVE_START_TICK != environment["steps"]:
                    raise RuntimeError("本地控制器与物理时钟不一致")
                if environment["steps"] % 1000 == 0:
                    print(f"实时闭环：{environment['steps'] * CONTROL_DT:.1f}/{SIM_DURATION_S:.1f}s", flush=True)
                if env.viewer is not None:
                    env.viewer.sync()
            closed_loop_wall_s = time.perf_counter() - closed_start
            arrays = writer.combine()
            completed = environment["steps"] == 36000 and len(arrays["time"]) == 27500 and len(pre_rows) == 8500
            if not completed:
                raise RuntimeError("完整36秒任务步数不匹配")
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
            _write_json(output / "R1_events.json", [dict(arm=n.arm, events=n.events,
                recovery_history=n.recovery_history, segments=n.segment_history) for n in runtime.hf_nodes])
            np.savez_compressed(output / "terminal_state.npz", qpos=runtime.data.qpos,
                qvel=runtime.data.qvel, qacc_warmstart=runtime.data.qacc_warmstart,
                ctrl=runtime.data.ctrl, time=runtime.data.time)
        if SAVE_PLOTS:
            try:
                _plot_results(pre, arrays, schedule, fig_dir, run_name, completed)
            except Exception as exc:
                plot_error = repr(exc)
                _write_json(output / "plot_failure.json", dict(error=plot_error, traceback=traceback.format_exc()))
        try:
            # 只读取本次内存时序，物理积分结束后计算；快速/审计模式统一口径。
            phase_evaluation = calculate_phase_metrics(arrays, schedule, PHASE_NAMES, CONTROL_DT,
                phases=EVALUATION_PHASES, takeover_phase=TAKEOVER_EVALUATION_PHASE)
            _write_json(output / "phase_metrics.json", phase_evaluation)
            phase_evaluation_text = write_phase_metrics_markdown(phase_evaluation, fig_dir, run_name, completed)
        except Exception as exc:
            evaluation_error = repr(exc)
            _write_json(output / "phase_metrics_failure.json", dict(error=evaluation_error, traceback=traceback.format_exc()))
        unchanged = all(_sha(ROOT / path) == digest for path, digest in sources.items())
        audit = dict(demo="PRIMARY_LOCAL_FULLBAND_ADMITTANCE_R1", run_name=run_name,
            execution_mode="FAST" if args.fast_mode else "AUDIT",
            completed=completed and error is None, error=error, plot_error=plot_error,
            evaluation_error=evaluation_error, phase_metrics=phase_evaluation,
            simulation_source="from-zero live MuJoCo plant; generated task/burst; no checkpoint or trajectory replay",
            physical_steps=environment["steps"], pregrasp_samples=len(pre_rows), closed_loop_samples=writer.count,
            simulated_end_time_s=float(environment["env"].data.time) if environment["env"] else None,
            loaded_simulation_checkpoints=0, loaded_trajectory_logs=0,
            controller=dict(LF=False, input="own full6D Physical Contact Residual", input_sign=HF_INPUT_SIGN,
                highpass=False, rho=HF_RHO, M=params.M, D=params.D, k0=params.k0, ke=params.ke,
                displacement=params.displacement, velocity=params.velocity, R1_ramp_s=R1_RAMP_DURATION_S,
                R1_enabled=R1_ENABLED, R1_C2_checks_enabled=R1_C2_CHECKS_ENABLED,
                R1_recovery_s=R1_RECOVERY_DURATION_S, local_rate_Hz=LOCAL_CONTROL_RATE_HZ,
                sensor_processing="original compensated Observer; no rawFT or weld truth feedback"),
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


def _plot_results(pre, z, schedule, directory, run_name, completed):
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
    status = "完整36秒" if completed else "提前停止：仅本次已有数据"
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
                wrench_labels, other=z["hf_force"], other_label="实际驱动 -gamma_R1 × residual")

    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    for arm in range(2):
        axes[0].step(t, z["lifecycle_state"][:, arm], where="post", label=f"机械臂{arm + 1} R1")
        axes[1].plot(t, z["lifecycle_gamma"][:, arm], label=f"机械臂{arm + 1}接管系数")
    axes[0].set(yticks=range(5), yticklabels=["未启用", "资格确认", "渐进接管", "ACTIVE", "恢复"], ylabel="R1状态")
    axes[1].set(ylabel="gamma_R1")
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
            axes[j, arm].plot(t, reference[:, arm, j], "--", label="最终合法EEF参考")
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
        fig, axes = plt.subplots(6, 1, figsize=(14, 13), sharex=True)
        for j, axis in enumerate(axes):
            for arm in range(2):
                axis.plot(schedule["time"], schedule["mount_reference"][:, arm, j], label=f"基座{arm + 1}参考")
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
