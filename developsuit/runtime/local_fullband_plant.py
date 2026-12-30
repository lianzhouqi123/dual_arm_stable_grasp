"""当前全频带 demo 的预抓取、任务轨迹、Primary 和 Observer 工厂。

从冻结实现中提取实际依赖闭包；没有历史实验入口、回放或结果文件依赖。
顶部默认值供工厂使用；当前研究参数由 demo 顶部统一配置。
"""
from __future__ import annotations

import hashlib

import json

import secrets
from dataclasses import dataclass

from pathlib import Path

from typing import Any, Mapping, Sequence

import mujoco.viewer

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

LOCAL_ACCELERATION_SOURCE = "LOCAL_ACCELERATION_SENSOR_PROXY"

CONTROL_DT = 0.001                         # 本地控制与 MuJoCo 仿真周期，单位 s，对应 1 kHz

SIM_DURATION = 36.0                       # 完整正式任务总时长，单位 s

PRECONTROLLER_END_TIME = 8.5              # 冻结初始化/对齐/闭爪结束时间，单位 s

ACTIVE_START_INDEX = 8500                 # weld 建立后 V3 接管的全局 1 kHz 样本索引

PHASE_NAMES = ("hold", "align", "close", "weld_hold", "lift", "final_hold", "circle", "compliance_release", "disturbance", "recovery")  # 正式任务 phase 名称与顺序

PHASE_DURATIONS_S = (1.0, 6.0, 1.5, 1.0, 5.0, 2.5, 8.0, 1.0, 6.0, 4.0)  # 各正式 phase 持续时间，单位 s

COMM_PERIOD_TICKS = 10                    # 每次跨臂通信之间的本地 1 kHz tick 数

COMM_SMOOTH_TICKS = 5                     # 5 ms 因果平滑对应的本地控制 tick 数

KP_X = 8.0                                # 世界坐标 X 方向 common 位置反馈增益，单位 N/m

KP_Y = 2000.0                             # 世界坐标 Y 方向 common 位置反馈增益，单位 N/m

KP_Z = 2000.0                             # 世界坐标 Z 方向 common 位置反馈增益，单位 N/m

KD_X = 5.0                                # 世界坐标 X 方向 common 速度反馈增益，单位 N·s/m

KD_Y = 29.0                               # 世界坐标 Y 方向 common 速度反馈增益，单位 N·s/m

KD_Z = 29.0                               # 世界坐标 Z 方向 common 速度反馈增益，单位 N·s/m

KP_RX = 4.0                               # 世界坐标 Rx common 姿态反馈增益，单位 N·m/rad

KP_RY = 4.0                               # 世界坐标 Ry common 姿态反馈增益，单位 N·m/rad

KP_RZ = 4.0                               # 世界坐标 Rz common 姿态反馈增益，单位 N·m/rad

KD_RX = 2.0                               # 世界坐标 Rx common 角速度反馈增益，单位 N·m·s/rad

KD_RY = 2.0                               # 世界坐标 Ry common 角速度反馈增益，单位 N·m·s/rad

KD_RZ = 2.0                               # 世界坐标 Rz common 角速度反馈增益，单位 N·m·s/rad

NOMINAL_ARM_MODEL_SOURCE = "developsuit/assets/robots/mobile_robot.xml"  # controller-side Pinocchio nominal arm MJCF 来源

PLANT_MISMATCH_MASS_SCALE_RANGE = (0.90, 1.10)  # plant-side 每个臂连杆质量缩放采样区间 U(0.90,1.10)，无量纲

PLANT_MISMATCH_COM_MAX_M = 0.005          # plant-side 每个臂连杆 COM 偏移幅值上限，单位 m

PLANT_MISMATCH_SEED = 20260917            # plant-side 偏移的冻结随机种子，与 B8E/B8F 预注册样本一致

PLANT_MISMATCH_BRANCHES = ("R1", "R2", "R3", "R4", "R5")  # 预注册随机样本名称与抽取顺序

PLANT_MISMATCH_REFERENCE_SAMPLE_HASH = "c296e37a71100e0db9e36be3485c6ff56116e32fb73487ce36a4e83908784854"  # 冻结种子下五个样本的 canonical sha256，用于校验抽样协议未被改动

PLANT_MISMATCH_FRESH_SEED_PER_RUN = True  # 未显式给定 --mismatch-seed 时，每次运行现场抽取新种子（即每次单独随机采样）

NOMINAL_PAYLOAD_INERTIA_KG_M2 = (0.02, 0.02, 0.02)  # V3 object-inertia wrench 路径的 nominal payload 主惯量，单位 kg·m²

CIRCLE_RADIUS_M = 0.025                   # YZ 平面圆轨迹半径，单位 m

CIRCLE_PERIOD_S = 2.0                     # 圆轨迹周期，单位 s，对应 0.5 Hz

SQUARE_HALF_WIDTH_M = 0.025               # YZ 平面方形轨迹半边长，单位 m

LINE_AMPLITUDE_M = 0.035                  # line_y/line_z 单轴往复轨迹幅值，单位 m

FIGURE8_AMPLITUDE_M = 0.023               # YZ 平面 figure-eight 轨迹幅值，单位 m

LIFT_HEIGHT_M = 0.10                      # lift phase 世界 Z 方向抬升高度，单位 m

DISTURBANCE_FREQUENCY_HZ = 1.0            # 两侧 mount reference 正弦扰动频率，单位 Hz

DISTURBANCE_AMPLITUDE = (0.012, 0.008, 0.010, 0.04, 0.04, 0.05)  # mount 六自由度扰动幅值，前三项 m、后三项 rad

DISTURBANCE_START_TIME_S = 26.0           # 完整任务中扰动开始时间，单位 s

DISTURBANCE_END_TIME_S = 32.0             # 完整任务中扰动结束时间，单位 s

GRASP_SITE_NAMES = ("grasp_on_object_1", "grasp_on_object_2")  # 物体两侧抓取 site 名称，align 阶段 IK 目标来源

GRIPPER_OPEN = 0.0                        # 夹爪张开目标关节角，单位 rad

GRIPPER_CLOSED = -0.4                     # 夹爪闭合目标关节角，单位 rad

GRIPPER_TORQUE_KP = 18.0                  # 夹爪关节位置误差到力矩的冻结增益，单位 N·m/rad

GRIPPER_TORQUE_KD = 0.9                   # 夹爪关节速度阻尼冻结增益，单位 N·m·s/rad

MOUNT_STIFFNESS_N_M = (50000.0, 50000.0, 70000.0, 5000.0, 5000.0, 4000.0)  # mount 悬架刚度，前三维 N/m、后三维 N·m/rad，必须与冻结 MJCF 一致

JOINT_TORQUE_LIMIT_NM = 80.0              # 关节力矩 counterfactual 安全参考上限，单位 N·m

VIEW_LOOKAT_M = (0.0, 0.4, 0.2)           # MuJoCo viewer 相机注视点世界坐标，单位 m

VIEW_DISTANCE_M = 2.4                     # MuJoCo viewer 相机到注视点距离，单位 m

VIEW_AZIMUTH_DEG = 90.0                   # MuJoCo viewer 相机水平方位角，单位 deg

VIEW_ELEVATION_DEG = -20.0                # MuJoCo viewer 相机俯仰角，单位 deg

NTSMC_ALPHA = 0.6                        # 正则化 terminal 幂指数，无量纲

NTSMC_EPSILON = 0.05                     # terminal 奇异点正则化常数，无量纲

NTSMC_ERROR_SCALE = (0.01, 0.01, 0.01, 0.1, 0.1, 0.1)  # 平移 m、转动 rad 的误差归一化尺度

NTSMC_LAMBDA_1 = (1.36, 58.62068965517242, 58.62068965517242, 1.7, 1.7, 1.7)  # 线性滑模面增益

NTSMC_LAMBDA_2 = (0.07241011603854196, 3.121125691316464, 3.121125691316464, 0.09051264504817744, 0.09051264504817744, 0.09051264504817744)  # terminal 滑模面增益

NTSMC_KR = (5.0, 29.0, 29.0, 2.0, 2.0, 2.0)  # 连续 reaching 增益

NTSMC_KS = (0.005, 0.15, 0.15, 0.0025, 0.0025, 0.0025)  # 饱和 reaching 增益

NTSMC_PHI = (0.02, 0.05, 0.05, 0.06, 0.06, 0.06)  # reaching 边界层宽度

SELF_REACH_CUTOFF_HZ = 3.0               # 仅 self-inertia 路径 reaching 加速度低通截止频率，单位 Hz

SELF_JACOBIAN_DAMPING = 0.03             # self-inertia 加速度最小范数解的 Jacobian 阻尼

RELATIVE_ESTIMATOR_MODEL_SOURCE = NOMINAL_ARM_MODEL_SOURCE  # wrench estimator 静态名义 MJCF 来源

PREGRASP_KP = 6500.0                     # 0–8.5 s 关节计算力矩位置增益

PREGRASP_DAMPING_RATIO = 0.32            # 0–8.5 s 非夹爪关节阻尼比

PREGRASP_GRIPPER_DAMPING_RATIO = 0.6     # 0–8.5 s 两侧夹爪阻尼比

PREGRASP_GRASP_ERROR_LIMIT_M = 0.005     # 建立 weld 前抓取 site 位置误差上限，单位 m

PREGRASP_DEFAULT_ARM_QPOS_DEG = (0.0, -40.0, -120.0, 0.0, 70.0, 0.0)  # 抓取控制器初始双臂关节角，单位 deg

PREGRASP_DEFAULT_BASE_QPOS = ((-1.0, 0.0, 0.0), (1.0, 0.0, np.pi))  # 初始双移动基座 [x,y,yaw]

PREGRASP_IK_TCP_M = 0.3612               # 抓取位姿求解时的 RM65 TCP 长度，单位 m

RBF_BLOCK_ORDER = ("M", "C", "B", "G")      # 惯量、臂速度、基座速度与重力四个结构块顺序

RBF_DT = 0.001                              # 每臂在线权重更新周期，单位 s

RBF_SIGMA = 0.001                           # sigma 泄漏系数，无量纲

RBF_INITIAL_WEIGHTS_ZERO = True             # 两臂所有 RBF 权重从零开始，不加载离线拟合权重

RBF_KS_PER_ARM = ((0.012277770400768103, 0.0043293359416266474, 0.0027574125948178134, 0.0011508569653841672, 0.0008384423460607546, 5.217618802353388e-05), (0.012917021864668256, 0.0017283064916207072, 0.004469084344845396, 0.0014218390318041217, 0.0003916802301690078, 5.601825073194246e-05))  # 两臂逐关节冻结 KS 参数，顺序为 arm1/arm2

RBF_KB_PER_ARM = ((0.07731933409147504, 0.29798258004604417, 0.05527777684819183, 0.014458230512571984, 0.022869685515327958, 0.005458108868786373), (0.07514696682649089, 0.2516877842677618, 0.04308160775364723, 0.012885457015284933, 0.030791964317674423, 0.0017283724297091135))  # 两臂逐关节冻结 KB 参数，顺序为 arm1/arm2

RBF_PHI_PER_ARM = ((2.271833825087047, 5.4031795572674595, 4.6279053525028555, 5.106589913706766, 8.408011635244344, 7.337612003333866), (2.0432398762107957, 12.384585536559191, 2.6607897072545947, 3.95590832755095, 16.772487129885366, 6.8545443710304115))  # 两臂逐关节冻结 PHI 参数，顺序为 arm1/arm2

RBF_GAMMA_PER_ARM = ((0.008910179032969305, 0.01652517017130582, 0.019079084892333044, 0.01078217135606895), (0.008191515940425088, 0.013800265676373373, 0.016200191714709808, 0.009664397039679763))  # 两臂按 M/C/B/G 顺序冻结的 GAMMA 参数

RBF_PROJECTION_RADIUS_PER_ARM = ((18.46159001746115, 5.710763331528099, 6.80521355317096, 6.690755599921598), (18.75896444054163, 12.302287589725111, 12.166009424998702, 8.355832221879183))  # 两臂按 M/C/B/G 顺序冻结的 PROJECTION_RADIUS 参数

from developsuit.communication.comm100_interface import CausalEEFPacketSmoother, MinimalEEFPacket

from developsuit.controllers.rbf_v3 import ARM_JOINT_NAMES, ARM_ROOT_BODIES, EEF_FRAME_OFFSETS, GRIPPER_ROOT_BODIES, CommonPDConfig, MovingBasePinocchioArm, NominalPayloadGraspEstimator, RBFV3Controller, SQRT2, V3Config, FrozenTanhNormalizer, RBFV3LocalArm, LocalArmResidualConfig, RBFBlock

from developsuit.observers.contact_wrench_observer import (
    LocalMeasurementPacket,
    LocalNominalInertia,
    distal_subtree_dynamics_wrench_at_eef_world,
    distal_subtree_dynamics_wrench_from_measurement,
    estimate_eef_contact_wrench_world,
    site_weld_torque_multiplier_to_physical_map_world,
)

from developsuit.utils.mujoco_compat import fill_full_mass_matrix

from developsuit.utils.rm65_analytical_ik import rm65_analytical_ik_quat

from developsuit.utils.transform_utils import mat2quat, normalize_quat_wxyz, quat2axisangle, quat2mat, quat_inverse, quat_multiply

XML_DEFAULT = ROOT / NOMINAL_ARM_MODEL_SOURCE

TAKEOVER_INDEX = ACTIVE_START_INDEX

ARM1_JOINTS = tuple(f"joint{i}_left" for i in range(1, 7))

ARM2_JOINTS = tuple(f"joint{i}_left_2" for i in range(1, 7))

ARM1_ACTUATORS = tuple(f"act_joint{i}_left" for i in range(1, 7))

ARM2_ACTUATORS = tuple(f"act_joint{i}_left_2" for i in range(1, 7))

MOUNT1_JOINTS = ("mount_dx", "mount_dy", "mount_dz", "mount_roll", "mount_pitch", "mount_yaw")

MOUNT2_JOINTS = ("mount_dx_2", "mount_dy_2", "mount_dz_2", "mount_roll_2", "mount_pitch_2", "mount_yaw_2")

GRIPPER_JOINTS = ("Left_1_Joint_gripper_left", "Left_1_Joint_gripper_left_2")

GRIPPER_ACTUATORS = ("gripper_left", "gripper_left_2")

EEF_SITES = ("end_effector_left", "end_effector_left_2")

OBJECT_BODY = "transport_object"

OBJECT_FREEJOINT = "transport_object_freejoint"

GRASP_WELD_EQUALITIES = ("grasp_weld_left", "grasp_weld_left_2")

SUPPORT_NAME = "fixed_transport_support"

PAYLOAD_GEOM_NAME = "transport_object_geom"

def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    return value

def _load_calibration(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    return {
        "mass": float(value["payload_nominal"]["mass_kg"]),
        "com": np.asarray(value["payload_nominal"]["com_from_reference_object_m"], dtype=float),
        "grasps": np.asarray(value["grasp_pose_object"], dtype=float),
        "raw": value,
    }

def _hash_arrays(items: Mapping[str, Any]) -> str:
    digest = hashlib.sha256()
    for name in sorted(items):
        digest.update(name.encode("utf-8"))
        value = items[name]
        if value is None:
            digest.update(b"<none>")
        elif isinstance(value, str):
            digest.update(value.encode("utf-8"))
        else:
            array = np.ascontiguousarray(np.asarray(value))
            digest.update(str(array.dtype).encode("ascii"))
            digest.update(str(array.shape).encode("ascii"))
            digest.update(array.tobytes())
    return digest.hexdigest()

def _id(model: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
    value = int(mujoco.mj_name2id(model, kind, name))
    if value < 0:
        raise KeyError(f"MuJoCo name not found: {name}")
    return value

def _joint_dofs(model: mujoco.MjModel, names: Sequence[str]) -> np.ndarray:
    return np.asarray([
        int(model.jnt_dofadr[_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]) for name in names
    ], dtype=int)

def _site_pose(model: mujoco.MjModel, data: mujoco.MjData, site_id: int) -> np.ndarray:
    return np.r_[data.site_xpos[site_id], mat2quat(np.asarray(data.site_xmat[site_id]).reshape(3, 3))]

def _site_jacobian(
    model: mujoco.MjModel, data: mujoco.MjData, site_id: int, dofs: np.ndarray,
) -> np.ndarray:
    jacobian_position = np.zeros((3, model.nv))
    jacobian_rotation = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacobian_position, jacobian_rotation, site_id)
    return np.vstack((jacobian_position[:, dofs], jacobian_rotation[:, dofs]))

def _pose_error(target: np.ndarray, actual: np.ndarray) -> np.ndarray:
    error = normalize_quat_wxyz(quat_multiply(target[3:], quat_inverse(actual[3:])))
    if error[0] < 0.0:
        error = -error
    return np.r_[target[:3] - actual[:3], quat2axisangle(error)]

def _smoothstep(alpha: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(alpha, dtype=float), 0.0, 1.0)
    return clipped * clipped * (3.0 - 2.0 * clipped)

def _phase_schedule() -> tuple[np.ndarray, np.ndarray]:
    """Frozen 36 s timeline: 1 kHz sample times and phase ids (hold -> recovery)."""
    time = (np.arange(int(round(SIM_DURATION / CONTROL_DT))) + 1.0) * CONTROL_DT
    starts = np.cumsum(np.r_[0.0, np.asarray(PHASE_DURATIONS_S, dtype=float)[:-1]])
    phase = np.full(len(time), len(PHASE_NAMES) - 1, dtype=int)
    for index in range(len(PHASE_NAMES) - 1, -1, -1):
        phase[time <= starts[index] + PHASE_DURATIONS_S[index] + 1e-12] = index
    return time, phase

def _tracking_offsets(elapsed: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """YOZ reference offsets (position / twist / acceleration) for one tracking phase."""
    if kind not in ("circle", "square", "line_y", "line_z", "figure8"):
        raise ValueError(f"unsupported trajectory type: {kind}")
    pose = np.zeros((len(elapsed), 3))
    twist = np.zeros_like(pose)
    acceleration = np.zeros_like(pose)
    omega = 2.0 * np.pi / CIRCLE_PERIOD_S
    angle = omega * elapsed
    if kind == "circle":
        pose[:, 1] = CIRCLE_RADIUS_M * np.sin(angle)
        pose[:, 2] = CIRCLE_RADIUS_M * (np.cos(angle) - 1.0)
        twist[:, 1] = CIRCLE_RADIUS_M * omega * np.cos(angle)
        twist[:, 2] = -CIRCLE_RADIUS_M * omega * np.sin(angle)
        acceleration[:, 1] = -CIRCLE_RADIUS_M * omega**2 * np.sin(angle)
        acceleration[:, 2] = -CIRCLE_RADIUS_M * omega**2 * np.cos(angle)
    elif kind in ("line_y", "line_z"):
        axis = 1 if kind == "line_y" else 2
        pose[:, axis] = LINE_AMPLITUDE_M * np.sin(angle)
        twist[:, axis] = LINE_AMPLITUDE_M * omega * np.cos(angle)
        acceleration[:, axis] = -LINE_AMPLITUDE_M * omega**2 * np.sin(angle)
    elif kind == "figure8":
        pose[:, 1] = FIGURE8_AMPLITUDE_M * np.sin(angle)
        pose[:, 2] = 0.5 * FIGURE8_AMPLITUDE_M * np.sin(2.0 * angle)
        twist[:, 1] = FIGURE8_AMPLITUDE_M * omega * np.cos(angle)
        twist[:, 2] = FIGURE8_AMPLITUDE_M * omega * np.cos(2.0 * angle)
        acceleration[:, 1] = -FIGURE8_AMPLITUDE_M * omega**2 * np.sin(angle)
        acceleration[:, 2] = -2.0 * FIGURE8_AMPLITUDE_M * omega**2 * np.sin(2.0 * angle)
    else:
        corners = np.array([[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [1.0, 1.0]])
        corners = corners * SQUARE_HALF_WIDTH_M
        fraction = (elapsed / CIRCLE_PERIOD_S) % 1.0
        for index, value in enumerate(fraction):
            side = min(int(value * 4.0), 3)
            local = value * 4.0 - side
            pose[index, 1:3] = (1.0 - local) * corners[side] + local * corners[side + 1] - corners[0]
            twist[index, 1:3] = 4.0 * (corners[side + 1] - corners[side]) / CIRCLE_PERIOD_S
    return pose, twist, acceleration

def _build_task_schedule(anchor_pose: np.ndarray, kind: str) -> dict[str, np.ndarray]:
    """Generate the frozen closed-loop task reference from the measured weld pose."""
    time, phase_id = _phase_schedule()
    total = len(time)
    desired_pose = np.full((total, 7), np.nan)
    desired_twist = np.zeros((total, 6))
    desired_acceleration = np.zeros((total, 6))
    anchor = np.asarray(anchor_pose, dtype=float).copy()
    anchor[3:] = normalize_quat_wxyz(anchor[3:])
    active_time = time[ACTIVE_START_INDEX:]
    local_time = active_time - PRECONTROLLER_END_TIME
    offsets_pose = np.zeros((total - ACTIVE_START_INDEX, 3))
    offsets_twist = np.zeros_like(offsets_pose)
    offsets_acceleration = np.zeros_like(offsets_pose)
    phase_unique = phase_id[ACTIVE_START_INDEX:]
    lift_phase = PHASE_NAMES.index("lift")
    lift_duration = PHASE_DURATIONS_S[lift_phase]
    lift_span = active_time[phase_unique == lift_phase]
    lift_end = float(lift_span[-1])
    lift_start = lift_end - lift_duration + CONTROL_DT
    lifted = np.zeros(len(local_time), dtype=bool)
    lifted[active_time > lift_end] = True
    lift_mask = (active_time >= lift_start) & (~lifted)
    if np.any(lift_mask):
        alpha = (active_time[lift_mask] - lift_start) / max(lift_duration - CONTROL_DT, CONTROL_DT)
        offsets_pose[lift_mask, 2] = LIFT_HEIGHT_M * _smoothstep(alpha)
    offsets_pose[lifted, 2] = LIFT_HEIGHT_M
    tracking_phase = PHASE_NAMES.index("circle")
    tracking_mask = phase_unique == tracking_phase
    if np.any(tracking_mask):
        circle_pose, circle_twist, circle_acceleration = _tracking_offsets(
            local_time[tracking_mask] - local_time[tracking_mask][0], kind,
        )
        offsets_pose[tracking_mask] += circle_pose
        offsets_twist[tracking_mask] += circle_twist
        offsets_acceleration[tracking_mask] += circle_acceleration
    desired_pose[ACTIVE_START_INDEX:] = anchor + 0.0
    desired_pose[ACTIVE_START_INDEX:, :3] = anchor[:3] + offsets_pose
    desired_twist[ACTIVE_START_INDEX:, :3] = offsets_twist
    desired_acceleration[ACTIVE_START_INDEX:, :3] = offsets_acceleration
    reference = np.zeros((total, 2, 6))
    window = (time > DISTURBANCE_START_TIME_S) & (time <= DISTURBANCE_END_TIME_S)
    if np.any(window):
        displacement = np.asarray(DISTURBANCE_AMPLITUDE)[None, :] * np.sin(
            2.0 * np.pi * DISTURBANCE_FREQUENCY_HZ * (time[window] - DISTURBANCE_START_TIME_S)
        )[:, None]
        reference[window] = np.repeat(displacement[:, None, :], 2, axis=1)
    return {
        "time": time, "phase_id": phase_id, "desired_pose": desired_pose,
        "desired_twist": desired_twist, "desired_acceleration": desired_acceleration,
        "mount_reference": reference,
    }

def _setup(xml: Path, mismatch: Mapping[str, Any] | None = None,
           existing_env: _StandalonePregraspEnv | None = None) -> dict[str, Any]:
    if existing_env is None:
        model = mujoco.MjModel.from_xml_path(str(xml))
        model.opt.timestep = CONTROL_DT
        data = mujoco.MjData(model)
        nominal_plant_hash = _plant_parameter_hash(model)
        mismatch_records = None
        if mismatch is not None:
            mismatch_records = _apply_plant_mismatch(model, mismatch)
            mujoco.mj_setConst(model, data)
        perturbed_plant_hash = _plant_parameter_hash(model)
    else:
        model, data = existing_env.model, existing_env.data
        nominal_plant_hash = existing_env.nominal_plant_hash
        mismatch_records = existing_env.plant_mismatch_records
        perturbed_plant_hash = existing_env.perturbed_plant_hash
        if _plant_parameter_hash(model) != perturbed_plant_hash:
            raise RuntimeError("live plant parameters changed before V3 takeover")
    arm_dofs = _joint_dofs(model, ARM1_JOINTS + ARM2_JOINTS)
    arm_actuators = np.asarray([
        _id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        for name in ARM1_ACTUATORS + ARM2_ACTUATORS
    ], dtype=int)
    object_joint = _id(model, mujoco.mjtObj.mjOBJ_JOINT, OBJECT_FREEJOINT)
    object_qpos = int(model.jnt_qposadr[object_joint])
    object_dofs = np.arange(int(model.jnt_dofadr[object_joint]), int(model.jnt_dofadr[object_joint]) + 6)
    object_body = _id(model, mujoco.mjtObj.mjOBJ_BODY, OBJECT_BODY)
    site_ids = [_id(model, mujoco.mjtObj.mjOBJ_SITE, name) for name in EEF_SITES]
    equality_ids = [_id(model, mujoco.mjtObj.mjOBJ_EQUALITY, name) for name in GRASP_WELD_EQUALITIES]
    support_id = _id(model, mujoco.mjtObj.mjOBJ_GEOM, SUPPORT_NAME)
    primary_payload_geom = _id(model, mujoco.mjtObj.mjOBJ_GEOM, PAYLOAD_GEOM_NAME)
    payload_geom_ids = np.flatnonzero(np.asarray(model.geom_bodyid) == object_body)
    mount_joints = tuple(
        tuple(_id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in names)
        for names in (MOUNT1_JOINTS, MOUNT2_JOINTS)
    )
    mount_dofs = np.asarray([[int(model.jnt_dofadr[joint]) for joint in joints] for joints in mount_joints])
    mount_qpos = np.asarray([[int(model.jnt_qposadr[joint]) for joint in joints] for joints in mount_joints])
    mount_stiffness = np.asarray(
        [[float(model.jnt_stiffness[joint]) for joint in joints] for joints in mount_joints]
    )
    if not np.allclose(mount_stiffness, np.asarray(MOUNT_STIFFNESS_N_M, dtype=float), rtol=0.0, atol=0.0):
        raise RuntimeError("mount suspension stiffness differs from the frozen V1 protocol value")
    gripper_joints = tuple(_id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in GRIPPER_JOINTS)
    gripper_dofs = np.asarray([int(model.jnt_dofadr[joint]) for joint in gripper_joints])
    gripper_qpos = np.asarray([int(model.jnt_qposadr[joint]) for joint in gripper_joints])
    gripper_actuators = np.asarray([
        _id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in GRIPPER_ACTUATORS
    ], dtype=int)
    return locals()

def _apply_frozen_plant_protocol(
    setup: Mapping[str, Any], index: int, mount_reference: np.ndarray,
) -> np.ndarray:
    """Write the frozen environment-side commands (base hold, gripper close, mount disturbance)."""
    data = setup["data"]
    data.ctrl[:] = 0.0
    torque = (
        GRIPPER_TORQUE_KP * (GRIPPER_CLOSED - np.asarray(data.qpos[setup["gripper_qpos"]]))
        - GRIPPER_TORQUE_KD * np.asarray(data.qvel[setup["gripper_dofs"]])
    )
    data.ctrl[setup["gripper_actuators"]] = torque
    data.qfrc_applied[:] = 0.0
    data.qfrc_applied[setup["mount_dofs"]] = setup["mount_stiffness"] * np.asarray(mount_reference)[index]
    data.xfrc_applied[:] = 0.0
    return torque

def _warning_count(data: mujoco.MjData) -> int:
    return int(sum(int(item.number) for item in data.warning))

def _plant_parameter_hash(model: mujoco.MjModel) -> str:
    values = {name: np.asarray(getattr(model, name)).copy() for name in (
        "body_mass", "body_inertia", "body_ipos", "body_iquat", "dof_damping",
        "dof_frictionloss", "dof_armature", "geom_friction", "eq_data", "eq_solref",
        "eq_solimp", "actuator_gear", "actuator_gainprm", "actuator_biasprm",
    )}
    values["gravity"] = np.asarray(model.opt.gravity).copy()
    values["timestep"] = np.array([model.opt.timestep])
    return _hash_arrays(values)

def _canonical_hash(value: Any) -> str:
    payload = json.dumps(_json_safe(value), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

def _draw_plant_mismatch(seed: int) -> dict[str, Any]:
    """Draw the frozen B8F random arm mismatch samples (plant-side parameters only)."""
    generator = np.random.default_rng(int(seed))
    samples: dict[str, Any] = {}
    for label in PLANT_MISMATCH_BRANCHES:
        scales = generator.uniform(*PLANT_MISMATCH_MASS_SCALE_RANGE, size=(2, 6))
        directions = generator.normal(size=(2, 6, 3))
        directions /= np.linalg.norm(directions, axis=2, keepdims=True)
        magnitudes = generator.uniform(0.0, PLANT_MISMATCH_COM_MAX_M, size=(2, 6))
        samples[label] = {
            "mass_scales": scales, "COM_offsets_m": directions * magnitudes[:, :, None],
            "COM_offset_magnitudes_m": magnitudes,
        }
    return samples

def _fresh_mismatch_seed() -> int:
    """Draw a fresh 48-bit seed for one run (per-run sampling)."""
    return int(secrets.randbits(48))

def plant_mismatch_spec(
    *, enabled: bool, branch: str, seed: int | None = None,
    fresh_seed_per_run: bool = PLANT_MISMATCH_FRESH_SEED_PER_RUN,
) -> dict[str, Any] | None:
    """Resolve the CLI switch into a plant-side mismatch specification.

    ``seed=None`` means "sample once for this run": a fresh seed is drawn unless
    ``fresh_seed_per_run`` is disabled, in which case the frozen reference seed is used.
    Passing an explicit seed reproduces that seed's sample exactly.
    """
    if not enabled:
        return None
    if seed is None:
        seed = _fresh_mismatch_seed() if fresh_seed_per_run else PLANT_MISMATCH_SEED
        seed_source = "per_run_fresh" if fresh_seed_per_run else "frozen_reference"
    else:
        seed_source = "explicit" if int(seed) != PLANT_MISMATCH_SEED else "frozen_reference"
    seed = int(seed)
    samples = _draw_plant_mismatch(seed)
    sample_hash = _canonical_hash(samples)
    if seed == PLANT_MISMATCH_SEED and sample_hash != PLANT_MISMATCH_REFERENCE_SAMPLE_HASH:
        raise RuntimeError("plant mismatch sampling protocol no longer reproduces the frozen B8F samples")
    if branch not in samples:
        raise ValueError(f"unknown mismatch branch {branch}; available: {sorted(samples)}")
    sample = samples[branch]
    return {
        "enabled": True, "seed": seed, "seed_source": seed_source, "branch": str(branch),
        "mass_scale_range": list(PLANT_MISMATCH_MASS_SCALE_RANGE),
        "COM_offset_max_m": PLANT_MISMATCH_COM_MAX_M,
        "sample_set_hash_sha256": sample_hash,
        "reference_sample_set_hash_sha256": PLANT_MISMATCH_REFERENCE_SAMPLE_HASH,
        "uses_reference_samples": seed == PLANT_MISMATCH_SEED,
        "mass_scales": np.asarray(sample["mass_scales"]).copy(),
        "COM_offsets_m": np.asarray(sample["COM_offsets_m"]).copy(),
        "COM_offset_magnitudes_m": np.asarray(sample["COM_offset_magnitudes_m"]).copy(),
    }

def mismatch_spec_hash(mismatch: Mapping[str, Any] | None) -> str:
    """Stable fingerprint of the mismatch actually used (plant parameters only)."""
    if mismatch is None:
        return "disabled"
    return _canonical_hash({
        "seed": int(mismatch["seed"]), "branch": str(mismatch["branch"]),
        "mass_scales": np.asarray(mismatch["mass_scales"]),
        "COM_offsets_m": np.asarray(mismatch["COM_offsets_m"]),
    })

def _apply_plant_mismatch(model: mujoco.MjModel, mismatch: Mapping[str, Any]) -> list[list[dict[str, Any]]]:
    """Apply one frozen mass/COM/inertia sample to the real arm joint-owning bodies."""
    scales = np.asarray(mismatch["mass_scales"], dtype=float).reshape(2, 6)
    offsets = np.asarray(mismatch["COM_offsets_m"], dtype=float).reshape(2, 6, 3)
    if np.any(scales <= 0.0) or not np.all(np.isfinite(offsets)):
        raise ValueError("invalid plant mismatch sample")
    records: list[list[dict[str, Any]]] = []
    for arm, joint_names in enumerate((ARM1_JOINTS, ARM2_JOINTS)):
        arm_records = []
        for link, joint_name in enumerate(joint_names):
            joint_id = _id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
            body_id = int(model.jnt_bodyid[joint_id])
            body_name = str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id))
            base_mass = float(model.body_mass[body_id])
            base_com = np.asarray(model.body_ipos[body_id], dtype=float).copy()
            base_inertia = np.asarray(model.body_inertia[body_id], dtype=float).copy()
            scale = float(scales[arm, link])
            model.body_mass[body_id] = base_mass * scale
            model.body_ipos[body_id] = base_com + offsets[arm, link]
            model.body_inertia[body_id] = base_inertia * scale
            arm_records.append({
                "arm": arm, "active_link_index": link, "joint_name": joint_name,
                "body_id": body_id, "body_name": body_name,
                "base_mass_kg": base_mass, "mass_scale": scale,
                "applied_mass_kg": float(model.body_mass[body_id]),
                "base_COM_m": base_com, "COM_offset_m": offsets[arm, link],
                "applied_COM_m": np.asarray(model.body_ipos[body_id]).copy(),
                "base_COM_frame_principal_inertia_kg_m2": base_inertia,
                "applied_COM_frame_principal_inertia_kg_m2": np.asarray(model.body_inertia[body_id]).copy(),
                "inertia_scale": scale,
            })
        records.append(arm_records)
    return records

class NominalArmBiasProvider:
    """Frozen Pinocchio arm bias driven only by explicit local measurements."""

    def __init__(self, xml: Path, model: mujoco.MjModel) -> None:
        self.arms = tuple(MovingBasePinocchioArm(
            xml, ARM_ROOT_BODIES[index], ARM_JOINT_NAMES[index],
            GRIPPER_ROOT_BODIES[index], EEF_FRAME_OFFSETS[index],
        ) for index in range(2))
        self.root_ids = tuple(_id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in ARM_ROOT_BODIES)
        self.qpos = tuple(np.asarray([
            int(model.jnt_qposadr[_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]) for name in names
        ], dtype=int) for names in ARM_JOINT_NAMES)
        self.dofs = tuple(np.asarray([
            int(model.jnt_dofadr[_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]) for name in names
        ], dtype=int) for names in ARM_JOINT_NAMES)
        records: list[list[dict[str, Any]]] = []
        hash_items: dict[str, np.ndarray] = {}
        for arm_index, arm in enumerate(self.arms):
            arm_records = []
            for link_index, joint_id in enumerate(arm._joint_ids):
                inertia = arm.model.inertias[joint_id]
                name = str(arm.model.names[joint_id])
                arm_records.append({
                    "active_link_index": link_index, "joint_name": name,
                    "base_mass_kg": float(inertia.mass), "mass_scale": 1.0,
                    "applied_mass_kg": float(inertia.mass),
                    "base_COM_m": np.asarray(inertia.lever).copy(),
                    "COM_offset_m": np.zeros(3), "applied_COM_m": np.asarray(inertia.lever).copy(),
                    "COM_frame_rotational_inertia_kg_m2": np.asarray(inertia.inertia).copy(),
                })
                prefix = f"arm{arm_index + 1}_{name}"
                hash_items[f"{prefix}_mass"] = np.array([inertia.mass])
                hash_items[f"{prefix}_COM"] = np.asarray(inertia.lever).copy()
                hash_items[f"{prefix}_Icom"] = np.asarray(inertia.inertia).copy()
            records.append(arm_records)
        self.nominal_parameter_records = records
        self.nominal_parameter_hash_sha256 = _hash_arrays(hash_items)

    def evaluate(self, data: mujoco.MjData) -> np.ndarray:
        values = []
        for arm_index, arm in enumerate(self.arms):
            root = self.root_ids[arm_index]
            evaluation = arm.evaluate(
                np.r_[data.xpos[root], data.xquat[root]], np.zeros(6),
                data.qpos[self.qpos[arm_index]], data.qvel[self.dofs[arm_index]],
            )
            values.append(evaluation.nonlinear_q)
        return np.concatenate(values)

def _v3_controller() -> RBFV3Controller:
    pd = CommonPDConfig(
        np.array([KP_X, KP_Y, KP_Z, KP_RX, KP_RY, KP_RZ]),
        np.array([KD_X, KD_Y, KD_Z, KD_RX, KD_RY, KD_RZ]),
    )
    v3 = V3Config(
        alpha=NTSMC_ALPHA, epsilon=NTSMC_EPSILON,
        error_scale=np.asarray(NTSMC_ERROR_SCALE), lambda1=np.asarray(NTSMC_LAMBDA_1),
        lambda2=np.asarray(NTSMC_LAMBDA_2), kr=np.asarray(NTSMC_KR),
        ks=np.asarray(NTSMC_KS), phi=np.asarray(NTSMC_PHI),
        body_inertia=np.diag(np.asarray(NOMINAL_PAYLOAD_INERTIA_KG_M2)),
        control_dt=CONTROL_DT, reach_cutoff_hz=SELF_REACH_CUTOFF_HZ,
        jacobian_damping=SELF_JACOBIAN_DAMPING,
    )
    return RBFV3Controller(pd, v3)

def _body_twist_world(model: mujoco.MjModel, data: mujoco.MjData, body: int) -> np.ndarray:
    """Return a body's world twist as [linear, angular].

    MuJoCo's Jacobian is evaluated at the arm root and therefore includes the
    actual floating-base/mount motion.  The result is passed to Pinocchio's
    free-flyer conversion, which maps the world project convention to its
    local tangent velocity before evaluating the EEF Jacobian.
    """
    jacobian_position = np.zeros((3, model.nv))
    jacobian_rotation = np.zeros((3, model.nv))
    mujoco.mj_jac(model, data, jacobian_position, jacobian_rotation, data.xpos[body], body)
    return np.r_[jacobian_position @ data.qvel, jacobian_rotation @ data.qvel]

def _local_measurements(
    setup: Mapping[str, Any], bias_provider: NominalArmBiasProvider | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model, data = setup["model"], setup["data"]
    poses = np.asarray([_site_pose(model, data, site) for site in setup["site_ids"]])
    jacobians = np.asarray([
        _site_jacobian(model, data, site, setup["arm_dofs"][6 * arm:6 * (arm + 1)])
        for arm, site in enumerate(setup["site_ids"])
    ])
    qvel = np.asarray(data.qvel[setup["arm_dofs"]]).copy()
    if bias_provider is None:
        raise ValueError("the moving-base Pinocchio arms are required to evaluate complete EEF twists")
    twists = []
    for arm_index, arm in enumerate(bias_provider.arms):
        root = bias_provider.root_ids[arm_index]
        base_twist_world = _body_twist_world(model, data, root)
        evaluation = arm.evaluate(
            np.r_[data.xpos[root], data.xquat[root]], base_twist_world,
            data.qpos[bias_provider.qpos[arm_index]], data.qvel[bias_provider.dofs[arm_index]],
        )
        twists.append(evaluation.eef_twist_world)
    twists = np.asarray(twists)
    return poses, twists, jacobians, qvel

def _eef_desired_poses(object_pose: np.ndarray, grasp_poses: np.ndarray) -> np.ndarray:
    rotation = quat2mat(normalize_quat_wxyz(object_pose[3:]))
    return np.asarray([
        np.r_[object_pose[:3] + rotation @ grasp[:3],
              normalize_quat_wxyz(quat_multiply(object_pose[3:], grasp[3:]))]
        for grasp in grasp_poses
    ])

def _world_wrench_map(
    model: mujoco.MjModel, data: mujoco.MjData, body: int, dofs: np.ndarray,
) -> np.ndarray:
    jacobian_position = np.zeros((3, model.nv))
    jacobian_rotation = np.zeros((3, model.nv))
    mujoco.mj_jac(model, data, jacobian_position, jacobian_rotation, data.xipos[body], body)
    return np.c_[jacobian_position[:, dofs].T, jacobian_rotation[:, dofs].T]

def _physics_sample(setup: Mapping[str, Any]) -> dict[str, Any]:
    model, data = setup["model"], setup["data"]
    object_dofs = setup["object_dofs"]
    dof_to_wrench = np.linalg.inv(_world_wrench_map(model, data, setup["object_body"], object_dofs))
    count = int(data.nefc)
    jacobian = np.asarray(data.efc_J).reshape(-1, model.nv)[:count]
    multipliers = np.asarray(data.efc_force[:count])
    types = np.asarray(data.efc_type[:count], dtype=int)
    ids = np.asarray(data.efc_id[:count], dtype=int)
    equality_type = int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)

    def rows_to_qfrc(rows: np.ndarray) -> np.ndarray:
        return jacobian[rows][:, object_dofs].T @ multipliers[rows] if np.any(rows) else np.zeros(6)

    arm_qfrc = np.asarray([
        rows_to_qfrc((types == equality_type) & (ids == equality_id))
        for equality_id in setup["equality_ids"]
    ])
    payload_geoms = set(np.asarray(setup["payload_geom_ids"], dtype=int).tolist())
    support_contacts = 0
    for contact_index in range(int(data.ncon)):
        contact = data.contact[contact_index]
        first, second = int(contact.geom1), int(contact.geom2)
        if setup["support_id"] in (first, second):
            other = second if first == setup["support_id"] else first
            if other == setup["primary_payload_geom"] and other in payload_geoms:
                support_contacts += 1
    return {
        "com_position": np.asarray(data.xipos[setup["object_body"]]).copy(),
        "arm_wrenches": np.asarray([dof_to_wrench @ value for value in arm_qfrc]),
        "support_contact_count": support_contacts,
    }

def _named_id(model: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
    return _id(model, kind, name)

def _sensor_data(model: mujoco.MjModel, data: mujoco.MjData, sensor_id: int) -> np.ndarray:
    address = int(model.sensor_adr[sensor_id])
    return np.asarray(data.sensordata[address:address + int(model.sensor_dim[sensor_id])]).copy()

def _descendants(model: mujoco.MjModel, root: int) -> np.ndarray:
    result = []
    for body in range(model.nbody):
        current = body
        while current != 0 and current != root:
            current = int(model.body_parentid[current])
        if current == root:
            result.append(body)
    return np.asarray(result, dtype=int)

def _viewer_camera() -> dict[str, Any]:
    return {
        "lookat": np.asarray(VIEW_LOOKAT_M, dtype=float), "distance": VIEW_DISTANCE_M,
        "azimuth": VIEW_AZIMUTH_DEG, "elevation": VIEW_ELEVATION_DEG,
    }

class _StandalonePregraspEnv:
    """Minimal frozen 0--8.5 s plant/IK/computed-torque runtime."""

    BASE_JOINTS = (("base_x", "base_y", "base_yaw"), ("base_x_2", "base_y_2", "base_yaw_2"))
    ARM_JOINTS = (
        tuple(f"joint{i}_left" for i in range(1, 7)),
        tuple(f"joint{i}_left_2" for i in range(1, 7)),
    )
    GRIPPER_JOINTS = ("Left_1_Joint_gripper_left", "Left_1_Joint_gripper_left_2")
    BASE_ACTUATORS = (("act_base_x", "act_base_y", "act_base_yaw"), ("act_base_x_2", "act_base_y_2", "act_base_yaw_2"))
    ARM_ACTUATORS = (
        tuple(f"act_joint{i}_left" for i in range(1, 7)),
        tuple(f"act_joint{i}_left_2" for i in range(1, 7)),
    )
    GRIPPER_ACTUATORS = ("gripper_left", "gripper_left_2")
    ARM_ROOT_BODIES = ("arm_base_link_left", "arm_base_link_left_2")
    GRASP_WELDS = ("grasp_weld_left", "grasp_weld_left_2")
    DEFAULT_ARM_QPOS = np.deg2rad(np.array(PREGRASP_DEFAULT_ARM_QPOS_DEG))
    DEFAULT_BASE_QPOS = tuple(np.array(value) for value in PREGRASP_DEFAULT_BASE_QPOS)

    def __init__(
        self, xml: Path, *, enable_viewer: bool, mismatch: Mapping[str, Any] | None = None,
    ) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.model.opt.timestep = CONTROL_DT
        self.data = mujoco.MjData(self.model)
        self.nominal_plant_hash = _plant_parameter_hash(self.model)
        self.plant_mismatch_records = None
        if mismatch is not None:
            self.plant_mismatch_records = _apply_plant_mismatch(self.model, mismatch)
            mujoco.mj_setConst(self.model, self.data)
        self.perturbed_plant_hash = _plant_parameter_hash(self.model)
        self.joint_names = (
            self.BASE_JOINTS[0] + self.ARM_JOINTS[0] + (self.GRIPPER_JOINTS[0],)
            + self.BASE_JOINTS[1] + self.ARM_JOINTS[1] + (self.GRIPPER_JOINTS[1],)
        )
        self.actuator_names = (
            self.BASE_ACTUATORS[0] + self.ARM_ACTUATORS[0] + (self.GRIPPER_ACTUATORS[0],)
            + self.BASE_ACTUATORS[1] + self.ARM_ACTUATORS[1] + (self.GRIPPER_ACTUATORS[1],)
        )
        self.joint_ids = np.asarray([self._id(mujoco.mjtObj.mjOBJ_JOINT, name) for name in self.joint_names])
        self.actuator_ids = np.asarray([self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in self.actuator_names])
        self.qpos_adrs = self.model.jnt_qposadr[self.joint_ids]
        self.dof_adrs = self.model.jnt_dofadr[self.joint_ids]
        self.arm_joint_ids = tuple(np.asarray([self._id(mujoco.mjtObj.mjOBJ_JOINT, name) for name in names]) for names in self.ARM_JOINTS)
        self.arm_qpos_adrs = tuple(self.model.jnt_qposadr[ids] for ids in self.arm_joint_ids)
        self.arm_actuator_ids = tuple(np.asarray([self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in names]) for names in self.ARM_ACTUATORS)
        self.arm_root_ids = tuple(self._id(mujoco.mjtObj.mjOBJ_BODY, name) for name in self.ARM_ROOT_BODIES)
        self.grasp_weld_ids = np.asarray([self._id(mujoco.mjtObj.mjOBJ_EQUALITY, name) for name in self.GRASP_WELDS])
        self.action = np.concatenate((
            self.DEFAULT_BASE_QPOS[0], self.DEFAULT_ARM_QPOS, [0.0],
            self.DEFAULT_BASE_QPOS[1], self.DEFAULT_ARM_QPOS, [0.0],
        ))
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.qpos_adrs] = self.action
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        self.data.qacc_warmstart[:] = 0.0
        self.data.eq_active[self.grasp_weld_ids] = 0
        self.integral = np.zeros(20)
        self.kp = np.full(20, PREGRASP_KP)
        self.damping_ratio = np.full(20, PREGRASP_DAMPING_RATIO)
        self.damping_ratio[[9, 19]] = PREGRASP_GRIPPER_DAMPING_RATIO
        self.kd = 2.0 * np.sqrt(self.kp) * self.damping_ratio
        self.mass = np.zeros((self.model.nv, self.model.nv))
        mujoco.mj_forward(self.model, self.data)
        self.viewer = mujoco.viewer.launch_passive(self.model, self.data) if enable_viewer else None
        if self.viewer is not None:
            camera = _viewer_camera()
            self.viewer.cam.lookat[:] = camera["lookat"]
            self.viewer.cam.distance = camera["distance"]
            self.viewer.cam.azimuth = camera["azimuth"]
            self.viewer.cam.elevation = camera["elevation"]
        self.step_count = 0

    def _id(self, kind: mujoco.mjtObj, name: str) -> int:
        value = int(mujoco.mj_name2id(self.model, kind, name))
        if value < 0:
            raise KeyError(name)
        return value

    def site_pose(self, name: str) -> np.ndarray:
        site = self._id(mujoco.mjtObj.mjOBJ_SITE, name)
        quaternion = np.zeros(4)
        mujoco.mju_mat2Quat(quaternion, self.data.site_xmat[site])
        return np.r_[self.data.site_xpos[site], quaternion]

    def compute_eef_pose_action(self, poses_world: np.ndarray) -> np.ndarray:
        result = self.action.copy()
        for arm in range(2):
            pose = np.asarray(poses_world[arm], dtype=float)
            root = self.arm_root_ids[arm]
            rotation_world_root = quat2mat(self.data.xquat[root])
            position_root = rotation_world_root.T @ (pose[:3] - self.data.xpos[root])
            rotation_root = rotation_world_root.T @ quat2mat(normalize_quat_wxyz(pose[3:]))
            solutions = rm65_analytical_ik_quat(
                position_root, mat2quat(rotation_root), d6_tcp_m=PREGRASP_IK_TCP_M,
                q_seed=self.data.qpos[self.arm_qpos_adrs[arm]],
            )
            if solutions is None or not len(solutions):
                raise RuntimeError(f"pregrasp IK failed for arm {arm}")
            seed = self.data.qpos[self.arm_qpos_adrs[arm]]
            difference = (solutions - seed + np.pi) % (2.0 * np.pi) - np.pi
            selected = solutions[int(np.argmin(np.linalg.norm(difference, axis=1)))]
            result[(slice(3, 9), slice(13, 19))[arm]] = selected
        return result

    def step(self, target: np.ndarray) -> None:
        target = np.asarray(target, dtype=float).reshape(20)
        qpos = self.data.qpos[self.qpos_adrs]
        qvel = self.data.qvel[self.dof_adrs]
        error = target - qpos
        self.integral += error * CONTROL_DT
        target_acceleration = self.kp * error - self.kd * qvel
        fill_full_mass_matrix(self.model, self.data, self.mass)
        torque = self.mass[np.ix_(self.dof_adrs, self.dof_adrs)] @ target_acceleration
        torque += self.data.qfrc_bias[self.dof_adrs]
        self.data.ctrl[self.actuator_ids] = torque
        self.action = target.copy()
        self.data.qfrc_applied[:] = 0.0
        self.data.xfrc_applied[:] = 0.0
        mujoco.mj_step(self.model, self.data)
        self.step_count += 1
        if self.viewer is not None and self.step_count % 50 == 0:
            self.viewer.sync()

    def close(self) -> None:
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None

def _run_precontroller_from_zero(
    xml: Path, *, enable_viewer: bool, mismatch: Mapping[str, Any] | None = None,
    measurement_adapter_type: type | None = None,
    grasp_targets=None, task_anchor=None,
) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any], _StandalonePregraspEnv]:
    """Simulate the frozen hold/align/close pregrasp protocol with a real controller."""
    env = _StandalonePregraspEnv(xml, enable_viewer=enable_viewer, mismatch=mismatch)
    succeeded = False
    hold_steps = int(round(PHASE_DURATIONS_S[PHASE_NAMES.index("hold")] / CONTROL_DT))
    align_steps = int(round(PHASE_DURATIONS_S[PHASE_NAMES.index("align")] / CONTROL_DT))
    close_steps = int(round(PHASE_DURATIONS_S[PHASE_NAMES.index("close")] / CONTROL_DT))
    qpos_rows: list[np.ndarray] = []
    qvel_rows: list[np.ndarray] = []
    torque_rows: list[np.ndarray] = []
    time_rows: list[float] = []
    object_pose_rows: list[np.ndarray] = []
    object_twist_rows: list[np.ndarray] = []
    eef_pose_rows: list[np.ndarray] = []
    gripper_torque_rows: list[np.ndarray] = []
    try:
        arm_actuators = np.concatenate(env.arm_actuator_ids)
        object_joint = env._id(mujoco.mjtObj.mjOBJ_JOINT, OBJECT_FREEJOINT)
        object_qpos_address = int(env.model.jnt_qposadr[object_joint])
        object_dofs = np.arange(int(env.model.jnt_dofadr[object_joint]),
                                int(env.model.jnt_dofadr[object_joint]) + 6)
        gripper_actuator_ids = np.asarray([env.actuator_ids[9], env.actuator_ids[19]], dtype=int)

        def object_pose() -> np.ndarray:
            return np.asarray(env.data.qpos[object_qpos_address:object_qpos_address + 7]).copy()

        def step_and_record(target: np.ndarray) -> None:
            last_pregrasp = len(time_rows) == ACTIVE_START_INDEX - 1
            if last_pregrasp:
                measurement_q, measurement_dq = env.data.qpos.copy(), env.data.qvel.copy()
                measurement_time = float(env.data.time)
            env.step(target)
            if last_pregrasp:
                # Preserve the final actually completed sensor sample before
                # weld activation's forward overwrites MuJoCo's derived arrays.
                adapter_type = measurement_adapter_type or LocalMeasurementAdapter
                env.local_measurement_adapter = adapter_type(xml)
                env.local_measurement_adapter.collect_local_measurement_packets(
                    env.model, env.data, sample_qpos=measurement_q,
                    sample_qvel=measurement_dq, sample_time=measurement_time)
            time_rows.append(float(env.data.time))
            qpos_rows.append(np.asarray(env.data.qpos).copy())
            qvel_rows.append(np.asarray(env.data.qvel).copy())
            torque_rows.append(np.asarray(env.data.ctrl[arm_actuators]).copy())
            gripper_torque_rows.append(np.asarray(env.data.ctrl[gripper_actuator_ids]).copy())
            object_pose_rows.append(object_pose())
            object_twist_rows.append(np.asarray(env.data.qvel[object_dofs]).copy())
            eef_pose_rows.append(np.asarray([env.site_pose(name) for name in EEF_SITES]))

        hold_action = env.action.copy()
        print(f"V3 from-zero pregrasp: hold {PHASE_DURATIONS_S[0]:.1f} s", flush=True)
        for _ in range(hold_steps):
            step_and_record(hold_action)

        align_target = (np.vstack([env.site_pose(name) for name in GRASP_SITE_NAMES])
                        if grasp_targets is None else np.asarray(grasp_targets).copy())
        align_action = env.compute_eef_pose_action(align_target)
        align_joint_target = np.vstack((align_action[3:9], align_action[13:19]))
        align_joint_start = np.vstack((
            env.data.qpos[env.arm_qpos_adrs[0]].copy(),
            env.data.qpos[env.arm_qpos_adrs[1]].copy(),
        ))
        print(f"V3 from-zero pregrasp: align {PHASE_DURATIONS_S[1]:.1f} s", flush=True)
        for step in range(align_steps):
            phase = float(_smoothstep(np.array([step / max(align_steps - 1, 1)]))[0])
            target = env.action.copy()
            target[3:9] = (1.0 - phase) * align_joint_start[0] + phase * align_joint_target[0]
            target[13:19] = (1.0 - phase) * align_joint_start[1] + phase * align_joint_target[1]
            step_and_record(target)

        print(f"V3 from-zero pregrasp: close {PHASE_DURATIONS_S[2]:.1f} s", flush=True)
        for step in range(close_steps):
            phase = float(_smoothstep(np.array([step / max(close_steps - 1, 1)]))[0])
            target = env.action.copy()
            target[3:9] = align_joint_target[0]
            target[13:19] = align_joint_target[1]
            target[9] = target[19] = (
                (1.0 - phase) * GRIPPER_OPEN + phase * GRIPPER_CLOSED
            )
            step_and_record(target)

        precontroller = {
            "time": np.asarray(time_rows), "qpos": np.asarray(qpos_rows),
            "qvel": np.asarray(qvel_rows), "tau": np.asarray(torque_rows),
            "object_pose": np.asarray(object_pose_rows), "object_twist": np.asarray(object_twist_rows),
            "eef_pose": np.asarray(eef_pose_rows), "gripper_torque": np.asarray(gripper_torque_rows),
        }
        if len(precontroller["time"]) != ACTIVE_START_INDEX:
            raise RuntimeError("from-zero precontroller sample count differs from frozen schedule")
        grasp_errors = np.asarray([
            np.linalg.norm(env.site_pose(name)[:3] - align_target[index][:3])
            for index, name in enumerate(GRASP_SITE_NAMES)
        ])
        finite = bool(np.all(np.isfinite(precontroller["qpos"])) and np.all(np.isfinite(precontroller["qvel"])))
        if not finite or not np.all(grasp_errors < PREGRASP_GRASP_ERROR_LIMIT_M):
            raise RuntimeError(
                f"from-zero pregrasp did not reach the grasp sites: finite={finite}, errors={grasp_errors}"
            )
        env.data.eq_active[env.grasp_weld_ids] = 1
        mujoco.mj_forward(env.model, env.data)
        initial_state: dict[str, Any] = {
            "time": float(env.data.time), "qpos": np.asarray(env.data.qpos).copy(),
            "qvel": np.asarray(env.data.qvel).copy(), "act": np.asarray(env.data.act).copy(),
            "ctrl": np.asarray(env.data.ctrl).copy(),
            "qacc_warmstart": np.asarray(env.data.qacc_warmstart).copy(),
            "eq_active": np.asarray(env.data.eq_active).copy(),
            "previous_tau": precontroller["tau"][-1].copy(),
            "anchor_pose": object_pose() if task_anchor is None else np.asarray(task_anchor).copy(),
            "source": "runtime_from_zero",
        }
        audit = {
            "pass": True, "mode": "from_zero", "controller": "pregrasp computed-torque IK runtime",
            "simulated_step_count": ACTIVE_START_INDEX,
            "simulated_end_time_s": float(env.data.time),
            "grasp_site_position_errors_m": grasp_errors.tolist(),
            "gripper_close_command_rad": GRIPPER_CLOSED,
            "align_joint_target_rad": align_joint_target.tolist(),
            "endpoint_qpos_hash_sha256": _hash_arrays({"qpos": initial_state["qpos"]}),
            "endpoint_qvel_hash_sha256": _hash_arrays({"qvel": initial_state["qvel"]}),
            "weld_activated_after_precontroller": bool(np.all(env.data.eq_active)),
            "finite": finite,
            "plant_mismatch_applied": env.plant_mismatch_records is not None,
            "plant_mismatch_hash_sha256": mismatch_spec_hash(mismatch),
        }
        succeeded = True
        return precontroller, initial_state, audit, env
    finally:
        if not succeeded:
            env.close()

class CausalAccelerationEstimator:
    """One-step causal finite-difference estimator for audit and hardware design."""

    def __init__(self, dt: float = CONTROL_DT) -> None:
        self.dt = float(dt)
        if not np.isfinite(self.dt) or self.dt <= 0.0:
            raise ValueError("causal acceleration dt must be positive and finite")
        self._previous: tuple[np.ndarray, np.ndarray] | None = None

    def update(self, joint_velocity: Sequence[float], base_twist_world: Sequence[float]) -> tuple[np.ndarray, np.ndarray, bool]:
        dq = np.asarray(joint_velocity, dtype=float).reshape(6).copy()
        twist = np.asarray(base_twist_world, dtype=float).reshape(6).copy()
        if not np.isfinite(np.r_[dq, twist]).all():
            raise ValueError("causal acceleration input must be finite")
        if self._previous is None:
            joint_acceleration = np.zeros(6)
            base_acceleration = np.zeros(6)
            initialized = False
        else:
            old_dq, old_twist = self._previous
            joint_acceleration = (dq - old_dq) / self.dt
            # Both samples are world-aligned project twists.  The explicit
            # difference avoids mixing a body-frame angular rate with a world
            # linear rate; no future sample or zero-phase filter is used.
            base_acceleration = (twist - old_twist) / self.dt
            initialized = True
        self._previous = (dq, twist)
        return joint_acceleration, base_acceleration, initialized


class LocalMeasurementAdapter:
    """Simulation-only acquisition boundary for each arm's completed sample.

    This is the only Observer-related object allowed to read plant MjData.
    Its body acceleration channels are explicit additional sensor proxies.
    """

    def __init__(self, xml: Path) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.model.opt.timestep = CONTROL_DT
        self.force_ids = [_named_id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
                          for name in ("F_eef_left", "F_eef_left_2")]
        self.torque_ids = [_named_id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
                           for name in ("T_eef_left", "T_eef_left_2")]
        self.wrench_sites = [_named_id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)
                             for name in ("eef_left_wrench", "eef_left_wrench_2")]
        self.eef_sites = [_named_id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)
                          for name in EEF_SITES]
        self.equality_ids = [_named_id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, name)
                             for name in GRASP_WELD_EQUALITIES]
        self.subtree_ids = [_descendants(self.model, int(self.model.site_bodyid[site]))
                            for site in self.wrench_sites]
        self.root_ids = [_named_id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
                         for name in ARM_ROOT_BODIES]
        self.joint_ids = [np.asarray([_named_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
                                      for name in names], dtype=int)
                          for names in (ARM1_JOINTS, ARM2_JOINTS)]
        self.dof_adrs = [np.asarray(self.model.jnt_dofadr[ids], dtype=int)
                         for ids in self.joint_ids]
        self.qpos_adrs = [np.asarray(self.model.jnt_qposadr[ids], dtype=int)
                          for ids in self.joint_ids]
        self.local_joint_ids = [np.asarray([j for j in range(self.model.njnt)
            if int(self.model.jnt_bodyid[j]) in _descendants(self.model, root)], dtype=int)
            for root in self.root_ids]
        self._causal = [CausalAccelerationEstimator() for _ in range(2)]
        self.model_hash = _plant_parameter_hash(self.model)
        self.estimate_count = 0
        self.last_packets: tuple[LocalMeasurementPacket, ...] | None = None

    @staticmethod
    def _body_twist_world(model: mujoco.MjModel, data: mujoco.MjData, body_id: int) -> np.ndarray:
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body_id, velocity, 0)
        linear_at_origin = velocity[3:] + np.cross(velocity[:3], data.xpos[body_id]-data.xipos[body_id])
        return np.r_[linear_at_origin, velocity[:3]]

    def collect_local_measurement_packets(
        self, plant_model: mujoco.MjModel, plant_data: mujoco.MjData,
        *, sample_qpos=None, sample_qvel=None, sample_time=None,
    ) -> tuple[LocalMeasurementPacket, LocalMeasurementPacket]:
        """Read one completed sample into two arm-owned immutable packets."""
        packets = []
        qpos = plant_data.qpos if sample_qpos is None else sample_qpos
        qvel = plant_data.qvel if sample_qvel is None else sample_qvel
        sample_time = float(plant_data.time) if sample_time is None else float(sample_time)
        for arm in range(2):
            force_id = _named_id(plant_model, mujoco.mjtObj.mjOBJ_SENSOR,
                                 ("F_eef_left", "F_eef_left_2")[arm])
            torque_id = _named_id(plant_model, mujoco.mjtObj.mjOBJ_SENSOR,
                                  ("T_eef_left", "T_eef_left_2")[arm])
            wrench_site = _named_id(plant_model, mujoco.mjtObj.mjOBJ_SITE,
                                    ("eef_left_wrench", "eef_left_wrench_2")[arm])
            eef_site = _named_id(plant_model, mujoco.mjtObj.mjOBJ_SITE, EEF_SITES[arm])
            root = _named_id(plant_model, mujoco.mjtObj.mjOBJ_BODY, ARM_ROOT_BODIES[arm])
            joint_q = np.asarray(qpos[self.qpos_adrs[arm]], dtype=float).copy()
            joint_dq = np.asarray(qvel[self.dof_adrs[arm]], dtype=float).copy()
            base_pose = np.r_[plant_data.xpos[root], plant_data.xquat[root]].astype(float)
            base_twist = self._body_twist_world(plant_model, plant_data, root)
            causal_qdd, causal_base_acc, _ = self._causal[arm].update(joint_dq, base_twist)
            body_ids = self.subtree_ids[arm]
            positions, rotations, velocities, accelerations = [], [], [], []
            for body_id in body_ids:
                body_id = int(body_id)
                velocity = np.zeros(6)
                acceleration = np.zeros(6)
                mujoco.mj_objectVelocity(plant_model, plant_data, mujoco.mjtObj.mjOBJ_BODY,
                                          body_id, velocity, 0)
                mujoco.mj_objectAcceleration(plant_model, plant_data, mujoco.mjtObj.mjOBJ_BODY,
                                              body_id, acceleration, 0)
                positions.append(np.asarray(plant_data.xipos[body_id], dtype=float).copy())
                rotations.append(np.asarray(plant_data.ximat[body_id], dtype=float).reshape(3, 3).copy())
                velocities.append(velocity.copy())
                accelerations.append(acceleration.copy())
            packets.append(LocalMeasurementPacket(
                arm=arm, timestamp=sample_time, sample_available_time=float(plant_data.time),
                local_joint_position=qpos[self.model.jnt_qposadr[self.local_joint_ids[arm]]],
                local_joint_velocity=qvel[self.model.jnt_dofadr[self.local_joint_ids[arm]]],
                sensor_wrench=np.r_[_sensor_data(plant_model, plant_data, force_id),
                                    _sensor_data(plant_model, plant_data, torque_id)],
                sensor_position_world=np.asarray(plant_data.site_xpos[wrench_site], dtype=float),
                sensor_rotation_world=np.asarray(plant_data.site_xmat[wrench_site], dtype=float).reshape(3, 3),
                eef_position_world=np.asarray(plant_data.site_xpos[eef_site], dtype=float),
                eef_rotation_world=np.asarray(plant_data.site_xmat[eef_site], dtype=float).reshape(3, 3),
                weld_torque_scale=float(self.model.eq_data[self.equality_ids[arm], 10]),
                body_ids=np.asarray(body_ids, dtype=int),
                body_positions_world=np.asarray(positions), body_rotations_world=np.asarray(rotations),
                body_velocities_world=np.asarray(velocities), body_accelerations_world=np.asarray(accelerations),
                joint_position=joint_q, joint_velocity=joint_dq,
                joint_acceleration_causal=causal_qdd,
                base_pose_world=base_pose, base_twist_world=base_twist,
                base_acceleration_causal=causal_base_acc,
                acceleration_source=LOCAL_ACCELERATION_SOURCE,
            ))
        self.last_packets = tuple(packets)
        return self.last_packets

class NominalWrenchEstimator:
    """Packet-only Newton--Euler observer; owns no MjData or solver state."""

    def __init__(self, xml: Path) -> None:
        model = mujoco.MjModel.from_xml_path(str(xml))
        model.opt.timestep = CONTROL_DT
        self.model_hash = _plant_parameter_hash(model)
        self.estimate_count = 0
        self._body_ids = []
        local_models = []
        for arm, name in enumerate(("eef_left_wrench", "eef_left_wrench_2")):
            site = _named_id(model, mujoco.mjtObj.mjOBJ_SITE, name)
            body_ids = tuple(_descendants(model, int(model.site_bodyid[site])))
            self._body_ids.append(np.asarray(body_ids))
            local_models.append(LocalNominalInertia(
                arm=arm, body_ids=body_ids,
                mass=tuple(float(model.body_mass[i]) for i in body_ids),
                principal_inertia=tuple(tuple(float(v) for v in model.body_inertia[i]) for i in body_ids)))
        self.local_models = tuple(local_models)

    def estimate_arm(self, packet: LocalMeasurementPacket) -> np.ndarray:
        """One arm's formal interface: one local sample plus fixed inertias."""
        if not isinstance(packet, LocalMeasurementPacket):
            raise TypeError("estimate_arm requires a LocalMeasurementPacket")
        if not np.array_equal(packet.body_ids, self._body_ids[packet.arm]):
            raise ValueError("packet distal subtree does not belong to this arm")
        distal = distal_subtree_dynamics_wrench_from_measurement(self.local_models[packet.arm], packet)
        torque_map = site_weld_torque_multiplier_to_physical_map_world(
            packet.sensor_rotation_world, packet.eef_rotation_world, packet.weld_torque_scale)
        wrench = estimate_eef_contact_wrench_world(
            raw_sensor_wrench=packet.sensor_wrench,
            sensor_rotation_world=packet.sensor_rotation_world,
            sensor_position_world=packet.sensor_position_world,
            eef_position_world=packet.eef_position_world,
            distal_dynamics_wrench_at_eef_world=distal,
            contact_torque_map_world=torque_map)
        if not np.isfinite(wrench).all():
            raise FloatingPointError("local physical observer produced non-finite wrench")
        return wrench

    def estimate(self, packets: Sequence[LocalMeasurementPacket]) -> np.ndarray:
        """Batch wrapper; no information is exchanged between estimate_arm calls."""
        if (not isinstance(packets, (tuple, list)) or len(packets) != 2
                or any(not isinstance(p, LocalMeasurementPacket) for p in packets)
                or {p.arm for p in packets} != {0, 1}):
            raise TypeError("estimate requires one LocalMeasurementPacket per arm")
        wrenches = np.empty((2, 6))
        for packet in packets:
            wrenches[packet.arm] = self.estimate_arm(packet)
        self.estimate_count += 1
        return wrenches


def _validate_rbf_v3_configuration(configuration: Mapping[str, Any]) -> None:
    if float(configuration["dt"]) != RBF_DT or float(configuration["sigma"]) != RBF_SIGMA:
        raise ValueError("RBF-V3 update period or leakage differs from frozen top-of-file values")
    if bool(configuration["initial_weights_zero"]) != RBF_INITIAL_WEIGHTS_ZERO:
        raise ValueError("RBF-V3 initial weights must be zero")
    if len(configuration["arms"]) != 2:
        raise ValueError("RBF-V3 requires two frozen local arm configurations")
    for index, arm in enumerate(configuration["arms"]):
        for key, expected in (("ks", RBF_KS_PER_ARM[index]),
                              ("kb", RBF_KB_PER_ARM[index]),
                              ("boundary_layer", RBF_PHI_PER_ARM[index])):
            if not np.array_equal(np.asarray(arm[key]), np.asarray(expected)):
                raise ValueError(f"RBF-V3 {key} changed on arm {index + 1}")
        for key, expected in (("gamma", RBF_GAMMA_PER_ARM[index]),
                              ("projection_radius", RBF_PROJECTION_RADIUS_PER_ARM[index])):
            if not np.array_equal(np.asarray([arm[key][block] for block in RBF_BLOCK_ORDER]),
                                  np.asarray(expected)):
                raise ValueError(f"RBF-V3 {key} changed on arm {index + 1}")

def _phase_b_controllers(configuration: Mapping[str, Any]) -> list[RBFV3LocalArm]:
    if len(configuration["arms"]) != 2 or not configuration.get("initial_weights_zero"):
        raise ValueError("invalid frozen PHASE-B configuration")
    controllers = []
    for arm in configuration["arms"]:
        normalizers = {name: FrozenTanhNormalizer(item["center"], item["scale"])
                       for name, item in arm["normalizers"].items()}
        blocks = {name: RBFBlock(item["centers"], item["widths"])
                  for name, item in arm["blocks"].items()}
        controllers.append(RBFV3LocalArm(LocalArmResidualConfig(
            normalizers=normalizers, blocks=blocks, gamma=arm["gamma"],
            projection_radius=arm["projection_radius"], kv=np.asarray(arm["ks"]),
            kb=np.asarray(arm["kb"]), boundary_layer=np.asarray(arm["boundary_layer"]),
            sigma=float(configuration["sigma"]), dt=float(configuration["dt"]),
            virtual_reference_kappa=float(configuration.get("virtual_reference_kappa", 0.0)),
        )))
    return controllers
