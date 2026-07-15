import argparse
from pathlib import Path
import sys

import numpy as np


# =========================
# Demo args / default config
# =========================
DEFAULT_SHOW = True  # 是否打开 MuJoCo 可视化窗口
DEFAULT_CONTROL_DT = 0.01  # 控制周期，单位秒
DEFAULT_PHYSICS_TIMESTEP = None  # 物理仿真的内部步长，None 表示使用 XML 默认值
DEFAULT_XML_PATH = Path(__file__).resolve().parents[1] / "developsuit/assets/robots/mobile_robot.xml"  # 双机器人 XML 路径
DEFAULT_TERRAIN_COLLISION_MODE = None  # 普通XML保持原有接触；改用lunar XML时可设为flat或lunar
DEFAULT_SEED = None  # reset 时使用的随机种子，None 表示不固定随机性

DEFAULT_PRINT_INTERVAL = 100  # 每隔多少个控制步打印一次状态
DEFAULT_STEP4_VERBOSE_STEPS = 20  # 第四阶段开始时逐步打印日志的控制步数，用于观察切换瞬间趋势
DEFAULT_HOLD_STEPS = 200  # 第一阶段保持机械臂和底盘完全不动的控制步数
DEFAULT_ALIGN_STEPS = 1000  # 第二阶段让两个机械臂末端对齐物体抓持点的控制步数
DEFAULT_CLOSE_STEPS = 500  # 第三阶段保持机械臂不动并用夹爪关节角控制抓紧的控制步数
DEFAULT_PRE_WELD_IMPEDANCE_STEPS = 500  # 第四阶段未启用weld时使用内力阻抗控制机械臂的控制步数
DEFAULT_PRE_WELD_RESIDUAL_TORQUE_SCALE = 1.0  # 第四阶段阻抗控制器residual力矩缩放，1表示完全由阻抗控制器接管机械臂
DEFAULT_LIFT_STEPS = 1000  # 第五阶段保持夹爪关节角控制并抬升机械臂末端的控制步数
DEFAULT_DISTURBANCE_STEPS = 1000  # 第六阶段保持末端世界系目标不变并给安装座加位置扰动的控制步数
DEFAULT_INTERNAL_FORCE_STEPS = 1000  # 第七阶段使用内力阻抗控制机械臂的控制步数
DEFAULT_LIFT_HEIGHT = 0.1  # 第五阶段目标末端位置相对step3结束位置沿世界z轴上移的距离，单位m
DEFAULT_STEP7_OBJECT_VELOCITY = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # 第七阶段物体期望速度，前三维m/s，后三维rad/s
DEFAULT_STEP7_DESIRED_INTERNAL_WRENCH_MODE = "current"  # 第七阶段期望内力模式，current表示用当前内力使F_Ie为0，zero表示期望内力为0
DEFAULT_GRASP_SITE_1 = "grasp_on_object_1"  # 机器人1末端要对齐的 transport_object 抓持点 site 名
DEFAULT_GRASP_SITE_2 = "grasp_on_object_2"  # 机器人2末端要对齐的 transport_object 抓持点 site 名
DEFAULT_GRIPPER_CLOSE_QPOS = -0.91  # 夹爪抓紧时的主动关节角目标，XML关节范围为[-0.91,0]
DEFAULT_ENABLE_GRASP_WELD = True  # step4阻抗预接管后是否启用末端与物体抓持点的刚性weld
DEFAULT_MAX_ARM_JOINT_SPEED = 0.2  # 机械臂关节角速度上限，单位 rad/s，用于限制每个控制步的最大关节角变化
DEFAULT_IK_REPLAN_INTERVAL = 10  # 第二阶段中每隔多少个控制步重新计算一次 IK，1 表示每步重算
DEFAULT_STEP5_IK_REPLAN_INTERVAL = 1  # 第六阶段中每隔多少个控制步根据当前基座扰动重新计算一次 IK
DEFAULT_DISTURBANCE_MODE = "sine"  # 第六阶段安装座扰动模式，可选 none/sine/white_noise
DEFAULT_MOUNT_POSITION_LIMITS = [0.03, 0.03, 0.03, 0.15, 0.15, 0.15]  # 安装座位置扰动裁剪范围，前三维单位m，后三维单位rad
DEFAULT_SINE_DISTURBANCE_AMPLITUDE = [0.001, 0.001, 0.002, 0.01, 0.01, 0.02]  # 定频位置扰动幅值，前三维单位m，后三维单位rad，顺序dx,dy,dz,roll,pitch,yaw
DEFAULT_SINE_DISTURBANCE_FREQUENCY = 2.0  # 定频震动频率，单位Hz
DEFAULT_SINE_DISTURBANCE_PHASE = 0.0  # 定频震动初始相位，单位rad
DEFAULT_WHITE_NOISE_DISTURBANCE_MEAN = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # 白噪音位置扰动均值，前三维单位m，后三维单位rad
DEFAULT_WHITE_NOISE_DISTURBANCE_STD = [0.0005, 0.0005, 0.001, 0.005, 0.005, 0.01]  # 白噪音位置扰动标准差，前三维单位m，后三维单位rad
DEFAULT_WRENCH_PLOT_PATH = "fig/mobile_robot_eef_wrench.png"  # step3~5末端世界系wrench曲线保存路径
DEFAULT_MOUNT_DISTURBANCE_PLOT_PATH = "fig/mobile_robot_mount_disturbance.png"  # step5安装座位置扰动曲线保存路径
DEFAULT_SHOW_WRENCH_PLOT = False  # 仿真结束后是否弹出matplotlib图窗

DEFAULT_KP = None  # 20维底盘/机械臂/夹爪 PD 控制比例增益，None 表示使用环境默认值
DEFAULT_DAMPING_RATIO = None  # 20维底盘/机械臂/夹爪阻尼比，控制器由kp和阻尼比计算kd
DEFAULT_GRIPPER_KP = None  # 夹爪主动关节单独kp，None 表示使用环境默认硬夹爪增益
DEFAULT_GRIPPER_DAMPING_RATIO = None  # 夹爪主动关节单独阻尼比，None 表示使用环境默认硬夹爪阻尼比
DEFAULT_KI = None  # 20维底盘/机械臂/夹爪积分增益，None 表示使用环境默认值
DEFAULT_EFFORT_LIMITS = None  # 20维电机力矩限幅，None 表示使用环境默认值
DEFAULT_OBJECT_QPOS = None  # 被运输物体初始位姿 x,y,z,qw,qx,qy,qz，None 表示使用 XML 初始值

DEFAULT_STEP4_CONTROLLER = "rbf"  # 第四阶段默认用RBF控制器做预览，但实际仍由use_si_feedback=False走稳定task_space_pd分支
DEFAULT_STEP4_USE_SI_FEEDBACK = True  # 第四阶段是否启用论文s_i反馈，False时走稳定task_space_pd分支
DEFAULT_STEP4_USE_JOINT_HOLD_BASELINE = False  # 第四阶段是否在论文力矩外叠加关节保持基线力矩
DEFAULT_STEP7_USE_SI_FEEDBACK = True  # 第七阶段是否启用论文s_i反馈
DEFAULT_STEP7_USE_JOINT_HOLD_BASELINE = True  # 第七阶段是否在论文力矩外叠加关节保持基线力矩
DEFAULT_INTERNAL_FORCE_COUPLING_GAIN = 1.0  # 论文s_i交叉耦合积分项l_3增益，可为标量或2维
DEFAULT_IMPEDANCE_SI_FEEDBACK_GAIN = [2.0, 2.0, 2.0, 2.0, 2.0, 2.0]  # 论文rho_dot_d=J^dagger(dx_c-Lambda*s_i)中的Lambda对角增益
DEFAULT_IMPEDANCE_Z_DAMPING_K1 = 20.0  # 论文k_i=k1+k2||F_I||中的常数阻尼增益k1
DEFAULT_IMPEDANCE_Z_DAMPING_K2 = 0.0  # 论文k_i=k1+k2||F_I||中随内力范数变化的阻尼增益k2
DEFAULT_IMPEDANCE_USE_INTERNAL_WRENCH_TORQUE = False  # 是否启用论文J_sigma^T F_I内力项进入实际控制
DEFAULT_IMPEDANCE_USE_MODEL_COMPENSATION = False  # 是否启用当前旧控制器中的mj_inverse模型补偿项进入实际控制
DEFAULT_IMPEDANCE_USE_BIAS_COMPENSATION = True  # 论文/RBF分支是否额外加MuJoCo qfrc_bias偏置补偿
DEFAULT_IMPEDANCE_USE_TASK_PD_BASELINE = True  # 论文/RBF分支是否叠加稳定task_space_pd基线力矩
DEFAULT_RBF_USE_COMPENSATION = True  # 使用rbf控制器时是否启用论文RBF鲁棒补偿项
DEFAULT_RBF_USE_INTERNAL_WRENCH_TORQUE = False  # 使用rbf控制器时是否启用J_sigma^T F_I内力项
DEFAULT_RBF_NUM_CENTERS = 64  # RBF基函数中心数量
DEFAULT_RBF_CENTER_RANGE = 1.0  # RBF随机中心采样范围，作用于归一化后的24维输入
DEFAULT_RBF_WIDTH = 4.0  # RBF高斯核宽度
DEFAULT_RBF_INPUT_SCALE = [3.14] * 6 + [1.0] * 6 + [1.0] * 6 + [10.0] * 6  # RBF输入归一化尺度，依次为q,qdot,rho_dot_d,rho_ddot_d
DEFAULT_RBF_THETA_INIT = 1.0  # 论文theta_hat初值
DEFAULT_RBF_THETA_MIN = 0.0  # theta_hat下界
DEFAULT_RBF_THETA_MAX = 100.0  # theta_hat上界
DEFAULT_RBF_ADAPTATION_GAIN = 5.0  # theta_hat自适应律增益
DEFAULT_RBF_LEAK = 1.0  # theta_hat自适应律泄漏项系数
DEFAULT_RBF_VARRHO = 0.1  # 论文varrho(t)初值，用于避免RBF鲁棒项分母奇异
DEFAULT_RBF_VARRHO_DECAY = 0.0  # varrho(t)指数衰减率，0表示不衰减
DEFAULT_RBF_VARRHO_MIN = 1e-3  # varrho(t)下界
DEFAULT_RBF_TORQUE_LIMIT = 10.0  # RBF补偿力矩逐关节限幅，单位N*m
DEFAULT_RBF_SEED = 0  # RBF随机中心种子

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from developsuit.envs.env import PiBotEnv
from developsuit.controllers.imp_rbf_controller import (
    SingleArmImpedanceTorqueController as RBFSingleArmImpedanceTorqueController,
)
from developsuit.utils.transform_utils import axisangle2quat, normalize_quat_wxyz, quat_multiply


def _float_list(value):
    if value is None:
        return None
    return [float(item) for item in value.split(",") if item.strip()]


def _bool_arg(value):
    if isinstance(value, bool):
        return value
    lowered = str(value).strip().lower()
    if lowered in ("1", "true", "yes", "y", "on"):
        return True
    if lowered in ("0", "false", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean value, got {value!r}")


def parse_args():
    parser = argparse.ArgumentParser(description="Smoke test for developsuit.envs.env.PiBotEnv.")
    parser.add_argument("--show", action="store_true", default=DEFAULT_SHOW, help="Open the MuJoCo passive viewer.")
    parser.add_argument("--dt", type=float, default=DEFAULT_CONTROL_DT, help="Control timestep.")
    parser.add_argument("--physics-timestep", type=float, default=DEFAULT_PHYSICS_TIMESTEP, help="Override XML physics timestep.")
    parser.add_argument("--xml-path", type=str, default=str(DEFAULT_XML_PATH), help="Path to the mobile_robot.xml file.")
    parser.add_argument("--terrain-collision-mode", choices=("flat", "lunar"), default=DEFAULT_TERRAIN_COLLISION_MODE, help="Use with lunar XML: flat renders hfield over hidden flat contact; lunar collides with the hfield.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed used by env.reset().")
    parser.add_argument("--print-interval", type=int, default=DEFAULT_PRINT_INTERVAL, help="Status print interval in control steps.")
    parser.add_argument("--step4-verbose-steps", type=int, default=DEFAULT_STEP4_VERBOSE_STEPS, help="Print every step for the first N step-4 control steps.")
    parser.add_argument("--hold-steps", type=int, default=DEFAULT_HOLD_STEPS, help="Control steps to keep the initial action unchanged.")
    parser.add_argument("--align-steps", type=int, default=DEFAULT_ALIGN_STEPS, help="Control steps to track the object grasp sites with both end-effectors.")
    parser.add_argument("--close-steps", type=int, default=DEFAULT_CLOSE_STEPS, help="Control steps to keep arms still and close both grippers.")
    parser.add_argument("--pre-weld-impedance-steps", type=int, default=DEFAULT_PRE_WELD_IMPEDANCE_STEPS, help="Control steps to use arm impedance control before activating grasp welds.")
    parser.add_argument("--pre-weld-residual-torque-scale", type=float, default=DEFAULT_PRE_WELD_RESIDUAL_TORQUE_SCALE, help="Scale applied to the impedance residual arm torque during step 4.")
    parser.add_argument("--lift-steps", type=int, default=DEFAULT_LIFT_STEPS, help="Control steps to keep force grasping and lift both end-effectors.")
    parser.add_argument("--disturbance-steps", type=int, default=DEFAULT_DISTURBANCE_STEPS, help="Control steps to hold end-effector poses while applying mount position disturbance.")
    parser.add_argument("--internal-force-steps", type=int, default=DEFAULT_INTERNAL_FORCE_STEPS, help="Control steps to use internal-force impedance arm torque control.")
    parser.add_argument("--lift-height", type=float, default=DEFAULT_LIFT_HEIGHT, help="World-frame z lift height in meters after force grasping.")
    parser.add_argument("--step7-object-velocity", type=_float_list, default=DEFAULT_STEP7_OBJECT_VELOCITY, help="3-D or 6-D desired object velocity during step 7.")
    parser.add_argument("--step7-desired-internal-wrench-mode", type=str, choices=("current", "zero"), default=DEFAULT_STEP7_DESIRED_INTERNAL_WRENCH_MODE, help="Desired internal wrench mode during step 7.")
    parser.add_argument("--grasp-site-1", type=str, default=DEFAULT_GRASP_SITE_1, help="Object grasp site tracked by robot 1 end-effector.")
    parser.add_argument("--grasp-site-2", type=str, default=DEFAULT_GRASP_SITE_2, help="Object grasp site tracked by robot 2 end-effector.")
    parser.add_argument("--gripper-close-qpos", type=float, default=DEFAULT_GRIPPER_CLOSE_QPOS, help="Target active gripper joint qpos for direct joint-position grasping.")
    parser.add_argument("--disable-grasp-weld", dest="enable_grasp_weld", action="store_false", default=DEFAULT_ENABLE_GRASP_WELD, help="Do not activate rigid welds between end-effectors and object after step 4.")
    parser.add_argument("--max-arm-joint-speed", type=float, default=DEFAULT_MAX_ARM_JOINT_SPEED, help="Maximum arm joint speed in rad/s for IK target tracking.")
    parser.add_argument("--ik-replan-interval", type=int, default=DEFAULT_IK_REPLAN_INTERVAL, help="Recompute IK every N align control steps; 1 means every step.")
    parser.add_argument("--step5-ik-replan-interval", type=int, default=DEFAULT_STEP5_IK_REPLAN_INTERVAL, help="Recompute IK every N step-5 control steps after applying mount position disturbance.")
    parser.add_argument("--disturbance-mode", type=str, choices=("none", "sine", "white_noise"), default=DEFAULT_DISTURBANCE_MODE, help="Step 6 mount disturbance mode.")
    parser.add_argument("--sine-disturbance-amplitude", type=_float_list, default=DEFAULT_SINE_DISTURBANCE_AMPLITUDE, help="Scalar, 6-D, or 12-D sine position disturbance amplitude: dx,dy,dz,roll,pitch,yaw.")
    parser.add_argument("--sine-disturbance-frequency", type=float, default=DEFAULT_SINE_DISTURBANCE_FREQUENCY, help="Sine disturbance frequency in Hz.")
    parser.add_argument("--sine-disturbance-phase", type=float, default=DEFAULT_SINE_DISTURBANCE_PHASE, help="Sine disturbance phase in rad.")
    parser.add_argument("--white-noise-disturbance-mean", type=_float_list, default=DEFAULT_WHITE_NOISE_DISTURBANCE_MEAN, help="Scalar, 6-D, or 12-D white-noise position disturbance mean.")
    parser.add_argument("--white-noise-disturbance-std", type=_float_list, default=DEFAULT_WHITE_NOISE_DISTURBANCE_STD, help="Scalar, 6-D, or 12-D white-noise position disturbance std.")
    parser.add_argument("--wrench-plot-path", type=str, default=DEFAULT_WRENCH_PLOT_PATH, help="Path to save the step 3-5 world-frame end-effector wrench plot.")
    parser.add_argument("--mount-disturbance-plot-path", type=str, default=DEFAULT_MOUNT_DISTURBANCE_PLOT_PATH, help="Path to save the step-5 mount position disturbance plot.")
    parser.add_argument("--show-wrench-plot", action="store_true", default=DEFAULT_SHOW_WRENCH_PLOT, help="Show the wrench plot window after simulation.")
    parser.add_argument("--kp", type=_float_list, default=DEFAULT_KP, help="Scalar or comma-separated 20-D PD kp.")
    parser.add_argument("--damping-ratio", type=_float_list, default=DEFAULT_DAMPING_RATIO, help="Scalar or comma-separated 20-D damping ratio.")
    parser.add_argument("--gripper-kp", type=float, default=DEFAULT_GRIPPER_KP, help="Override active gripper joint kp only.")
    parser.add_argument("--gripper-damping-ratio", type=float, default=DEFAULT_GRIPPER_DAMPING_RATIO, help="Override active gripper joint damping ratio only.")
    parser.add_argument("--ki", type=_float_list, default=DEFAULT_KI, help="Scalar or comma-separated 20-D integral gain.")
    parser.add_argument("--effort-limits", type=_float_list, default=DEFAULT_EFFORT_LIMITS, help="Scalar or comma-separated 20-D torque limits.")
    parser.add_argument("--object-qpos", type=_float_list, default=DEFAULT_OBJECT_QPOS, help="Comma-separated initial object qpos: x,y,z,qw,qx,qy,qz.")
    parser.add_argument("--step4-controller", type=str, choices=("old", "rbf"), default=DEFAULT_STEP4_CONTROLLER, help="Arm torque controller used in step 4.")
    parser.add_argument("--step4-use-si-feedback", type=_bool_arg, default=DEFAULT_STEP4_USE_SI_FEEDBACK, help="Whether step 4 uses paper s_i feedback.")
    parser.add_argument("--step4-use-joint-hold-baseline", type=_bool_arg, default=DEFAULT_STEP4_USE_JOINT_HOLD_BASELINE, help="Whether step 4 adds the joint-hold baseline torque.")
    parser.add_argument("--step7-use-si-feedback", type=_bool_arg, default=DEFAULT_STEP7_USE_SI_FEEDBACK, help="Whether step 7 uses paper s_i feedback.")
    parser.add_argument("--step7-use-joint-hold-baseline", type=_bool_arg, default=DEFAULT_STEP7_USE_JOINT_HOLD_BASELINE, help="Whether step 7 adds the joint-hold baseline torque.")
    parser.add_argument("--internal-force-coupling-gain", type=_float_list, default=DEFAULT_INTERNAL_FORCE_COUPLING_GAIN, help="Scalar or 2-D l3 gain for the paper s_i coupling integral.")
    parser.add_argument("--impedance-si-feedback-gain", type=_float_list, default=DEFAULT_IMPEDANCE_SI_FEEDBACK_GAIN, help="Scalar or 6-D Lambda gain used in rho_dot_d = J^dagger(dx_c - Lambda*s_i).")
    parser.add_argument("--impedance-z-damping-k1", type=float, default=DEFAULT_IMPEDANCE_Z_DAMPING_K1, help="Constant z damping gain for the impedance arm controller.")
    parser.add_argument("--impedance-z-damping-k2", type=float, default=DEFAULT_IMPEDANCE_Z_DAMPING_K2, help="Internal-wrench-dependent z damping gain for the impedance arm controller.")
    parser.add_argument("--impedance-use-internal-wrench-torque", type=_bool_arg, default=DEFAULT_IMPEDANCE_USE_INTERNAL_WRENCH_TORQUE, help="Whether the old paper controller applies J^T F_I torque.")
    parser.add_argument("--impedance-use-model-compensation", type=_bool_arg, default=DEFAULT_IMPEDANCE_USE_MODEL_COMPENSATION, help="Whether the old paper controller applies mj_inverse model compensation.")
    parser.add_argument("--impedance-use-bias-compensation", type=_bool_arg, default=DEFAULT_IMPEDANCE_USE_BIAS_COMPENSATION, help="Whether the paper/RBF branch adds MuJoCo qfrc_bias compensation.")
    parser.add_argument("--impedance-use-task-pd-baseline", type=_bool_arg, default=DEFAULT_IMPEDANCE_USE_TASK_PD_BASELINE, help="Whether the paper/RBF branch adds the stable task-space PD torque baseline.")
    parser.add_argument("--rbf-use-compensation", type=_bool_arg, default=DEFAULT_RBF_USE_COMPENSATION, help="Whether the RBF controller applies the adaptive RBF robust term.")
    parser.add_argument("--rbf-use-internal-wrench-torque", type=_bool_arg, default=DEFAULT_RBF_USE_INTERNAL_WRENCH_TORQUE, help="Whether the RBF controller applies J^T F_I torque.")
    parser.add_argument("--rbf-num-centers", type=int, default=DEFAULT_RBF_NUM_CENTERS, help="Number of RBF centers.")
    parser.add_argument("--rbf-center-range", type=float, default=DEFAULT_RBF_CENTER_RANGE, help="Uniform random RBF center range for normalized input.")
    parser.add_argument("--rbf-width", type=float, default=DEFAULT_RBF_WIDTH, help="RBF Gaussian width.")
    parser.add_argument("--rbf-input-scale", type=_float_list, default=DEFAULT_RBF_INPUT_SCALE, help="Scalar or 24-D RBF input scale.")
    parser.add_argument("--rbf-theta-init", type=float, default=DEFAULT_RBF_THETA_INIT, help="Initial theta_hat for the RBF robust bound.")
    parser.add_argument("--rbf-theta-min", type=float, default=DEFAULT_RBF_THETA_MIN, help="Minimum theta_hat.")
    parser.add_argument("--rbf-theta-max", type=float, default=DEFAULT_RBF_THETA_MAX, help="Maximum theta_hat.")
    parser.add_argument("--rbf-adaptation-gain", type=float, default=DEFAULT_RBF_ADAPTATION_GAIN, help="RBF theta_hat adaptation gain.")
    parser.add_argument("--rbf-leak", type=float, default=DEFAULT_RBF_LEAK, help="RBF theta_hat leakage coefficient.")
    parser.add_argument("--rbf-varrho", type=float, default=DEFAULT_RBF_VARRHO, help="Initial varrho(t) for the RBF robust term.")
    parser.add_argument("--rbf-varrho-decay", type=float, default=DEFAULT_RBF_VARRHO_DECAY, help="Exponential decay rate for varrho(t).")
    parser.add_argument("--rbf-varrho-min", type=float, default=DEFAULT_RBF_VARRHO_MIN, help="Minimum varrho(t).")
    parser.add_argument("--rbf-torque-limit", type=_float_list, default=DEFAULT_RBF_TORQUE_LIMIT, help="Scalar or 6-D RBF compensation torque limit.")
    parser.add_argument("--rbf-seed", type=int, default=DEFAULT_RBF_SEED, help="Random seed for RBF centers.")
    args = parser.parse_args()
    if args.dt <= 0.0:
        parser.error("--dt must be > 0")
    if args.print_interval < 1:
        parser.error("--print-interval must be >= 1")
    if args.step4_verbose_steps < 0:
        parser.error("--step4-verbose-steps must be >= 0")
    if args.hold_steps < 0:
        parser.error("--hold-steps must be >= 0")
    if args.align_steps < 0:
        parser.error("--align-steps must be >= 0")
    if args.close_steps < 0:
        parser.error("--close-steps must be >= 0")
    if args.pre_weld_impedance_steps < 0:
        parser.error("--pre-weld-impedance-steps must be >= 0")
    if args.pre_weld_residual_torque_scale < 0.0:
        parser.error("--pre-weld-residual-torque-scale must be >= 0")
    if args.lift_steps < 0:
        parser.error("--lift-steps must be >= 0")
    if args.disturbance_steps < 0:
        parser.error("--disturbance-steps must be >= 0")
    if args.internal_force_steps < 0:
        parser.error("--internal-force-steps must be >= 0")
    if args.hold_steps + args.align_steps + args.close_steps + args.pre_weld_impedance_steps + args.lift_steps + args.disturbance_steps + args.internal_force_steps < 1:
        parser.error("--hold-steps + --align-steps + --close-steps + --pre-weld-impedance-steps + --lift-steps + --disturbance-steps + --internal-force-steps must be >= 1")
    if not -0.91 <= args.gripper_close_qpos <= 0.0:
        parser.error("--gripper-close-qpos must be in XML joint range [-0.91, 0]")
    if args.lift_height < 0.0:
        parser.error("--lift-height must be >= 0")
    if args.max_arm_joint_speed <= 0.0:
        parser.error("--max-arm-joint-speed must be > 0")
    if args.ik_replan_interval < 1:
        parser.error("--ik-replan-interval must be >= 1")
    if args.step5_ik_replan_interval < 1:
        parser.error("--step5-ik-replan-interval must be >= 1")
    if args.sine_disturbance_frequency < 0.0:
        parser.error("--sine-disturbance-frequency must be >= 0")
    if args.gripper_kp is not None and args.gripper_kp <= 0.0:
        parser.error("--gripper-kp must be > 0")
    if args.gripper_damping_ratio is not None and args.gripper_damping_ratio < 0.0:
        parser.error("--gripper-damping-ratio must be >= 0")
    if args.object_qpos is not None and len(args.object_qpos) != 7:
        parser.error("--object-qpos must have 7 values: x,y,z,qw,qx,qy,qz")
    if args.impedance_z_damping_k1 < 0.0:
        parser.error("--impedance-z-damping-k1 must be >= 0")
    if args.impedance_z_damping_k2 < 0.0:
        parser.error("--impedance-z-damping-k2 must be >= 0")
    if args.internal_force_coupling_gain is not None and len(np.asarray(args.internal_force_coupling_gain, dtype=np.float64).reshape(-1)) not in (1, 2):
        parser.error("--internal-force-coupling-gain must have 1 or 2 values")
    if args.impedance_si_feedback_gain is not None and len(np.asarray(args.impedance_si_feedback_gain, dtype=np.float64).reshape(-1)) not in (1, 6):
        parser.error("--impedance-si-feedback-gain must have 1 or 6 values")
    if args.rbf_num_centers <= 0:
        parser.error("--rbf-num-centers must be > 0")
    if args.rbf_center_range < 0.0:
        parser.error("--rbf-center-range must be >= 0")
    if args.rbf_width <= 0.0:
        parser.error("--rbf-width must be > 0")
    if args.rbf_theta_min < 0.0:
        parser.error("--rbf-theta-min must be >= 0")
    if args.rbf_theta_max < args.rbf_theta_min:
        parser.error("--rbf-theta-max must be >= --rbf-theta-min")
    if not args.rbf_theta_min <= args.rbf_theta_init <= args.rbf_theta_max:
        parser.error("--rbf-theta-init must be within [--rbf-theta-min, --rbf-theta-max]")
    if args.rbf_adaptation_gain < 0.0:
        parser.error("--rbf-adaptation-gain must be >= 0")
    if args.rbf_leak < 0.0:
        parser.error("--rbf-leak must be >= 0")
    if args.rbf_varrho <= 0.0:
        parser.error("--rbf-varrho must be > 0")
    if args.rbf_varrho_decay < 0.0:
        parser.error("--rbf-varrho-decay must be >= 0")
    if args.rbf_varrho_min <= 0.0:
        parser.error("--rbf-varrho-min must be > 0")
    if args.rbf_input_scale is not None and len(np.asarray(args.rbf_input_scale, dtype=np.float64).reshape(-1)) not in (1, 24):
        parser.error("--rbf-input-scale must have 1 or 24 values")
    if args.rbf_input_scale is not None and np.any(np.abs(np.asarray(args.rbf_input_scale, dtype=np.float64).reshape(-1)) < 1e-12):
        parser.error("--rbf-input-scale must not contain zero")
    if args.rbf_torque_limit is not None and len(np.asarray(args.rbf_torque_limit, dtype=np.float64).reshape(-1)) not in (1, 6):
        parser.error("--rbf-torque-limit must have 1 or 6 values")
    if args.rbf_torque_limit is not None and np.any(np.asarray(args.rbf_torque_limit, dtype=np.float64).reshape(-1) < 0.0):
        parser.error("--rbf-torque-limit must be >= 0")
    if args.step7_object_velocity is not None and len(args.step7_object_velocity) not in (3, 6):
        parser.error("--step7-object-velocity must have 3 or 6 values")
    for name in (
        "sine_disturbance_amplitude",
        "white_noise_disturbance_mean",
        "white_noise_disturbance_std",
    ):
        value = getattr(args, name)
        if value is not None and len(value) not in (1, 6, 12):
            parser.error(f"--{name.replace('_', '-')} must have 1, 6, or 12 values")
    if np.any(np.asarray(args.white_noise_disturbance_std, dtype=np.float64) < 0.0):
        parser.error("--white-noise-disturbance-std must be >= 0")
    return args


def build_env_config(args):
    config = {}
    if args.physics_timestep is not None:
        config["physics_timestep"] = args.physics_timestep
    if args.kp is not None:
        config["kp"] = args.kp[0] if len(args.kp) == 1 else args.kp
    if args.damping_ratio is not None:
        config["damping_ratio"] = args.damping_ratio[0] if len(args.damping_ratio) == 1 else args.damping_ratio
    if args.gripper_kp is not None:
        config["gripper_kp"] = args.gripper_kp
    if args.gripper_damping_ratio is not None:
        config["gripper_damping_ratio"] = args.gripper_damping_ratio
    if args.ki is not None:
        config["ki"] = args.ki[0] if len(args.ki) == 1 else args.ki
    if args.effort_limits is not None:
        config["effort_limits"] = args.effort_limits[0] if len(args.effort_limits) == 1 else args.effort_limits
    if args.object_qpos is not None:
        config["object_init_qpos"] = args.object_qpos
    if args.internal_force_coupling_gain is not None:
        config["internal_force_coupling_gain"] = (
            args.internal_force_coupling_gain[0]
            if isinstance(args.internal_force_coupling_gain, list) and len(args.internal_force_coupling_gain) == 1
            else args.internal_force_coupling_gain
        )
    config["impedance_arm_controller"] = {
        "si_feedback_gain": (
            args.impedance_si_feedback_gain[0]
            if isinstance(args.impedance_si_feedback_gain, list) and len(args.impedance_si_feedback_gain) == 1
            else args.impedance_si_feedback_gain
        ),
        "z_damping_k1": args.impedance_z_damping_k1,
        "z_damping_k2": args.impedance_z_damping_k2,
        "use_internal_wrench_torque": args.impedance_use_internal_wrench_torque,
        "use_model_compensation": args.impedance_use_model_compensation,
        "use_bias_compensation": args.impedance_use_bias_compensation,
        "use_task_pd_baseline": args.impedance_use_task_pd_baseline,
    }
    return config


def make_rbf_impedance_arm_controllers(env, args):
    rbf_config = {
        "si_feedback_gain": (
            args.impedance_si_feedback_gain[0]
            if isinstance(args.impedance_si_feedback_gain, list) and len(args.impedance_si_feedback_gain) == 1
            else args.impedance_si_feedback_gain
        ),
        "z_damping_k1": args.impedance_z_damping_k1,
        "z_damping_k2": args.impedance_z_damping_k2,
        "use_internal_wrench_torque": args.rbf_use_internal_wrench_torque,
        "use_model_compensation": False,
        "use_bias_compensation": args.impedance_use_bias_compensation,
        "use_task_pd_baseline": args.impedance_use_task_pd_baseline,
        "use_rbf_compensation": args.rbf_use_compensation,
        "rbf_num_centers": args.rbf_num_centers,
        "rbf_center_range": args.rbf_center_range,
        "rbf_width": args.rbf_width,
        "rbf_input_scale": (
            args.rbf_input_scale[0]
            if isinstance(args.rbf_input_scale, list) and len(args.rbf_input_scale) == 1
            else args.rbf_input_scale
        ),
        "rbf_theta_init": args.rbf_theta_init,
        "rbf_theta_min": args.rbf_theta_min,
        "rbf_theta_max": args.rbf_theta_max,
        "rbf_adaptation_gain": args.rbf_adaptation_gain,
        "rbf_leak": args.rbf_leak,
        "rbf_varrho": args.rbf_varrho,
        "rbf_varrho_decay": args.rbf_varrho_decay,
        "rbf_varrho_min": args.rbf_varrho_min,
        "rbf_torque_limit": (
            args.rbf_torque_limit[0]
            if isinstance(args.rbf_torque_limit, list) and len(args.rbf_torque_limit) == 1
            else args.rbf_torque_limit
        ),
        "rbf_seed": args.rbf_seed,
    }
    return [
        RBFSingleArmImpedanceTorqueController(
            model=env.model,
            data=env.data,
            arm_joint_ids=arm_joint_ids,
            arm_actuator_ids=arm_actuator_ids,
            eef_site_id=env.eef_site_ids[robot_id],
            arm_base_body_id=env.arm_base_body_ids[robot_id],
            timestep=env.timestep_control,
            **rbf_config,
        )
        for robot_id, (arm_joint_ids, arm_actuator_ids) in enumerate(
            (
                (env.arm1_joint_ids, env.arm1_actuator_ids),
                (env.arm2_joint_ids, env.arm2_actuator_ids),
            )
        )
    ]


def make_arm_joint_trajectory(current_action, target_action, max_joint_speed, dt):
    start_action = np.asarray(current_action, dtype=np.float64).copy()
    target_action = np.asarray(target_action, dtype=np.float64)
    max_step = float(max_joint_speed) * float(dt)
    arm_slices = (slice(3, 9), slice(13, 19))
    deltas = []

    for arm_slice in arm_slices:
        current_qpos = start_action[arm_slice]
        target_qpos = target_action[arm_slice]
        deltas.append((target_qpos - current_qpos + np.pi) % (2.0 * np.pi) - np.pi)

    max_delta = max(float(np.max(np.abs(delta))) for delta in deltas)
    num_waypoints = max(1, int(np.ceil(max_delta / max_step)))
    trajectory = []

    for waypoint_id in range(1, num_waypoints + 1):
        ratio = waypoint_id / num_waypoints
        waypoint = start_action.copy()
        for arm_slice, delta in zip(arm_slices, deltas):
            waypoint[arm_slice] = start_action[arm_slice] + ratio * delta
        trajectory.append(waypoint)

    return trajectory


def get_arm_joint_error(env, action):
    target_q = np.vstack([action[3:9], action[13:19]])
    current_q = np.vstack([env.arm_qpos_left, env.arm_qpos_left_2])
    err = (target_q - current_q + np.pi) % (2.0 * np.pi) - np.pi
    return err, np.linalg.norm(err, axis=1), np.max(np.abs(err), axis=1)


def tracking_torque_power(tracking, torque_key, z_key="z"):
    z = np.asarray(tracking.get(z_key, np.zeros(6)), dtype=np.float64).reshape(6)
    torque = np.asarray(tracking.get(torque_key, np.zeros(6)), dtype=np.float64).reshape(6)
    return float(np.dot(z, torque))


def tracking_torque_power_pair(trackings, torque_key, z_key="z"):
    return np.array([
        tracking_torque_power(tracking, torque_key, z_key=z_key)
        for tracking in trackings
    ], dtype=np.float64)


def tracking_array_torque_power_pair(trackings, torques, z_key="z"):
    torques = np.asarray(torques, dtype=np.float64).reshape(2, 6)
    return np.array([
        float(np.dot(np.asarray(tracking.get(z_key, np.zeros(6)), dtype=np.float64).reshape(6), torques[robot_id]))
        for robot_id, tracking in enumerate(trackings)
    ], dtype=np.float64)


def coerce_mount_position_offset(value, name):
    offset = np.asarray(value, dtype=np.float64).reshape(-1)
    if offset.size == 1:
        return np.full((2, 6), float(offset[0]), dtype=np.float64)
    if offset.size == 6:
        return np.tile(offset.reshape(1, 6), (2, 1))
    if offset.size == 12:
        return offset.reshape(2, 6)
    raise ValueError(f"{name} must be scalar, 6-D, or 12-D, got {offset.size} values")


def clip_mount_position_offset(offset):
    limits = np.tile(np.asarray(DEFAULT_MOUNT_POSITION_LIMITS, dtype=np.float64).reshape(1, 6), (2, 1))
    return np.clip(offset, -limits, limits)


def coerce_twist6(value, name):
    twist = np.asarray(value, dtype=np.float64).reshape(-1)
    if twist.size == 3:
        return np.concatenate([twist, np.zeros(3, dtype=np.float64)])
    if twist.size == 6:
        return twist.copy()
    raise ValueError(f"{name} must have 3 or 6 values, got {twist.size}")


def integrate_pose_world(pose, twist, dt):
    pose = np.asarray(pose, dtype=np.float64).reshape(7).copy()
    twist = coerce_twist6(twist, "twist")
    pose[:3] += twist[:3] * dt
    delta_quat = axisangle2quat(twist[3:6] * dt)
    pose[3:7] = normalize_quat_wxyz(quat_multiply(delta_quat, pose[3:7]))
    return pose


def make_step5_mount_position_offset(args, disturbance_step, rng):
    if args.disturbance_mode == "none":
        return np.zeros((2, 6), dtype=np.float64)

    if args.disturbance_mode == "sine":
        amplitude = coerce_mount_position_offset(args.sine_disturbance_amplitude, "sine_disturbance_amplitude")
        t = disturbance_step * args.dt
        phase = 2.0 * np.pi * args.sine_disturbance_frequency * t + args.sine_disturbance_phase
        return clip_mount_position_offset(amplitude * np.sin(phase))

    if args.disturbance_mode == "white_noise":
        mean = coerce_mount_position_offset(args.white_noise_disturbance_mean, "white_noise_disturbance_mean")
        std = coerce_mount_position_offset(args.white_noise_disturbance_std, "white_noise_disturbance_std")
        return clip_mount_position_offset(mean + rng.normal(size=(2, 6)) * std)

    raise ValueError(f"unsupported disturbance mode: {args.disturbance_mode}")


def append_eef_wrench_sample(wrench_log, phase_name, phase_step, info, env):
    wrench_log["time"].append(float(info["time"]))
    wrench_log["phase"].append(phase_name)
    wrench_log["phase_step"].append(int(phase_step))
    wrench_log["wrench_world"].append(env.eef_wrench_world.copy())


def append_mount_disturbance_sample(mount_log, disturbance_step, info, env, nominal_mount_qpos, target_offset):
    actual_offset = env.mount_qpos - nominal_mount_qpos
    mount_log["time"].append(float(info["time"]))
    mount_log["step"].append(int(disturbance_step))
    mount_log["target_offset"].append(np.asarray(target_offset, dtype=np.float64).copy())
    mount_log["actual_offset"].append(actual_offset.copy())
    mount_log["tracking_error"].append(actual_offset - target_offset)


def plot_eef_wrench_log(wrench_log, output_path=None, show=False):
    if not wrench_log["time"]:
        print("No step 3-5 wrench samples were recorded; skip wrench plot.")
        return

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skip wrench plot.")
        return

    time = np.asarray(wrench_log["time"], dtype=np.float64)
    phase = np.asarray(wrench_log["phase"], dtype=object)
    wrench = np.asarray(wrench_log["wrench_world"], dtype=np.float64)
    component_names = ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz")
    robot_names = ("robot1", "robot2")

    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
    for robot_id, robot_name in enumerate(robot_names):
        force_ax = axes[robot_id, 0]
        torque_ax = axes[robot_id, 1]
        for axis_id in range(3):
            force_ax.plot(time, wrench[:, robot_id, axis_id], label=component_names[axis_id])
            torque_ax.plot(time, wrench[:, robot_id, axis_id + 3], label=component_names[axis_id + 3])

        force_ax.set_title(f"{robot_name} force in world frame")
        force_ax.set_ylabel("Force [N]")
        force_ax.grid(True)
        force_ax.legend(loc="best")

        torque_ax.set_title(f"{robot_name} torque in world frame")
        torque_ax.set_ylabel("Torque [N*m]")
        torque_ax.grid(True)
        torque_ax.legend(loc="best")

    for boundary_idx in np.flatnonzero(phase[1:] != phase[:-1]) + 1:
        boundary_time = time[boundary_idx]
        boundary_phase = phase[boundary_idx]
        for ax in axes.flat:
            ax.axvline(boundary_time, color="k", linestyle="--", linewidth=0.8, alpha=0.5)
        axes[0, 0].text(
            boundary_time,
            1.02,
            boundary_phase,
            transform=axes[0, 0].get_xaxis_transform(),
            rotation=30,
            va="bottom",
            ha="left",
        )

    axes[-1, 0].set_xlabel("Time [s]")
    axes[-1, 1].set_xlabel("Time [s]")
    fig.suptitle("Step 3-5 end-effector wrench in world frame")
    fig.tight_layout()

    if output_path:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_file, dpi=150)
        print(f"Saved wrench plot to {output_file}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_mount_disturbance_log(mount_log, output_path=None, show=False):
    if not mount_log["time"]:
        print("No step-5 mount disturbance samples were recorded; skip mount disturbance plot.")
        return

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skip mount disturbance plot.")
        return

    time = np.asarray(mount_log["time"], dtype=np.float64)
    target = np.asarray(mount_log["target_offset"], dtype=np.float64)
    actual = np.asarray(mount_log["actual_offset"], dtype=np.float64)
    error = np.asarray(mount_log["tracking_error"], dtype=np.float64)
    trans_names = ("dx", "dy", "dz")
    rot_names = ("roll", "pitch", "yaw")
    robot_names = ("robot1", "robot2")

    fig, axes = plt.subplots(3, 2, figsize=(14, 10), sharex=True)
    for robot_id, robot_name in enumerate(robot_names):
        trans_ax = axes[0, robot_id]
        rot_ax = axes[1, robot_id]
        err_ax = axes[2, robot_id]

        for axis_id, name in enumerate(trans_names):
            trans_ax.plot(time, target[:, robot_id, axis_id], "--", label=f"{name} target")
            trans_ax.plot(time, actual[:, robot_id, axis_id], label=f"{name} actual")
        trans_ax.set_title(f"{robot_name} mount translation disturbance")
        trans_ax.set_ylabel("Translation [m]")
        trans_ax.grid(True)
        trans_ax.legend(loc="best", fontsize=8)

        for axis_id, name in enumerate(rot_names, start=3):
            rot_ax.plot(time, target[:, robot_id, axis_id], "--", label=f"{name} target")
            rot_ax.plot(time, actual[:, robot_id, axis_id], label=f"{name} actual")
        rot_ax.set_title(f"{robot_name} mount rotation disturbance")
        rot_ax.set_ylabel("Rotation [rad]")
        rot_ax.grid(True)
        rot_ax.legend(loc="best", fontsize=8)

        trans_err = np.linalg.norm(error[:, robot_id, :3], axis=1)
        rot_err = np.linalg.norm(error[:, robot_id, 3:6], axis=1)
        err_ax.plot(time, trans_err, label="translation error norm")
        err_ax.plot(time, rot_err, label="rotation error norm")
        err_ax.set_title(f"{robot_name} prescription tracking error")
        err_ax.set_ylabel("Error norm")
        err_ax.set_xlabel("Time [s]")
        err_ax.grid(True)
        err_ax.legend(loc="best", fontsize=8)

    fig.suptitle("Step 6 prescribed mount position disturbance")
    fig.tight_layout()

    if output_path:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_file, dpi=150)
        print(f"Saved mount disturbance plot to {output_file}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def main():
    args = parse_args()
    config = build_env_config(args)
    rng = np.random.default_rng(args.seed)
    wrench_log = {"time": [], "phase": [], "phase_step": [], "wrench_world": []}
    mount_disturbance_log = {
        "time": [],
        "step": [],
        "target_offset": [],
        "actual_offset": [],
        "tracking_error": [],
    }

    env = PiBotEnv(
        show_mode="show" if args.show else "no_show",
        timestep_control=args.dt,
        config=config,
        xml_path=args.xml_path,
        terrain_collision_mode=args.terrain_collision_mode,
    )
    try:
        reset_options = {}
        if args.object_qpos is not None:
            reset_options["object_qpos"] = args.object_qpos
        env.reset(seed=args.seed, options=reset_options)
        action = env.initial_action.copy()
        site_names = (args.grasp_site_1, args.grasp_site_2)

        print("Action dimension:", env.num_actions)
        print("Action names:")
        for i, name in enumerate(env.joint_names):
            print(f"  {i:02d}: {name}")
        print("Initial object pose [x y z qw qx qy qz]:", env.object_pose)
        print(
            "Task schedule: "
            f"hold_steps={args.hold_steps}, "
            f"align_steps={args.align_steps}, "
            f"close_steps={args.close_steps}, "
            f"pre_weld_impedance_steps={args.pre_weld_impedance_steps}, "
            f"lift_steps={args.lift_steps}, "
            f"disturbance_steps={args.disturbance_steps}, "
            f"internal_force_steps={args.internal_force_steps}"
        )
        print(f"Grasp target sites: robot1->{site_names[0]}, robot2->{site_names[1]}")
        print(f"Max arm joint speed: {args.max_arm_joint_speed} rad/s")
        print(f"Gripper close target qpos: {args.gripper_close_qpos} rad")
        print(f"Enable grasp weld after step 4: {args.enable_grasp_weld}")
        print(f"Step 4 residual torque scale: {args.pre_weld_residual_torque_scale}")
        print(f"Step 4 controller: {args.step4_controller}")
        print(f"Step 4 use s_i feedback: {args.step4_use_si_feedback}")
        print(f"Step 4 use joint hold baseline: {args.step4_use_joint_hold_baseline}")
        print(f"Step 7 use s_i feedback: {args.step7_use_si_feedback}")
        print(f"Step 7 use joint hold baseline: {args.step7_use_joint_hold_baseline}")
        print(f"Internal force coupling gain l3: {args.internal_force_coupling_gain}")
        print(f"Impedance s_i feedback gain Lambda: {args.impedance_si_feedback_gain}")
        print(f"Impedance z damping k1: {args.impedance_z_damping_k1}")
        print(f"Impedance z damping k2: {args.impedance_z_damping_k2}")
        print(f"Impedance use J^T F_I torque: {args.impedance_use_internal_wrench_torque}")
        print(f"Impedance use mj_inverse model compensation: {args.impedance_use_model_compensation}")
        print(f"RBF use compensation: {args.rbf_use_compensation}")
        print(f"RBF use J^T F_I torque: {args.rbf_use_internal_wrench_torque}")
        print(f"RBF centers/width: {args.rbf_num_centers}/{args.rbf_width}")
        print(f"RBF theta init/min/max: {args.rbf_theta_init}/{args.rbf_theta_min}/{args.rbf_theta_max}")
        print(f"RBF adaptation gain/leak: {args.rbf_adaptation_gain}/{args.rbf_leak}")
        print(f"RBF varrho/decay/min: {args.rbf_varrho}/{args.rbf_varrho_decay}/{args.rbf_varrho_min}")
        print(f"RBF torque limit: {args.rbf_torque_limit}")
        print(f"Gripper kp override: {args.gripper_kp}")
        print(f"Gripper damping ratio override: {args.gripper_damping_ratio}")
        print(f"Lift height: {args.lift_height} m")
        print(f"IK replan interval: {args.ik_replan_interval} control steps")
        print(f"Step 6 IK replan interval: {args.step5_ik_replan_interval} control steps")
        print(f"Step 6 position disturbance mode: {args.disturbance_mode}")
        print(f"Step 7 desired object velocity: {args.step7_object_velocity}")
        print(f"Step 7 desired internal wrench mode: {args.step7_desired_internal_wrench_mode}")
        print(f"Sine position disturbance amplitude: {args.sine_disturbance_amplitude}")
        print(f"Sine disturbance frequency: {args.sine_disturbance_frequency} Hz")
        print(f"Sine disturbance phase: {args.sine_disturbance_phase} rad")
        print(f"White-noise position disturbance mean: {args.white_noise_disturbance_mean}")
        print(f"White-noise position disturbance std: {args.white_noise_disturbance_std}")
        print(f"Wrench plot path: {args.wrench_plot_path}")
        print(f"Mount disturbance plot path: {args.mount_disturbance_plot_path}")
        print(f"Show wrench plot: {args.show_wrench_plot}")
        print(f"Step 4 verbose first steps: {args.step4_verbose_steps}")

        global_step = 0
        target_action = action.copy()
        arm_joint_trajectory = []
        trajectory_index = 0
        last_ik_replan_align_step = None
        last_planned_waypoints = 0

        # =========================
        # Step 1: 保持初始姿态不动
        # =========================
        phase_name = "hold"
        for hold_step in range(args.hold_steps):
            info = env.step({})
            global_step += 1

        # =========================
        # Step 2: 机械臂末端对齐物体抓持点
        # =========================
        phase_name = "align"
        for align_step in range(args.align_steps):
            if align_step == 0 or align_step % args.ik_replan_interval == 0:
                target_poses = env.site_poses(site_names)
                q_seeds = np.vstack([action[3:9], action[13:19]])
                target_action = env.compute_eef_pose_action(target_poses, q_seeds=q_seeds)
                arm_joint_trajectory = make_arm_joint_trajectory(
                    action,
                    target_action,
                    args.max_arm_joint_speed,
                    env.timestep_control,
                )
                trajectory_index = 0
                last_ik_replan_align_step = align_step
                last_planned_waypoints = len(arm_joint_trajectory)

            if trajectory_index < len(arm_joint_trajectory):
                action = arm_joint_trajectory[trajectory_index].copy()
                trajectory_index += 1
            else:
                action = target_action.copy()

            info = env.step({
                "arm": {
                    "mode": "joint",
                    "target": np.vstack([action[3:9], action[13:19]]),
                }
            })
            global_step += 1

        # =========================
        # Step 3: 保持机械臂不动并用夹爪关节角抓紧
        # =========================
        phase_name = "joint_grasp"
        action[9] = args.gripper_close_qpos
        action[19] = args.gripper_close_qpos
        for close_step in range(args.close_steps):
            info = env.step({
                "gripper": {
                    "mode": "position",
                    "target": [args.gripper_close_qpos, args.gripper_close_qpos],
                }
            })
            append_eef_wrench_sample(wrench_log, phase_name, close_step, info, env)
            global_step += 1

        # =========================
        # Step 4: 不启用weld，先用内力阻抗控制器接管机械臂
        # =========================
        phase_name = "pre_weld_internal_force_impedance"
        env.set_grasp_welds(False)
        original_impedance_arm_torque_controllers = None
        if args.step4_controller == "rbf":
            original_impedance_arm_torque_controllers = env.impedance_arm_torque_controllers
            env.impedance_arm_torque_controllers = make_rbf_impedance_arm_controllers(env, args)
            env.reset_internal_force_control()
        step4_desired_object_pose = env.object_pose.copy()
        step4_desired_object_twist = np.zeros(6, dtype=np.float64)
        step4_initial_base_qpos = env.base_qpos.copy()
        print(f"Step 4 pre-weld desired object pose: {step4_desired_object_pose}")
        print(f"Step 4 controller mode: {args.step4_controller}")

        for pre_weld_step in range(args.pre_weld_impedance_steps):
            step4_desired_internal_wrench = env.internal_wrench_world.copy()
            info = env.step({
                "arm": {
                    "mode": "internal_force_impedance",
                    "desired_object_pose": step4_desired_object_pose,
                    "desired_object_twist": step4_desired_object_twist,
                    "desired_internal_wrench": step4_desired_internal_wrench,
                    "use_joint_hold_baseline": args.step4_use_joint_hold_baseline,
                    "use_si_feedback": args.step4_use_si_feedback,
                    "residual_torque_scale": args.pre_weld_residual_torque_scale,
                },
                "gripper": {
                    "mode": "position",
                    "target": [args.gripper_close_qpos, args.gripper_close_qpos],
                },
            })
            action = info["control"]["target_qpos"].copy()
            append_eef_wrench_sample(wrench_log, phase_name, pre_weld_step, info, env)
            should_print_step4 = (
                pre_weld_step < args.step4_verbose_steps
                or global_step % args.print_interval == 0
                or pre_weld_step == args.pre_weld_impedance_steps - 1
            )
            if should_print_step4:
                arm_control = info["control"]["modules"]["arm"]
                robot_1_tracking = arm_control["robots"]["robot_1"]["arm_tracking_state"]
                robot_2_tracking = arm_control["robots"]["robot_2"]["arm_tracking_state"]
                trackings = (robot_1_tracking, robot_2_tracking)
                residual_norm = np.linalg.norm(arm_control["residual_arm_torque"], axis=1)
                raw_residual_norm = np.linalg.norm(arm_control["raw_residual_arm_torque"], axis=1)
                baseline_norm = np.linalg.norm(arm_control["joint_hold_baseline_torque"], axis=1)
                arm_torque_norm = np.linalg.norm(arm_control["arm_torque"], axis=1)
                actual_model_power = tracking_torque_power_pair(trackings, "model_compensation_torque")
                actual_rbf_power = tracking_torque_power_pair(trackings, "rbf_torque")
                actual_bias_power = tracking_torque_power_pair(trackings, "bias_compensation_torque")
                actual_task_pd_power = tracking_torque_power_pair(trackings, "task_pd_baseline_torque")
                actual_internal_power = tracking_torque_power_pair(trackings, "internal_wrench_torque")
                actual_z_damping_power = tracking_torque_power_pair(trackings, "z_damping_torque")
                actual_controller_power = tracking_torque_power_pair(trackings, "torque")
                actual_final_arm_power = tracking_array_torque_power_pair(trackings, arm_control["arm_torque"])
                bias_compensation_norm = np.array([
                    np.linalg.norm(robot_1_tracking.get("bias_compensation_torque", np.zeros(6))),
                    np.linalg.norm(robot_2_tracking.get("bias_compensation_torque", np.zeros(6))),
                ])
                task_pd_baseline_norm = np.array([
                    np.linalg.norm(robot_1_tracking.get("task_pd_baseline_torque", np.zeros(6))),
                    np.linalg.norm(robot_2_tracking.get("task_pd_baseline_torque", np.zeros(6))),
                ])
                paper_model_norm = np.array([
                    np.linalg.norm(robot_1_tracking["paper_preview_model_compensation_torque"]),
                    np.linalg.norm(robot_2_tracking["paper_preview_model_compensation_torque"]),
                ])
                paper_internal_norm = np.array([
                    np.linalg.norm(robot_1_tracking["paper_preview_internal_wrench_torque"]),
                    np.linalg.norm(robot_2_tracking["paper_preview_internal_wrench_torque"]),
                ])
                paper_damping_norm = np.array([
                    np.linalg.norm(robot_1_tracking["paper_preview_z_damping_torque"]),
                    np.linalg.norm(robot_2_tracking["paper_preview_z_damping_torque"]),
                ])
                paper_total_norm = np.array([
                    np.linalg.norm(robot_1_tracking["paper_preview_total_torque"]),
                    np.linalg.norm(robot_2_tracking["paper_preview_total_torque"]),
                ])
                paper_model_power = tracking_torque_power_pair(
                    trackings,
                    "paper_preview_model_compensation_torque",
                    z_key="paper_preview_z",
                )
                paper_internal_power = tracking_torque_power_pair(
                    trackings,
                    "paper_preview_internal_wrench_torque",
                    z_key="paper_preview_z",
                )
                paper_z_damping_power = tracking_torque_power_pair(
                    trackings,
                    "paper_preview_z_damping_torque",
                    z_key="paper_preview_z",
                )
                paper_total_power = tracking_torque_power_pair(
                    trackings,
                    "paper_preview_total_torque",
                    z_key="paper_preview_z",
                )
                base_qpos_offset = env.base_qpos - step4_initial_base_qpos
                base_qpos_offset_norm = np.linalg.norm(base_qpos_offset, axis=1)
                print(
                    f"step={global_step:04d} "
                    f"phase={phase_name} "
                    f"phase_step={pre_weld_step:04d} "
                    f"time={info['time']:.3f} "
                    f"ncon={info['ncon']} "
                    f"grasp_weld_active={env.grasp_weld_active} "
                    f"use_si_feedback={arm_control['use_si_feedback']} "
                    f"control_mode={[robot_1_tracking['control_mode'], robot_2_tracking['control_mode']]} "
                    f"use_rbf_compensation={[robot_1_tracking.get('use_rbf_compensation'), robot_2_tracking.get('use_rbf_compensation')]} "
                    f"use_bias_compensation={[robot_1_tracking.get('use_bias_compensation'), robot_2_tracking.get('use_bias_compensation')]} "
                    f"use_task_pd_baseline={[robot_1_tracking.get('use_task_pd_baseline'), robot_2_tracking.get('use_task_pd_baseline')]} "
                    f"rbf_theta_hat={[robot_1_tracking.get('rbf_theta_hat'), robot_2_tracking.get('rbf_theta_hat')]} "
                    f"rbf_excitation={[robot_1_tracking.get('rbf_excitation'), robot_2_tracking.get('rbf_excitation')]} "
                    f"rbf_torque_norm={[np.linalg.norm(robot_1_tracking.get('rbf_torque', np.zeros(6))), np.linalg.norm(robot_2_tracking.get('rbf_torque', np.zeros(6)))]} "
                    f"bias_compensation_torque_norm={bias_compensation_norm} "
                    f"task_pd_baseline_torque_norm={task_pd_baseline_norm} "
                    f"base_qpos_offset={base_qpos_offset} "
                    f"base_qpos_offset_norm={base_qpos_offset_norm} "
                    f"object_xyz={env.object_pose[:3]} "
                    f"desired_object_xyz={step4_desired_object_pose[:3]} "
                    f"internal_wrench_error={arm_control['internal_wrench'] - step4_desired_internal_wrench} "
                    f"si_norm={np.linalg.norm(arm_control['si'], axis=1)} "
                    f"residual_torque_scale={arm_control['residual_torque_scale']} "
                    f"raw_residual_torque_norm={raw_residual_norm} "
                    f"residual_torque_norm={residual_norm} "
                    f"baseline_torque_norm={baseline_norm} "
                    f"arm_torque_norm={arm_torque_norm} "
                    f"actual_model_power={actual_model_power} "
                    f"actual_rbf_power={actual_rbf_power} "
                    f"actual_bias_power={actual_bias_power} "
                    f"actual_task_pd_power={actual_task_pd_power} "
                    f"actual_internal_wrench_power={actual_internal_power} "
                    f"actual_z_damping_power={actual_z_damping_power} "
                    f"actual_controller_power={actual_controller_power} "
                    f"actual_final_arm_power={actual_final_arm_power} "
                    f"paper_model_torque={[robot_1_tracking['paper_preview_model_compensation_torque'], robot_2_tracking['paper_preview_model_compensation_torque']]} "
                    f"paper_internal_wrench_torque={[robot_1_tracking['paper_preview_internal_wrench_torque'], robot_2_tracking['paper_preview_internal_wrench_torque']]} "
                    f"paper_z_damping_torque={[robot_1_tracking['paper_preview_z_damping_torque'], robot_2_tracking['paper_preview_z_damping_torque']]} "
                    f"paper_total_torque={[robot_1_tracking['paper_preview_total_torque'], robot_2_tracking['paper_preview_total_torque']]} "
                    f"paper_model_torque_norm={paper_model_norm} "
                    f"paper_internal_wrench_torque_norm={paper_internal_norm} "
                    f"paper_z_damping_torque_norm={paper_damping_norm} "
                    f"paper_total_torque_norm={paper_total_norm} "
                    f"paper_model_power={paper_model_power} "
                    f"paper_internal_wrench_power={paper_internal_power} "
                    f"paper_z_damping_power={paper_z_damping_power} "
                    f"paper_total_power={paper_total_power}\n"
                )
            global_step += 1

        if original_impedance_arm_torque_controllers is not None:
            env.impedance_arm_torque_controllers = original_impedance_arm_torque_controllers
            env.reset_internal_force_control()

        if args.enable_grasp_weld:
            env.set_grasp_welds(True)

        # =========================
        # Step 5: 保持夹爪关节角抓紧并沿世界z轴抬升末端
        # =========================
        phase_name = "lift_with_joint_grasp"
        lift_target_poses = env.eef_pose.copy()
        lift_target_poses[:, 2] += args.lift_height
        lift_target_action = env.compute_eef_pose_action(
            lift_target_poses,
            q_seeds=np.vstack([action[3:9], action[13:19]]),
        )
        arm_joint_trajectory = make_arm_joint_trajectory(
            action,
            lift_target_action,
            args.max_arm_joint_speed,
            env.timestep_control,
        )
        trajectory_index = 0
        last_planned_waypoints = len(arm_joint_trajectory)

        for lift_step in range(args.lift_steps):
            if trajectory_index < len(arm_joint_trajectory):
                action = arm_joint_trajectory[trajectory_index].copy()
                trajectory_index += 1
            else:
                action = lift_target_action.copy()

            info = env.step({
                "arm": {
                    "mode": "joint",
                    "target": np.vstack([action[3:9], action[13:19]]),
                },
                "gripper": {
                    "mode": "position",
                    "target": [args.gripper_close_qpos, args.gripper_close_qpos],
                },
            })
            append_eef_wrench_sample(wrench_log, phase_name, lift_step, info, env)
            global_step += 1

        # # =========================
        # # Step 6: 保持step5结束时的末端世界系目标不变并给安装座加位置扰动
        # # =========================
        # phase_name = "hold_eef_with_mount_position_disturbance"
        # env.set_mount_disturbance(np.zeros((2, 6), dtype=np.float64))
        # step5_nominal_mount_qpos = env.mount_qpos.copy()
        # step5_target_poses = env.eef_pose.copy()
        # step5_target_action = action.copy()
        # last_step5_ik_replan_step = None
        # print(f"Step 6 target eef xyz: {step5_target_poses[:, :3]}")
        # print(f"Step 6 nominal mount qpos: {step5_nominal_mount_qpos}")

        # for disturbance_step in range(args.disturbance_steps):
        #     mount_position_offset = make_step5_mount_position_offset(args, disturbance_step, rng)
        #     env.set_mount_qpos(step5_nominal_mount_qpos + mount_position_offset, prescribe=True)
        #     if disturbance_step == 0 or disturbance_step % args.step5_ik_replan_interval == 0:
        #         step5_target_action = env.compute_eef_pose_action(
        #             step5_target_poses,
        #             q_seeds=np.vstack([env.arm_qpos_left, env.arm_qpos_left_2]),
        #         )
        #         step5_target_action[9] = args.gripper_close_qpos
        #         step5_target_action[19] = args.gripper_close_qpos
        #         last_step5_ik_replan_step = disturbance_step

        #     info = env.step({
        #         "arm": {
        #             "mode": "joint",
        #             "target": np.vstack([step5_target_action[3:9], step5_target_action[13:19]]),
        #         },
        #         "gripper": {
        #             "mode": "position",
        #             "target": [args.gripper_close_qpos, args.gripper_close_qpos],
        #         },
        #     })
        #     action = info["control"]["target_qpos"].copy()
        #     append_eef_wrench_sample(wrench_log, phase_name, disturbance_step, info, env)
        #     append_mount_disturbance_sample(
        #         mount_disturbance_log,
        #         disturbance_step,
        #         info,
        #         env,
        #         step5_nominal_mount_qpos,
        #         mount_position_offset,
        #     )

        #     if global_step % args.print_interval == 0 or disturbance_step == args.disturbance_steps - 1:
        #         eef_xyz = env.eef_pose[:, :3]
        #         grasp_xyz = env.site_poses(site_names)[:, :3]
        #         grasp_err = np.linalg.norm(eef_xyz - grasp_xyz, axis=1)
        #         hold_err = np.linalg.norm(eef_xyz - step5_target_poses[:, :3], axis=1)
        #         arm_err, arm_err_norm, arm_err_max = get_arm_joint_error(env, action)
        #         mount_actual_offset = env.mount_qpos - step5_nominal_mount_qpos
        #         mount_tracking_error = mount_actual_offset - mount_position_offset
        #         mount_tracking_error_norm = np.linalg.norm(mount_tracking_error, axis=1)
        #         print(
        #             f"step={global_step:04d} "
        #             f"phase={phase_name} "
        #             f"phase_step={disturbance_step:04d} "
        #             f"time={info['time']:.3f} "
        #             f"ncon={info['ncon']} "
        #             f"disturbance_mode={args.disturbance_mode} "
        #             f"last_step5_ik_replan_step={last_step5_ik_replan_step} "
        #             f"mount_position_offset={mount_position_offset} "
        #             f"mount_qpos={env.mount_qpos} "
        #             f"mount_tracking_error_norm={mount_tracking_error_norm} "
        #             f"arm_err_norm={arm_err_norm} "
        #             f"arm_err_max={arm_err_max} "
        #             f"arm_err={arm_err} "
        #             f"gripper_qpos={env.gripper_qpos} "
        #             f"gripper_target={[args.gripper_close_qpos, args.gripper_close_qpos]} "
        #             f"gripper_distance={env.gripper_distance} "
        #             f"object_xyz={env.object_pose[:3]} "
        #             f"eef_hold_err={hold_err} "
        #             f"eef_grasp_err={grasp_err}\n"
        #         )
        #     global_step += 1

        # =========================
        # Step 7: 使用内力阻抗控制生成x_ci并直接控制机械臂力矩
        # =========================
        phase_name = "internal_force_impedance_arm_torque"
        step7_desired_object_pose = env.object_pose.copy()
        step7_desired_object_twist = coerce_twist6(args.step7_object_velocity, "step7_object_velocity")
        env.reset_internal_force_control()
        print("Reset internal-force impedance controller state before step 7.")
        print(f"Step 7 desired object initial pose: {step7_desired_object_pose}")
        print(f"Step 7 desired object twist: {step7_desired_object_twist}")

        for internal_force_step in range(args.internal_force_steps):
            if args.step7_desired_internal_wrench_mode == "current":
                step7_desired_internal_wrench = env.internal_wrench_world.copy()
            else:
                step7_desired_internal_wrench = np.zeros((2, 6), dtype=np.float64)

            info = env.step({
                "base": {
                    "mode": "passive",
                },
                "arm": {
                    "mode": "internal_force_impedance",
                    "desired_object_pose": step7_desired_object_pose,
                    "desired_object_twist": step7_desired_object_twist,
                    "desired_internal_wrench": step7_desired_internal_wrench,
                    "use_joint_hold_baseline": args.step7_use_joint_hold_baseline,
                    "use_si_feedback": args.step7_use_si_feedback,
                    "residual_torque_scale": args.pre_weld_residual_torque_scale,
                },
                "gripper": {
                    "mode": "position",
                    "target": [args.gripper_close_qpos, args.gripper_close_qpos],
                },
            })
            action = info["control"]["target_qpos"].copy()

            if global_step % args.print_interval == 0 or internal_force_step == args.internal_force_steps - 1:
                arm_control = info["control"]["modules"]["arm"]
                robot_1_tracking = arm_control["robots"]["robot_1"]["arm_tracking_state"]
                robot_2_tracking = arm_control["robots"]["robot_2"]["arm_tracking_state"]
                trackings = (robot_1_tracking, robot_2_tracking)
                object_pose_error = env.object_pose[:3] - step7_desired_object_pose[:3]
                eef_xc_err = np.linalg.norm(env.eef_pose[:, :3] - arm_control["x_c_pose"][:, :3], axis=1)
                base_ctrl = env.data.ctrl[env.base_actuator_ids].copy()
                actual_model_power = tracking_torque_power_pair(trackings, "model_compensation_torque")
                actual_rbf_power = tracking_torque_power_pair(trackings, "rbf_torque")
                actual_bias_power = tracking_torque_power_pair(trackings, "bias_compensation_torque")
                actual_task_pd_power = tracking_torque_power_pair(trackings, "task_pd_baseline_torque")
                actual_internal_power = tracking_torque_power_pair(trackings, "internal_wrench_torque")
                actual_z_damping_power = tracking_torque_power_pair(trackings, "z_damping_torque")
                actual_controller_power = tracking_torque_power_pair(trackings, "torque")
                actual_final_arm_power = tracking_array_torque_power_pair(trackings, arm_control["arm_torque"])
                bias_compensation_norm = np.array([
                    np.linalg.norm(robot_1_tracking.get("bias_compensation_torque", np.zeros(6))),
                    np.linalg.norm(robot_2_tracking.get("bias_compensation_torque", np.zeros(6))),
                ])
                task_pd_baseline_norm = np.array([
                    np.linalg.norm(robot_1_tracking.get("task_pd_baseline_torque", np.zeros(6))),
                    np.linalg.norm(robot_2_tracking.get("task_pd_baseline_torque", np.zeros(6))),
                ])
                print(
                    f"step={global_step:04d} "
                    f"phase={phase_name} "
                    f"phase_step={internal_force_step:04d} "
                    f"time={info['time']:.3f} "
                    f"ncon={info['ncon']} "
                    f"gripper_qpos={env.gripper_qpos} "
                    f"gripper_target={[args.gripper_close_qpos, args.gripper_close_qpos]} "
                    f"base_ctrl={base_ctrl} "
                    f"object_xyz={env.object_pose[:3]} "
                    f"desired_object_xyz={step7_desired_object_pose[:3]} "
                    f"object_xyz_error={object_pose_error} "
                    f"internal_wrench={arm_control['internal_wrench']} "
                    f"desired_internal_wrench={step7_desired_internal_wrench} "
                    f"internal_wrench_error={arm_control['internal_wrench'] - step7_desired_internal_wrench} "
                    f"x_c_xyz={arm_control['x_c_pose'][:, :3]} "
                    f"eef_xc_err={eef_xc_err} "
                    f"si={arm_control['si']} "
                    f"si_norm={np.linalg.norm(arm_control['si'], axis=1)} "
                    f"varsigma={arm_control['varsigma']} "
                    f"dx_c={arm_control['dx_c']} "
                    f"ddx_c={arm_control['ddx_c']} "
                    f"rho_dot_d={[robot_1_tracking['rho_dot_d'], robot_2_tracking['rho_dot_d']]} "
                    f"rho_dot_d_norm={[np.linalg.norm(robot_1_tracking['rho_dot_d']), np.linalg.norm(robot_2_tracking['rho_dot_d'])]} "
                    f"rho_ddot_d={[robot_1_tracking['rho_ddot_d'], robot_2_tracking['rho_ddot_d']]} "
                    f"z={[robot_1_tracking['z'], robot_2_tracking['z']]} "
                    f"z_norm={[np.linalg.norm(robot_1_tracking['z']), np.linalg.norm(robot_2_tracking['z'])]} "
                    f"target_rel_twist={[robot_1_tracking['target_rel_twist'], robot_2_tracking['target_rel_twist']]} "
                    f"current_rel_twist={[robot_1_tracking['current_rel_twist'], robot_2_tracking['current_rel_twist']]} "
                    f"pose_error={[robot_1_tracking['pose_error'], robot_2_tracking['pose_error']]} "
                    f"twist_error={[robot_1_tracking['twist_error'], robot_2_tracking['twist_error']]} "
                    f"use_model_compensation={[robot_1_tracking['use_model_compensation'], robot_2_tracking['use_model_compensation']]} "
                    f"use_bias_compensation={[robot_1_tracking.get('use_bias_compensation'), robot_2_tracking.get('use_bias_compensation')]} "
                    f"bias_compensation_torque_norm={bias_compensation_norm} "
                    f"use_task_pd_baseline={[robot_1_tracking.get('use_task_pd_baseline'), robot_2_tracking.get('use_task_pd_baseline')]} "
                    f"task_pd_baseline_torque_norm={task_pd_baseline_norm} "
                    f"raw_model_compensation_torque={[robot_1_tracking['raw_model_compensation_torque'], robot_2_tracking['raw_model_compensation_torque']]} "
                    f"model_compensation_torque={[robot_1_tracking['model_compensation_torque'], robot_2_tracking['model_compensation_torque']]} "
                    f"z_damping_torque={[robot_1_tracking['z_damping_torque'], robot_2_tracking['z_damping_torque']]} "
                    f"raw_internal_wrench_torque={[robot_1_tracking['raw_internal_wrench_torque'], robot_2_tracking['raw_internal_wrench_torque']]} "
                    f"internal_wrench_torque={[robot_1_tracking['internal_wrench_torque'], robot_2_tracking['internal_wrench_torque']]} "
                    f"actual_model_power={actual_model_power} "
                    f"actual_rbf_power={actual_rbf_power} "
                    f"actual_bias_power={actual_bias_power} "
                    f"actual_task_pd_power={actual_task_pd_power} "
                    f"actual_internal_wrench_power={actual_internal_power} "
                    f"actual_z_damping_power={actual_z_damping_power} "
                    f"actual_controller_power={actual_controller_power} "
                    f"actual_final_arm_power={actual_final_arm_power} "
                    f"joint_hold_baseline_torque={arm_control['joint_hold_baseline_torque']} "
                    f"residual_arm_torque={arm_control['residual_arm_torque']} "
                    f"arm_torque={arm_control['arm_torque']}\n"
                )

            step7_desired_object_pose = integrate_pose_world(
                step7_desired_object_pose,
                step7_desired_object_twist,
                env.timestep_control,
            )
            global_step += 1

        env.set_mount_disturbance(np.zeros((2, 6), dtype=np.float64))
        if "step5_nominal_mount_qpos" in locals():
            env.set_mount_qpos(step5_nominal_mount_qpos, prescribe=True)
        env.clear_mount_qpos_prescription()
        plot_eef_wrench_log(wrench_log, output_path=args.wrench_plot_path, show=args.show_wrench_plot)
        plot_mount_disturbance_log(
            mount_disturbance_log,
            output_path=args.mount_disturbance_plot_path,
            show=args.show_wrench_plot,
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
