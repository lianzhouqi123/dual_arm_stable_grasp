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
DEFAULT_XML_PATH = Path(__file__).resolve().parents[1] / "developsuit/assets/robots/mobile_robot_single_grasp.xml"  # 单机器人 XML 路径
DEFAULT_TERRAIN_COLLISION_MODE = None  # 普通XML保持原有接触；改用lunar XML时可设为flat或lunar
DEFAULT_SEED = None  # reset 时使用的随机种子，None 表示不固定随机性
DEFAULT_PRINT_INTERVAL = 100  # 每隔多少个控制步打印一次状态
DEFAULT_STEP4_VERBOSE_STEPS = 10  # 每个重点阶段开始时连续输出日志的控制步数

CONTROLLER_CHOICES = ("debug_z", "rbf", "full_rbf")  # 末端跟踪层控制器可选项
DEFAULT_GRASP_SITE = "grasp_on_object_1"  # 机械臂末端要对齐的 transport_object 抓持点 site 名

# Step 1: 保持初始末端位姿
DEFAULT_HOLD_STEPS = 200  # 第一阶段用末端跟踪链路保持初始末端参考的控制步数
DEFAULT_STEP1_CONTROLLER = "debug_z"  # 第一阶段保持初始末端位姿使用的跟踪层控制器，可选debug_z/rbf/full_rbf

# Step 1.5: 在世界YOZ平面跟踪圆轨迹
DEFAULT_CIRCLE_STEPS = 2  # 第1.5阶段在世界YOZ平面跟踪圆轨迹的控制步数
DEFAULT_CIRCLE_RADIUS = 0.02  # 第1.5阶段圆轨迹半径，单位m
DEFAULT_CIRCLE_PERIOD = 4.0  # 第1.5阶段圆轨迹周期，单位s
DEFAULT_STEP1_5_CONTROLLER = "debug_z"  # 第1.5阶段圆轨迹跟踪层控制器，默认沿用step1

# Step 1.6: 跟踪物体抓取点负x方向预抓取位姿
DEFAULT_PREGRASP_STEPS = 5  # 第1.6阶段跟踪物体抓取点负x方向预抓取位姿的控制步数
DEFAULT_PREGRASP_X_OFFSET = 0.1  # 第1.6阶段目标相对物体抓取点沿世界负x方向偏移距离，单位m
DEFAULT_STEP1_6_CONTROLLER = "debug_z"  # 第1.6阶段预抓取位姿跟踪层控制器，默认沿用step2

# Step 2: 机械臂末端对齐物体抓持点
DEFAULT_ALIGN_STEPS = 400  # 第二阶段让机械臂末端对齐物体抓持点的控制步数
DEFAULT_STEP2_CONTROLLER = "debug_z"  # 第二阶段对齐抓取点使用的跟踪层控制器，可选debug_z/rbf/full_rbf
DEFAULT_MAX_ARM_JOINT_SPEED = 0.2  # 机械臂关节角速度上限，单位rad/s
DEFAULT_IK_REPLAN_INTERVAL = 10  # 第二阶段每隔多少个控制步重新计算一次IK，1表示每步重算

# Step 3: 保持机械臂不动并用夹爪关节角抓紧
DEFAULT_CLOSE_STEPS = 400  # 第三阶段保持机械臂不动并用夹爪关节角控制抓紧的控制步数
DEFAULT_GRIPPER_CLOSE_QPOS = -0.91  # 夹爪抓紧时的主动关节角目标，XML关节范围为[-0.91,0]
DEFAULT_STEP3_CONTROLLER = "debug_z"  # 第三阶段夹爪闭合时保持末端位姿的跟踪层控制器，默认沿用step2

# Step 3.1: 夹爪已闭合后切到full_rbf继续保持当前末端位姿
DEFAULT_ENABLE_STEP3_1 = False  # 是否启用第3.1阶段
DEFAULT_STEP3_1_STEPS = 500  # 第3.1阶段夹爪闭合后切到full_rbf继续保持末端位姿的控制步数
DEFAULT_STEP3_1_CONTROLLER = "full_rbf"  # 第3.1阶段夹爪闭合后保持末端位姿的跟踪层控制器
DEFAULT_STEP3_1_RESET_RBF = True  # 进入step3.1时是否重置RBF权重/theta等学习状态
DEFAULT_STEP3_1_RESET_HOMOTOPY = True  # 进入step3.1时是否重置RBF同伦alpha计数

# Step 4: 启用weld后保持抓取状态
DEFAULT_PRE_WELD_STEPS = 100  # 第四阶段启用weld后保持抓取状态的控制步数
DEFAULT_ENABLE_GRASP_WELD = True  # step4开始前是否启用末端与物体抓持点的刚性weld
DEFAULT_STEP4_CONTROLLER = "debug_z"  # 第四阶段跟踪层控制器，可选debug_z/rbf/full_rbf

# Step 4.1: weld后切到full_rbf继续保持当前末端位姿
DEFAULT_ENABLE_STEP4_1 = False  # 是否启用第4.1阶段
DEFAULT_STEP4_1_STEPS = 1000  # 第4.1阶段weld后切到full_rbf继续保持末端位姿的控制步数
DEFAULT_STEP4_1_CONTROLLER = "debug_z"  # 第4.1阶段weld后保持末端位姿的跟踪层控制器
DEFAULT_STEP4_1_RESET_RBF = True  # 进入step4.1时是否重置RBF权重/theta等学习状态
DEFAULT_STEP4_1_RESET_HOMOTOPY = True  # 进入step4.1时是否重置RBF同伦alpha计数

# Step 5: 保持夹爪闭合并抬升机械臂末端
DEFAULT_LIFT_STEPS = 2000  # 第五阶段保持夹爪闭合并抬升机械臂末端的控制步数
DEFAULT_LIFT_HEIGHT = 0.1  # 第五阶段目标末端位置相对step4结束位置沿世界z轴上移的距离，单位m
DEFAULT_STEP5_CONTROLLER = "debug_z"  # 第五阶段抬升任务使用的跟踪层控制器
DEFAULT_STEP5_RESET_RBF = True  # 进入step5时是否重置RBF权重/theta等学习状态
DEFAULT_STEP5_RESET_HOMOTOPY = True  # 进入step5时是否重置RBF同伦alpha计数

# Step 5.1: 抬升后保持当前末端位置
DEFAULT_STEP5_1_STEPS = 2000  # 第5.1阶段抬升后保持当前末端位姿的控制步数
DEFAULT_STEP5_1_CONTROLLER = "debug_z"  # 第5.1阶段保持当前末端位姿使用的跟踪层控制器
DEFAULT_STEP5_1_RESET_RBF = True  # 进入step5.1时是否重置RBF权重/theta等学习状态
DEFAULT_STEP5_1_RESET_HOMOTOPY = True  # 进入step5.1时是否重置RBF同伦alpha计数

# Step 6: 目标相对step5目标位置继续向上抬升
DEFAULT_STEP6_STEPS = 2000  # 第六阶段继续向上抬升的控制步数
DEFAULT_STEP6_LIFT_HEIGHT = 0.15  # 第六阶段目标位置相对step5目标位置继续沿世界z轴上移的距离，单位m
DEFAULT_STEP6_CONTROLLER = "debug_z"  # 第六阶段继续抬升任务使用的跟踪层控制器
DEFAULT_STEP6_RESET_RBF = False  # 进入step6时是否重置RBF权重/theta等学习状态
DEFAULT_STEP6_RESET_HOMOTOPY = False  # 进入step6时是否重置RBF同伦alpha计数

# Step 7: 抬升后在世界YOZ平面跟踪圆轨迹
DEFAULT_STEP7_STEPS = 2000  # 第七阶段在世界YOZ平面跟踪圆轨迹的控制步数
DEFAULT_STEP7_CIRCLE_RADIUS = 0.05  # 第七阶段圆轨迹半径，单位m
DEFAULT_STEP7_CIRCLE_PERIOD = 5.0  # 第七阶段圆轨迹周期，单位s
DEFAULT_STEP7_CONTROLLER = "debug_z"  # 第七阶段圆轨迹跟踪层控制器
DEFAULT_STEP7_RESET_RBF = False  # 进入step7时是否重置RBF权重/theta等学习状态
DEFAULT_STEP7_RESET_HOMOTOPY = False  # 进入step7时是否重置RBF同伦alpha计数

# 末端阻抗/论文跟踪层通用控制参数
DEFAULT_IMPEDANCE_SI_FEEDBACK_GAIN = 3  # 论文rho_dot_d=J^dagger(dx_c-Lambda*s_i)中的Lambda对角增益
DEFAULT_IMPEDANCE_Z_DAMPING_K1 = 0.8  # 论文末端阻尼注入项k_i的常数增益
DEFAULT_IMPEDANCE_Z_DAMPING_K2 = 0.0  # 论文末端阻尼注入项中随内力范数变化的增益
DEFAULT_IMPEDANCE_USE_INTERNAL_WRENCH_TORQUE = True  # 是否启用论文J_sigma^T F_I项；单机器人满秩抓取下FI通常为0
DEFAULT_IMPEDANCE_USE_MODEL_COMPENSATION = False  # 是否启用当前MuJoCo逆动力学近似f_i项；默认关闭以先测试核心FI和z项
DEFAULT_IMPEDANCE_USE_BIAS_COMPENSATION = False  # 是否加入MuJoCo qfrc_bias偏置补偿
DEFAULT_IMPEDANCE_USE_TASK_PD_BASELINE = False  # 是否叠加稳定task-space PD基线力矩
DEFAULT_IMPEDANCE_ARM_TORQUE_LIMIT = [36000.0] * 6  # 论文/调试机械臂力矩控制的逐关节限幅，单位N*m
DEFAULT_DEBUG_Z_GAIN = 200.0  # 调试控制律Kz

# RBF / full_rbf 共用参数
DEFAULT_RBF_USE_COMPENSATION = True  # rbf/full_rbf是否启用自适应补偿项
DEFAULT_RBF_USE_INTERNAL_WRENCH_TORQUE = True  # rbf/full_rbf是否启用J_sigma^T F_I项
DEFAULT_RBF_NUM_CENTERS = 256  # rbf/full_rbf共用的RBF基函数中心数量
DEFAULT_RBF_CENTER_RANGE = 1.0  # rbf/full_rbf共用的随机中心采样范围，作用于归一化后的24维输入
DEFAULT_RBF_WIDTH = 4.0  # rbf/full_rbf共用的高斯核宽度
DEFAULT_RBF_INPUT_SCALE = [6.28] * 6 + [30.0] * 6 + [30.0] * 6 + [300.0] * 6  # rbf/full_rbf输入归一化尺度，依次为q,qdot,rho_dot_d,rho_ddot_d
DEFAULT_RBF_INITIAL_SCALE = 0.0  # rbf/full_rbf同伦启动初始alpha，0表示从safe控制开始
DEFAULT_RBF_RESIDUAL_SCALE = 1.0  # rbf/full_rbf同伦最终alpha，1表示最终完全切到RBF+FI+z项
DEFAULT_RBF_HOMOTOPY_RAMP_STEPS = 1000  # rbf/full_rbf中alpha从初始值升到最终值所需控制步数
DEFAULT_RBF_SEED = 0  # rbf/full_rbf随机中心种子

# rbf 独有参数：论文标量theta_hat鲁棒补偿项
DEFAULT_RBF_THETA_INIT = 0.1  # rbf独有，论文theta_hat初值
DEFAULT_RBF_THETA_MIN = 0.0  # rbf独有，theta_hat下界
DEFAULT_RBF_THETA_MAX = 10000.0  # rbf独有，theta_hat上界
DEFAULT_RBF_ADAPTATION_GAIN = 30.0  # rbf独有，theta_hat自适应律增益
DEFAULT_RBF_LEAK = 0.0  # rbf独有，theta_hat自适应律泄漏项系数
DEFAULT_RBF_VARRHO = 0.01  # rbf独有，论文varrho(t)初值，用于避免RBF鲁棒项分母奇异
DEFAULT_RBF_VARRHO_DECAY = 1.0  # rbf独有，varrho(t)指数衰减率，0表示不衰减
DEFAULT_RBF_VARRHO_MIN = 1e-8  # rbf独有，varrho(t)下界
DEFAULT_RBF_TORQUE_LIMIT = 1000.0  # rbf独有，论文标量RBF补偿力矩逐关节限幅，单位N*m

# full_rbf 独有参数：完整权重矩阵RBFNN动力学补偿项
DEFAULT_FULL_RBF_ADAPTATION_GAIN = 0.5  # full_rbf独有，完整权重矩阵的在线最小二乘更新增益
DEFAULT_FULL_RBF_LEAK = 0e-4  # full_rbf独有，完整权重矩阵泄漏项系数，防止权重漂移
DEFAULT_FULL_RBF_WEIGHT_LIMIT = 100000.0  # full_rbf独有，每个权重元素的绝对值限幅
DEFAULT_FULL_RBF_TORQUE_LIMIT = 100000.0  # full_rbf独有，输出动力学补偿力矩逐关节限幅，单位N*m
DEFAULT_FULL_RBF_INITIAL_WEIGHT_PATH = None  # full_rbf独有，离线训练得到的初始W npz路径
DEFAULT_FULL_RBF_ROBUST_D_INIT = 0.0  # full_rbf独有，自适应鲁棒上界d_hat初值
DEFAULT_FULL_RBF_ROBUST_D_MIN = 0.0  # full_rbf独有，自适应鲁棒上界d_hat下界
DEFAULT_FULL_RBF_ROBUST_D_MAX = 10000.0  # full_rbf独有，自适应鲁棒上界d_hat上界
DEFAULT_FULL_RBF_ROBUST_GAMMA = 0.5  # full_rbf独有，d_hat自适应律增长增益gamma_d
DEFAULT_FULL_RBF_ROBUST_SIGMA = 0.0001  # full_rbf独有，d_hat泄漏项sigma_d
DEFAULT_FULL_RBF_ROBUST_RHO = 100.0  # full_rbf独有，鲁棒项rho(t)初值，避免z范数分母奇异
DEFAULT_FULL_RBF_ROBUST_RHO_DECAY = 0.0  # full_rbf独有，rho(t)指数衰减率；rho_min=0且该值>0时积分有界
DEFAULT_FULL_RBF_ROBUST_RHO_MIN = 0.0  # full_rbf独有，rho(t)下界；设为0才严格满足指数衰减积分有界

# full_rbf离线训练参数
DEFAULT_TRAIN_RBF_SAVE_DATA = True  # 是否保存采集到的full_rbf训练样本
DEFAULT_TRAIN_RBF_FIT_AT_END = True  # 是否在仿真结束后用采集样本拟合初始W
DEFAULT_TRAIN_RBF_SUBTRACT_FI = True  # 拟合target中是否扣除J^T F_I，避免和控制律FI项重复
DEFAULT_TRAIN_RBF_DATA_PATH = "fig/full_rbf_train_data.npz"  # 训练样本保存路径
DEFAULT_TRAIN_RBF_WEIGHT_PATH = "fig/full_rbf_initial_weights.npz"  # 拟合出的初始W保存路径
DEFAULT_TRAIN_RBF_RIDGE_LAMBDA = 1e-4  # 岭回归正则项lambda

# 绘图/日志输出
DEFAULT_WRENCH_PLOT_PATH = "fig/single_robot_eef_wrench.png"  # step3~5末端世界系wrench曲线保存路径
DEFAULT_SHOW_WRENCH_PLOT = False  # 仿真结束后是否弹出matplotlib图窗

# 环境底层PD/执行器参数
DEFAULT_KP = None  # 10维底盘/机械臂/夹爪PD控制比例增益，None表示使用环境默认值
DEFAULT_DAMPING_RATIO = None  # 10维底盘/机械臂/夹爪阻尼比，None表示使用环境默认值
DEFAULT_GRIPPER_KP = None  # 夹爪主动关节单独kp，None表示使用环境默认硬夹爪增益
DEFAULT_GRIPPER_DAMPING_RATIO = None  # 夹爪主动关节单独阻尼比，None表示使用环境默认硬夹爪阻尼比
DEFAULT_KI = None  # 10维底盘/机械臂/夹爪积分增益，None表示使用环境默认值
DEFAULT_EFFORT_LIMITS = None  # 10维电机力矩限幅，None表示使用环境默认值
DEFAULT_OBJECT_QPOS = None  # 被运输物体初始位姿 x,y,z,qw,qx,qy,qz，None表示使用XML初始值

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from developsuit.envs.env_single import PiBotEnv
from developsuit.controllers.imp_rbf_controller import (
    SingleArmImpedanceTorqueController as RBFSingleArmImpedanceTorqueController,
)
from developsuit.rbf_func import FullRBFTrainingBuffer, load_full_rbf_weights
from developsuit.utils.transform_utils import (
    mat2quat,
    normalize_quat_wxyz,
    quat2axisangle,
    quat2mat,
)


def _float_list(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return [float(item) for item in value]
    return [float(item) for item in str(value).split(",") if item.strip()]


def _bool_arg(value):
    if isinstance(value, bool):
        return value
    lowered = str(value).strip().lower()
    if lowered in ("1", "true", "yes", "y", "on"):
        return True
    if lowered in ("0", "false", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean value, got {value!r}")


def pose_delta_6d(first_pose, second_pose):
    """Return first_pose - second_pose as [dp, SO(3) log error]."""
    first_pose = np.asarray(first_pose, dtype=np.float64).reshape(7)
    second_pose = np.asarray(second_pose, dtype=np.float64).reshape(7)
    pos_delta = first_pose[:3] - second_pose[:3]
    first_rot = quat2mat(normalize_quat_wxyz(first_pose[3:7]))
    second_rot = quat2mat(normalize_quat_wxyz(second_pose[3:7]))
    quat_delta = normalize_quat_wxyz(mat2quat(first_rot @ second_rot.T))
    if quat_delta[0] < 0.0:
        quat_delta = -quat_delta
    return np.concatenate([pos_delta, quat2axisangle(quat_delta)])


def parse_args():
    parser = argparse.ArgumentParser(description="Single-mobile-robot grasp demo for developsuit.envs.env_single.PiBotEnv.")
    parser.add_argument("--show", action="store_true", default=DEFAULT_SHOW, help="Open the MuJoCo passive viewer.")
    parser.add_argument("--dt", type=float, default=DEFAULT_CONTROL_DT, help="Control timestep.")
    parser.add_argument("--physics-timestep", type=float, default=DEFAULT_PHYSICS_TIMESTEP, help="Override XML physics timestep.")
    parser.add_argument("--xml-path", type=str, default=str(DEFAULT_XML_PATH), help="Path to the mobile_robot_single_grasp.xml file.")
    parser.add_argument("--terrain-collision-mode", choices=("flat", "lunar"), default=DEFAULT_TERRAIN_COLLISION_MODE, help="Use with lunar XML: flat renders hfield over hidden flat contact; lunar collides with the hfield.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed used by env.reset().")
    parser.add_argument("--print-interval", type=int, default=DEFAULT_PRINT_INTERVAL, help="Status print interval in control steps.")
    parser.add_argument("--step4-verbose-steps", type=int, default=DEFAULT_STEP4_VERBOSE_STEPS, help="Print every control step for the first N step-4 steps.")

    parser.add_argument("--hold-steps", type=int, default=DEFAULT_HOLD_STEPS, help="Step 1 control steps using the debug_z impedance path to hold the initial EEF reference.")
    parser.add_argument("--circle-steps", type=int, default=DEFAULT_CIRCLE_STEPS, help="Step 1.5 control steps for tracking a world-frame YOZ circle around the current EEF position.")
    parser.add_argument("--circle-radius", type=float, default=DEFAULT_CIRCLE_RADIUS, help="Step 1.5 circle radius in meters.")
    parser.add_argument("--circle-period", type=float, default=DEFAULT_CIRCLE_PERIOD, help="Step 1.5 circle period in seconds.")
    parser.add_argument("--pregrasp-steps", type=int, default=DEFAULT_PREGRASP_STEPS, help="Step 1.6 control steps for tracking the pre-grasp pose shifted from the object grasp site.")
    parser.add_argument("--pregrasp-x-offset", type=float, default=DEFAULT_PREGRASP_X_OFFSET, help="Step 1.6 target offset from the object grasp site along negative world x, in meters.")
    parser.add_argument("--align-steps", type=int, default=DEFAULT_ALIGN_STEPS, help="Step 2 control steps to align the EEF with the object grasp site.")
    parser.add_argument("--close-steps", type=int, default=DEFAULT_CLOSE_STEPS, help="Step 3 control steps to keep the arm still and close the gripper.")
    parser.add_argument("--enable-step3-1", type=_bool_arg, default=DEFAULT_ENABLE_STEP3_1, help="Whether to run step 3.1 after closing the gripper.")
    parser.add_argument("--step3-1-steps", type=int, default=DEFAULT_STEP3_1_STEPS, help="Step 3.1 control steps to hold the closed grasp with the selected tracking controller.")
    parser.add_argument("--pre-weld-steps", type=int, default=DEFAULT_PRE_WELD_STEPS, help="Step 4 control steps after optionally activating the grasp weld.")
    parser.add_argument("--enable-step4-1", type=_bool_arg, default=DEFAULT_ENABLE_STEP4_1, help="Whether to run step 4.1 after the grasp weld has been enabled.")
    parser.add_argument("--step4-1-steps", type=int, default=DEFAULT_STEP4_1_STEPS, help="Step 4.1 control steps to hold the welded grasp with the selected tracking controller.")
    parser.add_argument("--lift-steps", type=int, default=DEFAULT_LIFT_STEPS, help="Step 5 control steps to lift the grasped object.")
    parser.add_argument("--lift-height", type=float, default=DEFAULT_LIFT_HEIGHT, help="World-frame z lift height in meters.")
    parser.add_argument("--step5-1-steps", type=int, default=DEFAULT_STEP5_1_STEPS, help="Step 5.1 control steps to hold the lifted EEF pose.")
    parser.add_argument("--step6-steps", type=int, default=DEFAULT_STEP6_STEPS, help="Step 6 control steps to lift again from the step-5 target pose.")
    parser.add_argument("--step6-lift-height", type=float, default=DEFAULT_STEP6_LIFT_HEIGHT, help="Step 6 z lift height relative to the step-5 target pose, in meters.")
    parser.add_argument("--step7-steps", type=int, default=DEFAULT_STEP7_STEPS, help="Step 7 control steps for tracking a world-frame YOZ circle after step 6.")
    parser.add_argument("--step7-circle-radius", type=float, default=DEFAULT_STEP7_CIRCLE_RADIUS, help="Step 7 circle radius in meters.")
    parser.add_argument("--step7-circle-period", type=float, default=DEFAULT_STEP7_CIRCLE_PERIOD, help="Step 7 circle period in seconds.")

    parser.add_argument("--grasp-site", type=str, default=DEFAULT_GRASP_SITE, help="Object grasp site tracked by the end-effector.")
    parser.add_argument("--gripper-close-qpos", type=float, default=DEFAULT_GRIPPER_CLOSE_QPOS, help="Target active gripper joint qpos for direct joint-position grasping.")
    parser.add_argument("--disable-grasp-weld", dest="enable_grasp_weld", action="store_false", default=DEFAULT_ENABLE_GRASP_WELD, help="Do not activate the rigid weld between EEF and object after step 4.")
    parser.add_argument("--step4-controller", type=str, choices=CONTROLLER_CHOICES, default=DEFAULT_STEP4_CONTROLLER, help="Tracking-layer controller used in step 4.")
    parser.add_argument("--step1-controller", type=str, choices=CONTROLLER_CHOICES, default=DEFAULT_STEP1_CONTROLLER, help="Tracking-layer controller used in step 1.")
    parser.add_argument("--step1-5-controller", type=str, choices=CONTROLLER_CHOICES, default=DEFAULT_STEP1_5_CONTROLLER, help="Tracking-layer controller used in step 1.5.")
    parser.add_argument("--step1-6-controller", type=str, choices=CONTROLLER_CHOICES, default=DEFAULT_STEP1_6_CONTROLLER, help="Tracking-layer controller used in step 1.6.")
    parser.add_argument("--step2-controller", type=str, choices=CONTROLLER_CHOICES, default=DEFAULT_STEP2_CONTROLLER, help="Tracking-layer controller used in step 2.")
    parser.add_argument("--step3-controller", type=str, choices=CONTROLLER_CHOICES, default=DEFAULT_STEP3_CONTROLLER, help="Tracking-layer controller used in step 3 while closing the gripper.")
    parser.add_argument("--step3-1-controller", type=str, choices=CONTROLLER_CHOICES, default=DEFAULT_STEP3_1_CONTROLLER, help="Tracking-layer controller used in step 3.1 after the gripper has closed.")
    parser.add_argument("--step3-1-reset-rbf", type=_bool_arg, default=DEFAULT_STEP3_1_RESET_RBF, help="Whether to reset RBF weights/theta when entering step 3.1.")
    parser.add_argument("--step3-1-reset-homotopy", type=_bool_arg, default=DEFAULT_STEP3_1_RESET_HOMOTOPY, help="Whether to reset the RBF homotopy alpha counter when entering step 3.1.")
    parser.add_argument("--step4-1-controller", type=str, choices=CONTROLLER_CHOICES, default=DEFAULT_STEP4_1_CONTROLLER, help="Tracking-layer controller used in step 4.1 after the grasp weld is enabled.")
    parser.add_argument("--step4-1-reset-rbf", type=_bool_arg, default=DEFAULT_STEP4_1_RESET_RBF, help="Whether to reset RBF weights/theta when entering step 4.1.")
    parser.add_argument("--step4-1-reset-homotopy", type=_bool_arg, default=DEFAULT_STEP4_1_RESET_HOMOTOPY, help="Whether to reset the RBF homotopy alpha counter when entering step 4.1.")
    parser.add_argument("--step5-controller", type=str, choices=CONTROLLER_CHOICES, default=DEFAULT_STEP5_CONTROLLER, help="Tracking-layer controller used in step 5 lift.")
    parser.add_argument("--step5-reset-rbf", type=_bool_arg, default=DEFAULT_STEP5_RESET_RBF, help="Whether to reset RBF weights/theta when entering step 5.")
    parser.add_argument("--step5-reset-homotopy", type=_bool_arg, default=DEFAULT_STEP5_RESET_HOMOTOPY, help="Whether to reset the RBF homotopy alpha counter when entering step 5.")
    parser.add_argument("--step5-1-controller", type=str, choices=CONTROLLER_CHOICES, default=DEFAULT_STEP5_1_CONTROLLER, help="Tracking-layer controller used in step 5.1 lifted-pose hold.")
    parser.add_argument("--step5-1-reset-rbf", type=_bool_arg, default=DEFAULT_STEP5_1_RESET_RBF, help="Whether to reset RBF weights/theta when entering step 5.1.")
    parser.add_argument("--step5-1-reset-homotopy", type=_bool_arg, default=DEFAULT_STEP5_1_RESET_HOMOTOPY, help="Whether to reset the RBF homotopy alpha counter when entering step 5.1.")
    parser.add_argument("--step6-controller", type=str, choices=CONTROLLER_CHOICES, default=DEFAULT_STEP6_CONTROLLER, help="Tracking-layer controller used in step 6 lift.")
    parser.add_argument("--step6-reset-rbf", type=_bool_arg, default=DEFAULT_STEP6_RESET_RBF, help="Whether to reset RBF weights/theta when entering step 6.")
    parser.add_argument("--step6-reset-homotopy", type=_bool_arg, default=DEFAULT_STEP6_RESET_HOMOTOPY, help="Whether to reset the RBF homotopy alpha counter when entering step 6.")
    parser.add_argument("--step7-controller", type=str, choices=CONTROLLER_CHOICES, default=DEFAULT_STEP7_CONTROLLER, help="Tracking-layer controller used in step 7 YOZ circle.")
    parser.add_argument("--step7-reset-rbf", type=_bool_arg, default=DEFAULT_STEP7_RESET_RBF, help="Whether to reset RBF weights/theta when entering step 7.")
    parser.add_argument("--step7-reset-homotopy", type=_bool_arg, default=DEFAULT_STEP7_RESET_HOMOTOPY, help="Whether to reset the RBF homotopy alpha counter when entering step 7.")
    parser.add_argument("--impedance-si-feedback-gain", type=_float_list, default=DEFAULT_IMPEDANCE_SI_FEEDBACK_GAIN, help="Scalar or 6-D Lambda gain used in rho_dot_d = J^dagger(dx_c - Lambda*s_i).")
    parser.add_argument("--impedance-z-damping-k1", type=float, default=DEFAULT_IMPEDANCE_Z_DAMPING_K1, help="Constant z damping gain for the impedance arm controller.")
    parser.add_argument("--impedance-z-damping-k2", type=float, default=DEFAULT_IMPEDANCE_Z_DAMPING_K2, help="Internal-wrench-dependent z damping gain for the impedance arm controller.")
    parser.add_argument("--impedance-use-internal-wrench-torque", type=_bool_arg, default=DEFAULT_IMPEDANCE_USE_INTERNAL_WRENCH_TORQUE, help="Whether step 4 applies the paper J^T F_I torque term.")
    parser.add_argument("--impedance-use-model-compensation", type=_bool_arg, default=DEFAULT_IMPEDANCE_USE_MODEL_COMPENSATION, help="Whether step 4 applies the current MuJoCo inverse-dynamics f_i approximation.")
    parser.add_argument("--impedance-use-bias-compensation", type=_bool_arg, default=DEFAULT_IMPEDANCE_USE_BIAS_COMPENSATION, help="Whether step 4 adds MuJoCo qfrc_bias compensation.")
    parser.add_argument("--impedance-use-task-pd-baseline", type=_bool_arg, default=DEFAULT_IMPEDANCE_USE_TASK_PD_BASELINE, help="Whether step 4 adds the stable task-space PD torque baseline.")
    parser.add_argument("--impedance-arm-torque-limit", type=_float_list, default=DEFAULT_IMPEDANCE_ARM_TORQUE_LIMIT, help="Scalar or 6-D torque limit for the step-4 impedance arm torque controller.")
    parser.add_argument("--debug-z-gain", type=_float_list, default=DEFAULT_DEBUG_Z_GAIN, help="Scalar or 6-D Kz for debug torque tau=-Kz*z.")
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
    parser.add_argument("--rbf-initial-scale", type=float, default=DEFAULT_RBF_INITIAL_SCALE, help="Initial homotopy alpha used by rbf/full_rbf.")
    parser.add_argument("--rbf-residual-scale", type=float, default=DEFAULT_RBF_RESIDUAL_SCALE, help="Final homotopy alpha used by rbf/full_rbf.")
    parser.add_argument("--rbf-homotopy-ramp-steps", type=int, default=DEFAULT_RBF_HOMOTOPY_RAMP_STEPS, help="Control steps used to ramp rbf/full_rbf alpha from initial to final.")
    parser.add_argument("--full-rbf-adaptation-gain", type=float, default=DEFAULT_FULL_RBF_ADAPTATION_GAIN, help="Adaptation gain for the full-weight RBFNN.")
    parser.add_argument("--full-rbf-leak", type=float, default=DEFAULT_FULL_RBF_LEAK, help="Leak coefficient for the full-weight RBFNN.")
    parser.add_argument("--full-rbf-weight-limit", type=float, default=DEFAULT_FULL_RBF_WEIGHT_LIMIT, help="Absolute limit for each full-weight RBFNN weight.")
    parser.add_argument("--full-rbf-torque-limit", type=_float_list, default=DEFAULT_FULL_RBF_TORQUE_LIMIT, help="Scalar or 6-D full-weight RBFNN torque output limit.")
    parser.add_argument("--full-rbf-initial-weight-path", type=str, default=DEFAULT_FULL_RBF_INITIAL_WEIGHT_PATH, help="Optional npz path containing full_rbf_weights used as the initial W.")
    parser.add_argument("--full-rbf-robust-d-init", type=float, default=DEFAULT_FULL_RBF_ROBUST_D_INIT, help="Initial d_hat for the full_rbf adaptive robust term.")
    parser.add_argument("--full-rbf-robust-d-min", type=float, default=DEFAULT_FULL_RBF_ROBUST_D_MIN, help="Minimum d_hat for the full_rbf adaptive robust term.")
    parser.add_argument("--full-rbf-robust-d-max", type=float, default=DEFAULT_FULL_RBF_ROBUST_D_MAX, help="Maximum d_hat for the full_rbf adaptive robust term.")
    parser.add_argument("--full-rbf-robust-gamma", type=float, default=DEFAULT_FULL_RBF_ROBUST_GAMMA, help="Adaptation gain gamma_d for the full_rbf adaptive robust term.")
    parser.add_argument("--full-rbf-robust-sigma", type=float, default=DEFAULT_FULL_RBF_ROBUST_SIGMA, help="Leak gain sigma_d for the full_rbf adaptive robust term.")
    parser.add_argument("--full-rbf-robust-rho", type=float, default=DEFAULT_FULL_RBF_ROBUST_RHO, help="Initial rho(t) for the full_rbf adaptive robust term.")
    parser.add_argument("--full-rbf-robust-rho-decay", type=float, default=DEFAULT_FULL_RBF_ROBUST_RHO_DECAY, help="Exponential decay rate for full_rbf rho(t).")
    parser.add_argument("--full-rbf-robust-rho-min", type=float, default=DEFAULT_FULL_RBF_ROBUST_RHO_MIN, help="Minimum rho(t) for the full_rbf adaptive robust term.")
    parser.add_argument("--rbf-seed", type=int, default=DEFAULT_RBF_SEED, help="Random seed for RBF centers.")
    parser.add_argument("--train-rbf-save-data", type=_bool_arg, default=DEFAULT_TRAIN_RBF_SAVE_DATA, help="Whether to save collected full-RBF training samples.")
    parser.add_argument("--train-rbf-fit-at-end", type=_bool_arg, default=DEFAULT_TRAIN_RBF_FIT_AT_END, help="Whether to fit full-RBF initial weights after the rollout.")
    parser.add_argument("--train-rbf-subtract-fi", type=_bool_arg, default=DEFAULT_TRAIN_RBF_SUBTRACT_FI, help="Subtract J^T F_I from the full-RBF target torque before fitting.")
    parser.add_argument("--train-rbf-data-path", type=str, default=DEFAULT_TRAIN_RBF_DATA_PATH, help="Path to save collected full-RBF training samples.")
    parser.add_argument("--train-rbf-weight-path", type=str, default=DEFAULT_TRAIN_RBF_WEIGHT_PATH, help="Path to save fitted full-RBF initial weights.")
    parser.add_argument("--train-rbf-ridge-lambda", type=float, default=DEFAULT_TRAIN_RBF_RIDGE_LAMBDA, help="Ridge lambda used to fit full-RBF initial weights.")

    parser.add_argument("--max-arm-joint-speed", type=float, default=DEFAULT_MAX_ARM_JOINT_SPEED, help="Maximum arm joint speed in rad/s for IK target tracking.")
    parser.add_argument("--ik-replan-interval", type=int, default=DEFAULT_IK_REPLAN_INTERVAL, help="Recompute IK every N align control steps; 1 means every step.")
    parser.add_argument("--wrench-plot-path", type=str, default=DEFAULT_WRENCH_PLOT_PATH, help="Path to save the step 3-5 world-frame EEF wrench plot.")
    parser.add_argument("--show-wrench-plot", action="store_true", default=DEFAULT_SHOW_WRENCH_PLOT, help="Show the wrench plot window after simulation.")

    parser.add_argument("--kp", type=_float_list, default=DEFAULT_KP, help="Scalar or comma-separated 10-D PD kp.")
    parser.add_argument("--damping-ratio", type=_float_list, default=DEFAULT_DAMPING_RATIO, help="Scalar or comma-separated 10-D damping ratio.")
    parser.add_argument("--gripper-kp", type=float, default=DEFAULT_GRIPPER_KP, help="Override active gripper joint kp only.")
    parser.add_argument("--gripper-damping-ratio", type=float, default=DEFAULT_GRIPPER_DAMPING_RATIO, help="Override active gripper joint damping ratio only.")
    parser.add_argument("--ki", type=_float_list, default=DEFAULT_KI, help="Scalar or comma-separated 10-D integral gain.")
    parser.add_argument("--effort-limits", type=_float_list, default=DEFAULT_EFFORT_LIMITS, help="Scalar or comma-separated 10-D torque limits.")
    parser.add_argument("--object-qpos", type=_float_list, default=DEFAULT_OBJECT_QPOS, help="Comma-separated initial object qpos: x,y,z,qw,qx,qy,qz.")

    args = parser.parse_args()
    if args.dt <= 0.0:
        parser.error("--dt must be > 0")
    if args.print_interval < 1:
        parser.error("--print-interval must be >= 1")
    if args.step4_verbose_steps < 0:
        parser.error("--step4-verbose-steps must be >= 0")
    for name in ("hold_steps", "circle_steps", "pregrasp_steps", "align_steps", "close_steps", "step3_1_steps", "pre_weld_steps", "step4_1_steps", "lift_steps", "step5_1_steps", "step6_steps", "step7_steps"):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be >= 0")
    if args.hold_steps + args.circle_steps + args.pregrasp_steps + args.align_steps + args.close_steps + args.step3_1_steps + args.pre_weld_steps + args.step4_1_steps + args.lift_steps + args.step5_1_steps + args.step6_steps + args.step7_steps < 1:
        parser.error("--hold-steps + --circle-steps + --pregrasp-steps + --align-steps + --close-steps + --step3-1-steps + --pre-weld-steps + --step4-1-steps + --lift-steps + --step5-1-steps + --step6-steps + --step7-steps must be >= 1")
    if args.circle_radius < 0.0:
        parser.error("--circle-radius must be >= 0")
    if args.circle_period <= 0.0:
        parser.error("--circle-period must be > 0")
    if args.step7_circle_radius < 0.0:
        parser.error("--step7-circle-radius must be >= 0")
    if args.step7_circle_period <= 0.0:
        parser.error("--step7-circle-period must be > 0")
    if args.pregrasp_x_offset < 0.0:
        parser.error("--pregrasp-x-offset must be >= 0")
    if not -0.91 <= args.gripper_close_qpos <= 0.0:
        parser.error("--gripper-close-qpos must be in XML joint range [-0.91, 0]")
    if args.lift_height < 0.0:
        parser.error("--lift-height must be >= 0")
    if args.step6_lift_height < 0.0:
        parser.error("--step6-lift-height must be >= 0")
    if args.max_arm_joint_speed <= 0.0:
        parser.error("--max-arm-joint-speed must be > 0")
    if args.ik_replan_interval < 1:
        parser.error("--ik-replan-interval must be >= 1")
    if args.impedance_z_damping_k1 < 0.0:
        parser.error("--impedance-z-damping-k1 must be >= 0")
    if args.impedance_z_damping_k2 < 0.0:
        parser.error("--impedance-z-damping-k2 must be >= 0")
    if args.impedance_si_feedback_gain is not None and len(np.asarray(args.impedance_si_feedback_gain, dtype=np.float64).reshape(-1)) not in (1, 6):
        parser.error("--impedance-si-feedback-gain must have 1 or 6 values")
    if args.debug_z_gain is not None and len(np.asarray(args.debug_z_gain, dtype=np.float64).reshape(-1)) not in (1, 6):
        parser.error("--debug-z-gain must have 1 or 6 values")
    if args.impedance_arm_torque_limit is not None and len(np.asarray(args.impedance_arm_torque_limit, dtype=np.float64).reshape(-1)) not in (1, 6):
        parser.error("--impedance-arm-torque-limit must have 1 or 6 values")
    if args.impedance_arm_torque_limit is not None and np.any(np.asarray(args.impedance_arm_torque_limit, dtype=np.float64).reshape(-1) < 0.0):
        parser.error("--impedance-arm-torque-limit must be >= 0")
    if args.debug_z_gain is not None and np.any(np.asarray(args.debug_z_gain, dtype=np.float64).reshape(-1) < 0.0):
        parser.error("--debug-z-gain must be >= 0")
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
    if args.rbf_initial_scale < 0.0:
        parser.error("--rbf-initial-scale must be >= 0")
    if args.rbf_initial_scale > 1.0:
        parser.error("--rbf-initial-scale must be <= 1")
    if args.rbf_residual_scale < 0.0:
        parser.error("--rbf-residual-scale must be >= 0")
    if args.rbf_residual_scale > 1.0:
        parser.error("--rbf-residual-scale must be <= 1")
    if args.rbf_homotopy_ramp_steps < 0:
        parser.error("--rbf-homotopy-ramp-steps must be >= 0")
    if args.full_rbf_adaptation_gain < 0.0:
        parser.error("--full-rbf-adaptation-gain must be >= 0")
    if args.full_rbf_leak < 0.0:
        parser.error("--full-rbf-leak must be >= 0")
    if args.full_rbf_weight_limit <= 0.0:
        parser.error("--full-rbf-weight-limit must be > 0")
    if args.full_rbf_torque_limit is not None and len(np.asarray(args.full_rbf_torque_limit, dtype=np.float64).reshape(-1)) not in (1, 6):
        parser.error("--full-rbf-torque-limit must have 1 or 6 values")
    if args.full_rbf_torque_limit is not None and np.any(np.asarray(args.full_rbf_torque_limit, dtype=np.float64).reshape(-1) < 0.0):
        parser.error("--full-rbf-torque-limit must be >= 0")
    if args.full_rbf_robust_d_min < 0.0:
        parser.error("--full-rbf-robust-d-min must be >= 0")
    if args.full_rbf_robust_d_max < args.full_rbf_robust_d_min:
        parser.error("--full-rbf-robust-d-max must be >= --full-rbf-robust-d-min")
    if not args.full_rbf_robust_d_min <= args.full_rbf_robust_d_init <= args.full_rbf_robust_d_max:
        parser.error("--full-rbf-robust-d-init must be within [--full-rbf-robust-d-min, --full-rbf-robust-d-max]")
    if args.full_rbf_robust_gamma < 0.0:
        parser.error("--full-rbf-robust-gamma must be >= 0")
    if args.full_rbf_robust_sigma < 0.0:
        parser.error("--full-rbf-robust-sigma must be >= 0")
    if args.full_rbf_robust_rho <= 0.0:
        parser.error("--full-rbf-robust-rho must be > 0")
    if args.full_rbf_robust_rho_decay < 0.0:
        parser.error("--full-rbf-robust-rho-decay must be >= 0")
    if args.full_rbf_robust_rho_min < 0.0:
        parser.error("--full-rbf-robust-rho-min must be >= 0")
    if args.train_rbf_ridge_lambda < 0.0:
        parser.error("--train-rbf-ridge-lambda must be >= 0")
    if args.gripper_kp is not None and args.gripper_kp <= 0.0:
        parser.error("--gripper-kp must be > 0")
    if args.gripper_damping_ratio is not None and args.gripper_damping_ratio < 0.0:
        parser.error("--gripper-damping-ratio must be >= 0")
    if args.object_qpos is not None and len(args.object_qpos) != 7:
        parser.error("--object-qpos must have 7 values: x,y,z,qw,qx,qy,qz")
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
    debug_control_law = debug_control_law_from_controller_name(args.step4_controller)
    if debug_control_law == "full_rbf":
        debug_control_law = "z"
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
        "torque_limits": (
            args.impedance_arm_torque_limit[0]
            if isinstance(args.impedance_arm_torque_limit, list) and len(args.impedance_arm_torque_limit) == 1
            else args.impedance_arm_torque_limit
        ),
        "debug_control_law": debug_control_law,
        "debug_z_gain": (
            args.debug_z_gain[0]
            if isinstance(args.debug_z_gain, list) and len(args.debug_z_gain) == 1
            else args.debug_z_gain
        ),
    }
    return config


def make_rbf_impedance_arm_controllers(env, args, controller_name="rbf"):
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
        "torque_limits": (
            args.impedance_arm_torque_limit[0]
            if isinstance(args.impedance_arm_torque_limit, list) and len(args.impedance_arm_torque_limit) == 1
            else args.impedance_arm_torque_limit
        ),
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
        "rbf_initial_scale": args.rbf_initial_scale,
        "rbf_residual_scale": args.rbf_residual_scale,
        "rbf_homotopy_ramp_steps": args.rbf_homotopy_ramp_steps,
        "full_rbf_adaptation_gain": args.full_rbf_adaptation_gain,
        "full_rbf_leak": args.full_rbf_leak,
        "full_rbf_weight_limit": args.full_rbf_weight_limit,
        "full_rbf_torque_limit": (
            args.full_rbf_torque_limit[0]
            if isinstance(args.full_rbf_torque_limit, list) and len(args.full_rbf_torque_limit) == 1
            else args.full_rbf_torque_limit
        ),
        "full_rbf_robust_d_init": args.full_rbf_robust_d_init,
        "full_rbf_robust_d_min": args.full_rbf_robust_d_min,
        "full_rbf_robust_d_max": args.full_rbf_robust_d_max,
        "full_rbf_robust_gamma": args.full_rbf_robust_gamma,
        "full_rbf_robust_sigma": args.full_rbf_robust_sigma,
        "full_rbf_robust_rho": args.full_rbf_robust_rho,
        "full_rbf_robust_rho_decay": args.full_rbf_robust_rho_decay,
        "full_rbf_robust_rho_min": args.full_rbf_robust_rho_min,
        "rbf_seed": args.rbf_seed,
        "debug_control_law": debug_control_law_from_controller_name(controller_name),
        "debug_z_gain": (
            args.debug_z_gain[0]
            if isinstance(args.debug_z_gain, list) and len(args.debug_z_gain) == 1
            else args.debug_z_gain
        ),
    }
    if args.full_rbf_initial_weight_path is not None:
        rbf_config["full_rbf_initial_weights"] = load_full_rbf_weights(args.full_rbf_initial_weight_path)
    return [
        RBFSingleArmImpedanceTorqueController(
            model=env.model,
            data=env.data,
            arm_joint_ids=env.arm_joint_ids,
            arm_actuator_ids=env.arm_actuator_ids,
            eef_site_id=env.eef_site_ids[0],
            arm_base_body_id=env.arm_base_body_ids[0],
            timestep=env.timestep_control,
            **rbf_config,
        )
    ]


def debug_control_law_from_controller_name(controller_name):
    return {
        "debug_z": "z",
        "rbf": "paper",
        "full_rbf": "full_rbf",
    }.get(controller_name, "paper")


def uses_rbf_controller(controller_name):
    return controller_name in CONTROLLER_CHOICES


def format_rbf_tracking_extra(tracking):
    if "rbf_theta_hat" not in tracking:
        return ""
    return (
        f"rbf_theta_hat={tracking.get('rbf_theta_hat')} "
        f"rbf_excitation={tracking.get('rbf_excitation')} "
        f"rbf_initial_scale={tracking.get('rbf_initial_scale')} "
        f"rbf_residual_scale={tracking.get('rbf_residual_scale')} "
        f"rbf_enabled_step={tracking.get('rbf_enabled_step')} "
        f"rbf_homotopy_alpha={tracking.get('rbf_homotopy_alpha')} "
        f"paper_condition_margin={tracking.get('paper_condition_margin')} "
        f"paper_condition_satisfied={tracking.get('paper_condition_satisfied')} "
        f"paper_condition_damping_term={tracking.get('paper_condition_damping_term')} "
        f"paper_condition_varrho_theta={tracking.get('paper_condition_varrho_theta')} "
        f"paper_condition_jz_norm_sq={tracking.get('paper_condition_jz_norm_sq')} "
        f"safe_torque_norm={np.linalg.norm(tracking.get('safe_torque', np.zeros(6)))} "
        f"paper_torque_norm={np.linalg.norm(tracking.get('paper_torque', np.zeros(6)))} "
        f"use_fi_torque={tracking.get('use_internal_wrench_torque')} "
        f"internal_wrench_world_norm={np.linalg.norm(tracking.get('internal_wrench_world', np.zeros(6)))} "
        f"internal_wrench_base_norm={np.linalg.norm(tracking.get('internal_wrench_base', np.zeros(6)))} "
        f"raw_fi_torque_norm={np.linalg.norm(tracking.get('raw_internal_wrench_torque', np.zeros(6)))} "
        f"fi_torque_norm={np.linalg.norm(tracking.get('internal_wrench_torque', np.zeros(6)))} "
        f"rbf_torque_norm={np.linalg.norm(tracking.get('rbf_torque', np.zeros(6)))} "
        f"full_rbf_torque_norm={np.linalg.norm(tracking.get('full_rbf_torque', np.zeros(6)))} "
        f"full_rbf_target_norm={np.linalg.norm(tracking.get('full_rbf_target_torque', np.zeros(6)))} "
        f"full_rbf_error_norm={tracking.get('full_rbf_error_norm')} "
        f"full_rbf_weight_norm={tracking.get('full_rbf_weight_norm')} "
        f"full_rbf_weight_dot_norm={tracking.get('full_rbf_weight_dot_norm')} "
        f"full_rbf_z_torque_norm={np.linalg.norm(tracking.get('full_rbf_z_torque', np.zeros(6)))} "
        f"full_rbf_robust_d_hat={tracking.get('full_rbf_robust_d_hat')} "
        f"full_rbf_robust_d_dot={tracking.get('full_rbf_robust_d_dot')} "
        f"full_rbf_robust_rho={tracking.get('full_rbf_robust_rho')} "
        f"full_rbf_robust_excitation={tracking.get('full_rbf_robust_excitation')} "
        f"full_rbf_robust_torque_norm={np.linalg.norm(tracking.get('full_rbf_robust_torque', np.zeros(6)))} "
    )


def make_arm_joint_trajectory(current_action, target_action, max_joint_speed, dt):
    start_action = np.asarray(current_action, dtype=np.float64).copy()
    target_action = np.asarray(target_action, dtype=np.float64)
    max_step = float(max_joint_speed) * float(dt)
    current_qpos = start_action[3:9]
    target_qpos = target_action[3:9]
    delta = (target_qpos - current_qpos + np.pi) % (2.0 * np.pi) - np.pi

    max_delta = float(np.max(np.abs(delta)))
    num_waypoints = max(1, int(np.ceil(max_delta / max_step)))
    trajectory = []
    for waypoint_id in range(1, num_waypoints + 1):
        ratio = waypoint_id / num_waypoints
        waypoint = start_action.copy()
        waypoint[3:9] = start_action[3:9] + ratio * delta
        trajectory.append(waypoint)
    return trajectory


def get_arm_joint_error(env, action):
    target_q = np.asarray(action[3:9], dtype=np.float64)
    current_q = env.arm_qpos_left
    err = (target_q - current_q + np.pi) % (2.0 * np.pi) - np.pi
    return err, float(np.linalg.norm(err)), float(np.max(np.abs(err)))


def append_eef_wrench_sample(wrench_log, phase_name, phase_step, info, env):
    wrench_log["time"].append(float(info["time"]))
    wrench_log["phase"].append(phase_name)
    wrench_log["phase_step"].append(int(phase_step))
    wrench_log["wrench_world"].append(env.eef_wrench_world.copy())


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
    wrench = np.asarray(wrench_log["wrench_world"], dtype=np.float64)[:, 0, :]
    component_names = ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharex=True)
    for axis_id in range(3):
        axes[0].plot(time, wrench[:, axis_id], label=component_names[axis_id])
        axes[1].plot(time, wrench[:, axis_id + 3], label=component_names[axis_id + 3])

    axes[0].set_title("EEF force in world frame")
    axes[0].set_ylabel("Force [N]")
    axes[1].set_title("EEF torque in world frame")
    axes[1].set_ylabel("Torque [N*m]")
    for ax in axes:
        ax.grid(True)
        ax.legend(loc="best")
        ax.set_xlabel("Time [s]")

    for boundary_idx in np.flatnonzero(phase[1:] != phase[:-1]) + 1:
        boundary_time = time[boundary_idx]
        boundary_phase = phase[boundary_idx]
        for ax in axes:
            ax.axvline(boundary_time, color="k", linestyle="--", linewidth=0.8, alpha=0.5)
        axes[0].text(
            boundary_time,
            1.02,
            boundary_phase,
            transform=axes[0].get_xaxis_transform(),
            rotation=30,
            va="bottom",
            ha="left",
        )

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


def print_status(global_step, phase_name, phase_step, info, env, action, grasp_site_pose=None, extra=""):
    arm_err, arm_err_norm, arm_err_max = get_arm_joint_error(env, action)
    eef_xyz = env.eef_pose[0, :3]
    grasp_err = None
    if grasp_site_pose is not None:
        grasp_err = float(np.linalg.norm(eef_xyz - grasp_site_pose[:3]))
    print(
        f"step={global_step:04d} "
        f"phase={phase_name} "
        f"phase_step={phase_step:04d} "
        f"time={info['time']:.3f} "
        f"ncon={info['ncon']} "
        f"grasp_weld_active={env.grasp_weld_active} "
        f"arm_err_norm={arm_err_norm:.6f} "
        f"arm_err_max={arm_err_max:.6f} "
        f"arm_err={arm_err} "
        f"gripper_qpos={env.gripper_qpos} "
        f"gripper_target={args_gripper_target(action)} "
        f"gripper_distance={env.gripper_distance} "
        f"object_xyz={env.object_pose[:3]} "
        f"eef_xyz={eef_xyz} "
        f"eef_grasp_err={grasp_err} "
        f"{extra}\n"
    )


def args_gripper_target(action):
    return float(np.asarray(action, dtype=np.float64).reshape(-1)[9])


def main():
    args = parse_args()
    config = build_env_config(args)
    wrench_log = {"time": [], "phase": [], "phase_step": [], "wrench_world": []}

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

        default_impedance_arm_torque_controllers = env.impedance_arm_torque_controllers
        rbf_impedance_arm_torque_controllers = {}
        active_tracking_controller_name = None
        rbf_enabled_step_count = 0
        rbf_training_buffer = FullRBFTrainingBuffer(subtract_fi=args.train_rbf_subtract_fi)

        def reset_internal_force_runtime_state():
            for impedance_controller in env.internal_force_impedance_controllers:
                impedance_controller.reset()
            for arm_torque_controller in env.impedance_arm_torque_controllers:
                if hasattr(arm_torque_controller, "_prev_jac_rel"):
                    arm_torque_controller._prev_jac_rel = None
                if hasattr(arm_torque_controller, "_prev_rho_dot_d"):
                    arm_torque_controller._prev_rho_dot_d = None
                if hasattr(arm_torque_controller, "last_info"):
                    arm_torque_controller.last_info = {}
            env.internal_force_si_integral[:] = 0.0
            env.internal_force_si[:] = 0.0

        def activate_tracking_controller(controller_name):
            nonlocal active_tracking_controller_name, rbf_impedance_arm_torque_controllers
            should_reset = controller_name != active_tracking_controller_name
            if uses_rbf_controller(controller_name):
                if controller_name not in rbf_impedance_arm_torque_controllers:
                    rbf_impedance_arm_torque_controllers[controller_name] = make_rbf_impedance_arm_controllers(
                        env,
                        args,
                        controller_name=controller_name,
                    )
                env.impedance_arm_torque_controllers = rbf_impedance_arm_torque_controllers[controller_name]
            else:
                env.impedance_arm_torque_controllers = default_impedance_arm_torque_controllers
                debug_control_law = debug_control_law_from_controller_name(controller_name)
                for controller in env.impedance_arm_torque_controllers:
                    controller.debug_control_law = debug_control_law
            if should_reset:
                reset_internal_force_runtime_state()
                active_tracking_controller_name = controller_name

        def sync_rbf_homotopy_step(controller_name):
            if not uses_rbf_controller(controller_name):
                return
            for arm_torque_controller in env.impedance_arm_torque_controllers:
                if hasattr(arm_torque_controller, "rbf_time"):
                    arm_torque_controller.rbf_time = rbf_enabled_step_count * env.timestep_control

        def count_rbf_enabled_step(controller_name):
            nonlocal rbf_enabled_step_count
            if uses_rbf_controller(controller_name):
                rbf_enabled_step_count += 1

        def reset_rbf_learning_state(controller_name):
            if not uses_rbf_controller(controller_name):
                return
            if controller_name not in rbf_impedance_arm_torque_controllers:
                rbf_impedance_arm_torque_controllers[controller_name] = make_rbf_impedance_arm_controllers(
                    env,
                    args,
                    controller_name=controller_name,
                )
            for arm_torque_controller in rbf_impedance_arm_torque_controllers[controller_name]:
                arm_torque_controller.reset()

        def collect_full_rbf_training_sample(info, phase_name):
            arm_info = info.get("control", {}).get("modules", {}).get("arm", {})
            if arm_info.get("mode") not in ("internal_force_impedance", "eef_internal_force_impedance"):
                return
            robot_info = arm_info["robots"]["robot_1"]
            tracking = robot_info.get("arm_tracking_state", {})
            rbf_training_buffer.append_from_tracking(
                tracking,
                phase_name=phase_name,
                grasp_active=env.grasp_weld_active,
            )

        print("Action dimension:", env.num_actions)
        print("Action names:")
        for i, name in enumerate(env.joint_names):
            print(f"  {i:02d}: {name}")
        print("Initial object pose [x y z qw qx qy qz]:", env.object_pose)
        print(
            "Task schedule: "
            f"hold_steps={args.hold_steps}, "
            f"circle_steps={args.circle_steps}, "
            f"pregrasp_steps={args.pregrasp_steps}, "
            f"align_steps={args.align_steps}, "
            f"close_steps={args.close_steps}, "
            f"step3_1_steps={args.step3_1_steps}, "
            f"pre_weld_steps={args.pre_weld_steps}, "
            f"step4_1_steps={args.step4_1_steps}, "
            f"lift_steps={args.lift_steps}, "
            f"step5_1_steps={args.step5_1_steps}, "
            f"step6_steps={args.step6_steps}, "
            f"step7_steps={args.step7_steps}"
        )
        print(f"Grasp target site: {args.grasp_site}")
        print(f"Max arm joint speed: {args.max_arm_joint_speed} rad/s")
        print(f"Gripper close target qpos: {args.gripper_close_qpos} rad")
        print(f"Enable grasp weld at step 4 start: {args.enable_grasp_weld}")
        print(f"Step 1 controller: {args.step1_controller}")
        print(f"Step 1.5 controller: {args.step1_5_controller}")
        print(f"Step 1.5 YOZ circle radius/period: {args.circle_radius}/{args.circle_period}")
        print(f"Step 1.6 controller: {args.step1_6_controller}")
        print(f"Step 1.6 pre-grasp negative-x offset: {args.pregrasp_x_offset}")
        print(f"Step 2 controller: {args.step2_controller}")
        print(f"Step 3 controller: {args.step3_controller}")
        print(f"Enable step 3.1: {args.enable_step3_1}")
        print(f"Step 3.1 controller: {args.step3_1_controller}")
        print(f"Step 3.1 reset RBF: {args.step3_1_reset_rbf}")
        print(f"Step 3.1 reset homotopy: {args.step3_1_reset_homotopy}")
        print(f"Step 4 controller: {args.step4_controller}")
        print(f"Step 4 verbose first steps: {args.step4_verbose_steps}")
        print(f"Enable step 4.1: {args.enable_step4_1}")
        print(f"Step 4.1 controller: {args.step4_1_controller}")
        print(f"Step 4.1 reset RBF: {args.step4_1_reset_rbf}")
        print(f"Step 4.1 reset homotopy: {args.step4_1_reset_homotopy}")
        print(f"Step 5 controller: {args.step5_controller}")
        print(f"Step 5 reset RBF: {args.step5_reset_rbf}")
        print(f"Step 5 reset homotopy: {args.step5_reset_homotopy}")
        print(f"Step 5.1 controller: {args.step5_1_controller}")
        print(f"Step 5.1 reset RBF: {args.step5_1_reset_rbf}")
        print(f"Step 5.1 reset homotopy: {args.step5_1_reset_homotopy}")
        print(f"Step 6 controller: {args.step6_controller}")
        print(f"Step 6 reset RBF: {args.step6_reset_rbf}")
        print(f"Step 6 reset homotopy: {args.step6_reset_homotopy}")
        print(f"Step 6 lift height relative to step 5 target: {args.step6_lift_height} m")
        print(f"Step 7 controller: {args.step7_controller}")
        print(f"Step 7 reset RBF: {args.step7_reset_rbf}")
        print(f"Step 7 reset homotopy: {args.step7_reset_homotopy}")
        print(f"Step 7 YOZ circle radius/period: {args.step7_circle_radius}/{args.step7_circle_period}")
        print(f"Impedance Lambda: {args.impedance_si_feedback_gain}")
        print(f"Impedance z damping k1/k2: {args.impedance_z_damping_k1}/{args.impedance_z_damping_k2}")
        print(f"Impedance use J^T F_I torque: {args.impedance_use_internal_wrench_torque}")
        print(f"Impedance use model compensation: {args.impedance_use_model_compensation}")
        print(f"Impedance use bias compensation: {args.impedance_use_bias_compensation}")
        print(f"Impedance use task PD baseline: {args.impedance_use_task_pd_baseline}")
        print(f"Impedance arm torque limit: {args.impedance_arm_torque_limit}")
        print(f"Debug z gain Kz: {args.debug_z_gain}")
        if any(uses_rbf_controller(name) for name in (args.step1_controller, args.step1_5_controller, args.step1_6_controller, args.step2_controller, args.step3_controller, args.step3_1_controller, args.step4_controller, args.step4_1_controller, args.step5_controller, args.step5_1_controller, args.step6_controller, args.step7_controller)):
            print("At least one phase uses RBF impedance arm torque controller.")
            print(f"RBF use compensation: {args.rbf_use_compensation}")
            print(f"RBF use J^T F_I torque: {args.rbf_use_internal_wrench_torque}")
            print(f"RBF centers/width: {args.rbf_num_centers}/{args.rbf_width}")
            print(f"RBF theta init/min/max: {args.rbf_theta_init}/{args.rbf_theta_min}/{args.rbf_theta_max}")
            print(f"RBF adaptation gain/leak: {args.rbf_adaptation_gain}/{args.rbf_leak}")
            print(f"RBF varrho/decay/min: {args.rbf_varrho}/{args.rbf_varrho_decay}/{args.rbf_varrho_min}")
            print(f"RBF torque limit: {args.rbf_torque_limit}")
            print(f"RBF homotopy initial alpha: {args.rbf_initial_scale}")
            print(f"RBF homotopy final alpha: {args.rbf_residual_scale}")
            print(f"RBF homotopy ramp steps: {args.rbf_homotopy_ramp_steps}")
            print(f"Full RBF adaptation gain/leak: {args.full_rbf_adaptation_gain}/{args.full_rbf_leak}")
            print(f"Full RBF weight limit: {args.full_rbf_weight_limit}")
            print(f"Full RBF torque limit: {args.full_rbf_torque_limit}")
            print(f"Full RBF initial weight path: {args.full_rbf_initial_weight_path}")
        print(f"Lift height: {args.lift_height} m")
        print(f"IK replan interval: {args.ik_replan_interval} control steps")
        print(f"Wrench plot path: {args.wrench_plot_path}")
        print(f"Train full RBF save data: {args.train_rbf_save_data}")
        print(f"Train full RBF fit at end: {args.train_rbf_fit_at_end}")
        print(f"Train full RBF subtract FI from target: {args.train_rbf_subtract_fi}")
        print(f"Train full RBF data path: {args.train_rbf_data_path}")
        print(f"Train full RBF weight path: {args.train_rbf_weight_path}")
        print(f"Train full RBF ridge lambda: {args.train_rbf_ridge_lambda}")

        global_step = 0
        target_action = action.copy()
        arm_joint_trajectory = []
        trajectory_index = 0
        last_ik_replan_align_step = None

        # =========================
        # Step 1: 用debug_z链路保持初始末端参考
        # =========================
        phase_name = f"{args.step1_controller}_hold"
        env.set_grasp_welds(False)
        activate_tracking_controller(args.step1_controller)
        step1_base_target = action[0:3].copy()
        step1_desired_eef_pose = env.eef_pose[0].copy()
        step1_desired_eef_twist = np.zeros(6, dtype=np.float64)
        print(f"Step 1 base target qpos: {step1_base_target}")
        print(f"Step 1 desired EEF pose: {step1_desired_eef_pose}")
        print(f"Step 1 tracking controller: {args.step1_controller}")
        for hold_step in range(args.hold_steps):
            sync_rbf_homotopy_step(args.step1_controller)
            info = env.step({
                "base": {
                    "mode": "position",
                    "target": step1_base_target,
                },
                "arm": {
                    "mode": "eef_internal_force_impedance",
                    "desired_eef_pose": step1_desired_eef_pose,
                    "desired_eef_twist": step1_desired_eef_twist,
                    "desired_internal_wrench": env.internal_wrench_world.copy(),
                },
                "gripper": {
                    "mode": "position",
                    "target": action[9],
                },
            })
            count_rbf_enabled_step(args.step1_controller)
            action = info["control"]["target_qpos"].copy()
            collect_full_rbf_training_sample(info, phase_name)
            should_print_step1 = (
                hold_step < args.step4_verbose_steps
                or global_step % args.print_interval == 0
                or hold_step == args.hold_steps - 1
            )
            if should_print_step1:
                extra = ""
                arm_info = info["control"]["modules"]["arm"]
                if arm_info.get("mode") in ("internal_force_impedance", "eef_internal_force_impedance"):
                    robot_info = arm_info["robots"]["robot_1"]
                    tracking = robot_info["arm_tracking_state"]
                    x_d = np.asarray(robot_info["desired_eef_pose"], dtype=np.float64)
                    x_c = np.asarray(robot_info["x_c_pose"], dtype=np.float64)
                    x_e = env.eef_pose[0].copy()
                    xc_minus_xd = pose_delta_6d(x_c, x_d)
                    xc_minus_xe = pose_delta_6d(x_c, x_e)
                    qvel = np.asarray(tracking.get("qvel", np.zeros(6)), dtype=np.float64)
                    rho_dot_d = np.asarray(tracking.get("rho_dot_d", np.zeros(6)), dtype=np.float64)
                    debug_qdd_cmd = np.asarray(tracking.get("debug_qdd_cmd", np.zeros(6)), dtype=np.float64)
                    torque_after_clip = np.asarray(tracking.get("torque", np.zeros(6)), dtype=np.float64)
                    z = np.asarray(tracking.get("z", np.zeros(6)), dtype=np.float64)
                    jacobian = np.asarray(tracking.get("jacobian", np.zeros((6, 6))), dtype=np.float64)
                    rbf_extra = format_rbf_tracking_extra(tracking)
                    extra = (
                        f"si_norm={np.linalg.norm(arm_info['si'], axis=1)} "
                        f"arm_torque_norm={np.linalg.norm(arm_info['arm_torque'], axis=1)} "
                        f"control_mode={tracking.get('control_mode')} "
                        f"{rbf_extra}"
                        f"xc_minus_xd={xc_minus_xd} "
                        f"xc_minus_xd_norm={np.linalg.norm(xc_minus_xd)} "
                        f"xc_minus_xe={xc_minus_xe} "
                        f"xc_minus_xe_norm={np.linalg.norm(xc_minus_xe)} "
                        f"qvel_norm={np.linalg.norm(qvel)} "
                        f"rho_dot_d_norm={np.linalg.norm(rho_dot_d)} "
                        f"z_norm={np.linalg.norm(z)} "
                        f"Jz_norm={np.linalg.norm(jacobian @ z)} "
                        f"debug_qdd_cmd_norm={np.linalg.norm(debug_qdd_cmd)} "
                        f"torque_after_clip_norm={np.linalg.norm(torque_after_clip)} "
                        f"torque_limits={tracking.get('torque_limits')} "
                    )
                print_status(global_step, phase_name, hold_step, info, env, action, extra=extra)
            global_step += 1

        # =========================
        # Step 1.5: 以当前末端位置为圆心，在世界YOZ平面跟踪圆轨迹
        # =========================
        phase_name = f"{args.step1_5_controller}_yoz_circle"
        activate_tracking_controller(args.step1_5_controller)
        circle_center_pose = env.eef_pose[0].copy()
        circle_center_xyz = circle_center_pose[:3].copy()
        circle_orientation = circle_center_pose[3:7].copy()
        circle_omega = 2.0 * np.pi / args.circle_period
        print(f"Step 1.5 circle center EEF pose: {circle_center_pose}")
        print(f"Step 1.5 tracking controller: {args.step1_5_controller}")
        for circle_step in range(args.circle_steps):
            circle_time = circle_step * args.dt
            circle_phase = circle_omega * circle_time
            circle_pose = circle_center_pose.copy()
            circle_pose[0] = circle_center_xyz[0]
            circle_pose[1] = circle_center_xyz[1] + args.circle_radius * np.cos(circle_phase)
            circle_pose[2] = circle_center_xyz[2] + args.circle_radius * np.sin(circle_phase)
            circle_pose[3:7] = circle_orientation

            circle_twist = np.zeros(6, dtype=np.float64)
            circle_twist[1] = -args.circle_radius * circle_omega * np.sin(circle_phase)
            circle_twist[2] = args.circle_radius * circle_omega * np.cos(circle_phase)

            circle_acc = np.zeros(6, dtype=np.float64)
            circle_acc[1] = -args.circle_radius * circle_omega * circle_omega * np.cos(circle_phase)
            circle_acc[2] = -args.circle_radius * circle_omega * circle_omega * np.sin(circle_phase)

            sync_rbf_homotopy_step(args.step1_5_controller)
            info = env.step({
                "base": {
                    "mode": "position",
                    "target": step1_base_target,
                },
                "arm": {
                    "mode": "eef_internal_force_impedance",
                    "desired_eef_pose": circle_pose,
                    "desired_eef_twist": circle_twist,
                    "desired_eef_acc": circle_acc,
                    "desired_internal_wrench": env.internal_wrench_world.copy(),
                },
                "gripper": {
                    "mode": "position",
                    "target": action[9],
                },
            })
            count_rbf_enabled_step(args.step1_5_controller)
            action = info["control"]["target_qpos"].copy()
            collect_full_rbf_training_sample(info, phase_name)
            should_print_circle = (
                circle_step < args.step4_verbose_steps
                or global_step % args.print_interval == 0
                or circle_step == args.circle_steps - 1
            )
            if should_print_circle:
                extra = ""
                arm_info = info["control"]["modules"]["arm"]
                if arm_info.get("mode") in ("internal_force_impedance", "eef_internal_force_impedance"):
                    robot_info = arm_info["robots"]["robot_1"]
                    tracking = robot_info["arm_tracking_state"]
                    x_d = np.asarray(robot_info["desired_eef_pose"], dtype=np.float64)
                    x_c = np.asarray(robot_info["x_c_pose"], dtype=np.float64)
                    x_e = env.eef_pose[0].copy()
                    xc_minus_xd = pose_delta_6d(x_c, x_d)
                    xc_minus_xe = pose_delta_6d(x_c, x_e)
                    qvel = np.asarray(tracking.get("qvel", np.zeros(6)), dtype=np.float64)
                    rho_dot_d = np.asarray(tracking.get("rho_dot_d", np.zeros(6)), dtype=np.float64)
                    debug_qdd_cmd = np.asarray(tracking.get("debug_qdd_cmd", np.zeros(6)), dtype=np.float64)
                    torque_after_clip = np.asarray(tracking.get("torque", np.zeros(6)), dtype=np.float64)
                    z = np.asarray(tracking.get("z", np.zeros(6)), dtype=np.float64)
                    jacobian = np.asarray(tracking.get("jacobian", np.zeros((6, 6))), dtype=np.float64)
                    rbf_extra = format_rbf_tracking_extra(tracking)
                    extra = (
                        f"circle_target_pose={circle_pose} "
                        f"circle_target_twist={circle_twist} "
                        f"si_norm={np.linalg.norm(arm_info['si'], axis=1)} "
                        f"arm_torque_norm={np.linalg.norm(arm_info['arm_torque'], axis=1)} "
                        f"control_mode={tracking.get('control_mode')} "
                        f"{rbf_extra}"
                        f"xc_minus_xd={xc_minus_xd} "
                        f"xc_minus_xd_norm={np.linalg.norm(xc_minus_xd)} "
                        f"xc_minus_xe={xc_minus_xe} "
                        f"xc_minus_xe_norm={np.linalg.norm(xc_minus_xe)} "
                        f"qvel_norm={np.linalg.norm(qvel)} "
                        f"rho_dot_d_norm={np.linalg.norm(rho_dot_d)} "
                        f"z_norm={np.linalg.norm(z)} "
                        f"Jz_norm={np.linalg.norm(jacobian @ z)} "
                        f"debug_qdd_cmd_norm={np.linalg.norm(debug_qdd_cmd)} "
                        f"torque_after_clip_norm={np.linalg.norm(torque_after_clip)} "
                        f"torque_limits={tracking.get('torque_limits')} "
                    )
                print_status(global_step, phase_name, circle_step, info, env, action, extra=extra)
            global_step += 1

        # =========================
        # Step 1.6: 跟踪物体抓取点沿世界负x方向偏移的预抓取位姿
        # =========================
        phase_name = f"pregrasp_site_{args.step1_6_controller}"
        activate_tracking_controller(args.step1_6_controller)
        step1_6_target_pose = env.site_pose(args.grasp_site)
        step1_6_target_pose[0] -= args.pregrasp_x_offset
        print(f"Step 1.6 target grasp site: {args.grasp_site}")
        print(f"Step 1.6 tracking controller: {args.step1_6_controller}")
        print(f"Step 1.6 negative-x offset: {args.pregrasp_x_offset}")
        print(f"Step 1.6 initial target pose: {step1_6_target_pose}")
        for pregrasp_step in range(args.pregrasp_steps):
            grasp_site_pose = env.site_pose(args.grasp_site)
            step1_6_target_pose = grasp_site_pose.copy()
            step1_6_target_pose[0] -= args.pregrasp_x_offset

            sync_rbf_homotopy_step(args.step1_6_controller)
            info = env.step({
                "base": {
                    "mode": "position",
                    "target": step1_base_target,
                },
                "arm": {
                    "mode": "eef_internal_force_impedance",
                    "desired_eef_pose": step1_6_target_pose,
                    "desired_eef_twist": np.zeros(6, dtype=np.float64),
                    "desired_internal_wrench": env.internal_wrench_world.copy(),
                },
                "gripper": {
                    "mode": "position",
                    "target": action[9],
                },
            })
            count_rbf_enabled_step(args.step1_6_controller)
            action = info["control"]["target_qpos"].copy()
            collect_full_rbf_training_sample(info, phase_name)
            should_print_pregrasp = (
                pregrasp_step < args.step4_verbose_steps
                or global_step % args.print_interval == 0
                or pregrasp_step == args.pregrasp_steps - 1
            )
            if should_print_pregrasp:
                extra = ""
                arm_info = info["control"]["modules"]["arm"]
                if arm_info.get("mode") in ("internal_force_impedance", "eef_internal_force_impedance"):
                    robot_info = arm_info["robots"]["robot_1"]
                    tracking = robot_info["arm_tracking_state"]
                    x_d = np.asarray(robot_info["desired_eef_pose"], dtype=np.float64)
                    x_c = np.asarray(robot_info["x_c_pose"], dtype=np.float64)
                    x_e = env.eef_pose[0].copy()
                    xc_minus_xd = pose_delta_6d(x_c, x_d)
                    xc_minus_xe = pose_delta_6d(x_c, x_e)
                    qvel = np.asarray(tracking.get("qvel", np.zeros(6)), dtype=np.float64)
                    rho_dot_d = np.asarray(tracking.get("rho_dot_d", np.zeros(6)), dtype=np.float64)
                    debug_qdd_cmd = np.asarray(tracking.get("debug_qdd_cmd", np.zeros(6)), dtype=np.float64)
                    torque_after_clip = np.asarray(tracking.get("torque", np.zeros(6)), dtype=np.float64)
                    z = np.asarray(tracking.get("z", np.zeros(6)), dtype=np.float64)
                    jacobian = np.asarray(tracking.get("jacobian", np.zeros((6, 6))), dtype=np.float64)
                    rbf_extra = format_rbf_tracking_extra(tracking)
                    extra = (
                        f"pregrasp_target_pose={step1_6_target_pose} "
                        f"grasp_site_pose={grasp_site_pose} "
                        f"pregrasp_target_err={np.linalg.norm(env.eef_pose[0, :3] - step1_6_target_pose[:3])} "
                        f"grasp_site_err={np.linalg.norm(env.eef_pose[0, :3] - grasp_site_pose[:3])} "
                        f"si_norm={np.linalg.norm(arm_info['si'], axis=1)} "
                        f"arm_torque_norm={np.linalg.norm(arm_info['arm_torque'], axis=1)} "
                        f"control_mode={tracking.get('control_mode')} "
                        f"{rbf_extra}"
                        f"xc_minus_xd={xc_minus_xd} "
                        f"xc_minus_xd_norm={np.linalg.norm(xc_minus_xd)} "
                        f"xc_minus_xe={xc_minus_xe} "
                        f"xc_minus_xe_norm={np.linalg.norm(xc_minus_xe)} "
                        f"qvel_norm={np.linalg.norm(qvel)} "
                        f"rho_dot_d_norm={np.linalg.norm(rho_dot_d)} "
                        f"z_norm={np.linalg.norm(z)} "
                        f"Jz_norm={np.linalg.norm(jacobian @ z)} "
                        f"debug_qdd_cmd_norm={np.linalg.norm(debug_qdd_cmd)} "
                        f"torque_after_clip_norm={np.linalg.norm(torque_after_clip)} "
                    )
                print_status(
                    global_step,
                    phase_name,
                    pregrasp_step,
                    info,
                    env,
                    action,
                    grasp_site_pose=step1_6_target_pose,
                    extra=extra,
                )
            global_step += 1

        # =========================
        # Step 2: 机械臂末端对齐物体抓持点
        # =========================
        phase_name = f"align_grasp_site_{args.step2_controller}"
        activate_tracking_controller(args.step2_controller)
        step2_target_pose = env.site_pose(args.grasp_site)
        print(f"Step 2 target grasp site: {args.grasp_site}")
        print(f"Step 2 tracking controller: {args.step2_controller}")
        print(f"Step 2 initial target pose: {step2_target_pose}")
        for align_step in range(args.align_steps):
            step2_target_pose = env.site_pose(args.grasp_site)

            sync_rbf_homotopy_step(args.step2_controller)
            info = env.step({
                "base": {
                    "mode": "position",
                    "target": step1_base_target,
                },
                "arm": {
                    "mode": "eef_internal_force_impedance",
                    "desired_eef_pose": step2_target_pose,
                    "desired_eef_twist": np.zeros(6, dtype=np.float64),
                    "desired_internal_wrench": env.internal_wrench_world.copy(),
                },
                "gripper": {
                    "mode": "position",
                    "target": action[9],
                },
            })
            count_rbf_enabled_step(args.step2_controller)
            action = info["control"]["target_qpos"].copy()
            collect_full_rbf_training_sample(info, phase_name)
            should_print_step2 = (
                align_step < args.step4_verbose_steps
                or global_step % args.print_interval == 0
                or align_step == args.align_steps - 1
            )
            if should_print_step2:
                extra = ""
                arm_info = info["control"]["modules"]["arm"]
                if arm_info.get("mode") in ("internal_force_impedance", "eef_internal_force_impedance"):
                    robot_info = arm_info["robots"]["robot_1"]
                    tracking = robot_info["arm_tracking_state"]
                    x_d = np.asarray(robot_info["desired_eef_pose"], dtype=np.float64)
                    x_c = np.asarray(robot_info["x_c_pose"], dtype=np.float64)
                    x_e = env.eef_pose[0].copy()
                    xc_minus_xd = pose_delta_6d(x_c, x_d)
                    xc_minus_xe = pose_delta_6d(x_c, x_e)
                    qvel = np.asarray(tracking.get("qvel", np.zeros(6)), dtype=np.float64)
                    rho_dot_d = np.asarray(tracking.get("rho_dot_d", np.zeros(6)), dtype=np.float64)
                    debug_qdd_cmd = np.asarray(tracking.get("debug_qdd_cmd", np.zeros(6)), dtype=np.float64)
                    torque_after_clip = np.asarray(tracking.get("torque", np.zeros(6)), dtype=np.float64)
                    z = np.asarray(tracking.get("z", np.zeros(6)), dtype=np.float64)
                    jacobian = np.asarray(tracking.get("jacobian", np.zeros((6, 6))), dtype=np.float64)
                    rbf_extra = format_rbf_tracking_extra(tracking)
                    extra = (
                        f"target_grasp_pose={step2_target_pose} "
                        f"si_norm={np.linalg.norm(arm_info['si'], axis=1)} "
                        f"arm_torque_norm={np.linalg.norm(arm_info['arm_torque'], axis=1)} "
                        f"control_mode={tracking.get('control_mode')} "
                        f"{rbf_extra}"
                        f"xc_minus_xd={xc_minus_xd} "
                        f"xc_minus_xd_norm={np.linalg.norm(xc_minus_xd)} "
                        f"xc_minus_xe={xc_minus_xe} "
                        f"xc_minus_xe_norm={np.linalg.norm(xc_minus_xe)} "
                        f"qvel_norm={np.linalg.norm(qvel)} "
                        f"rho_dot_d_norm={np.linalg.norm(rho_dot_d)} "
                        f"z_norm={np.linalg.norm(z)} "
                        f"Jz_norm={np.linalg.norm(jacobian @ z)} "
                        f"debug_qdd_cmd_norm={np.linalg.norm(debug_qdd_cmd)} "
                        f"torque_after_clip_norm={np.linalg.norm(torque_after_clip)} "
                    )
                print_status(
                    global_step,
                    phase_name,
                    align_step,
                    info,
                    env,
                    action,
                    grasp_site_pose=step2_target_pose,
                    extra=extra,
                )
            global_step += 1

        # =========================
        # Step 3: 保持机械臂不动并用夹爪关节角抓紧
        # =========================
        phase_name = f"joint_grasp_{args.step3_controller}"
        activate_tracking_controller(args.step3_controller)
        step3_hold_pose = env.eef_pose[0].copy()
        step3_start_grasp_site_pose = env.site_pose(args.grasp_site)
        action[9] = args.gripper_close_qpos
        print(f"Step 3 tracking controller: {args.step3_controller}")
        print(f"Step 3 hold EEF pose: {step3_hold_pose}")
        print(f"Step 3 start grasp site pose: {step3_start_grasp_site_pose}")
        for close_step in range(args.close_steps):
            grasp_site_pose = env.site_pose(args.grasp_site)
            sync_rbf_homotopy_step(args.step3_controller)
            info = env.step({
                "base": {
                    "mode": "position",
                    "target": step1_base_target,
                },
                "arm": {
                    "mode": "eef_internal_force_impedance",
                    "desired_eef_pose": step3_hold_pose,
                    "desired_eef_twist": np.zeros(6, dtype=np.float64),
                    "desired_internal_wrench": env.internal_wrench_world.copy(),
                },
                "gripper": {
                    "mode": "position",
                    "target": args.gripper_close_qpos,
                },
            })
            count_rbf_enabled_step(args.step3_controller)
            action = info["control"]["target_qpos"].copy()
            collect_full_rbf_training_sample(info, phase_name)
            append_eef_wrench_sample(wrench_log, phase_name, close_step, info, env)
            should_print_step3 = (
                close_step < args.step4_verbose_steps
                or global_step % args.print_interval == 0
                or close_step == args.close_steps - 1
            )
            if should_print_step3:
                extra = ""
                arm_info = info["control"]["modules"]["arm"]
                if arm_info.get("mode") in ("internal_force_impedance", "eef_internal_force_impedance"):
                    robot_info = arm_info["robots"]["robot_1"]
                    tracking = robot_info["arm_tracking_state"]
                    x_d = np.asarray(robot_info["desired_eef_pose"], dtype=np.float64)
                    x_c = np.asarray(robot_info["x_c_pose"], dtype=np.float64)
                    x_e = env.eef_pose[0].copy()
                    xc_minus_xd = pose_delta_6d(x_c, x_d)
                    xc_minus_xe = pose_delta_6d(x_c, x_e)
                    qvel = np.asarray(tracking.get("qvel", np.zeros(6)), dtype=np.float64)
                    rho_dot_d = np.asarray(tracking.get("rho_dot_d", np.zeros(6)), dtype=np.float64)
                    debug_qdd_cmd = np.asarray(tracking.get("debug_qdd_cmd", np.zeros(6)), dtype=np.float64)
                    torque_after_clip = np.asarray(tracking.get("torque", np.zeros(6)), dtype=np.float64)
                    z = np.asarray(tracking.get("z", np.zeros(6)), dtype=np.float64)
                    jacobian = np.asarray(tracking.get("jacobian", np.zeros((6, 6))), dtype=np.float64)
                    rbf_extra = format_rbf_tracking_extra(tracking)
                    extra = (
                        f"step3_hold_pose={step3_hold_pose} "
                        f"current_grasp_site_pose={grasp_site_pose} "
                        f"eef_hold_err={np.linalg.norm(env.eef_pose[0, :3] - step3_hold_pose[:3])} "
                        f"eef_grasp_err_now={np.linalg.norm(env.eef_pose[0, :3] - grasp_site_pose[:3])} "
                        f"grasp_site_motion={np.linalg.norm(grasp_site_pose[:3] - step3_start_grasp_site_pose[:3])} "
                        f"si_norm={np.linalg.norm(arm_info['si'], axis=1)} "
                        f"arm_torque_norm={np.linalg.norm(arm_info['arm_torque'], axis=1)} "
                        f"control_mode={tracking.get('control_mode')} "
                        f"{rbf_extra}"
                        f"xc_minus_xd={xc_minus_xd} "
                        f"xc_minus_xd_norm={np.linalg.norm(xc_minus_xd)} "
                        f"xc_minus_xe={xc_minus_xe} "
                        f"xc_minus_xe_norm={np.linalg.norm(xc_minus_xe)} "
                        f"qvel_norm={np.linalg.norm(qvel)} "
                        f"rho_dot_d_norm={np.linalg.norm(rho_dot_d)} "
                        f"z_norm={np.linalg.norm(z)} "
                        f"Jz_norm={np.linalg.norm(jacobian @ z)} "
                        f"debug_qdd_cmd_norm={np.linalg.norm(debug_qdd_cmd)} "
                        f"torque_after_clip_norm={np.linalg.norm(torque_after_clip)} "
                    )
                print_status(
                    global_step,
                    phase_name,
                    close_step,
                    info,
                    env,
                    action,
                    grasp_site_pose=grasp_site_pose,
                    extra=extra,
                )
            global_step += 1

        def run_eef_hold_phase(
            phase_name,
            phase_label,
            controller_name,
            num_steps,
            hold_pose,
            reset_rbf=False,
            reset_homotopy=False,
        ):
            nonlocal action, global_step, rbf_enabled_step_count

            activate_tracking_controller(controller_name)
            if reset_rbf:
                reset_rbf_learning_state(controller_name)
                reset_internal_force_runtime_state()
            if reset_homotopy and uses_rbf_controller(controller_name):
                rbf_enabled_step_count = 0

            start_grasp_site_pose = env.site_pose(args.grasp_site)
            print(f"{phase_label} tracking controller: {controller_name}")
            print(f"{phase_label} reset RBF: {reset_rbf}")
            print(f"{phase_label} reset homotopy: {reset_homotopy}")
            print(f"{phase_label} hold EEF pose: {hold_pose}")
            print(f"{phase_label} start grasp site pose: {start_grasp_site_pose}")

            for phase_step in range(num_steps):
                grasp_site_pose = env.site_pose(args.grasp_site)
                sync_rbf_homotopy_step(controller_name)
                info = env.step({
                    "base": {
                        "mode": "position",
                        "target": step1_base_target,
                    },
                    "arm": {
                        "mode": "eef_internal_force_impedance",
                        "desired_eef_pose": hold_pose,
                        "desired_eef_twist": np.zeros(6, dtype=np.float64),
                        "desired_internal_wrench": env.internal_wrench_world.copy(),
                    },
                    "gripper": {
                        "mode": "position",
                        "target": args.gripper_close_qpos,
                    },
                })

                count_rbf_enabled_step(controller_name)
                action = info["control"]["target_qpos"].copy()
                collect_full_rbf_training_sample(info, phase_name)
                append_eef_wrench_sample(wrench_log, phase_name, phase_step, info, env)
                should_print = (
                    phase_step < args.step4_verbose_steps
                    or global_step % args.print_interval == 0
                    or phase_step == num_steps - 1
                )
                if should_print:
                    extra = ""
                    arm_info = info["control"]["modules"]["arm"]
                    if arm_info.get("mode") in ("internal_force_impedance", "eef_internal_force_impedance"):
                        robot_info = arm_info["robots"]["robot_1"]
                        tracking = robot_info["arm_tracking_state"]
                        x_d = np.asarray(robot_info["desired_eef_pose"], dtype=np.float64)
                        x_c = np.asarray(robot_info["x_c_pose"], dtype=np.float64)
                        x_e = env.eef_pose[0].copy()
                        xc_minus_xd = pose_delta_6d(x_c, x_d)
                        xc_minus_xe = pose_delta_6d(x_c, x_e)
                        qvel = np.asarray(tracking.get("qvel", np.zeros(6)), dtype=np.float64)
                        rho_dot_d = np.asarray(tracking.get("rho_dot_d", np.zeros(6)), dtype=np.float64)
                        debug_qdd_cmd = np.asarray(tracking.get("debug_qdd_cmd", np.zeros(6)), dtype=np.float64)
                        torque_after_clip = np.asarray(tracking.get("torque", np.zeros(6)), dtype=np.float64)
                        z = np.asarray(tracking.get("z", np.zeros(6)), dtype=np.float64)
                        jacobian = np.asarray(tracking.get("jacobian", np.zeros((6, 6))), dtype=np.float64)
                        rbf_extra = format_rbf_tracking_extra(tracking)
                        extra = (
                            f"{phase_label.lower().replace(' ', '_')}_hold_pose={hold_pose} "
                            f"current_grasp_site_pose={grasp_site_pose} "
                            f"eef_hold_err={np.linalg.norm(env.eef_pose[0, :3] - hold_pose[:3])} "
                            f"eef_grasp_err_now={np.linalg.norm(env.eef_pose[0, :3] - grasp_site_pose[:3])} "
                            f"grasp_site_motion={np.linalg.norm(grasp_site_pose[:3] - start_grasp_site_pose[:3])} "
                            f"si_norm={np.linalg.norm(arm_info['si'], axis=1)} "
                            f"arm_torque_norm={np.linalg.norm(arm_info['arm_torque'], axis=1)} "
                            f"control_mode={tracking.get('control_mode')} "
                            f"{rbf_extra}"
                            f"xc_minus_xd={xc_minus_xd} "
                            f"xc_minus_xd_norm={np.linalg.norm(xc_minus_xd)} "
                            f"xc_minus_xe={xc_minus_xe} "
                            f"xc_minus_xe_norm={np.linalg.norm(xc_minus_xe)} "
                            f"qvel_norm={np.linalg.norm(qvel)} "
                            f"rho_dot_d_norm={np.linalg.norm(rho_dot_d)} "
                            f"z_norm={np.linalg.norm(z)} "
                            f"Jz_norm={np.linalg.norm(jacobian @ z)} "
                            f"debug_qdd_cmd_norm={np.linalg.norm(debug_qdd_cmd)} "
                            f"torque_after_clip_norm={np.linalg.norm(torque_after_clip)} "
                        )
                    else:
                        extra = (
                            f"{phase_label.lower().replace(' ', '_')}_hold_pose={hold_pose} "
                            f"current_grasp_site_pose={grasp_site_pose} "
                            f"eef_hold_err={np.linalg.norm(env.eef_pose[0, :3] - hold_pose[:3])} "
                            f"eef_grasp_err_now={np.linalg.norm(env.eef_pose[0, :3] - grasp_site_pose[:3])} "
                        )
                    print_status(
                        global_step,
                        phase_name,
                        phase_step,
                        info,
                        env,
                        action,
                        grasp_site_pose=grasp_site_pose,
                        extra=extra,
                    )
                global_step += 1

        # =========================
        # Step 3.1: 夹爪已闭合后可选切换控制器保持当前末端位姿
        # =========================
        if args.enable_step3_1:
            run_eef_hold_phase(
                f"closed_grasp_hold_{args.step3_1_controller}",
                "Step 3.1",
                args.step3_1_controller,
                args.step3_1_steps,
                env.eef_pose[0].copy(),
                reset_rbf=args.step3_1_reset_rbf,
                reset_homotopy=args.step3_1_reset_homotopy,
            )
        else:
            print("Step 3.1 disabled by args.")

        # =========================
        # Step 4: 启用weld后保持抓取状态
        # =========================
        if args.enable_grasp_weld:
            env.set_grasp_welds(True)
            print("Step 4 started: grasp weld enabled.")
        else:
            env.set_grasp_welds(False)
            print("Step 4 started: grasp weld disabled by args.")
        run_eef_hold_phase(
            f"post_weld_hold_{args.step4_controller}" if args.enable_grasp_weld else f"no_weld_hold_{args.step4_controller}",
            "Step 4",
            args.step4_controller,
            args.pre_weld_steps,
            env.eef_pose[0].copy(),
            reset_rbf=False,
            reset_homotopy=False,
        )

        # =========================
        # Step 4.1: weld后可选切换控制器保持当前末端位姿
        # =========================
        if args.enable_step4_1:
            run_eef_hold_phase(
                f"post_weld_switch_hold_{args.step4_1_controller}" if args.enable_grasp_weld else f"no_weld_switch_hold_{args.step4_1_controller}",
                "Step 4.1",
                args.step4_1_controller,
                args.step4_1_steps,
                env.eef_pose[0].copy(),
                reset_rbf=args.step4_1_reset_rbf,
                reset_homotopy=args.step4_1_reset_homotopy,
            )
        else:
            print("Step 4.1 disabled by args.")

        # =========================
        # Step 5: 使用full_rbf末端跟踪层沿世界z轴抬升
        # =========================
        phase_name = f"lift_with_{args.step5_controller}"
        activate_tracking_controller(args.step5_controller)
        if args.step5_reset_rbf:
            reset_rbf_learning_state(args.step5_controller)
            reset_internal_force_runtime_state()
        if args.step5_reset_homotopy and uses_rbf_controller(args.step5_controller):
            rbf_enabled_step_count = 0

        lift_start_pose = env.eef_pose[0].copy()
        lift_target_pose = lift_start_pose.copy()
        lift_target_pose[2] += args.lift_height
        lift_duration = max(1, args.lift_steps) * env.timestep_control
        lift_twist = np.zeros(6, dtype=np.float64)
        lift_twist[2] = args.lift_height / lift_duration if args.lift_steps > 0 else 0.0
        lift_acc = np.zeros(6, dtype=np.float64)
        print(f"Step 5 tracking controller: {args.step5_controller}")
        print(f"Step 5 reset RBF: {args.step5_reset_rbf}")
        print(f"Step 5 reset homotopy: {args.step5_reset_homotopy}")
        print(f"Step 5 lift start pose: {lift_start_pose}")
        print(f"Step 5 lift target pose: {lift_target_pose}")
        print(f"Step 5 lift twist: {lift_twist}")

        for lift_step in range(args.lift_steps):
            ratio = (lift_step + 1) / max(1, args.lift_steps)
            lift_desired_pose = lift_start_pose.copy()
            lift_desired_pose[:3] = lift_start_pose[:3] + ratio * (lift_target_pose[:3] - lift_start_pose[:3])
            lift_desired_pose[3:7] = lift_start_pose[3:7]

            sync_rbf_homotopy_step(args.step5_controller)
            info = env.step({
                "base": {
                    "mode": "position",
                    "target": step1_base_target,
                },
                "arm": {
                    "mode": "eef_internal_force_impedance",
                    "desired_eef_pose": lift_desired_pose,
                    "desired_eef_twist": lift_twist,
                    "desired_eef_acc": lift_acc,
                    "desired_internal_wrench": env.internal_wrench_world.copy(),
                },
                "gripper": {
                    "mode": "position",
                    "target": args.gripper_close_qpos,
                },
            })
            count_rbf_enabled_step(args.step5_controller)
            action = info["control"]["target_qpos"].copy()
            collect_full_rbf_training_sample(info, phase_name)
            append_eef_wrench_sample(wrench_log, phase_name, lift_step, info, env)
            should_print_step5 = (
                lift_step < args.step4_verbose_steps
                or global_step % args.print_interval == 0
                or lift_step == args.lift_steps - 1
            )
            if should_print_step5:
                extra = ""
                arm_info = info["control"]["modules"]["arm"]
                if arm_info.get("mode") in ("internal_force_impedance", "eef_internal_force_impedance"):
                    robot_info = arm_info["robots"]["robot_1"]
                    tracking = robot_info["arm_tracking_state"]
                    x_d = np.asarray(robot_info["desired_eef_pose"], dtype=np.float64)
                    x_c = np.asarray(robot_info["x_c_pose"], dtype=np.float64)
                    x_e = env.eef_pose[0].copy()
                    xc_minus_xd = pose_delta_6d(x_c, x_d)
                    xc_minus_xe = pose_delta_6d(x_c, x_e)
                    qvel = np.asarray(tracking.get("qvel", np.zeros(6)), dtype=np.float64)
                    rho_dot_d = np.asarray(tracking.get("rho_dot_d", np.zeros(6)), dtype=np.float64)
                    debug_qdd_cmd = np.asarray(tracking.get("debug_qdd_cmd", np.zeros(6)), dtype=np.float64)
                    torque_after_clip = np.asarray(tracking.get("torque", np.zeros(6)), dtype=np.float64)
                    z = np.asarray(tracking.get("z", np.zeros(6)), dtype=np.float64)
                    jacobian = np.asarray(tracking.get("jacobian", np.zeros((6, 6))), dtype=np.float64)
                    rbf_extra = format_rbf_tracking_extra(tracking)
                    extra = (
                        f"lift_desired_pose={lift_desired_pose} "
                        f"lift_target_pose={lift_target_pose} "
                        f"lift_ratio={ratio} "
                        f"eef_lift_err={np.linalg.norm(env.eef_pose[0, :3] - lift_desired_pose[:3])} "
                        f"eef_final_lift_err={np.linalg.norm(env.eef_pose[0, :3] - lift_target_pose[:3])} "
                        f"si_norm={np.linalg.norm(arm_info['si'], axis=1)} "
                        f"arm_torque_norm={np.linalg.norm(arm_info['arm_torque'], axis=1)} "
                        f"control_mode={tracking.get('control_mode')} "
                        f"{rbf_extra}"
                        f"xc_minus_xd={xc_minus_xd} "
                        f"xc_minus_xd_norm={np.linalg.norm(xc_minus_xd)} "
                        f"xc_minus_xe={xc_minus_xe} "
                        f"xc_minus_xe_norm={np.linalg.norm(xc_minus_xe)} "
                        f"qvel_norm={np.linalg.norm(qvel)} "
                        f"rho_dot_d_norm={np.linalg.norm(rho_dot_d)} "
                        f"z_norm={np.linalg.norm(z)} "
                        f"Jz_norm={np.linalg.norm(jacobian @ z)} "
                        f"debug_qdd_cmd_norm={np.linalg.norm(debug_qdd_cmd)} "
                        f"torque_after_clip_norm={np.linalg.norm(torque_after_clip)} "
                    )
                print_status(
                    global_step,
                    phase_name,
                    lift_step,
                    info,
                    env,
                    action,
                    grasp_site_pose=env.site_pose(args.grasp_site),
                    extra=extra,
                )
            global_step += 1

        # =========================
        # Step 5.1: 抬升后保持当前末端位姿
        # =========================
        run_eef_hold_phase(
            f"lifted_hold_{args.step5_1_controller}",
            "Step 5.1",
            args.step5_1_controller,
            args.step5_1_steps,
            env.eef_pose[0].copy(),
            reset_rbf=args.step5_1_reset_rbf,
            reset_homotopy=args.step5_1_reset_homotopy,
        )

        # =========================
        # Step 6: 目标相对step5目标位置继续沿世界z轴抬升
        # =========================
        phase_name = f"second_lift_with_{args.step6_controller}"
        activate_tracking_controller(args.step6_controller)
        if args.step6_reset_rbf:
            reset_rbf_learning_state(args.step6_controller)
            reset_internal_force_runtime_state()
        if args.step6_reset_homotopy and uses_rbf_controller(args.step6_controller):
            rbf_enabled_step_count = 0

        step6_start_pose = env.eef_pose[0].copy()
        step6_target_pose = step6_start_pose.copy()
        step6_target_pose[:3] = lift_target_pose[:3]
        step6_target_pose[2] += args.step6_lift_height
        step6_duration = max(1, args.step6_steps) * env.timestep_control
        step6_twist = np.zeros(6, dtype=np.float64)
        step6_twist[:3] = (step6_target_pose[:3] - step6_start_pose[:3]) / step6_duration if args.step6_steps > 0 else 0.0
        step6_acc = np.zeros(6, dtype=np.float64)
        print(f"Step 6 tracking controller: {args.step6_controller}")
        print(f"Step 6 reset RBF: {args.step6_reset_rbf}")
        print(f"Step 6 reset homotopy: {args.step6_reset_homotopy}")
        print(f"Step 6 start pose: {step6_start_pose}")
        print(f"Step 6 target pose: {step6_target_pose}")
        print(f"Step 6 target is step5 target pose plus dz={args.step6_lift_height}")
        print(f"Step 6 twist: {step6_twist}")

        for step6_step in range(args.step6_steps):
            ratio = (step6_step + 1) / max(1, args.step6_steps)
            step6_desired_pose = step6_start_pose.copy()
            step6_desired_pose[:3] = step6_start_pose[:3] + ratio * (step6_target_pose[:3] - step6_start_pose[:3])
            step6_desired_pose[3:7] = step6_start_pose[3:7]

            sync_rbf_homotopy_step(args.step6_controller)
            info = env.step({
                "base": {
                    "mode": "position",
                    "target": step1_base_target,
                },
                "arm": {
                    "mode": "eef_internal_force_impedance",
                    "desired_eef_pose": step6_desired_pose,
                    "desired_eef_twist": step6_twist,
                    "desired_eef_acc": step6_acc,
                    "desired_internal_wrench": env.internal_wrench_world.copy(),
                },
                "gripper": {
                    "mode": "position",
                    "target": args.gripper_close_qpos,
                },
            })
            count_rbf_enabled_step(args.step6_controller)
            action = info["control"]["target_qpos"].copy()
            collect_full_rbf_training_sample(info, phase_name)
            append_eef_wrench_sample(wrench_log, phase_name, step6_step, info, env)
            should_print_step6 = (
                step6_step < args.step4_verbose_steps
                or global_step % args.print_interval == 0
                or step6_step == args.step6_steps - 1
            )
            if should_print_step6:
                extra = ""
                arm_info = info["control"]["modules"]["arm"]
                if arm_info.get("mode") in ("internal_force_impedance", "eef_internal_force_impedance"):
                    robot_info = arm_info["robots"]["robot_1"]
                    tracking = robot_info["arm_tracking_state"]
                    x_d = np.asarray(robot_info["desired_eef_pose"], dtype=np.float64)
                    x_c = np.asarray(robot_info["x_c_pose"], dtype=np.float64)
                    x_e = env.eef_pose[0].copy()
                    xc_minus_xd = pose_delta_6d(x_c, x_d)
                    xc_minus_xe = pose_delta_6d(x_c, x_e)
                    qvel = np.asarray(tracking.get("qvel", np.zeros(6)), dtype=np.float64)
                    rho_dot_d = np.asarray(tracking.get("rho_dot_d", np.zeros(6)), dtype=np.float64)
                    debug_qdd_cmd = np.asarray(tracking.get("debug_qdd_cmd", np.zeros(6)), dtype=np.float64)
                    torque_after_clip = np.asarray(tracking.get("torque", np.zeros(6)), dtype=np.float64)
                    z = np.asarray(tracking.get("z", np.zeros(6)), dtype=np.float64)
                    jacobian = np.asarray(tracking.get("jacobian", np.zeros((6, 6))), dtype=np.float64)
                    rbf_extra = format_rbf_tracking_extra(tracking)
                    extra = (
                        f"step6_desired_pose={step6_desired_pose} "
                        f"step6_target_pose={step6_target_pose} "
                        f"step5_target_pose={lift_target_pose} "
                        f"step6_ratio={ratio} "
                        f"eef_step6_err={np.linalg.norm(env.eef_pose[0, :3] - step6_desired_pose[:3])} "
                        f"eef_step6_final_err={np.linalg.norm(env.eef_pose[0, :3] - step6_target_pose[:3])} "
                        f"si_norm={np.linalg.norm(arm_info['si'], axis=1)} "
                        f"arm_torque_norm={np.linalg.norm(arm_info['arm_torque'], axis=1)} "
                        f"control_mode={tracking.get('control_mode')} "
                        f"{rbf_extra}"
                        f"xc_minus_xd={xc_minus_xd} "
                        f"xc_minus_xd_norm={np.linalg.norm(xc_minus_xd)} "
                        f"xc_minus_xe={xc_minus_xe} "
                        f"xc_minus_xe_norm={np.linalg.norm(xc_minus_xe)} "
                        f"qvel_norm={np.linalg.norm(qvel)} "
                        f"rho_dot_d_norm={np.linalg.norm(rho_dot_d)} "
                        f"z_norm={np.linalg.norm(z)} "
                        f"Jz_norm={np.linalg.norm(jacobian @ z)} "
                        f"debug_qdd_cmd_norm={np.linalg.norm(debug_qdd_cmd)} "
                        f"torque_after_clip_norm={np.linalg.norm(torque_after_clip)} "
                    )
                print_status(
                    global_step,
                    phase_name,
                    step6_step,
                    info,
                    env,
                    action,
                    grasp_site_pose=env.site_pose(args.grasp_site),
                    extra=extra,
                )
            global_step += 1

        # =========================
        # Step 7: 以step6结束时末端位置为圆心，在世界YOZ平面跟踪圆轨迹
        # =========================
        phase_name = f"post_lift_yoz_circle_{args.step7_controller}"
        activate_tracking_controller(args.step7_controller)
        if args.step7_reset_rbf:
            reset_rbf_learning_state(args.step7_controller)
            reset_internal_force_runtime_state()
        if args.step7_reset_homotopy and uses_rbf_controller(args.step7_controller):
            rbf_enabled_step_count = 0

        step7_center_pose = env.eef_pose[0].copy()
        step7_center_xyz = step7_center_pose[:3].copy()
        step7_orientation = step7_center_pose[3:7].copy()
        step7_omega = 2.0 * np.pi / args.step7_circle_period
        print(f"Step 7 circle center EEF pose: {step7_center_pose}")
        print(f"Step 7 tracking controller: {args.step7_controller}")
        print(f"Step 7 reset RBF: {args.step7_reset_rbf}")
        print(f"Step 7 reset homotopy: {args.step7_reset_homotopy}")
        print(f"Step 7 YOZ circle radius/period: {args.step7_circle_radius}/{args.step7_circle_period}")

        for step7_step in range(args.step7_steps):
            step7_time = step7_step * args.dt
            step7_phase = step7_omega * step7_time
            step7_pose = step7_center_pose.copy()
            step7_pose[0] = step7_center_xyz[0]
            step7_pose[1] = step7_center_xyz[1] + args.step7_circle_radius * np.cos(step7_phase)
            step7_pose[2] = step7_center_xyz[2] + args.step7_circle_radius * np.sin(step7_phase)
            step7_pose[3:7] = step7_orientation

            step7_twist = np.zeros(6, dtype=np.float64)
            step7_twist[1] = -args.step7_circle_radius * step7_omega * np.sin(step7_phase)
            step7_twist[2] = args.step7_circle_radius * step7_omega * np.cos(step7_phase)

            step7_acc = np.zeros(6, dtype=np.float64)
            step7_acc[1] = -args.step7_circle_radius * step7_omega * step7_omega * np.cos(step7_phase)
            step7_acc[2] = -args.step7_circle_radius * step7_omega * step7_omega * np.sin(step7_phase)

            sync_rbf_homotopy_step(args.step7_controller)
            info = env.step({
                "base": {
                    "mode": "position",
                    "target": step1_base_target,
                },
                "arm": {
                    "mode": "eef_internal_force_impedance",
                    "desired_eef_pose": step7_pose,
                    "desired_eef_twist": step7_twist,
                    "desired_eef_acc": step7_acc,
                    "desired_internal_wrench": env.internal_wrench_world.copy(),
                },
                "gripper": {
                    "mode": "position",
                    "target": args.gripper_close_qpos,
                },
            })
            count_rbf_enabled_step(args.step7_controller)
            action = info["control"]["target_qpos"].copy()
            collect_full_rbf_training_sample(info, phase_name)
            append_eef_wrench_sample(wrench_log, phase_name, step7_step, info, env)
            should_print_step7 = (
                step7_step < args.step4_verbose_steps
                or global_step % args.print_interval == 0
                or step7_step == args.step7_steps - 1
            )
            if should_print_step7:
                extra = ""
                arm_info = info["control"]["modules"]["arm"]
                if arm_info.get("mode") in ("internal_force_impedance", "eef_internal_force_impedance"):
                    robot_info = arm_info["robots"]["robot_1"]
                    tracking = robot_info["arm_tracking_state"]
                    x_d = np.asarray(robot_info["desired_eef_pose"], dtype=np.float64)
                    x_c = np.asarray(robot_info["x_c_pose"], dtype=np.float64)
                    x_e = env.eef_pose[0].copy()
                    xc_minus_xd = pose_delta_6d(x_c, x_d)
                    xc_minus_xe = pose_delta_6d(x_c, x_e)
                    qvel = np.asarray(tracking.get("qvel", np.zeros(6)), dtype=np.float64)
                    rho_dot_d = np.asarray(tracking.get("rho_dot_d", np.zeros(6)), dtype=np.float64)
                    debug_qdd_cmd = np.asarray(tracking.get("debug_qdd_cmd", np.zeros(6)), dtype=np.float64)
                    torque_after_clip = np.asarray(tracking.get("torque", np.zeros(6)), dtype=np.float64)
                    z = np.asarray(tracking.get("z", np.zeros(6)), dtype=np.float64)
                    jacobian = np.asarray(tracking.get("jacobian", np.zeros((6, 6))), dtype=np.float64)
                    rbf_extra = format_rbf_tracking_extra(tracking)
                    extra = (
                        f"step7_circle_pose={step7_pose} "
                        f"step7_circle_twist={step7_twist} "
                        f"step7_circle_acc={step7_acc} "
                        f"step7_center_pose={step7_center_pose} "
                        f"eef_step7_err={np.linalg.norm(env.eef_pose[0, :3] - step7_pose[:3])} "
                        f"si_norm={np.linalg.norm(arm_info['si'], axis=1)} "
                        f"arm_torque_norm={np.linalg.norm(arm_info['arm_torque'], axis=1)} "
                        f"control_mode={tracking.get('control_mode')} "
                        f"{rbf_extra}"
                        f"xc_minus_xd={xc_minus_xd} "
                        f"xc_minus_xd_norm={np.linalg.norm(xc_minus_xd)} "
                        f"xc_minus_xe={xc_minus_xe} "
                        f"xc_minus_xe_norm={np.linalg.norm(xc_minus_xe)} "
                        f"qvel_norm={np.linalg.norm(qvel)} "
                        f"rho_dot_d_norm={np.linalg.norm(rho_dot_d)} "
                        f"z_norm={np.linalg.norm(z)} "
                        f"Jz_norm={np.linalg.norm(jacobian @ z)} "
                        f"debug_qdd_cmd_norm={np.linalg.norm(debug_qdd_cmd)} "
                        f"torque_after_clip_norm={np.linalg.norm(torque_after_clip)} "
                    )
                print_status(
                    global_step,
                    phase_name,
                    step7_step,
                    info,
                    env,
                    action,
                    grasp_site_pose=env.site_pose(args.grasp_site),
                    extra=extra,
                )
            global_step += 1

        print(f"Collected full-RBF training samples: {len(rbf_training_buffer)}")
        if len(rbf_training_buffer) > 0 and args.train_rbf_save_data:
            data_path = rbf_training_buffer.save_data(args.train_rbf_data_path)
            print(f"Saved full-RBF training data to {data_path}")
        if len(rbf_training_buffer) > 0 and args.train_rbf_fit_at_end:
            full_rbf_weights = rbf_training_buffer.fit(ridge_lambda=args.train_rbf_ridge_lambda)
            training_controller = env.impedance_arm_torque_controllers[0]
            metadata = {
                "rbf_centers": training_controller.rbf_centers.copy(),
                "rbf_input_scale": training_controller.rbf_input_scale.copy(),
                "rbf_width": np.asarray(training_controller.rbf_width, dtype=np.float64),
                "rbf_num_centers": np.asarray(training_controller.rbf_num_centers, dtype=np.int32),
                "ridge_lambda": np.asarray(args.train_rbf_ridge_lambda, dtype=np.float64),
                "subtract_fi": np.asarray(args.train_rbf_subtract_fi, dtype=bool),
            }
            weight_path = rbf_training_buffer.save_weights(
                args.train_rbf_weight_path,
                full_rbf_weights,
                metadata=metadata,
            )
            print(f"Saved fitted full-RBF initial weights to {weight_path}")
            print(f"Fitted full-RBF weight shape: {full_rbf_weights.shape}")
            print(f"Fitted full-RBF weight norm: {np.linalg.norm(full_rbf_weights)}")

        plot_eef_wrench_log(wrench_log, output_path=args.wrench_plot_path, show=args.show_wrench_plot)
    finally:
        env.close()


if __name__ == "__main__":
    main()
