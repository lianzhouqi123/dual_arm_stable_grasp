import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np


# =========================
# Demo args / default config
# =========================
DEFAULT_SHOW = True  # 是否打开MuJoCo可视化窗口
DEFAULT_CONTROL_DT = 0.001  # 控制周期，单位秒
DEFAULT_PHYSICS_TIMESTEP = 0.001  # 物理仿真的内部步长，None表示使用XML默认值
DEFAULT_RENDER_PERIOD = 0.02  # 可视化同步周期，单位秒；大于控制周期可减少高频渲染
# DEFAULT_XML_PATH = Path(__file__).resolve().parents[1] / "developsuit/assets/robots/mobile_robot.xml"  # 双机器人XML路径
DEFAULT_XML_PATH = Path(__file__).resolve().parents[1] / "developsuit/assets/robots/lunar_terrain/mobile_robot_lunar_terrain.xml"  # 双机器人XML路径
DEFAULT_TERRAIN_COLLISION_MODE = "flat"  # flat: 月面仅渲染并在隐藏平面接触；lunar: 高度场参与碰撞
DEFAULT_SEED = None  # reset时使用的随机种子，None表示不固定随机性
DEFAULT_PRINT_INTERVAL = 500  # 每隔多少个控制步打印一次状态
DEFAULT_VERBOSE_STEPS = 20  # 每个阶段开始时连续输出日志的控制步数
DEFAULT_USE_OBSERVER_ESTIMATES_FOR_CONTROL = False  # 是否用观测器估计的x_i,d/dx_i,d/ddx_i,d重构末端目标；False表示使用demo生成的真实期望轨迹
DEFAULT_USE_ESTIMATED_OBJECT_PARAMETERS_FOR_LOAD_DISTRIBUTION = True  # 使用工具动力学补偿后的接触wrench估计m和r_c，并用于QP载荷分配
DEFAULT_TOOL_WRENCH_COMPENSATION_ENABLED = True  # 从腕部F/T读数中扣除传感器下游末端工具的重力和惯性wrench
DEFAULT_SMC_REFERENCE_MODE = "mpc"  # 统一选择外层参考生成模式：xd、xc、adaptive_xc或mpc

# 基座扰动超参数：路面位移经低通后作为悬架基端激励，实际安装座qpos由MuJoCo动力学积分
DEFAULT_DISTURBANCE_MODE = "white_noise"  # 第八阶段安装座扰动模式，可选 none/sine/white_noise
DEFAULT_MOUNT_POSITION_LIMITS = [0.03, 0.03, 0.03, 0.15, 0.15, 0.15]  # 安装座位置扰动裁剪范围，前三维单位m，后三维单位rad
DEFAULT_SINE_DISTURBANCE_AMPLITUDE = [0.001, 0.001, 0.001, 0.01, 0.01, 0.01]  # 定频位置扰动幅值，前三维单位m，后三维单位rad
DEFAULT_SINE_DISTURBANCE_FREQUENCY = 10.0  # 定频震动频率，单位Hz
DEFAULT_SINE_DISTURBANCE_PHASE = 0.0  # 定频震动初始相位，单位rad
DEFAULT_WHITE_NOISE_DISTURBANCE_MEAN = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # 白噪音位置扰动均值，前三维单位m，后三维单位rad
DEFAULT_WHITE_NOISE_DISTURBANCE_STD = [0.0005, 0.0005, 0.0005, 0.005, 0.005, 0.005]  # 白噪音位置扰动标准差，前三维单位m，后三维单位rad
DEFAULT_WHITE_NOISE_LPF_CUTOFF_HZ = 8.0  # 底盘减震低通截止频率；越低越能隔离高频路面噪声
DEFAULT_WHITE_NOISE_LPF_ORDER = 2  # 级联一阶低通的阶数，2阶比1阶更接近底盘对高频扰动的滚降

# Step 1: 保持初始双臂关节目标
DEFAULT_STEP1_CONTROLLER = "joint"  # 第一阶段使用底层PD关节位置保持，不启用SMC
DEFAULT_HOLD_STEPS = 100  # 第一阶段保持初始关节目标的控制步数

# Step 2: 通过IK和关节限速轨迹对齐两个物体抓取点
DEFAULT_STEP2_CONTROLLER = "ik_joint"  # 第二阶段用IK生成关节目标，再按关节限速轨迹执行
DEFAULT_GRASP_SITE_1 = "grasp_on_object_1"  # 机器人1末端要对齐的物体抓持点site名
DEFAULT_GRASP_SITE_2 = "grasp_on_object_2"  # 机器人2末端要对齐的物体抓持点site名
DEFAULT_ALIGN_STEPS = 2500  # 第二阶段双末端对齐物体抓取点的控制步数
DEFAULT_MAX_ARM_JOINT_SPEED = 0.2  # IK靠近阶段机械臂关节角速度上限，单位rad/s
DEFAULT_IK_REPLAN_INTERVAL = 50  # 第二阶段每隔多少个控制步重新计算一次IK目标

# Step 3: 保持机械臂关节目标不动并闭合双夹爪
DEFAULT_STEP3_CONTROLLER = "joint"  # 第三阶段机械臂关节保持，夹爪用关节位置闭合
DEFAULT_ENABLE_STEP3_GRIPPER_CLOSE = False  # 是否执行Step 3夹爪闭合；False时夹爪保持打开/当前状态并直接进入weld流程
DEFAULT_CLOSE_STEPS = 1000  # 第三阶段保持机械臂不动并闭合夹爪的控制步数
DEFAULT_GRIPPER_CLOSE_QPOS = -0.4  # 夹爪抓紧时的主动关节角目标，XML关节范围为[-0.91,0]
DEFAULT_PRE_WELD_REALIGN_STEPS = 400  # 夹爪闭合后、weld激活前重新对齐EEF site到当前物体抓持site的步数

# Step 4: 启用weld后切换到SMC保持抓取状态
DEFAULT_STEP4_CONTROLLER = "ntsmc_rbf"  # 第四阶段启用weld后，用NTSMC+RBF末端力矩控制保持当前末端位姿
DEFAULT_WELD_HOLD_STEPS = 1000  # 第四阶段启用weld后用SMC保持抓取状态的控制步数
DEFAULT_ENABLE_GRASP_WELD = True  # 第四阶段开始前是否启用末端与物体抓持点的weld防滑连接
DEFAULT_GRASP_WELD_SOLREF = [0.005, 1.0]  # 目标weld solref；timeconst大于XML硬weld，作为柔性防滑连接
DEFAULT_GRASP_WELD_SOLIMP = [0.98, 0.995, 0.001]  # 目标weld solimp；降低约束阻抗并放宽width，减少闭链预载
DEFAULT_GRASP_WELD_RAMP_STEPS = 800  # weld激活后从软连接平滑过渡到目标刚度的步数
DEFAULT_GRASP_WELD_RAMP_INITIAL_SOLREF = [0.005, 1.0]  # ramp起点solref；更大的timeconst表示更软
DEFAULT_GRASP_WELD_RAMP_INITIAL_SOLIMP = [0.98, 0.995, 0.001]  # ramp起点solimp；降低初始约束阻抗并放宽width
DEFAULT_GRASP_WELD_IDENTIFICATION_TORQUE_SCALE = 1.0  # weld激活及Step 4 ramp起点的转动约束缩放
DEFAULT_GRASP_WELD_CONTROL_TORQUE_SCALE = 1.0  # Step 4恢复后的正常姿态约束缩放
DEFAULT_GRASP_WELD_CONTROL_TORQUE_RAMP_STEPS = 100  # Step 4内平滑恢复weld转动约束，后续阶段保持目标值
DEFAULT_POST_WELD_GRIPPER_MODE = "hold_current"  # weld后夹爪目标：hold_current保持当前qpos，closed继续压到闭合目标

# Step 5: 双臂末端一起沿世界z轴抬升物体
DEFAULT_STEP5_CONTROLLER = "ntsmc_rbf"  # 第五阶段用NTSMC+RBF末端力矩控制跟踪双末端上抬轨迹
DEFAULT_LIFT_STEPS = 3000  # 第五阶段双臂抬升物体的控制步数
DEFAULT_LIFT_HEIGHT = 0.1  # 第五阶段目标末端沿世界z轴上移高度，单位m

# Step 6: 抬升后继续保持当前末端目标
DEFAULT_STEP6_CONTROLLER = "ntsmc_rbf"  # 第六阶段用NTSMC+RBF末端力矩控制保持抬升后的末端位姿
DEFAULT_FINAL_HOLD_STEPS = 1000  # 抬升离地后静止1 s，为质量/质心准静态估计留出稳定窗口

# Step 7: 以物体目标为中心，在世界YOZ平面跟踪圆轨迹
DEFAULT_STEP7_CONTROLLER = "ntsmc_rbf"  # 第七阶段用NTSMC+RBF控制双末端跟随物体圆轨迹对应的抓取点轨迹
DEFAULT_STEP7_CIRCLE_RADIUS = 0.025  # 第七阶段物体目标圆轨迹半径，单位m
DEFAULT_STEP7_CIRCLE_PERIOD = 2.0  # 第七阶段物体目标圆轨迹周期，单位s；较慢轨迹避免z向动态滞后
DEFAULT_STEP7_STEPS = 2000  # 第七阶段圆轨迹跟踪的控制步数，None表示按当前dt和周期自动走完一圈

# Step 8: 保持当前末端目标，同时对机械臂安装座施加位置扰动
DEFAULT_STEP8_CONTROLLER = "ntsmc_rbf"  # 第八阶段用NTSMC+RBF保持末端目标，并给安装座加位置扰动
DEFAULT_DISTURBANCE_STEPS = 3000  # 第八阶段安装座位置扰动的控制步数

# Step 9: 扰动结束后继续保持物体目标位置
DEFAULT_STEP9_CONTROLLER = "ntsmc_rbf"  # 第九阶段用NTSMC+RBF继续保持step8使用的固定物体目标位置
DEFAULT_POST_DISTURBANCE_HOLD_STEPS = 2000  # 第九阶段扰动结束后的保持控制步数

# NTSMC+RBF 参数：始终作为内层跟踪器；外层参考由smc_reference_mode统一选择
DEFAULT_NTSMC_BETA = [0.18, 0.18, 0.18, 0.16, 0.16, 0.16]  # 减小beta以加快滑模面上x_c跟踪误差收敛
DEFAULT_NTSMC_P = 5  # NTSMC指数p，要求为正奇数且1<p/q<2
DEFAULT_NTSMC_Q = 3  # NTSMC指数q，要求为正奇数且1<p/q<2
DEFAULT_NTSMC_KV = [1200] * 3 + [300.0] * 3  # 提高x_c跟踪带宽；基座动态由RBF在线补偿
DEFAULT_NTSMC_KV_DELTA = [1.0] * 3 + [1.0] * 3  # 高内力时增加的阻尼型增益Delta Kv
DEFAULT_NTSMC_KS = [25.0] * 3 + [16.0] * 3  # 终端项仅保留大误差收敛能力，避免在weld闭链中激发高频内力极限环
DEFAULT_NTSMC_KS_MIN = [20.0] * 3 + [8.0] * 3  # 高内力时的终端增益下界Ks,min
DEFAULT_NTSMC_NONSINGULAR_TWIST_BOUNDARY = [0.05] * 3 + [0.2] * 3  # 速度误差分数次幂边界层，压低离散闭链的采样级速度增益
DEFAULT_NTSMC_TERMINAL_SURFACE_BOUNDARY = [0.002] * 3 + [0.01] * 3  # 滑模面终端项边界层，大误差处仍保留NTSMC非线性
DEFAULT_NTSMC_INTERNAL_FORCE_LOW = 30.0  # 增益调度低阈值F_L，使用每个末端6维内力残差的2范数
DEFAULT_NTSMC_INTERNAL_FORCE_HIGH = 160.0  # 增益调度高阈值F_H，要求F_H>F_L
DEFAULT_NTSMC_GAIN_SCHEDULING_ENABLED = False  # 是否启用基于内力的Kv/Ks增益调度；False时固定使用Kv0/Ks0
DEFAULT_NTSMC_ROBUST_GAIN = [10.0] * 3 + [0.15] * 3  # 鲁棒tanh项增益；比原高抖振版本小，但不再削弱主跟踪
DEFAULT_NTSMC_UNCERTAINTY_UPPER_BOUND = [1.0] * 3 + [0.045] * 3   # 未建模不确定性上界；鲁棒增益不得低于该值
DEFAULT_NTSMC_ROBUST_SLOPE = 10.0  # tanh(robust_slope*s)斜率，越大越接近sign但更易抖振
DEFAULT_NTSMC_ROBUST_BOUNDARY_SOFT_SCALE = 1.0  # NTSMC不随内力阻抗softness变软；柔顺只由x_c生成层实现
DEFAULT_NTSMC_RBF_NUM_CENTERS = 128  # RBF高斯基函数数量L
DEFAULT_NTSMC_RBF_CENTER_RANGE = 1.0  # RBF中心随机采样范围[-range, range]
DEFAULT_NTSMC_RBF_WIDTH = 1.5  # RBF高斯基函数宽度b
DEFAULT_NTSMC_RBF_INPUT_SCALE = (  # RBF输入归一化尺度，按[qpos,qvel,dx_c,ddx_c,e,de]拼成36维
    [np.pi] * 6  # qpos归一化尺度，关节角统一按pi rad
    + [10.0] * 6  # qvel归一化尺度，关节速度统一按10 rad/s
    + [1.0] * 3  # dx_c平动速度归一化尺度，单位m/s
    + [10.0] * 3  # dx_c角速度归一化尺度，单位rad/s
    + [5.0] * 3  # ddx_c平动加速度归一化尺度，单位m/s^2
    + [20.0] * 3  # ddx_c角加速度归一化尺度，单位rad/s^2
    + [0.1] * 3  # 平动位置误差归一化尺度，单位m
    + [0.5] * 3  # 姿态误差归一化尺度，单位rad
    + [1.0] * 3  # 平动速度误差归一化尺度，单位m/s
    + [10.0] * 3  # 角速度误差归一化尺度，单位rad/s
)
DEFAULT_NTSMC_RBF_ADAPTATION_GAIN = [1800.0] * 3 + [2.0] * 3  # 配合更快的NTSMC平动收敛，在小滑模误差下仍能及时学习重力偏置
DEFAULT_NTSMC_RBF_BIAS_ADAPTATION_GAIN = [3600.0] * 3 + [1.0] * 3  # 准静态恒定基函数学习率，使z向重力残差在Step 6的1 s保持窗口内快速收敛
DEFAULT_NTSMC_RBF_ADAPTATION_DEADZONE = [0.00025] * 3 + [0.002] * 3  # 缩小平动死区，使RBF能继续消除z向毫米级稳态误差
DEFAULT_NTSMC_RBF_BIAS_ADAPTATION_ACTIVITY_THRESHOLD = 0.02  # 各通道RBF只在归一化速度/加速度足够小时更新
DEFAULT_NTSMC_RBF_LEAK = 2e-3  # RBF权重sigma-modification泄漏项，抑制权重漂移
DEFAULT_NTSMC_RBF_WEIGHT_LIMIT = 40.0  # RBF权重逐元素投影限幅
DEFAULT_NTSMC_RBF_OUTPUT_LIMIT = [50.0, 50.0, 70.0] + [6.0] * 3  # RBF任务空间补偿wrench限幅
DEFAULT_NTSMC_RBF_ENABLED = True  # 是否启用RBF补偿和在线权重更新
DEFAULT_NTSMC_RBF_SEED = 11  # RBF中心随机种子，robot_id会叠加到该seed上
DEFAULT_NTSMC_WRENCH_LIMIT = [220.0, 220.0, 280.0, 40.0, 40.0, 40.0]  # NTSMC任务空间命令wrench限幅；允许硬跟踪x_c
DEFAULT_NTSMC_WRENCH_SOFT_SCALE = [1.0] * 6  # 不让内力阻抗softness削弱NTSMC跟踪器
DEFAULT_NTSMC_TASK_TERM_LIMIT = [80.0, 80.0, 100.0, 24.0, 24.0, 24.0]  # 提高task_term限幅，避免10Hz x_c动态被裁剪
DEFAULT_NTSMC_TASK_TERM_SOFT_SCALE = [1.0] * 6  # 不让内力阻抗softness削弱NTSMC跟踪器
DEFAULT_NTSMC_CONTROL_MODE = "ntsmc_tracking"  # 新模式：低频NTSMC跟踪x_c，高频由显式末端K/D阻抗柔顺；ntsmc_tracking可回退旧控制律
DEFAULT_NTSMC_TRACKING_FILTER_CUTOFF_HZ = 200.0  # NTSMC误差低通截止频率；10Hz完整保留，仅让接近500Hz控制采样上限的分量退出滑模项
DEFAULT_NTSMC_REFERENCE_ACC_FILTER_CUTOFF_HZ = 200.0  # ddx_c前馈低通截止频率，避免采样级参考绕过误差分频直接注入力矩
DEFAULT_NTSMC_INNER_IMPEDANCE_STIFFNESS = [500.0, 500.0, 700.0, 20.0, 20.0, 20.0]  # 高频激活时的内层显式末端刚度[N/m,Nm/rad]
DEFAULT_NTSMC_INNER_IMPEDANCE_DAMPING = [10.0, 10.0, 12.0, 1.0, 1.0, 1.0]  # 高频激活时的内层显式末端阻尼[Ns/m,Nms/rad]
DEFAULT_NTSMC_INNER_IMPEDANCE_SOFT_STIFFNESS_SCALE = [0.2] * 3 + [0.5] * 3  # alpha=1时显式末端刚度缩放，平动优先变软
DEFAULT_NTSMC_INNER_IMPEDANCE_SOFT_DAMPING_SCALE = [0.45] * 3 + [0.7] * 3  # alpha=1时显式末端阻尼缩放，保持正阻尼但减少白噪声速度反力
DEFAULT_NTSMC_LOW_FREQUENCY_SOFT_SCALE = [1.0] * 6  # 高频柔顺不削弱低频NTSMC权威，避免Step7等正常轨迹跟踪回退
DEFAULT_NTSMC_RBF_HIGH_FREQUENCY_CUTOFF_HZ = 15.0  # RBF高频内力检测的低/高频分界
DEFAULT_NTSMC_RBF_HIGH_FREQUENCY_WRENCH_THRESHOLD = [8.0] * 3 + [1.5] * 3  # 高频残差超过阈值时冻结对应动态RBF权重，准静态bias通道仍可更新
DEFAULT_NTSMC_HIGH_FREQUENCY_WRENCH_FEEDBACK_SCALE = [0.5] * 3 + [0.3] * 3  # 仅对F_I高频分量施加反向卸载wrench；不重复补偿外层已处理的低频内力
DEFAULT_NTSMC_HIGH_FREQUENCY_WRENCH_FEEDBACK_SIGN = -1.0  # 高频内力反馈符号；-1保持原反向卸载，+1用于符号消融试验
DEFAULT_NTSMC_TORQUE_LIMIT = [180.0, 180.0, 130.0, 60.0, 60.0, 45.0]  # NTSMC输出关节力矩限幅，按关节1到6排列
DEFAULT_NTSMC_TORQUE_LIMIT_SAFETY = 0.9  # 任务wrench映射到关节力矩后，超过该限幅比例则连续缩放，避免硬撞限幅
DEFAULT_NTSMC_USE_BIAS_COMPENSATION = False  # 是否加入MuJoCo qfrc_bias重力/科氏等偏置补偿；默认关闭以贴近真实控制可用信息
DEFAULT_NTSMC_INTERNAL_WRENCH_FEEDFORWARD_SCALE = [0.0] * 6  # x_c已包含内力阻抗响应，默认不再前馈残差内力以免重复补偿并触发wrench限幅
DEFAULT_NTSMC_USE_DR0 = True  # NTSMC+RBF是否使用Dr0映射；改为True即可启用世界系Jr/Pinocchio Mr
DEFAULT_NTSMC_DR0_ROTATIONAL_INERTIA_FLOOR = [0.0, 0.0, 0.0]  # 夹爪惯量已并入Pinocchio Mr，不再添加经验性Dr0转动块补偿
DEFAULT_NTSMC_JOINT_POSTURE_STIFFNESS = [1.2, 1.2, 1.0, 0.4, 0.4, 0.3]  # 关节姿态正则刚度；弱二级目标，抑制持续绕圈
DEFAULT_NTSMC_JOINT_POSTURE_DAMPING = [0.8, 0.8, 0.7, 0.25, 0.25, 0.2]  # 关节姿态正则阻尼
DEFAULT_NTSMC_JOINT_POSTURE_TORQUE_LIMIT = [4.0, 4.0, 3.0, 1.2, 1.2, 0.9]  # 姿态正则力矩限幅，避免二级目标抢主任务

# 内力阻抗层参数：当DEFAULT_SMC_REFERENCE_MODE="xc"时，NTSMC+RBF跟踪由该层生成的x_c
DEFAULT_INTERNAL_FORCE_IMPEDANCE_MASS = [0.5, 0.5, 0.5, 0.1, 0.1, 0.1]  # 降低虚拟质量，提高x_c对10Hz基座动态的响应带宽
DEFAULT_INTERNAL_FORCE_IMPEDANCE_STIFFNESS = [32000.0, 32000.0, 40000.0, 12000.0, 12000.0, 12000.0]  # 提高阻抗固有频率；软模式仍保留明显柔顺
DEFAULT_INTERNAL_FORCE_IMPEDANCE_DAMPING = None  # 内力阻抗虚拟阻尼，None表示由env按2*sqrt(M*K)生成临界阻尼
DEFAULT_INTERNAL_FORCE_IMPEDANCE_SOFT_STIFFNESS_SCALE = [0.15] * 3 + [0.5] * 3  # alpha=1时内力阻抗刚度相对硬模式的比例；转动不软化
DEFAULT_INTERNAL_FORCE_IMPEDANCE_SOFT_DAMPING_SCALE = [0.5] * 3 + [1.0] * 3  # alpha=1时阻尼随软刚度近似保持临界阻尼；转动不软化
DEFAULT_DESIRED_INTERNAL_WRENCH = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # 期望内力wrench，[Fx,Fy,Fz,Mx,My,Mz]
DEFAULT_INTERNAL_WRENCH_LPF_CUTOFF_HZ = 30.0  # 保留10Hz内力动态并降低滤波相位滞后；<=0表示关闭滤波
DEFAULT_INTERNAL_WRENCH_LPF_ORDER = 2  # 二阶级联在保留10Hz响应的同时抑制weld/F-T采样级内力纹波
DEFAULT_LOAD_DISTRIBUTION_ALPHA_F = 1.0  # QP载荷分配力项权重系数，H_f=alpha_f/safe_f^2
DEFAULT_LOAD_DISTRIBUTION_ALPHA_TAU = 1.0  # QP载荷分配力矩项权重系数，H_tau=alpha_tau/safe_tau^2
DEFAULT_F_EE_SAFE_LIMITS = [100.0, 100.0, 100.0, 50.0, 50.0, 50.0]  # 每个末端QP安全wrench上限，[N,N,N,Nm,Nm,Nm]
DEFAULT_INTERNAL_FORCE_ACCELERATION_LIMIT = [20.0] * 3 + [80.0] * 3  # 放宽x_c动态限幅，覆盖10Hz基座扰动所需加速度
DEFAULT_INTERNAL_FORCE_VELOCITY_LIMIT = [0.5] * 3 + [2.0] * 3  # 放宽x_c速度限幅，避免高频参考被截断
DEFAULT_INTERNAL_FORCE_POSE_ERROR_LIMIT = [0.4] * 3 + [0.6] * 3  # x_d到x_c最大偏移，限制内力阻抗参考漂移
DEFAULT_INTERNAL_FORCE_COUPLING_GAIN = [1.0]  # 论文s_i交叉耦合积分项增益，可写成标量或双机器人2维

# 非迭代分布式MPC：闭链相对刚度/阻尼没有在项目中预先辨识，默认保持0，
# 用户应通过命令行或配置传入实验/仿真辨识结果。
DEFAULT_INTERNAL_FORCE_MPC_HORIZON = 50  # 预测时域长度N，表示每次MPC向前预测5个离散步
DEFAULT_INTERNAL_FORCE_MPC_UPDATE_PERIOD = 200  # MPC更新周期，单位为控制步；每10个高速控制周期重新优化一次
DEFAULT_INTERNAL_FORCE_MPC_RELATIVE_STIFFNESS = [0.0] * 6  # 双臂闭链相对等效刚度，单位[N/m,N/m,N/m,Nm/rad,Nm/rad,Nm/rad]；0表示暂不启用该模型项
DEFAULT_INTERNAL_FORCE_MPC_RELATIVE_DAMPING = [0.0] * 6  # 双臂闭链相对等效阻尼，单位[Ns/m,Ns/m,Ns/m,Nms/rad,Nms/rad,Nms/rad]；0表示暂不启用该模型项
DEFAULT_INTERNAL_FORCE_MPC_MAX_NEIGHBOR_AGE = 0.25  # 邻居预测计划最大允许年龄，单位s；超过后忽略邻居计划并退回本地内力预测
DEFAULT_INTERNAL_FORCE_MPC_OMEGA_MIN = [1.0] * 6  # MPC优化的内力阻抗自然频率下限，单位rad/s
DEFAULT_INTERNAL_FORCE_MPC_OMEGA_MAX = [40.0] * 6  # MPC优化的内力阻抗自然频率上限，单位rad/s
DEFAULT_INTERNAL_FORCE_MPC_ZETA_MIN = [0.2] * 6  # MPC优化的内力阻抗阻尼比下限，无量纲；保持正阻尼
DEFAULT_INTERNAL_FORCE_MPC_ZETA_MAX = [2.5] * 6  # MPC优化的内力阻抗阻尼比上限，无量纲
DEFAULT_INTERNAL_FORCE_MPC_DELTA_OMEGA_MAX = [4.0] * 6  # 相邻MPC预测步或滚动更新之间omega最大变化量，单位rad/s
DEFAULT_INTERNAL_FORCE_MPC_DELTA_ZETA_MAX = [0.35] * 6  # 相邻MPC预测步或滚动更新之间zeta最大变化量，无量纲

# 自适应软硬调节：把alpha想象成双臂共同使用的“柔软度旋钮”：
#   alpha=0像双手握紧物体，优先保持位置、姿态和内力；alpha=1像戴上柔顺手套，
#   遇到挤压或碰撞时主动让出一点位移，避免把接触冲击硬顶回去。
#   两只手共用同一个旋钮，任何一侧感到危险，都会把整对手臂调软。
# 每个控制周期的直观过程（i=左右臂，j=Fx/Fy/Fz/Mx/My/Mz）：
#   1) 先看内力误差：误差除以wrench_scale得到“危险程度”rho_force；
#      因此scale越小，同样的力/力矩越容易被认为危险，alpha越容易升高。
#   2) 对rho_force做一个很短的低通，滤掉单个采样点的尖峰；再用smoothstep平滑映射：
#      rho_force<=force_rise_start时基本不软化，达到force_rise_full时内力项推到alpha=1。
#   3) 同时看物体位姿误差：位姿误差越大，说明当前更需要“稳住姿态”，
#      因此alpha_pose会从alpha_nominal逐渐降到0，抑制过度柔顺。
#   4) 双臂取更危险的一侧：alpha_command=max(alpha_force, alpha_pose)；
#      alpha不会瞬间跳变，而是用tau_soft快速变软、用tau_hard慢慢变硬。
#      变硬前还要求内力风险低于recovery_threshold并持续force_low_dwell，避免反复抖动。
#   使用xc模式时旋钮固定在alpha=0；只有adaptive_xc模式启用alpha调度。
# alpha的实际作用：内力阻抗层的刚度/阻尼随旋钮连续变化：
#   K(alpha)=exp((1-alpha)log(K_h)+alpha*log(K_s))，B(alpha)=(1-alpha)B_h+alpha*B_s。
#   若启用NTSMC对应调度，alpha还会改变Kv/Ks、鲁棒项边界层以及task/wrench限幅，
#   使控制器在高风险时少“硬顶”，低风险时再逐渐恢复硬跟踪。
# 公式摘要：rho_force=max_j(|w_internal-w_desired|/wrench_scale)，
#   alpha_command=max(alpha_force, alpha_pose)，alpha<-alpha+dt/tau*(alpha_command-alpha)。
DEFAULT_ADAPTIVE_SOFTNESS_INTERNAL_WRENCH_SCALE = [10.0] * 3 + [5.0] * 3  # 内力风险归一化尺度；转动力矩更晚触发软化
DEFAULT_ADAPTIVE_SOFTNESS_OBJECT_POSE_SCALE = [0.02] * 3 + [0.2] * 3  # 物体位姿误差归一化尺度，前三维m、后三维rad；转动尺度减小使姿态误差更早触发恢复刚度
DEFAULT_ADAPTIVE_SOFTNESS_ALPHA_NOMINAL = 0.1  # 内力和物体误差都较小时的名义柔软度，alpha=0硬、alpha=1软；降低无扰动时的默认软化
DEFAULT_ADAPTIVE_SOFTNESS_FORCE_RISE_START = 0.5  # 归一化内力风险开始触发柔软度上升的阈值
DEFAULT_ADAPTIVE_SOFTNESS_FORCE_RISE_FULL = 1.0  # 归一化内力风险达到该值时，内力项对应的柔软度为1
DEFAULT_ADAPTIVE_SOFTNESS_FORCE_RECOVERY_THRESHOLD = 0.35  # 允许恢复刚度的低内力风险阈值
DEFAULT_ADAPTIVE_SOFTNESS_POSE_RISE_START = 0.3  # 归一化物体位姿风险开始降低名义柔软度的阈值
DEFAULT_ADAPTIVE_SOFTNESS_POSE_RISE_FULL = 1.0  # 归一化物体位姿风险达到该值时，名义柔软度降为0
DEFAULT_ADAPTIVE_SOFTNESS_TAU_SOFT = 0.05  # alpha上升的时间常数，单位s；越小表示越快变软
DEFAULT_ADAPTIVE_SOFTNESS_TAU_HARD = 1.0  # alpha下降的时间常数，单位s；越大表示越慢恢复刚度
DEFAULT_ADAPTIVE_SOFTNESS_FORCE_LOW_DWELL = 0.3  # 允许alpha下降前内力持续低于恢复阈值的时间，单位s
DEFAULT_ADAPTIVE_SOFTNESS_FORCE_ENVELOPE_TAU = 0.03  # 内力风险包络低通时间常数，单位s
DEFAULT_ADAPTIVE_SOFTNESS_INITIAL_ALPHA = None  # alpha初值，None表示使用alpha_nominal

# 论文x_i,r观测器参数：只维护并记录，不参与当前SMC控制
DEFAULT_XIR_OBSERVER_ENABLED = True  # 是否启用x_i,r估计；关闭时所有机器人直接复制真实xr
DEFAULT_XIR_OBSERVER_GAIN_MODE = "constant"  # x_i,r观测器增益模式：constant使用下方常数k1；adaptive按论文维护k3再生成k1
DEFAULT_XIR_OBSERVER_K_SIGN = [0.2] * 3 + [0.2] * 3 # 有限时间sign项增益，前三维m/s，后三维rad/s
DEFAULT_XIR_OBSERVER_K_LINEAR = [0.03] * 3 + [0.01] * 3  # 线性同步项增益
DEFAULT_XIR_OBSERVER_K3_INITIAL = [0., 0.]  # adaptive模式k3_ir初值；公式k1_ir=||x_dot_ie||+||S(omega_ie)R_ie||*k3_ir
DEFAULT_XIR_OBSERVER_K3_ADAPTATION_GAIN = [0.1] * 6  # adaptive模式k3_dot=Proj(delta_x_ir^T*Gamma_ir*delta_x_ir)中的Gamma_ir对角项
DEFAULT_XIR_OBSERVER_K3_MIN = 1e-6  # adaptive模式k3投影下界
DEFAULT_XIR_OBSERVER_K3_MAX = 10.0  # adaptive模式k3投影上界
DEFAULT_XIR_OBSERVER_INITIAL_ERROR = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.08, -0.04, 0.04, 0.0, 0.0, 0.25]  # robot1已知真值，robot2初始估计误差

# 论文x_i,d三阶观测器参数：e_x=x_neighbor_hat-x_hat, e_v=v_neighbor_hat-v_hat, e_a=a_neighbor_hat-a_hat
# 公式：dot(x_hat)=v_hat+KX*sig^alpha(e_x)；dot(v_hat)=a_hat+KV*sig^beta(e_v)；dot(a_hat)=KA*(sign(e_a)+sig^gamma(e_a))
# 其中sig^a(e)=sign(e)*|e|^a；因为代码误差定义为neighbor-self，上式等价于论文的负号形式。
DEFAULT_XD_OBSERVER_ENABLED = True  # 是否启用x_i,d三阶估计；关闭时所有机器人直接复制真实期望轨迹
DEFAULT_XD_OBSERVER_GAIN_MODE = "constant"  # x_i,d观测器增益模式：constant使用下方常数KX/KV/KA；adaptive按论文投影律维护KX/KV/KA
DEFAULT_XD_OBSERVER_KX_GAIN = [10.0] * 6  # dot(x_hat)中的KX*sig^alpha(e_x)增益
DEFAULT_XD_OBSERVER_KV_GAIN = [10.0] * 6  # dot(v_hat)中的KV*sig^beta(e_v)增益
DEFAULT_XD_OBSERVER_KA_GAIN = [10.0] * 6  # dot(a_hat)中的KA*(sign(e_a)+sig^gamma(e_a))增益
DEFAULT_XD_OBSERVER_KX_ADAPTATION_GAIN = [1.0] * 6  # adaptive模式KX_dot=Proj(e_x^T*Gamma1*e_x)中的Gamma1对角项
DEFAULT_XD_OBSERVER_KV_ADAPTATION_GAIN = [1.0] * 6  # adaptive模式KV_dot=Proj(e_v^T*Gamma2*e_v)中的Gamma2对角项
DEFAULT_XD_OBSERVER_KA_ADAPTATION_GAIN = [1.0] * 6  # adaptive模式KA_dot=Proj(e_a^T*Gamma3*e_a)中的Gamma3对角项
DEFAULT_XD_OBSERVER_GAIN_MIN = 1e-6  # adaptive模式KX/KV/KA投影下界
DEFAULT_XD_OBSERVER_GAIN_MAX = 50.0  # adaptive模式KX/KV/KA投影上界
DEFAULT_XD_OBSERVER_ALPHA = [0.8, 0.8, 0.8, 0.8, 0.8, 0.8]  # x_d估计器sig^alpha指数，论文要求0<alpha<1
DEFAULT_XD_OBSERVER_BETA = [0.8, 0.8, 0.8, 0.8, 0.8, 0.8]  # dx_d估计器sig^beta指数，论文要求0<beta<1
DEFAULT_XD_OBSERVER_GAMMA = [0.8, 0.8, 0.8, 0.8, 0.8, 0.8]  # ddx_d估计器sig^gamma指数，论文要求0<gamma<1
DEFAULT_XD_OBSERVER_INITIAL_POSE_ERROR = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.08, -0.04, 0.04, 0.0, 0.0, 0.25]  # robot2初始x_d估计误差
DEFAULT_XD_OBSERVER_INITIAL_TWIST_ERROR = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.02, -0.01, 0.01, 0.0, 0.0, 0.05]  # robot2初始dx_d估计误差
DEFAULT_XD_OBSERVER_INITIAL_ACC_ERROR = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # robot2初始ddx_d估计误差

# 准静态物体参数估计：只维护估计值，不参与当前控制
DEFAULT_QS_OBJECT_PARAMETER_ESTIMATION_ENABLED = True  # 是否启用m和r_c准静态估计
DEFAULT_QS_WRENCH_LPF_ALPHA = 0.02  # 合wrench低通滤波系数，越小越平滑
DEFAULT_QS_MOTION_LPF_ALPHA = 0.02  # 物体twist低通系数，抑制weld约束求解产生的逐步速度抖动
DEFAULT_QS_FORCE_ONLY_COM_ESTIMATION = True  # 用接触力及r×F估计质心，排除刚性weld的伪约束力矩
DEFAULT_QS_VEL_THRESH = 0.01  # 准静态判断：物体参考点线速度范数阈值，m/s
DEFAULT_QS_ACC_THRESH = 0.2  # 经低通后的准静态线加速度阈值，避开weld求解器的残余抖动
DEFAULT_QS_OMEGA_THRESH = 0.05  # 经低通后的准静态角速度阈值，rad/s
DEFAULT_QS_WRENCH_RATE_THRESH = 2.0  # 准静态判断：低通wrench单步变化范数阈值
DEFAULT_QS_ESTIMATION_WINDOW_SIZE = 100  # 准静态样本窗口长度，达到后用median更新估计
DEFAULT_QS_CLEAR_WINDOW_ON_NONSTATIC = True  # 若遇到非准静态过程，是否清空样本窗口并要求重新连续积累准静态样本
DEFAULT_QS_FREEZE_AFTER_FIRST_UPDATE = True  # 首次完整窗口更新后锁定估计，避免后续运动/恢复weld刚度污染结果
DEFAULT_MASS_MIN = 0.01  # 质量估计下限，kg
DEFAULT_MASS_MAX = 100.0  # 质量估计上限，kg
DEFAULT_DEFAULT_COM_Z_FROM_REF = 0.0  # 纯重力下不可观的r_c z分量默认值，m
DEFAULT_COM_MIN = [-1.0, -1.0, -1.0]  # r_c估计物理下限，世界系m
DEFAULT_COM_MAX = [1.0, 1.0, 1.0]  # r_c估计物理上限，世界系m
DEFAULT_OBJECT_MASS_EST_INITIAL = None  # 质量估计初值，None表示用MuJoCo真实质量初始化
DEFAULT_OBJECT_COM_FROM_REF_WORLD_EST_INITIAL = None  # r_c估计初值，None表示用MuJoCo真实质心偏置初始化

# 绘图/日志输出
DEFAULT_FIG_OUTPUT_DIR = "fig/dual_ntsmc_rbf"  # 默认图片输出文件夹
DEFAULT_WRENCH_PLOT_PATH = str(Path(DEFAULT_FIG_OUTPUT_DIR) / "eef_wrench.png")  # 双臂末端世界系wrench曲线保存路径
DEFAULT_INTERNAL_WRENCH_PLOT_PATH = str(Path(DEFAULT_FIG_OUTPUT_DIR) / "internal_wrench.png")  # 载荷分配残差内力F_I_ee_local曲线保存路径
DEFAULT_INTERNAL_WRENCH_WORLD_PLOT_PATH = str(Path(DEFAULT_FIG_OUTPUT_DIR) / "internal_wrench_world.png")  # 载荷分配残差内力F_I_ee_world曲线保存路径
DEFAULT_LOAD_DISTRIBUTION_PLOT_PATH = str(Path(DEFAULT_FIG_OUTPUT_DIR) / "load_distribution_fee.png")  # QP分配的末端期望wrench F_E_ee_world曲线保存路径
DEFAULT_QS_OBJECT_PARAMETER_PLOT_PATH = str(Path(DEFAULT_FIG_OUTPUT_DIR) / "qs_object_parameter_estimation.png")  # 准静态估计m和r_c曲线保存路径
DEFAULT_XIR_ESTIMATION_PLOT_PATH = str(Path(DEFAULT_FIG_OUTPUT_DIR) / "xir_estimation_error.png")  # 每个机器人x_i,r估计误差曲线保存路径
DEFAULT_XD_ESTIMATION_PLOT_PATH = str(Path(DEFAULT_FIG_OUTPUT_DIR) / "xd_estimation_error.png")  # 每个机器人x_i,d三阶估计误差曲线保存路径
DEFAULT_MOUNT_DISTURBANCE_PLOT_PATH = str(Path(DEFAULT_FIG_OUTPUT_DIR) / "mount_disturbance.png")  # 第八阶段安装座位置扰动曲线保存路径
DEFAULT_OBJECT_TRACKING_PLOT_PATH = str(Path(DEFAULT_FIG_OUTPUT_DIR) / "object_tracking.png")  # 物体当前位置、期望位置和误差曲线保存路径
DEFAULT_EEF_OBJECT_TRACKING_PLOT_PATH = str(Path(DEFAULT_FIG_OUTPUT_DIR) / "eef_object_tracking.png")  # 双臂末端x、x_d和内力阻抗x_c跟踪曲线保存路径
DEFAULT_SHOW_WRENCH_PLOT = False  # 仿真结束后是否弹出matplotlib图窗
DEFAULT_METRICS_PATH = str(Path(DEFAULT_FIG_OUTPUT_DIR) / "control_metrics.json")  # JSON指标输出路径，含weld对齐诊断

# 环境底层PD/执行器参数
DEFAULT_KP = None  # 20维底盘/机械臂/夹爪PD控制比例增益，None表示使用环境默认值
DEFAULT_DAMPING_RATIO = None  # 20维底盘/机械臂/夹爪阻尼比，None表示使用环境默认值
DEFAULT_GRIPPER_KP = None  # 夹爪主动关节单独kp，None表示使用环境默认硬夹爪增益
DEFAULT_GRIPPER_DAMPING_RATIO = None  # 夹爪主动关节单独阻尼比，None表示使用环境默认硬夹爪阻尼比
DEFAULT_KI = None  # 20维底盘/机械臂/夹爪积分增益，None表示使用环境默认值
DEFAULT_EFFORT_LIMITS = None  # 20维电机力矩限幅，None表示使用环境默认值
DEFAULT_OBJECT_QPOS = None  # 被运输物体初始位姿x,y,z,qw,qx,qy,qz，None表示使用XML初始值

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from developsuit.controllers.ntsmc_rbf_arm_controller import SingleArmNTSMCRBFController
from developsuit.envs.env import PiBotEnv
from developsuit.utils.transform_utils import normalize_quat_wxyz, quat2axisangle, quat2mat, mat2quat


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


def parse_args():
    parser = argparse.ArgumentParser(description="Dual-mobile-robot SMC grasp demo for developsuit.envs.env.PiBotEnv.")
    parser.add_argument(
        "--show",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_SHOW,
        help="Open the MuJoCo passive viewer. Use --no-show for headless runs.",
    )
    parser.add_argument("--dt", type=float, default=DEFAULT_CONTROL_DT, help="Control timestep.")
    parser.add_argument("--physics-timestep", type=float, default=DEFAULT_PHYSICS_TIMESTEP, help="Override XML physics timestep.")
    parser.add_argument("--render-period", type=float, default=DEFAULT_RENDER_PERIOD, help="Viewer sync period in seconds.")
    parser.add_argument("--xml-path", type=str, default=str(DEFAULT_XML_PATH), help="Path to the dual mobile_robot.xml file.")
    parser.add_argument("--terrain-collision-mode", choices=("flat", "lunar"), default=DEFAULT_TERRAIN_COLLISION_MODE, help="Use with lunar XML: flat renders hfield over hidden flat contact; lunar collides with the hfield.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed used by env.reset().")
    parser.add_argument("--print-interval", type=int, default=DEFAULT_PRINT_INTERVAL, help="Status print interval in control steps.")
    parser.add_argument("--verbose-steps", type=int, default=DEFAULT_VERBOSE_STEPS, help="Print every control step for the first N steps of each phase.")
    parser.add_argument("--use-observer-estimates-for-control", type=_bool_arg, default=DEFAULT_USE_OBSERVER_ESTIMATES_FOR_CONTROL, help="Use estimated x_i,d/dx_i,d/ddx_i,d instead of true desired object trajectory in SMC control phases.")
    parser.add_argument("--use-estimated-object-parameters-for-load-distribution", type=_bool_arg, default=DEFAULT_USE_ESTIMATED_OBJECT_PARAMETERS_FOR_LOAD_DISTRIBUTION, help="Use quasi-static estimated object mass and COM offset to build W_g for QP load distribution.")
    parser.add_argument("--tool-wrench-compensation-enabled", type=_bool_arg, default=DEFAULT_TOOL_WRENCH_COMPENSATION_ENABLED, help="Remove modeled wrist-sensor subtree gravity and inertia from EEF contact-wrench measurements.")
    parser.add_argument("--smc-reference-mode", type=str, choices=("xd", "xc", "adaptive_xc", "mpc"), default=DEFAULT_SMC_REFERENCE_MODE, help="Reference generation mode: xd direct; xc fixed impedance; adaptive_xc alpha-adaptive impedance; mpc MPC-tuned impedance.")

    parser.add_argument("--hold-steps", type=int, default=DEFAULT_HOLD_STEPS, help="Step 1 control steps to hold the initial dual-arm joint targets.")

    parser.add_argument("--grasp-site-1", type=str, default=DEFAULT_GRASP_SITE_1, help="Object grasp site tracked by robot 1.")
    parser.add_argument("--grasp-site-2", type=str, default=DEFAULT_GRASP_SITE_2, help="Object grasp site tracked by robot 2.")
    parser.add_argument("--align-steps", type=int, default=DEFAULT_ALIGN_STEPS, help="Step 2 control steps to align both EEFs with object grasp sites.")
    parser.add_argument("--max-arm-joint-speed", type=float, default=DEFAULT_MAX_ARM_JOINT_SPEED, help="Maximum arm joint speed in rad/s during IK approach.")
    parser.add_argument("--ik-replan-interval", type=int, default=DEFAULT_IK_REPLAN_INTERVAL, help="Recompute IK every N step-2 approach control steps.")

    parser.add_argument("--enable-step3-gripper-close", type=_bool_arg, default=DEFAULT_ENABLE_STEP3_GRIPPER_CLOSE, help="Whether to run Step 3 gripper closing before weld activation. False keeps grippers open/current and lets weld provide the grasp link.")
    parser.add_argument("--close-steps", type=int, default=DEFAULT_CLOSE_STEPS, help="Step 3 control steps to keep arms still and close both grippers.")
    parser.add_argument("--gripper-close-qpos", type=float, default=DEFAULT_GRIPPER_CLOSE_QPOS, help="Step 3 active gripper joint target qpos.")
    parser.add_argument("--pre-weld-realign-steps", type=int, default=DEFAULT_PRE_WELD_REALIGN_STEPS, help="IK joint-control steps after gripper closing and before weld activation; 0 disables the pre-weld alignment check/fix phase.")

    parser.add_argument("--weld-hold-steps", type=int, default=DEFAULT_WELD_HOLD_STEPS, help="Step 4 SMC control steps after optionally activating grasp welds.")
    parser.add_argument("--enable-grasp-weld", type=_bool_arg, default=DEFAULT_ENABLE_GRASP_WELD, help="Whether to activate rigid grasp welds before step 4.")
    parser.add_argument("--grasp-weld-solref", type=_float_list, default=DEFAULT_GRASP_WELD_SOLREF, help="2-D MuJoCo equality weld solref: timeconst,dampratio. Larger timeconst gives a softer grasp weld.")
    parser.add_argument("--grasp-weld-solimp", type=_float_list, default=DEFAULT_GRASP_WELD_SOLIMP, help="3-D or 5-D MuJoCo equality weld solimp. Lower d0/dwidth and larger width make the grasp weld more compliant.")
    parser.add_argument("--grasp-weld-ramp-steps", type=int, default=DEFAULT_GRASP_WELD_RAMP_STEPS, help="Joint-hold steps used to ramp the grasp weld from soft initial solver parameters to the target solver parameters.")
    parser.add_argument("--grasp-weld-ramp-initial-solref", type=_float_list, default=DEFAULT_GRASP_WELD_RAMP_INITIAL_SOLREF, help="2-D soft solref used at weld activation before ramping to --grasp-weld-solref.")
    parser.add_argument("--grasp-weld-ramp-initial-solimp", type=_float_list, default=DEFAULT_GRASP_WELD_RAMP_INITIAL_SOLIMP, help="3-D or 5-D soft solimp used at weld activation before ramping to --grasp-weld-solimp.")
    parser.add_argument("--grasp-weld-identification-torque-scale", type=float, default=DEFAULT_GRASP_WELD_IDENTIFICATION_TORQUE_SCALE, help="Initial weld rotational residual scale used before the Step 4 control ramp.")
    parser.add_argument("--grasp-weld-control-torque-scale", type=float, default=DEFAULT_GRASP_WELD_CONTROL_TORQUE_SCALE, help="Weld rotational residual scale reached during Step 4 and held afterward.")
    parser.add_argument("--grasp-weld-control-torque-ramp-steps", type=int, default=DEFAULT_GRASP_WELD_CONTROL_TORQUE_RAMP_STEPS, help="Step 4 steps used to ramp the weld rotational residual scale to its control value.")
    parser.add_argument("--post-weld-gripper-mode", choices=("hold_current", "closed"), default=DEFAULT_POST_WELD_GRIPPER_MODE, help="Gripper target after weld activation: hold_current removes extra position-servo squeeze; closed keeps the old behavior.")

    parser.add_argument("--lift-steps", type=int, default=DEFAULT_LIFT_STEPS, help="Step 5 SMC control steps to lift the grasped object.")
    parser.add_argument("--lift-height", type=float, default=DEFAULT_LIFT_HEIGHT, help="Step 5 world-frame z lift height in meters.")

    parser.add_argument("--final-hold-steps", type=int, default=DEFAULT_FINAL_HOLD_STEPS, help="Step 6 SMC control steps to hold the lifted object.")

    parser.add_argument("--step7-steps", type=int, default=DEFAULT_STEP7_STEPS, help="Step 7 SMC control steps for a world-frame YOZ object circle. Omit to run one full circle period.")
    parser.add_argument("--step7-circle-radius", type=float, default=DEFAULT_STEP7_CIRCLE_RADIUS, help="Step 7 object circle radius in meters.")
    parser.add_argument("--step7-circle-period", type=float, default=DEFAULT_STEP7_CIRCLE_PERIOD, help="Step 7 object circle period in seconds.")

    parser.add_argument("--disturbance-steps", type=int, default=DEFAULT_DISTURBANCE_STEPS, help="Step 8 control steps to hold EEF targets while applying mount position disturbance.")
    parser.add_argument("--disturbance-mode", type=str, choices=("none", "sine", "white_noise"), default=DEFAULT_DISTURBANCE_MODE, help="Step 8 mount disturbance mode.")
    parser.add_argument("--mount-position-limits", type=_float_list, default=DEFAULT_MOUNT_POSITION_LIMITS, help="Scalar or 6-D mount position disturbance clipping limits: dx,dy,dz,roll,pitch,yaw.")
    parser.add_argument("--sine-disturbance-amplitude", type=_float_list, default=DEFAULT_SINE_DISTURBANCE_AMPLITUDE, help="Scalar, 6-D, or 12-D sine position disturbance amplitude: dx,dy,dz,roll,pitch,yaw.")
    parser.add_argument("--sine-disturbance-frequency", type=float, default=DEFAULT_SINE_DISTURBANCE_FREQUENCY, help="Sine disturbance frequency in Hz.")
    parser.add_argument("--sine-disturbance-phase", type=float, default=DEFAULT_SINE_DISTURBANCE_PHASE, help="Sine disturbance phase in rad.")
    parser.add_argument("--white-noise-disturbance-mean", type=_float_list, default=DEFAULT_WHITE_NOISE_DISTURBANCE_MEAN, help="Scalar, 6-D, or 12-D white-noise position disturbance mean.")
    parser.add_argument("--white-noise-disturbance-std", type=_float_list, default=DEFAULT_WHITE_NOISE_DISTURBANCE_STD, help="Scalar, 6-D, or 12-D white-noise position disturbance std.")
    parser.add_argument("--white-noise-lpf-cutoff-hz", type=float, default=DEFAULT_WHITE_NOISE_LPF_CUTOFF_HZ, help="Cutoff frequency of the chassis low-pass filter applied to white-noise road displacement.")
    parser.add_argument("--white-noise-lpf-order", type=int, choices=(1, 2), default=DEFAULT_WHITE_NOISE_LPF_ORDER, help="Number of cascaded first-order chassis low-pass stages.")
    parser.add_argument("--post-disturbance-hold-steps", type=int, default=DEFAULT_POST_DISTURBANCE_HOLD_STEPS, help="Step 9 SMC control steps to hold the same object target after mount disturbance.")

    parser.add_argument("--ntsmc-beta", type=_float_list, default=DEFAULT_NTSMC_BETA, help="Scalar or 6-D beta in s=e+beta*q/p*sig(e_dot)^(p/q).")
    parser.add_argument("--ntsmc-p", type=int, default=DEFAULT_NTSMC_P, help="Positive odd numerator p with 1<p/q<2.")
    parser.add_argument("--ntsmc-q", type=int, default=DEFAULT_NTSMC_Q, help="Positive odd denominator q with 1<p/q<2.")
    parser.add_argument("--ntsmc-kv", type=_float_list, default=DEFAULT_NTSMC_KV, help="Scalar or 6-D low-force linear reaching gain Kv0.")
    parser.add_argument("--ntsmc-kv-delta", type=_float_list, default=DEFAULT_NTSMC_KV_DELTA, help="Scalar or 6-D high-force damping gain increment Delta Kv.")
    parser.add_argument("--ntsmc-ks", type=_float_list, default=DEFAULT_NTSMC_KS, help="Scalar or 6-D low-force terminal reaching gain Ks0.")
    parser.add_argument("--ntsmc-ks-min", type=_float_list, default=DEFAULT_NTSMC_KS_MIN, help="Scalar or 6-D high-force terminal gain Ks,min.")
    parser.add_argument("--ntsmc-nonsingular-twist-boundary", type=_float_list, default=DEFAULT_NTSMC_NONSINGULAR_TWIST_BOUNDARY, help="Scalar or 6-D boundary layer for the sub-linear twist-error power.")
    parser.add_argument("--ntsmc-terminal-surface-boundary", type=_float_list, default=DEFAULT_NTSMC_TERMINAL_SURFACE_BOUNDARY, help="Scalar or 6-D boundary layer for the terminal sliding-surface power.")
    parser.add_argument("--ntsmc-internal-force-low", type=float, default=DEFAULT_NTSMC_INTERNAL_FORCE_LOW, help="Internal-wrench norm threshold F_L where gain scheduling starts.")
    parser.add_argument("--ntsmc-internal-force-high", type=float, default=DEFAULT_NTSMC_INTERNAL_FORCE_HIGH, help="Internal-wrench norm threshold F_H where gain scheduling saturates.")
    parser.add_argument("--ntsmc-gain-scheduling-enabled", type=_bool_arg, default=DEFAULT_NTSMC_GAIN_SCHEDULING_ENABLED, help="Enable internal-force scheduling of Kv/Ks; false keeps Kv0/Ks0 fixed.")
    parser.add_argument("--ntsmc-robust-gain", type=_float_list, default=DEFAULT_NTSMC_ROBUST_GAIN, help="Scalar or 6-D robust tanh gain.")
    parser.add_argument("--ntsmc-uncertainty-upper-bound", type=_float_list, default=DEFAULT_NTSMC_UNCERTAINTY_UPPER_BOUND, help="Scalar or 6-D uncertainty upper bound that the robust gain must cover.")
    parser.add_argument("--ntsmc-robust-slope", type=float, default=DEFAULT_NTSMC_ROBUST_SLOPE, help="Slope in tanh(slope*s) robust term.")
    parser.add_argument("--ntsmc-robust-boundary-soft-scale", type=float, default=DEFAULT_NTSMC_ROBUST_BOUNDARY_SOFT_SCALE, help="Softness alpha=1 boundary-layer enlargement factor for the robust tanh term.")
    parser.add_argument("--ntsmc-rbf-num-centers", type=int, default=DEFAULT_NTSMC_RBF_NUM_CENTERS, help="Number of Gaussian RBF centers.")
    parser.add_argument("--ntsmc-rbf-center-range", type=float, default=DEFAULT_NTSMC_RBF_CENTER_RANGE, help="Uniform random center range [-range, range].")
    parser.add_argument("--ntsmc-rbf-width", type=float, default=DEFAULT_NTSMC_RBF_WIDTH, help="Gaussian RBF width.")
    parser.add_argument("--ntsmc-rbf-input-scale", type=_float_list, default=DEFAULT_NTSMC_RBF_INPUT_SCALE, help="Scalar or 36-D RBF input normalization scale.")
    parser.add_argument("--ntsmc-rbf-adaptation-gain", type=_float_list, default=DEFAULT_NTSMC_RBF_ADAPTATION_GAIN, help="Scalar or 6-D normalized RBF adaptive update gain.")
    parser.add_argument("--ntsmc-rbf-bias-adaptation-gain", type=_float_list, default=DEFAULT_NTSMC_RBF_BIAS_ADAPTATION_GAIN, help="Scalar or 6-D constant-basis adaptation gain used during quasi-static tracking.")
    parser.add_argument("--ntsmc-rbf-adaptation-deadzone", type=_float_list, default=DEFAULT_NTSMC_RBF_ADAPTATION_DEADZONE, help="Scalar or 6-D sliding-surface dead-zone for RBF adaptation.")
    parser.add_argument("--ntsmc-rbf-bias-adaptation-activity-threshold", type=float, default=DEFAULT_NTSMC_RBF_BIAS_ADAPTATION_ACTIVITY_THRESHOLD, help="Per-channel normalized reference-motion threshold for RBF gravity adaptation.")
    parser.add_argument("--ntsmc-rbf-leak", type=float, default=DEFAULT_NTSMC_RBF_LEAK, help="RBF sigma-modification leak.")
    parser.add_argument("--ntsmc-rbf-weight-limit", type=float, default=DEFAULT_NTSMC_RBF_WEIGHT_LIMIT, help="Elementwise RBF weight projection limit.")
    parser.add_argument("--ntsmc-rbf-output-limit", type=_float_list, default=DEFAULT_NTSMC_RBF_OUTPUT_LIMIT, help="Scalar or 6-D RBF task-wrench output limit.")
    parser.add_argument("--ntsmc-rbf-enabled", type=_bool_arg, default=DEFAULT_NTSMC_RBF_ENABLED, help="Whether to update and use the adaptive RBF compensation.")
    parser.add_argument("--ntsmc-rbf-seed", type=int, default=DEFAULT_NTSMC_RBF_SEED, help="Seed for RBF centers; robot id is added to this.")
    parser.add_argument("--ntsmc-wrench-limit", type=_float_list, default=DEFAULT_NTSMC_WRENCH_LIMIT, help="Scalar or 6-D task-wrench command limit.")
    parser.add_argument("--ntsmc-wrench-soft-scale", type=_float_list, default=DEFAULT_NTSMC_WRENCH_SOFT_SCALE, help="Scalar or 6-D soft-mode task-wrench limit scale.")
    parser.add_argument("--ntsmc-task-term-limit", type=_float_list, default=DEFAULT_NTSMC_TASK_TERM_LIMIT, help="Scalar or 6-D task_term limit; inf disables this extra limit.")
    parser.add_argument("--ntsmc-task-term-soft-scale", type=_float_list, default=DEFAULT_NTSMC_TASK_TERM_SOFT_SCALE, help="Scalar or 6-D soft-mode task_term limit scale.")
    parser.add_argument("--ntsmc-control-mode", choices=("ntsmc_tracking", "frequency_shaped_impedance"), default=DEFAULT_NTSMC_CONTROL_MODE, help="Old hard NTSMC tracker or low-frequency NTSMC plus explicit high-frequency task-space impedance.")
    parser.add_argument("--ntsmc-tracking-filter-cutoff-hz", type=float, default=DEFAULT_NTSMC_TRACKING_FILTER_CUTOFF_HZ, help="Low-pass cutoff applied to errors before the NTSMC reaching law.")
    parser.add_argument("--ntsmc-reference-acc-filter-cutoff-hz", type=float, default=DEFAULT_NTSMC_REFERENCE_ACC_FILTER_CUTOFF_HZ, help="Low-pass cutoff applied to ddx_c feedforward in frequency-shaped mode.")
    parser.add_argument("--ntsmc-inner-impedance-stiffness", type=_float_list, default=DEFAULT_NTSMC_INNER_IMPEDANCE_STIFFNESS, help="Scalar or 6-D explicit task-space stiffness [N/m, Nm/rad].")
    parser.add_argument("--ntsmc-inner-impedance-damping", type=_float_list, default=DEFAULT_NTSMC_INNER_IMPEDANCE_DAMPING, help="Scalar or 6-D explicit task-space damping [Ns/m, Nms/rad].")
    parser.add_argument("--ntsmc-inner-impedance-soft-stiffness-scale", type=_float_list, default=DEFAULT_NTSMC_INNER_IMPEDANCE_SOFT_STIFFNESS_SCALE, help="Scalar or 6-D stiffness scale at softness alpha=1.")
    parser.add_argument("--ntsmc-inner-impedance-soft-damping-scale", type=_float_list, default=DEFAULT_NTSMC_INNER_IMPEDANCE_SOFT_DAMPING_SCALE, help="Scalar or 6-D damping scale at softness alpha=1.")
    parser.add_argument("--ntsmc-low-frequency-soft-scale", type=_float_list, default=DEFAULT_NTSMC_LOW_FREQUENCY_SOFT_SCALE, help="Scalar or 6-D NTSMC low-frequency correction scale at softness alpha=1.")
    parser.add_argument("--ntsmc-rbf-high-frequency-cutoff-hz", type=float, default=DEFAULT_NTSMC_RBF_HIGH_FREQUENCY_CUTOFF_HZ, help="Cutoff used to detect high-frequency internal wrench for RBF update gating.")
    parser.add_argument("--ntsmc-rbf-high-frequency-wrench-threshold", type=_float_list, default=DEFAULT_NTSMC_RBF_HIGH_FREQUENCY_WRENCH_THRESHOLD, help="Scalar or 6-D high-frequency wrench threshold that freezes dynamic RBF updates per axis.")
    parser.add_argument("--ntsmc-high-frequency-wrench-feedback-scale", type=_float_list, default=DEFAULT_NTSMC_HIGH_FREQUENCY_WRENCH_FEEDBACK_SCALE, help="Scalar or 6-D nonnegative gain for subtracting the high-frequency internal-wrench residual.")
    parser.add_argument("--ntsmc-high-frequency-wrench-feedback-sign", type=float, choices=(-1.0, 1.0), default=DEFAULT_NTSMC_HIGH_FREQUENCY_WRENCH_FEEDBACK_SIGN, help="Sign of the high-frequency internal-wrench feedback term: -1 is the original direction, +1 is the sign ablation direction.")
    parser.add_argument("--ntsmc-torque-limit", type=_float_list, default=DEFAULT_NTSMC_TORQUE_LIMIT, help="Scalar or 6-D joint torque limit.")
    parser.add_argument("--ntsmc-torque-limit-safety", type=float, default=DEFAULT_NTSMC_TORQUE_LIMIT_SAFETY, help="Scale task wrench before hard torque clipping when mapped torque exceeds this fraction of the limit.")
    parser.add_argument("--ntsmc-use-bias-compensation", type=_bool_arg, default=DEFAULT_NTSMC_USE_BIAS_COMPENSATION, help="Whether NTSMC+RBF adds qfrc_bias.")
    parser.add_argument("--ntsmc-internal-wrench-feedforward-scale", type=_float_list, default=DEFAULT_NTSMC_INTERNAL_WRENCH_FEEDFORWARD_SCALE, help="Scalar or 6-D scale for adding internal-wrench feedforward to the NTSMC task command.")
    parser.add_argument("--ntsmc-use-dr0", type=_bool_arg, default=DEFAULT_NTSMC_USE_DR0, help="Use world-frame Dr0=Jr^{+T}MrJr^+ mapping instead of the original J^T mapping.")
    parser.add_argument("--ntsmc-dr0-rotational-inertia-floor", type=_float_list, default=DEFAULT_NTSMC_DR0_ROTATIONAL_INERTIA_FLOOR, help="Scalar or 3-D nonnegative inertia floor added to the rotational block of Dr0.")
    parser.add_argument("--ntsmc-joint-posture-stiffness", type=_float_list, default=DEFAULT_NTSMC_JOINT_POSTURE_STIFFNESS, help="Scalar or 6-D weak joint-posture regularization stiffness.")
    parser.add_argument("--ntsmc-joint-posture-damping", type=_float_list, default=DEFAULT_NTSMC_JOINT_POSTURE_DAMPING, help="Scalar or 6-D weak joint-posture regularization damping.")
    parser.add_argument("--ntsmc-joint-posture-torque-limit", type=_float_list, default=DEFAULT_NTSMC_JOINT_POSTURE_TORQUE_LIMIT, help="Scalar or 6-D joint-posture regularization torque limit.")

    parser.add_argument("--internal-force-impedance-mass", type=_float_list, default=DEFAULT_INTERNAL_FORCE_IMPEDANCE_MASS, help="Scalar, 6-D, or 12-D internal-force impedance virtual mass.")
    parser.add_argument("--internal-force-impedance-stiffness", type=_float_list, default=DEFAULT_INTERNAL_FORCE_IMPEDANCE_STIFFNESS, help="Scalar, 6-D, or 12-D internal-force impedance virtual stiffness.")
    parser.add_argument("--internal-force-impedance-damping", type=_float_list, default=DEFAULT_INTERNAL_FORCE_IMPEDANCE_DAMPING, help="Scalar, 6-D, or 12-D internal-force impedance virtual damping; omit for critical damping.")
    parser.add_argument("--internal-force-impedance-soft-stiffness-scale", type=_float_list, default=DEFAULT_INTERNAL_FORCE_IMPEDANCE_SOFT_STIFFNESS_SCALE, help="Scalar, 6-D, or 12-D soft-mode stiffness scale.")
    parser.add_argument("--internal-force-impedance-soft-damping-scale", type=_float_list, default=DEFAULT_INTERNAL_FORCE_IMPEDANCE_SOFT_DAMPING_SCALE, help="Scalar, 6-D, or 12-D soft-mode damping scale.")
    parser.add_argument("--desired-internal-wrench", type=_float_list, default=DEFAULT_DESIRED_INTERNAL_WRENCH, help="Scalar, 6-D, or 12-D desired internal wrench [Fx,Fy,Fz,Mx,My,Mz].")
    parser.add_argument("--internal-wrench-lpf-cutoff-hz", type=float, default=DEFAULT_INTERNAL_WRENCH_LPF_CUTOFF_HZ, help="Low-pass cutoff for internal wrench before x_c impedance; <=0 disables filtering.")
    parser.add_argument("--internal-wrench-lpf-order", type=int, choices=(1, 2), default=DEFAULT_INTERNAL_WRENCH_LPF_ORDER, help="One or two cascaded low-pass stages before x_c impedance.")
    parser.add_argument("--load-distribution-alpha-f", type=float, default=DEFAULT_LOAD_DISTRIBUTION_ALPHA_F, help="QP load distribution force weight coefficient alpha_f.")
    parser.add_argument("--load-distribution-alpha-tau", type=float, default=DEFAULT_LOAD_DISTRIBUTION_ALPHA_TAU, help="QP load distribution torque weight coefficient alpha_tau.")
    parser.add_argument("--f-ee-safe-limits", type=_float_list, default=DEFAULT_F_EE_SAFE_LIMITS, help="Scalar, 6-D, or 12-D safe EEF wrench limits for QP load distribution.")
    parser.add_argument("--internal-force-acceleration-limit", type=_float_list, default=DEFAULT_INTERNAL_FORCE_ACCELERATION_LIMIT, help="Scalar, 6-D, or 12-D x_c acceleration limit; omit for no limit.")
    parser.add_argument("--internal-force-velocity-limit", type=_float_list, default=DEFAULT_INTERNAL_FORCE_VELOCITY_LIMIT, help="Scalar, 6-D, or 12-D x_c velocity limit; omit for no limit.")
    parser.add_argument("--internal-force-pose-error-limit", type=_float_list, default=DEFAULT_INTERNAL_FORCE_POSE_ERROR_LIMIT, help="Scalar, 6-D, or 12-D limit on x_d - x_c impedance-reference drift; omit for no limit.")
    parser.add_argument("--internal-force-coupling-gain", type=_float_list, default=DEFAULT_INTERNAL_FORCE_COUPLING_GAIN, help="Scalar or 2-D coupling gain for the paper s_i integral term.")
    parser.add_argument("--internal-force-mpc-horizon", type=int, default=DEFAULT_INTERNAL_FORCE_MPC_HORIZON, help="MPC prediction horizon N.")
    parser.add_argument("--internal-force-mpc-update-period", type=int, default=DEFAULT_INTERNAL_FORCE_MPC_UPDATE_PERIOD, help="Run MPC every N control steps; NTSMC remains high rate.")
    parser.add_argument("--internal-force-mpc-relative-stiffness", type=_float_list, default=DEFAULT_INTERNAL_FORCE_MPC_RELATIVE_STIFFNESS, help="Identified closed-chain relative stiffness [N/m,N/m,N/m,Nm/rad...]; zero disables the un辨识 model term.")
    parser.add_argument("--internal-force-mpc-relative-damping", type=_float_list, default=DEFAULT_INTERNAL_FORCE_MPC_RELATIVE_DAMPING, help="Identified closed-chain relative damping [Ns/m,Ns/m,Ns/m,Nms/rad...]; zero disables the un辨识 model term.")
    parser.add_argument("--internal-force-mpc-max-neighbor-age", type=float, default=DEFAULT_INTERNAL_FORCE_MPC_MAX_NEIGHBOR_AGE, help="Maximum neighbor plan age in seconds before local-only fallback.")
    parser.add_argument("--internal-force-mpc-omega-min", type=_float_list, default=DEFAULT_INTERNAL_FORCE_MPC_OMEGA_MIN, help="Scalar or 6-D lower bound for MPC omega_I [rad/s].")
    parser.add_argument("--internal-force-mpc-omega-max", type=_float_list, default=DEFAULT_INTERNAL_FORCE_MPC_OMEGA_MAX, help="Scalar or 6-D upper bound for MPC omega_I [rad/s].")
    parser.add_argument("--internal-force-mpc-zeta-min", type=_float_list, default=DEFAULT_INTERNAL_FORCE_MPC_ZETA_MIN, help="Scalar or 6-D lower bound for MPC zeta_I.")
    parser.add_argument("--internal-force-mpc-zeta-max", type=_float_list, default=DEFAULT_INTERNAL_FORCE_MPC_ZETA_MAX, help="Scalar or 6-D upper bound for MPC zeta_I.")
    parser.add_argument("--internal-force-mpc-delta-omega-max", type=_float_list, default=DEFAULT_INTERNAL_FORCE_MPC_DELTA_OMEGA_MAX, help="Scalar or 6-D maximum omega_I change per move [rad/s].")
    parser.add_argument("--internal-force-mpc-delta-zeta-max", type=_float_list, default=DEFAULT_INTERNAL_FORCE_MPC_DELTA_ZETA_MAX, help="Scalar or 6-D maximum zeta_I change per move.")

    parser.add_argument("--adaptive-softness-internal-wrench-scale", type=_float_list, default=DEFAULT_ADAPTIVE_SOFTNESS_INTERNAL_WRENCH_SCALE, help="Scalar, 6-D, or 12-D force/torque normalization scale for softness risk.")
    parser.add_argument("--adaptive-softness-object-pose-scale", type=_float_list, default=DEFAULT_ADAPTIVE_SOFTNESS_OBJECT_POSE_SCALE, help="Scalar or 6-D object pose normalization scale for softness risk.")
    parser.add_argument("--adaptive-softness-alpha-nominal", type=float, default=DEFAULT_ADAPTIVE_SOFTNESS_ALPHA_NOMINAL, help="Nominal softness alpha when force and object pose risks are low.")
    parser.add_argument("--adaptive-softness-force-rise-start", type=float, default=DEFAULT_ADAPTIVE_SOFTNESS_FORCE_RISE_START, help="Normalized force risk where softness starts increasing.")
    parser.add_argument("--adaptive-softness-force-rise-full", type=float, default=DEFAULT_ADAPTIVE_SOFTNESS_FORCE_RISE_FULL, help="Normalized force risk where force softness reaches one.")
    parser.add_argument("--adaptive-softness-force-recovery-threshold", type=float, default=DEFAULT_ADAPTIVE_SOFTNESS_FORCE_RECOVERY_THRESHOLD, help="Force risk below which hardness recovery dwell time accumulates.")
    parser.add_argument("--adaptive-softness-pose-rise-start", type=float, default=DEFAULT_ADAPTIVE_SOFTNESS_POSE_RISE_START, help="Normalized object pose risk where pose-based softness starts decreasing.")
    parser.add_argument("--adaptive-softness-pose-rise-full", type=float, default=DEFAULT_ADAPTIVE_SOFTNESS_POSE_RISE_FULL, help="Normalized object pose risk where pose-based nominal softness reaches zero.")
    parser.add_argument("--adaptive-softness-tau-soft", type=float, default=DEFAULT_ADAPTIVE_SOFTNESS_TAU_SOFT, help="Softness state time constant when alpha rises.")
    parser.add_argument("--adaptive-softness-tau-hard", type=float, default=DEFAULT_ADAPTIVE_SOFTNESS_TAU_HARD, help="Softness state time constant when alpha falls.")
    parser.add_argument("--adaptive-softness-force-low-dwell", type=float, default=DEFAULT_ADAPTIVE_SOFTNESS_FORCE_LOW_DWELL, help="Required low-force dwell before alpha is allowed to fall.")
    parser.add_argument("--adaptive-softness-force-envelope-tau", type=float, default=DEFAULT_ADAPTIVE_SOFTNESS_FORCE_ENVELOPE_TAU, help="Fast force-risk envelope time constant.")
    parser.add_argument("--adaptive-softness-initial-alpha", type=float, default=DEFAULT_ADAPTIVE_SOFTNESS_INITIAL_ALPHA, help="Initial alpha; omit to use alpha_nominal.")

    parser.add_argument("--xir-observer-enabled", type=_bool_arg, default=DEFAULT_XIR_OBSERVER_ENABLED, help="Whether to maintain the paper-style x_i,r observer estimate.")
    parser.add_argument("--xir-observer-gain-mode", type=str, choices=("constant", "adaptive"), default=DEFAULT_XIR_OBSERVER_GAIN_MODE, help="x_i,r observer gain mode: constant uses --xir-observer-k-sign; adaptive maintains k3_ir and generates k1_ir.")
    parser.add_argument("--xir-observer-k-sign", type=_float_list, default=DEFAULT_XIR_OBSERVER_K_SIGN, help="Scalar, 6-D, or 12-D sign-term gain for x_i,r observer.")
    parser.add_argument("--xir-observer-k-linear", type=_float_list, default=DEFAULT_XIR_OBSERVER_K_LINEAR, help="Scalar, 6-D, or 12-D linear gain for x_i,r observer.")
    parser.add_argument("--xir-observer-k3-initial", type=_float_list, default=DEFAULT_XIR_OBSERVER_K3_INITIAL, help="Scalar, 2-D, 6-D, or 12-D initial k3_ir for adaptive x_i,r observer.")
    parser.add_argument("--xir-observer-k3-adaptation-gain", type=_float_list, default=DEFAULT_XIR_OBSERVER_K3_ADAPTATION_GAIN, help="Scalar, 6-D, or 12-D Gamma_ir diagonal for k3_ir adaptation.")
    parser.add_argument("--xir-observer-k3-min", type=float, default=DEFAULT_XIR_OBSERVER_K3_MIN, help="Projection lower bound for adaptive k3_ir.")
    parser.add_argument("--xir-observer-k3-max", type=float, default=DEFAULT_XIR_OBSERVER_K3_MAX, help="Projection upper bound for adaptive k3_ir.")
    parser.add_argument("--xir-observer-initial-error", type=_float_list, default=DEFAULT_XIR_OBSERVER_INITIAL_ERROR, help="Scalar, 6-D, or 12-D initial estimate error [dx,dy,dz,rx,ry,rz].")

    parser.add_argument("--xd-observer-enabled", type=_bool_arg, default=DEFAULT_XD_OBSERVER_ENABLED, help="Whether to maintain the paper-style third-order x_i,d observer.")
    parser.add_argument("--xd-observer-gain-mode", type=str, choices=("constant", "adaptive"), default=DEFAULT_XD_OBSERVER_GAIN_MODE, help="x_i,d observer gain mode: constant uses fixed KX/KV/KA; adaptive maintains KX/KV/KA states.")
    parser.add_argument("--xd-observer-kx-gain", type=_float_list, default=DEFAULT_XD_OBSERVER_KX_GAIN, help="Scalar, 6-D, or 12-D gain for KX*sig^alpha(e_x).")
    parser.add_argument("--xd-observer-kv-gain", type=_float_list, default=DEFAULT_XD_OBSERVER_KV_GAIN, help="Scalar, 6-D, or 12-D gain for KV*sig^beta(e_v).")
    parser.add_argument("--xd-observer-ka-gain", type=_float_list, default=DEFAULT_XD_OBSERVER_KA_GAIN, help="Scalar, 6-D, or 12-D gain for KA*(sign(e_a)+sig^gamma(e_a)).")
    parser.add_argument("--xd-observer-kx-adaptation-gain", type=_float_list, default=DEFAULT_XD_OBSERVER_KX_ADAPTATION_GAIN, help="Scalar, 6-D, or 12-D Gamma1 diagonal for KX adaptation.")
    parser.add_argument("--xd-observer-kv-adaptation-gain", type=_float_list, default=DEFAULT_XD_OBSERVER_KV_ADAPTATION_GAIN, help="Scalar, 6-D, or 12-D Gamma2 diagonal for KV adaptation.")
    parser.add_argument("--xd-observer-ka-adaptation-gain", type=_float_list, default=DEFAULT_XD_OBSERVER_KA_ADAPTATION_GAIN, help="Scalar, 6-D, or 12-D Gamma3 diagonal for KA adaptation.")
    parser.add_argument("--xd-observer-gain-min", type=float, default=DEFAULT_XD_OBSERVER_GAIN_MIN, help="Projection lower bound for adaptive KX/KV/KA.")
    parser.add_argument("--xd-observer-gain-max", type=float, default=DEFAULT_XD_OBSERVER_GAIN_MAX, help="Projection upper bound for adaptive KX/KV/KA.")
    parser.add_argument("--xd-observer-alpha", type=_float_list, default=DEFAULT_XD_OBSERVER_ALPHA, help="Scalar, 6-D, or 12-D alpha exponent for sig^alpha(e_x).")
    parser.add_argument("--xd-observer-beta", type=_float_list, default=DEFAULT_XD_OBSERVER_BETA, help="Scalar, 6-D, or 12-D beta exponent for sig^beta(e_v).")
    parser.add_argument("--xd-observer-gamma", type=_float_list, default=DEFAULT_XD_OBSERVER_GAMMA, help="Scalar, 6-D, or 12-D gamma exponent for sig^gamma(e_a).")
    parser.add_argument("--xd-observer-initial-pose-error", type=_float_list, default=DEFAULT_XD_OBSERVER_INITIAL_POSE_ERROR, help="Scalar, 6-D, or 12-D initial x_d estimate error.")
    parser.add_argument("--xd-observer-initial-twist-error", type=_float_list, default=DEFAULT_XD_OBSERVER_INITIAL_TWIST_ERROR, help="Scalar, 6-D, or 12-D initial dx_d estimate error.")
    parser.add_argument("--xd-observer-initial-acc-error", type=_float_list, default=DEFAULT_XD_OBSERVER_INITIAL_ACC_ERROR, help="Scalar, 6-D, or 12-D initial ddx_d estimate error.")

    parser.add_argument("--qs-object-parameter-estimation-enabled", type=_bool_arg, default=DEFAULT_QS_OBJECT_PARAMETER_ESTIMATION_ENABLED, help="Whether to maintain quasi-static mass and COM estimates.")
    parser.add_argument("--qs-wrench-lpf-alpha", type=float, default=DEFAULT_QS_WRENCH_LPF_ALPHA, help="LPF alpha for summed object-reference wrench.")
    parser.add_argument("--qs-motion-lpf-alpha", type=float, default=DEFAULT_QS_MOTION_LPF_ALPHA, help="LPF alpha for object twist used by quasi-static motion gates.")
    parser.add_argument("--qs-force-only-com-estimation", type=_bool_arg, default=DEFAULT_QS_FORCE_ONLY_COM_ESTIMATION, help="Ignore measured endpoint torques when estimating object COM; retain force moment arms.")
    parser.add_argument("--qs-vel-thresh", type=float, default=DEFAULT_QS_VEL_THRESH, help="Quasi-static velocity norm threshold in m/s.")
    parser.add_argument("--qs-acc-thresh", type=float, default=DEFAULT_QS_ACC_THRESH, help="Quasi-static linear acceleration norm threshold in m/s^2.")
    parser.add_argument("--qs-omega-thresh", type=float, default=DEFAULT_QS_OMEGA_THRESH, help="Quasi-static angular velocity norm threshold in rad/s.")
    parser.add_argument("--qs-wrench-rate-thresh", type=float, default=DEFAULT_QS_WRENCH_RATE_THRESH, help="Quasi-static LPF wrench step-change norm threshold.")
    parser.add_argument("--qs-estimation-window-size", type=int, default=DEFAULT_QS_ESTIMATION_WINDOW_SIZE, help="Number of quasi-static samples before median update.")
    parser.add_argument("--qs-clear-window-on-nonstatic", type=_bool_arg, default=DEFAULT_QS_CLEAR_WINDOW_ON_NONSTATIC, help="Clear the quasi-static sample window whenever a non-quasi-static step is detected.")
    parser.add_argument("--qs-freeze-after-first-update", type=_bool_arg, default=DEFAULT_QS_FREEZE_AFTER_FIRST_UPDATE, help="Freeze mass and COM after the first full quasi-static estimation window.")
    parser.add_argument("--mass-min", type=float, default=DEFAULT_MASS_MIN, help="Lower bound for quasi-static mass estimate.")
    parser.add_argument("--mass-max", type=float, default=DEFAULT_MASS_MAX, help="Upper bound for quasi-static mass estimate.")
    parser.add_argument("--default-com-z-from-ref", type=float, default=DEFAULT_DEFAULT_COM_Z_FROM_REF, help="Default/held z component of COM offset from object reference.")
    parser.add_argument("--com-min", type=_float_list, default=DEFAULT_COM_MIN, help="3-D lower bound for COM offset estimate.")
    parser.add_argument("--com-max", type=_float_list, default=DEFAULT_COM_MAX, help="3-D upper bound for COM offset estimate.")
    parser.add_argument("--object-mass-est-initial", type=float, default=DEFAULT_OBJECT_MASS_EST_INITIAL, help="Initial mass estimate; omit to use MuJoCo true mass.")
    parser.add_argument("--object-com-from-ref-world-est-initial", type=_float_list, default=DEFAULT_OBJECT_COM_FROM_REF_WORLD_EST_INITIAL, help="Initial 3-D COM offset estimate; omit to use MuJoCo true COM offset.")

    parser.add_argument("--wrench-plot-path", type=str, default=DEFAULT_WRENCH_PLOT_PATH, help="Path to save the dual EEF world-frame wrench plot.")
    parser.add_argument("--internal-wrench-plot-path", type=str, default=DEFAULT_INTERNAL_WRENCH_PLOT_PATH, help="Path to save the load-distribution residual internal wrench plot.")
    parser.add_argument("--internal-wrench-world-plot-path", type=str, default=DEFAULT_INTERNAL_WRENCH_WORLD_PLOT_PATH, help="Path to save the load-distribution residual internal wrench plot in world frame.")
    parser.add_argument("--load-distribution-plot-path", type=str, default=DEFAULT_LOAD_DISTRIBUTION_PLOT_PATH, help="Path to save the allocated expected EEF wrench F_E_ee_world plot.")
    parser.add_argument("--qs-object-parameter-plot-path", type=str, default=DEFAULT_QS_OBJECT_PARAMETER_PLOT_PATH, help="Path to save the quasi-static mass and COM estimate plot.")
    parser.add_argument("--xir-estimation-plot-path", type=str, default=DEFAULT_XIR_ESTIMATION_PLOT_PATH, help="Path to save the x_i,r estimation error plot.")
    parser.add_argument("--xd-estimation-plot-path", type=str, default=DEFAULT_XD_ESTIMATION_PLOT_PATH, help="Path to save the x_i,d third-order estimation error plot.")
    parser.add_argument("--mount-disturbance-plot-path", type=str, default=DEFAULT_MOUNT_DISTURBANCE_PLOT_PATH, help="Path to save the step-8 mount position disturbance plot.")
    parser.add_argument("--object-tracking-plot-path", type=str, default=DEFAULT_OBJECT_TRACKING_PLOT_PATH, help="Path to save object actual/desired position and error plot.")
    parser.add_argument("--eef-object-tracking-plot-path", type=str, default=DEFAULT_EEF_OBJECT_TRACKING_PLOT_PATH, help="Path to save dual EEF x/x_d/x_c tracking plot.")
    parser.add_argument("--show-wrench-plot", action="store_true", default=DEFAULT_SHOW_WRENCH_PLOT, help="Show the wrench plot window after simulation.")
    parser.add_argument("--metrics-path", type=str, default=DEFAULT_METRICS_PATH, help="Path for per-phase control metrics and weld-alignment diagnostics in JSON format. Empty string disables saving.")

    parser.add_argument("--kp", type=_float_list, default=DEFAULT_KP, help="Scalar or comma-separated 20-D PD kp.")
    parser.add_argument("--damping-ratio", type=_float_list, default=DEFAULT_DAMPING_RATIO, help="Scalar or comma-separated 20-D damping ratio.")
    parser.add_argument("--gripper-kp", type=float, default=DEFAULT_GRIPPER_KP, help="Override active gripper joint kp only.")
    parser.add_argument("--gripper-damping-ratio", type=float, default=DEFAULT_GRIPPER_DAMPING_RATIO, help="Override active gripper damping ratio only.")
    parser.add_argument("--ki", type=_float_list, default=DEFAULT_KI, help="Scalar or comma-separated 20-D integral gain.")
    parser.add_argument("--effort-limits", type=_float_list, default=DEFAULT_EFFORT_LIMITS, help="Scalar or comma-separated 20-D torque limits.")
    parser.add_argument("--object-qpos", type=_float_list, default=DEFAULT_OBJECT_QPOS, help="Comma-separated initial object qpos: x,y,z,qw,qx,qy,qz.")

    args = parser.parse_args()
    if args.dt <= 0.0:
        parser.error("--dt must be > 0")
    if args.physics_timestep is not None and args.physics_timestep <= 0.0:
        parser.error("--physics-timestep must be > 0")
    if args.render_period < 0.0:
        parser.error("--render-period must be >= 0")
    if args.print_interval < 1:
        parser.error("--print-interval must be >= 1")
    if args.verbose_steps < 0:
        parser.error("--verbose-steps must be >= 0")
    for name in ("hold_steps", "align_steps", "close_steps", "pre_weld_realign_steps", "weld_hold_steps", "grasp_weld_ramp_steps", "lift_steps", "final_hold_steps", "disturbance_steps", "post_disturbance_hold_steps"):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be >= 0")
    if not -0.91 <= args.gripper_close_qpos <= 0.0:
        parser.error("--gripper-close-qpos must be in XML joint range [-0.91, 0]")
    if args.grasp_weld_solref is not None:
        solref = np.asarray(args.grasp_weld_solref, dtype=np.float64).reshape(-1)
        if solref.size != 2 or not np.all(np.isfinite(solref)):
            parser.error("--grasp-weld-solref must have 2 finite values")
        if solref[0] <= 0.0 or solref[1] <= 0.0:
            parser.error("--grasp-weld-solref positive-format values must be > 0")
    if args.grasp_weld_solimp is not None:
        solimp = np.asarray(args.grasp_weld_solimp, dtype=np.float64).reshape(-1)
        if solimp.size not in (3, 5) or not np.all(np.isfinite(solimp)):
            parser.error("--grasp-weld-solimp must have 3 or 5 finite values")
        if np.any(solimp[:2] < 0.0) or np.any(solimp[:2] > 1.0) or solimp[2] <= 0.0:
            parser.error("--grasp-weld-solimp requires 0<=d0,dwidth<=1 and width>0")
        if solimp.size == 5 and (not 0.0 <= solimp[3] <= 1.0 or solimp[4] < 1.0):
            parser.error("--grasp-weld-solimp 5-D form requires 0<=midpoint<=1 and power>=1")
    if args.grasp_weld_ramp_initial_solref is not None:
        solref = np.asarray(args.grasp_weld_ramp_initial_solref, dtype=np.float64).reshape(-1)
        if solref.size != 2 or not np.all(np.isfinite(solref)):
            parser.error("--grasp-weld-ramp-initial-solref must have 2 finite values")
        if solref[0] <= 0.0 or solref[1] <= 0.0:
            parser.error("--grasp-weld-ramp-initial-solref positive-format values must be > 0")
    if args.grasp_weld_ramp_initial_solimp is not None:
        solimp = np.asarray(args.grasp_weld_ramp_initial_solimp, dtype=np.float64).reshape(-1)
        if solimp.size not in (3, 5) or not np.all(np.isfinite(solimp)):
            parser.error("--grasp-weld-ramp-initial-solimp must have 3 or 5 finite values")
        if np.any(solimp[:2] < 0.0) or np.any(solimp[:2] > 1.0) or solimp[2] <= 0.0:
            parser.error("--grasp-weld-ramp-initial-solimp requires 0<=d0,dwidth<=1 and width>0")
        if solimp.size == 5 and (not 0.0 <= solimp[3] <= 1.0 or solimp[4] < 1.0):
            parser.error("--grasp-weld-ramp-initial-solimp 5-D form requires 0<=midpoint<=1 and power>=1")
    if args.lift_height < 0.0:
        parser.error("--lift-height must be >= 0")
    if args.step7_circle_radius < 0.0:
        parser.error("--step7-circle-radius must be >= 0")
    if args.step7_circle_period <= 0.0:
        parser.error("--step7-circle-period must be > 0")
    if args.step7_steps is None:
        args.step7_steps = int(round(args.step7_circle_period / args.dt)) + 1
    elif args.step7_steps < 0:
        parser.error("--step7-steps must be >= 0")
    effective_close_steps = args.close_steps if args.enable_step3_gripper_close else 0
    if args.hold_steps + args.align_steps + effective_close_steps + args.pre_weld_realign_steps + args.weld_hold_steps + args.grasp_weld_ramp_steps + args.lift_steps + args.final_hold_steps + args.step7_steps + args.disturbance_steps + args.post_disturbance_hold_steps < 1:
        parser.error("at least one phase must have positive steps")
    if args.sine_disturbance_frequency < 0.0:
        parser.error("--sine-disturbance-frequency must be >= 0")
    if args.max_arm_joint_speed <= 0.0:
        parser.error("--max-arm-joint-speed must be > 0")
    if args.ik_replan_interval < 1:
        parser.error("--ik-replan-interval must be >= 1")
    if args.grasp_weld_identification_torque_scale <= 0.0 or args.grasp_weld_control_torque_scale <= 0.0:
        parser.error("grasp weld torque scales must be > 0")
    if args.grasp_weld_control_torque_ramp_steps < 0:
        parser.error("--grasp-weld-control-torque-ramp-steps must be >= 0")
    if args.object_qpos is not None and len(args.object_qpos) != 7:
        parser.error("--object-qpos must have 7 values")
    for arg_name in (
        "ntsmc_beta",
        "ntsmc_kv",
        "ntsmc_kv_delta",
        "ntsmc_ks",
        "ntsmc_ks_min",
        "ntsmc_nonsingular_twist_boundary",
        "ntsmc_terminal_surface_boundary",
        "ntsmc_robust_gain",
        "ntsmc_uncertainty_upper_bound",
        "ntsmc_rbf_output_limit",
        "ntsmc_wrench_limit",
        "ntsmc_wrench_soft_scale",
        "ntsmc_task_term_limit",
        "ntsmc_task_term_soft_scale",
        "ntsmc_inner_impedance_stiffness",
        "ntsmc_inner_impedance_damping",
        "ntsmc_inner_impedance_soft_stiffness_scale",
        "ntsmc_inner_impedance_soft_damping_scale",
        "ntsmc_low_frequency_soft_scale",
        "ntsmc_rbf_high_frequency_wrench_threshold",
        "ntsmc_high_frequency_wrench_feedback_scale",
        "ntsmc_torque_limit",
        "ntsmc_internal_wrench_feedforward_scale",
        "ntsmc_joint_posture_stiffness",
        "ntsmc_joint_posture_damping",
        "ntsmc_joint_posture_torque_limit",
    ):
        values = np.asarray(getattr(args, arg_name), dtype=np.float64).reshape(-1)
        if values.size not in (1, 6):
            parser.error(f"--{arg_name.replace('_', '-')} must have 1 or 6 values")
        if np.any(np.isnan(values)):
            parser.error(f"--{arg_name.replace('_', '-')} must not contain NaN")
    if args.ntsmc_p <= 0 or args.ntsmc_q <= 0 or args.ntsmc_p % 2 == 0 or args.ntsmc_q % 2 == 0:
        parser.error("--ntsmc-p and --ntsmc-q must be positive odd integers")
    if not 1.0 < float(args.ntsmc_p) / float(args.ntsmc_q) < 2.0:
        parser.error("--ntsmc-p/--ntsmc-q must satisfy 1 < p/q < 2")
    if np.any(np.asarray(args.ntsmc_beta, dtype=np.float64).reshape(-1) <= 0.0):
        parser.error("--ntsmc-beta must be > 0")
    ntsmc_kv = np.asarray(args.ntsmc_kv, dtype=np.float64).reshape(-1)
    ntsmc_kv_delta = np.asarray(args.ntsmc_kv_delta, dtype=np.float64).reshape(-1)
    ntsmc_ks = np.asarray(args.ntsmc_ks, dtype=np.float64).reshape(-1)
    ntsmc_ks_min = np.asarray(args.ntsmc_ks_min, dtype=np.float64).reshape(-1)
    if np.any(ntsmc_kv <= 0.0) or np.any(ntsmc_kv_delta < 0.0):
        parser.error("--ntsmc-kv must be > 0 and --ntsmc-kv-delta must be >= 0")
    if np.any(ntsmc_ks <= 0.0) or np.any(ntsmc_ks_min <= 0.0):
        parser.error("--ntsmc-ks and --ntsmc-ks-min must be > 0")
    ntsmc_ks, ntsmc_ks_min = np.broadcast_arrays(ntsmc_ks, ntsmc_ks_min)
    if np.any(ntsmc_ks_min > ntsmc_ks):
        parser.error("--ntsmc-ks-min must not exceed --ntsmc-ks")
    for name in ("ntsmc_nonsingular_twist_boundary", "ntsmc_terminal_surface_boundary"):
        if np.any(~np.isfinite(getattr(args, name))) or np.any(np.asarray(getattr(args, name)) < 0.0):
            parser.error(f"--{name.replace('_', '-')} must be finite and >= 0")
    if not np.isfinite(args.ntsmc_internal_force_low) or args.ntsmc_internal_force_low < 0.0:
        parser.error("--ntsmc-internal-force-low must be >= 0")
    if not np.isfinite(args.ntsmc_internal_force_high) or args.ntsmc_internal_force_high <= args.ntsmc_internal_force_low:
        parser.error("--ntsmc-internal-force-high must be greater than --ntsmc-internal-force-low")
    robust_gain = np.asarray(args.ntsmc_robust_gain, dtype=np.float64).reshape(-1)
    uncertainty_bound = np.asarray(args.ntsmc_uncertainty_upper_bound, dtype=np.float64).reshape(-1)
    robust_gain, uncertainty_bound = np.broadcast_arrays(robust_gain, uncertainty_bound)
    if np.any(uncertainty_bound < 0.0) or np.any(robust_gain < uncertainty_bound):
        parser.error("--ntsmc-robust-gain must be >= --ntsmc-uncertainty-upper-bound >= 0")
    if not np.isfinite(args.ntsmc_robust_slope) or args.ntsmc_robust_slope <= 0.0:
        parser.error("--ntsmc-robust-slope must be finite and > 0")
    if not np.isfinite(args.ntsmc_robust_boundary_soft_scale) or args.ntsmc_robust_boundary_soft_scale < 1.0:
        parser.error("--ntsmc-robust-boundary-soft-scale must be finite and >= 1")
    if np.any(np.asarray(args.ntsmc_wrench_limit, dtype=np.float64) <= 0.0):
        parser.error("--ntsmc-wrench-limit must be > 0")
    if np.any(np.asarray(args.ntsmc_torque_limit, dtype=np.float64) <= 0.0):
        parser.error("--ntsmc-torque-limit must be > 0")
    if not np.isfinite(args.ntsmc_torque_limit_safety) or not 0.0 < args.ntsmc_torque_limit_safety <= 1.0:
        parser.error("--ntsmc-torque-limit-safety must satisfy 0 < value <= 1")
    if np.any(np.asarray(args.ntsmc_joint_posture_stiffness, dtype=np.float64) < 0.0):
        parser.error("--ntsmc-joint-posture-stiffness must be >= 0")
    if np.any(np.asarray(args.ntsmc_joint_posture_damping, dtype=np.float64) < 0.0):
        parser.error("--ntsmc-joint-posture-damping must be >= 0")
    if np.any(np.asarray(args.ntsmc_joint_posture_torque_limit, dtype=np.float64) <= 0.0):
        parser.error("--ntsmc-joint-posture-torque-limit must be > 0")
    for name in (
        "ntsmc_wrench_soft_scale",
        "ntsmc_task_term_soft_scale",
        "ntsmc_inner_impedance_stiffness",
        "ntsmc_inner_impedance_damping",
        "ntsmc_inner_impedance_soft_stiffness_scale",
        "ntsmc_inner_impedance_soft_damping_scale",
        "ntsmc_low_frequency_soft_scale",
        "internal_force_impedance_soft_stiffness_scale",
        "internal_force_impedance_soft_damping_scale",
    ):
        values = np.asarray(getattr(args, name), dtype=np.float64)
        if np.any(~np.isfinite(values)) or np.any(values <= 0.0):
            parser.error(f"--{name.replace('_', '-')} must be finite and > 0")
    for name in (
        "ntsmc_tracking_filter_cutoff_hz",
        "ntsmc_reference_acc_filter_cutoff_hz",
        "ntsmc_rbf_high_frequency_cutoff_hz",
    ):
        if not np.isfinite(getattr(args, name)) or getattr(args, name) <= 0.0:
            parser.error(f"--{name.replace('_', '-')} must be finite and > 0")
    rbf_hf_threshold = np.asarray(
        args.ntsmc_rbf_high_frequency_wrench_threshold,
        dtype=np.float64,
    )
    if np.any(np.isnan(rbf_hf_threshold)) or np.any(rbf_hf_threshold <= 0.0):
        parser.error("--ntsmc-rbf-high-frequency-wrench-threshold must be > 0 or inf")
    hf_feedback_scale = np.asarray(
        args.ntsmc_high_frequency_wrench_feedback_scale,
        dtype=np.float64,
    )
    if np.any(~np.isfinite(hf_feedback_scale)) or np.any(hf_feedback_scale < 0.0):
        parser.error("--ntsmc-high-frequency-wrench-feedback-scale must be finite and >= 0")
    if args.ntsmc_high_frequency_wrench_feedback_sign not in (-1.0, 1.0):
        parser.error("--ntsmc-high-frequency-wrench-feedback-sign must be -1 or +1")
    if args.ntsmc_control_mode == "frequency_shaped_impedance" and not args.ntsmc_use_dr0:
        parser.error("--ntsmc-control-mode=frequency_shaped_impedance requires --ntsmc-use-dr0=true")
    if np.any(np.asarray(args.ntsmc_task_term_limit, dtype=np.float64) <= 0.0):
        parser.error("--ntsmc-task-term-limit must be > 0 or inf")
    dr0_rot_floor = np.asarray(args.ntsmc_dr0_rotational_inertia_floor, dtype=np.float64).reshape(-1)
    if dr0_rot_floor.size not in (1, 3):
        parser.error("--ntsmc-dr0-rotational-inertia-floor must have 1 or 3 values")
    if np.any(~np.isfinite(dr0_rot_floor)) or np.any(dr0_rot_floor < 0.0):
        parser.error("--ntsmc-dr0-rotational-inertia-floor must be finite and >= 0")
    if args.ntsmc_rbf_num_centers <= 0:
        parser.error("--ntsmc-rbf-num-centers must be > 0")
    if args.ntsmc_rbf_width <= 0.0:
        parser.error("--ntsmc-rbf-width must be > 0")
    rbf_adaptation_gain = np.asarray(
        args.ntsmc_rbf_adaptation_gain,
        dtype=np.float64,
    ).reshape(-1)
    if rbf_adaptation_gain.size not in (1, 6):
        parser.error("--ntsmc-rbf-adaptation-gain must have 1 or 6 values")
    if np.any(~np.isfinite(rbf_adaptation_gain)) or np.any(rbf_adaptation_gain <= 0.0):
        parser.error("--ntsmc-rbf-adaptation-gain must be finite and > 0")
    rbf_bias_adaptation_gain = np.asarray(
        args.ntsmc_rbf_bias_adaptation_gain,
        dtype=np.float64,
    ).reshape(-1)
    if rbf_bias_adaptation_gain.size not in (1, 6):
        parser.error("--ntsmc-rbf-bias-adaptation-gain must have 1 or 6 values")
    if np.any(~np.isfinite(rbf_bias_adaptation_gain)) or np.any(rbf_bias_adaptation_gain <= 0.0):
        parser.error("--ntsmc-rbf-bias-adaptation-gain must be finite and > 0")
    rbf_adaptation_deadzone = np.asarray(
        args.ntsmc_rbf_adaptation_deadzone,
        dtype=np.float64,
    ).reshape(-1)
    if rbf_adaptation_deadzone.size not in (1, 6):
        parser.error("--ntsmc-rbf-adaptation-deadzone must have 1 or 6 values")
    if np.any(~np.isfinite(rbf_adaptation_deadzone)) or np.any(rbf_adaptation_deadzone < 0.0):
        parser.error("--ntsmc-rbf-adaptation-deadzone must be finite and >= 0")
    if (
        not np.isfinite(args.ntsmc_rbf_bias_adaptation_activity_threshold)
        or args.ntsmc_rbf_bias_adaptation_activity_threshold <= 0.0
    ):
        parser.error("--ntsmc-rbf-bias-adaptation-activity-threshold must be finite and > 0")
    if args.ntsmc_rbf_weight_limit <= 0.0:
        parser.error("--ntsmc-rbf-weight-limit must be > 0")
    rbf_input_scale_values = np.asarray(args.ntsmc_rbf_input_scale, dtype=np.float64).reshape(-1)
    if rbf_input_scale_values.size not in (1, 36):
        parser.error("--ntsmc-rbf-input-scale must have 1 or 36 values")
    if np.any(np.abs(rbf_input_scale_values) < 1e-12):
        parser.error("--ntsmc-rbf-input-scale must not contain zeros")
    for name in (
        "sine_disturbance_amplitude",
        "white_noise_disturbance_mean",
        "white_noise_disturbance_std",
    ):
        value = getattr(args, name)
        if value is not None and len(value) not in (1, 6, 12):
            parser.error(f"--{name.replace('_', '-')} must have 1, 6, or 12 values")
    if args.mount_position_limits is not None and len(args.mount_position_limits) not in (1, 6):
        parser.error("--mount-position-limits must have 1 or 6 values")
    if np.any(np.asarray(args.mount_position_limits, dtype=np.float64) < 0.0):
        parser.error("--mount-position-limits must be >= 0")
    if np.any(np.asarray(args.white_noise_disturbance_std, dtype=np.float64) < 0.0):
        parser.error("--white-noise-disturbance-std must be >= 0")
    if not np.isfinite(args.white_noise_lpf_cutoff_hz) or args.white_noise_lpf_cutoff_hz <= 0.0:
        parser.error("--white-noise-lpf-cutoff-hz must be finite and > 0")
    if args.white_noise_lpf_cutoff_hz > 0.5 / args.dt:
        parser.error("--white-noise-lpf-cutoff-hz must not exceed the control-rate Nyquist frequency")
    for name in (
        "internal_force_impedance_mass",
        "internal_force_impedance_stiffness",
        "internal_force_impedance_damping",
        "internal_force_impedance_soft_stiffness_scale",
        "internal_force_impedance_soft_damping_scale",
        "desired_internal_wrench",
        "f_ee_safe_limits",
        "internal_force_acceleration_limit",
        "internal_force_velocity_limit",
        "internal_force_pose_error_limit",
        "xir_observer_k_sign",
        "xir_observer_k_linear",
        "xir_observer_k3_adaptation_gain",
        "xir_observer_initial_error",
        "xd_observer_kx_gain",
        "xd_observer_kv_gain",
        "xd_observer_ka_gain",
        "xd_observer_kx_adaptation_gain",
        "xd_observer_kv_adaptation_gain",
        "xd_observer_ka_adaptation_gain",
        "xd_observer_alpha",
        "xd_observer_beta",
        "xd_observer_gamma",
        "xd_observer_initial_pose_error",
        "xd_observer_initial_twist_error",
        "xd_observer_initial_acc_error",
    ):
        value = getattr(args, name)
        if value is not None and len(value) not in (1, 6, 12):
            parser.error(f"--{name.replace('_', '-')} must have 1, 6, or 12 values")
    if args.xir_observer_k3_initial is not None and len(args.xir_observer_k3_initial) not in (1, 2, 6, 12):
        parser.error("--xir-observer-k3-initial must have 1, 2, 6, or 12 values")
    if args.xir_observer_k3_min < 0.0:
        parser.error("--xir-observer-k3-min must be >= 0")
    if args.xir_observer_k3_max < args.xir_observer_k3_min:
        parser.error("--xir-observer-k3-max must be >= --xir-observer-k3-min")
    if args.xd_observer_gain_min < 0.0:
        parser.error("--xd-observer-gain-min must be >= 0")
    if args.xd_observer_gain_max < args.xd_observer_gain_min:
        parser.error("--xd-observer-gain-max must be >= --xd-observer-gain-min")
    if args.internal_force_coupling_gain is not None and len(args.internal_force_coupling_gain) not in (1, 2):
        parser.error("--internal-force-coupling-gain must have 1 or 2 values")
    if args.internal_wrench_lpf_cutoff_hz < 0.0:
        parser.error("--internal-wrench-lpf-cutoff-hz must be >= 0")
    for name in ("adaptive_softness_internal_wrench_scale", "adaptive_softness_object_pose_scale"):
        value = getattr(args, name)
        if value is not None:
            allowed = (1, 6, 12) if name == "adaptive_softness_internal_wrench_scale" else (1, 6)
            if len(value) not in allowed:
                parser.error(f"--{name.replace('_', '-')} must have {allowed} values")
            if np.any(np.asarray(value, dtype=np.float64) <= 0.0):
                parser.error(f"--{name.replace('_', '-')} values must be > 0")
    if not 0.0 <= args.adaptive_softness_alpha_nominal <= 1.0:
        parser.error("--adaptive-softness-alpha-nominal must be in [0, 1]")
    if args.adaptive_softness_force_rise_start < 0.0 or args.adaptive_softness_force_rise_full <= args.adaptive_softness_force_rise_start:
        parser.error("--adaptive-softness-force-rise thresholds must satisfy 0 <= start < full")
    if args.adaptive_softness_force_recovery_threshold < 0.0:
        parser.error("--adaptive-softness-force-recovery-threshold must be >= 0")
    if args.adaptive_softness_pose_rise_start < 0.0 or args.adaptive_softness_pose_rise_full <= args.adaptive_softness_pose_rise_start:
        parser.error("--adaptive-softness-pose-rise thresholds must satisfy 0 <= start < full")
    for name in (
        "adaptive_softness_tau_soft",
        "adaptive_softness_tau_hard",
        "adaptive_softness_force_envelope_tau",
    ):
        if getattr(args, name) <= 0.0:
            parser.error(f"--{name.replace('_', '-')} must be > 0")
    if args.adaptive_softness_force_low_dwell < 0.0:
        parser.error("--adaptive-softness-force-low-dwell must be >= 0")
    if args.adaptive_softness_initial_alpha is not None and not 0.0 <= args.adaptive_softness_initial_alpha <= 1.0:
        parser.error("--adaptive-softness-initial-alpha must be in [0, 1]")
    if args.load_distribution_alpha_f <= 0.0:
        parser.error("--load-distribution-alpha-f must be > 0")
    if args.load_distribution_alpha_tau <= 0.0:
        parser.error("--load-distribution-alpha-tau must be > 0")
    if args.f_ee_safe_limits is not None and np.any(np.asarray(args.f_ee_safe_limits, dtype=np.float64) <= 0.0):
        parser.error("--f-ee-safe-limits values must be > 0")
    for name in ("internal_force_acceleration_limit", "internal_force_velocity_limit", "internal_force_pose_error_limit"):
        value = getattr(args, name)
        if value is not None and np.any(np.asarray(value, dtype=np.float64) <= 0.0):
            parser.error(f"--{name.replace('_', '-')} values must be > 0")
    for name in ("xd_observer_alpha", "xd_observer_beta", "xd_observer_gamma"):
        value = np.asarray(getattr(args, name), dtype=np.float64)
        if np.any(value <= 0.0) or np.any(value >= 1.0):
            parser.error(f"--{name.replace('_', '-')} values must be in (0, 1)")
    if not 0.0 < args.qs_wrench_lpf_alpha <= 1.0:
        parser.error("--qs-wrench-lpf-alpha must be in (0, 1]")
    for name in ("qs_vel_thresh", "qs_acc_thresh", "qs_omega_thresh", "qs_wrench_rate_thresh"):
        if getattr(args, name) < 0.0:
            parser.error(f"--{name.replace('_', '-')} must be >= 0")
    if args.qs_estimation_window_size < 1:
        parser.error("--qs-estimation-window-size must be >= 1")
    if args.mass_min <= 0.0:
        parser.error("--mass-min must be > 0")
    if args.mass_max < args.mass_min:
        parser.error("--mass-max must be >= --mass-min")
    if args.com_min is None or len(args.com_min) != 3:
        parser.error("--com-min must have 3 values")
    if args.com_max is None or len(args.com_max) != 3:
        parser.error("--com-max must have 3 values")
    if np.any(np.asarray(args.com_max, dtype=np.float64) < np.asarray(args.com_min, dtype=np.float64)):
        parser.error("--com-max values must be >= --com-min values")
    if args.object_com_from_ref_world_est_initial is not None and len(args.object_com_from_ref_world_est_initial) != 3:
        parser.error("--object-com-from-ref-world-est-initial must have 3 values")
    return args


def build_env_config(args):
    config = {"render_period": args.render_period}
    if args.physics_timestep is not None:
        config["physics_timestep"] = args.physics_timestep
    for key in ("kp", "damping_ratio", "ki", "effort_limits"):
        value = getattr(args, key)
        if value is not None:
            config[key] = value[0] if len(value) == 1 else value
    if args.gripper_kp is not None:
        config["gripper_kp"] = args.gripper_kp
    if args.gripper_damping_ratio is not None:
        config["gripper_damping_ratio"] = args.gripper_damping_ratio
    if args.object_qpos is not None:
        config["object_init_qpos"] = args.object_qpos
    config["use_estimated_grasp_matrix_for_control"] = bool(args.use_observer_estimates_for_control)
    config["use_estimated_object_parameters_for_load_distribution"] = bool(
        args.use_estimated_object_parameters_for_load_distribution
    )
    config["tool_wrench_compensation_enabled"] = bool(args.tool_wrench_compensation_enabled)
    config["load_distribution_alpha_f"] = float(args.load_distribution_alpha_f)
    config["load_distribution_alpha_tau"] = float(args.load_distribution_alpha_tau)
    config["internal_wrench_lpf_cutoff_hz"] = float(args.internal_wrench_lpf_cutoff_hz)
    config["internal_wrench_lpf_order"] = int(args.internal_wrench_lpf_order)
    config["F_EE_SAFE_LIMITS"] = coerce_robot_6d_param(
        args.f_ee_safe_limits,
        "f_ee_safe_limits",
    ).tolist()
    internal_mass = coerce_robot_6d_param(args.internal_force_impedance_mass, "internal_force_impedance_mass")
    internal_stiffness = coerce_robot_6d_param(args.internal_force_impedance_stiffness, "internal_force_impedance_stiffness")
    internal_damping = coerce_robot_6d_param(args.internal_force_impedance_damping, "internal_force_impedance_damping")
    desired_internal_wrench = coerce_robot_6d_param(args.desired_internal_wrench, "desired_internal_wrench")
    if desired_internal_wrench is None:
        desired_internal_wrench = np.zeros((2, 6), dtype=np.float64)
    internal_acc_limit = coerce_robot_6d_param(args.internal_force_acceleration_limit, "internal_force_acceleration_limit")
    internal_vel_limit = coerce_robot_6d_param(args.internal_force_velocity_limit, "internal_force_velocity_limit")
    internal_pose_error_limit = coerce_robot_6d_param(args.internal_force_pose_error_limit, "internal_force_pose_error_limit")
    internal_force_configs = []
    for robot_id in range(2):
        controller_config = {}
        if internal_mass is not None:
            controller_config["mass"] = internal_mass[robot_id].tolist()
        if internal_stiffness is not None:
            controller_config["stiffness"] = internal_stiffness[robot_id].tolist()
        if internal_damping is not None:
            controller_config["damping"] = internal_damping[robot_id].tolist()
        soft_stiffness_scale = coerce_robot_6d_param(
            args.internal_force_impedance_soft_stiffness_scale,
            "internal_force_impedance_soft_stiffness_scale",
        )
        soft_damping_scale = coerce_robot_6d_param(
            args.internal_force_impedance_soft_damping_scale,
            "internal_force_impedance_soft_damping_scale",
        )
        controller_config["soft_stiffness_scale"] = soft_stiffness_scale[robot_id].tolist()
        controller_config["soft_damping_scale"] = soft_damping_scale[robot_id].tolist()
        if desired_internal_wrench is not None:
            controller_config["desired_internal_wrench"] = desired_internal_wrench[robot_id].tolist()
        if internal_acc_limit is not None:
            controller_config["acceleration_limit"] = internal_acc_limit[robot_id].tolist()
        if internal_vel_limit is not None:
            controller_config["velocity_limit"] = internal_vel_limit[robot_id].tolist()
        if internal_pose_error_limit is not None:
            controller_config["pose_error_limit"] = internal_pose_error_limit[robot_id].tolist()
        internal_force_configs.append(controller_config)
    config["internal_force_impedance"] = internal_force_configs
    config["internal_force_coupling_gain"] = coerce_robot_scalar_param(
        args.internal_force_coupling_gain,
        "internal_force_coupling_gain",
    ).tolist()
    config["internal_force_mpc"] = {
        "horizon": int(args.internal_force_mpc_horizon),
        "update_period": int(args.internal_force_mpc_update_period),
        "relative_stiffness": _scalar_or_values(args.internal_force_mpc_relative_stiffness),
        "relative_damping": _scalar_or_values(args.internal_force_mpc_relative_damping),
        "max_neighbor_age": float(args.internal_force_mpc_max_neighbor_age),
        "omega_min": _scalar_or_values(args.internal_force_mpc_omega_min),
        "omega_max": _scalar_or_values(args.internal_force_mpc_omega_max),
        "zeta_min": _scalar_or_values(args.internal_force_mpc_zeta_min),
        "zeta_max": _scalar_or_values(args.internal_force_mpc_zeta_max),
        "delta_omega_max": _scalar_or_values(args.internal_force_mpc_delta_omega_max),
        "delta_zeta_max": _scalar_or_values(args.internal_force_mpc_delta_zeta_max),
    }
    # The single reference-mode selector owns this choice.  Keep the legacy
    # CLI flag in the parser for compatibility, but it cannot override mode.
    config["adaptive_softness_enabled"] = args.smc_reference_mode == "adaptive_xc"
    config["adaptive_softness_internal_wrench_scale"] = args.adaptive_softness_internal_wrench_scale
    config["adaptive_softness_object_pose_scale"] = args.adaptive_softness_object_pose_scale
    config["adaptive_softness_alpha_nominal"] = args.adaptive_softness_alpha_nominal
    config["adaptive_softness_force_rise_start"] = args.adaptive_softness_force_rise_start
    config["adaptive_softness_force_rise_full"] = args.adaptive_softness_force_rise_full
    config["adaptive_softness_force_recovery_threshold"] = args.adaptive_softness_force_recovery_threshold
    config["adaptive_softness_pose_rise_start"] = args.adaptive_softness_pose_rise_start
    config["adaptive_softness_pose_rise_full"] = args.adaptive_softness_pose_rise_full
    config["adaptive_softness_tau_soft"] = args.adaptive_softness_tau_soft
    config["adaptive_softness_tau_hard"] = args.adaptive_softness_tau_hard
    config["adaptive_softness_force_low_dwell"] = args.adaptive_softness_force_low_dwell
    config["adaptive_softness_force_envelope_tau"] = args.adaptive_softness_force_envelope_tau
    config["adaptive_softness_initial_alpha"] = args.adaptive_softness_initial_alpha
    config["xir_observer_enabled"] = bool(args.xir_observer_enabled)
    config["xir_observer_gain_mode"] = args.xir_observer_gain_mode
    config["xir_observer_k_sign"] = coerce_robot_6d_param(
        args.xir_observer_k_sign,
        "xir_observer_k_sign",
    ).tolist()
    config["xir_observer_k_linear"] = coerce_robot_6d_param(
        args.xir_observer_k_linear,
        "xir_observer_k_linear",
    ).tolist()
    config["xir_observer_k3_initial"] = _scalar_or_values(args.xir_observer_k3_initial)
    config["xir_observer_k3_adaptation_gain"] = coerce_robot_6d_param(
        args.xir_observer_k3_adaptation_gain,
        "xir_observer_k3_adaptation_gain",
    ).tolist()
    config["xir_observer_k3_min"] = args.xir_observer_k3_min
    config["xir_observer_k3_max"] = args.xir_observer_k3_max
    config["xir_observer_initial_error"] = coerce_robot_6d_param(
        args.xir_observer_initial_error,
        "xir_observer_initial_error",
    ).tolist()
    config["xd_observer_enabled"] = bool(args.xd_observer_enabled)
    config["xd_observer_gain_mode"] = args.xd_observer_gain_mode
    for config_key in (
        "xd_observer_kx_gain",
        "xd_observer_kv_gain",
        "xd_observer_ka_gain",
        "xd_observer_kx_adaptation_gain",
        "xd_observer_kv_adaptation_gain",
        "xd_observer_ka_adaptation_gain",
        "xd_observer_alpha",
        "xd_observer_beta",
        "xd_observer_gamma",
        "xd_observer_initial_pose_error",
        "xd_observer_initial_twist_error",
        "xd_observer_initial_acc_error",
    ):
        config[config_key] = coerce_robot_6d_param(
            getattr(args, config_key),
            config_key,
        ).tolist()
    config["xd_observer_gain_min"] = args.xd_observer_gain_min
    config["xd_observer_gain_max"] = args.xd_observer_gain_max
    config["qs_object_parameter_estimation_enabled"] = bool(args.qs_object_parameter_estimation_enabled)
    config["qs_wrench_lpf_alpha"] = args.qs_wrench_lpf_alpha
    config["qs_motion_lpf_alpha"] = args.qs_motion_lpf_alpha
    config["qs_force_only_com_estimation"] = bool(args.qs_force_only_com_estimation)
    config["qs_vel_thresh"] = args.qs_vel_thresh
    config["qs_acc_thresh"] = args.qs_acc_thresh
    config["qs_omega_thresh"] = args.qs_omega_thresh
    config["qs_wrench_rate_thresh"] = args.qs_wrench_rate_thresh
    config["qs_estimation_window_size"] = args.qs_estimation_window_size
    config["qs_clear_window_on_nonstatic"] = bool(args.qs_clear_window_on_nonstatic)
    config["qs_freeze_after_first_update"] = bool(args.qs_freeze_after_first_update)
    config["mass_min"] = args.mass_min
    config["mass_max"] = args.mass_max
    config["default_com_z_from_ref"] = args.default_com_z_from_ref
    config["com_min"] = args.com_min
    config["com_max"] = args.com_max
    if args.object_mass_est_initial is not None:
        config["object_mass_est_initial"] = args.object_mass_est_initial
    if args.object_com_from_ref_world_est_initial is not None:
        config["object_com_from_ref_world_est_initial"] = args.object_com_from_ref_world_est_initial
    return config


def _scalar_or_values(values):
    if isinstance(values, list) and len(values) == 1:
        return values[0]
    return values


def coerce_robot_6d_param(value, name):
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size == 1:
        return np.full((2, 6), float(arr[0]), dtype=np.float64)
    if arr.size == 6:
        return np.tile(arr.reshape(1, 6), (2, 1))
    if arr.size == 12:
        return arr.reshape(2, 6)
    raise ValueError(f"{name} must be scalar, 6-D, or 12-D, got {arr.size} values")


def coerce_robot_scalar_param(value, name):
    if value is None:
        return np.ones(2, dtype=np.float64)
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size == 1:
        return np.full(2, float(arr[0]), dtype=np.float64)
    if arr.size == 2:
        return arr.copy()
    raise ValueError(f"{name} must be scalar or 2-D, got {arr.size} values")


def configure_grasp_weld_solver(env, args):
    """Optionally override MuJoCo equality weld solver parameters from demo args."""
    if args.grasp_weld_solref is None and args.grasp_weld_solimp is None:
        return

    eq_ids = env.grasp_weld_eq_ids
    if args.grasp_weld_solref is not None:
        env.model.eq_solref[eq_ids, :] = np.asarray(args.grasp_weld_solref, dtype=np.float64).reshape(2)
    if args.grasp_weld_solimp is not None:
        solimp = np.asarray(args.grasp_weld_solimp, dtype=np.float64).reshape(-1)
        if solimp.size == env.model.eq_solimp.shape[1]:
            env.model.eq_solimp[eq_ids, :] = solimp
        else:
            env.model.eq_solimp[eq_ids, :solimp.size] = solimp


def expand_grasp_weld_solimp(env, solimp):
    """Expand a 3-D/5-D solimp value to the model's equality solimp width."""
    values = np.asarray(solimp, dtype=np.float64).reshape(-1)
    expanded = env.model.eq_solimp[env.grasp_weld_eq_ids[0]].copy()
    expanded[:values.size] = values
    return expanded


def set_grasp_weld_solver(env, solref=None, solimp=None):
    eq_ids = env.grasp_weld_eq_ids
    if solref is not None:
        env.model.eq_solref[eq_ids, :] = np.asarray(solref, dtype=np.float64).reshape(2)
    if solimp is not None:
        env.model.eq_solimp[eq_ids, :] = expand_grasp_weld_solimp(env, solimp)


def grasp_weld_solver_summary(env):
    eq_ids = env.grasp_weld_eq_ids
    return {
        "solref": env.model.eq_solref[eq_ids].copy(),
        "solimp": env.model.eq_solimp[eq_ids].copy(),
    }


def smoothstep01(alpha):
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return alpha * alpha * (3.0 - 2.0 * alpha)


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


def coerce_mount_position_offset(value, name):
    offset = np.asarray(value, dtype=np.float64).reshape(-1)
    if offset.size == 1:
        return np.full((2, 6), float(offset[0]), dtype=np.float64)
    if offset.size == 6:
        return np.tile(offset.reshape(1, 6), (2, 1))
    if offset.size == 12:
        return offset.reshape(2, 6)
    raise ValueError(f"{name} must be scalar, 6-D, or 12-D, got {offset.size} values")


def coerce_mount_position_limits(value):
    limits = np.asarray(value, dtype=np.float64).reshape(-1)
    if limits.size == 1:
        return np.full((2, 6), float(limits[0]), dtype=np.float64)
    if limits.size == 6:
        return np.tile(limits.reshape(1, 6), (2, 1))
    raise ValueError(f"mount_position_limits must be scalar or 6-D, got {limits.size} values")


def clip_mount_position_offset(offset, limits):
    return np.clip(offset, -limits, limits)


class MountSuspensionDisturbanceGenerator:
    """Generate road displacement and the filtered suspension-base reference."""

    def __init__(self, args, rng):
        self.args = args
        self.rng = rng
        self.limits = coerce_mount_position_limits(args.mount_position_limits)
        self.previous_output = np.zeros((2, 6), dtype=np.float64)
        self.filter_states = [
            np.zeros((2, 6), dtype=np.float64)
            for _ in range(args.white_noise_lpf_order)
        ]
        self.filter_alpha = 1.0 - np.exp(
            -2.0 * np.pi * args.white_noise_lpf_cutoff_hz * args.dt
        )

    def sample(self, disturbance_step):
        zeros = np.zeros((2, 6), dtype=np.float64)
        if self.args.disturbance_mode == "none":
            return zeros.copy(), zeros.copy(), zeros.copy()

        if self.args.disturbance_mode == "sine":
            amplitude = coerce_mount_position_offset(
                self.args.sine_disturbance_amplitude,
                "sine_disturbance_amplitude",
            )
            omega = 2.0 * np.pi * self.args.sine_disturbance_frequency
            phase = omega * disturbance_step * self.args.dt + self.args.sine_disturbance_phase
            raw_offset = clip_mount_position_offset(amplitude * np.sin(phase), self.limits)
            reference_velocity = amplitude * omega * np.cos(phase)
            saturated = np.abs(raw_offset) >= self.limits - 1e-15
            reference_velocity = np.where(saturated, 0.0, reference_velocity)
            self.previous_output = raw_offset.copy()
            return raw_offset.copy(), raw_offset, reference_velocity

        if self.args.disturbance_mode == "white_noise":
            mean = coerce_mount_position_offset(
                self.args.white_noise_disturbance_mean,
                "white_noise_disturbance_mean",
            )
            std = coerce_mount_position_offset(
                self.args.white_noise_disturbance_std,
                "white_noise_disturbance_std",
            )
            raw_offset = clip_mount_position_offset(
                mean + self.rng.normal(size=(2, 6)) * std,
                self.limits,
            )
            filtered_offset = raw_offset
            for stage_id, state in enumerate(self.filter_states):
                state += self.filter_alpha * (filtered_offset - state)
                self.filter_states[stage_id] = state
                filtered_offset = state
            filtered_offset = clip_mount_position_offset(filtered_offset, self.limits).copy()
            reference_velocity = (filtered_offset - self.previous_output) / self.args.dt
            self.previous_output = filtered_offset.copy()
            return raw_offset, filtered_offset, reference_velocity

        raise ValueError(f"unsupported disturbance mode: {self.args.disturbance_mode}")


def make_smc_arm_controllers(env, args):
    return [
        SingleArmNTSMCRBFController(
            model=env.model,
            data=env.data,
            arm_joint_ids=arm_joint_ids,
            arm_actuator_ids=arm_actuator_ids,
            eef_site_id=env.eef_site_ids[robot_id],
            arm_base_body_id=env.arm_base_body_ids[robot_id],
            timestep=env.timestep_control,
            beta=_scalar_or_values(args.ntsmc_beta),
            p=args.ntsmc_p,
            q=args.ntsmc_q,
            kv=_scalar_or_values(args.ntsmc_kv),
            kv_delta=_scalar_or_values(args.ntsmc_kv_delta),
            ks=_scalar_or_values(args.ntsmc_ks),
            ks_min=_scalar_or_values(args.ntsmc_ks_min),
            nonsingular_twist_boundary=_scalar_or_values(args.ntsmc_nonsingular_twist_boundary),
            terminal_surface_boundary=_scalar_or_values(args.ntsmc_terminal_surface_boundary),
            internal_force_low=args.ntsmc_internal_force_low,
            internal_force_high=args.ntsmc_internal_force_high,
            gain_scheduling_enabled=args.ntsmc_gain_scheduling_enabled,
            robust_gain=_scalar_or_values(args.ntsmc_robust_gain),
            uncertainty_upper_bound=_scalar_or_values(args.ntsmc_uncertainty_upper_bound),
            robust_slope=args.ntsmc_robust_slope,
            robust_boundary_soft_scale=args.ntsmc_robust_boundary_soft_scale,
            rbf_num_centers=args.ntsmc_rbf_num_centers,
            rbf_center_range=args.ntsmc_rbf_center_range,
            rbf_width=args.ntsmc_rbf_width,
            rbf_input_scale=_scalar_or_values(args.ntsmc_rbf_input_scale),
            rbf_adaptation_gain=_scalar_or_values(args.ntsmc_rbf_adaptation_gain),
            rbf_bias_adaptation_gain=_scalar_or_values(args.ntsmc_rbf_bias_adaptation_gain),
            rbf_adaptation_deadzone=_scalar_or_values(args.ntsmc_rbf_adaptation_deadzone),
            rbf_bias_adaptation_activity_threshold=args.ntsmc_rbf_bias_adaptation_activity_threshold,
            rbf_leak=args.ntsmc_rbf_leak,
            rbf_weight_limit=args.ntsmc_rbf_weight_limit,
            rbf_output_limit=_scalar_or_values(args.ntsmc_rbf_output_limit),
            rbf_enabled=args.ntsmc_rbf_enabled,
            rbf_seed=args.ntsmc_rbf_seed + robot_id,
            wrench_limits=_scalar_or_values(args.ntsmc_wrench_limit),
            wrench_soft_scale=_scalar_or_values(args.ntsmc_wrench_soft_scale),
            task_term_limits=_scalar_or_values(args.ntsmc_task_term_limit),
            task_term_soft_scale=_scalar_or_values(args.ntsmc_task_term_soft_scale),
            control_mode=args.ntsmc_control_mode,
            tracking_filter_cutoff_hz=args.ntsmc_tracking_filter_cutoff_hz,
            reference_acc_filter_cutoff_hz=args.ntsmc_reference_acc_filter_cutoff_hz,
            inner_impedance_stiffness=_scalar_or_values(args.ntsmc_inner_impedance_stiffness),
            inner_impedance_damping=_scalar_or_values(args.ntsmc_inner_impedance_damping),
            inner_impedance_soft_stiffness_scale=_scalar_or_values(args.ntsmc_inner_impedance_soft_stiffness_scale),
            inner_impedance_soft_damping_scale=_scalar_or_values(args.ntsmc_inner_impedance_soft_damping_scale),
            ntsmc_soft_scale=_scalar_or_values(args.ntsmc_low_frequency_soft_scale),
            rbf_high_frequency_cutoff_hz=args.ntsmc_rbf_high_frequency_cutoff_hz,
            rbf_high_frequency_wrench_threshold=_scalar_or_values(args.ntsmc_rbf_high_frequency_wrench_threshold),
            high_frequency_wrench_feedback_scale=_scalar_or_values(args.ntsmc_high_frequency_wrench_feedback_scale),
            high_frequency_wrench_feedback_sign=args.ntsmc_high_frequency_wrench_feedback_sign,
            torque_limits=_scalar_or_values(args.ntsmc_torque_limit),
            torque_limit_safety=args.ntsmc_torque_limit_safety,
            use_bias_compensation=args.ntsmc_use_bias_compensation,
            internal_wrench_feedforward_scale=_scalar_or_values(args.ntsmc_internal_wrench_feedforward_scale),
            use_dr0=args.ntsmc_use_dr0,
            arm_dynamics=env.pinocchio_arm_dynamics[robot_id],
            dr0_rotational_inertia_floor=_scalar_or_values(args.ntsmc_dr0_rotational_inertia_floor),
            joint_posture_stiffness=_scalar_or_values(args.ntsmc_joint_posture_stiffness),
            joint_posture_damping=_scalar_or_values(args.ntsmc_joint_posture_damping),
            joint_posture_torque_limit=_scalar_or_values(args.ntsmc_joint_posture_torque_limit),
        )
        for robot_id, (arm_joint_ids, arm_actuator_ids) in enumerate(
            (
                (env.arm1_joint_ids, env.arm1_actuator_ids),
                (env.arm2_joint_ids, env.arm2_actuator_ids),
            )
        )
    ]


def pose_delta_6d(first_pose, second_pose):
    first_pose = np.asarray(first_pose, dtype=np.float64).reshape(7)
    second_pose = np.asarray(second_pose, dtype=np.float64).reshape(7)
    pos_delta = first_pose[:3] - second_pose[:3]
    first_rot = quat2mat(normalize_quat_wxyz(first_pose[3:7]))
    second_rot = quat2mat(normalize_quat_wxyz(second_pose[3:7]))
    quat_delta = normalize_quat_wxyz(mat2quat(first_rot @ second_rot.T))
    if quat_delta[0] < 0.0:
        quat_delta = -quat_delta
    return np.concatenate([pos_delta, quat2axisangle(quat_delta)])


def pose_to_6d(pose):
    """Convert [position, quaternion] pose to [position, axis-angle] coordinates."""
    pose = np.asarray(pose, dtype=np.float64).reshape(7)
    quaternion = normalize_quat_wxyz(pose[3:7])
    if quaternion[0] < 0.0:
        quaternion = -quaternion
    return np.concatenate([pose[:3], quat2axisangle(quaternion)])


def grasp_site_alignment_error(env, site_names):
    """Return object-grasp-site minus EEF-site pose errors for both welds."""
    grasp_site_poses = env.site_poses(site_names)
    eef_poses = env.eef_pose.copy()
    error = np.vstack([
        pose_delta_6d(grasp_site_poses[robot_id], eef_poses[robot_id])
        for robot_id in range(2)
    ])
    return error, grasp_site_poses, eef_poses


def grasp_site_alignment_summary(env, site_names):
    error, grasp_site_poses, eef_poses = grasp_site_alignment_error(env, site_names)
    return {
        "eef_to_grasp_pos_err": error[:, :3].tolist(),
        "eef_to_grasp_rot_err": error[:, 3:6].tolist(),
        "eef_to_grasp_pos_norm": np.linalg.norm(error[:, :3], axis=1).tolist(),
        "eef_to_grasp_rot_norm": np.linalg.norm(error[:, 3:6], axis=1).tolist(),
        "grasp_site_xyz": grasp_site_poses[:, :3].tolist(),
        "eef_xyz": eef_poses[:, :3].tolist(),
    }


def format_grasp_site_alignment_summary(summary, label):
    return (
        f"{label}_eef_to_grasp_pos_err={np.asarray(summary['eef_to_grasp_pos_err'])} "
        f"{label}_eef_to_grasp_rot_err={np.asarray(summary['eef_to_grasp_rot_err'])} "
        f"{label}_eef_to_grasp_pos_norm={np.asarray(summary['eef_to_grasp_pos_norm'])} "
        f"{label}_eef_to_grasp_rot_norm={np.asarray(summary['eef_to_grasp_rot_norm'])} "
        f"{label}_grasp_site_xyz={np.asarray(summary['grasp_site_xyz'])} "
        f"{label}_eef_xyz={np.asarray(summary['eef_xyz'])} "
    )


def format_grasp_site_alignment_error(env, site_names, label):
    summary = grasp_site_alignment_summary(env, site_names)
    return format_grasp_site_alignment_summary(summary, label)


def record_grasp_site_alignment(alignment_log, env, site_names, label):
    summary = grasp_site_alignment_summary(env, site_names)
    alignment_log[label] = summary
    print(format_grasp_site_alignment_summary(summary, label))
    return summary


def quat_slerp(q0, q1, alpha):
    q0 = normalize_quat_wxyz(q0)
    q1 = normalize_quat_wxyz(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = np.clip(dot, -1.0, 1.0)
    if dot > 0.9995:
        return normalize_quat_wxyz((1.0 - alpha) * q0 + alpha * q1)
    theta_0 = np.arccos(dot)
    sin_theta_0 = np.sin(theta_0)
    theta = theta_0 * alpha
    return normalize_quat_wxyz(
        np.sin(theta_0 - theta) / sin_theta_0 * q0
        + np.sin(theta) / sin_theta_0 * q1
    )


def smooth_pose_trajectory(start_poses, target_poses, step, total_steps, dt):
    start_poses = np.asarray(start_poses, dtype=np.float64)
    target_poses = np.asarray(target_poses, dtype=np.float64)
    start_poses = start_poses.reshape(1, 7) if start_poses.ndim == 1 else start_poses.reshape(-1, 7)
    target_poses = target_poses.reshape(1, 7) if target_poses.ndim == 1 else target_poses.reshape(-1, 7)
    if start_poses.shape != target_poses.shape:
        raise ValueError(f"start_poses and target_poses must have the same shape, got {start_poses.shape} and {target_poses.shape}")
    num_poses = start_poses.shape[0]
    if total_steps <= 1:
        alpha = 1.0
        alpha_dot = 0.0
        alpha_ddot = 0.0
    else:
        duration = max(dt, (total_steps - 1) * dt)
        u = np.clip(step / max(1, total_steps - 1), 0.0, 1.0)
        alpha = 3.0 * u * u - 2.0 * u * u * u
        alpha_dot = 6.0 * u * (1.0 - u) / duration
        alpha_ddot = (6.0 - 12.0 * u) / (duration * duration)

    poses = np.zeros((num_poses, 7), dtype=np.float64)
    twists = np.zeros((num_poses, 6), dtype=np.float64)
    accs = np.zeros((num_poses, 6), dtype=np.float64)
    for robot_id in range(num_poses):
        delta_pos = target_poses[robot_id, :3] - start_poses[robot_id, :3]
        poses[robot_id, :3] = start_poses[robot_id, :3] + alpha * delta_pos
        poses[robot_id, 3:7] = quat_slerp(start_poses[robot_id, 3:7], target_poses[robot_id, 3:7], alpha)
        twists[robot_id, :3] = alpha_dot * delta_pos
        accs[robot_id, :3] = alpha_ddot * delta_pos
    return poses, twists, accs


def eef_targets_from_estimated_object_trajectory(env, true_object_pose, true_eef_poses):
    """Use x_i,d estimates to reconstruct each robot's desired EEF trajectory."""
    true_object_pose = np.asarray(true_object_pose, dtype=np.float64).reshape(7)
    true_eef_poses = np.asarray(true_eef_poses, dtype=np.float64).reshape(2, 7)
    true_object_rot = quat2mat(true_object_pose[3:7])
    xd_hat = env.xd_hat
    dxd_hat = env.dxd_hat
    ddxd_hat = env.ddxd_hat

    poses = np.zeros((2, 7), dtype=np.float64)
    twists = np.zeros((2, 6), dtype=np.float64)
    accs = np.zeros((2, 6), dtype=np.float64)

    for robot_id in range(2):
        true_eef_rot = quat2mat(true_eef_poses[robot_id, 3:7])
        offset_object = true_object_rot.T @ (true_eef_poses[robot_id, :3] - true_object_pose[:3])
        rot_object = true_object_rot.T @ true_eef_rot

        estimated_object_rot = quat2mat(xd_hat[robot_id, 3:7])
        offset_world = estimated_object_rot @ offset_object
        estimated_eef_rot = estimated_object_rot @ rot_object

        poses[robot_id, :3] = xd_hat[robot_id, :3] + offset_world
        poses[robot_id, 3:7] = normalize_quat_wxyz(mat2quat(estimated_eef_rot))
        twists[robot_id, :3] = dxd_hat[robot_id, :3] + np.cross(dxd_hat[robot_id, 3:6], offset_world)
        twists[robot_id, 3:6] = dxd_hat[robot_id, 3:6]
        accs[robot_id, :3] = (
            ddxd_hat[robot_id, :3]
            + np.cross(ddxd_hat[robot_id, 3:6], offset_world)
            + np.cross(dxd_hat[robot_id, 3:6], np.cross(dxd_hat[robot_id, 3:6], offset_world))
        )
        accs[robot_id, 3:6] = ddxd_hat[robot_id, 3:6]

    return poses, twists, accs


def append_eef_wrench_sample(wrench_log, phase_name, phase_step, info, env):
    wrench_log["time"].append(float(info["time"]))
    wrench_log["phase"].append(phase_name)
    wrench_log["phase_step"].append(int(phase_step))
    wrench_log["wrench_world"].append(env.eef_wrench_world.copy())


def append_object_tracking_sample(object_tracking_log, phase_name, phase_step, info, env, desired_object_pose):
    desired_object_pose = np.asarray(desired_object_pose, dtype=np.float64).reshape(7)
    object_pose = env.object_pose.copy()
    position_error = object_pose[:3] - desired_object_pose[:3]
    pose_error = pose_delta_6d(object_pose, desired_object_pose)
    object_tracking_log["time"].append(float(info["time"]))
    object_tracking_log["phase"].append(phase_name)
    object_tracking_log["phase_step"].append(int(phase_step))
    object_tracking_log["object_position"].append(object_pose[:3].copy())
    object_tracking_log["desired_position"].append(desired_object_pose[:3].copy())
    object_tracking_log["position_error"].append(position_error.copy())
    object_tracking_log["pose_error_6d"].append(pose_error.copy())


def impedance_pose_limit_flags(reference_info):
    states = None if reference_info is None else reference_info.get("impedance_state")
    if not states:
        return np.zeros(2, dtype=bool)
    return np.asarray([
        bool(state.get("pose_error_was_limited", False)) for state in states
    ], dtype=bool)


def append_eef_object_tracking_sample(
    eef_tracking_log,
    phase_name,
    phase_step,
    info,
    env,
    xd_poses,
    xc_poses,
    reference_info=None,
):
    """Record two EEFs' actual x, desired x_d, and impedance reference x_c."""
    actual_poses = env.eef_pose.copy()
    xd_poses = np.asarray(xd_poses, dtype=np.float64).reshape(2, 7)
    xc_poses = np.asarray(xc_poses, dtype=np.float64).reshape(2, 7)

    eef_tracking_log["time"].append(float(info["time"]))
    eef_tracking_log["phase"].append(phase_name)
    eef_tracking_log["phase_step"].append(int(phase_step))
    eef_tracking_log["x"].append(np.vstack([pose_to_6d(pose) for pose in actual_poses]))
    eef_tracking_log["xd"].append(np.vstack([pose_to_6d(pose) for pose in xd_poses]))
    eef_tracking_log["xc"].append(np.vstack([pose_to_6d(pose) for pose in xc_poses]))
    eef_tracking_log.setdefault("xd_error_6d", []).append(np.vstack([
        pose_delta_6d(xd_poses[robot_id], actual_poses[robot_id])
        for robot_id in range(2)
    ]))
    eef_tracking_log.setdefault("xc_error_6d", []).append(np.vstack([
        pose_delta_6d(xc_poses[robot_id], actual_poses[robot_id])
        for robot_id in range(2)
    ]))
    eef_tracking_log.setdefault("xd_to_xc_error_6d", []).append(np.vstack([
        pose_delta_6d(xc_poses[robot_id], xd_poses[robot_id])
        for robot_id in range(2)
    ]))

    robots = info.get("control", {}).get("modules", {}).get("arm", {}).get("robots", {})
    tracking_states = [
        robots.get(f"robot_{robot_id + 1}", {}).get("arm_tracking_state", {})
        for robot_id in range(2)
    ]
    def _tracking_norm(key):
        return np.asarray([
            np.linalg.norm(np.asarray(state.get(key, np.zeros(6)), dtype=np.float64))
            for state in tracking_states
        ], dtype=np.float64)

    def _tracking_peak(key):
        peaks = []
        for state in tracking_states:
            values = np.asarray(state.get(key, np.nan), dtype=np.float64).reshape(-1)
            finite = values[np.isfinite(values)]
            peaks.append(float(np.max(finite)) if finite.size else np.nan)
        return np.asarray(peaks, dtype=np.float64)

    def _tracking_vector(key):
        return np.vstack([
            np.asarray(state.get(key, np.full(6, np.nan)), dtype=np.float64).reshape(6)
            for state in tracking_states
        ])

    eef_tracking_log.setdefault("torque_norm", []).append(np.asarray([
        np.linalg.norm(state.get("torque", np.zeros(6))) for state in tracking_states
    ], dtype=np.float64))
    eef_tracking_log.setdefault("torque_raw_norm", []).append(_tracking_norm("torque_raw"))
    eef_tracking_log.setdefault("torque_raw_pre_scale_norm", []).append(_tracking_norm("torque_raw_pre_scale"))
    eef_tracking_log.setdefault("torque_task_raw_norm", []).append(_tracking_norm("torque_task_raw"))
    eef_tracking_log.setdefault("wrench_cmd_raw_norm", []).append(_tracking_norm("wrench_cmd_raw"))
    eef_tracking_log.setdefault("wrench_cmd_norm", []).append(_tracking_norm("wrench_cmd"))
    eef_tracking_log.setdefault("task_term_norm", []).append(_tracking_norm("task_term"))
    eef_tracking_log.setdefault("reaching_linear_norm", []).append(_tracking_norm("reaching_linear"))
    eef_tracking_log.setdefault("reaching_terminal_norm", []).append(_tracking_norm("reaching_terminal"))
    eef_tracking_log.setdefault("robust_wrench_norm", []).append(_tracking_norm("robust_wrench"))
    eef_tracking_log.setdefault("rbf_wrench_norm", []).append(_tracking_norm("rbf_wrench"))
    eef_tracking_log.setdefault("impedance_wrench_norm", []).append(_tracking_norm("impedance_wrench"))
    eef_tracking_log.setdefault("high_frequency_unloading_wrench_norm", []).append(_tracking_norm("high_frequency_unloading_wrench"))
    eef_tracking_log.setdefault("pose_error_low_norm", []).append(_tracking_norm("pose_error_low"))
    eef_tracking_log.setdefault("pose_error_high_norm", []).append(_tracking_norm("pose_error_high"))
    eef_tracking_log.setdefault("sliding_surface", []).append(_tracking_vector("sliding_surface"))
    eef_tracking_log.setdefault("nonsingular_acc", []).append(_tracking_vector("nonsingular_acc"))
    eef_tracking_log.setdefault("reaching_terminal", []).append(_tracking_vector("reaching_terminal"))
    eef_tracking_log.setdefault("rbf_wrench", []).append(_tracking_vector("rbf_wrench"))
    eef_tracking_log.setdefault("task_term", []).append(_tracking_vector("task_term"))
    eef_tracking_log.setdefault("target_rel_acc", []).append(_tracking_vector("target_rel_acc"))
    eef_tracking_log.setdefault("target_acc_for_control", []).append(_tracking_vector("target_acc_for_control"))
    eef_tracking_log.setdefault("target_acc_high", []).append(_tracking_vector("target_acc_high"))
    eef_tracking_log.setdefault("pose_error_low", []).append(_tracking_vector("pose_error_low"))
    eef_tracking_log.setdefault("pose_error_high", []).append(_tracking_vector("pose_error_high"))
    eef_tracking_log.setdefault("twist_error_low", []).append(_tracking_vector("twist_error_low"))
    eef_tracking_log.setdefault("twist_error_high", []).append(_tracking_vector("twist_error_high"))
    eef_tracking_log.setdefault("ntsmc_acc", []).append(_tracking_vector("ntsmc_acc"))
    eef_tracking_log.setdefault("impedance_wrench", []).append(_tracking_vector("impedance_wrench"))
    eef_tracking_log.setdefault("internal_wrench_high", []).append(_tracking_vector("internal_wrench_high"))
    eef_tracking_log.setdefault("frequency_shaping_alpha", []).append(_tracking_vector("frequency_shaping_alpha"))
    eef_tracking_log.setdefault("high_frequency_unloading_wrench", []).append(_tracking_vector("high_frequency_unloading_wrench"))
    eef_tracking_log.setdefault("wrench_cmd", []).append(_tracking_vector("wrench_cmd"))
    eef_tracking_log.setdefault("joint_torque", []).append(_tracking_vector("torque"))
    eef_tracking_log.setdefault("rbf_weight_norm", []).append(np.asarray([
        float(state.get("rbf_weight_norm", np.nan)) for state in tracking_states
    ], dtype=np.float64))
    eef_tracking_log.setdefault("torque_limit_scale", []).append(np.asarray([
        float(state.get("torque_limit_scale", np.nan)) for state in tracking_states
    ], dtype=np.float64))
    eef_tracking_log.setdefault("torque_limit_ratio_pre_scale", []).append(_tracking_peak("torque_limit_ratio_pre_scale"))
    eef_tracking_log.setdefault("torque_limit_ratio", []).append(_tracking_peak("torque_limit_ratio"))
    eef_tracking_log.setdefault("torque_scaled", []).append(np.asarray([
        bool(state.get("torque_scaled", False)) for state in tracking_states
    ], dtype=bool))
    eef_tracking_log.setdefault("wrench_saturated", []).append(np.asarray([
        bool(state.get("wrench_saturated", False)) for state in tracking_states
    ], dtype=bool))
    eef_tracking_log.setdefault("torque_saturated", []).append(np.asarray([
        bool(state.get("torque_saturated", False)) for state in tracking_states
    ], dtype=bool))
    def _optional_float(value, default=np.nan):
        if value is None:
            return float(default)
        try:
            value = float(value)
        except (TypeError, ValueError):
            return float(default)
        return value if np.isfinite(value) else float(default)

    eef_tracking_log.setdefault("softness_alpha", []).append(np.asarray([
        _optional_float(state.get("softness_alpha")) for state in tracking_states
    ], dtype=np.float64))
    eef_tracking_log.setdefault("gain_schedule_alpha", []).append(np.asarray([
        _optional_float(state.get("gain_schedule_alpha")) for state in tracking_states
    ], dtype=np.float64))
    eef_tracking_log.setdefault("rbf_dynamic_update_fraction", []).append(np.asarray([
        np.mean(np.asarray(state.get("rbf_dynamic_update_mask", np.ones(6)), dtype=np.float64))
        for state in tracking_states
    ], dtype=np.float64))
    eef_tracking_log.setdefault("xc_pose_error_limited", []).append(
        impedance_pose_limit_flags(reference_info)
    )


def _phase_metric(mask, values, reducer):
    values = np.asarray(values)
    if values.shape[0] == 0 or not np.any(mask):
        return None
    return reducer(values[mask])


def _norm_metrics(values):
    """Return per-robot RMS and peak Euclidean norms for ``(N, 2, D)`` values."""
    values = np.asarray(values, dtype=np.float64)
    norms = np.linalg.norm(values, axis=-1)
    return {
        "rms_per_robot": np.sqrt(np.mean(norms * norms, axis=0)).tolist(),
        "peak_per_robot": np.max(norms, axis=0).tolist(),
    }


def _scalar_series_metrics(values):
    """Return per-robot scalar statistics for ``(N, 2)`` controller diagnostics."""
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean_per_robot": np.nanmean(values, axis=0).tolist(),
        "rms_per_robot": np.sqrt(np.nanmean(values * values, axis=0)).tolist(),
        "peak_per_robot": np.nanmax(values, axis=0).tolist(),
        "min_per_robot": np.nanmin(values, axis=0).tolist(),
    }


def _component_series_metrics(values):
    """Return componentwise levels and sample-scale activity for ``(N, 2, D)``."""
    values = np.asarray(values, dtype=np.float64)
    delta = np.diff(values, axis=0)
    return {
        "mean_per_robot": np.nanmean(values, axis=0).tolist(),
        "std_per_robot": np.nanstd(values, axis=0).tolist(),
        "peak_abs_per_robot": np.nanmax(np.abs(values), axis=0).tolist(),
        "sample_delta_rms_per_robot": (
            np.sqrt(np.nanmean(delta * delta, axis=0)).tolist()
            if delta.shape[0]
            else np.zeros(values.shape[1:], dtype=np.float64).tolist()
        ),
    }


def summarize_control_metrics(object_tracking_log, eef_tracking_log, internal_wrench_log):
    """Build concise, phase-aligned metrics for repeatable controller tuning."""
    phase_order = []
    for log in (object_tracking_log, eef_tracking_log, internal_wrench_log):
        for phase_name in log.get("phase", []):
            if phase_name not in phase_order:
                phase_order.append(phase_name)

    object_phase = np.asarray(object_tracking_log.get("phase", []), dtype=object)
    object_error = np.asarray(object_tracking_log.get("pose_error_6d", []), dtype=np.float64)
    eef_phase = np.asarray(eef_tracking_log.get("phase", []), dtype=object)
    xd_error = np.asarray(eef_tracking_log.get("xd_error_6d", []), dtype=np.float64)
    xc_error = np.asarray(eef_tracking_log.get("xc_error_6d", []), dtype=np.float64)
    xd_to_xc_error = np.asarray(eef_tracking_log.get("xd_to_xc_error_6d", []), dtype=np.float64)
    torque_norm = np.asarray(eef_tracking_log.get("torque_norm", []), dtype=np.float64)
    torque_raw_norm = np.asarray(eef_tracking_log.get("torque_raw_norm", []), dtype=np.float64)
    torque_raw_pre_scale_norm = np.asarray(eef_tracking_log.get("torque_raw_pre_scale_norm", []), dtype=np.float64)
    torque_task_raw_norm = np.asarray(eef_tracking_log.get("torque_task_raw_norm", []), dtype=np.float64)
    wrench_cmd_raw_norm = np.asarray(eef_tracking_log.get("wrench_cmd_raw_norm", []), dtype=np.float64)
    wrench_cmd_norm = np.asarray(eef_tracking_log.get("wrench_cmd_norm", []), dtype=np.float64)
    task_term_norm = np.asarray(eef_tracking_log.get("task_term_norm", []), dtype=np.float64)
    reaching_linear_norm = np.asarray(eef_tracking_log.get("reaching_linear_norm", []), dtype=np.float64)
    reaching_terminal_norm = np.asarray(eef_tracking_log.get("reaching_terminal_norm", []), dtype=np.float64)
    robust_wrench_norm = np.asarray(eef_tracking_log.get("robust_wrench_norm", []), dtype=np.float64)
    rbf_wrench_norm = np.asarray(eef_tracking_log.get("rbf_wrench_norm", []), dtype=np.float64)
    impedance_wrench_norm = np.asarray(eef_tracking_log.get("impedance_wrench_norm", []), dtype=np.float64)
    high_frequency_unloading_wrench_norm = np.asarray(
        eef_tracking_log.get("high_frequency_unloading_wrench_norm", []),
        dtype=np.float64,
    )
    pose_error_low_norm = np.asarray(eef_tracking_log.get("pose_error_low_norm", []), dtype=np.float64)
    pose_error_high_norm = np.asarray(eef_tracking_log.get("pose_error_high_norm", []), dtype=np.float64)
    sliding_surface = np.asarray(eef_tracking_log.get("sliding_surface", []), dtype=np.float64)
    nonsingular_acc = np.asarray(eef_tracking_log.get("nonsingular_acc", []), dtype=np.float64)
    reaching_terminal = np.asarray(eef_tracking_log.get("reaching_terminal", []), dtype=np.float64)
    rbf_wrench = np.asarray(eef_tracking_log.get("rbf_wrench", []), dtype=np.float64)
    task_term = np.asarray(eef_tracking_log.get("task_term", []), dtype=np.float64)
    target_rel_acc = np.asarray(eef_tracking_log.get("target_rel_acc", []), dtype=np.float64)
    target_acc_for_control = np.asarray(eef_tracking_log.get("target_acc_for_control", []), dtype=np.float64)
    target_acc_high = np.asarray(eef_tracking_log.get("target_acc_high", []), dtype=np.float64)
    pose_error_low = np.asarray(eef_tracking_log.get("pose_error_low", []), dtype=np.float64)
    pose_error_high = np.asarray(eef_tracking_log.get("pose_error_high", []), dtype=np.float64)
    twist_error_low = np.asarray(eef_tracking_log.get("twist_error_low", []), dtype=np.float64)
    twist_error_high = np.asarray(eef_tracking_log.get("twist_error_high", []), dtype=np.float64)
    ntsmc_acc = np.asarray(eef_tracking_log.get("ntsmc_acc", []), dtype=np.float64)
    impedance_wrench = np.asarray(eef_tracking_log.get("impedance_wrench", []), dtype=np.float64)
    internal_wrench_high = np.asarray(eef_tracking_log.get("internal_wrench_high", []), dtype=np.float64)
    frequency_shaping_alpha = np.asarray(
        eef_tracking_log.get("frequency_shaping_alpha", []),
        dtype=np.float64,
    )
    high_frequency_unloading_wrench = np.asarray(
        eef_tracking_log.get("high_frequency_unloading_wrench", []),
        dtype=np.float64,
    )
    wrench_cmd = np.asarray(eef_tracking_log.get("wrench_cmd", []), dtype=np.float64)
    joint_torque = np.asarray(eef_tracking_log.get("joint_torque", []), dtype=np.float64)
    rbf_weight_norm = np.asarray(eef_tracking_log.get("rbf_weight_norm", []), dtype=np.float64)
    torque_limit_scale = np.asarray(eef_tracking_log.get("torque_limit_scale", []), dtype=np.float64)
    torque_limit_ratio_pre_scale = np.asarray(eef_tracking_log.get("torque_limit_ratio_pre_scale", []), dtype=np.float64)
    torque_limit_ratio = np.asarray(eef_tracking_log.get("torque_limit_ratio", []), dtype=np.float64)
    torque_scaled = np.asarray(eef_tracking_log.get("torque_scaled", []), dtype=bool)
    wrench_saturated = np.asarray(eef_tracking_log.get("wrench_saturated", []), dtype=bool)
    torque_saturated = np.asarray(eef_tracking_log.get("torque_saturated", []), dtype=bool)
    softness_alpha = np.asarray(eef_tracking_log.get("softness_alpha", []), dtype=np.float64)
    gain_schedule_alpha = np.asarray(eef_tracking_log.get("gain_schedule_alpha", []), dtype=np.float64)
    rbf_dynamic_update_fraction = np.asarray(
        eef_tracking_log.get("rbf_dynamic_update_fraction", []),
        dtype=np.float64,
    )
    xc_pose_error_limited = np.asarray(eef_tracking_log.get("xc_pose_error_limited", []), dtype=bool)
    internal_phase = np.asarray(internal_wrench_log.get("phase", []), dtype=object)
    internal_wrench = np.asarray(internal_wrench_log.get("internal_wrench_ee_local", []), dtype=np.float64)
    adaptive_alpha = np.asarray(internal_wrench_log.get("adaptive_softness_alpha", []), dtype=np.float64)
    adaptive_alpha_command = np.asarray(
        internal_wrench_log.get("adaptive_softness_alpha_command", []),
        dtype=np.float64,
    )
    adaptive_rho_force = np.asarray(
        internal_wrench_log.get("adaptive_softness_rho_force", []),
        dtype=np.float64,
    )
    adaptive_rho_pose = np.asarray(
        internal_wrench_log.get("adaptive_softness_rho_pose", []),
        dtype=np.float64,
    )

    summary = {"phases": {}}
    for phase_name in phase_order:
        phase_summary = {}
        object_mask = object_phase == phase_name
        if object_error.ndim == 2 and object_error.shape[0] == object_mask.size and np.any(object_mask):
            phase_summary["object_position_error_m"] = _norm_metrics(object_error[object_mask, None, :3])
            phase_summary["object_rotation_error_rad"] = _norm_metrics(object_error[object_mask, None, 3:6])

        eef_mask = eef_phase == phase_name
        if xd_error.ndim == 3 and xd_error.shape[0] == eef_mask.size and np.any(eef_mask):
            phase_summary["eef_to_xd_position_error_m"] = _norm_metrics(xd_error[eef_mask, :, :3])
            phase_summary["eef_to_xd_rotation_error_rad"] = _norm_metrics(xd_error[eef_mask, :, 3:6])
            phase_summary["eef_to_xc_position_error_m"] = _norm_metrics(xc_error[eef_mask, :, :3])
            phase_summary["eef_to_xc_rotation_error_rad"] = _norm_metrics(xc_error[eef_mask, :, 3:6])
            phase_summary["eef_to_xc_error_6d_components"] = _component_series_metrics(
                xc_error[eef_mask]
            )
            if xd_to_xc_error.ndim == 3 and xd_to_xc_error.shape[0] == eef_mask.size:
                phase_summary["xd_to_xc_position_offset_m"] = _norm_metrics(
                    xd_to_xc_error[eef_mask, :, :3]
                )
                phase_summary["xd_to_xc_rotation_offset_rad"] = _norm_metrics(
                    xd_to_xc_error[eef_mask, :, 3:6]
                )
            phase_summary["joint_torque_norm_nm"] = {
                "rms_per_robot": np.sqrt(np.mean(torque_norm[eef_mask] ** 2, axis=0)).tolist(),
                "peak_per_robot": np.max(torque_norm[eef_mask], axis=0).tolist(),
            }
            for metric_name, metric_values in (
                ("joint_torque_raw_norm_nm", torque_raw_norm),
                ("joint_torque_raw_pre_scale_norm_nm", torque_raw_pre_scale_norm),
                ("joint_torque_task_raw_norm_nm", torque_task_raw_norm),
                ("ntsmc_wrench_cmd_raw_norm", wrench_cmd_raw_norm),
                ("ntsmc_wrench_cmd_norm", wrench_cmd_norm),
                ("ntsmc_task_term_norm", task_term_norm),
                ("ntsmc_reaching_linear_norm", reaching_linear_norm),
                ("ntsmc_reaching_terminal_norm", reaching_terminal_norm),
                ("ntsmc_robust_wrench_norm", robust_wrench_norm),
                ("ntsmc_rbf_wrench_norm", rbf_wrench_norm),
                ("inner_impedance_wrench_norm", impedance_wrench_norm),
                ("high_frequency_unloading_wrench_norm", high_frequency_unloading_wrench_norm),
                ("ntsmc_low_frequency_pose_error_norm", pose_error_low_norm),
                ("inner_high_frequency_pose_error_norm", pose_error_high_norm),
                ("ntsmc_rbf_weight_norm", rbf_weight_norm),
                ("ntsmc_torque_limit_scale", torque_limit_scale),
                ("ntsmc_torque_limit_ratio_pre_scale", torque_limit_ratio_pre_scale),
                ("ntsmc_torque_limit_ratio", torque_limit_ratio),
            ):
                if metric_values.ndim == 2 and metric_values.shape[0] == eef_mask.size:
                    phase_summary[metric_name] = _scalar_series_metrics(metric_values[eef_mask])
            for metric_name, metric_values in (
                ("ntsmc_sliding_surface_components", sliding_surface),
                ("ntsmc_nonsingular_acc_components", nonsingular_acc),
                ("ntsmc_reaching_terminal_components", reaching_terminal),
                ("ntsmc_rbf_wrench_components", rbf_wrench),
                ("ntsmc_task_term_components", task_term),
                ("xc_target_acc_components", target_rel_acc),
                ("filtered_xc_target_acc_components", target_acc_for_control),
                ("rejected_xc_target_acc_components", target_acc_high),
                ("ntsmc_low_frequency_pose_error_components", pose_error_low),
                ("inner_high_frequency_pose_error_components", pose_error_high),
                ("ntsmc_low_frequency_twist_error_components", twist_error_low),
                ("inner_high_frequency_twist_error_components", twist_error_high),
                ("ntsmc_low_frequency_acc_components", ntsmc_acc),
                ("inner_impedance_wrench_components", impedance_wrench),
                ("rbf_high_frequency_internal_wrench_components", internal_wrench_high),
                ("frequency_shaping_alpha_components", frequency_shaping_alpha),
                ("high_frequency_unloading_wrench_components", high_frequency_unloading_wrench),
                ("ntsmc_wrench_cmd_components", wrench_cmd),
                ("joint_torque_components", joint_torque),
            ):
                if metric_values.ndim == 3 and metric_values.shape[0] == eef_mask.size:
                    phase_summary[metric_name] = _component_series_metrics(metric_values[eef_mask])
            phase_summary["wrench_saturation_rate"] = np.mean(wrench_saturated[eef_mask], axis=0).tolist()
            phase_summary["torque_saturation_rate"] = np.mean(torque_saturated[eef_mask], axis=0).tolist()
            if torque_scaled.ndim == 2 and torque_scaled.shape[0] == eef_mask.size:
                phase_summary["torque_limit_scaling_rate"] = np.mean(torque_scaled[eef_mask], axis=0).tolist()
            if xc_pose_error_limited.ndim == 2 and xc_pose_error_limited.shape[0] == eef_mask.size:
                phase_summary["xc_pose_error_limit_rate"] = np.mean(
                    xc_pose_error_limited[eef_mask],
                    axis=0,
                ).tolist()
            if softness_alpha.ndim == 2 and softness_alpha.shape[0] == eef_mask.size:
                phase_summary["softness_alpha"] = {
                    "mean_per_robot": np.nanmean(softness_alpha[eef_mask], axis=0).tolist(),
                    "peak_per_robot": np.nanmax(softness_alpha[eef_mask], axis=0).tolist(),
                }
            if gain_schedule_alpha.ndim == 2 and gain_schedule_alpha.shape[0] == eef_mask.size:
                phase_summary["gain_schedule_alpha"] = {
                    "mean_per_robot": np.nanmean(gain_schedule_alpha[eef_mask], axis=0).tolist(),
                    "peak_per_robot": np.nanmax(gain_schedule_alpha[eef_mask], axis=0).tolist(),
                }
            if (
                rbf_dynamic_update_fraction.ndim == 2
                and rbf_dynamic_update_fraction.shape[0] == eef_mask.size
            ):
                phase_summary["rbf_dynamic_update_fraction"] = {
                    "mean_per_robot": np.nanmean(
                        rbf_dynamic_update_fraction[eef_mask],
                        axis=0,
                    ).tolist(),
                }

        internal_mask = internal_phase == phase_name
        if internal_wrench.ndim == 3 and internal_wrench.shape[0] == internal_mask.size and np.any(internal_mask):
            valid_wrench = internal_wrench[internal_mask]
            valid_wrench = valid_wrench[np.all(np.isfinite(valid_wrench), axis=(1, 2))]
            if valid_wrench.size:
                phase_summary["internal_wrench_ee_local"] = _norm_metrics(valid_wrench)
                phase_summary["internal_wrench_ee_local_components"] = _component_series_metrics(
                    valid_wrench
                )

        if adaptive_alpha.ndim == 1 and adaptive_alpha.shape[0] == internal_mask.size and np.any(internal_mask):
            phase_summary["adaptive_softness_alpha"] = {
                "mean": float(np.nanmean(adaptive_alpha[internal_mask])),
                "peak": float(np.nanmax(adaptive_alpha[internal_mask])),
            }
        if adaptive_alpha_command.ndim == 1 and adaptive_alpha_command.shape[0] == internal_mask.size and np.any(internal_mask):
            phase_summary["adaptive_softness_alpha_command"] = {
                "mean": float(np.nanmean(adaptive_alpha_command[internal_mask])),
                "peak": float(np.nanmax(adaptive_alpha_command[internal_mask])),
            }
        if adaptive_rho_force.ndim == 2 and adaptive_rho_force.shape[0] == internal_mask.size and np.any(internal_mask):
            phase_summary["adaptive_softness_rho_force"] = {
                "peak_per_robot": np.nanmax(adaptive_rho_force[internal_mask], axis=0).tolist(),
            }
        if adaptive_rho_pose.ndim == 1 and adaptive_rho_pose.shape[0] == internal_mask.size and np.any(internal_mask):
            phase_summary["adaptive_softness_rho_pose"] = {
                "peak": float(np.nanmax(adaptive_rho_pose[internal_mask])),
            }

        if phase_summary:
            summary["phases"][phase_name] = phase_summary

    return summary


def print_control_metrics(summary):
    """Print the two metrics used to compare NTSMC/impedance tuning trials."""
    for label, alignment in summary.get("weld_alignment", {}).items():
        print(
            f"WELD_ALIGNMENT label={label} "
            f"pos_norm={alignment.get('eef_to_grasp_pos_norm')} "
            f"rot_norm={alignment.get('eef_to_grasp_rot_norm')}"
        )

    for phase_name, phase_metrics in summary.get("phases", {}).items():
        if not phase_name.startswith("smc_"):
            continue
        object_metrics = phase_metrics.get("object_position_error_m", {})
        object_rotation_metrics = phase_metrics.get("object_rotation_error_rad", {})
        internal_metrics = phase_metrics.get("internal_wrench_ee_local", {})
        xd_metrics = phase_metrics.get("eef_to_xd_position_error_m", {})
        xd_rotation_metrics = phase_metrics.get("eef_to_xd_rotation_error_rad", {})
        if not (object_metrics or internal_metrics or xd_metrics):
            continue
        print(
            f"METRIC phase={phase_name} "
            f"object_pos_rms={object_metrics.get('rms_per_robot')} "
            f"object_rot_rms={object_rotation_metrics.get('rms_per_robot')} "
            f"eef_to_xd_pos_rms={xd_metrics.get('rms_per_robot')} "
            f"eef_to_xd_rot_rms={xd_rotation_metrics.get('rms_per_robot')} "
            f"internal_wrench_rms={internal_metrics.get('rms_per_robot')} "
            f"wrench_sat_rate={phase_metrics.get('wrench_saturation_rate')} "
            f"torque_sat_rate={phase_metrics.get('torque_saturation_rate')} "
            f"torque_scale={phase_metrics.get('ntsmc_torque_limit_scale')} "
            f"torque_ratio_pre={phase_metrics.get('ntsmc_torque_limit_ratio_pre_scale')} "
            f"xc_limit_rate={phase_metrics.get('xc_pose_error_limit_rate')} "
            f"alpha={phase_metrics.get('adaptive_softness_alpha')} "
            f"xd_to_xc_rot={phase_metrics.get('xd_to_xc_rotation_offset_rad')}"
        )


def has_closed_grasp_weld(env):
    return bool(np.all(env.grasp_weld_active.astype(bool)))


def append_internal_wrench_sample(
    internal_wrench_log,
    phase_name,
    phase_step,
    info,
    env,
    use_estimated_grasp_matrix=False,
    compute_internal_wrench=True,
):
    internal_wrench_log["time"].append(float(info["time"]))
    internal_wrench_log["phase"].append(phase_name)
    internal_wrench_log["phase_step"].append(int(phase_step))
    qs_state = env.qs_object_parameter_estimation_state
    internal_wrench_log.setdefault("object_mass_est", []).append(float(qs_state["mass_est"]))
    internal_wrench_log.setdefault("object_mass_true", []).append(float(env.object_mass))
    internal_wrench_log.setdefault("object_com_from_ref_world_est", []).append(
        np.asarray(qs_state["com_from_ref_world_est"], dtype=np.float64).copy()
    )
    internal_wrench_log.setdefault("object_com_from_ref_world_true", []).append(env.object_com_from_ref_world.copy())
    internal_wrench_log.setdefault("qs_is_quasi_static", []).append(bool(qs_state.get("is_quasi_static", False)))
    internal_wrench_log.setdefault("qs_updated", []).append(bool(qs_state.get("updated", False)))
    internal_wrench_log.setdefault("qs_window_size", []).append(int(qs_state.get("window_size", 0)))
    internal_wrench_log.setdefault("qs_window_cleared", []).append(bool(qs_state.get("window_cleared", False)))
    internal_wrench_log.setdefault("qs_message", []).append(str(qs_state.get("message", "")))
    internal_wrench_log.setdefault("qs_condition_values", []).append(dict(qs_state.get("condition_values", {})))
    internal_wrench_log.setdefault("qs_condition_ok", []).append(dict(qs_state.get("condition_ok", {})))
    internal_wrench_log.setdefault("qs_wrench_lpf", []).append(
        np.asarray(qs_state.get("W_ref_lpf", np.full(6, np.nan)), dtype=np.float64).copy()
    )
    filter_state = env.internal_wrench_filter_state
    softness_state = env.adaptive_softness_state
    internal_wrench_log.setdefault("internal_wrench_lpf_ee_world", []).append(
        np.asarray(filter_state["filtered_wrench_ee_world"], dtype=np.float64).copy()
    )
    internal_wrench_log.setdefault("internal_wrench_lpf_alpha", []).append(float(filter_state["alpha"]))
    internal_wrench_log.setdefault("adaptive_softness_alpha", []).append(float(softness_state["alpha"]))
    internal_wrench_log.setdefault("adaptive_softness_alpha_command", []).append(float(softness_state["alpha_command"]))
    internal_wrench_log.setdefault("adaptive_softness_rho_force", []).append(
        np.asarray(softness_state["rho_force_local"], dtype=np.float64).copy()
    )
    internal_wrench_log.setdefault("adaptive_softness_rho_force_raw", []).append(
        np.asarray(softness_state["rho_force_raw_local"], dtype=np.float64).copy()
    )
    internal_wrench_log.setdefault("adaptive_softness_rho_pose", []).append(float(softness_state["rho_pose"]))
    internal_wrench_log.setdefault("adaptive_softness_force_low_time", []).append(float(softness_state["force_low_time"]))
    if not compute_internal_wrench:
        nan_wrench = np.full((2, 6), np.nan, dtype=np.float64)
        internal_wrench_log["internal_wrench_world"].append(nan_wrench)
        internal_wrench_log.setdefault("internal_wrench_ee_world", []).append(nan_wrench)
        internal_wrench_log.setdefault("internal_wrench_ee_local", []).append(nan_wrench)
        internal_wrench_log.setdefault("F_ee_meas_world", []).append(nan_wrench)
        internal_wrench_log.setdefault("F_ee_meas_local", []).append(nan_wrench)
        internal_wrench_log.setdefault("F_ee_sensor_world", []).append(nan_wrench)
        internal_wrench_log.setdefault("F_tool_ee_world", []).append(nan_wrench)
        internal_wrench_log.setdefault("F_E_ee_world", []).append(nan_wrench)
        internal_wrench_log.setdefault("F_E_ee_local", []).append(nan_wrench)
        internal_wrench_log.setdefault("F_E_ref_world", []).append(nan_wrench)
        internal_wrench_log.setdefault("load_distribution_success", []).append(False)
        internal_wrench_log.setdefault("load_distribution_balance_error", []).append(np.nan)
        internal_wrench_log.setdefault("load_distribution_bounds_violation", []).append(np.nan)
        internal_wrench_log["grasp_matrix_source"].append("weld_inactive")
        return
    grasp_matrix = env.estimated_grasp_matrix_blocks_world if use_estimated_grasp_matrix else env.grasp_matrix_blocks_world
    components = env.compute_internal_wrench_components(grasp_matrix=grasp_matrix)
    if use_estimated_grasp_matrix:
        internal_wrench_log["internal_wrench_world"].append(components["F_I_ee_world"].copy())
        internal_wrench_log.setdefault("internal_wrench_ee_world", []).append(components["F_I_ee_world"].copy())
        internal_wrench_log.setdefault("internal_wrench_ee_local", []).append(components["F_I_ee_local"].copy())
        internal_wrench_log["grasp_matrix_source"].append("estimated_xir")
    else:
        internal_wrench_log["internal_wrench_world"].append(components["F_I_ee_world"].copy())
        internal_wrench_log.setdefault("internal_wrench_ee_world", []).append(components["F_I_ee_world"].copy())
        internal_wrench_log.setdefault("internal_wrench_ee_local", []).append(components["F_I_ee_local"].copy())
        internal_wrench_log["grasp_matrix_source"].append("true_xr")
    internal_wrench_log.setdefault("F_ee_meas_world", []).append(components["F_ee_meas_world"].copy())
    internal_wrench_log.setdefault("F_ee_meas_local", []).append(components["F_ee_meas_local"].copy())
    internal_wrench_log.setdefault("F_ee_sensor_world", []).append(components["F_ee_sensor_world"].copy())
    internal_wrench_log.setdefault("F_tool_ee_world", []).append(components["F_tool_ee_world"].copy())
    internal_wrench_log.setdefault("F_E_ee_world", []).append(components["F_E_ee_world"].copy())
    internal_wrench_log.setdefault("F_E_ee_local", []).append(components["F_E_ee_local"].copy())
    internal_wrench_log.setdefault("F_E_ref_world", []).append(components["F_E_ref_world"].copy())
    internal_wrench_log.setdefault("load_distribution_success", []).append(bool(components["load_distribution_success"]))
    internal_wrench_log.setdefault("load_distribution_balance_error", []).append(float(components["load_distribution_balance_error"]))
    internal_wrench_log.setdefault("load_distribution_bounds_violation", []).append(float(components["load_distribution_bounds_violation"]))


def append_xir_estimation_sample(xir_log, phase_name, phase_step, info, env):
    xir_log["time"].append(float(info["time"]))
    xir_log["phase"].append(phase_name)
    xir_log["phase_step"].append(int(phase_step))
    xir_log["xr_real"].append(env.xr_real.copy())
    xir_log["xir_hat"].append(env.xir_hat.copy())
    xir_log["xir_error_world"].append(env.xir_error_world.copy())


def append_xd_estimation_sample(xd_log, phase_name, phase_step, info, env, desired_pose, desired_twist, desired_acc):
    xd_log["time"].append(float(info["time"]))
    xd_log["phase"].append(phase_name)
    xd_log["phase_step"].append(int(phase_step))
    xd_log["xd_true_pose"].append(env.xd_true_pose.copy())
    xd_log["dxd_true"].append(env.dxd_true.copy())
    xd_log["ddxd_true"].append(env.ddxd_true.copy())
    xd_log["xd_hat"].append(env.xd_hat.copy())
    xd_log["dxd_hat"].append(env.dxd_hat.copy())
    xd_log["ddxd_hat"].append(env.ddxd_hat.copy())
    xd_log["xd_error_world"].append(env.xd_error_world.copy())
    xd_log["dxd_error_world"].append(env.dxd_error_world.copy())
    xd_log["ddxd_error_world"].append(env.ddxd_error_world.copy())


def append_wrench_samples(
    wrench_log,
    internal_wrench_log,
    phase_name,
    phase_step,
    info,
    env,
    object_tracking_log=None,
    xir_log=None,
    xd_log=None,
    desired_object_pose=None,
    desired_object_twist=None,
    desired_object_acc=None,
    update_xd_observer=True,
    use_estimated_grasp_matrix=False,
    compute_internal_wrench=True,
):
    if object_tracking_log is not None and desired_object_pose is not None:
        append_object_tracking_sample(
            object_tracking_log,
            phase_name,
            phase_step,
            info,
            env,
            desired_object_pose,
        )
    if wrench_log is not None:
        append_eef_wrench_sample(wrench_log, phase_name, phase_step, info, env)
    if internal_wrench_log is not None:
        append_internal_wrench_sample(
            internal_wrench_log,
            phase_name,
            phase_step,
            info,
            env,
            use_estimated_grasp_matrix=use_estimated_grasp_matrix,
            compute_internal_wrench=compute_internal_wrench,
        )
    if xir_log is not None:
        append_xir_estimation_sample(xir_log, phase_name, phase_step, info, env)
    if xd_log is not None:
        if desired_object_pose is None:
            desired_object_pose = env.xr_real
        if desired_object_twist is None:
            desired_object_twist = np.zeros(6, dtype=np.float64)
        if desired_object_acc is None:
            desired_object_acc = np.zeros(6, dtype=np.float64)
        if update_xd_observer:
            env.update_xd_observer(desired_object_pose, desired_object_twist, desired_object_acc)
        append_xd_estimation_sample(
            xd_log,
            phase_name,
            phase_step,
            info,
            env,
            desired_object_pose,
            desired_object_twist,
            desired_object_acc,
        )


def append_mount_disturbance_sample(
    mount_log,
    disturbance_step,
    info,
    env,
    nominal_mount_qpos,
    raw_offset,
    target_offset,
    target_velocity,
):
    actual_offset = env.mount_qpos - nominal_mount_qpos
    mount_log["time"].append(float(info["time"]))
    mount_log["step"].append(int(disturbance_step))
    mount_log["raw_offset"].append(np.asarray(raw_offset, dtype=np.float64).copy())
    mount_log["target_offset"].append(np.asarray(target_offset, dtype=np.float64).copy())
    mount_log["target_velocity"].append(np.asarray(target_velocity, dtype=np.float64).copy())
    mount_log["actual_offset"].append(actual_offset.copy())
    mount_log["tracking_error"].append(actual_offset - target_offset)


def plot_eef_wrench_log(wrench_log, output_path=None, show=False):
    if not wrench_log["time"]:
        print("No EEF wrench samples were recorded; skip wrench plot.")
        return
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skip wrench plot.")
        return

    time = np.asarray(wrench_log["time"], dtype=np.float64)
    phase = np.asarray(wrench_log["phase"], dtype=object)
    wrench = np.asarray(wrench_log["wrench_world"], dtype=np.float64)
    component_names = ("Fx", "Fy", "Fz", "Mx", "My", "Mz")

    fig, axes = plt.subplots(2, 2, figsize=(14, 7), sharex=True)
    for robot_id in range(2):
        force_ax = axes[robot_id, 0]
        torque_ax = axes[robot_id, 1]
        for axis_id in range(3):
            force_ax.plot(time, wrench[:, robot_id, axis_id], label=component_names[axis_id])
            torque_ax.plot(time, wrench[:, robot_id, axis_id + 3], label=component_names[axis_id + 3])
        force_ax.set_ylabel(f"robot {robot_id + 1}\nforce (N)")
        torque_ax.set_ylabel(f"robot {robot_id + 1}\ntorque (N*m)")
        force_ax.grid(True, alpha=0.3)
        torque_ax.grid(True, alpha=0.3)

    for phase_name in dict.fromkeys(phase):
        indices = np.flatnonzero(phase == phase_name)
        if indices.size == 0:
            continue
        phase_time = time[indices[0]]
        for ax in axes.ravel():
            ax.axvline(phase_time, color="k", alpha=0.12, linewidth=0.8)
            ax.text(phase_time, 0.98, str(phase_name), transform=ax.get_xaxis_transform(), rotation=90, va="top", fontsize=7)

    axes[0, 0].legend(loc="upper right")
    axes[0, 1].legend(loc="upper right")
    axes[1, 0].set_xlabel("time (s)")
    axes[1, 1].set_xlabel("time (s)")
    fig.suptitle("Dual end-effector wrench in world frame")
    fig.tight_layout()

    if output_path:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_file, dpi=160)
        print(f"Saved dual EEF wrench plot to {output_file}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_internal_wrench_log(
    internal_wrench_log,
    output_path=None,
    show=False,
    wrench_key=None,
    frame_label=None,
):
    if not internal_wrench_log["time"]:
        print("No internal wrench samples were recorded; skip internal wrench plot.")
        return
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skip internal wrench plot.")
        return

    time = np.asarray(internal_wrench_log["time"], dtype=np.float64)
    phase = np.asarray(internal_wrench_log["phase"], dtype=object)
    internal_wrench_key = (
        wrench_key
        if wrench_key is not None
        else "internal_wrench_ee_local" if "internal_wrench_ee_local" in internal_wrench_log else "internal_wrench_world"
    )
    if internal_wrench_key not in internal_wrench_log:
        print(f"No {internal_wrench_key} samples were recorded; skip internal wrench plot.")
        return
    internal_wrench = np.asarray(internal_wrench_log[internal_wrench_key], dtype=np.float64)
    sources = internal_wrench_log.get("grasp_matrix_source", [])
    source_text = str(sources[-1]) if sources else "unknown"
    if frame_label is None:
        frame_label = "EEF local" if internal_wrench_key.endswith("_local") else "world"
    suffix = "local" if "local" in frame_label.lower() else "world"
    component_names = tuple(f"{name}_{suffix}" for name in ("Fx", "Fy", "Fz", "Mx", "My", "Mz"))

    fig, axes = plt.subplots(2, 2, figsize=(14, 7), sharex=True)
    for robot_id in range(2):
        force_ax = axes[robot_id, 0]
        torque_ax = axes[robot_id, 1]
        for axis_id in range(3):
            force_ax.plot(time, internal_wrench[:, robot_id, axis_id], label=component_names[axis_id])
            torque_ax.plot(time, internal_wrench[:, robot_id, axis_id + 3], label=component_names[axis_id + 3])
        force_ax.set_ylabel(f"robot {robot_id + 1}\ninternal force (N)")
        torque_ax.set_ylabel(f"robot {robot_id + 1}\ninternal torque (N*m)")
        force_ax.grid(True, alpha=0.3)
        torque_ax.grid(True, alpha=0.3)

    for phase_name in dict.fromkeys(phase):
        indices = np.flatnonzero(phase == phase_name)
        if indices.size == 0:
            continue
        phase_time = time[indices[0]]
        for ax in axes.ravel():
            ax.axvline(phase_time, color="k", alpha=0.12, linewidth=0.8)
            ax.text(phase_time, 0.98, str(phase_name), transform=ax.get_xaxis_transform(), rotation=90, va="top", fontsize=7)

    axes[0, 0].legend(loc="upper right")
    axes[0, 1].legend(loc="upper right")
    axes[1, 0].set_xlabel("time (s)")
    axes[1, 1].set_xlabel("time (s)")
    fig.suptitle(f"Load-allocation residual internal wrench from {source_text} local G blocks in {frame_label} frame")
    fig.tight_layout()

    if output_path:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_file, dpi=160)
        print(f"Saved load-allocation residual internal wrench plot to {output_file}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def summarize_load_distribution_log(internal_wrench_log):
    if not internal_wrench_log["time"] or "F_E_ee_world" not in internal_wrench_log:
        print("No load-distribution samples were recorded; skip F_E_ee diagnostics.")
        return

    F_E_ee_world = np.asarray(internal_wrench_log["F_E_ee_world"], dtype=np.float64)
    if F_E_ee_world.ndim != 3 or F_E_ee_world.shape[1:] != (2, 6):
        print(f"Unexpected F_E_ee_world shape {F_E_ee_world.shape}; skip F_E_ee diagnostics.")
        return

    finite_mask = np.isfinite(F_E_ee_world).all(axis=(1, 2))
    success = np.asarray(
        internal_wrench_log.get("load_distribution_success", np.zeros(F_E_ee_world.shape[0], dtype=bool)),
        dtype=bool,
    )
    success_mask = finite_mask & success
    total_count = int(F_E_ee_world.shape[0])
    finite_count = int(np.count_nonzero(finite_mask))
    success_count = int(np.count_nonzero(success_mask))
    print(
        "QP load distribution F_E_ee diagnostics: "
        f"samples={total_count}, finite={finite_count}, success={success_count}, "
        f"success_rate={success_count / max(finite_count, 1):.3f}"
    )

    balance_error = np.asarray(
        internal_wrench_log.get("load_distribution_balance_error", np.full(total_count, np.nan)),
        dtype=np.float64,
    )
    bounds_violation = np.asarray(
        internal_wrench_log.get("load_distribution_bounds_violation", np.full(total_count, np.nan)),
        dtype=np.float64,
    )
    if np.isfinite(balance_error).any():
        print(f"  max balance error: {np.nanmax(balance_error):.6e}")
    if np.isfinite(bounds_violation).any():
        print(f"  max bounds violation: {np.nanmax(bounds_violation):.6e}")

    if not success_mask.any():
        return

    F_success = F_E_ee_world[success_mask]
    force_norm = np.linalg.norm(F_success[:, :, :3], axis=2)
    torque_norm = np.linalg.norm(F_success[:, :, 3:6], axis=2)
    max_abs_component = np.nanmax(np.abs(F_success), axis=0)
    for robot_id in range(2):
        print(
            f"  robot {robot_id + 1} F_E_ee_world force_norm "
            f"[min, max]=[{np.nanmin(force_norm[:, robot_id]):.6f}, {np.nanmax(force_norm[:, robot_id]):.6f}] N, "
            f"torque_norm [min, max]=[{np.nanmin(torque_norm[:, robot_id]):.6f}, {np.nanmax(torque_norm[:, robot_id]):.6f}] N*m, "
            f"max_abs_components={max_abs_component[robot_id]}"
        )


def plot_load_distribution_log(internal_wrench_log, output_path=None, show=False):
    if not internal_wrench_log["time"] or "F_E_ee_world" not in internal_wrench_log:
        print("No load-distribution samples were recorded; skip F_E_ee plot.")
        return
    summarize_load_distribution_log(internal_wrench_log)
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skip F_E_ee plot.")
        return

    time = np.asarray(internal_wrench_log["time"], dtype=np.float64)
    phase = np.asarray(internal_wrench_log["phase"], dtype=object)
    F_E_ee_world = np.asarray(internal_wrench_log["F_E_ee_world"], dtype=np.float64)
    component_names = ("Fx", "Fy", "Fz", "Mx", "My", "Mz")

    fig, axes = plt.subplots(2, 2, figsize=(14, 7), sharex=True)
    for robot_id in range(2):
        force_ax = axes[robot_id, 0]
        torque_ax = axes[robot_id, 1]
        for axis_id in range(3):
            force_ax.plot(time, F_E_ee_world[:, robot_id, axis_id], label=component_names[axis_id])
            torque_ax.plot(time, F_E_ee_world[:, robot_id, axis_id + 3], label=component_names[axis_id + 3])
        force_ax.set_ylabel(f"robot {robot_id + 1}\nF_E force (N)")
        torque_ax.set_ylabel(f"robot {robot_id + 1}\nF_E torque (N*m)")
        force_ax.grid(True, alpha=0.3)
        torque_ax.grid(True, alpha=0.3)

    for phase_name in dict.fromkeys(phase):
        indices = np.flatnonzero(phase == phase_name)
        if indices.size == 0:
            continue
        phase_time = time[indices[0]]
        for ax in axes.ravel():
            ax.axvline(phase_time, color="k", alpha=0.12, linewidth=0.8)
            ax.text(phase_time, 0.98, str(phase_name), transform=ax.get_xaxis_transform(), rotation=90, va="top", fontsize=7)

    axes[0, 0].legend(loc="upper right")
    axes[0, 1].legend(loc="upper right")
    axes[1, 0].set_xlabel("time (s)")
    axes[1, 1].set_xlabel("time (s)")
    fig.suptitle("QP load distribution: expected EEF wrench F_E_ee_world")
    fig.tight_layout()

    if output_path:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_file, dpi=160)
        print(f"Saved load-distribution F_E_ee plot to {output_file}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def summarize_qs_object_parameter_log(internal_wrench_log):
    condition_records = internal_wrench_log.get("qs_condition_ok", [])
    if not condition_records:
        print("No quasi-static estimator condition diagnostics were recorded.")
        return

    condition_names = (
        "grasp_ready",
        "external_contact_free",
        "linear_velocity",
        "linear_acceleration",
        "angular_velocity",
        "wrench_step",
    )
    counts = {
        name: int(sum(bool(record.get(name, False)) for record in condition_records))
        for name in condition_names
    }
    total = len(condition_records)
    grasp_ready_count = counts["grasp_ready"]
    updated_count = int(np.count_nonzero(internal_wrench_log.get("qs_updated", [])))
    window_values = np.asarray(internal_wrench_log.get("qs_window_size", []), dtype=np.int64)
    print(
        "QS estimator diagnostics: "
        f"samples={total}, grasp_ready={grasp_ready_count}, updates={updated_count}, "
        f"quasi_static={int(np.count_nonzero(internal_wrench_log.get('qs_is_quasi_static', [])))}, "
        f"max_window={int(np.max(window_values)) if window_values.size else 0}"
    )
    mass_est = np.asarray(internal_wrench_log.get("object_mass_est", []), dtype=np.float64)
    mass_true = np.asarray(internal_wrench_log.get("object_mass_true", []), dtype=np.float64)
    com_est = np.asarray(internal_wrench_log.get("object_com_from_ref_world_est", []), dtype=np.float64)
    com_true = np.asarray(internal_wrench_log.get("object_com_from_ref_world_true", []), dtype=np.float64)
    if mass_est.size and mass_true.size and com_est.size and com_true.size:
        print(
            f"  final mass estimate/true={mass_est[-1]:.9f}/{mass_true[-1]:.9f} kg, "
            f"COM estimate/true={com_est[-1]}/{com_true[-1]}"
        )
    messages = Counter(
        message
        for message, condition_record in zip(
            internal_wrench_log.get("qs_message", []),
            condition_records,
        )
        if bool(condition_record.get("grasp_ready", False))
    )
    for message, count in messages.most_common(4):
        print(f"  result: {message!r} count={count}")
    wrench_lpf = np.asarray(internal_wrench_log.get("qs_wrench_lpf", []), dtype=np.float64)
    if wrench_lpf.ndim == 2 and wrench_lpf.shape[1] == 6 and grasp_ready_count:
        grasp_mask = np.asarray([
            bool(record.get("grasp_ready", False)) for record in condition_records
        ], dtype=bool)
        grasp_wrench = wrench_lpf[grasp_mask]
        print(f"  final filtered object-reference wrench={grasp_wrench[-1]}")
    for key in ("F_ee_sensor_world", "F_tool_ee_world", "F_ee_meas_world"):
        values = np.asarray(internal_wrench_log.get(key, []), dtype=np.float64)
        if values.ndim == 3 and values.shape[1:] == (2, 6):
            print(f"  final {key}={values[-1]}")
    for name in condition_names[1:]:
        passed_while_grasped = int(sum(
            bool(record.get("grasp_ready", False)) and bool(record.get(name, False))
            for record in condition_records
        ))
        values = np.asarray([
            float(value_record.get(name, np.nan))
            for value_record, condition_record in zip(
                internal_wrench_log.get("qs_condition_values", []),
                condition_records,
            )
            if bool(condition_record.get("grasp_ready", False))
        ], dtype=np.float64)
        values = values[np.isfinite(values)]
        value_summary = ""
        if values.size:
            quantiles = np.quantile(values, [0.5, 0.9, 0.99])
            value_summary = (
                f" values[p50,p90,p99,max]="
                f"[{quantiles[0]:.6g},{quantiles[1]:.6g},"
                f"{quantiles[2]:.6g},{np.max(values):.6g}]"
            )
        print(
            f"  {name}: pass={passed_while_grasped}/{max(grasp_ready_count, 1)} "
            f"fail={max(grasp_ready_count - passed_while_grasped, 0)}{value_summary}"
        )


def plot_qs_object_parameter_log(internal_wrench_log, output_path=None, show=False):
    if not internal_wrench_log["time"] or "object_mass_est" not in internal_wrench_log:
        print("No quasi-static object parameter samples were recorded; skip m/r_c plot.")
        return
    summarize_qs_object_parameter_log(internal_wrench_log)
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skip quasi-static object parameter plot.")
        return

    time = np.asarray(internal_wrench_log["time"], dtype=np.float64)
    phase = np.asarray(internal_wrench_log["phase"], dtype=object)
    mass_est = np.asarray(internal_wrench_log["object_mass_est"], dtype=np.float64)
    mass_true = np.asarray(internal_wrench_log["object_mass_true"], dtype=np.float64)
    com_est = np.asarray(internal_wrench_log["object_com_from_ref_world_est"], dtype=np.float64)
    com_true = np.asarray(internal_wrench_log["object_com_from_ref_world_true"], dtype=np.float64)
    is_qs = np.asarray(internal_wrench_log.get("qs_is_quasi_static", []), dtype=bool)
    updated = np.asarray(internal_wrench_log.get("qs_updated", []), dtype=bool)
    window_cleared = np.asarray(internal_wrench_log.get("qs_window_cleared", []), dtype=bool)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(time, mass_est, label="m_est")
    axes[0].plot(time, mass_true, "--", label="m_true")
    axes[0].set_ylabel("mass (kg)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best", fontsize=8)

    labels = ("r_c,x", "r_c,y", "r_c,z")
    for axis_id, label in enumerate(labels):
        axes[1].plot(time, com_est[:, axis_id], label=f"{label}_est")
        axes[1].plot(time, com_true[:, axis_id], "--", label=f"{label}_true")
    axes[1].set_ylabel("COM offset from ref (m)")
    axes[1].set_xlabel("time (s)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best", fontsize=8, ncol=3)

    if is_qs.size == time.size and np.any(is_qs):
        axes[0].scatter(time[is_qs], mass_est[is_qs], s=8, color="tab:green", alpha=0.35, label=None)
        axes[1].scatter(time[is_qs], com_est[is_qs, 0], s=8, color="tab:green", alpha=0.35, label=None)
    if updated.size == time.size and np.any(updated):
        axes[0].scatter(time[updated], mass_est[updated], s=18, color="tab:red", marker="x", alpha=0.8, label=None)
        axes[1].scatter(time[updated], com_est[updated, 0], s=18, color="tab:red", marker="x", alpha=0.8, label=None)
    if window_cleared.size == time.size and np.any(window_cleared):
        clear_events = window_cleared.copy()
        clear_events[1:] &= ~window_cleared[:-1]
        for clear_time in time[clear_events]:
            for ax in axes:
                ax.axvline(clear_time, color="tab:purple", alpha=0.35, linewidth=1.0)

    for phase_name in dict.fromkeys(phase):
        indices = np.flatnonzero(phase == phase_name)
        if indices.size == 0:
            continue
        phase_time = time[indices[0]]
        for ax in axes:
            ax.axvline(phase_time, color="k", alpha=0.12, linewidth=0.8)
            ax.text(phase_time, 0.98, str(phase_name), transform=ax.get_xaxis_transform(), rotation=90, va="top", fontsize=7)

    fig.suptitle("Quasi-static object parameter estimates: mass and COM offset")
    fig.tight_layout()

    if output_path:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_file, dpi=160)
        print(f"Saved quasi-static object parameter plot to {output_file}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_xir_estimation_log(xir_log, output_path=None, show=False):
    if not xir_log["time"]:
        print("No x_i,r estimate samples were recorded; skip x_i,r plot.")
        return
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skip x_i,r plot.")
        return

    time = np.asarray(xir_log["time"], dtype=np.float64)
    phase = np.asarray(xir_log["phase"], dtype=object)
    error = np.asarray(xir_log["xir_error_world"], dtype=np.float64)
    pos_names = ("dx", "dy", "dz")
    rot_names = ("rx", "ry", "rz")

    fig, axes = plt.subplots(2, 2, figsize=(14, 7), sharex=True)
    for robot_id in range(2):
        pos_ax = axes[robot_id, 0]
        rot_ax = axes[robot_id, 1]
        for axis_id, name in enumerate(pos_names):
            pos_ax.plot(time, error[:, robot_id, axis_id], label=name)
        for axis_id, name in enumerate(rot_names):
            rot_ax.plot(time, error[:, robot_id, axis_id + 3], label=name)
        pos_ax.set_ylabel(f"robot {robot_id + 1}\npos err (m)")
        rot_ax.set_ylabel(f"robot {robot_id + 1}\nrot err (rad)")
        pos_ax.grid(True, alpha=0.3)
        rot_ax.grid(True, alpha=0.3)

    for phase_name in dict.fromkeys(phase):
        indices = np.flatnonzero(phase == phase_name)
        if indices.size == 0:
            continue
        phase_time = time[indices[0]]
        for ax in axes.ravel():
            ax.axvline(phase_time, color="k", alpha=0.12, linewidth=0.8)
            ax.text(phase_time, 0.98, str(phase_name), transform=ax.get_xaxis_transform(), rotation=90, va="top", fontsize=7)

    axes[0, 0].legend(loc="upper right")
    axes[0, 1].legend(loc="upper right")
    axes[1, 0].set_xlabel("time (s)")
    axes[1, 1].set_xlabel("time (s)")
    fig.suptitle("Paper-style x_i,r estimate error: x_i,r_hat - xr_real")
    fig.tight_layout()

    if output_path:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_file, dpi=160)
        print(f"Saved x_i,r estimation error plot to {output_file}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_xd_estimation_log(xd_log, output_path=None, show=False):
    if not xd_log["time"]:
        print("No x_i,d estimate samples were recorded; skip x_i,d plot.")
        return
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skip x_i,d plot.")
        return

    time = np.asarray(xd_log["time"], dtype=np.float64)
    phase = np.asarray(xd_log["phase"], dtype=object)
    pose_error = np.asarray(xd_log["xd_error_world"], dtype=np.float64)
    twist_error = np.asarray(xd_log["dxd_error_world"], dtype=np.float64)
    acc_error = np.asarray(xd_log["ddxd_error_world"], dtype=np.float64)

    fig, axes = plt.subplots(3, 2, figsize=(14, 9), sharex=True)
    for robot_id in range(2):
        pose_ax = axes[0, robot_id]
        twist_ax = axes[1, robot_id]
        acc_ax = axes[2, robot_id]

        pose_ax.plot(time, np.linalg.norm(pose_error[:, robot_id, :3], axis=1), label="pos norm")
        pose_ax.plot(time, np.linalg.norm(pose_error[:, robot_id, 3:6], axis=1), label="rot norm")
        twist_ax.plot(time, np.linalg.norm(twist_error[:, robot_id, :3], axis=1), label="linear norm")
        twist_ax.plot(time, np.linalg.norm(twist_error[:, robot_id, 3:6], axis=1), label="angular norm")
        acc_ax.plot(time, np.linalg.norm(acc_error[:, robot_id, :3], axis=1), label="linear acc norm")
        acc_ax.plot(time, np.linalg.norm(acc_error[:, robot_id, 3:6], axis=1), label="angular acc norm")

        pose_ax.set_ylabel(f"robot {robot_id + 1}\npose err")
        twist_ax.set_ylabel(f"robot {robot_id + 1}\ntwist err")
        acc_ax.set_ylabel(f"robot {robot_id + 1}\nacc err")
        for ax in (pose_ax, twist_ax, acc_ax):
            ax.grid(True, alpha=0.3)

    for phase_name in dict.fromkeys(phase):
        indices = np.flatnonzero(phase == phase_name)
        if indices.size == 0:
            continue
        phase_time = time[indices[0]]
        for ax in axes.ravel():
            ax.axvline(phase_time, color="k", alpha=0.12, linewidth=0.8)
            ax.text(phase_time, 0.98, str(phase_name), transform=ax.get_xaxis_transform(), rotation=90, va="top", fontsize=7)

    for ax in axes.ravel():
        ax.legend(loc="upper right")
    axes[2, 0].set_xlabel("time (s)")
    axes[2, 1].set_xlabel("time (s)")
    fig.suptitle("Paper-style x_i,d third-order estimate errors")
    fig.tight_layout()

    if output_path:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_file, dpi=160)
        print(f"Saved x_i,d third-order estimation error plot to {output_file}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_mount_disturbance_log(mount_log, output_path=None, show=False):
    if not mount_log["time"]:
        print("No mount disturbance samples were recorded; skip mount disturbance plot.")
        return
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skip mount disturbance plot.")
        return

    time = np.asarray(mount_log["time"], dtype=np.float64)
    raw = np.asarray(mount_log.get("raw_offset", mount_log["target_offset"]), dtype=np.float64)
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
            trans_ax.plot(time, raw[:, robot_id, axis_id], color=f"C{axis_id}", alpha=0.25, linewidth=0.7, label=f"{name} raw road")
            trans_ax.plot(time, target[:, robot_id, axis_id], "--", color=f"C{axis_id}", label=f"{name} filtered ref")
            trans_ax.plot(time, actual[:, robot_id, axis_id], label=f"{name} actual")
        trans_ax.set_title(f"{robot_name} mount translation disturbance")
        trans_ax.set_ylabel("translation (m)")
        trans_ax.grid(True, alpha=0.3)
        trans_ax.legend(loc="best", fontsize=8)

        for axis_id, name in enumerate(rot_names, start=3):
            color = f"C{axis_id - 3}"
            rot_ax.plot(time, raw[:, robot_id, axis_id], color=color, alpha=0.25, linewidth=0.7, label=f"{name} raw road")
            rot_ax.plot(time, target[:, robot_id, axis_id], "--", color=color, label=f"{name} filtered ref")
            rot_ax.plot(time, actual[:, robot_id, axis_id], label=f"{name} actual")
        rot_ax.set_title(f"{robot_name} mount rotation disturbance")
        rot_ax.set_ylabel("rotation (rad)")
        rot_ax.grid(True, alpha=0.3)
        rot_ax.legend(loc="best", fontsize=8)

        trans_err = np.linalg.norm(error[:, robot_id, :3], axis=1)
        rot_err = np.linalg.norm(error[:, robot_id, 3:6], axis=1)
        err_ax.plot(time, trans_err, label="translation error norm")
        err_ax.plot(time, rot_err, label="rotation error norm")
        err_ax.set_title(f"{robot_name} suspension isolation deflection")
        err_ax.set_ylabel("error norm")
        err_ax.set_xlabel("time (s)")
        err_ax.grid(True, alpha=0.3)
        err_ax.legend(loc="best", fontsize=8)

    fig.suptitle("Road disturbance, filtered suspension reference, and dynamic mount response")
    fig.tight_layout()

    if output_path:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_file, dpi=160)
        print(f"Saved mount disturbance plot to {output_file}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def summarize_mount_disturbance(mount_log, args):
    summary = {
        "application": "filtered_suspension_base_excitation",
        "direct_qpos_overwrite": False,
        "mode": args.disturbance_mode,
        "white_noise_lpf_cutoff_hz": float(args.white_noise_lpf_cutoff_hz),
        "white_noise_lpf_order": int(args.white_noise_lpf_order),
        "sample_count": len(mount_log["time"]),
    }
    if not mount_log["time"]:
        return summary

    raw = np.asarray(mount_log["raw_offset"], dtype=np.float64)
    filtered = np.asarray(mount_log["target_offset"], dtype=np.float64)
    actual = np.asarray(mount_log["actual_offset"], dtype=np.float64)
    raw_rms = np.sqrt(np.mean(np.square(raw), axis=(0, 1)))
    filtered_rms = np.sqrt(np.mean(np.square(filtered), axis=(0, 1)))
    actual_rms = np.sqrt(np.mean(np.square(actual), axis=(0, 1)))
    attenuation = np.divide(
        filtered_rms,
        raw_rms,
        out=np.zeros_like(filtered_rms),
        where=raw_rms > 1e-12,
    )
    summary.update({
        "axis_order": ["dx", "dy", "dz", "roll", "pitch", "yaw"],
        "raw_road_rms_by_axis": raw_rms.tolist(),
        "filtered_reference_rms_by_axis": filtered_rms.tolist(),
        "actual_mount_rms_by_axis": actual_rms.tolist(),
        "filter_output_to_raw_rms_ratio_by_axis": attenuation.tolist(),
    })
    return summary


def plot_object_tracking_log(object_tracking_log, output_path=None, show=False):
    if not object_tracking_log["time"]:
        print("No object tracking samples were recorded; skip object tracking plot.")
        return
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skip object tracking plot.")
        return

    time = np.asarray(object_tracking_log["time"], dtype=np.float64)
    phase = np.asarray(object_tracking_log["phase"], dtype=object)
    actual = np.asarray(object_tracking_log["object_position"], dtype=np.float64)
    desired = np.asarray(object_tracking_log["desired_position"], dtype=np.float64)
    error = np.asarray(object_tracking_log["position_error"], dtype=np.float64)
    axis_names = ("x", "y", "z")

    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    for axis_id, axis_name in enumerate(axis_names):
        ax = axes[axis_id]
        ax.plot(time, actual[:, axis_id], label=f"{axis_name} actual")
        ax.plot(time, desired[:, axis_id], "--", label=f"{axis_name} desired")
        ax.set_ylabel(f"{axis_name} (m)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)

    error_ax = axes[3]
    for axis_id, axis_name in enumerate(axis_names):
        error_ax.plot(time, error[:, axis_id], label=f"{axis_name} error")
    error_ax.set_ylabel("error (m)")
    error_ax.grid(True, alpha=0.3)
    error_ax.legend(loc="best", fontsize=8, ncol=3)

    for phase_name in dict.fromkeys(phase):
        indices = np.flatnonzero(phase == phase_name)
        if indices.size == 0:
            continue
        phase_time = time[indices[0]]
        for ax in axes:
            ax.axvline(phase_time, color="k", alpha=0.12, linewidth=0.8)
            ax.text(phase_time, 0.98, str(phase_name), transform=ax.get_xaxis_transform(), rotation=90, va="top", fontsize=7)

    axes[-1].set_xlabel("time (s)")
    fig.suptitle("Object position tracking: actual, desired, and error")
    fig.tight_layout()

    if output_path:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_file, dpi=160)
        print(f"Saved object tracking plot to {output_file}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_eef_object_tracking_log(eef_tracking_log, output_path=None, show=False):
    if not eef_tracking_log["time"]:
        print("No EEF x/x_d/x_c samples were recorded; skip EEF object tracking plot.")
        return
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skip EEF object tracking plot.")
        return

    time = np.asarray(eef_tracking_log["time"], dtype=np.float64)
    phase = np.asarray(eef_tracking_log["phase"], dtype=object)
    actual = np.asarray(eef_tracking_log["x"], dtype=np.float64)
    desired = np.asarray(eef_tracking_log["xd"], dtype=np.float64)
    impedance_reference = np.asarray(eef_tracking_log["xc"], dtype=np.float64)
    expected_shape = (time.size, 2, 6)
    if any(values.shape != expected_shape for values in (actual, desired, impedance_reference)):
        print(
            "Unexpected EEF tracking log shape; skip EEF object tracking plot: "
            f"x={actual.shape}, x_d={desired.shape}, x_c={impedance_reference.shape}."
        )
        return

    component_names = ("x", "y", "z", "rx", "ry", "rz")
    component_units = ("m", "m", "m", "rad", "rad", "rad")
    fig, axes = plt.subplots(6, 2, figsize=(14, 16), sharex=True)
    for robot_id in range(2):
        for component_id, (name, unit) in enumerate(zip(component_names, component_units)):
            ax = axes[component_id, robot_id]
            ax.plot(time, actual[:, robot_id, component_id], label="x")
            ax.plot(time, desired[:, robot_id, component_id], "--", label="x_d")
            ax.plot(time, impedance_reference[:, robot_id, component_id], ":", label="x_c")
            ax.set_ylabel(f"{name} ({unit})")
            ax.grid(True, alpha=0.3)
            if component_id == 0:
                ax.set_title(f"robot {robot_id + 1}")

    for phase_name in dict.fromkeys(phase):
        indices = np.flatnonzero(phase == phase_name)
        if indices.size == 0:
            continue
        phase_time = time[indices[0]]
        for ax in axes.ravel():
            ax.axvline(phase_time, color="k", alpha=0.12, linewidth=0.8)
            ax.text(phase_time, 0.98, str(phase_name), transform=ax.get_xaxis_transform(), rotation=90, va="top", fontsize=7)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.97), ncol=3)
    axes[-1, 0].set_xlabel("time (s)")
    axes[-1, 1].set_xlabel("time (s)")
    fig.suptitle("Dual EEF object tracking: actual x, desired x_d, and internal-force impedance x_c", y=0.995)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))

    if output_path:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_file, dpi=160)
        print(f"Saved dual EEF object tracking plot to {output_file}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def format_tracking_info(info, env, desired_poses):
    arm_info = info["control"]["modules"]["arm"]
    if arm_info.get("mode") != "eef_torque":
        return ""
    pose_err = np.vstack([
        pose_delta_6d(desired_poses[robot_id], env.eef_pose[robot_id])
        for robot_id in range(2)
    ])
    smc_surface = []
    wrench_cmd = []
    internal_wrench_feedforward = []
    rbf_wrench = []
    rbf_weight_norm = []
    gain_schedule_alpha = []
    gain_schedule_alpha_raw = []
    softness_alpha = []
    scheduled_kv = []
    scheduled_ks = []
    wrench_saturated = []
    torque_saturated = []
    torque_scaled = []
    torque_limit_scale = []
    torque_limit_ratio_pre_scale = []
    task_term = []
    impedance_wrench = []
    pose_error_low = []
    pose_error_high = []
    torque = []
    posture_torque = []
    posture_error = []
    for robot_id in range(2):
        tracking = arm_info["robots"][f"robot_{robot_id + 1}"]["arm_tracking_state"]
        smc_surface.append(np.linalg.norm(tracking.get("sliding_surface", np.zeros(6))))
        wrench_cmd.append(np.linalg.norm(tracking.get("wrench_cmd", np.zeros(6))))
        internal_wrench_feedforward.append(np.linalg.norm(tracking.get("internal_wrench_feedforward", np.zeros(6))))
        rbf_wrench.append(np.linalg.norm(tracking.get("rbf_wrench", np.zeros(6))))
        rbf_weight_norm.append(float(tracking.get("rbf_weight_norm", 0.0)))
        gain_schedule_alpha.append(float(tracking.get("gain_schedule_alpha", 0.0)))
        gain_schedule_alpha_raw.append(float(tracking.get("gain_schedule_alpha_raw", 0.0)))
        softness_value = tracking.get("softness_alpha")
        softness_alpha.append(np.nan if softness_value is None else float(softness_value))
        scheduled_kv.append(np.asarray(tracking.get("kv", np.zeros(6)), dtype=np.float64))
        scheduled_ks.append(np.asarray(tracking.get("ks", np.zeros(6)), dtype=np.float64))
        wrench_saturated.append(bool(tracking.get("wrench_saturated", False)))
        torque.append(np.linalg.norm(tracking.get("torque", np.zeros(6))))
        torque_saturated.append(bool(tracking.get("torque_saturated", False)))
        torque_scaled.append(bool(tracking.get("torque_scaled", False)))
        torque_limit_scale.append(float(tracking.get("torque_limit_scale", np.nan)))
        torque_ratio = np.asarray(tracking.get("torque_limit_ratio_pre_scale", np.nan), dtype=np.float64).reshape(-1)
        torque_ratio = torque_ratio[np.isfinite(torque_ratio)]
        torque_limit_ratio_pre_scale.append(float(np.max(torque_ratio)) if torque_ratio.size else np.nan)
        task_term.append(np.linalg.norm(tracking.get("task_term", np.zeros(6))))
        impedance_wrench.append(np.linalg.norm(tracking.get("impedance_wrench", np.zeros(6))))
        pose_error_low.append(np.linalg.norm(tracking.get("pose_error_low", np.zeros(6))))
        pose_error_high.append(np.linalg.norm(tracking.get("pose_error_high", np.zeros(6))))
        posture_torque.append(np.linalg.norm(tracking.get("joint_posture_torque", np.zeros(6))))
        posture_error.append(np.linalg.norm(tracking.get("joint_posture_error", np.zeros(6))))
    return (
        f"eef_err_norm={np.linalg.norm(pose_err, axis=1)} "
        f"eef_pos_err={pose_err[:, :3]} "
        f"smc_surface_norm={np.asarray(smc_surface)} "
        f"smc_wrench_cmd_norm={np.asarray(wrench_cmd)} "
        f"ntsmc_internal_wrench_ff_norm={np.asarray(internal_wrench_feedforward)} "
        f"rbf_wrench_norm={np.asarray(rbf_wrench)} "
        f"rbf_weight_norm={np.asarray(rbf_weight_norm)} "
        f"gain_schedule_alpha={np.asarray(gain_schedule_alpha)} "
        f"gain_schedule_alpha_raw={np.asarray(gain_schedule_alpha_raw)} "
        f"softness_alpha={np.asarray(softness_alpha)} "
        f"scheduled_Kv={np.asarray(scheduled_kv)} "
        f"scheduled_Ks={np.asarray(scheduled_ks)} "
        f"wrench_saturated={np.asarray(wrench_saturated)} "
        f"torque_saturated={np.asarray(torque_saturated)} "
        f"torque_scaled={np.asarray(torque_scaled)} "
        f"torque_limit_scale={np.asarray(torque_limit_scale)} "
        f"torque_limit_ratio_pre={np.asarray(torque_limit_ratio_pre_scale)} "
        f"task_term_norm={np.asarray(task_term)} "
        f"inner_impedance_wrench_norm={np.asarray(impedance_wrench)} "
        f"error_low/high_norm={np.asarray(pose_error_low)}/{np.asarray(pose_error_high)} "
        f"arm_torque_norm={np.asarray(torque)} "
        f"posture_torque_norm={np.asarray(posture_torque)} "
        f"posture_error_norm={np.asarray(posture_error)} "
    )


def print_status(global_step, phase_name, phase_step, info, env, desired_poses, extra=""):
    print(
        f"step={global_step:05d} "
        f"phase={phase_name} "
        f"phase_step={phase_step:05d} "
        f"time={info['time']:.3f} "
        f"ncon={info['ncon']} "
        f"grasp_weld_active={env.grasp_weld_active} "
        f"object_xyz={env.object_pose[:3]} "
        f"eef_xyz={env.eef_pose[:, :3]} "
        f"gripper_qpos={env.gripper_qpos} "
        f"{format_tracking_info(info, env, desired_poses)}"
        f"{extra}\n"
    )


def print_joint_status(global_step, phase_name, phase_step, info, env, target_poses=None, extra=""):
    grasp_err_text = ""
    if target_poses is not None:
        pose_err = np.vstack([
            pose_delta_6d(target_poses[robot_id], env.eef_pose[robot_id])
            for robot_id in range(2)
        ])
        grasp_err_text = (
            f"eef_err_norm={np.linalg.norm(pose_err, axis=1)} "
            f"eef_pos_err={pose_err[:, :3]} "
        )
    print(
        f"step={global_step:05d} "
        f"phase={phase_name} "
        f"phase_step={phase_step:05d} "
        f"time={info['time']:.3f} "
        f"ncon={info['ncon']} "
        f"grasp_weld_active={env.grasp_weld_active} "
        f"object_xyz={env.object_pose[:3]} "
        f"eef_xyz={env.eef_pose[:, :3]} "
        f"gripper_qpos={env.gripper_qpos} "
        f"{grasp_err_text}"
        f"{extra}\n"
    )


def make_smc_arm_command(
    env,
    args,
    desired_eef_pose,
    desired_eef_twist,
    desired_eef_acc,
    desired_object_pose=None,
    rbf_update_enabled=True,
):
    """Return an eef_torque arm command for SMC.

    ``xd`` mode sends the desired EEF trajectory directly to SMC.  ``xc`` mode
    first runs each robot's desired EEF trajectory through the internal-force
    impedance layer, then sends the modified reference to SMC.
    """
    desired_eef_pose = np.asarray(desired_eef_pose, dtype=np.float64).reshape(2, 7)
    desired_eef_twist = np.asarray(desired_eef_twist, dtype=np.float64).reshape(2, 6)
    desired_eef_acc = np.asarray(desired_eef_acc, dtype=np.float64).reshape(2, 6)
    weld_closed = has_closed_grasp_weld(env)
    effective_reference_mode = args.smc_reference_mode if weld_closed else "xd"
    adaptive_xc_mode = effective_reference_mode == "adaptive_xc"

    reference_info = {
        "mode": effective_reference_mode,
        "requested_mode": args.smc_reference_mode,
        "weld_closed": weld_closed,
        "desired_eef_pose": desired_eef_pose.copy(),
        "smc_pose": desired_eef_pose.copy(),
        "smc_twist": desired_eef_twist.copy(),
        "smc_acc": desired_eef_acc.copy(),
        "internal_wrench": np.full((2, 6), np.nan, dtype=np.float64),
        "raw_internal_wrench": np.full((2, 6), np.nan, dtype=np.float64),
        "xd_to_xc_norm": np.zeros(2, dtype=np.float64),
        "xd_to_xc_pos_norm": np.zeros(2, dtype=np.float64),
        "xd_to_xc_rot_norm": np.zeros(2, dtype=np.float64),
        "impedance_state": None,
        "internal_wrench_filter_state": None,
        "softness_alpha": np.zeros(2, dtype=np.float64),
        "adaptive_softness": None,
    }

    desired_internal_wrench = coerce_robot_6d_param(args.desired_internal_wrench, "desired_internal_wrench")
    if weld_closed and effective_reference_mode in ("xc", "adaptive_xc"):
        raw_internal_wrench = env.active_internal_wrench_ee_world
        internal_wrench = env.filter_internal_wrench_for_impedance(raw_internal_wrench)
        if adaptive_xc_mode:
            softness_alpha = env.update_adaptive_softness(
                internal_wrench=internal_wrench,
                desired_internal_wrench=desired_internal_wrench,
                desired_object_pose=desired_object_pose,
            )
        else:
            softness_alpha = np.zeros(2, dtype=np.float64)
            for controller in env.internal_force_impedance_controllers:
                controller.set_softness(0.0)
        reference_info["internal_wrench"] = internal_wrench.copy()
        reference_info["raw_internal_wrench"] = raw_internal_wrench.copy()
        reference_info["internal_wrench_filter_state"] = env.internal_wrench_filter_state
        reference_info["softness_alpha"] = softness_alpha.copy()
        reference_info["adaptive_softness"] = env.adaptive_softness_state

    if effective_reference_mode == "mpc":
        # The environment owns the distributed MPC state and performs one
        # non-iterative solve at its configured update period.  The demo still
        # sends the resulting x_c to the unchanged NTSMC+RBF inner loop.
        arm_command = {
            "mode": "mpc_internal_force_impedance",
            "desired_object_pose": desired_object_pose if desired_object_pose is not None else env.xr_real,
            "desired_object_twist": np.zeros(6) if desired_object_pose is None else np.zeros(6),
            "desired_object_acc": np.zeros(6),
            "desired_eef_pose": desired_eef_pose,
            "desired_eef_twist": desired_eef_twist,
            "desired_eef_acc": desired_eef_acc,
            "desired_internal_wrench": desired_internal_wrench,
            "use_si_feedback": True,
        }
        if weld_closed:
            reference_info["raw_internal_wrench"] = env.active_internal_wrench_ee_world.copy()
            reference_info["internal_wrench"] = env.filter_internal_wrench_for_impedance(
                reference_info["raw_internal_wrench"]
            )
            reference_info["internal_wrench_filter_state"] = env.internal_wrench_filter_state
        reference_info["mode"] = "mpc"
        return arm_command, reference_info

    if effective_reference_mode in ("xc", "adaptive_xc"):
        # InternalForceImpedanceController integrates world-frame pose/twist.
        x_c_poses = []
        dx_c_values = []
        ddx_c_values = []
        impedance_states = []
        for robot_id, impedance_controller in enumerate(env.internal_force_impedance_controllers):
            x_c_pose = impedance_controller.update(
                x_ed_pose=desired_eef_pose[robot_id],
                internal_wrench=internal_wrench[robot_id],
                desired_internal_wrench=None if desired_internal_wrench is None else desired_internal_wrench[robot_id],
                dx_ed=desired_eef_twist[robot_id],
                ddx_ed=desired_eef_acc[robot_id],
            )
            x_c_poses.append(x_c_pose)
            dx_c_values.append(impedance_controller.dx_c.copy())
            ddx_c_values.append(impedance_controller.ddx_c.copy())
            impedance_states.append(impedance_controller.state())

        reference_info["smc_pose"] = np.vstack(x_c_poses)
        reference_info["smc_twist"] = np.vstack(dx_c_values)
        reference_info["smc_acc"] = np.vstack(ddx_c_values)
        xd_to_xc_delta = np.vstack([
            pose_delta_6d(reference_info["smc_pose"][robot_id], desired_eef_pose[robot_id])
            for robot_id in range(2)
        ])
        reference_info["xd_to_xc_pos_norm"] = np.linalg.norm(xd_to_xc_delta[:, :3], axis=1)
        reference_info["xd_to_xc_rot_norm"] = np.linalg.norm(xd_to_xc_delta[:, 3:6], axis=1)
        reference_info["xd_to_xc_norm"] = np.linalg.norm(xd_to_xc_delta, axis=1)
        reference_info["impedance_state"] = impedance_states

    arm_command = {
        "mode": "eef_torque",
        "desired_eef_pose": reference_info["smc_pose"],
        "desired_eef_twist": reference_info["smc_twist"],
        "desired_eef_acc": reference_info["smc_acc"],
        "softness_alpha": reference_info["softness_alpha"],
        "rbf_update_enabled": bool(rbf_update_enabled),
    }
    return arm_command, reference_info


def reset_hold_reference_state(env, hold_eef_poses, hold_eef_twists=None):
    """Anchor the impedance reference at a fixed hold target.

    Step transitions with discontinuous desired velocity, such as the periodic
    circle ending before a zero-velocity hold, should not carry the previous
    x_c velocity into the hold phase.
    """
    hold_eef_poses = np.asarray(hold_eef_poses, dtype=np.float64).reshape(2, 7)
    if hold_eef_twists is None:
        hold_eef_twists = np.zeros((2, 6), dtype=np.float64)
    else:
        hold_eef_twists = np.asarray(hold_eef_twists, dtype=np.float64).reshape(2, 6)

    for robot_id, impedance_controller in enumerate(env.internal_force_impedance_controllers):
        impedance_controller.reset(
            x_c_pose=hold_eef_poses[robot_id],
            dx_c=hold_eef_twists[robot_id],
        )
    env.internal_force_si_integral[:] = 0.0
    env.internal_force_si[:] = 0.0
    env.reset_internal_wrench_filter()
    env.reset_adaptive_softness()


def post_weld_gripper_target(env, args, gripper_closed):
    if args.post_weld_gripper_mode == "hold_current":
        return env.gripper_qpos.copy()
    if args.post_weld_gripper_mode == "closed":
        return np.asarray(gripper_closed, dtype=np.float64).reshape(2).copy()
    raise ValueError(f"unsupported post_weld_gripper_mode: {args.post_weld_gripper_mode}")


def run_grasp_weld_ramp_phase(
    env,
    args,
    site_names,
    action,
    gripper_target,
    base_target,
    current_object_target_pose,
    global_step,
    weld_alignment_log,
    wrench_log=None,
    internal_wrench_log=None,
    xir_log=None,
    xd_log=None,
):
    """Activate grasp weld softly and ramp it to the requested solver stiffness."""
    if not args.enable_grasp_weld:
        return global_step

    final_solref = env.model.eq_solref[env.grasp_weld_eq_ids[0]].copy()
    final_solimp = env.model.eq_solimp[env.grasp_weld_eq_ids[0]].copy()
    initial_solref = np.asarray(args.grasp_weld_ramp_initial_solref, dtype=np.float64).reshape(2)
    initial_solimp = expand_grasp_weld_solimp(env, args.grasp_weld_ramp_initial_solimp)
    arm_target = np.vstack([action[3:9], action[13:19]])

    if args.grasp_weld_ramp_steps > 0:
        set_grasp_weld_solver(env, solref=initial_solref, solimp=initial_solimp)
        print(f"Grasp weld ramp initial solref: {env.model.eq_solref[env.grasp_weld_eq_ids]}")
        print(f"Grasp weld ramp initial solimp: {env.model.eq_solimp[env.grasp_weld_eq_ids]}")
    else:
        set_grasp_weld_solver(env, solref=final_solref, solimp=final_solimp)

    env.set_grasp_welds(True)
    record_grasp_site_alignment(weld_alignment_log, env, site_names, "post_weld_activation")

    phase_name = "grasp_weld_ramp"
    last_info = None
    for ramp_step in range(args.grasp_weld_ramp_steps):
        alpha = smoothstep01((ramp_step + 1) / max(1, args.grasp_weld_ramp_steps))
        solref = (1.0 - alpha) * initial_solref + alpha * final_solref
        solimp = (1.0 - alpha) * initial_solimp + alpha * final_solimp
        set_grasp_weld_solver(env, solref=solref, solimp=solimp)

        info = env.step({
            "base": {"mode": "position", "target": base_target},
            "arm": {"mode": "joint", "target": arm_target},
            "gripper": {"mode": "position", "target": gripper_target},
        })
        last_info = info
        append_wrench_samples(
            wrench_log,
            internal_wrench_log,
            phase_name,
            ramp_step,
            info,
            env,
            xir_log=xir_log,
            xd_log=xd_log,
            desired_object_pose=current_object_target_pose,
            use_estimated_grasp_matrix=args.use_observer_estimates_for_control,
            compute_internal_wrench=has_closed_grasp_weld(env),
        )
        if ramp_step < args.verbose_steps or global_step % args.print_interval == 0 or ramp_step == args.grasp_weld_ramp_steps - 1:
            print_joint_status(
                global_step,
                phase_name,
                ramp_step,
                info,
                env,
                target_poses=env.site_poses(site_names),
                extra=(
                    f"weld_ramp_alpha={alpha:.4f} "
                    f"weld_solref={solref} "
                    f"weld_solimp={solimp[:3]} "
                ),
            )
        global_step += 1

    set_grasp_weld_solver(env, solref=final_solref, solimp=final_solimp)
    if args.grasp_weld_ramp_steps > 0:
        print(f"Grasp weld ramp final solref: {env.model.eq_solref[env.grasp_weld_eq_ids]}")
        print(f"Grasp weld ramp final solimp: {env.model.eq_solimp[env.grasp_weld_eq_ids]}")
    record_grasp_site_alignment(weld_alignment_log, env, site_names, "post_weld_ramp")
    return global_step


def run_eef_phase(
    env,
    args,
    phase_name,
    steps,
    start_poses,
    target_poses,
    gripper_target,
    base_target,
    global_step,
    wrench_log=None,
    internal_wrench_log=None,
    object_tracking_log=None,
    eef_tracking_log=None,
    xir_log=None,
    xd_log=None,
    desired_object_start_pose=None,
    desired_object_target_pose=None,
    weld_torque_scale_target=None,
    weld_torque_ramp_steps=0,
):
    weld_torque_scale_start = None
    effective_weld_torque_ramp_steps = 0
    if weld_torque_scale_target is not None:
        weld_torque_scale_target = float(weld_torque_scale_target)
        weld_torque_scale_start = env.grasp_weld_torque_scale.copy()
        effective_weld_torque_ramp_steps = min(max(0, int(weld_torque_ramp_steps)), max(0, int(steps)))
        if effective_weld_torque_ramp_steps == 0:
            env.set_grasp_weld_torque_scale(weld_torque_scale_target, forward=False)
    if steps <= 0:
        return global_step, target_poses.copy(), None
    last_info = None
    for phase_step in range(steps):
        if phase_step < effective_weld_torque_ramp_steps:
            ramp_u = (phase_step + 1) / float(effective_weld_torque_ramp_steps)
            ramp_alpha = smoothstep01(ramp_u)
            ramp_scale = (
                (1.0 - ramp_alpha) * weld_torque_scale_start
                + ramp_alpha * weld_torque_scale_target
            )
            env.set_grasp_weld_torque_scale(float(np.mean(ramp_scale)), forward=False)
        poses, twists, accs = smooth_pose_trajectory(
            start_poses,
            target_poses,
            phase_step,
            steps,
            env.timestep_control,
        )
        desired_object_pose = desired_object_twist = desired_object_acc = None
        if desired_object_start_pose is not None and desired_object_target_pose is not None:
            object_poses, object_twists, object_accs = smooth_pose_trajectory(
                np.asarray(desired_object_start_pose, dtype=np.float64).reshape(1, 7),
                np.asarray(desired_object_target_pose, dtype=np.float64).reshape(1, 7),
                phase_step,
                steps,
                env.timestep_control,
            )
            desired_object_pose = object_poses[0]
            desired_object_twist = object_twists[0]
            desired_object_acc = object_accs[0]
        xd_updated_before_step = False
        command_poses, command_twists, command_accs = poses, twists, accs
        if args.use_observer_estimates_for_control and desired_object_pose is not None:
            env.update_xd_observer(desired_object_pose, desired_object_twist, desired_object_acc)
            xd_updated_before_step = True
            command_poses, command_twists, command_accs = eef_targets_from_estimated_object_trajectory(
                env,
                desired_object_pose,
                poses,
            )
        arm_command, reference_info = make_smc_arm_command(
            env,
            args,
            command_poses,
            command_twists,
            command_accs,
            desired_object_pose=desired_object_pose,
        )

        info = env.step({
            "base": {"mode": "position", "target": base_target},
            "arm": arm_command,
            "gripper": {"mode": "position", "target": gripper_target},
        })
        last_info = info
        if eef_tracking_log is not None:
            append_eef_object_tracking_sample(
                eef_tracking_log,
                phase_name,
                phase_step,
                info,
                env,
                reference_info["desired_eef_pose"],
                reference_info["smc_pose"],
                reference_info=reference_info,
            )
        append_wrench_samples(
            wrench_log,
            internal_wrench_log,
            phase_name,
            phase_step,
            info,
            env,
            object_tracking_log=object_tracking_log,
            xir_log=xir_log,
            xd_log=xd_log,
            desired_object_pose=desired_object_pose,
            desired_object_twist=desired_object_twist,
            desired_object_acc=desired_object_acc,
            update_xd_observer=not xd_updated_before_step,
            use_estimated_grasp_matrix=args.use_observer_estimates_for_control,
            compute_internal_wrench=has_closed_grasp_weld(env),
        )
        if phase_step < args.verbose_steps or global_step % args.print_interval == 0 or phase_step == steps - 1:
            extra = f"smc_reference={reference_info['mode']} requested_smc_reference={reference_info['requested_mode']} "
            if args.use_observer_estimates_for_control:
                extra += f"control_source=estimated_xid eef_est_cmd_err={np.linalg.norm(command_poses[:, :3] - poses[:, :3], axis=1)} "
            if reference_info["mode"] in ("xc", "adaptive_xc"):
                extra += (
                    f"xd_to_xc_pos_norm={reference_info['xd_to_xc_pos_norm']} "
                    f"xd_to_xc_rot_norm={reference_info['xd_to_xc_rot_norm']} "
                    f"xc_pose_limit={impedance_pose_limit_flags(reference_info)} "
                )
            elif reference_info["requested_mode"] in ("xc", "adaptive_xc"):
                extra += "xc_disabled_until_weld=True "
            if weld_torque_scale_target is not None:
                extra += f"weld_torque_scale={env.grasp_weld_torque_scale} "
            print_status(global_step, phase_name, phase_step, info, env, reference_info["smc_pose"], extra=extra)
        global_step += 1
    if weld_torque_scale_target is not None:
        env.set_grasp_weld_torque_scale(weld_torque_scale_target, forward=False)
    return global_step, target_poses.copy(), last_info


def run_object_circle_phase(
    env,
    args,
    phase_name,
    start_eef_poses,
    gripper_target,
    base_target,
    global_step,
    wrench_log=None,
    internal_wrench_log=None,
    object_tracking_log=None,
    eef_tracking_log=None,
    xir_log=None,
    xd_log=None,
):
    if args.step7_steps <= 0:
        return global_step, start_eef_poses.copy(), None, env.object_pose.copy()

    object_center_xyz = env.object_pose[:3].copy()
    object_center_pose = env.object_pose.copy()
    start_eef_poses = np.asarray(start_eef_poses, dtype=np.float64).reshape(2, 7).copy()
    duration = max((args.step7_steps - 1) * env.timestep_control, env.timestep_control)
    last_info = None

    print(f"Step 7 object circle center xyz: {object_center_xyz}")
    print(f"Step 7 circle radius/period: {args.step7_circle_radius}/{args.step7_circle_period}")

    for phase_step in range(args.step7_steps):
        u = np.clip(phase_step * env.timestep_control / duration, 0.0, 1.0)
        time_scale = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
        time_scale_dot = (30.0 * u**2 - 60.0 * u**3 + 30.0 * u**4) / duration
        time_scale_ddot = (60.0 * u - 180.0 * u**2 + 120.0 * u**3) / (duration**2)
        circle_phase = 2.0 * np.pi * time_scale
        circle_phase_dot = 2.0 * np.pi * time_scale_dot
        circle_phase_ddot = 2.0 * np.pi * time_scale_ddot

        offset = np.array([
            0.0,
            args.step7_circle_radius * np.sin(circle_phase),
            args.step7_circle_radius * (1.0 - np.cos(circle_phase)),
        ], dtype=np.float64)
        offset_vel = np.array([
            0.0,
            args.step7_circle_radius * np.cos(circle_phase) * circle_phase_dot,
            args.step7_circle_radius * np.sin(circle_phase) * circle_phase_dot,
        ], dtype=np.float64)
        offset_acc = np.array([
            0.0,
            args.step7_circle_radius * (
                -np.sin(circle_phase) * circle_phase_dot**2
                + np.cos(circle_phase) * circle_phase_ddot
            ),
            args.step7_circle_radius * (
                np.cos(circle_phase) * circle_phase_dot**2
                + np.sin(circle_phase) * circle_phase_ddot
            ),
        ], dtype=np.float64)

        poses = start_eef_poses.copy()
        poses[:, :3] = start_eef_poses[:, :3] + offset
        twists = np.zeros((2, 6), dtype=np.float64)
        accs = np.zeros((2, 6), dtype=np.float64)
        twists[:, :3] = offset_vel
        accs[:, :3] = offset_acc
        object_target_xyz = object_center_xyz + offset
        desired_object_pose = object_center_pose.copy()
        desired_object_pose[:3] = object_target_xyz
        desired_object_twist = np.zeros(6, dtype=np.float64)
        desired_object_acc = np.zeros(6, dtype=np.float64)
        desired_object_twist[:3] = offset_vel
        desired_object_acc[:3] = offset_acc
        xd_updated_before_step = False
        command_poses, command_twists, command_accs = poses, twists, accs
        if args.use_observer_estimates_for_control:
            env.update_xd_observer(desired_object_pose, desired_object_twist, desired_object_acc)
            xd_updated_before_step = True
            command_poses, command_twists, command_accs = eef_targets_from_estimated_object_trajectory(
                env,
                desired_object_pose,
                poses,
            )

        arm_command, reference_info = make_smc_arm_command(
            env,
            args,
            command_poses,
            command_twists,
            command_accs,
            desired_object_pose=desired_object_pose,
        )

        info = env.step({
            "base": {"mode": "position", "target": base_target},
            "arm": arm_command,
            "gripper": {"mode": "position", "target": gripper_target},
        })
        last_info = info
        if eef_tracking_log is not None:
            append_eef_object_tracking_sample(
                eef_tracking_log,
                phase_name,
                phase_step,
                info,
                env,
                reference_info["desired_eef_pose"],
                reference_info["smc_pose"],
                reference_info=reference_info,
            )
        append_wrench_samples(
            wrench_log,
            internal_wrench_log,
            phase_name,
            phase_step,
            info,
            env,
            object_tracking_log=object_tracking_log,
            xir_log=xir_log,
            xd_log=xd_log,
            desired_object_pose=desired_object_pose,
            desired_object_twist=desired_object_twist,
            desired_object_acc=desired_object_acc,
            update_xd_observer=not xd_updated_before_step,
            use_estimated_grasp_matrix=args.use_observer_estimates_for_control,
            compute_internal_wrench=has_closed_grasp_weld(env),
        )

        if phase_step < args.verbose_steps or global_step % args.print_interval == 0 or phase_step == args.step7_steps - 1:
            object_error = env.object_pose[:3] - object_target_xyz
            print_status(
                global_step,
                phase_name,
                phase_step,
                info,
                env,
                reference_info["smc_pose"],
                extra=(
                    f"object_target_xyz={object_target_xyz} "
                    f"object_circle_error={object_error} "
                    f"object_circle_error_norm={np.linalg.norm(object_error)} "
                    f"control_source={'estimated_xid' if args.use_observer_estimates_for_control else 'true_trajectory'} "
                    f"smc_reference={reference_info['mode']} requested_smc_reference={reference_info['requested_mode']} "
                    f"xd_to_xc_pos_norm={reference_info['xd_to_xc_pos_norm']} "
                    f"xd_to_xc_rot_norm={reference_info['xd_to_xc_rot_norm']} "
                    f"xc_pose_limit={impedance_pose_limit_flags(reference_info)} "
                    f"xc_disabled_until_weld={reference_info['requested_mode'] in ('xc', 'adaptive_xc') and reference_info['mode'] not in ('xc', 'adaptive_xc')} "
                ),
            )
        global_step += 1

    return global_step, poses.copy(), last_info, desired_object_pose.copy()


def main():
    args = parse_args()
    config = build_env_config(args)
    rng = np.random.default_rng(args.seed)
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
        env.set_grasp_welds(False)
        configure_grasp_weld_solver(env, args)

        site_names = (args.grasp_site_1, args.grasp_site_2)
        action = env.action.copy()
        base_target = env.base_qpos.copy()
        action[0:3] = base_target[0]
        action[10:13] = base_target[1]
        env.action[0:3] = base_target[0]
        env.action[10:13] = base_target[1]
        gripper_open = env.gripper_qpos.copy()
        gripper_closed = np.array([args.gripper_close_qpos, args.gripper_close_qpos], dtype=np.float64)
        pre_weld_gripper_target = gripper_closed.copy() if args.enable_step3_gripper_close else gripper_open.copy()
        wrench_log = {"time": [], "phase": [], "phase_step": [], "wrench_world": []}
        internal_wrench_log = {
            "time": [],
            "phase": [],
            "phase_step": [],
            "internal_wrench_world": [],
            "internal_wrench_ee_world": [],
            "internal_wrench_ee_local": [],
            "F_ee_meas_world": [],
            "F_ee_meas_local": [],
            "F_ee_sensor_world": [],
            "F_tool_ee_world": [],
            "F_E_ee_world": [],
            "F_E_ee_local": [],
            "F_E_ref_world": [],
            "load_distribution_success": [],
            "load_distribution_balance_error": [],
            "load_distribution_bounds_violation": [],
            "object_mass_est": [],
            "object_mass_true": [],
            "object_com_from_ref_world_est": [],
            "object_com_from_ref_world_true": [],
            "qs_is_quasi_static": [],
            "qs_updated": [],
            "qs_window_size": [],
            "qs_window_cleared": [],
            "qs_message": [],
            "qs_condition_values": [],
            "qs_condition_ok": [],
            "qs_wrench_lpf": [],
            "internal_wrench_lpf_ee_world": [],
            "internal_wrench_lpf_alpha": [],
            "grasp_matrix_source": [],
        }
        xir_log = {"time": [], "phase": [], "phase_step": [], "xr_real": [], "xir_hat": [], "xir_error_world": []}
        xd_log = {
            "time": [],
            "phase": [],
            "phase_step": [],
            "xd_true_pose": [],
            "dxd_true": [],
            "ddxd_true": [],
            "xd_hat": [],
            "dxd_hat": [],
            "ddxd_hat": [],
            "xd_error_world": [],
            "dxd_error_world": [],
            "ddxd_error_world": [],
        }
        mount_disturbance_log = {
            "time": [],
            "step": [],
            "raw_offset": [],
            "target_offset": [],
            "target_velocity": [],
            "actual_offset": [],
            "tracking_error": [],
        }
        weld_alignment_log = {}
        object_tracking_log = {
            "time": [],
            "phase": [],
            "phase_step": [],
            "object_position": [],
            "desired_position": [],
            "position_error": [],
            "pose_error_6d": [],
        }
        eef_tracking_log = {"time": [], "phase": [], "phase_step": [], "x": [], "xd": [], "xc": []}

        print("Action dimension:", env.num_actions)
        print("Action names:")
        for i, name in enumerate(env.joint_names):
            print(f"  {i:02d}: {name}")
        print("Initial object pose [x y z qw qx qy qz]:", env.object_pose)
        print("Base hold target [x y yaw] per robot:", base_target)
        tool_state = env.tool_wrench_compensation_state
        print(f"Tool wrench compensation enabled: {tool_state['enabled']}")
        for robot_id in range(2):
            print(
                f"  robot {robot_id + 1} wrist subtree mass={tool_state['mass'][robot_id]:.9f} kg "
                f"com_from_eef_world={tool_state['com_from_eef_world'][robot_id]} "
                f"bodies={tool_state['body_names'][robot_id]}"
            )
        print(
            "Timing: "
            f"control_dt={env.timestep_control}, "
            f"physics_timestep={env._timestep}, "
            f"micro_steps={env.num_micro_steps}, "
            f"render_period={args.render_period}, "
            f"render_every_steps={env.render_every_steps}"
        )
        print(
            "Task schedule: "
            f"hold={args.hold_steps}, align={args.align_steps}, "
            f"step3_gripper_close={args.enable_step3_gripper_close}, close={args.close_steps}, "
            f"pre_weld_realign={args.pre_weld_realign_steps}, "
            f"weld_ramp={args.grasp_weld_ramp_steps}, "
            f"weld_hold={args.weld_hold_steps}, lift={args.lift_steps}, "
            f"final_hold={args.final_hold_steps}, step7={args.step7_steps}, "
            f"disturbance={args.disturbance_steps}, "
            f"post_disturbance_hold={args.post_disturbance_hold_steps}"
        )
        print("Step controllers:")
        print(f"  Step 1: {DEFAULT_STEP1_CONTROLLER}")
        print(f"  Step 2: {DEFAULT_STEP2_CONTROLLER}")
        print(f"  Step 3: {DEFAULT_STEP3_CONTROLLER}")
        print(f"  Step 4: {DEFAULT_STEP4_CONTROLLER}")
        print(f"  Step 5: {DEFAULT_STEP5_CONTROLLER}")
        print(f"  Step 6: {DEFAULT_STEP6_CONTROLLER}")
        print(f"  Step 7: {DEFAULT_STEP7_CONTROLLER}")
        print(f"  Step 8: {DEFAULT_STEP8_CONTROLLER}")
        print(f"  Step 9: {DEFAULT_STEP9_CONTROLLER}")
        print(f"Grasp target sites: {site_names}")
        print(f"Grasp weld solref override: {args.grasp_weld_solref}")
        print(f"Grasp weld solimp override: {args.grasp_weld_solimp}")
        print(f"Active grasp weld solref: {env.model.eq_solref[env.grasp_weld_eq_ids]}")
        print(f"Active grasp weld solimp: {env.model.eq_solimp[env.grasp_weld_eq_ids]}")
        print(f"Grasp weld ramp steps: {args.grasp_weld_ramp_steps}")
        print(f"Grasp weld ramp initial solref: {args.grasp_weld_ramp_initial_solref}")
        print(f"Grasp weld ramp initial solimp: {args.grasp_weld_ramp_initial_solimp}")
        print(
            "Grasp weld torque scale identification/control: "
            f"{args.grasp_weld_identification_torque_scale}/"
            f"{args.grasp_weld_control_torque_scale}"
        )
        print(f"Post-weld gripper mode: {args.post_weld_gripper_mode}")
        print(f"NTSMC beta: {args.ntsmc_beta}")
        print(f"NTSMC p/q: {args.ntsmc_p}/{args.ntsmc_q}")
        print(f"NTSMC Kv0/DeltaKv: {args.ntsmc_kv}/{args.ntsmc_kv_delta}")
        print(f"NTSMC Ks0/Ks,min: {args.ntsmc_ks}/{args.ntsmc_ks_min}")
        print(f"NTSMC nonsingular twist boundary: {args.ntsmc_nonsingular_twist_boundary}")
        print(f"NTSMC terminal surface boundary: {args.ntsmc_terminal_surface_boundary}")
        print(f"NTSMC gain scheduling enabled: {args.ntsmc_gain_scheduling_enabled}")
        print(f"NTSMC internal-force schedule F_L/F_H: {args.ntsmc_internal_force_low}/{args.ntsmc_internal_force_high}")
        print(f"NTSMC robust gain/uncertainty bound/slope: {args.ntsmc_robust_gain}/{args.ntsmc_uncertainty_upper_bound}/{args.ntsmc_robust_slope}")
        print(f"NTSMC robust boundary soft scale: {args.ntsmc_robust_boundary_soft_scale}")
        print(f"NTSMC RBF centers/range/width: {args.ntsmc_rbf_num_centers}/{args.ntsmc_rbf_center_range}/{args.ntsmc_rbf_width}")
        print(f"NTSMC RBF input scale: {args.ntsmc_rbf_input_scale}")
        print(f"NTSMC RBF adaptation/bias adaptation: {args.ntsmc_rbf_adaptation_gain}/{args.ntsmc_rbf_bias_adaptation_gain}")
        print(f"NTSMC RBF leak/weight_limit: {args.ntsmc_rbf_leak}/{args.ntsmc_rbf_weight_limit}")
        print(f"NTSMC RBF adaptation dead-zone: {args.ntsmc_rbf_adaptation_deadzone}")
        print(f"NTSMC RBF bias adaptation activity threshold: {args.ntsmc_rbf_bias_adaptation_activity_threshold}")
        print(f"NTSMC RBF output limit/enabled/seed: {args.ntsmc_rbf_output_limit}/{args.ntsmc_rbf_enabled}/{args.ntsmc_rbf_seed}")
        print(f"NTSMC wrench limit: {args.ntsmc_wrench_limit}")
        print(f"NTSMC wrench soft scale: {args.ntsmc_wrench_soft_scale}")
        print(f"NTSMC task term limit/soft scale: {args.ntsmc_task_term_limit}/{args.ntsmc_task_term_soft_scale}")
        print(f"NTSMC control mode: {args.ntsmc_control_mode}")
        print(
            "NTSMC tracking/reference-acc filter cutoff: "
            f"{args.ntsmc_tracking_filter_cutoff_hz}/"
            f"{args.ntsmc_reference_acc_filter_cutoff_hz} Hz"
        )
        print(
            "NTSMC inner impedance K/D: "
            f"{args.ntsmc_inner_impedance_stiffness}/"
            f"{args.ntsmc_inner_impedance_damping}"
        )
        print(
            "NTSMC inner impedance K/D soft scale and low-frequency NTSMC scale: "
            f"{args.ntsmc_inner_impedance_soft_stiffness_scale}/"
            f"{args.ntsmc_inner_impedance_soft_damping_scale}/"
            f"{args.ntsmc_low_frequency_soft_scale}"
        )
        print(
            "NTSMC RBF high-frequency gate cutoff/threshold: "
            f"{args.ntsmc_rbf_high_frequency_cutoff_hz} Hz/"
            f"{args.ntsmc_rbf_high_frequency_wrench_threshold}"
        )
        print(
            "NTSMC high-frequency internal-wrench unloading scale: "
            f"{args.ntsmc_high_frequency_wrench_feedback_scale} "
            f"sign={args.ntsmc_high_frequency_wrench_feedback_sign}"
        )
        print(f"NTSMC torque limit: {args.ntsmc_torque_limit}")
        print(f"NTSMC torque limit safety: {args.ntsmc_torque_limit_safety}")
        print(f"NTSMC bias compensation: {args.ntsmc_use_bias_compensation}")
        print(f"NTSMC internal wrench feedforward scale: {args.ntsmc_internal_wrench_feedforward_scale}")
        print(f"NTSMC Dr0 mapping: {args.ntsmc_use_dr0}")
        print(f"NTSMC Dr0 rotational inertia floor: {args.ntsmc_dr0_rotational_inertia_floor}")
        print(f"NTSMC joint posture stiffness: {args.ntsmc_joint_posture_stiffness}")
        print(f"NTSMC joint posture damping: {args.ntsmc_joint_posture_damping}")
        print(f"NTSMC joint posture torque limit: {args.ntsmc_joint_posture_torque_limit}")
        print(f"Internal force impedance mass: {args.internal_force_impedance_mass}")
        print(f"Internal force impedance stiffness: {args.internal_force_impedance_stiffness}")
        print(f"Internal force impedance damping: {args.internal_force_impedance_damping}")
        print(f"Internal force impedance soft stiffness/damping scale: {args.internal_force_impedance_soft_stiffness_scale}/{args.internal_force_impedance_soft_damping_scale}")
        print(f"Desired internal wrench: {args.desired_internal_wrench}")
        print(f"Internal wrench LPF cutoff: {args.internal_wrench_lpf_cutoff_hz} Hz")
        print(f"Internal wrench LPF order: {args.internal_wrench_lpf_order}")
        print(f"QP load distribution alpha_f/alpha_tau: {args.load_distribution_alpha_f}/{args.load_distribution_alpha_tau}")
        print(f"QP F_EE_SAFE_LIMITS: {args.f_ee_safe_limits}")
        print(f"Internal force acceleration limit: {args.internal_force_acceleration_limit}")
        print(f"Internal force velocity limit: {args.internal_force_velocity_limit}")
        print(f"Internal force pose error limit: {args.internal_force_pose_error_limit}")
        print(f"Internal force coupling gain: {args.internal_force_coupling_gain}")
        print(f"Adaptive softness active: {args.smc_reference_mode == 'adaptive_xc'}")
        print(f"Adaptive softness internal wrench scale: {args.adaptive_softness_internal_wrench_scale}")
        print(f"Adaptive softness object pose scale: {args.adaptive_softness_object_pose_scale}")
        print(
            "Adaptive softness alpha_nominal/initial/tau_soft/tau_hard/dwell/envelope_tau: "
            f"{args.adaptive_softness_alpha_nominal}/{args.adaptive_softness_initial_alpha}/"
            f"{args.adaptive_softness_tau_soft}/{args.adaptive_softness_tau_hard}/"
            f"{args.adaptive_softness_force_low_dwell}/{args.adaptive_softness_force_envelope_tau}"
        )
        print(
            "Adaptive softness force thresholds start/full/off and pose thresholds start/full: "
            f"{args.adaptive_softness_force_rise_start}/{args.adaptive_softness_force_rise_full}/"
            f"{args.adaptive_softness_force_recovery_threshold} "
            f"{args.adaptive_softness_pose_rise_start}/{args.adaptive_softness_pose_rise_full}"
        )
        print(f"x_i,r observer enabled: {args.xir_observer_enabled}")
        print(f"x_i,r observer gain mode: {args.xir_observer_gain_mode}")
        print(f"x_i,r observer sign gain: {args.xir_observer_k_sign}")
        print(f"x_i,r observer linear gain: {args.xir_observer_k_linear}")
        print(f"x_i,r observer k3 initial/adaptation/min/max: {args.xir_observer_k3_initial}/{args.xir_observer_k3_adaptation_gain}/{args.xir_observer_k3_min}/{args.xir_observer_k3_max}")
        print(f"x_i,r observer initial error: {args.xir_observer_initial_error}")
        print(f"x_i,d observer enabled: {args.xd_observer_enabled}")
        print(f"x_i,d observer gain mode: {args.xd_observer_gain_mode}")
        print(f"x_i,d observer kx/kv/ka gain: {args.xd_observer_kx_gain}/{args.xd_observer_kv_gain}/{args.xd_observer_ka_gain}")
        print(f"x_i,d observer kx/kv/ka adaptation gain: {args.xd_observer_kx_adaptation_gain}/{args.xd_observer_kv_adaptation_gain}/{args.xd_observer_ka_adaptation_gain}")
        print(f"x_i,d observer gain min/max: {args.xd_observer_gain_min}/{args.xd_observer_gain_max}")
        print(f"x_i,d observer alpha/beta/gamma: {args.xd_observer_alpha}/{args.xd_observer_beta}/{args.xd_observer_gamma}")
        print(f"x_i,d observer initial pose error: {args.xd_observer_initial_pose_error}")
        print(f"x_i,d observer initial twist error: {args.xd_observer_initial_twist_error}")
        print(f"x_i,d observer initial acc error: {args.xd_observer_initial_acc_error}")
        print(f"QS object parameter estimation enabled: {args.qs_object_parameter_estimation_enabled}")
        print(
            "QS thresholds: "
            f"vel={args.qs_vel_thresh}, acc={args.qs_acc_thresh}, "
            f"omega={args.qs_omega_thresh}, wrench_rate={args.qs_wrench_rate_thresh}"
        )
        print(
            "QS estimator: "
            f"wrench_lpf_alpha={args.qs_wrench_lpf_alpha}, "
            f"motion_lpf_alpha={args.qs_motion_lpf_alpha}, "
            f"force_only_com={args.qs_force_only_com_estimation}, "
            f"window={args.qs_estimation_window_size}, "
            f"clear_on_nonstatic={args.qs_clear_window_on_nonstatic}, "
            f"freeze_after_first_update={args.qs_freeze_after_first_update}, "
            f"mass_range=[{args.mass_min}, {args.mass_max}], "
            f"com_range={args.com_min}->{args.com_max}, default_com_z={args.default_com_z_from_ref}"
        )
        print(f"Observer estimates for control: {args.use_observer_estimates_for_control}")
        print(f"Estimated object parameters for load distribution: {args.use_estimated_object_parameters_for_load_distribution}")
        print(f"Tool wrench compensation: {args.tool_wrench_compensation_enabled}")
        mode_description = {
            "xd": "direct x_d tracking",
            "xc": "fixed internal-force impedance x_c tracking",
            "adaptive_xc": "alpha-adaptive internal-force impedance x_c tracking",
            "mpc": "MPC-tuned internal-force impedance x_c tracking",
        }[args.smc_reference_mode]
        print(f"Tracking reference mode: {args.smc_reference_mode} ({mode_description})")
        print(f"Grasp matrix source for control/FI: {'estimated_xir' if args.use_observer_estimates_for_control else 'true_xr'}")
        print("Control flow: IK/joint approach and gripper closure, then SMC after grasp weld.")
        print(f"Max arm joint speed during approach: {args.max_arm_joint_speed} rad/s")
        print(f"IK replan interval during approach: {args.ik_replan_interval} control steps")
        print(f"Step 3 gripper close enabled: {args.enable_step3_gripper_close}")
        print(f"Pre-weld gripper target: {pre_weld_gripper_target}")
        print(f"Step 7 object YOZ circle radius/period: {args.step7_circle_radius}/{args.step7_circle_period}")
        print(f"Dual EEF wrench plot path: {args.wrench_plot_path}")
        print(f"Load-allocation residual internal wrench plot path: {args.internal_wrench_plot_path}")
        print(f"Load-allocation residual internal wrench world-frame plot path: {args.internal_wrench_world_plot_path}")
        print(f"QP load distribution F_E_ee plot path: {args.load_distribution_plot_path}")
        print(f"QS object parameter plot path: {args.qs_object_parameter_plot_path}")
        print(f"x_i,r estimation plot path: {args.xir_estimation_plot_path}")
        print(f"x_i,d estimation plot path: {args.xd_estimation_plot_path}")
        print(f"Object tracking plot path: {args.object_tracking_plot_path}")
        print(f"Dual EEF object tracking plot path: {args.eef_object_tracking_plot_path}")
        print(f"Step 8 mount disturbance mode: {args.disturbance_mode}")
        print(f"Mount position disturbance limits: {args.mount_position_limits}")
        print(f"Sine position disturbance amplitude: {args.sine_disturbance_amplitude}")
        print(f"Sine disturbance frequency: {args.sine_disturbance_frequency} Hz")
        print(f"Sine disturbance phase: {args.sine_disturbance_phase} rad")
        print(f"White-noise position disturbance mean: {args.white_noise_disturbance_mean}")
        print(f"White-noise position disturbance std: {args.white_noise_disturbance_std}")
        print(
            "White-noise chassis low-pass: "
            f"cutoff={args.white_noise_lpf_cutoff_hz} Hz, order={args.white_noise_lpf_order}"
        )
        print("Mount disturbance application: filtered suspension-base excitation (no qpos overwrite)")
        print(f"Mount suspension stiffness: {env.mount_prescription_stiffness}")
        print(f"Mount suspension damping: {env.mount_prescription_damping}")
        print(f"Mount disturbance plot path: {args.mount_disturbance_plot_path}")

        global_step = 0
        current_object_target_pose = env.xr_real.copy()
        env.reset_xd_observer(current_object_target_pose, np.zeros(6), np.zeros(6))

        # Step 1: 保持初始关节目标不动
        phase_name = "joint_hold"
        for hold_step in range(args.hold_steps):
            info = env.step({
                "base": {"mode": "position", "target": base_target},
                "arm": {"mode": "joint", "target": np.vstack([action[3:9], action[13:19]])},
                "gripper": {"mode": "position", "target": gripper_open},
            })
            append_wrench_samples(
                wrench_log,
                internal_wrench_log,
                phase_name,
                hold_step,
                info,
                env,
                xir_log=xir_log,
                xd_log=xd_log,
                desired_object_pose=current_object_target_pose,
                use_estimated_grasp_matrix=args.use_observer_estimates_for_control,
                compute_internal_wrench=has_closed_grasp_weld(env),
            )
            if hold_step < args.verbose_steps or global_step % args.print_interval == 0 or hold_step == args.hold_steps - 1:
                print_joint_status(global_step, phase_name, hold_step, info, env)
            global_step += 1

        # Step 2: 通过IK和关节限速轨迹对齐两个物体抓持点
        phase_name = "ik_align_grasp_sites"
        target_action = action.copy()
        arm_joint_trajectory = []
        trajectory_index = 0
        last_planned_waypoints = 0
        target_poses = env.site_poses(site_names)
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
                last_planned_waypoints = len(arm_joint_trajectory)

            if trajectory_index < len(arm_joint_trajectory):
                action = arm_joint_trajectory[trajectory_index].copy()
                trajectory_index += 1
            else:
                action = target_action.copy()

            info = env.step({
                "base": {"mode": "position", "target": base_target},
                "arm": {"mode": "joint", "target": np.vstack([action[3:9], action[13:19]])},
                "gripper": {"mode": "position", "target": gripper_open},
            })
            append_wrench_samples(
                wrench_log,
                internal_wrench_log,
                phase_name,
                align_step,
                info,
                env,
                xir_log=xir_log,
                xd_log=xd_log,
                desired_object_pose=current_object_target_pose,
                use_estimated_grasp_matrix=args.use_observer_estimates_for_control,
                compute_internal_wrench=has_closed_grasp_weld(env),
            )
            if align_step < args.verbose_steps or global_step % args.print_interval == 0 or align_step == args.align_steps - 1:
                print_joint_status(
                    global_step,
                    phase_name,
                    align_step,
                    info,
                    env,
                    target_poses=target_poses,
                    extra=(
                        f"trajectory_index={trajectory_index}/{last_planned_waypoints} "
                        f"arm_target={np.vstack([action[3:9], action[13:19]])} "
                    ),
                )
            global_step += 1

        # Step 3: 可选。关闭时夹爪保持打开/当前状态，用于隔离“夹爪接触+位置伺服”对weld内力的影响。
        if args.enable_step3_gripper_close:
            phase_name = "joint_close_grippers"
            action[9] = args.gripper_close_qpos
            action[19] = args.gripper_close_qpos
            for close_step in range(args.close_steps):
                info = env.step({
                    "base": {"mode": "position", "target": base_target},
                    "arm": {"mode": "joint", "target": np.vstack([action[3:9], action[13:19]])},
                    "gripper": {"mode": "position", "target": gripper_closed},
                })
                append_wrench_samples(
                    wrench_log,
                    internal_wrench_log,
                    phase_name,
                    close_step,
                    info,
                    env,
                    xir_log=xir_log,
                    xd_log=xd_log,
                    desired_object_pose=current_object_target_pose,
                    use_estimated_grasp_matrix=args.use_observer_estimates_for_control,
                    compute_internal_wrench=has_closed_grasp_weld(env),
                )
                if close_step < args.verbose_steps or global_step % args.print_interval == 0 or close_step == args.close_steps - 1:
                    print_joint_status(global_step, phase_name, close_step, info, env, target_poses=target_poses)
                global_step += 1
            record_grasp_site_alignment(weld_alignment_log, env, site_names, "after_gripper_close")
        else:
            action[9] = pre_weld_gripper_target[0]
            action[19] = pre_weld_gripper_target[1]
            print("Step 3 gripper closing skipped; grippers stay at the pre-weld target.")
            record_grasp_site_alignment(weld_alignment_log, env, site_names, "step3_gripper_close_skipped")

        # Step 3.5: 夹爪闭合后物体/末端可能已经相对滑动；weld前重新对齐两个site，避免激活瞬间产生大闭链残差。
        phase_name = "pre_weld_realign"
        if args.pre_weld_realign_steps > 0:
            target_action = action.copy()
            arm_joint_trajectory = []
            trajectory_index = 0
            last_planned_waypoints = 0
            target_poses = env.site_poses(site_names)
            for realign_step in range(args.pre_weld_realign_steps):
                if realign_step == 0 or realign_step % args.ik_replan_interval == 0:
                    target_poses = env.site_poses(site_names)
                    q_seeds = np.vstack([action[3:9], action[13:19]])
                    target_action = env.compute_eef_pose_action(target_poses, q_seeds=q_seeds)
                    target_action[0:3] = base_target[0]
                    target_action[10:13] = base_target[1]
                    target_action[9] = pre_weld_gripper_target[0]
                    target_action[19] = pre_weld_gripper_target[1]
                    arm_joint_trajectory = make_arm_joint_trajectory(
                        action,
                        target_action,
                        args.max_arm_joint_speed,
                        env.timestep_control,
                    )
                    trajectory_index = 0
                    last_planned_waypoints = len(arm_joint_trajectory)

                if trajectory_index < len(arm_joint_trajectory):
                    action = arm_joint_trajectory[trajectory_index].copy()
                    trajectory_index += 1
                else:
                    action = target_action.copy()

                info = env.step({
                    "base": {"mode": "position", "target": base_target},
                    "arm": {"mode": "joint", "target": np.vstack([action[3:9], action[13:19]])},
                    "gripper": {"mode": "position", "target": pre_weld_gripper_target},
                })
                append_wrench_samples(
                    wrench_log,
                    internal_wrench_log,
                    phase_name,
                    realign_step,
                    info,
                    env,
                    xir_log=xir_log,
                    xd_log=xd_log,
                    desired_object_pose=current_object_target_pose,
                    use_estimated_grasp_matrix=args.use_observer_estimates_for_control,
                    compute_internal_wrench=has_closed_grasp_weld(env),
                )
                if realign_step < args.verbose_steps or global_step % args.print_interval == 0 or realign_step == args.pre_weld_realign_steps - 1:
                    print_joint_status(
                        global_step,
                        phase_name,
                        realign_step,
                        info,
                        env,
                        target_poses=target_poses,
                        extra=(
                            f"trajectory_index={trajectory_index}/{last_planned_waypoints} "
                            f"{format_grasp_site_alignment_error(env, site_names, 'pre_weld_realign')} "
                        ),
                    )
                global_step += 1

        record_grasp_site_alignment(weld_alignment_log, env, site_names, "pre_weld")
        weld_hold_start = env.site_poses(site_names)
        grasp_gripper_target = pre_weld_gripper_target.copy()
        if args.enable_grasp_weld:
            env.set_grasp_weld_torque_scale(args.grasp_weld_identification_torque_scale)
            print(
                "Initial grasp weld torque scale before Step 4 ramp: "
                f"{env.grasp_weld_torque_scale}"
            )
            grasp_gripper_target = post_weld_gripper_target(env, args, gripper_closed)
            print(f"Post-weld gripper target: {grasp_gripper_target}")
            global_step = run_grasp_weld_ramp_phase(
                env,
                args,
                site_names,
                action,
                grasp_gripper_target,
                base_target,
                current_object_target_pose,
                global_step,
                weld_alignment_log,
                wrench_log=wrench_log,
                internal_wrench_log=internal_wrench_log,
                xir_log=xir_log,
                xd_log=xd_log,
            )

        # Step 4: 启用weld后切换到SMC，保持抓取状态
        if args.enable_grasp_weld:
            print(
                "Grasp weld torque scale ramp in Step 4: "
                f"{env.grasp_weld_torque_scale} -> "
                f"{args.grasp_weld_control_torque_scale} over "
                f"{min(args.grasp_weld_control_torque_ramp_steps, args.weld_hold_steps)} steps"
            )
        env.impedance_arm_torque_controllers = make_smc_arm_controllers(env, args)
        env.reset_internal_force_control()
        current_object_target_pose = env.xr_real.copy()
        global_step, current_targets, _ = run_eef_phase(
            env, args, "smc_weld_hold", args.weld_hold_steps,
            weld_hold_start, weld_hold_start.copy(), grasp_gripper_target, base_target, global_step,
            wrench_log=wrench_log,
            internal_wrench_log=internal_wrench_log,
            object_tracking_log=object_tracking_log,
            eef_tracking_log=eef_tracking_log,
            xir_log=xir_log,
            xd_log=xd_log,
            desired_object_start_pose=current_object_target_pose,
            desired_object_target_pose=current_object_target_pose.copy(),
            weld_torque_scale_target=(
                args.grasp_weld_control_torque_scale if args.enable_grasp_weld else None
            ),
            weld_torque_ramp_steps=args.grasp_weld_control_torque_ramp_steps,
        )

        # Step 5: 双臂末端一起向上抬升
        lift_start = current_targets.copy()
        lift_target = lift_start.copy()
        lift_target[:, 2] += args.lift_height
        object_lift_start = current_object_target_pose.copy()
        object_lift_target = object_lift_start.copy()
        object_lift_target[2] += args.lift_height
        global_step, current_targets, _ = run_eef_phase(
            env, args, "smc_lift_object", args.lift_steps,
            lift_start, lift_target, grasp_gripper_target, base_target, global_step,
            wrench_log=wrench_log,
            internal_wrench_log=internal_wrench_log,
            object_tracking_log=object_tracking_log,
            eef_tracking_log=eef_tracking_log,
            xir_log=xir_log,
            xd_log=xd_log,
            desired_object_start_pose=object_lift_start,
            desired_object_target_pose=object_lift_target,
        )
        current_object_target_pose = object_lift_target.copy()

        # Step 6: 抬升后保持
        final_hold_start = current_targets.copy()
        global_step, current_targets, _ = run_eef_phase(
            env, args, "smc_final_hold", args.final_hold_steps,
            final_hold_start, final_hold_start.copy(), grasp_gripper_target, base_target, global_step,
            wrench_log=wrench_log,
            internal_wrench_log=internal_wrench_log,
            object_tracking_log=object_tracking_log,
            eef_tracking_log=eef_tracking_log,
            xir_log=xir_log,
            xd_log=xd_log,
            desired_object_start_pose=current_object_target_pose,
            desired_object_target_pose=current_object_target_pose.copy(),
        )

        if args.enable_grasp_weld:
            qs_state = env.qs_object_parameter_estimation_state
            if (
                args.qs_object_parameter_estimation_enabled
                and args.qs_freeze_after_first_update
                and not bool(qs_state.get("estimation_complete", False))
            ):
                print(
                    "QS estimator did not complete during the lifted hold; "
                    "consider increasing --final-hold-steps."
                )
            print(
                "Grasp weld torque scale held after Step 4: "
                f"{env.grasp_weld_torque_scale}"
            )

        # Step 7: 物体目标在世界YOZ平面走圆轨迹，双末端跟随对应抓取点轨迹
        global_step, current_targets, _, current_object_target_pose = run_object_circle_phase(
            env,
            args,
            "smc_object_yoz_circle",
            current_targets.copy(),
            grasp_gripper_target,
            base_target,
            global_step,
            wrench_log=wrench_log,
            internal_wrench_log=internal_wrench_log,
            object_tracking_log=object_tracking_log,
            eef_tracking_log=eef_tracking_log,
            xir_log=xir_log,
            xd_log=xd_log,
        )

        # Step 8: 以进入阶段时的实际位姿为基准，隔离测试安装座扰动抑制。
        phase_name = "smc_hold_with_mount_position_disturbance"
        env.set_mount_disturbance(np.zeros((2, 6), dtype=np.float64))
        nominal_mount_qpos = env.mount_qpos.copy()
        disturbance_targets = env.eef_pose.copy()
        current_object_target_pose = env.object_pose.copy()
        current_targets = disturbance_targets.copy()
        frozen_rbf_bias = env.freeze_rbf_compensation_as_bias()
        print(f"Step 8 frozen RBF compensation bias: {frozen_rbf_bias}")
        reset_hold_reference_state(env, disturbance_targets)
        mount_disturbance_generator = MountSuspensionDisturbanceGenerator(args, rng)
        for disturbance_step in range(args.disturbance_steps):
            raw_mount_offset, mount_position_offset, mount_reference_velocity = (
                mount_disturbance_generator.sample(disturbance_step)
            )
            env.set_mount_suspension_reference(
                env.mount_qpos_ref + mount_position_offset,
                qvel=mount_reference_velocity,
                forward=False,
            )
            poses = disturbance_targets.copy()
            twists = np.zeros((2, 6), dtype=np.float64)
            accs = np.zeros((2, 6), dtype=np.float64)
            # Step 8 的物体期望位姿固定为进入扰动阶段前的目标，不跟随扰动后的真实物体位姿。
            desired_object_pose = current_object_target_pose.copy()
            desired_object_twist = np.zeros(6, dtype=np.float64)
            desired_object_acc = np.zeros(6, dtype=np.float64)
            xd_updated_before_step = False
            command_poses, command_twists, command_accs = poses, twists, accs
            if args.use_observer_estimates_for_control:
                env.update_xd_observer(desired_object_pose, desired_object_twist, desired_object_acc)
                xd_updated_before_step = True
                command_poses, command_twists, command_accs = eef_targets_from_estimated_object_trajectory(
                    env,
                    desired_object_pose,
                    poses,
                )
            arm_command, reference_info = make_smc_arm_command(
                env,
                args,
                command_poses,
                command_twists,
                command_accs,
                desired_object_pose=desired_object_pose,
                # 基座扰动的未建模动态由RBF在线学习补偿；不在这里加入显式基座动力学前馈。
                rbf_update_enabled=True,
            )

            info = env.step({
                "base": {"mode": "position", "target": base_target},
                "arm": arm_command,
                "gripper": {"mode": "position", "target": grasp_gripper_target},
            })
            append_eef_object_tracking_sample(
                eef_tracking_log,
                phase_name,
                disturbance_step,
                info,
                env,
                reference_info["desired_eef_pose"],
                reference_info["smc_pose"],
                reference_info=reference_info,
            )
            append_wrench_samples(
                wrench_log,
                internal_wrench_log,
                phase_name,
                disturbance_step,
                info,
                env,
                object_tracking_log=object_tracking_log,
                xir_log=xir_log,
                xd_log=xd_log,
                desired_object_pose=desired_object_pose,
                desired_object_twist=desired_object_twist,
                desired_object_acc=desired_object_acc,
                update_xd_observer=not xd_updated_before_step,
                use_estimated_grasp_matrix=args.use_observer_estimates_for_control,
                compute_internal_wrench=has_closed_grasp_weld(env),
            )
            append_mount_disturbance_sample(
                mount_disturbance_log,
                disturbance_step,
                info,
                env,
                nominal_mount_qpos,
                raw_mount_offset,
                mount_position_offset,
                mount_reference_velocity,
            )
            if disturbance_step < args.verbose_steps or global_step % args.print_interval == 0 or disturbance_step == args.disturbance_steps - 1:
                tracking_error = env.mount_qpos - nominal_mount_qpos - mount_position_offset
                print_status(
                    global_step,
                    phase_name,
                    disturbance_step,
                    info,
                    env,
                    reference_info["smc_pose"],
                    extra=(
                        f"mount_target_offset={mount_position_offset} "
                        f"mount_raw_offset={raw_mount_offset} "
                        f"mount_actual_offset={env.mount_qpos - nominal_mount_qpos} "
                        f"mount_tracking_error_norm={np.linalg.norm(tracking_error, axis=1)} "
                        f"control_source={'estimated_xid' if args.use_observer_estimates_for_control else 'true_trajectory'} "
                        f"smc_reference={reference_info['mode']} requested_smc_reference={reference_info['requested_mode']} "
                        f"xd_to_xc_pos_norm={reference_info['xd_to_xc_pos_norm']} "
                        f"xd_to_xc_rot_norm={reference_info['xd_to_xc_rot_norm']} "
                        f"xc_pose_limit={impedance_pose_limit_flags(reference_info)} "
                        f"xc_disabled_until_weld={reference_info['requested_mode'] in ('xc', 'adaptive_xc') and reference_info['mode'] not in ('xc', 'adaptive_xc')} "
                    ),
                )
            global_step += 1

        env.set_mount_disturbance(np.zeros((2, 6), dtype=np.float64))
        if mount_disturbance_log["time"]:
            # 撤去路面扰动后只把悬架基端参考平滑归零，不瞬间重置实际mount状态。
            env.set_mount_suspension_reference(
                env.mount_qpos_ref,
                qvel=np.zeros((2, 6), dtype=np.float64),
                forward=False,
            )

        # Step 9: 扰动结束后继续保持step8的固定物体目标位置
        post_disturbance_hold_start = current_targets.copy()
        reset_hold_reference_state(env, post_disturbance_hold_start)
        global_step, current_targets, _ = run_eef_phase(
            env,
            args,
            "smc_post_disturbance_object_hold",
            args.post_disturbance_hold_steps,
            post_disturbance_hold_start,
            post_disturbance_hold_start.copy(),
            grasp_gripper_target,
            base_target,
            global_step,
            wrench_log=wrench_log,
            internal_wrench_log=internal_wrench_log,
            object_tracking_log=object_tracking_log,
            eef_tracking_log=eef_tracking_log,
            xir_log=xir_log,
            xd_log=xd_log,
            desired_object_start_pose=current_object_target_pose.copy(),
            desired_object_target_pose=current_object_target_pose.copy(),
        )

        plot_eef_wrench_log(wrench_log, output_path=args.wrench_plot_path, show=args.show_wrench_plot)
        plot_internal_wrench_log(
            internal_wrench_log,
            output_path=args.internal_wrench_plot_path,
            show=args.show_wrench_plot,
        )
        plot_internal_wrench_log(
            internal_wrench_log,
            output_path=args.internal_wrench_world_plot_path,
            show=args.show_wrench_plot,
            wrench_key="internal_wrench_ee_world",
            frame_label="world",
        )
        plot_load_distribution_log(
            internal_wrench_log,
            output_path=args.load_distribution_plot_path,
            show=args.show_wrench_plot,
        )
        plot_qs_object_parameter_log(
            internal_wrench_log,
            output_path=args.qs_object_parameter_plot_path,
            show=args.show_wrench_plot,
        )
        plot_xir_estimation_log(
            xir_log,
            output_path=args.xir_estimation_plot_path,
            show=args.show_wrench_plot,
        )
        plot_xd_estimation_log(
            xd_log,
            output_path=args.xd_estimation_plot_path,
            show=args.show_wrench_plot,
        )
        plot_mount_disturbance_log(
            mount_disturbance_log,
            output_path=args.mount_disturbance_plot_path,
            show=args.show_wrench_plot,
        )
        plot_object_tracking_log(
            object_tracking_log,
            output_path=args.object_tracking_plot_path,
            show=args.show_wrench_plot,
        )
        plot_eef_object_tracking_log(
            eef_tracking_log,
            output_path=args.eef_object_tracking_plot_path,
            show=args.show_wrench_plot,
        )
        metrics_summary = summarize_control_metrics(
            object_tracking_log,
            eef_tracking_log,
            internal_wrench_log,
        )
        metrics_summary["mount_disturbance"] = summarize_mount_disturbance(
            mount_disturbance_log,
            args,
        )
        metrics_summary["weld_alignment"] = weld_alignment_log
        metrics_summary["grasp_weld_config"] = {
            "enabled": bool(args.enable_grasp_weld),
            "ramp_steps": int(args.grasp_weld_ramp_steps),
            "target_solref": np.asarray(args.grasp_weld_solref, dtype=np.float64).reshape(-1).tolist(),
            "target_solimp": np.asarray(args.grasp_weld_solimp, dtype=np.float64).reshape(-1).tolist(),
            "ramp_initial_solref": np.asarray(args.grasp_weld_ramp_initial_solref, dtype=np.float64).reshape(-1).tolist(),
            "ramp_initial_solimp": np.asarray(args.grasp_weld_ramp_initial_solimp, dtype=np.float64).reshape(-1).tolist(),
            "post_weld_gripper_mode": args.post_weld_gripper_mode,
            "post_weld_gripper_target": np.asarray(grasp_gripper_target, dtype=np.float64).reshape(-1).tolist(),
            "step3_gripper_close_enabled": bool(args.enable_step3_gripper_close),
            "pre_weld_gripper_target": np.asarray(pre_weld_gripper_target, dtype=np.float64).reshape(-1).tolist(),
        }
        print_control_metrics(metrics_summary)
        if args.metrics_path:
            metrics_path = Path(args.metrics_path)
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            with metrics_path.open("w", encoding="utf-8") as metrics_file:
                json.dump(metrics_summary, metrics_file, indent=2)
            print(f"Saved control metrics to {metrics_path}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
