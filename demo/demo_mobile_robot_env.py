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
DEFAULT_HOLD_STEPS = 200  # 第一阶段保持机械臂和底盘完全不动的控制步数
DEFAULT_ALIGN_STEPS = 1000  # 第二阶段让两个机械臂末端对齐物体抓持点的控制步数
DEFAULT_CLOSE_STEPS = 500  # 第三阶段保持机械臂不动并用夹爪关节角控制抓紧的控制步数
DEFAULT_LIFT_STEPS = 1000  # 第四阶段保持夹爪关节角控制并抬升机械臂末端的控制步数
DEFAULT_DISTURBANCE_STEPS = 1000  # 第五阶段保持末端世界系目标不变并给安装座加位置扰动的控制步数
DEFAULT_LIFT_HEIGHT = 0.1  # 第四阶段目标末端位置相对step3结束位置沿世界z轴上移的距离，单位m
DEFAULT_GRASP_SITE_1 = "grasp_on_object_1"  # 机器人1末端要对齐的 transport_object 抓持点 site 名
DEFAULT_GRASP_SITE_2 = "grasp_on_object_2"  # 机器人2末端要对齐的 transport_object 抓持点 site 名
DEFAULT_GRIPPER_CLOSE_QPOS = -0.91  # 夹爪抓紧时的主动关节角目标，XML关节范围为[-0.91,0]
DEFAULT_ENABLE_GRASP_WELD = True  # step3夹爪闭合后是否启用末端与物体抓持点的刚性weld
DEFAULT_MAX_ARM_JOINT_SPEED = 0.2  # 机械臂关节角速度上限，单位 rad/s，用于限制每个控制步的最大关节角变化
DEFAULT_IK_REPLAN_INTERVAL = 10  # 第二阶段中每隔多少个控制步重新计算一次 IK，1 表示每步重算
DEFAULT_STEP5_IK_REPLAN_INTERVAL = 1  # 第五阶段中每隔多少个控制步根据当前基座扰动重新计算一次 IK
DEFAULT_DISTURBANCE_MODE = "sine"  # 第五阶段安装座扰动模式，可选 none/sine/white_noise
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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from developsuit.envs.env import PiBotEnv
from developsuit.utils.transform_utils import axisangle2quat, normalize_quat_wxyz, quat_multiply


def _float_list(value):
    if value is None:
        return None
    return [float(item) for item in value.split(",") if item.strip()]


def parse_args():
    parser = argparse.ArgumentParser(description="Smoke test for developsuit.envs.env.PiBotEnv.")
    parser.add_argument("--show", action="store_true", default=DEFAULT_SHOW, help="Open the MuJoCo passive viewer.")
    parser.add_argument("--dt", type=float, default=DEFAULT_CONTROL_DT, help="Control timestep.")
    parser.add_argument("--physics-timestep", type=float, default=DEFAULT_PHYSICS_TIMESTEP, help="Override XML physics timestep.")
    parser.add_argument("--xml-path", type=str, default=str(DEFAULT_XML_PATH), help="Path to the mobile_robot.xml file.")
    parser.add_argument("--terrain-collision-mode", choices=("flat", "lunar"), default=DEFAULT_TERRAIN_COLLISION_MODE, help="Use with lunar XML: flat renders hfield over hidden flat contact; lunar collides with the hfield.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed used by env.reset().")
    parser.add_argument("--print-interval", type=int, default=DEFAULT_PRINT_INTERVAL, help="Status print interval in control steps.")
    parser.add_argument("--hold-steps", type=int, default=DEFAULT_HOLD_STEPS, help="Control steps to keep the initial action unchanged.")
    parser.add_argument("--align-steps", type=int, default=DEFAULT_ALIGN_STEPS, help="Control steps to track the object grasp sites with both end-effectors.")
    parser.add_argument("--close-steps", type=int, default=DEFAULT_CLOSE_STEPS, help="Control steps to keep arms still and close both grippers.")
    parser.add_argument("--lift-steps", type=int, default=DEFAULT_LIFT_STEPS, help="Control steps to keep force grasping and lift both end-effectors.")
    parser.add_argument("--disturbance-steps", type=int, default=DEFAULT_DISTURBANCE_STEPS, help="Control steps to hold end-effector poses while applying mount position disturbance.")
    parser.add_argument("--lift-height", type=float, default=DEFAULT_LIFT_HEIGHT, help="World-frame z lift height in meters after force grasping.")
    parser.add_argument("--grasp-site-1", type=str, default=DEFAULT_GRASP_SITE_1, help="Object grasp site tracked by robot 1 end-effector.")
    parser.add_argument("--grasp-site-2", type=str, default=DEFAULT_GRASP_SITE_2, help="Object grasp site tracked by robot 2 end-effector.")
    parser.add_argument("--gripper-close-qpos", type=float, default=DEFAULT_GRIPPER_CLOSE_QPOS, help="Target active gripper joint qpos for direct joint-position grasping.")
    parser.add_argument("--disable-grasp-weld", dest="enable_grasp_weld", action="store_false", default=DEFAULT_ENABLE_GRASP_WELD, help="Do not activate rigid welds between end-effectors and object after step 3.")
    parser.add_argument("--max-arm-joint-speed", type=float, default=DEFAULT_MAX_ARM_JOINT_SPEED, help="Maximum arm joint speed in rad/s for IK target tracking.")
    parser.add_argument("--ik-replan-interval", type=int, default=DEFAULT_IK_REPLAN_INTERVAL, help="Recompute IK every N align control steps; 1 means every step.")
    parser.add_argument("--step5-ik-replan-interval", type=int, default=DEFAULT_STEP5_IK_REPLAN_INTERVAL, help="Recompute IK every N step-5 control steps after applying mount position disturbance.")
    parser.add_argument("--disturbance-mode", type=str, choices=("none", "sine", "white_noise"), default=DEFAULT_DISTURBANCE_MODE, help="Step 5 mount disturbance mode.")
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
    args = parser.parse_args()
    if args.dt <= 0.0:
        parser.error("--dt must be > 0")
    if args.print_interval < 1:
        parser.error("--print-interval must be >= 1")
    if args.hold_steps < 0:
        parser.error("--hold-steps must be >= 0")
    if args.align_steps < 0:
        parser.error("--align-steps must be >= 0")
    if args.close_steps < 0:
        parser.error("--close-steps must be >= 0")
    if args.lift_steps < 0:
        parser.error("--lift-steps must be >= 0")
    if args.disturbance_steps < 0:
        parser.error("--disturbance-steps must be >= 0")
    if args.hold_steps + args.align_steps + args.close_steps + args.lift_steps + args.disturbance_steps < 1:
        parser.error("--hold-steps + --align-steps + --close-steps + --lift-steps + --disturbance-steps must be >= 1")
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
    return config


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

    fig.suptitle("Step 5 prescribed mount position disturbance")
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
            f"lift_steps={args.lift_steps}, "
            f"disturbance_steps={args.disturbance_steps}"
        )
        print(f"Grasp target sites: robot1->{site_names[0]}, robot2->{site_names[1]}")
        print(f"Max arm joint speed: {args.max_arm_joint_speed} rad/s")
        print(f"Gripper close target qpos: {args.gripper_close_qpos} rad")
        print(f"Enable grasp weld after step 3: {args.enable_grasp_weld}")
        print(f"Gripper kp override: {args.gripper_kp}")
        print(f"Gripper damping ratio override: {args.gripper_damping_ratio}")
        print(f"Lift height: {args.lift_height} m")
        print(f"IK replan interval: {args.ik_replan_interval} control steps")
        print(f"Step 5 IK replan interval: {args.step5_ik_replan_interval} control steps")
        print(f"Step 5 position disturbance mode: {args.disturbance_mode}")
        print(f"Sine position disturbance amplitude: {args.sine_disturbance_amplitude}")
        print(f"Sine disturbance frequency: {args.sine_disturbance_frequency} Hz")
        print(f"Sine disturbance phase: {args.sine_disturbance_phase} rad")
        print(f"White-noise position disturbance mean: {args.white_noise_disturbance_mean}")
        print(f"White-noise position disturbance std: {args.white_noise_disturbance_std}")
        print(f"Wrench plot path: {args.wrench_plot_path}")
        print(f"Mount disturbance plot path: {args.mount_disturbance_plot_path}")
        print(f"Show wrench plot: {args.show_wrench_plot}")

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

        if args.enable_grasp_weld:
            env.set_grasp_welds(True)

        # =========================
        # Step 4: 保持夹爪关节角抓紧并沿世界z轴抬升末端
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

        # =========================
        # Step 5: 保持step4结束时的末端世界系目标不变并给安装座加位置扰动
        # =========================
        phase_name = "hold_eef_with_mount_position_disturbance"
        env.set_mount_disturbance(np.zeros((2, 6), dtype=np.float64))
        step5_nominal_mount_qpos = env.mount_qpos.copy()
        step5_target_poses = env.eef_pose.copy()
        step5_target_action = action.copy()

        for disturbance_step in range(args.disturbance_steps):
            mount_position_offset = make_step5_mount_position_offset(args, disturbance_step, rng)
            env.set_mount_qpos(step5_nominal_mount_qpos + mount_position_offset, prescribe=True)
            if disturbance_step == 0 or disturbance_step % args.step5_ik_replan_interval == 0:
                step5_target_action = env.compute_eef_pose_action(
                    step5_target_poses,
                    q_seeds=np.vstack([env.arm_qpos_left, env.arm_qpos_left_2]),
                )
                step5_target_action[9] = args.gripper_close_qpos
                step5_target_action[19] = args.gripper_close_qpos

            info = env.step({
                "arm": {
                    "mode": "joint",
                    "target": np.vstack([step5_target_action[3:9], step5_target_action[13:19]]),
                },
                "gripper": {
                    "mode": "position",
                    "target": [args.gripper_close_qpos, args.gripper_close_qpos],
                },
            })
            action = info["control"]["target_qpos"].copy()
            append_eef_wrench_sample(wrench_log, phase_name, disturbance_step, info, env)
            append_mount_disturbance_sample(
                mount_disturbance_log,
                disturbance_step,
                info,
                env,
                step5_nominal_mount_qpos,
                mount_position_offset,
            )
            global_step += 1

        env.set_mount_disturbance(np.zeros((2, 6), dtype=np.float64))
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
