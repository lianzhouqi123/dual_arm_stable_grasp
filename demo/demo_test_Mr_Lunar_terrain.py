"""Validate the arm-only Pinocchio mass matrix against MuJoCo after EEF tracking.

Only the first two, open-gripper phases are run:

1. hold the initial base and arm targets;
2. use IK to track a circular end-effector trajectory.

No gripper is closed and no grasp weld is enabled.  The Pinocchio backend
intentionally excludes gripper bodies, whereas the raw MuJoCo joint-space mass
submatrix includes them even without a grasp.  Therefore this script prints
both the raw MuJoCo matrix and an arm-only MuJoCo reference created in a
separate model with gripper inertias set to zero.  The latter is asserted
against ``PinocchioArmDynamics.Mr(q)``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

import mujoco
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from developsuit.envs.env import PiBotEnv


# Simulation hyperparameters
DEFAULT_SHOW = True
DEFAULT_CONTROL_DT = 0.002
DEFAULT_PHYSICS_TIMESTEP = 0.002
DEFAULT_RENDER_PERIOD = 0.02
DEFAULT_PRINT_INTERVAL = 500
DEFAULT_XML_PATH = PROJECT_ROOT / "developsuit/assets/robots/lunar_terrain/mobile_robot_lunar_terrain.xml"
DEFAULT_TERRAIN_COLLISION_MODE = "flat"  # flat: 月面只渲染并使用隐藏平面接触；lunar: 高度场参与碰撞

# Step 1: hold the initial base and arm targets
DEFAULT_STEP1_HOLD_STEPS = 200

# Step 2: open-gripper end-effector circle tracked through IK joint targets
DEFAULT_STEP2_CIRCLE_STEPS = 2500
DEFAULT_STEP2_CIRCLE_RADIUS = 0.03
DEFAULT_STEP2_CIRCLE_PERIOD = 5.0
DEFAULT_STEP2_CIRCLE_PLANE = "yz"
DEFAULT_MAX_ARM_JOINT_SPEED = 0.2
DEFAULT_IK_REPLAN_INTERVAL = 50

# Pinocchio/MuJoCo Mr comparison tolerances
DEFAULT_RTOL = 1e-8
DEFAULT_ATOL = 1e-10

GRIPPER_ROOT_BODIES = ("base_gripper_left", "base_gripper_left_2")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run open-gripper Step 1-2 EEF circle tracking and validate Pinocchio arm Mr."
    )
    parser.add_argument("--show", action="store_true", default=DEFAULT_SHOW, help="Open the MuJoCo viewer.")
    parser.add_argument("--xml-path", type=str, default=str(DEFAULT_XML_PATH), help="Dual-arm MuJoCo XML path.")
    parser.add_argument(
        "--terrain-collision-mode",
        choices=("flat", "lunar"),
        default=DEFAULT_TERRAIN_COLLISION_MODE,
        help="flat: render lunar terrain over flat contact; lunar: collide with the hfield.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional reset random seed.")
    parser.add_argument("--dt", type=float, default=DEFAULT_CONTROL_DT, help="Control timestep in seconds.")
    parser.add_argument(
        "--physics-timestep",
        type=float,
        default=DEFAULT_PHYSICS_TIMESTEP,
        help="MuJoCo physics timestep in seconds.",
    )
    parser.add_argument(
        "--render-period",
        type=float,
        default=DEFAULT_RENDER_PERIOD,
        help="Viewer synchronization period in seconds.",
    )
    parser.add_argument("--hold-steps", type=int, default=DEFAULT_STEP1_HOLD_STEPS, help="Step 1 length.")
    parser.add_argument("--circle-steps", type=int, default=DEFAULT_STEP2_CIRCLE_STEPS, help="Step 2 length.")
    parser.add_argument(
        "--circle-radius",
        type=float,
        default=DEFAULT_STEP2_CIRCLE_RADIUS,
        help="Step-2 EEF circle radius in meters.",
    )
    parser.add_argument(
        "--circle-period",
        type=float,
        default=DEFAULT_STEP2_CIRCLE_PERIOD,
        help="Step-2 EEF circle period in seconds.",
    )
    parser.add_argument(
        "--circle-plane",
        choices=("xy", "xz", "yz"),
        default=DEFAULT_STEP2_CIRCLE_PLANE,
        help="World-coordinate plane for the Step-2 EEF circle.",
    )
    parser.add_argument(
        "--max-arm-joint-speed",
        type=float,
        default=DEFAULT_MAX_ARM_JOINT_SPEED,
        help="IK circle-tracking joint-speed limit in rad/s.",
    )
    parser.add_argument(
        "--ik-replan-interval",
        type=int,
        default=DEFAULT_IK_REPLAN_INTERVAL,
        help="Replan the IK trajectory every N Step-2 control steps.",
    )
    parser.add_argument(
        "--print-interval",
        type=int,
        default=DEFAULT_PRINT_INTERVAL,
        help="Print one status line every N control steps.",
    )
    parser.add_argument("--rtol", type=float, default=DEFAULT_RTOL, help="Relative validation tolerance.")
    parser.add_argument("--atol", type=float, default=DEFAULT_ATOL, help="Absolute validation tolerance.")
    args = parser.parse_args()

    if args.dt <= 0.0:
        parser.error("--dt must be positive")
    if args.physics_timestep <= 0.0:
        parser.error("--physics-timestep must be positive")
    if args.render_period < 0.0:
        parser.error("--render-period must be non-negative")
    if args.hold_steps < 0 or args.circle_steps < 0:
        parser.error("--hold-steps and --circle-steps must be non-negative")
    if args.hold_steps + args.circle_steps < 1:
        parser.error("at least one of --hold-steps or --circle-steps must be positive")
    if args.circle_radius < 0.0:
        parser.error("--circle-radius must be non-negative")
    if args.circle_period <= 0.0:
        parser.error("--circle-period must be positive")
    if args.max_arm_joint_speed <= 0.0:
        parser.error("--max-arm-joint-speed must be positive")
    if args.ik_replan_interval < 1:
        parser.error("--ik-replan-interval must be at least 1")
    if args.print_interval < 1:
        parser.error("--print-interval must be at least 1")
    if args.rtol < 0.0 or args.atol < 0.0:
        parser.error("--rtol and --atol must be non-negative")
    return args


def make_arm_joint_trajectory(
    current_action: Sequence[float],
    target_action: Sequence[float],
    max_joint_speed: float,
    timestep: float,
) -> list[np.ndarray]:
    """Interpolate both 6-DoF arm targets with a per-joint speed limit."""

    start_action = np.asarray(current_action, dtype=np.float64).copy()
    target_action = np.asarray(target_action, dtype=np.float64)
    max_step = float(max_joint_speed) * float(timestep)
    arm_slices = (slice(3, 9), slice(13, 19))
    deltas = [
        (target_action[arm_slice] - start_action[arm_slice] + np.pi) % (2.0 * np.pi) - np.pi
        for arm_slice in arm_slices
    ]
    waypoint_count = max(1, int(np.ceil(max(np.max(np.abs(delta)) for delta in deltas) / max_step)))
    waypoints = []
    for waypoint_id in range(1, waypoint_count + 1):
        waypoint = start_action.copy()
        ratio = waypoint_id / waypoint_count
        for arm_slice, delta in zip(arm_slices, deltas):
            waypoint[arm_slice] = start_action[arm_slice] + ratio * delta
        waypoints.append(waypoint)
    return waypoints


def make_eef_circle_target(
    start_poses: np.ndarray,
    phase_step: int,
    timestep: float,
    radius: float,
    period: float,
    plane: str,
) -> np.ndarray:
    """Return a fixed-orientation EEF target that starts from ``start_poses``.

    The target begins at the Step-1 end-effector pose, then traces a circle in
    the selected world-coordinate plane.  The position offset is zero at
    ``phase_step == 0``, avoiding a discontinuity when Step 2 starts.
    """

    axis0, axis1 = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}[plane]
    phase = 2.0 * np.pi * phase_step * float(timestep) / float(period)
    offset = np.zeros(3, dtype=np.float64)
    offset[axis0] = float(radius) * np.sin(phase)
    offset[axis1] = float(radius) * (1.0 - np.cos(phase))
    target_poses = np.asarray(start_poses, dtype=np.float64).reshape(2, 7).copy()
    target_poses[:, :3] += offset
    return target_poses


def _arm_command(action: np.ndarray) -> np.ndarray:
    return np.vstack((action[3:9], action[13:19]))


def _should_print(step: int, phase_step: int, phase_steps: int, print_interval: int) -> bool:
    return phase_step == 0 or phase_step == phase_steps - 1 or step % print_interval == 0


def _print_status(
    global_step: int,
    phase_name: str,
    phase_step: int,
    info: dict,
    env: PiBotEnv,
    target_poses: np.ndarray | None = None,
) -> None:
    error_text = ""
    if target_poses is not None:
        eef_position_error = env.eef_pose[:, :3] - target_poses[:, :3]
        error_text = f" eef_position_error_norm={np.linalg.norm(eef_position_error, axis=1)}"
    print(
        f"step={global_step:05d} phase={phase_name} phase_step={phase_step:05d} "
        f"time={info['time']:.3f} eef_xyz={env.eef_pose[:, :3]} "
        f"gripper_qpos={env.gripper_qpos}{error_text}"
    )


def _full_mass_matrix(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    mass = np.zeros((model.nv, model.nv), dtype=np.float64)
    mujoco.mj_fullM(model, mass, data.qM)
    return mass


def _arm_mass_blocks(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    arm_joint_id_groups: Sequence[np.ndarray],
) -> np.ndarray:
    full_mass = _full_mass_matrix(model, data)
    arm_masses = []
    for joint_ids in arm_joint_id_groups:
        dof_indices = np.asarray(model.jnt_dofadr[joint_ids], dtype=np.int32)
        arm_masses.append(full_mass[np.ix_(dof_indices, dof_indices)])
    return np.stack(arm_masses)


def _subtree_body_ids(model: mujoco.MjModel, root_body_id: int) -> np.ndarray:
    body_ids = []
    for body_id in range(model.nbody):
        ancestor_id = body_id
        while ancestor_id > 0:
            if ancestor_id == root_body_id:
                body_ids.append(body_id)
                break
            ancestor_id = int(model.body_parentid[ancestor_id])
    return np.asarray(body_ids, dtype=np.int32)


def _arm_only_mujoco_mass_blocks(env: PiBotEnv) -> np.ndarray:
    """Return an independent MuJoCo reference with gripper inertias removed.

    This does not mutate the simulation model.  It matches the Pinocchio
    backend's arm-only model scope: mobile base, mount, gripper, and transport
    object are excluded from the comparison.
    """

    comparison_model = mujoco.MjModel.from_xml_path(str(env.xml_path))
    comparison_data = mujoco.MjData(comparison_model)
    comparison_data.qpos[:] = env.data.qpos
    comparison_data.qvel[:] = env.data.qvel
    comparison_data.eq_active[:] = env.data.eq_active

    for body_name in GRIPPER_ROOT_BODIES:
        body_id = mujoco.mj_name2id(comparison_model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id < 0:
            raise ValueError(f"Gripper root body '{body_name}' was not found in {env.xml_path}")
        gripper_body_ids = _subtree_body_ids(comparison_model, body_id)
        comparison_model.body_mass[gripper_body_ids] = 0.0
        comparison_model.body_inertia[gripper_body_ids] = 0.0

    mujoco.mj_forward(comparison_model, comparison_data)
    return _arm_mass_blocks(
        comparison_model,
        comparison_data,
        (env.arm1_joint_ids, env.arm2_joint_ids),
    )


def compare_mass_matrices(env: PiBotEnv, rtol: float, atol: float) -> None:
    """Print and assert the model-consistent Pinocchio/MuJoCo comparison."""

    pinocchio_mass = env.arm_mass_matrices
    mujoco_raw_mass = _arm_mass_blocks(
        env.model,
        env.data,
        (env.arm1_joint_ids, env.arm2_joint_ids),
    )
    mujoco_arm_only_mass = _arm_only_mujoco_mass_blocks(env)
    difference = pinocchio_mass - mujoco_arm_only_mass
    comparison_passed = np.allclose(pinocchio_mass, mujoco_arm_only_mass, rtol=rtol, atol=atol)

    print("\n" + "=" * 88)
    print("Mr validation at the end of Step 2 (open grippers, grasp weld disabled)")
    print("Pinocchio and the arm-only MuJoCo reference use q in joint1..joint6 order.")
    for robot_id, dynamics in enumerate(env.pinocchio_arm_dynamics):
        raw_difference = mujoco_raw_mass[robot_id] - pinocchio_mass[robot_id]
        print(f"\nRobot {robot_id + 1}")
        print("q [rad]:")
        print(env.arm_qpos_left if robot_id == 0 else env.arm_qpos_left_2)
        print("Pinocchio Mr (arm only):")
        print(pinocchio_mass[robot_id])
        print("MuJoCo Mr submatrix (includes gripper):")
        print(mujoco_raw_mass[robot_id])
        print("MuJoCo Mr submatrix (gripper inertias removed):")
        print(mujoco_arm_only_mass[robot_id])
        print(
            "raw MuJoCo vs Pinocchio: "
            f"max_abs={np.max(np.abs(raw_difference)):.3e}, "
            f"fro_norm={np.linalg.norm(raw_difference):.3e}"
        )
        print(
            "arm-only MuJoCo vs Pinocchio: "
            f"max_abs={np.max(np.abs(difference[robot_id])):.3e}, "
            f"fro_norm={np.linalg.norm(difference[robot_id]):.3e}"
        )
    print(f"\nvalidation rtol={rtol:.1e}, atol={atol:.1e}, passed={comparison_passed}")
    print("=" * 88)

    if not comparison_passed:
        raise AssertionError(
            "Pinocchio Mr does not match the arm-only MuJoCo reference. "
            f"Maximum absolute difference: {np.max(np.abs(difference)):.3e}"
        )


def main() -> None:
    args = parse_args()
    config = {
        "render_period": args.render_period,
        "physics_timestep": args.physics_timestep,
    }

    env = PiBotEnv(
        show_mode="show" if args.show else "no_show",
        timestep_control=args.dt,
        config=config,
        xml_path=args.xml_path,
        terrain_collision_mode=args.terrain_collision_mode,
    )
    try:
        env.reset(seed=args.seed)
        env.set_grasp_welds(False)
        action = env.initial_action.copy()
        base_target = np.vstack((action[:3], action[10:13]))
        gripper_open = env.gripper_qpos.copy()
        global_step = 0

        print("Run only Step 1 and Step 2. Grippers remain open; no grasp weld is enabled.")
        print(
            f"control_dt={env.timestep_control}, physics_timestep={env._timestep}, "
            f"terrain_collision_mode={env.terrain_collision_mode}"
        )

        for hold_step in range(args.hold_steps):
            info = env.step(
                {
                    "base": {"mode": "position", "target": base_target},
                    "arm": {"mode": "joint", "target": _arm_command(action)},
                    "gripper": {"mode": "position", "target": gripper_open},
                }
            )
            if _should_print(global_step, hold_step, args.hold_steps, args.print_interval):
                _print_status(global_step, "joint_hold", hold_step, info, env)
            global_step += 1

        circle_start_poses = env.eef_pose.copy()
        print(
            "Step 2 EEF circle: "
            f"plane={args.circle_plane}, radius={args.circle_radius} m, "
            f"period={args.circle_period} s, steps={args.circle_steps}"
        )
        target_action = action.copy()
        trajectory: list[np.ndarray] = []
        trajectory_index = 0
        target_poses = circle_start_poses.copy()
        for circle_step in range(args.circle_steps):
            target_poses = make_eef_circle_target(
                circle_start_poses,
                circle_step,
                env.timestep_control,
                args.circle_radius,
                args.circle_period,
                args.circle_plane,
            )
            if circle_step == 0 or circle_step % args.ik_replan_interval == 0:
                q_seeds = np.vstack((env.arm_qpos_left, env.arm_qpos_left_2))
                target_action = env.compute_eef_pose_action(target_poses, q_seeds=q_seeds)
                trajectory = make_arm_joint_trajectory(
                    action,
                    target_action,
                    args.max_arm_joint_speed,
                    env.timestep_control,
                )
                trajectory_index = 0

            action = trajectory[trajectory_index].copy() if trajectory_index < len(trajectory) else target_action.copy()
            trajectory_index += int(trajectory_index < len(trajectory))
            info = env.step(
                {
                    "base": {"mode": "position", "target": base_target},
                    "arm": {"mode": "joint", "target": _arm_command(action)},
                    "gripper": {"mode": "position", "target": gripper_open},
                }
            )
            if _should_print(global_step, circle_step, args.circle_steps, args.print_interval):
                _print_status(global_step, "ik_track_eef_circle", circle_step, info, env, target_poses)
            global_step += 1

        compare_mass_matrices(env, rtol=args.rtol, atol=args.atol)
    finally:
        env.close()


if __name__ == "__main__":
    main()
