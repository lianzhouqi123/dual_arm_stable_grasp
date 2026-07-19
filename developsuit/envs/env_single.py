from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import mujoco
import mujoco.viewer

from developsuit.controllers.impedance_arm_controller import SingleArmImpedanceTorqueController
from developsuit.controllers.mobile_robot_controller import MobilePiBotController
from developsuit.utils.load_distribution import solve_load_distribution_qp
from developsuit.utils.pinocchio_dynamics import PinocchioArmDynamics
from developsuit.utils.rm65_analytical_ik import rm65_analytical_ik_quat
from developsuit.utils.transform_utils import (
    axisangle2quat,
    mat2quat,
    normalize_quat_wxyz,
    quat2axisangle,
    quat2mat,
    quat_inverse,
    quat_multiply,
)


class GripperForceImpedanceController:
    """1D gripper impedance controller with fingertip touch-force tracking."""

    def __init__(
        self,
        timestep: float,
        mm: float = 1.0,
        b: float = 100.0,
        k: float = 2000.0,
        force_filter_alpha: float = 0.4,
        force_hyst_on: float = 0.0,
        force_hyst_off: float = 0.0,
        omega_limit: float = 50000.0,
        ddq_limit: float = 50000.0,
        b_contact_extra: float = 500.0,
        force_gain: float = 1.0,
        ddq_smooth_alpha: float = 1.0,
        jac_epsilon: float = 1e-6,
    ) -> None:
        self.timestep = float(timestep)
        self.mm = float(mm)
        self.b = float(b)
        self.k = float(k)
        self.force_filter_alpha = float(force_filter_alpha)
        self.force_hyst_on = float(force_hyst_on)
        self.force_hyst_off = float(force_hyst_off)
        self.omega_limit = float(omega_limit)
        self.ddq_limit = float(ddq_limit)
        self.b_contact_extra = float(b_contact_extra)
        self.force_gain = float(force_gain)
        self.ddq_smooth_alpha = float(ddq_smooth_alpha)
        self.jac_epsilon = float(jac_epsilon)
        self.reset()

    def reset(self) -> None:
        self.omega = 0.0
        self.touch_force_old = 0.0
        self.touch_force_filtered = 0.0
        self.flag_touch_current = False
        self.ddq_last = 0.0

    def update(
        self,
        desired_width: float,
        desired_force: float,
        touch_force: Sequence[float],
        jac_1d: float,
        djac_1d: float,
        gripper_distance: float,
        gripper_velocity: float,
    ) -> float:
        touch_force_raw = float(np.sum(np.abs(touch_force)) / 2.0)
        self.touch_force_filtered = (
            self.force_filter_alpha * touch_force_raw
            + (1.0 - self.force_filter_alpha) * self.touch_force_filtered
        )

        if not self.flag_touch_current:
            flag_touch = self.touch_force_filtered > self.force_hyst_on
        else:
            flag_touch = self.touch_force_filtered > self.force_hyst_off
        self.flag_touch_current = bool(flag_touch)

        jac_1d = float(jac_1d)
        djac_1d = float(djac_1d)
        gripper_velocity = float(gripper_velocity)
        distance_rate = jac_1d * gripper_velocity

        if not flag_touch:
            pos_error = float(gripper_distance) - float(desired_width)
            velocity_target = -(self.b * distance_rate + self.k * pos_error + float(desired_force)) / self.mm
        else:
            force_error = float(desired_force) - self.touch_force_filtered
            b_total = self.b + self.b_contact_extra
            eta = 0.8 * b_total * self.timestep / (b_total * self.timestep + self.mm)
            self.omega += eta / b_total * (float(desired_force) - self.touch_force_old)
            self.omega = float(np.clip(self.omega, -self.omega_limit, self.omega_limit))
            velocity_target = -(b_total * (distance_rate + self.omega) + self.force_gain * force_error) / self.mm

        velocity_target = -velocity_target
        if abs(jac_1d) < self.jac_epsilon:
            jac_1d = np.copysign(self.jac_epsilon, jac_1d if jac_1d != 0.0 else 1.0)
        ddq_new = (velocity_target - djac_1d * gripper_velocity) / jac_1d
        ddq = self.ddq_smooth_alpha * ddq_new + (1.0 - self.ddq_smooth_alpha) * self.ddq_last
        ddq = float(np.clip(ddq, -self.ddq_limit, self.ddq_limit))

        self.ddq_last = ddq
        self.touch_force_old = self.touch_force_filtered
        return ddq

    def state(self) -> Dict[str, float]:
        return {
            "touch_force_filtered": float(self.touch_force_filtered),
            "flag_touch": bool(self.flag_touch_current),
            "omega": float(self.omega),
            "ddq_last": float(self.ddq_last),
        }


class InternalForceImpedanceController:
    """Nominal internal-force impedance layer for one robot.

    This baseline implements the paper's modified reference idea with a 7-D
    pose reference and a 6-D twist:

        F_Ie = M (xdd_ed - xdd_c) + B (xd_ed - xd_c) + K (x_ed - x_c)

    Pose vectors use ``[x, y, z, qw, qx, qy, qz]``.  Twist, acceleration,
    wrench, and impedance parameters use ``[vx, vy, vz, wx, wy, wz]`` or
    ``[Fx, Fy, Fz, Tx, Ty, Tz]``.  The rotational pose error is the SO(3) log
    error ``Log(R_ed R_c^T)`` expressed in the world frame, matching the world
    angular velocity error ``omega_ed - omega_c``.
    """

    def __init__(
        self,
        timestep: float,
        mass: Sequence[float] = (1.0, 1.0, 1.0, 0.1, 0.1, 0.1),
        stiffness: Sequence[float] = (200.0, 200.0, 200.0, 100.0, 100.0, 100.0),
        damping: Optional[Sequence[float]] = None,
        desired_internal_wrench: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        acceleration_limit: Optional[Sequence[float]] = None,
        velocity_limit: Optional[Sequence[float]] = None,
    ) -> None:
        self.timestep = float(timestep)
        self.mass = self._require_6d(mass, "mass")
        self.stiffness = self._require_6d(stiffness, "stiffness")
        if damping is None:
            self.damping = 2.0 * np.sqrt(self.mass * self.stiffness)
        else:
            self.damping = self._require_6d(damping, "damping")
        self.desired_internal_wrench = self._require_6d(desired_internal_wrench, "desired_internal_wrench")
        self.acceleration_limit = self._require_optional_6d(acceleration_limit, "acceleration_limit")
        self.velocity_limit = self._require_optional_6d(velocity_limit, "velocity_limit")
        self.reset()

    def reset(
        self,
        x_c_pose: Optional[Sequence[float]] = None,
        dx_c: Optional[Sequence[float]] = None,
    ) -> None:
        x_c_pose = None if x_c_pose is None else self._require_pose7(x_c_pose, "x_c_pose")
        self.p_c = None if x_c_pose is None else x_c_pose[:3].copy()
        self.q_c = None if x_c_pose is None else x_c_pose[3:7].copy()
        self.dx_c = np.zeros(6, dtype=np.float64) if dx_c is None else self._require_6d(dx_c, "dx_c")
        self.ddx_c = np.zeros(6, dtype=np.float64)
        self.pose_error = np.zeros(6, dtype=np.float64)
        self.wrench_error = np.zeros(6, dtype=np.float64)

    def update(
        self,
        x_ed_pose: Sequence[float],
        internal_wrench: Sequence[float],
        desired_internal_wrench: Optional[Sequence[float]] = None,
        dx_ed: Optional[Sequence[float]] = None,
        ddx_ed: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        x_ed_pose = self._require_pose7(x_ed_pose, "x_ed_pose")
        internal_wrench = self._require_6d(internal_wrench, "internal_wrench")
        dx_ed = np.zeros(6, dtype=np.float64) if dx_ed is None else self._require_6d(dx_ed, "dx_ed")
        ddx_ed = np.zeros(6, dtype=np.float64) if ddx_ed is None else self._require_6d(ddx_ed, "ddx_ed")
        if desired_internal_wrench is None:
            desired_internal_wrench = self.desired_internal_wrench
        else:
            desired_internal_wrench = self._require_6d(desired_internal_wrench, "desired_internal_wrench")

        p_ed = x_ed_pose[:3]
        q_ed = x_ed_pose[3:7]
        if self.p_c is None or self.q_c is None:
            self.p_c = p_ed.copy()
            self.q_c = q_ed.copy()
            self.dx_c = dx_ed.copy()

        self.wrench_error = internal_wrench - desired_internal_wrench
        self.pose_error = np.concatenate([p_ed - self.p_c, self._so3_error_world(q_ed, self.q_c)])
        velocity_error = dx_ed - self.dx_c
        self.ddx_c = ddx_ed - (
            self.wrench_error
            - self.damping * velocity_error
            - self.stiffness * self.pose_error
        ) / self.mass

        if self.acceleration_limit is not None:
            self.ddx_c = np.clip(self.ddx_c, -self.acceleration_limit, self.acceleration_limit)

        self.dx_c = self.dx_c + self.ddx_c * self.timestep
        if self.velocity_limit is not None:
            self.dx_c = np.clip(self.dx_c, -self.velocity_limit, self.velocity_limit)

        self.p_c = self.p_c + self.dx_c[:3] * self.timestep
        delta_q_world = axisangle2quat(self.dx_c[3:6] * self.timestep)
        self.q_c = normalize_quat_wxyz(quat_multiply(delta_q_world, self.q_c))
        return self.x_c_pose.copy()

    @property
    def x_c_pose(self) -> Optional[np.ndarray]:
        if self.p_c is None or self.q_c is None:
            return None
        return np.concatenate([self.p_c, self.q_c])

    def state(self) -> Dict[str, np.ndarray]:
        return {
            "x_c_pose": None if self.x_c_pose is None else self.x_c_pose.copy(),
            "dx_c": self.dx_c.copy(),
            "ddx_c": self.ddx_c.copy(),
            "pose_error": self.pose_error.copy(),
            "wrench_error": self.wrench_error.copy(),
            "mass": self.mass.copy(),
            "damping": self.damping.copy(),
            "stiffness": self.stiffness.copy(),
            "desired_internal_wrench": self.desired_internal_wrench.copy(),
        }

    @staticmethod
    def _require_6d(value: Sequence[float], name: str) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float64)
        if arr.shape != (6,):
            raise ValueError(f"{name} must have shape (6,), got {arr.shape}")
        return arr.copy()

    @classmethod
    def _require_optional_6d(cls, value: Optional[Sequence[float]], name: str) -> Optional[np.ndarray]:
        if value is None:
            return None
        return cls._require_6d(value, name)

    @staticmethod
    def _require_pose7(value: Sequence[float], name: str) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float64)
        if arr.shape != (7,):
            raise ValueError(f"{name} must have shape (7,), got {arr.shape}")
        arr = arr.copy()
        arr[3:7] = normalize_quat_wxyz(arr[3:7])
        return arr

    @staticmethod
    def _so3_error_world(q_target: np.ndarray, q_current: np.ndarray) -> np.ndarray:
        q_err = normalize_quat_wxyz(quat_multiply(q_target, quat_inverse(q_current)))
        if q_err[0] < 0.0:
            q_err = -q_err
        return quat2axisangle(q_err)


class PiBotEnv:
    """MuJoCo environment for the single-mobile-robot grasp scene.

    The scene is loaded directly from
    ``developsuit/assets/robots/mobile_robot_single_grasp.xml``. ``step``
    accepts either the legacy 10-D target-position action or a modular command
    dict:

    - robot: ``base_x/base_y/base_yaw``, arm joints 1-6, gripper

    In command mode, omitted modules are held at their previous targets:
    ``base`` supports ``hold/position/velocity``, ``arm`` supports
    ``hold/joint/eef_pose``, and ``gripper`` supports
    ``hold/position/force_impedance``.

    The chassis is planar and controlled.  The arm is attached to the chassis
    through a 6-DoF spring-damper mount.  Disturbances are injected on that mount
    as Cartesian wrenches, so base motion control and suspension disturbance are
    separated.
    """

    DEFAULT_ARM_QPOS = np.array([0.0, -40.0, -120.0, 0.0, 70.0, 0.0], dtype=np.float64) / 180.0 * np.pi
    DEFAULT_BASE_QPOS = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
    DEFAULT_GRIPPER_QPOS = 0.0
    DEFAULT_OBJECT_QPOS = np.array([0.55, 0.4, 0.5, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    NUM_ROBOTS = 1
    BASE_JOINTS = ("base_x", "base_y", "base_yaw")
    ARM_JOINTS = (
        "joint1_left",
        "joint2_left",
        "joint3_left",
        "joint4_left",
        "joint5_left",
        "joint6_left",
    )
    GRIPPER_JOINT = "Left_1_Joint_gripper_left"

    BASE_ACTUATORS = ("act_base_x", "act_base_y", "act_base_yaw")
    ARM_ACTUATORS = tuple(f"act_joint{i}_left" for i in range(1, 7)) + ("gripper_left",)

    EEF_SITES = ("end_effector_left",)
    ARM_BASE_BODIES = ("arm_base_link_left",)
    GRIPPER_ROOT_BODIES = ("base_gripper_left",)
    BASE_BODIES = ("base_link",)
    MOUNT_BODIES = ("arm_mount",)
    GRIPPER_TOUCH_SENSORS = (("gripper_left_1", "gripper_left_2"),)
    GRIPPER_SITES = (("gripper_left_1_site", "gripper_left_2_site"),)
    EEF_FORCE_SENSORS = ("F_eef_left",)
    EEF_TORQUE_SENSORS = ("T_eef_left",)
    EEF_WRENCH_SITES = ("eef_left_wrench",)
    GRASP_WELD_EQUALITIES = ("grasp_weld_left",)
    MOUNT_JOINTS = (
        ("mount_dx", "mount_dy", "mount_dz", "mount_roll", "mount_pitch", "mount_yaw"),
    )
    OBJECT_FREEJOINT = "transport_object_freejoint"
    OBJECT_BODY = "transport_object"
    TERRAIN_HFIELD_GEOM = "work_plane"
    TERRAIN_FLAT_CONTACT_GEOM = "flat_contact_plane"

    def __init__(
        self,
        show_mode: str = "no_show",
        timestep_control: float = 0.01,
        config: Optional[Dict] = None,
        xml_path: Optional[str | Path] = None,
        terrain_collision_mode: Optional[str] = None,
    ) -> None:
        self.config = dict(config or {})
        self.show_mode = show_mode
        self.timestep_control = float(timestep_control)

        default_xml = Path(__file__).resolve().parents[1] / "assets" / "robots" / "mobile_robot_single_grasp.xml"
        selected_xml = xml_path if xml_path is not None else self.config.get("xml_path", default_xml)
        self.xml_path = Path(selected_xml).expanduser().resolve()
        if not self.xml_path.exists():
            raise FileNotFoundError(f"MuJoCo XML not found: {self.xml_path}")

        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)
        self.terrain_collision_mode: Optional[str] = None
        requested_terrain_mode = (
            terrain_collision_mode
            if terrain_collision_mode is not None
            else self.config.get("terrain_collision_mode")
        )
        if requested_terrain_mode is not None:
            self.set_terrain_collision_mode(requested_terrain_mode, forward=False)
        self.model.opt.timestep = float(self.config.get("physics_timestep", self.model.opt.timestep))
        self._timestep = float(self.model.opt.timestep)
        self.num_micro_steps = max(1, int(round(self.timestep_control / self._timestep)))
        self.timestep_control = self.num_micro_steps * self._timestep
        self.render_period = float(self.config.get("render_period", 0.0))
        self.render_every_steps = (
            max(1, int(round(self.render_period / self.timestep_control)))
            if self.render_period > 0.0
            else 1
        )
        self._control_step_counter = 0

        self.joint_names = list(self.BASE_JOINTS + self.ARM_JOINTS + (self.GRIPPER_JOINT,))
        self.actuator_names = list(self.BASE_ACTUATORS + self.ARM_ACTUATORS)
        self.joint_ids = np.array([self._joint_id(name) for name in self.joint_names], dtype=np.int32)
        self.actuator_ids = np.array([self._actuator_id(name) for name in self.actuator_names], dtype=np.int32)
        self.qpos_adrs = self.model.jnt_qposadr[self.joint_ids]
        self.dof_adrs = self.model.jnt_dofadr[self.joint_ids]

        self.base_joint_ids = np.array([self._joint_id(name) for name in self.BASE_JOINTS], dtype=np.int32)
        self.base_actuator_ids = np.array([self._actuator_id(name) for name in self.BASE_ACTUATORS], dtype=np.int32)
        self.base_qpos_adrs = self.model.jnt_qposadr[self.base_joint_ids]
        self.arm_joint_ids = np.array([self._joint_id(name) for name in self.ARM_JOINTS], dtype=np.int32)
        self.arm_actuator_ids = np.array([self._actuator_id(name) for name in self.ARM_ACTUATORS[:6]], dtype=np.int32)
        self.arm_qpos_adrs = self.model.jnt_qposadr[self.arm_joint_ids]
        self.pinocchio_arm_dynamics = (
            PinocchioArmDynamics(
                xml_path=self.xml_path,
                arm_root_body=self.ARM_BASE_BODIES[0],
                joint_names=self.ARM_JOINTS,
                fixed_body_subtrees=(self.GRIPPER_ROOT_BODIES[0],),
            ),
        )
        self.gripper_joint_ids = np.array([self._joint_id(self.GRIPPER_JOINT)], dtype=np.int32)
        self.gripper_qpos_adrs = self.model.jnt_qposadr[self.gripper_joint_ids]
        self.gripper_dof_adrs = self.model.jnt_dofadr[self.gripper_joint_ids]
        self.gripper_action_indices = np.array([self.joint_names.index(self.GRIPPER_JOINT)], dtype=np.int32)
        self.mount_joint_ids = [
            np.array([self._joint_id(name) for name in joint_names], dtype=np.int32)
            for joint_names in self.MOUNT_JOINTS
        ]
        self.mount_qpos_adrs = [self.model.jnt_qposadr[joint_ids] for joint_ids in self.mount_joint_ids]
        self.mount_dof_adrs = [self.model.jnt_dofadr[joint_ids] for joint_ids in self.mount_joint_ids]

        self.base_body_ids = np.array([self._body_id(name) for name in self.BASE_BODIES], dtype=np.int32)
        self.arm_base_body_ids = np.array([self._body_id(name) for name in self.ARM_BASE_BODIES], dtype=np.int32)
        self.mount_body_ids = np.array([self._body_id(name) for name in self.MOUNT_BODIES], dtype=np.int32)
        self.object_joint_id = self._joint_id(self.OBJECT_FREEJOINT)
        self.object_body_id = self._body_id(self.OBJECT_BODY)
        self.eef_site_ids = np.array([self._site_id(name) for name in self.EEF_SITES], dtype=np.int32)
        self.gripper_site_ids = np.array(
            [[self._site_id(name) for name in site_names] for site_names in self.GRIPPER_SITES],
            dtype=np.int32,
        )
        self.gripper_touch_sensor_ids = np.array(
            [[self._sensor_id(name) for name in sensor_names] for sensor_names in self.GRIPPER_TOUCH_SENSORS],
            dtype=np.int32,
        )
        self.eef_force_sensor_ids = np.array([self._sensor_id(name) for name in self.EEF_FORCE_SENSORS], dtype=np.int32)
        self.eef_torque_sensor_ids = np.array([self._sensor_id(name) for name in self.EEF_TORQUE_SENSORS], dtype=np.int32)
        self.eef_wrench_site_ids = np.array([self._site_id(name) for name in self.EEF_WRENCH_SITES], dtype=np.int32)
        self.grasp_weld_eq_ids = np.array([self._equality_id(name) for name in self.GRASP_WELD_EQUALITIES], dtype=np.int32)

        kp = self._expand_gain("kp", default=6500.0)
        damping_ratio = self._expand_gain("damping_ratio", default=0.32)
        gripper_kp = self.config.get("gripper_kp")
        if gripper_kp is not None:
            kp[self.gripper_action_indices] = float(gripper_kp)
        elif "kp" not in self.config:
            kp[self.gripper_action_indices] = 6500.0
        gripper_damping_ratio = self.config.get("gripper_damping_ratio")
        if gripper_damping_ratio is not None:
            damping_ratio[self.gripper_action_indices] = float(gripper_damping_ratio)
        elif "damping_ratio" not in self.config:
            damping_ratio[self.gripper_action_indices] = 0.6
        ki = self._expand_gain("ki", default=0.0)
        effort_limits = self._expand_gain(
            "effort_limits",
            default=(5000.0, 5000.0, 2500.0, 60.0, 60.0, 60.0, 120.0, 120.0, 60.0, 60.0),
        )
        self.controller = MobilePiBotController(
            model=self.model,
            data=self.data,
            joint_ids=self.joint_ids,
            actuator_ids=self.actuator_ids,
            timestep=self.timestep_control,
            kp=kp,
            damping_ratio=damping_ratio,
            ki=ki,
            effort_limits=effort_limits,
            mm=self.config.get("controller_mm", 1.0),
        )
        self.mount_disturbance_bias = self._expand_mount_wrench("mount_disturbance_bias", default=0.0)
        self.mount_disturbance_std = self._expand_mount_wrench("mount_disturbance_std", default=0.0)
        self.mount_disturbance = self.mount_disturbance_bias.copy()
        self.prescribed_mount_qpos = None
        self.gripper_force_controllers = [
            GripperForceImpedanceController(
                timestep=self.timestep_control,
                **self._gripper_force_controller_config(robot_id),
            )
            for robot_id in range(self.NUM_ROBOTS)
        ]
        self.internal_force_impedance_controllers = [
            InternalForceImpedanceController(
                timestep=self.timestep_control,
                **self._internal_force_impedance_config(robot_id),
            )
            for robot_id in range(self.NUM_ROBOTS)
        ]
        self.impedance_arm_torque_controllers = [
            SingleArmImpedanceTorqueController(
                model=self.model,
                data=self.data,
                arm_joint_ids=arm_joint_ids,
                arm_actuator_ids=arm_actuator_ids,
                eef_site_id=self.eef_site_ids[robot_id],
                arm_base_body_id=self.arm_base_body_ids[robot_id],
                timestep=self.timestep_control,
                **self._impedance_arm_controller_config(robot_id),
            )
            for robot_id, (arm_joint_ids, arm_actuator_ids) in enumerate(((self.arm_joint_ids, self.arm_actuator_ids),))
        ]

        self.initial_action = self._make_initial_action()
        self.action = self.initial_action.copy()
        default_object_qpos = self._model_freejoint_qpos(self.object_joint_id)
        self.object_init_qpos = np.array(self.config.get("object_init_qpos", default_object_qpos), dtype=np.float64)
        load_allocation_ref_wrench_world = self.config.get("load_allocation_ref_wrench_world", None)
        self.load_allocation_ref_wrench_world = (
            None
            if load_allocation_ref_wrench_world is None
            else self._coerce_robot_wrench(
                load_allocation_ref_wrench_world,
                "load_allocation_ref_wrench_world",
            )
        )
        self.load_distribution_alpha_f = float(self.config.get("load_distribution_alpha_f", 1.0))
        self.load_distribution_alpha_tau = float(self.config.get("load_distribution_alpha_tau", 1.0))
        self.load_distribution_tol = float(self.config.get("load_distribution_tol", 1e-6))
        self.F_EE_SAFE_LIMITS = self._coerce_robot_wrench(
            self.config.get("F_EE_SAFE_LIMITS", np.array([200.0, 200.0, 200.0, 50.0, 50.0, 50.0], dtype=np.float64)),
            "F_EE_SAFE_LIMITS",
        )
        self.last_load_distribution_qp = {
            "success": False,
            "message": "not solved yet",
        }
        self._xr_observed = np.zeros((self.NUM_ROBOTS, 7), dtype=np.float64)
        self.ik_d6_tcp_m = float(self.config.get("ik_d6_tcp_m", 0.3612))
        self.internal_force_coupling_gain = self._coerce_robot_value(
            self.config.get("internal_force_coupling_gain", 1.0),
            "internal_force_coupling_gain",
        )
        self.internal_force_si_integral = np.zeros((self.NUM_ROBOTS, 6), dtype=np.float64)
        self.internal_force_si = np.zeros((self.NUM_ROBOTS, 6), dtype=np.float64)

        self._viewer = None
        if self.show_mode == "show":
            self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self._viewer.cam.distance = 2.4
            self._viewer.cam.elevation = -25
            self._viewer.cam.azimuth = 90
            self._viewer.cam.lookat[:] = np.array([0, 0.4, 0.3])

        self.reset()

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> None:
        if seed is not None:
            np.random.seed(seed)

        options = dict(options or {})
        mujoco.mj_resetData(self.model, self.data)

        action = np.array(options.get("joint_qpos", self.initial_action), dtype=np.float64)
        if action.shape != (self.num_actions,):
            raise ValueError(f"joint_qpos must have shape ({self.num_actions},), got {action.shape}")
        self._set_actuated_qpos(action)

        object_qpos = np.array(options.get("object_qpos", self.object_init_qpos), dtype=np.float64)
        self._set_freejoint_qpos(self.object_joint_id, object_qpos)

        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        self.data.xfrc_applied[:] = 0.0
        self.data.qacc_warmstart[:] = 0.0
        self.action = action.copy()
        self.controller.reset()
        for gripper_controller in self.gripper_force_controllers:
            gripper_controller.reset()
        for impedance_controller in self.internal_force_impedance_controllers:
            impedance_controller.reset()
        for arm_torque_controller in self.impedance_arm_torque_controllers:
            arm_torque_controller.reset()
        self.internal_force_si_integral[:] = 0.0
        self.internal_force_si[:] = 0.0
        self.mount_disturbance = self.mount_disturbance_bias.copy()
        self.prescribed_mount_qpos = None
        self._control_step_counter = 0
        self.set_grasp_welds(False, forward=False)

        mujoco.mj_forward(self.model, self.data)
        self._sync_xr_observed_to_real()
        self.render(force=True)

    def reset_internal_force_control(self) -> None:
        """Reset internal-force impedance state without resetting the simulation."""
        for impedance_controller in self.internal_force_impedance_controllers:
            impedance_controller.reset()
        for arm_torque_controller in self.impedance_arm_torque_controllers:
            arm_torque_controller.reset()
        self.internal_force_si_integral[:] = 0.0
        self.internal_force_si[:] = 0.0

    def step(self, command: Optional[Sequence[float] | Dict] = None) -> Dict:
        """Advance physics once after applying a unified control command.

        Args:
            command: Either a legacy 10-D action vector, ``None`` to hold all
                previous targets, or a dict with optional ``base``, ``arm`` and
                ``gripper`` entries.
        """
        control_info = self._apply_control_command(command)
        return self._advance_physics(control_info)

    def _apply_control_command(self, command: Optional[Sequence[float] | Dict]) -> Dict:
        if command is None:
            command = {}

        if not isinstance(command, dict):
            target = self._coerce_action(command)
            torque = self._run_actuator_controller(target)
            return {
                "mode": "legacy_action",
                "torque": torque,
                "target_qpos": target.copy(),
                "ddq_override_indices": np.array([], dtype=np.int32),
                "ddq_override": np.array([], dtype=np.float64),
                "modules": {"base": "action", "arm": "action", "gripper": "action"},
            }

        target = self._command_start_target(command)
        module_info = {
            "base": self._apply_base_command(command.get("base"), target),
            "arm": self._apply_arm_command(command.get("arm"), target),
        }
        gripper_info, override_indices, ddq_override = self._apply_gripper_command(command.get("gripper"), target)
        module_info["gripper"] = gripper_info

        torque = self._run_actuator_controller(
            target,
            target_ddq_override=ddq_override if ddq_override.size else None,
            override_indices=override_indices if override_indices.size else None,
        )
        joint_hold_arm_torque = self.data.ctrl[self.arm_actuator_ids].reshape(self.NUM_ROBOTS, -1).copy()
        if module_info["base"].get("mode") == "passive":
            self.data.ctrl[self.base_actuator_ids] = 0.0
        if module_info["arm"].get("mode") == "internal_force_impedance":
            arm_impedance_info = self.ctrl_internal_force_impedance(
                desired_object_pose=module_info["arm"]["desired_object_pose"],
                desired_object_twist=module_info["arm"]["desired_object_twist"],
                desired_object_acc=module_info["arm"].get("desired_object_acc"),
                desired_internal_wrench=module_info["arm"].get("desired_internal_wrench"),
                use_si_feedback=module_info["arm"].get("use_si_feedback", True),
            )
            residual_torque_scale = float(module_info["arm"].get("residual_torque_scale", 1.0))
            raw_residual_arm_torque = arm_impedance_info["arm_torque"].copy()
            residual_arm_torque = residual_torque_scale * raw_residual_arm_torque
            if module_info["arm"].get("use_joint_hold_baseline", False):
                combined_arm_torque = joint_hold_arm_torque + residual_arm_torque
                for robot_id, arm_actuator_ids in enumerate((self.arm_actuator_ids,)):
                    self.data.ctrl[arm_actuator_ids] = combined_arm_torque[robot_id]
                arm_impedance_info["joint_hold_baseline_torque"] = joint_hold_arm_torque.copy()
                arm_impedance_info["raw_residual_arm_torque"] = raw_residual_arm_torque.copy()
                arm_impedance_info["residual_arm_torque"] = residual_arm_torque.copy()
                arm_impedance_info["residual_torque_scale"] = residual_torque_scale
                arm_impedance_info["arm_torque"] = combined_arm_torque.copy()
                for robot_id in range(self.NUM_ROBOTS):
                    robot_info = arm_impedance_info["robots"][f"robot_{robot_id + 1}"]
                    robot_info["joint_hold_baseline_torque"] = joint_hold_arm_torque[robot_id].copy()
                    robot_info["raw_residual_arm_torque"] = raw_residual_arm_torque[robot_id].copy()
                    robot_info["residual_arm_torque"] = residual_arm_torque[robot_id].copy()
                    robot_info["residual_torque_scale"] = residual_torque_scale
                    robot_info["arm_torque"] = combined_arm_torque[robot_id].copy()
            else:
                arm_impedance_info["joint_hold_baseline_torque"] = np.zeros_like(joint_hold_arm_torque)
                arm_impedance_info["raw_residual_arm_torque"] = raw_residual_arm_torque.copy()
                arm_impedance_info["residual_arm_torque"] = residual_arm_torque.copy()
                arm_impedance_info["residual_torque_scale"] = residual_torque_scale
                for robot_id, arm_actuator_ids in enumerate((self.arm_actuator_ids,)):
                    self.data.ctrl[arm_actuator_ids] = residual_arm_torque[robot_id]
                arm_impedance_info["arm_torque"] = residual_arm_torque.copy()
            module_info["arm"].update(arm_impedance_info)
            torque = self.data.ctrl[self.actuator_ids].copy()
        if module_info["arm"].get("mode") == "eef_internal_force_impedance":
            arm_impedance_info = self.ctrl_eef_internal_force_impedance(
                desired_eef_pose=module_info["arm"]["desired_eef_pose"],
                desired_eef_twist=module_info["arm"]["desired_eef_twist"],
                desired_eef_acc=module_info["arm"].get("desired_eef_acc"),
                desired_internal_wrench=module_info["arm"].get("desired_internal_wrench"),
                use_si_feedback=module_info["arm"].get("use_si_feedback", True),
            )
            residual_torque_scale = float(module_info["arm"].get("residual_torque_scale", 1.0))
            raw_residual_arm_torque = arm_impedance_info["arm_torque"].copy()
            residual_arm_torque = residual_torque_scale * raw_residual_arm_torque
            if module_info["arm"].get("use_joint_hold_baseline", False):
                combined_arm_torque = joint_hold_arm_torque + residual_arm_torque
                for robot_id, arm_actuator_ids in enumerate((self.arm_actuator_ids,)):
                    self.data.ctrl[arm_actuator_ids] = combined_arm_torque[robot_id]
                arm_impedance_info["joint_hold_baseline_torque"] = joint_hold_arm_torque.copy()
                arm_impedance_info["raw_residual_arm_torque"] = raw_residual_arm_torque.copy()
                arm_impedance_info["residual_arm_torque"] = residual_arm_torque.copy()
                arm_impedance_info["residual_torque_scale"] = residual_torque_scale
                arm_impedance_info["arm_torque"] = combined_arm_torque.copy()
                for robot_id in range(self.NUM_ROBOTS):
                    robot_info = arm_impedance_info["robots"][f"robot_{robot_id + 1}"]
                    robot_info["joint_hold_baseline_torque"] = joint_hold_arm_torque[robot_id].copy()
                    robot_info["raw_residual_arm_torque"] = raw_residual_arm_torque[robot_id].copy()
                    robot_info["residual_arm_torque"] = residual_arm_torque[robot_id].copy()
                    robot_info["residual_torque_scale"] = residual_torque_scale
                    robot_info["arm_torque"] = combined_arm_torque[robot_id].copy()
            else:
                arm_impedance_info["joint_hold_baseline_torque"] = np.zeros_like(joint_hold_arm_torque)
                arm_impedance_info["raw_residual_arm_torque"] = raw_residual_arm_torque.copy()
                arm_impedance_info["residual_arm_torque"] = residual_arm_torque.copy()
                arm_impedance_info["residual_torque_scale"] = residual_torque_scale
                for robot_id, arm_actuator_ids in enumerate((self.arm_actuator_ids,)):
                    self.data.ctrl[arm_actuator_ids] = residual_arm_torque[robot_id]
                arm_impedance_info["arm_torque"] = residual_arm_torque.copy()
            module_info["arm"].update(arm_impedance_info)
            torque = self.data.ctrl[self.actuator_ids].copy()
        if module_info["arm"].get("mode") == "eef_torque":
            arm_tracking_info = self.ctrl_eef_torque_tracking(
                desired_eef_pose=module_info["arm"]["desired_eef_pose"],
                desired_eef_twist=module_info["arm"]["desired_eef_twist"],
                desired_eef_acc=module_info["arm"].get("desired_eef_acc"),
            )
            module_info["arm"].update(arm_tracking_info)
            torque = self.data.ctrl[self.actuator_ids].copy()
        return {
            "mode": "command",
            "torque": torque,
            "target_qpos": target.copy(),
            "ddq_override_indices": override_indices.copy(),
            "ddq_override": ddq_override.copy(),
            "modules": module_info,
        }

    def _advance_physics(self, control_info: Dict) -> Dict:
        self.mount_disturbance = self._sample_mount_disturbance()
        for _ in range(self.num_micro_steps):
            self._apply_mount_disturbance(self.mount_disturbance)
            if self.prescribed_mount_qpos is not None:
                self._write_mount_qpos(self.prescribed_mount_qpos, zero_velocity=True)
            mujoco.mj_step(self.model, self.data)
            if self.prescribed_mount_qpos is not None:
                self._write_mount_qpos(self.prescribed_mount_qpos, zero_velocity=True)
        if self.prescribed_mount_qpos is not None:
            mujoco.mj_forward(self.model, self.data)
        self._sync_xr_observed_to_real()
        self._control_step_counter += 1
        self.render()

        return {
            "time": float(self.data.time),
            "ncon": int(self.data.ncon),
            "nefc": int(self.data.nefc),
            "action_names": tuple(self.joint_names),
            "mount_disturbance": self.mount_disturbance.copy(),
            "control": control_info,
        }

    def _command_start_target(self, command: Dict) -> np.ndarray:
        if "target_qpos" in command:
            return self._coerce_action(command["target_qpos"])
        if "action" in command:
            return self._coerce_action(command["action"])
        return self.action.copy()

    def _apply_base_command(self, base_command: Optional[Dict], target: np.ndarray) -> Dict:
        if base_command is None:
            return {"mode": "hold"}
        mode = base_command.get("mode", "position")
        if mode == "hold":
            return {"mode": mode}
        if mode == "passive":
            return {"mode": mode}
        if mode == "position":
            base_target = self._coerce_module_target(base_command["target"], "base.target", width=3)
            target[0:3] = base_target[0]
            return {"mode": mode, "target": base_target.copy()}
        if mode == "velocity":
            base_velocity = self._coerce_module_target(base_command["target"], "base.target", width=3)
            target[0:3] = self.base_qpos[0] + base_velocity[0] * self.timestep_control
            return {"mode": mode, "target": base_velocity.copy()}
        raise ValueError(f"unsupported base control mode: {mode}")

    def _apply_arm_command(self, arm_command: Optional[Dict], target: np.ndarray) -> Dict:
        if arm_command is None:
            return {"mode": "hold"}
        mode = arm_command.get("mode", "joint")
        if mode == "hold":
            return {"mode": mode}
        if mode == "joint":
            arm_target = self._coerce_module_target(arm_command["target"], "arm.target", width=6)
            target[3:9] = arm_target[0]
            return {"mode": mode, "target": arm_target.copy()}
        if mode == "eef_pose":
            q_seeds = arm_command.get("q_seeds")
            if q_seeds is None:
                q_seeds = target[3:9].reshape(1, 6)
            arm_action = self.compute_eef_pose_action(arm_command["target"], q_seeds=q_seeds)
            target[3:9] = arm_action[3:9]
            return {"mode": mode, "target": self._coerce_module_target(arm_command["target"], "arm.target", width=7)}
        if mode == "internal_force_impedance":
            desired_object_pose = self._coerce_object_pose_command(
                arm_command.get("desired_object_pose", arm_command.get("target")),
                "arm.desired_object_pose",
            )
            desired_object_twist = self._coerce_object_twist_command(
                arm_command.get("desired_object_twist", arm_command.get("velocity", np.zeros(6))),
                "arm.desired_object_twist",
            )
            desired_object_acc = self._coerce_object_twist_command(
                arm_command.get("desired_object_acc", np.zeros(6)),
                "arm.desired_object_acc",
            )
            desired_internal_wrench = arm_command.get("desired_internal_wrench")
            if desired_internal_wrench is not None:
                desired_internal_wrench = self._coerce_robot_wrench(desired_internal_wrench, "arm.desired_internal_wrench")
            return {
                "mode": mode,
                "desired_object_pose": desired_object_pose.copy(),
                "desired_object_twist": desired_object_twist.copy(),
                "desired_object_acc": desired_object_acc.copy(),
                "desired_internal_wrench": None if desired_internal_wrench is None else desired_internal_wrench.copy(),
                "use_joint_hold_baseline": bool(arm_command.get("use_joint_hold_baseline", False)),
                "residual_torque_scale": float(arm_command.get("residual_torque_scale", 1.0)),
                "use_si_feedback": bool(arm_command.get("use_si_feedback", True)),
            }
        if mode == "eef_internal_force_impedance":
            desired_eef_pose = self._coerce_robot_pose(
                arm_command.get("desired_eef_pose", arm_command.get("target")),
                "arm.desired_eef_pose",
            )
            desired_eef_twist = self._coerce_robot_twist(
                arm_command.get("desired_eef_twist", arm_command.get("velocity", np.zeros(6))),
                "arm.desired_eef_twist",
            )
            desired_eef_acc = self._coerce_robot_twist(
                arm_command.get("desired_eef_acc", np.zeros(6)),
                "arm.desired_eef_acc",
            )
            desired_internal_wrench = arm_command.get("desired_internal_wrench")
            if desired_internal_wrench is not None:
                desired_internal_wrench = self._coerce_robot_wrench(desired_internal_wrench, "arm.desired_internal_wrench")
            return {
                "mode": mode,
                "desired_eef_pose": desired_eef_pose.copy(),
                "desired_eef_twist": desired_eef_twist.copy(),
                "desired_eef_acc": desired_eef_acc.copy(),
                "desired_internal_wrench": None if desired_internal_wrench is None else desired_internal_wrench.copy(),
                "use_joint_hold_baseline": bool(arm_command.get("use_joint_hold_baseline", False)),
                "residual_torque_scale": float(arm_command.get("residual_torque_scale", 1.0)),
                "use_si_feedback": bool(arm_command.get("use_si_feedback", True)),
            }
        if mode == "eef_torque":
            desired_eef_pose = self._coerce_robot_pose(
                arm_command.get("desired_eef_pose", arm_command.get("target")),
                "arm.desired_eef_pose",
            )
            desired_eef_twist = self._coerce_robot_twist(
                arm_command.get("desired_eef_twist", arm_command.get("velocity", np.zeros(6))),
                "arm.desired_eef_twist",
            )
            desired_eef_acc = self._coerce_robot_twist(
                arm_command.get("desired_eef_acc", np.zeros(6)),
                "arm.desired_eef_acc",
            )
            return {
                "mode": mode,
                "desired_eef_pose": desired_eef_pose.copy(),
                "desired_eef_twist": desired_eef_twist.copy(),
                "desired_eef_acc": desired_eef_acc.copy(),
            }
        raise ValueError(f"unsupported arm control mode: {mode}")

    def _apply_gripper_command(self, gripper_command: Optional[Dict], target: np.ndarray) -> Tuple[Dict, np.ndarray, np.ndarray]:
        if gripper_command is None:
            return {"mode": "hold"}, np.array([], dtype=np.int32), np.array([], dtype=np.float64)
        mode = gripper_command.get("mode", "position")
        if mode == "hold":
            return {"mode": mode}, np.array([], dtype=np.int32), np.array([], dtype=np.float64)
        if mode == "position":
            gripper_target = self._coerce_robot_value(gripper_command["target"], "gripper.target")
            target[self.gripper_action_indices] = gripper_target
            return {"mode": mode, "target": gripper_target.copy()}, np.array([], dtype=np.int32), np.array([], dtype=np.float64)
        if mode == "force_impedance":
            robot_ids = self._coerce_robot_ids(gripper_command.get("robot_ids"))
            if "target" in gripper_command:
                gripper_target = self._coerce_robot_value(gripper_command["target"], "gripper.target")
                target[self.gripper_action_indices] = gripper_target
            impedance_info = self._compute_gripper_force_impedance(
                desired_width=gripper_command.get("desired_width", 0.06),
                desired_force=gripper_command.get("desired_force", 45.0),
                robot_ids=robot_ids,
            )
            module_info = {"mode": mode}
            module_info.update(impedance_info)
            return module_info, impedance_info["override_indices"], impedance_info["target_ddq"]
        raise ValueError(f"unsupported gripper control mode: {mode}")

    def _run_actuator_controller(
        self,
        target_qpos: Sequence[float],
        target_ddq_override: Optional[Sequence[float]] = None,
        override_indices: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        target = self._coerce_action(target_qpos)
        torque = self.controller.run(
            target,
            target_ddq_override=target_ddq_override,
            override_indices=override_indices,
        )
        self.action = target.copy()
        return torque.copy()

    def ctrl(self, target_qpos: Sequence[float]) -> np.ndarray:
        target = np.asarray(target_qpos, dtype=np.float64).reshape(-1)
        if target.shape != (self.num_actions,):
            raise ValueError(f"action must have shape ({self.num_actions},), got {target.shape}")

        return self._run_actuator_controller(target)

    def ctrl_gripper_force_impedance(
        self,
        target_qpos: Optional[Sequence[float]] = None,
        desired_width: Sequence[float] | float = 0.06,
        desired_force: Sequence[float] | float = 45.0,
        robot_ids: Optional[Sequence[int]] = None,
    ) -> Dict:
        """Control gripper fingertip force with a 1D impedance law.

        ``target_qpos`` is still the 10-D position target for base, arm, and
        nominal gripper positions.  For the selected grippers, the internal
        computed-torque controller overwrites the gripper target acceleration
        with the impedance output, so base and arm position control stay intact.
        """
        if target_qpos is None:
            target = self.action.copy()
        else:
            target = self._coerce_action(target_qpos)

        impedance_info = self._compute_gripper_force_impedance(desired_width, desired_force, robot_ids)
        torque = self._run_actuator_controller(
            target,
            target_ddq_override=impedance_info["target_ddq"],
            override_indices=impedance_info["override_indices"],
        )
        impedance_info = dict(impedance_info)
        impedance_info["torque"] = torque.copy()
        return impedance_info

    def ctrl_internal_force_impedance(
        self,
        desired_object_pose: Sequence[float],
        desired_object_twist: Sequence[float],
        desired_object_acc: Optional[Sequence[float]] = None,
        desired_internal_wrench: Optional[Sequence[float]] = None,
        use_si_feedback: bool = True,
    ) -> Dict:
        """由物体期望轨迹和内力阻抗生成单个机械臂的关节力矩。

        这个函数是论文式“内力阻抗层”和“机械臂力矩控制器”之间的桥：

        1.  输入世界坐标系下的物体期望轨迹
            ``desired_object_pose/twist/acc``。
        2.  根据当前刚性抓持几何，重构每个机器人的末端期望轨迹。
        3.  读取当前内力 ``F_I``。
        4.  对每个机器人，用 ``InternalForceImpedanceController`` 将
            ``F_I`` 和末端期望轨迹转换成修正参考轨迹
            ``x_c, dx_c, ddx_c``。
        5.  计算论文中的交叉耦合误差 ``s_i``。单机器人版本没有邻居，
            因此交叉积分项为0，只保留自身 ``ς_i`` 跟踪误差。
            ``s_i = ς_i + ∫Σ l_3,i (x_i,c - x_j,c - π_ji,d)dt``。
        6.  将 ``x_c, dx_c, ddx_c`` 输入
            ``SingleArmImpedanceTorqueController.run``。该控制器会读取
            运动中的机械臂基座位姿，并写入对应机械臂6个关节的 actuator
            torque。

        这个函数只覆盖机械臂6个 actuator 的 torque。底盘和夹爪命令已经在
        外层统一的 ``step`` 控制流程中写好，这里不会重新处理它们。

        ``desired_object_pose`` 是世界坐标系下被运输物体参考点的期望位姿。
        可以输入3维位置，此时使用当前物体姿态；也可以输入7维
        ``[x, y, z, qw, qx, qy, qz]``。``desired_object_twist`` 和
        ``desired_object_acc`` 是世界坐标系下的
        ``[vx, vy, vz, wx, wy, wz]``；如果输入3维，则表示纯平动。
        """
        desired_object_pose = self._coerce_object_pose_command(desired_object_pose, "desired_object_pose")
        desired_object_twist = self._coerce_object_twist_command(desired_object_twist, "desired_object_twist")
        desired_object_acc = self._coerce_object_twist_command(
            np.zeros(6) if desired_object_acc is None else desired_object_acc,
            "desired_object_acc",
        )
        # 如果为 None，每个阻抗控制器使用自己配置里的期望内力。
        # 如果传入数值，可以两个机器人共用，也可以为两个机器人分别指定。
        if desired_internal_wrench is None:
            desired_internal_wrench_by_robot = [None] * self.NUM_ROBOTS
        else:
            desired_internal_wrench_by_robot = self._coerce_robot_wrench(
                desired_internal_wrench,
                "desired_internal_wrench",
            )

        # 物体层期望轨迹 -> 每个机械臂自己的末端期望轨迹。
        # 抓持偏置由当前刚性抓持几何计算，因此如果物体沿期望轨迹运动，
        # 每个末端应该跟踪这里得到的 pose/twist/acc。
        desired_eef_pose, desired_eef_twist, desired_eef_acc = self._desired_eef_from_object_reference(
            desired_object_pose,
            desired_object_twist,
            desired_object_acc,
        )
        # 当前机械臂的默认内力 F_I：末端作用点处、末端坐标系表达的
        # 载荷分配残差。
        # 阻抗层使用它修正末端参考轨迹，而不是直接输出力/力矩。
        internal_wrench = self.internal_wrench_world

        x_c_poses = []
        dx_c_values = []
        ddx_c_values = []

        for robot_id in range(self.NUM_ROBOTS):
            impedance_controller = self.internal_force_impedance_controllers[robot_id]
            # 内力阻抗层：
            # 末端期望轨迹 + 当前 F_I -> 修正参考轨迹 x_c。
            # 这一层只计算参考轨迹，不直接写 MuJoCo 控制量。
            x_c_pose = impedance_controller.update(
                x_ed_pose=desired_eef_pose[robot_id],
                internal_wrench=internal_wrench[robot_id],
                desired_internal_wrench=desired_internal_wrench_by_robot[robot_id],
                dx_ed=desired_eef_twist[robot_id],
                ddx_ed=desired_eef_acc[robot_id],
            )
            dx_c = impedance_controller.dx_c.copy()
            ddx_c = impedance_controller.ddx_c.copy()
            x_c_poses.append(x_c_pose)
            dx_c_values.append(dx_c)
            ddx_c_values.append(ddx_c)

        x_c_poses = np.vstack(x_c_poses)
        dx_c_values = np.vstack(dx_c_values)
        ddx_c_values = np.vstack(ddx_c_values)

        # 论文中的 ς_i = x_i,e - x_i,c。这里用6维误差表示：
        # 前3维为世界系平动误差，后3维为 SO(3) log 姿态误差。
        eef_poses = self.eef_pose
        tracking_errors = np.vstack([
            self._pose_delta_world(eef_poses[robot_id], x_c_poses[robot_id])
            for robot_id in range(self.NUM_ROBOTS)
        ])

        # 论文中的积分项 ∫Σ l_3,i (x_i,c - x_j,c - π_ji,d)dt。
        # 单机器人没有邻居，因此这个积分项保持为0。
        coupling_integrands = np.zeros((self.NUM_ROBOTS, 6), dtype=np.float64)
        for robot_id in range(self.NUM_ROBOTS):
            for neighbor_id in range(self.NUM_ROBOTS):
                if neighbor_id == robot_id:
                    continue
                xc_relative = self._pose_delta_world(x_c_poses[robot_id], x_c_poses[neighbor_id])
                desired_relative = self._pose_delta_world(
                    desired_eef_pose[robot_id],
                    desired_eef_pose[neighbor_id],
                )
                coupling_integrands[robot_id] += self.internal_force_coupling_gain[robot_id] * (
                    xc_relative - desired_relative
                )
        self.internal_force_si_integral += coupling_integrands * self.timestep_control
        self.internal_force_si = tracking_errors + self.internal_force_si_integral

        arm_torques = []
        per_robot = {}
        for robot_id in range(self.NUM_ROBOTS):
            x_c_pose = x_c_poses[robot_id]
            dx_c = dx_c_values[robot_id]
            ddx_c = ddx_c_values[robot_id]
            # 机械臂力矩跟踪层：
            # x_c 轨迹 -> 6个关节力矩。真正的机械臂 actuator 控制量在这里写入。
            arm_torque = self.impedance_arm_torque_controllers[robot_id].run(
                x_c_pose_world=x_c_pose,
                dx_c_world=dx_c,
                ddx_c_world=ddx_c,
                si_world=self.internal_force_si[robot_id] if use_si_feedback else None,
                internal_wrench_world=internal_wrench[robot_id],
                paper_preview_si_world=self.internal_force_si[robot_id],
            )

            arm_torques.append(arm_torque)
            per_robot[f"robot_{robot_id + 1}"] = {
                "desired_eef_pose": desired_eef_pose[robot_id].copy(),
                "desired_eef_twist": desired_eef_twist[robot_id].copy(),
                "desired_eef_acc": desired_eef_acc[robot_id].copy(),
                "internal_wrench": internal_wrench[robot_id].copy(),
                "desired_internal_wrench": (
                    self.internal_force_impedance_controllers[robot_id].desired_internal_wrench.copy()
                    if desired_internal_wrench_by_robot[robot_id] is None
                    else desired_internal_wrench_by_robot[robot_id].copy()
                ),
                "x_c_pose": x_c_pose.copy(),
                "dx_c": dx_c.copy(),
                "ddx_c": ddx_c.copy(),
                "varsigma": tracking_errors[robot_id].copy(),
                "si_integrand": coupling_integrands[robot_id].copy(),
                "si_integral": self.internal_force_si_integral[robot_id].copy(),
                "si": self.internal_force_si[robot_id].copy(),
                "arm_torque": arm_torque.copy(),
                "impedance_state": self.internal_force_impedance_controllers[robot_id].state(),
                "arm_tracking_state": dict(self.impedance_arm_torque_controllers[robot_id].last_info),
            }

        return {
            "desired_object_pose": desired_object_pose.copy(),
            "desired_object_twist": desired_object_twist.copy(),
            "desired_object_acc": desired_object_acc.copy(),
            "desired_eef_pose": np.vstack(desired_eef_pose),
            "desired_eef_twist": np.vstack(desired_eef_twist),
            "desired_eef_acc": np.vstack(desired_eef_acc),
            "internal_wrench": internal_wrench.copy(),
            "use_si_feedback": bool(use_si_feedback),
            "x_c_pose": x_c_poses.copy(),
            "dx_c": dx_c_values.copy(),
            "ddx_c": ddx_c_values.copy(),
            "varsigma": tracking_errors.copy(),
            "si_integrand": coupling_integrands.copy(),
            "si_integral": self.internal_force_si_integral.copy(),
            "si": self.internal_force_si.copy(),
            "arm_torque": np.vstack(arm_torques),
            "robots": per_robot,
        }

    def ctrl_eef_internal_force_impedance(
        self,
        desired_eef_pose: Sequence[float],
        desired_eef_twist: Sequence[float],
        desired_eef_acc: Optional[Sequence[float]] = None,
        desired_internal_wrench: Optional[Sequence[float]] = None,
        use_si_feedback: bool = True,
    ) -> Dict:
        """直接用世界系末端期望轨迹生成单机械臂关节力矩。

        这个调试入口绕开“物体参考点 -> 抓取几何 -> 末端期望”的重构，
        适合在未抓住物体时单独检查 ``x_d -> x_c -> rho_dot_d -> tau``。
        """
        desired_eef_pose = self._coerce_robot_pose(desired_eef_pose, "desired_eef_pose")
        desired_eef_twist = self._coerce_robot_twist(desired_eef_twist, "desired_eef_twist")
        desired_eef_acc = self._coerce_robot_twist(
            np.zeros(6) if desired_eef_acc is None else desired_eef_acc,
            "desired_eef_acc",
        )
        if desired_internal_wrench is None:
            desired_internal_wrench_by_robot = [None] * self.NUM_ROBOTS
        else:
            desired_internal_wrench_by_robot = self._coerce_robot_wrench(
                desired_internal_wrench,
                "desired_internal_wrench",
            )

        internal_wrench = self.internal_wrench_world
        x_c_poses = []
        dx_c_values = []
        ddx_c_values = []
        for robot_id in range(self.NUM_ROBOTS):
            impedance_controller = self.internal_force_impedance_controllers[robot_id]
            x_c_pose = impedance_controller.update(
                x_ed_pose=desired_eef_pose[robot_id],
                internal_wrench=internal_wrench[robot_id],
                desired_internal_wrench=desired_internal_wrench_by_robot[robot_id],
                dx_ed=desired_eef_twist[robot_id],
                ddx_ed=desired_eef_acc[robot_id],
            )
            x_c_poses.append(x_c_pose)
            dx_c_values.append(impedance_controller.dx_c.copy())
            ddx_c_values.append(impedance_controller.ddx_c.copy())

        x_c_poses = np.vstack(x_c_poses)
        dx_c_values = np.vstack(dx_c_values)
        ddx_c_values = np.vstack(ddx_c_values)
        eef_poses = self.eef_pose
        tracking_errors = np.vstack([
            self._pose_delta_world(eef_poses[robot_id], x_c_poses[robot_id])
            for robot_id in range(self.NUM_ROBOTS)
        ])
        coupling_integrands = np.zeros((self.NUM_ROBOTS, 6), dtype=np.float64)
        self.internal_force_si_integral += coupling_integrands * self.timestep_control
        self.internal_force_si = tracking_errors + self.internal_force_si_integral

        arm_torques = []
        per_robot = {}
        for robot_id in range(self.NUM_ROBOTS):
            arm_torque = self.impedance_arm_torque_controllers[robot_id].run(
                x_c_pose_world=x_c_poses[robot_id],
                dx_c_world=dx_c_values[robot_id],
                ddx_c_world=ddx_c_values[robot_id],
                si_world=self.internal_force_si[robot_id] if use_si_feedback else None,
                internal_wrench_world=internal_wrench[robot_id],
                paper_preview_si_world=self.internal_force_si[robot_id],
            )
            arm_torques.append(arm_torque)
            per_robot[f"robot_{robot_id + 1}"] = {
                "desired_eef_pose": desired_eef_pose[robot_id].copy(),
                "desired_eef_twist": desired_eef_twist[robot_id].copy(),
                "desired_eef_acc": desired_eef_acc[robot_id].copy(),
                "internal_wrench": internal_wrench[robot_id].copy(),
                "desired_internal_wrench": (
                    self.internal_force_impedance_controllers[robot_id].desired_internal_wrench.copy()
                    if desired_internal_wrench_by_robot[robot_id] is None
                    else desired_internal_wrench_by_robot[robot_id].copy()
                ),
                "x_c_pose": x_c_poses[robot_id].copy(),
                "dx_c": dx_c_values[robot_id].copy(),
                "ddx_c": ddx_c_values[robot_id].copy(),
                "varsigma": tracking_errors[robot_id].copy(),
                "si_integrand": coupling_integrands[robot_id].copy(),
                "si_integral": self.internal_force_si_integral[robot_id].copy(),
                "si": self.internal_force_si[robot_id].copy(),
                "arm_torque": arm_torque.copy(),
                "impedance_state": self.internal_force_impedance_controllers[robot_id].state(),
                "arm_tracking_state": dict(self.impedance_arm_torque_controllers[robot_id].last_info),
            }

        return {
            "desired_object_pose": self.xr_real.copy(),
            "desired_object_twist": np.zeros(6, dtype=np.float64),
            "desired_object_acc": np.zeros(6, dtype=np.float64),
            "desired_eef_pose": desired_eef_pose.copy(),
            "desired_eef_twist": desired_eef_twist.copy(),
            "desired_eef_acc": desired_eef_acc.copy(),
            "internal_wrench": internal_wrench.copy(),
            "use_si_feedback": bool(use_si_feedback),
            "x_c_pose": x_c_poses.copy(),
            "dx_c": dx_c_values.copy(),
            "ddx_c": ddx_c_values.copy(),
            "varsigma": tracking_errors.copy(),
            "si_integrand": coupling_integrands.copy(),
            "si_integral": self.internal_force_si_integral.copy(),
            "si": self.internal_force_si.copy(),
            "arm_torque": np.vstack(arm_torques),
            "robots": per_robot,
        }

    def _compute_gripper_force_impedance(
        self,
        desired_width: Sequence[float] | float = 0.06,
        desired_force: Sequence[float] | float = 45.0,
        robot_ids: Optional[Sequence[int]] = None,
    ) -> Dict:
        robot_ids_tuple = self._coerce_robot_ids(robot_ids)
        desired_widths = self._coerce_robot_value(desired_width, "desired_width")
        desired_forces = self._coerce_robot_value(desired_force, "desired_force")

        override_indices = []
        ddq_overrides = []
        per_robot = {}
        touch_force = self.gripper_touch_force
        gripper_distance = self.gripper_distance
        gripper_jac = self.gripper_jac
        gripper_djac = self.gripper_djac
        gripper_qvel = self.gripper_qvel

        for robot_id in robot_ids_tuple:
            ddq = self.gripper_force_controllers[robot_id].update(
                desired_width=desired_widths[robot_id],
                desired_force=desired_forces[robot_id],
                touch_force=touch_force[robot_id],
                jac_1d=gripper_jac[robot_id],
                djac_1d=gripper_djac[robot_id],
                gripper_distance=gripper_distance[robot_id],
                gripper_velocity=gripper_qvel[robot_id],
            )
            override_indices.append(int(self.gripper_action_indices[robot_id]))
            ddq_overrides.append(ddq)
            robot_state = self.gripper_force_controllers[robot_id].state()
            robot_state.update(
                {
                    "target_ddq": float(ddq),
                    "desired_width": float(desired_widths[robot_id]),
                    "desired_force": float(desired_forces[robot_id]),
                    "gripper_distance": float(gripper_distance[robot_id]),
                    "touch_force": touch_force[robot_id].copy(),
                    "gripper_jac": float(gripper_jac[robot_id]),
                    "gripper_djac": float(gripper_djac[robot_id]),
                }
            )
            per_robot[f"robot_{robot_id + 1}"] = robot_state

        return {
            "override_indices": np.asarray(override_indices, dtype=np.int32),
            "target_ddq": np.asarray(ddq_overrides, dtype=np.float64),
            "robots": per_robot,
        }

    def ctrl_eef_torque_tracking(
        self,
        desired_eef_pose: Sequence[float],
        desired_eef_twist: Sequence[float],
        desired_eef_acc: Optional[Sequence[float]] = None,
    ) -> Dict:
        """直接用世界系末端参考调用当前机械臂力矩控制器。

        这个入口不经过内力阻抗层，因此 ``x_c == x_d``。它主要用于在
        未抓取、无闭链时调试底层末端力矩控制器，例如 SMC 追踪轨迹。
        """
        desired_eef_pose = self._coerce_robot_pose(desired_eef_pose, "desired_eef_pose")
        desired_eef_twist = self._coerce_robot_twist(desired_eef_twist, "desired_eef_twist")
        desired_eef_acc = self._coerce_robot_twist(
            np.zeros(6) if desired_eef_acc is None else desired_eef_acc,
            "desired_eef_acc",
        )

        eef_poses = self.eef_pose
        tracking_errors = np.vstack([
            self._pose_delta_world(eef_poses[robot_id], desired_eef_pose[robot_id])
            for robot_id in range(self.NUM_ROBOTS)
        ])
        self.internal_force_si_integral[:] = 0.0
        self.internal_force_si = tracking_errors.copy()

        internal_wrench = self.internal_wrench_world
        arm_torques = []
        per_robot = {}
        for robot_id in range(self.NUM_ROBOTS):
            arm_torque = self.impedance_arm_torque_controllers[robot_id].run(
                x_c_pose_world=desired_eef_pose[robot_id],
                dx_c_world=desired_eef_twist[robot_id],
                ddx_c_world=desired_eef_acc[robot_id],
                si_world=self.internal_force_si[robot_id],
                internal_wrench_world=internal_wrench[robot_id],
                paper_preview_si_world=self.internal_force_si[robot_id],
            )
            arm_torques.append(arm_torque)
            per_robot[f"robot_{robot_id + 1}"] = {
                "desired_eef_pose": desired_eef_pose[robot_id].copy(),
                "desired_eef_twist": desired_eef_twist[robot_id].copy(),
                "desired_eef_acc": desired_eef_acc[robot_id].copy(),
                "internal_wrench": internal_wrench[robot_id].copy(),
                "desired_internal_wrench": np.zeros(6, dtype=np.float64),
                "x_c_pose": desired_eef_pose[robot_id].copy(),
                "dx_c": desired_eef_twist[robot_id].copy(),
                "ddx_c": desired_eef_acc[robot_id].copy(),
                "varsigma": tracking_errors[robot_id].copy(),
                "si_integrand": np.zeros(6, dtype=np.float64),
                "si_integral": self.internal_force_si_integral[robot_id].copy(),
                "si": self.internal_force_si[robot_id].copy(),
                "arm_torque": arm_torque.copy(),
                "impedance_state": {},
                "arm_tracking_state": dict(self.impedance_arm_torque_controllers[robot_id].last_info),
            }

        arm_torques = np.vstack(arm_torques)
        return {
            "desired_object_pose": self.xr_real.copy(),
            "desired_object_twist": np.zeros(6, dtype=np.float64),
            "desired_object_acc": np.zeros(6, dtype=np.float64),
            "desired_eef_pose": desired_eef_pose.copy(),
            "desired_eef_twist": desired_eef_twist.copy(),
            "desired_eef_acc": desired_eef_acc.copy(),
            "internal_wrench": internal_wrench.copy(),
            "use_si_feedback": False,
            "x_c_pose": desired_eef_pose.copy(),
            "dx_c": desired_eef_twist.copy(),
            "ddx_c": desired_eef_acc.copy(),
            "varsigma": tracking_errors.copy(),
            "si_integrand": np.zeros_like(tracking_errors),
            "si_integral": self.internal_force_si_integral.copy(),
            "si": self.internal_force_si.copy(),
            "arm_torque": arm_torques.copy(),
            "robots": per_robot,
        }

    def step_gripper_force_impedance(
        self,
        target_qpos: Optional[Sequence[float]] = None,
        desired_width: Sequence[float] | float = 0.06,
        desired_force: Sequence[float] | float = 45.0,
        robot_ids: Optional[Sequence[int]] = None,
    ) -> Dict:
        command = {
            "gripper": {
                "mode": "force_impedance",
                "desired_width": desired_width,
                "desired_force": desired_force,
                "robot_ids": robot_ids,
            }
        }
        if target_qpos is not None:
            command["target_qpos"] = target_qpos
        return self.step(command)

    def ctrl_touch(self, target_qpos: Sequence[float], de: float = 0.06, fd: float = 45.0) -> Dict:
        """Compatibility alias for the old single-arm ``ctrl_touch`` naming."""
        return self.ctrl_gripper_force_impedance(target_qpos, desired_width=de, desired_force=fd)

    def ctrl_eef_pose(self, target_poses_world: Sequence[float]) -> np.ndarray:
        """Control the arm end-effector by a world-frame target pose.

        Args:
            target_poses_world: shape ``(7,)`` or ``(1, 7)``.  The pose is
                ``[x, y, z, qw, qx, qy, qz]`` in world frame.  The quaternion
                uses scalar-first ``wxyz`` order, matching ``quat2eul`` in
                ``transform_utils.py`` and ``rm65_analytical_ik_quat``.

        Returns:
            The 10-D target action sent to ``ctrl``.  Base and gripper targets
            are copied from ``self.action`` and are not changed.
        """
        action = self.compute_eef_pose_action(target_poses_world)
        self.ctrl(action)
        return action.copy()

    def compute_eef_pose_action(
        self,
        target_poses_world: Sequence[float],
        q_seeds: Optional[Sequence[Sequence[float]]] = None,
    ) -> np.ndarray:
        """Compute the 10-D action for a world-frame end-effector pose target.

        This method does not write controls or step the simulator.  Base and
        gripper targets are copied from ``self.action``.  ``q_seeds`` can be
        provided as shape ``(6,)`` or ``(1, 6)`` to keep IK branch selection close to an
        existing commanded trajectory.
        """
        poses_world = self._coerce_module_target(target_poses_world, "target_poses_world", width=7)
        action = self.action.copy()
        if q_seeds is None:
            q_seed_values = self.arm_qpos_left.reshape(1, 6)
        else:
            q_seed_values = self._coerce_module_target(q_seeds, "q_seeds", width=6)

        for robot_id in range(self.NUM_ROBOTS):
            pose_arm = self.world_pose_to_arm_base_pose(poses_world[robot_id], robot_id)
            solutions = rm65_analytical_ik_quat(
                target_pos=pose_arm[:3],
                target_quat_wxyz=pose_arm[3:7],
                d6_tcp_m=self.ik_d6_tcp_m,
                q_seed=q_seed_values[robot_id],
            )
            if solutions is None or len(solutions) == 0:
                raise ValueError(f"IK failed for robot {robot_id}: world target pose={poses_world[robot_id]}")
            action[3:9] = self._select_nearest_ik_solution(solutions, q_seed_values[robot_id])

        return action.copy()

    def site_pose(self, site_name: str) -> np.ndarray:
        """Return one site pose as ``[x, y, z, qw, qx, qy, qz]`` in world frame."""
        return self._site_pose(self._site_id(site_name))

    def site_poses(self, site_names: Sequence[str]) -> np.ndarray:
        """Return multiple site poses as rows of ``[x, y, z, qw, qx, qy, qz]``."""
        return np.vstack([self.site_pose(site_name) for site_name in site_names])

    def world_pose_to_arm_base_pose(self, pose_world: Sequence[float], robot_id: int) -> np.ndarray:
        """Convert a world-frame pose to the selected arm-root frame.

        Args:
            pose_world: ``[x, y, z, qw, qx, qy, qz]`` in world frame.
            robot_id: only ``0`` is valid in this single-robot environment.

        Returns:
            ``[x, y, z, qw, qx, qy, qz]`` expressed in that arm base frame.
        """
        if robot_id != 0:
            raise ValueError(f"robot_id must be 0 in the single-robot environment, got {robot_id}")
        pose_world = np.asarray(pose_world, dtype=np.float64).reshape(7)
        quat_world = normalize_quat_wxyz(pose_world[3:7])

        arm_body_id = self.arm_base_body_ids[robot_id]
        arm_pos_world = self.data.xpos[arm_body_id].copy()
        arm_quat_world = self.data.xquat[arm_body_id].copy()
        arm_rot_world = quat2mat(arm_quat_world)
        target_rot_world = quat2mat(quat_world)

        target_pos_arm = arm_rot_world.T @ (pose_world[:3] - arm_pos_world)
        target_rot_arm = arm_rot_world.T @ target_rot_world
        target_quat_arm = mat2quat(target_rot_arm)
        return np.concatenate([target_pos_arm, target_quat_arm])

    def physics_step(self) -> None:
        self.step(self.action)

    def fast_forward(self) -> None:
        mujoco.mj_forward(self.model, self.data)
        self.render(force=True)

    def render(self, force: bool = False) -> None:
        if self._viewer is None:
            return
        if not force and (self._control_step_counter % self.render_every_steps) != 0:
            return
        started = time.time()
        if self._viewer.is_running():
            self._viewer.sync()
        sleep_s = self._timestep - (time.time() - started)
        if sleep_s > 0.0:
            time.sleep(sleep_s)

    def close(self) -> None:
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None

    def monitor_memory_peaks(self) -> Tuple[int, int]:
        return int(self.data.ncon), int(self.data.nefc)

    def set_mount_disturbance(self, wrench: Sequence[float]) -> None:
        """Set the mean 6D wrench applied to the arm mount.

        ``wrench`` can be shape ``(6,)`` or ``(1, 6)``.  The component order is
        ``Fx, Fy, Fz, Tx, Ty, Tz`` in world frame.
        """
        self.mount_disturbance_bias = self._coerce_mount_wrench(wrench)
        self.mount_disturbance = self.mount_disturbance_bias.copy()

    def set_mount_qpos(
        self,
        qpos: Sequence[float],
        zero_velocity: bool = True,
        forward: bool = True,
        prescribe: bool = False,
    ) -> None:
        """Set the 6D arm-mount joint positions directly.

        ``qpos`` can be shape ``(6,)`` or ``(1, 6)``.  The component order is
        ``dx, dy, dz, roll, pitch, yaw``.  When
        ``prescribe`` is true, the same qpos is re-applied during every physics
        micro-step so closed-chain forces cannot move the mount joints away from
        the commanded disturbance.
        """
        mount_qpos = self._coerce_mount_qpos(qpos)
        self._write_mount_qpos(mount_qpos, zero_velocity=zero_velocity)
        self.prescribed_mount_qpos = mount_qpos.copy() if prescribe else None
        if forward:
            mujoco.mj_forward(self.model, self.data)

    def clear_mount_qpos_prescription(self, forward: bool = True) -> None:
        """Stop re-applying a prescribed arm-mount qpos during physics steps."""
        self.prescribed_mount_qpos = None
        if forward:
            mujoco.mj_forward(self.model, self.data)

    def _sync_xr_observed_to_real(self) -> None:
        """Baseline observer: every robot directly receives the true object pose."""
        self._xr_observed[:] = np.tile(self.xr_real.reshape(1, 7), (self.NUM_ROBOTS, 1))

    def set_grasp_welds(
        self,
        active: bool = True,
        robot_ids: Optional[Sequence[int]] = None,
        forward: bool = True,
    ) -> None:
        """Enable or disable the rigid weld between the end-effector and object grasp site.

        The welds are inactive by default and should usually be enabled after
        the gripper has closed around the object.  ``robot_ids`` only supports
        ``0`` in this single-robot environment.
        """
        for robot_id in self._coerce_robot_ids(robot_ids):
            self.data.eq_active[self.grasp_weld_eq_ids[robot_id]] = int(active)
        if forward:
            mujoco.mj_forward(self.model, self.data)

    def set_terrain_collision_mode(self, mode: str, forward: bool = True) -> None:
        """Switch between hfield contact and a hidden flat contact plane.

        ``"lunar"`` enables collision with the rendered hfield.  ``"flat"``
        (also accepted as ``"render"`` or ``"render_only"``) disables hfield
        collision while enabling the transparent plane retained in the generated
        lunar XML.  The latter keeps the original flat-ground contact behavior.
        """
        aliases = {
            "lunar": "lunar",
            "hfield": "lunar",
            "flat": "flat",
            "render": "flat",
            "render_only": "flat",
        }
        normalized_mode = aliases.get(str(mode).strip().lower())
        if normalized_mode is None:
            raise ValueError(
                "terrain collision mode must be one of "
                "'lunar', 'flat', 'render', or 'render_only'"
            )

        hfield_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, self.TERRAIN_HFIELD_GEOM
        )
        flat_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, self.TERRAIN_FLAT_CONTACT_GEOM
        )
        if hfield_id < 0 or flat_id < 0:
            raise ValueError(
                "Terrain collision switching requires geoms "
                f"'{self.TERRAIN_HFIELD_GEOM}' and "
                f"'{self.TERRAIN_FLAT_CONTACT_GEOM}'. Regenerate the lunar XML "
                "with generate_lunar_heightfield_xml.py."
            )

        if not hasattr(self, "_lunar_hfield_contact_bits"):
            self._lunar_hfield_contact_bits = (
                int(self.model.geom_contype[hfield_id]),
                int(self.model.geom_conaffinity[hfield_id]),
            )
        contype, conaffinity = self._lunar_hfield_contact_bits
        if contype == 0 or conaffinity == 0:
            raise ValueError("The lunar hfield has no enabled collision bits to restore.")

        if normalized_mode == "lunar":
            self.model.geom_contype[hfield_id] = contype
            self.model.geom_conaffinity[hfield_id] = conaffinity
            self.model.geom_contype[flat_id] = 0
            self.model.geom_conaffinity[flat_id] = 0
        else:
            self.model.geom_contype[hfield_id] = 0
            self.model.geom_conaffinity[hfield_id] = 0
            self.model.geom_contype[flat_id] = contype
            self.model.geom_conaffinity[flat_id] = conaffinity

        self.terrain_collision_mode = normalized_mode
        if forward:
            mujoco.mj_forward(self.model, self.data)

    def _make_initial_action(self) -> np.ndarray:
        gripper = np.array([self.DEFAULT_GRIPPER_QPOS], dtype=np.float64)
        return np.concatenate([
            self.DEFAULT_BASE_QPOS,
            self.DEFAULT_ARM_QPOS,
            gripper,
        ])

    def _set_actuated_qpos(self, qpos: np.ndarray) -> None:
        self.data.qpos[self.qpos_adrs] = qpos
        self.data.qvel[self.dof_adrs] = 0.0

    def _set_freejoint_qpos(self, joint_id: int, qpos: Sequence[float]) -> None:
        qpos = np.asarray(qpos, dtype=np.float64).reshape(-1)
        if qpos.shape != (7,):
            raise ValueError(f"freejoint qpos must have shape (7,), got {qpos.shape}")
        qadr = self.model.jnt_qposadr[joint_id]
        dadr = self.model.jnt_dofadr[joint_id]
        self.data.qpos[qadr : qadr + 7] = qpos
        self.data.qvel[dadr : dadr + 6] = 0.0

    def _model_freejoint_qpos(self, joint_id: int) -> np.ndarray:
        qadr = self.model.jnt_qposadr[joint_id]
        return self.model.qpos0[qadr : qadr + 7].copy()

    def _body_pose(self, body_id: int) -> np.ndarray:
        return np.concatenate([self.data.xpos[body_id].copy(), self.data.xquat[body_id].copy()])

    def _site_pose(self, site_id: int) -> np.ndarray:
        quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, self.data.site_xmat[site_id].reshape(9))
        return np.concatenate([self.data.site_xpos[site_id].copy(), quat])

    @staticmethod
    def _select_nearest_ik_solution(solutions: np.ndarray, q_seed: np.ndarray) -> np.ndarray:
        solutions = np.asarray(solutions, dtype=np.float64).reshape(-1, 6)
        q_seed = np.asarray(q_seed, dtype=np.float64).reshape(6)
        diff = (solutions - q_seed + np.pi) % (2.0 * np.pi) - np.pi
        return solutions[int(np.argmin(np.linalg.norm(diff, axis=1)))].copy()

    def _sensor_dict(self) -> Dict[str, np.ndarray]:
        sensors = {}
        for sensor_id in range(self.model.nsensor):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SENSOR, sensor_id)
            adr = self.model.sensor_adr[sensor_id]
            dim = self.model.sensor_dim[sensor_id]
            sensors[name] = self.data.sensordata[adr : adr + dim].copy()
        return sensors

    def _sample_mount_disturbance(self) -> np.ndarray:
        if not np.any(self.mount_disturbance_std):
            return self.mount_disturbance_bias.copy()
        return self.mount_disturbance_bias + np.random.randn(self.NUM_ROBOTS, 6) * self.mount_disturbance_std

    def _apply_mount_disturbance(self, wrench: np.ndarray) -> None:
        self.data.xfrc_applied[:] = 0.0
        for row, body_id in enumerate(self.mount_body_ids):
            self.data.xfrc_applied[body_id, :] = wrench[row]

    def _expand_gain(self, key: str, default: Sequence[float]) -> np.ndarray:
        value = np.asarray(self.config.get(key, default), dtype=np.float64)
        if value.ndim == 0:
            return np.full(self.num_actions, float(value), dtype=np.float64)
        value = value.reshape(-1)
        if value.shape != (self.num_actions,):
            raise ValueError(f"{key} must be scalar or shape ({self.num_actions},), got {value.shape}")
        return value.copy()

    def _expand_mount_wrench(self, key: str, default: float) -> np.ndarray:
        value = self.config.get(key, default)
        return self._coerce_mount_wrench(value)

    @staticmethod
    def _coerce_mount_wrench(value: Sequence[float]) -> np.ndarray:
        value = np.asarray(value, dtype=np.float64)
        if value.ndim == 0:
            return np.full((1, 6), float(value), dtype=np.float64)
        if value.shape == (1, 6):
            return value.copy()
        value = value.reshape(-1)
        if value.shape == (6,):
            return value.reshape(1, 6).astype(np.float64)
        raise ValueError(f"mount disturbance must be scalar, 6-D, or (1, 6), got shape {value.shape}")

    @staticmethod
    def _coerce_mount_qpos(qpos: Sequence[float]) -> np.ndarray:
        value = np.asarray(qpos, dtype=np.float64)
        if value.shape == (1, 6):
            return value.copy()
        value = value.reshape(-1)
        if value.shape == (6,):
            return value.reshape(1, 6).astype(np.float64)
        raise ValueError(f"mount qpos must be 6-D or (1, 6), got shape {value.shape}")

    @staticmethod
    def _skew(vector: Sequence[float]) -> np.ndarray:
        x, y, z = np.asarray(vector, dtype=np.float64).reshape(3)
        return np.array([
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ], dtype=np.float64)

    @staticmethod
    def _pose_delta_world(first_pose: Sequence[float], second_pose: Sequence[float]) -> np.ndarray:
        """计算世界系下的6维位姿差 ``first_pose - second_pose``。

        前3维是平动差；后3维是 SO(3) log 姿态误差，对应
        ``Log(R_first R_second^T)``。该函数用于把论文中形式上的
        ``x_i - x_j`` 扩展到当前项目的 7维 pose 表示。
        """
        first_pose = np.asarray(first_pose, dtype=np.float64).reshape(7)
        second_pose = np.asarray(second_pose, dtype=np.float64).reshape(7)
        pos_delta = first_pose[:3] - second_pose[:3]
        first_rot = quat2mat(normalize_quat_wxyz(first_pose[3:7]))
        second_rot = quat2mat(normalize_quat_wxyz(second_pose[3:7]))
        quat_delta = normalize_quat_wxyz(mat2quat(first_rot @ second_rot.T))
        if quat_delta[0] < 0.0:
            quat_delta = -quat_delta
        return np.concatenate([pos_delta, quat2axisangle(quat_delta)])

    def _write_mount_qpos(self, mount_qpos: np.ndarray, zero_velocity: bool = True) -> None:
        for row, qpos_adrs in enumerate(self.mount_qpos_adrs):
            self.data.qpos[qpos_adrs] = mount_qpos[row]
        if zero_velocity:
            for dof_adrs in self.mount_dof_adrs:
                self.data.qvel[dof_adrs] = 0.0

    def _coerce_action(self, action: Sequence[float]) -> np.ndarray:
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        if action.shape != (self.num_actions,):
            raise ValueError(f"action must have shape ({self.num_actions},), got {action.shape}")
        return action.copy()

    @staticmethod
    def _coerce_module_target(value: Sequence[float], name: str, width: int) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float64)
        if arr.shape == (1, width):
            return arr.copy()
        arr = arr.reshape(-1)
        if arr.shape == (width,):
            return arr.reshape(1, width).astype(np.float64)
        raise ValueError(f"{name} must have shape ({width},) or (1, {width}), got {arr.shape}")

    def _gripper_force_controller_config(self, robot_id: int) -> Dict:
        config = self.config.get("gripper_force_impedance", {})
        if isinstance(config, (list, tuple)):
            return dict(config[robot_id])
        return dict(config)

    def _internal_force_impedance_config(self, robot_id: int) -> Dict:
        config = self.config.get("internal_force_impedance", {})
        if isinstance(config, (list, tuple)):
            return dict(config[robot_id])
        return dict(config)

    def _impedance_arm_controller_config(self, robot_id: int) -> Dict:
        config = self.config.get("impedance_arm_controller", {})
        if isinstance(config, (list, tuple)):
            return dict(config[robot_id])
        return dict(config)

    def _desired_eef_from_object_reference(
        self,
        desired_object_pose: np.ndarray,
        desired_object_twist: np.ndarray,
        desired_object_acc: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        current_object_poses = self.xr
        current_eef_poses = self.eef_pose
        desired_object_rot = quat2mat(desired_object_pose[3:7])
        desired_linear_vel = desired_object_twist[:3]
        desired_angular_vel = desired_object_twist[3:6]
        desired_linear_acc = desired_object_acc[:3]
        desired_angular_acc = desired_object_acc[3:6]

        desired_eef_poses = []
        desired_eef_twists = []
        desired_eef_accs = []

        for robot_id in range(self.NUM_ROBOTS):
            object_pose = current_object_poses[robot_id]
            eef_pose = current_eef_poses[robot_id]
            object_rot = quat2mat(object_pose[3:7])
            eef_rot = quat2mat(eef_pose[3:7])

            grasp_offset_object = object_rot.T @ (eef_pose[:3] - object_pose[:3])
            grasp_rot_object = object_rot.T @ eef_rot
            grasp_offset_world_desired = desired_object_rot @ grasp_offset_object

            eef_pos_desired = desired_object_pose[:3] + grasp_offset_world_desired
            eef_rot_desired = desired_object_rot @ grasp_rot_object
            eef_pose_desired = np.concatenate([eef_pos_desired, normalize_quat_wxyz(mat2quat(eef_rot_desired))])

            eef_linear_vel_desired = desired_linear_vel + np.cross(desired_angular_vel, grasp_offset_world_desired)
            eef_angular_vel_desired = desired_angular_vel.copy()
            eef_linear_acc_desired = (
                desired_linear_acc
                + np.cross(desired_angular_acc, grasp_offset_world_desired)
                + np.cross(desired_angular_vel, np.cross(desired_angular_vel, grasp_offset_world_desired))
            )
            eef_angular_acc_desired = desired_angular_acc.copy()

            desired_eef_poses.append(eef_pose_desired)
            desired_eef_twists.append(np.concatenate([eef_linear_vel_desired, eef_angular_vel_desired]))
            desired_eef_accs.append(np.concatenate([eef_linear_acc_desired, eef_angular_acc_desired]))

        return np.vstack(desired_eef_poses), np.vstack(desired_eef_twists), np.vstack(desired_eef_accs)

    def _coerce_object_pose_command(self, value: Sequence[float], name: str) -> np.ndarray:
        if value is None:
            raise ValueError(f"{name} is required")
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
        if arr.shape == (3,):
            return np.concatenate([arr, self.xr_real[3:7].copy()])
        if arr.shape == (7,):
            pose = arr.copy()
            pose[3:7] = normalize_quat_wxyz(pose[3:7])
            return pose
        raise ValueError(f"{name} must have shape (3,) or (7,), got {arr.shape}")

    @staticmethod
    def _coerce_object_twist_command(value: Sequence[float], name: str) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
        if arr.shape == (3,):
            return np.concatenate([arr, np.zeros(3, dtype=np.float64)])
        if arr.shape == (6,):
            return arr.copy()
        raise ValueError(f"{name} must have shape (3,) or (6,), got {arr.shape}")

    @staticmethod
    def _coerce_robot_wrench(value: Sequence[float], name: str) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float64)
        if arr.shape == (1, 6):
            return arr.copy()
        arr = arr.reshape(-1)
        if arr.shape == (6,):
            return arr.reshape(1, 6).astype(np.float64)
        raise ValueError(f"{name} must have shape (6,) or (1, 6), got {arr.shape}")

    @staticmethod
    def _coerce_robot_pose(value: Sequence[float], name: str) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float64)
        if arr.shape == (1, 7):
            poses = arr.copy()
        else:
            arr = arr.reshape(-1)
            if arr.shape != (7,):
                raise ValueError(f"{name} must have shape (7,) or (1, 7), got {arr.shape}")
            poses = arr.reshape(1, 7).astype(np.float64)
        poses[:, 3:7] = np.vstack([normalize_quat_wxyz(quat) for quat in poses[:, 3:7]])
        return poses

    @staticmethod
    def _coerce_robot_twist(value: Sequence[float], name: str) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float64)
        if arr.shape == (1, 6):
            return arr.copy()
        arr = arr.reshape(-1)
        if arr.shape == (6,):
            return arr.reshape(1, 6).astype(np.float64)
        raise ValueError(f"{name} must have shape (6,) or (1, 6), got {arr.shape}")

    @staticmethod
    def _coerce_robot_value(value: Sequence[float] | float, name: str) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float64)
        if arr.ndim == 0:
            return np.full(1, float(arr), dtype=np.float64)
        arr = arr.reshape(-1)
        if arr.shape != (1,):
            raise ValueError(f"{name} must be scalar or shape (1,), got {arr.shape}")
        return arr.copy()

    @staticmethod
    def _coerce_robot_ids(robot_ids: Optional[Sequence[int]]) -> Tuple[int, ...]:
        if robot_ids is None:
            return (0,)
        if np.isscalar(robot_ids):
            robot_ids_tuple = (int(robot_ids),)
        else:
            robot_ids_tuple = tuple(int(robot_id) for robot_id in robot_ids)
        if not robot_ids_tuple:
            raise ValueError("robot_ids must not be empty")
        for robot_id in robot_ids_tuple:
            if robot_id != 0:
                raise ValueError(f"robot_ids entries must be 0 in the single-robot environment, got {robot_id}")
        return robot_ids_tuple

    def _sensor_data(self, sensor_id: int) -> np.ndarray:
        adr = self.model.sensor_adr[sensor_id]
        dim = self.model.sensor_dim[sensor_id]
        return self.data.sensordata[adr : adr + dim].copy()

    def _name_id(self, obj_type: mujoco.mjtObj, name: str) -> int:
        obj_id = mujoco.mj_name2id(self.model, obj_type, name)
        if obj_id < 0:
            raise ValueError(f"MuJoCo object not found: {obj_type.name} '{name}'")
        return obj_id

    def _joint_id(self, name: str) -> int:
        return self._name_id(mujoco.mjtObj.mjOBJ_JOINT, name)

    def _actuator_id(self, name: str) -> int:
        return self._name_id(mujoco.mjtObj.mjOBJ_ACTUATOR, name)

    def _equality_id(self, name: str) -> int:
        return self._name_id(mujoco.mjtObj.mjOBJ_EQUALITY, name)

    def _sensor_id(self, name: str) -> int:
        return self._name_id(mujoco.mjtObj.mjOBJ_SENSOR, name)

    def _site_id(self, name: str) -> int:
        return self._name_id(mujoco.mjtObj.mjOBJ_SITE, name)

    def _body_id(self, name: str) -> int:
        return self._name_id(mujoco.mjtObj.mjOBJ_BODY, name)
    
    @property
    def num_actions(self) -> int:
        return len(self.joint_names)

    @property
    def arm_qpos(self) -> np.ndarray:
        return self.data.qpos[self.qpos_adrs].copy()

    @property
    def arm_qvel(self) -> np.ndarray:
        return self.data.qvel[self.dof_adrs].copy()

    @property
    def gripper_qpos(self) -> np.ndarray:
        return self.data.qpos[self.gripper_qpos_adrs].copy()

    @property
    def gripper_qvel(self) -> np.ndarray:
        return self.data.qvel[self.gripper_dof_adrs].copy()

    @property
    def gripper_touch_force(self) -> np.ndarray:
        return np.vstack([
            np.array([self._sensor_data(sensor_id)[0] for sensor_id in sensor_ids], dtype=np.float64)
            for sensor_ids in self.gripper_touch_sensor_ids
        ])

    @property
    def gripper_distance(self) -> np.ndarray:
        distances = []
        for site_ids in self.gripper_site_ids:
            pos = self.data.site_xpos[site_ids]
            distances.append(float(np.linalg.norm(pos[1] - pos[0])))
        return np.asarray(distances, dtype=np.float64)

    @property
    def gripper_jac(self) -> np.ndarray:
        theta_offset = 42.79 / 180.0 * np.pi
        gripper_l = 0.055
        return -2.0 * gripper_l * np.sin(theta_offset - self.gripper_qpos)

    @property
    def gripper_djac(self) -> np.ndarray:
        theta_offset = 42.79 / 180.0 * np.pi
        gripper_l = 0.055
        return 2.0 * gripper_l * np.cos(theta_offset - self.gripper_qpos) * self.gripper_qvel

    @property
    def eef_wrench_raw(self) -> np.ndarray:
        return np.vstack([
            np.concatenate([
                self._sensor_data(force_sensor_id),
                self._sensor_data(torque_sensor_id),
            ])
            for force_sensor_id, torque_sensor_id in zip(self.eef_force_sensor_ids, self.eef_torque_sensor_ids)
        ])

    @property
    def eef_wrench_world(self) -> np.ndarray:
        wrench_world = []
        for wrench_site_id, wrench_raw in zip(self.eef_wrench_site_ids, self.eef_wrench_raw):
            rot = self.data.site_xmat[wrench_site_id].reshape(3, 3)
            wrench_world.append(np.concatenate([rot @ wrench_raw[:3], rot @ wrench_raw[3:6]]))
        return np.vstack(wrench_world)

    @property
    def eef_wrench_at_eef_world(self) -> np.ndarray:
        """Return wrist F/T sensor wrench shifted to the end-effector site.

        The returned wrench is still expressed in the world frame and ordered as
        ``[Fx, Fy, Fz, Tx, Ty, Tz]``.  The force is unchanged by the point
        shift; the torque is translated from the wrench sensor site to the EEF
        site using ``tau_eef = tau_sensor + (p_sensor - p_eef) x force``.
        """
        wrench_world = self.eef_wrench_world
        wrench_site_pos = self.data.site_xpos[self.eef_wrench_site_ids].copy()
        eef_site_pos = self.data.site_xpos[self.eef_site_ids].copy()
        wrench_at_eef = []

        for wrench, sensor_pos, eef_pos in zip(wrench_world, wrench_site_pos, eef_site_pos):
            force = wrench[:3]
            torque_at_sensor = wrench[3:6]
            torque_at_eef = torque_at_sensor + np.cross(sensor_pos - eef_pos, force)
            wrench_at_eef.append(np.concatenate([force, torque_at_eef]))

        return np.vstack(wrench_at_eef)

    @property
    def gripper_force_impedance_state(self) -> Tuple[Dict[str, float], ...]:
        return tuple(controller.state() for controller in self.gripper_force_controllers)

    @property
    def internal_force_impedance_state(self) -> Tuple[Dict[str, np.ndarray], ...]:
        return tuple(controller.state() for controller in self.internal_force_impedance_controllers)

    @property
    def arm_qpos_left(self) -> np.ndarray:
        return self.data.qpos[self.arm_qpos_adrs].copy()

    @property
    def arm_mass_matrices(self) -> np.ndarray:
        """Pinocchio arm-plus-fixed-gripper inertia matrix."""

        return self.pinocchio_arm_dynamics[0].mass_matrix(self.arm_qpos_left)[None, :, :]

    @property
    def arm_jacobians_world(self) -> np.ndarray:
        """World-frame ``Jr`` for the six joints of the arm.

        The returned shape is ``(1, 6, 6)``.  It is evaluated from the current
        MuJoCo kinematic state, so base/mount motion is reflected immediately
        (a pure rigid translation can of course leave the joint Jacobian
        numerically unchanged).
        """
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, int(self.eef_site_ids[0]))
        dof_adrs = self.model.jnt_dofadr[self.arm_joint_ids]
        jacobian = np.vstack((jacp[:, dof_adrs], jacr[:, dof_adrs]))
        return jacobian[None, :, :]

    @property
    def arm_Dr0_matrices(self) -> np.ndarray:
        """Return ``D_r0 = Jr^{+T} Mr Jr^+`` with shape ``(1, 6, 6)``."""
        jacobian = self.arm_jacobians_world[0]
        mass = self.arm_mass_matrices[0]
        jacobian_pinv = np.linalg.pinv(jacobian)
        return (jacobian_pinv.T @ mass @ jacobian_pinv)[None, :, :]

    @property
    def Jr(self) -> np.ndarray:
        """Notation alias for :attr:`arm_jacobians_world`."""
        return self.arm_jacobians_world

    @property
    def Dr0(self) -> np.ndarray:
        """Notation alias for :attr:`arm_Dr0_matrices`."""
        return self.arm_Dr0_matrices

    @property
    def base_qpos(self) -> np.ndarray:
        return self.data.qpos[self.base_qpos_adrs].copy().reshape(1, 3)

    @property
    def mount_qpos(self) -> np.ndarray:
        return np.vstack([self.data.qpos[qpos_adrs].copy() for qpos_adrs in self.mount_qpos_adrs])

    @property
    def object_qpos(self) -> np.ndarray:
        qadr = self.model.jnt_qposadr[self.object_joint_id]
        return self.data.qpos[qadr : qadr + 7].copy()

    @property
    def object_qvel(self) -> np.ndarray:
        dadr = self.model.jnt_dofadr[self.object_joint_id]
        return self.data.qvel[dadr : dadr + 6].copy()

    @property
    def xr_real(self) -> np.ndarray:
        """Objective object reference pose in world frame.

        Returns the transport object's center pose as
        ``[x, y, z, qw, qx, qy, qz]``.  This is the true/reference-point state
        used by the baseline controller, not an observer estimate.
        """
        return self.object_qpos

    @property
    def xr(self) -> np.ndarray:
        """Per-robot observed object reference pose in world frame.

        Returns shape ``(1, 7)``.  In the current baseline, the row is copied
        directly from ``xr_real``; later this can be replaced by an observer.
        """
        return self._xr_observed.copy()

    @property
    def dxr_real(self) -> np.ndarray:
        """Objective object reference twist in world frame.

        Returns the freejoint velocity as ``[vx, vy, vz, wx, wy, wz]``.
        """
        return self.object_qvel

    @property
    def object_mass(self) -> float:
        return float(self.model.body_mass[self.object_body_id])

    @property
    def object_com_from_ref_world(self) -> np.ndarray:
        return self.data.xipos[self.object_body_id].copy() - self.xr_real[:3]

    @property
    def object_gravity_balance_wrench_world(self) -> np.ndarray:
        """Reference-point wrench that balances object gravity in world frame."""
        f_support_world = -self.object_mass * self.model.opt.gravity.copy()
        tau_support_world = np.cross(self.object_com_from_ref_world, f_support_world)
        return np.concatenate([f_support_world, tau_support_world])

    @property
    def object_pose(self) -> np.ndarray:
        return self.object_qpos

    @property
    def eef_pose(self) -> np.ndarray:
        return np.vstack([self._site_pose(site_id) for site_id in self.eef_site_ids])

    @property
    def grasp_points_world(self) -> np.ndarray:
        """Return the EEF grasp point used by the grasp matrix.

        Shape is ``(1, 3)`` in world frame.  This is the EEF site where
        ``eef_wrench_at_eef_world`` is expressed.
        """
        return self.data.site_xpos[self.eef_site_ids].copy()

    @property
    def grasp_matrix_world(self) -> np.ndarray:
        """Return the stacked world-frame grasp matrix from EEF wrenches to object wrench.

        Wrench order is ``[Fx, Fy, Fz, Tx, Ty, Tz]``.  If
        ``w_e`` is a stacked 6-D vector of the EEF wrench expressed at the EEF
        site in world frame, then
        ``w_ref = grasp_matrix_world @ w_e`` gives the equivalent wrench at
        ``xr_real[:3]`` in world frame.
        """
        return self._grasp_matrix_world_from_reference_positions(
            np.tile(self.xr_real[:3].reshape(1, 3), (self.NUM_ROBOTS, 1))
        )

    @property
    def grasp_matrix_blocks_world(self) -> np.ndarray:
        """Return local 6x6 blocks ``G_i`` mapping EEF-site wrenches to ``xr_real``."""
        return self._grasp_matrix_blocks_world_from_reference_positions(
            np.tile(self.xr_real[:3].reshape(1, 3), (self.NUM_ROBOTS, 1))
        )

    def _grasp_matrix_world_from_reference_positions(self, reference_positions: np.ndarray) -> np.ndarray:
        return np.hstack([
            self._grasp_matrix_blocks_world_from_reference_positions(reference_positions)[robot_id]
            for robot_id in range(self.NUM_ROBOTS)
        ])

    def _grasp_matrix_blocks_world_from_reference_positions(self, reference_positions: np.ndarray) -> np.ndarray:
        reference_positions = np.asarray(reference_positions, dtype=np.float64).reshape(self.NUM_ROBOTS, 3)
        grasp_blocks = np.zeros((self.NUM_ROBOTS, 6, 6), dtype=np.float64)
        for robot_id, grasp_pos in enumerate(self.grasp_points_world):
            r = grasp_pos - reference_positions[robot_id]
            grasp_blocks[robot_id, :3, :3] = np.eye(3)
            grasp_blocks[robot_id, 3:6, :3] = self._skew(r)
            grasp_blocks[robot_id, 3:6, 3:6] = np.eye(3)
        return grasp_blocks

    @property
    def active_grasp_matrix_blocks_world(self) -> np.ndarray:
        """Single-robot compatibility property for the active local grasp block."""
        return self.grasp_matrix_blocks_world

    def set_load_allocation_ref_wrench_world(self, value: Sequence[float]) -> None:
        """Set ``F_i,E^{r,w}``, the expected load at the object reference point."""
        self.load_allocation_ref_wrench_world = self._coerce_robot_wrench(
            value,
            "load_allocation_ref_wrench_world",
        )

    def _coerce_grasp_matrix_blocks(self, grasp_matrix: Optional[np.ndarray]) -> np.ndarray:
        if grasp_matrix is None:
            return self.grasp_matrix_blocks_world
        grasp_matrix = np.asarray(grasp_matrix, dtype=np.float64)
        if grasp_matrix.shape == (self.NUM_ROBOTS, 6, 6):
            return grasp_matrix.copy()
        if grasp_matrix.shape == (6, 6 * self.NUM_ROBOTS):
            return np.stack([
                grasp_matrix[:, 6 * robot_id : 6 * (robot_id + 1)]
                for robot_id in range(self.NUM_ROBOTS)
            ])
        raise ValueError(
            f"grasp_matrix must have shape ({self.NUM_ROBOTS}, 6, 6) or (6, {6 * self.NUM_ROBOTS}), got {grasp_matrix.shape}"
        )

    def _wrench_world_to_eef_local(self, wrench_world: np.ndarray) -> np.ndarray:
        wrench_world = np.asarray(wrench_world, dtype=np.float64).reshape(self.NUM_ROBOTS, 6)
        wrench_local = np.zeros_like(wrench_world)
        for robot_id, eef_site_id in enumerate(self.eef_site_ids):
            rot = self.data.site_xmat[eef_site_id].reshape(3, 3)
            wrench_local[robot_id, :3] = rot.T @ wrench_world[robot_id, :3]
            wrench_local[robot_id, 3:6] = rot.T @ wrench_world[robot_id, 3:6]
        return wrench_local

    def compute_load_distribution_qp(self, grasp_matrix: Optional[np.ndarray] = None) -> Dict[str, object]:
        """Compute QP load distribution ``F_i,E^{e,w}`` for gravity support."""
        G_blocks = self._coerce_grasp_matrix_blocks(grasp_matrix)
        G = np.hstack([G_blocks[robot_id] for robot_id in range(self.NUM_ROBOTS)])
        W_g = self.object_gravity_balance_wrench_world
        result = solve_load_distribution_qp(
            grasp_matrix=G,
            target_wrench=W_g,
            safe_limits=self.F_EE_SAFE_LIMITS,
            alpha_f=self.load_distribution_alpha_f,
            alpha_tau=self.load_distribution_alpha_tau,
            tol=self.load_distribution_tol,
        )
        F_E_ee_world = np.asarray(result["u"], dtype=np.float64).reshape(self.NUM_ROBOTS, 6)
        F_E_ref_world = np.vstack([
            G_blocks[robot_id] @ F_E_ee_world[robot_id]
            for robot_id in range(self.NUM_ROBOTS)
        ])
        result["F_E_ee_world"] = F_E_ee_world
        result["F_E_ref_world"] = F_E_ref_world
        result["W_g"] = W_g.copy()
        result["grasp_matrix_blocks_world"] = G_blocks
        self.last_load_distribution_qp = dict(result)
        if not result["success"]:
            warnings.warn(
                "Load distribution QP failed: "
                f"{result['message']} "
                f"balance_error={result['balance_error']:.3e}, "
                f"bounds_violation={result['bounds_violation']:.3e}",
                RuntimeWarning,
            )
        return result

    def compute_internal_wrench_components(
        self,
        eef_wrench_world: Optional[Sequence[float]] = None,
        load_allocation_ref_wrench_world: Optional[Sequence[float]] = None,
        grasp_matrix: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Compute load-allocation residual internal wrench components."""
        if eef_wrench_world is None:
            F_ee_meas_world = self.eef_wrench_at_eef_world.copy()
        else:
            F_ee_meas_world = self._coerce_robot_wrench(eef_wrench_world, "eef_wrench_world")
        G_blocks = self._coerce_grasp_matrix_blocks(grasp_matrix)

        if load_allocation_ref_wrench_world is None:
            load_allocation_ref_wrench_world = self.load_allocation_ref_wrench_world

        load_distribution_info = None
        F_ref_meas_world = np.zeros((self.NUM_ROBOTS, 6), dtype=np.float64)
        if load_allocation_ref_wrench_world is None:
            load_distribution_info = self.compute_load_distribution_qp(grasp_matrix=G_blocks)
            F_E_ee_world = np.asarray(load_distribution_info["F_E_ee_world"], dtype=np.float64).reshape(self.NUM_ROBOTS, 6)
            F_E_ref_world = np.asarray(load_distribution_info["F_E_ref_world"], dtype=np.float64).reshape(self.NUM_ROBOTS, 6)
        else:
            F_E_ref_world = self._coerce_robot_wrench(
                load_allocation_ref_wrench_world,
                "load_allocation_ref_wrench_world",
            )
            F_E_ee_world = np.zeros((self.NUM_ROBOTS, 6), dtype=np.float64)
            for robot_id in range(self.NUM_ROBOTS):
                F_E_ee_world[robot_id] = np.linalg.solve(G_blocks[robot_id], F_E_ref_world[robot_id])

        for robot_id in range(self.NUM_ROBOTS):
            G_i = G_blocks[robot_id]
            F_ref_meas_world[robot_id] = G_i @ F_ee_meas_world[robot_id]

        F_ee_meas_local = self._wrench_world_to_eef_local(F_ee_meas_world)
        F_E_ee_local = self._wrench_world_to_eef_local(F_E_ee_world)
        F_I_ee_local = F_ee_meas_local - F_E_ee_local
        F_I_ee_world = F_ee_meas_world - F_E_ee_world
        F_I_ref_world = F_ref_meas_world - F_E_ref_world

        return {
            "F_ee_meas_world": F_ee_meas_world,
            "F_ref_meas_world": F_ref_meas_world,
            "F_E_ref_world": F_E_ref_world,
            "F_E_ee_world": F_E_ee_world,
            "F_ee_meas_local": F_ee_meas_local,
            "F_E_ee_local": F_E_ee_local,
            "F_I_ee_local": F_I_ee_local,
            "F_I_ee_world": F_I_ee_world,
            "F_I_ref_world": F_I_ref_world,
            "grasp_matrix_blocks_world": G_blocks,
            "load_distribution_success": False if load_distribution_info is None else bool(load_distribution_info["success"]),
            "load_distribution_message": "manual F_E_ref_world" if load_distribution_info is None else str(load_distribution_info["message"]),
            "load_distribution_W_g": self.object_gravity_balance_wrench_world.copy() if load_distribution_info is None else np.asarray(load_distribution_info["W_g"], dtype=np.float64).copy(),
            "load_distribution_balance_error": np.nan if load_distribution_info is None else float(load_distribution_info["balance_error"]),
            "load_distribution_bounds_violation": np.nan if load_distribution_info is None else float(load_distribution_info["bounds_violation"]),
        }

    def check_internal_wrench_consistency(
        self,
        eef_wrench_world: Optional[Sequence[float]] = None,
        load_allocation_ref_wrench_world: Optional[Sequence[float]] = None,
        grasp_matrix: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """Return max-norm residuals for the internal-wrench transform identities."""
        components = self.compute_internal_wrench_components(
            eef_wrench_world=eef_wrench_world,
            load_allocation_ref_wrench_world=load_allocation_ref_wrench_world,
            grasp_matrix=grasp_matrix,
        )
        G_blocks = components["grasp_matrix_blocks_world"]
        F_ref_from_meas = np.vstack([
            G_blocks[robot_id] @ components["F_ee_meas_world"][robot_id]
            for robot_id in range(self.NUM_ROBOTS)
        ])
        F_E_ref_from_ee = np.vstack([
            G_blocks[robot_id] @ components["F_E_ee_world"][robot_id]
            for robot_id in range(self.NUM_ROBOTS)
        ])
        F_I_ref_from_ee = np.vstack([
            G_blocks[robot_id] @ components["F_I_ee_world"][robot_id]
            for robot_id in range(self.NUM_ROBOTS)
        ])
        G = np.hstack([G_blocks[robot_id] for robot_id in range(self.NUM_ROBOTS)])
        u_star = components["F_E_ee_world"].reshape(6 * self.NUM_ROBOTS)
        W_g = components["load_distribution_W_g"]
        F_I_ee_local_from_world = self._wrench_world_to_eef_local(components["F_I_ee_world"])
        zero_test_components = self.compute_internal_wrench_components(
            eef_wrench_world=components["F_ee_meas_world"],
            load_allocation_ref_wrench_world=components["F_ref_meas_world"],
            grasp_matrix=G_blocks,
        )
        return {
            "F_ref_meas_world_error": float(np.max(np.abs(F_ref_from_meas - components["F_ref_meas_world"]))),
            "F_E_ref_world_error": float(np.max(np.abs(F_E_ref_from_ee - components["F_E_ref_world"]))),
            "F_I_ee_local_error": float(np.max(np.abs(
                components["F_I_ee_local"]
                - (components["F_ee_meas_local"] - components["F_E_ee_local"])
            ))),
            "F_I_ref_world_error": float(np.max(np.abs(F_I_ref_from_ee - components["F_I_ref_world"]))),
            "F_I_ee_local_from_world_error": float(np.max(np.abs(F_I_ee_local_from_world - components["F_I_ee_local"]))),
            "zero_when_measured_equals_expected_error": float(np.max(np.abs(zero_test_components["F_I_ee_local"]))),
            "load_distribution_balance_error": float(np.max(np.abs(G @ u_star - W_g))),
            "load_distribution_bounds_violation": float(components["load_distribution_bounds_violation"]),
        }

    def compute_internal_wrench_world(self, eef_wrench_world: Optional[Sequence[float]] = None) -> np.ndarray:
        """Deprecated compatibility wrapper for default ``F_I_ee_local``.

        The returned value is ``F_I_ee_local``: load-allocation residual wrench
        at the EEF/contact point, expressed in the EEF frame.
        """
        return self.compute_internal_wrench_components(eef_wrench_world=eef_wrench_world)["F_I_ee_local"]

    @property
    def internal_wrench_world(self) -> np.ndarray:
        """Compatibility alias for default ``F_I_ee_local``."""
        return self.compute_internal_wrench_world()

    @property
    def active_internal_wrench_world(self) -> np.ndarray:
        """Compatibility alias for default ``F_I_ee_local``."""
        return self.compute_internal_wrench_world()

    @property
    def internal_wrench_ee_local(self) -> np.ndarray:
        """Default internal wrench ``F_I_ee_local``."""
        return self.compute_internal_wrench_components()["F_I_ee_local"]

    @property
    def active_internal_wrench_ee_local(self) -> np.ndarray:
        """Default internal wrench ``F_I_ee_local``."""
        return self.internal_wrench_ee_local

    @property
    def internal_wrench_ee_world(self) -> np.ndarray:
        """Diagnostic residual ``F_I_ee_world``."""
        return self.compute_internal_wrench_components()["F_I_ee_world"]

    @property
    def active_internal_wrench_ee_world(self) -> np.ndarray:
        """Diagnostic residual ``F_I_ee_world``."""
        return self.internal_wrench_ee_world

    @property
    def internal_wrench_ref_world(self) -> np.ndarray:
        """Diagnostic residual ``F_I_ref_world``."""
        return self.compute_internal_wrench_components()["F_I_ref_world"]

    @property
    def active_internal_wrench_ref_world(self) -> np.ndarray:
        """Diagnostic residual ``F_I_ref_world``."""
        return self.internal_wrench_ref_world

    @property
    def FI(self) -> np.ndarray:
        """Alias for default ``F_I_ee_local`` using the paper's notation."""
        return self.internal_wrench_ee_local

    @property
    def base_pose(self) -> np.ndarray:
        return np.vstack([self._body_pose(body_id) for body_id in self.base_body_ids])

    @property
    def mount_pose(self) -> np.ndarray:
        return np.vstack([self._body_pose(body_id) for body_id in self.mount_body_ids])

    @property
    def arm_base_pose(self) -> np.ndarray:
        return np.vstack([self._body_pose(body_id) for body_id in self.arm_base_body_ids])

    @property
    def grasp_weld_active(self) -> np.ndarray:
        return self.data.eq_active[self.grasp_weld_eq_ids].copy()


if __name__ == "__main__":
    env = PiBotEnv(show_mode="show")
    try:
        env.reset()
        print("action names:", env.joint_names)
        print("initial object pose:", env.object_pose)
        for _ in range(500):
            env.step()
    finally:
        env.close()
