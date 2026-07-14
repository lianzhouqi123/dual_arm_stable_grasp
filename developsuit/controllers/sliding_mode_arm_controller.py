import numpy as np
import mujoco

from developsuit.utils.transform_utils import mat2quat, normalize_quat_wxyz, quat2axisangle, quat2mat


class SingleArmSlidingModeImpedanceController:
    """Sliding-mode impedance tracker for one 6-DoF arm.

    This controller is intended as the lower layer under the internal-force
    impedance reference generator.  It does not decide how the end-effector
    should yield to internal force; it only tracks the yielded reference
    ``x_c`` with a bounded sliding-mode wrench:

        e = x_c - x_e
        e_dot = x_dot_c - x_dot_e
        s = e_dot + Lambda * e
        W_cmd = Kx * e + Dx * e_dot + Ks * sat(s / eps)
        tau = J_e^T * W_cmd

    All task-space quantities are expressed in the moving arm-base frame before
    computing the control wrench.  The input reference pose is world-frame
    ``[x, y, z, qw, qx, qy, qz]``.
    """

    def __init__(
        self,
        model,
        data,
        arm_joint_ids,
        arm_actuator_ids,
        eef_site_id,
        arm_base_body_id,
        timestep,
        task_kp=(200.0, 200.0, 200.0, 30.0, 30.0, 30.0),
        task_damping_ratio=0.7,
        sliding_lambda=(2.0, 2.0, 2.0, 1.0, 1.0, 1.0),
        sliding_gain=(20.0, 20.0, 20.0, 3.0, 3.0, 3.0),
        boundary_layer=(0.03, 0.03, 0.03, 0.08, 0.08, 0.08),
        wrench_limits=np.inf,
        torque_limits=np.inf,
        use_bias_compensation=False,
        jacobian_rcond=1e-4,
    ):
        self.model = model
        self.data = data
        self.arm_joint_ids = np.asarray(arm_joint_ids, dtype=np.int32).reshape(-1)
        self.arm_actuator_ids = np.asarray(arm_actuator_ids, dtype=np.int32).reshape(-1)
        if self.arm_joint_ids.shape != self.arm_actuator_ids.shape:
            raise ValueError(
                f"arm_joint_ids and arm_actuator_ids must have same shape, got "
                f"{self.arm_joint_ids.shape} and {self.arm_actuator_ids.shape}"
            )
        if self.arm_joint_ids.shape != (6,):
            raise ValueError(f"this controller expects one 6-DoF arm, got {self.arm_joint_ids.shape}")

        self.eef_site_id = int(eef_site_id)
        self.arm_base_body_id = int(arm_base_body_id)
        self.timestep = float(timestep)
        self.task_kp = self._expand6(task_kp, "task_kp")
        self.task_damping_ratio = self._expand6(task_damping_ratio, "task_damping_ratio")
        self.task_kd = 2.0 * np.sqrt(np.clip(self.task_kp, 1e-8, None)) * self.task_damping_ratio
        self.sliding_lambda = self._expand6(sliding_lambda, "sliding_lambda")
        self.sliding_gain = self._expand6(sliding_gain, "sliding_gain")
        self.boundary_layer = self._expand6(boundary_layer, "boundary_layer")
        if np.any(self.boundary_layer <= 0.0):
            raise ValueError("boundary_layer must be positive")
        self.wrench_limits = self._expand6(wrench_limits, "wrench_limits")
        self.torque_limits = self._expand_joint(torque_limits, "torque_limits")
        self.use_bias_compensation = bool(use_bias_compensation)
        self.jacobian_rcond = float(jacobian_rcond)

        self.qpos_adrs = self.model.jnt_qposadr[self.arm_joint_ids]
        self.dof_adrs = self.model.jnt_dofadr[self.arm_joint_ids]
        self.jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        self.jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        self.body_jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        self.body_jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        self.last_info = {}

    def reset(self):
        self.last_info = {}

    def set_task_gains(self, task_kp=None, task_damping_ratio=None):
        if task_kp is not None:
            self.task_kp = self._expand6(task_kp, "task_kp")
        if task_damping_ratio is not None:
            self.task_damping_ratio = self._expand6(task_damping_ratio, "task_damping_ratio")
        self.task_kd = 2.0 * np.sqrt(np.clip(self.task_kp, 1e-8, None)) * self.task_damping_ratio

    def run(
        self,
        x_c_pose_world,
        dx_c_world=None,
        ddx_c_world=None,
        si_world=None,
        internal_wrench_world=None,
        paper_preview_si_world=None,
    ):
        x_c_pose_world = self._require_pose7(x_c_pose_world, "x_c_pose_world")
        dx_c_world = np.zeros(6, dtype=np.float64) if dx_c_world is None else self._require6(dx_c_world, "dx_c_world")
        ddx_c_world = (
            np.zeros(6, dtype=np.float64)
            if ddx_c_world is None
            else self._require6(ddx_c_world, "ddx_c_world")
        )
        si_world = np.zeros(6, dtype=np.float64) if si_world is None else self._require6(si_world, "si_world")
        internal_wrench_world = (
            np.zeros(6, dtype=np.float64)
            if internal_wrench_world is None
            else self._require6(internal_wrench_world, "internal_wrench_world")
        )

        target_rel_pose, target_rel_twist, target_rel_acc = self._target_in_base_frame(
            x_c_pose_world,
            dx_c_world,
            ddx_c_world,
        )
        current_rel_pose = self.eef_pose_in_base_frame
        jac_rel = self.eef_jacobian_in_base_frame
        qvel = self.data.qvel[self.dof_adrs]
        current_rel_twist = jac_rel @ qvel

        pose_error = self._pose_error(target_rel_pose, current_rel_pose)
        twist_error = target_rel_twist - current_rel_twist
        sliding_surface = twist_error + self.sliding_lambda * pose_error
        saturation_arg = sliding_surface / self.boundary_layer
        saturation = np.clip(saturation_arg, -1.0, 1.0)

        impedance_wrench = self.task_kp * pose_error + self.task_kd * twist_error
        sliding_wrench = self.sliding_gain * saturation
        wrench_cmd_raw = impedance_wrench + sliding_wrench
        wrench_cmd = np.clip(wrench_cmd_raw, -self.wrench_limits, self.wrench_limits)

        torque_raw = jac_rel.T @ wrench_cmd
        bias_torque = self.data.qfrc_bias[self.dof_adrs].copy() if self.use_bias_compensation else np.zeros(6)
        torque_raw = torque_raw + bias_torque
        torque = np.clip(torque_raw, -self.torque_limits, self.torque_limits)
        self.data.ctrl[self.arm_actuator_ids] = torque

        base_rot = self.data.xmat[self.arm_base_body_id].reshape(3, 3).copy()
        self.last_info = {
            "target_rel_pose": target_rel_pose.copy(),
            "current_rel_pose": current_rel_pose.copy(),
            "target_rel_twist": target_rel_twist.copy(),
            "current_rel_twist": current_rel_twist.copy(),
            "target_rel_acc": target_rel_acc.copy(),
            "pose_error": pose_error.copy(),
            "twist_error": twist_error.copy(),
            "sliding_surface": sliding_surface.copy(),
            "sliding_lambda": self.sliding_lambda.copy(),
            "sliding_gain": self.sliding_gain.copy(),
            "boundary_layer": self.boundary_layer.copy(),
            "saturation_arg": saturation_arg.copy(),
            "saturation": saturation.copy(),
            "impedance_wrench": impedance_wrench.copy(),
            "sliding_wrench": sliding_wrench.copy(),
            "wrench_cmd_raw": wrench_cmd_raw.copy(),
            "wrench_cmd": wrench_cmd.copy(),
            "wrench_limits": self.wrench_limits.copy(),
            "use_bias_compensation": self.use_bias_compensation,
            "bias_torque": bias_torque.copy(),
            "torque_raw": torque_raw.copy(),
            "torque": torque.copy(),
            "torque_limits": self.torque_limits.copy(),
            "qvel": qvel.copy(),
            "jacobian": jac_rel.copy(),
            "si_world": si_world.copy(),
            "si_base": self._rotate_spatial_to_base(si_world, base_rot),
            "internal_wrench_world": internal_wrench_world.copy(),
            "internal_wrench_base": self._rotate_spatial_to_base(internal_wrench_world, base_rot),
            "base_twist_world": self.base_twist_world.copy(),
            "control_mode": "smc_impedance_tracking",
        }
        return torque.copy()

    @property
    def eef_pose_in_base_frame(self):
        base_pos, base_rot = self._base_pose_world()
        eef_pos = self.data.site_xpos[self.eef_site_id].copy()
        eef_rot = self.data.site_xmat[self.eef_site_id].reshape(3, 3).copy()

        pos_rel = base_rot.T @ (eef_pos - base_pos)
        rot_rel = base_rot.T @ eef_rot
        return np.concatenate([pos_rel, normalize_quat_wxyz(mat2quat(rot_rel))])

    @property
    def eef_jacobian_in_base_frame(self):
        base_rot = self.data.xmat[self.arm_base_body_id].reshape(3, 3).copy()
        mujoco.mj_jacSite(self.model, self.data, self.jacp, self.jacr, self.eef_site_id)
        jac_world = np.vstack([self.jacp[:, self.dof_adrs], self.jacr[:, self.dof_adrs]])
        rot6 = np.zeros((6, 6), dtype=np.float64)
        rot6[:3, :3] = base_rot.T
        rot6[3:, 3:] = base_rot.T
        return rot6 @ jac_world

    def _target_in_base_frame(self, pose_world, twist_world, acc_world):
        base_pos, base_rot = self._base_pose_world()
        base_twist = self.base_twist_world
        base_linear_vel = base_twist[:3]
        base_angular_vel = base_twist[3:6]
        target_pos_world = pose_world[:3]
        target_rot_world = quat2mat(pose_world[3:7])
        target_linear_vel = twist_world[:3]
        target_angular_vel = twist_world[3:6]

        pos_rel = base_rot.T @ (target_pos_world - base_pos)
        rot_rel = base_rot.T @ target_rot_world
        pose_rel = np.concatenate([pos_rel, normalize_quat_wxyz(mat2quat(rot_rel))])

        r_world = target_pos_world - base_pos
        rel_linear_world = target_linear_vel - base_linear_vel - np.cross(base_angular_vel, r_world)
        rel_angular_world = target_angular_vel - base_angular_vel
        twist_rel = np.concatenate([base_rot.T @ rel_linear_world, base_rot.T @ rel_angular_world])
        acc_rel = self._rotate_spatial_to_base(acc_world, base_rot)
        return pose_rel, twist_rel, acc_rel

    def _base_pose_world(self):
        base_pos = self.data.xpos[self.arm_base_body_id].copy()
        base_rot = self.data.xmat[self.arm_base_body_id].reshape(3, 3).copy()
        return base_pos, base_rot

    @property
    def base_twist_world(self):
        mujoco.mj_jacBody(self.model, self.data, self.body_jacp, self.body_jacr, self.arm_base_body_id)
        qvel = self.data.qvel
        return np.concatenate([self.body_jacp @ qvel, self.body_jacr @ qvel])

    @staticmethod
    def _pose_error(target_pose, current_pose):
        pos_error = target_pose[:3] - current_pose[:3]
        target_rot = quat2mat(target_pose[3:7])
        current_rot = quat2mat(current_pose[3:7])
        q_err = normalize_quat_wxyz(mat2quat(target_rot @ current_rot.T))
        if q_err[0] < 0.0:
            q_err = -q_err
        rot_error = quat2axisangle(q_err)
        return np.concatenate([pos_error, rot_error])

    @staticmethod
    def _rotate_spatial_to_base(spatial_world, base_rot):
        spatial_world = np.asarray(spatial_world, dtype=np.float64).reshape(6)
        return np.concatenate([base_rot.T @ spatial_world[:3], base_rot.T @ spatial_world[3:6]])

    @staticmethod
    def _require_pose7(value, name):
        arr = np.asarray(value, dtype=np.float64)
        if arr.shape != (7,):
            raise ValueError(f"{name} must have shape (7,), got {arr.shape}")
        arr = arr.copy()
        arr[3:7] = normalize_quat_wxyz(arr[3:7])
        return arr

    @staticmethod
    def _require6(value, name):
        arr = np.asarray(value, dtype=np.float64)
        if arr.shape != (6,):
            raise ValueError(f"{name} must have shape (6,), got {arr.shape}")
        return arr.copy()

    @staticmethod
    def _expand6(value, name):
        arr = np.asarray(value, dtype=np.float64)
        if arr.ndim == 0:
            return np.full(6, float(arr), dtype=np.float64)
        arr = arr.reshape(-1)
        if arr.shape != (6,):
            raise ValueError(f"{name} must be scalar or shape (6,), got {arr.shape}")
        return arr.copy()

    def _expand_joint(self, value, name):
        arr = np.asarray(value, dtype=np.float64)
        if arr.ndim == 0:
            return np.full(self.arm_joint_ids.shape[0], float(arr), dtype=np.float64)
        arr = arr.reshape(-1)
        if arr.shape != self.arm_joint_ids.shape:
            raise ValueError(f"{name} must be scalar or shape {self.arm_joint_ids.shape}, got {arr.shape}")
        return arr.copy()
