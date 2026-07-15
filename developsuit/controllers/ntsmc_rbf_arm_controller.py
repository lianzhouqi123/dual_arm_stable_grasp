import numpy as np
import mujoco

from developsuit.utils.transform_utils import mat2quat, normalize_quat_wxyz, quat2axisangle, quat2mat


class SingleArmNTSMCRBFController:
    """Task-space nonsingular terminal SMC tracker with adaptive RBFNN.

    This controller implements the tracking part of the ANTSMFC/NTSMC+RBF
    method and deliberately does not implement the paper's reference-position
    generator.  The input reference is the already generated impedance
    reference ``x_c, dx_c, ddx_c``.

    Internally the paper-style error convention is used:

        e = x_actual - x_c
        e_dot = x_dot_actual - dx_c
        s = e + beta * q / p * sig(e_dot) ** (p / q)

    The RBFNN estimates a 6-D task-space lumped uncertainty and is updated with
    the Lyapunov-style law from the paper.  The optional internal-wrench
    feedforward term plays the force term role from the paper's task-space
    control law for the current x_c-tracking setup.  The resulting 6-D task
    command is mapped to joint torques with ``J.T`` by default.  With
    ``use_dr0=True``, the current world-frame arm Jacobian and arm inertia are
    used for ``tau = Jr.T @ (Fe + Dr0 @ task_term)``.  A small optional
    rotational inertia floor can be added to the rotational block of ``Dr0`` to
    avoid near-zero orientation authority around singular grasp poses.

    The reaching gains are scheduled by the supplied internal-wrench estimate:

        alpha = sat((||F_I|| - F_L) / (F_H - F_L))
        Kv(alpha) = Kv0 + alpha * DeltaKv
        Ks(alpha) = (1 - alpha) * Ks0 + alpha * Ks_min

    Constructor validation enforces positive uniform lower bounds for both
    scheduled gains and keeps the fixed robust gain above the declared
    uncertainty upper bound.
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
        beta=0.2,
        p=5,
        q=3,
        kv=(260.0, 260.0, 260.0, 12.0, 12.0, 12.0),
        kv_delta=0.0,
        ks=(50.0, 50.0, 50.0, 5.0, 5.0, 5.0),
        ks_min=None,
        internal_force_low=0.0,
        internal_force_high=1.0,
        gain_scheduling_enabled=True,
        robust_gain=(5.0, 5.0, 5.0, 1.0, 1.0, 1.0),
        uncertainty_upper_bound=0.0,
        robust_slope=125.0,
        rbf_num_centers=128,
        rbf_center_range=1.0,
        rbf_width=1.5,
        rbf_input_scale=1.0,
        rbf_adaptation_gain=1.0,
        rbf_leak=1e-4,
        rbf_weight_limit=50.0,
        rbf_output_limit=20.0,
        rbf_enabled=True,
        rbf_seed=0,
        wrench_limits=np.inf,
        torque_limits=np.inf,
        use_bias_compensation=True,
        internal_wrench_feedforward_scale=1.0,
        use_dr0=False,
        arm_dynamics=None,
        dr0_rotational_inertia_floor=0.0,
        robust_boundary_soft_scale=3.0,
        wrench_soft_scale=0.6,
        task_term_limits=np.inf,
        task_term_soft_scale=0.5,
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
        self.beta = self._expand6(beta, "beta")
        if np.any(self.beta <= 0.0):
            raise ValueError("beta must be positive")
        self.p = int(p)
        self.q = int(q)
        if self.p <= 0 or self.q <= 0 or self.p % 2 == 0 or self.q % 2 == 0:
            raise ValueError("p and q must be positive odd integers")
        self.p_over_q = float(self.p) / float(self.q)
        if not 1.0 < self.p_over_q < 2.0:
            raise ValueError("p/q must satisfy 1 < p/q < 2")
        self.q_over_p = float(self.q) / float(self.p)
        self.kv0 = self._expand6(kv, "kv")
        self.kv_delta = self._expand6(kv_delta, "kv_delta")
        self.ks0 = self._expand6(ks, "ks")
        self.ks_min = self.ks0.copy() if ks_min is None else self._expand6(ks_min, "ks_min")
        self.internal_force_low = float(internal_force_low)
        self.internal_force_high = float(internal_force_high)
        self.gain_scheduling_enabled = bool(gain_scheduling_enabled)
        self.robust_gain = self._expand6(robust_gain, "robust_gain")
        self.uncertainty_upper_bound = self._expand6(
            uncertainty_upper_bound,
            "uncertainty_upper_bound",
        )
        self.robust_slope = float(robust_slope)
        if not all(np.all(np.isfinite(gain)) for gain in (self.kv0, self.kv_delta, self.ks0, self.ks_min)):
            raise ValueError("kv, kv_delta, ks, and ks_min must be finite")
        if np.any(self.kv0 <= 0.0):
            raise ValueError("kv must be positive")
        if np.any(self.kv_delta < 0.0):
            raise ValueError("kv_delta must be nonnegative so Kv(alpha) does not decrease")
        if np.any(self.ks0 <= 0.0) or np.any(self.ks_min <= 0.0):
            raise ValueError("ks and ks_min must be positive")
        if np.any(self.ks_min > self.ks0):
            raise ValueError("ks_min must not exceed ks")
        if not np.isfinite(self.internal_force_low) or self.internal_force_low < 0.0:
            raise ValueError("internal_force_low must be finite and nonnegative")
        if not np.isfinite(self.internal_force_high) or self.internal_force_high <= self.internal_force_low:
            raise ValueError("internal_force_high must be finite and greater than internal_force_low")
        if not np.all(np.isfinite(self.robust_gain)) or not np.all(np.isfinite(self.uncertainty_upper_bound)):
            raise ValueError("robust_gain and uncertainty_upper_bound must be finite")
        if np.any(self.uncertainty_upper_bound < 0.0):
            raise ValueError("uncertainty_upper_bound must be nonnegative")
        if np.any(self.robust_gain < self.uncertainty_upper_bound):
            raise ValueError("robust_gain must be no smaller than uncertainty_upper_bound")
        if not np.isfinite(self.robust_slope) or self.robust_slope <= 0.0:
            raise ValueError("robust_slope must be positive")
        self.kv_lower_bound = np.minimum(self.kv0, self.kv0 + self.kv_delta)
        self.ks_lower_bound = np.minimum(self.ks0, self.ks_min)
        self.kv_uniform_lower_bound = float(np.min(self.kv_lower_bound))
        self.ks_uniform_lower_bound = float(np.min(self.ks_lower_bound))
        # Compatibility attributes: the effective scheduled values are reported in last_info.
        self.kv = self.kv0.copy()
        self.ks = self.ks0.copy()
        self.wrench_limits = self._expand6(wrench_limits, "wrench_limits")
        self.torque_limits = self._expand_joint(torque_limits, "torque_limits")
        if np.any(np.isnan(self.wrench_limits)) or np.any(np.isnan(self.torque_limits)):
            raise ValueError("wrench_limits and torque_limits must not contain NaN")
        if np.any(self.wrench_limits <= 0.0) or np.any(self.torque_limits <= 0.0):
            raise ValueError("wrench_limits and torque_limits must be positive")
        self.use_bias_compensation = bool(use_bias_compensation)
        self.use_dr0 = bool(use_dr0)
        self.dr0_rotational_inertia_floor = self._expand3(
            dr0_rotational_inertia_floor,
            "dr0_rotational_inertia_floor",
        )
        self.robust_boundary_soft_scale = float(robust_boundary_soft_scale)
        self.wrench_soft_scale = self._expand6(wrench_soft_scale, "wrench_soft_scale")
        self.task_term_limits = self._expand6(task_term_limits, "task_term_limits")
        self.task_term_soft_scale = self._expand6(task_term_soft_scale, "task_term_soft_scale")
        if np.any(~np.isfinite(self.dr0_rotational_inertia_floor)) or np.any(self.dr0_rotational_inertia_floor < 0.0):
            raise ValueError("dr0_rotational_inertia_floor must be finite and nonnegative")
        if not np.isfinite(self.robust_boundary_soft_scale) or self.robust_boundary_soft_scale < 1.0:
            raise ValueError("robust_boundary_soft_scale must be finite and >= 1")
        if np.any(~np.isfinite(self.wrench_soft_scale)) or np.any(self.wrench_soft_scale <= 0.0):
            raise ValueError("wrench_soft_scale must be finite and positive")
        if np.any(np.isnan(self.task_term_limits)) or np.any(self.task_term_limits <= 0.0):
            raise ValueError("task_term_limits must be positive or inf")
        if np.any(~np.isfinite(self.task_term_soft_scale)) or np.any(self.task_term_soft_scale <= 0.0):
            raise ValueError("task_term_soft_scale must be finite and positive")
        self.arm_dynamics = arm_dynamics
        if self.use_dr0 and self.arm_dynamics is None:
            raise ValueError(
                "use_dr0=True requires arm_dynamics=PinocchioArmDynamics "
                "for the same six-joint arm"
            )
        self.internal_wrench_feedforward_scale = self._expand6(
            internal_wrench_feedforward_scale,
            "internal_wrench_feedforward_scale",
        )

        self.rbf_input_dim = 36
        self.rbf_num_centers = int(rbf_num_centers)
        if self.rbf_num_centers <= 0:
            raise ValueError("rbf_num_centers must be positive")
        self.rbf_center_range = float(rbf_center_range)
        self.rbf_width = float(rbf_width)
        if self.rbf_width <= 0.0:
            raise ValueError("rbf_width must be positive")
        self.rbf_input_scale = self._expand_rbf_input(rbf_input_scale, "rbf_input_scale")
        self.rbf_adaptation_gain = float(rbf_adaptation_gain)
        self.rbf_leak = float(rbf_leak)
        self.rbf_weight_limit = float(rbf_weight_limit)
        self.rbf_output_limit = self._expand6(rbf_output_limit, "rbf_output_limit")
        self.rbf_enabled = bool(rbf_enabled)

        rng = np.random.default_rng(int(rbf_seed))
        self.rbf_centers = rng.uniform(
            low=-self.rbf_center_range,
            high=self.rbf_center_range,
            size=(self.rbf_num_centers, self.rbf_input_dim),
        )
        self.rbf_centers[0] = 0.0
        self.rbf_weights = np.zeros((self.rbf_num_centers, 6), dtype=np.float64)
        self.rbf_time = 0.0

        self.qpos_adrs = self.model.jnt_qposadr[self.arm_joint_ids]
        self.dof_adrs = self.model.jnt_dofadr[self.arm_joint_ids]
        self.jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        self.jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        self.body_jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        self.body_jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        self.last_info = {}

    def reset(self):
        self.rbf_weights[:] = 0.0
        self.rbf_time = 0.0
        self.last_info = {}

    def run(
        self,
        x_c_pose_world,
        dx_c_world=None,
        ddx_c_world=None,
        si_world=None,
        internal_wrench_world=None,
        paper_preview_si_world=None,
        softness_alpha=None,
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
        softness_alpha = None if softness_alpha is None else float(np.clip(softness_alpha, 0.0, 1.0))

        if self.use_dr0:
            target_rel_pose = x_c_pose_world
            target_rel_twist = dx_c_world
            target_rel_acc = ddx_c_world
            current_rel_pose = self.eef_pose_in_world
            jac_rel = self.eef_jacobian_in_world
        else:
            target_rel_pose, target_rel_twist, target_rel_acc = self._target_in_base_frame(
                x_c_pose_world,
                dx_c_world,
                ddx_c_world,
            )
            current_rel_pose = self.eef_pose_in_base_frame
            jac_rel = self.eef_jacobian_in_base_frame
        qvel = self.data.qvel[self.dof_adrs]
        current_rel_twist = self.eef_twist_in_world if self.use_dr0 else jac_rel @ qvel
        base_rot = self.data.xmat[self.arm_base_body_id].reshape(3, 3).copy()
        internal_wrench_base = self._rotate_spatial_to_base(internal_wrench_world, base_rot)
        internal_wrench_feedforward = self.internal_wrench_feedforward_scale * (
            internal_wrench_world if self.use_dr0 else internal_wrench_base
        )

        # Paper convention: actual minus reference.
        pose_error_paper = self._pose_error(current_rel_pose, target_rel_pose)
        twist_error_paper = current_rel_twist - target_rel_twist
        terminal_twist = self._sig_power(twist_error_paper, self.p_over_q)
        sliding_surface = pose_error_paper + self.beta * self.q_over_p * terminal_twist
        (
            gain_schedule_alpha,
            gain_schedule_alpha_raw,
            internal_force_norm,
            kv_scheduled,
            ks_scheduled,
        ) = self._scheduled_gains(internal_wrench_world)
        if softness_alpha is not None:
            (
                gain_schedule_alpha,
                gain_schedule_alpha_raw,
                internal_force_norm,
                kv_scheduled,
                ks_scheduled,
            ) = self._scheduled_gains(internal_wrench_world, softness_alpha=softness_alpha)

        nonsingular_acc = (1.0 / self.beta) * self._sig_power(
            twist_error_paper,
            2.0 - self.p_over_q,
        )
        reaching_linear = kv_scheduled * sliding_surface
        reaching_terminal = ks_scheduled * self._sig_power(sliding_surface, self.q_over_p)
        boundary_scale = (
            1.0
            if softness_alpha is None
            else (1.0 - gain_schedule_alpha) + gain_schedule_alpha * self.robust_boundary_soft_scale
        )
        robust_slope_scheduled = self.robust_slope / boundary_scale
        robust_wrench = -self.robust_gain * np.tanh(robust_slope_scheduled * sliding_surface)

        rbf_info = self._rbf_compensation(
            qvel=qvel,
            target_rel_twist=target_rel_twist,
            target_rel_acc=target_rel_acc,
            pose_error_paper=pose_error_paper,
            twist_error_paper=twist_error_paper,
            sliding_surface=sliding_surface,
            update=self.rbf_enabled,
        )
        rbf_wrench = rbf_info["wrench"]

        task_term = (
            target_rel_acc
            - nonsingular_acc
            - reaching_linear
            - reaching_terminal
            + rbf_wrench
            + robust_wrench
        )
        task_term_limit = self.task_term_limits * (
            1.0
            if softness_alpha is None
            else (1.0 - gain_schedule_alpha) + gain_schedule_alpha * self.task_term_soft_scale
        )
        task_term = np.clip(task_term, -task_term_limit, task_term_limit)
        if self.use_dr0:
            dr0, jac_world = self._dr0_world()
            wrench_cmd_raw = internal_wrench_feedforward + dr0 @ task_term
        else:
            dr0 = None
            jac_world = None
            wrench_cmd_raw = internal_wrench_feedforward + task_term
        wrench_limits_scheduled = self.wrench_limits * (
            1.0
            if softness_alpha is None
            else (1.0 - gain_schedule_alpha) + gain_schedule_alpha * self.wrench_soft_scale
        )
        wrench_cmd = np.clip(wrench_cmd_raw, -wrench_limits_scheduled, wrench_limits_scheduled)

        torque_raw = (jac_world.T if self.use_dr0 else jac_rel.T) @ wrench_cmd
        bias_torque = self.data.qfrc_bias[self.dof_adrs].copy() if self.use_bias_compensation else np.zeros(6)
        torque_raw = torque_raw + bias_torque
        torque = np.clip(torque_raw, -self.torque_limits, self.torque_limits)
        self.data.ctrl[self.arm_actuator_ids] = torque

        tracking_pose_error = self._pose_error(target_rel_pose, current_rel_pose)
        tracking_twist_error = target_rel_twist - current_rel_twist
        self.last_info = {
            "target_rel_pose": target_rel_pose.copy(),
            "current_rel_pose": current_rel_pose.copy(),
            "target_rel_twist": target_rel_twist.copy(),
            "current_rel_twist": current_rel_twist.copy(),
            "target_rel_acc": target_rel_acc.copy(),
            "pose_error": tracking_pose_error.copy(),
            "twist_error": tracking_twist_error.copy(),
            "paper_pose_error": pose_error_paper.copy(),
            "paper_twist_error": twist_error_paper.copy(),
            "sliding_surface": sliding_surface.copy(),
            "beta": self.beta.copy(),
            "p": int(self.p),
            "q": int(self.q),
            "gain_scheduling_enabled": bool(self.gain_scheduling_enabled),
            "gain_schedule_alpha": float(gain_schedule_alpha),
            "gain_schedule_alpha_raw": float(gain_schedule_alpha_raw),
            "softness_alpha": None if softness_alpha is None else float(softness_alpha),
            "internal_force_norm": float(internal_force_norm),
            "internal_force_low": float(self.internal_force_low),
            "internal_force_high": float(self.internal_force_high),
            "kv": kv_scheduled.copy(),
            "kv0": self.kv0.copy(),
            "kv_delta": self.kv_delta.copy(),
            "kv_lower_bound": self.kv_lower_bound.copy(),
            "kv_uniform_lower_bound": float(self.kv_uniform_lower_bound),
            "ks": ks_scheduled.copy(),
            "ks0": self.ks0.copy(),
            "ks_min": self.ks_min.copy(),
            "ks_lower_bound": self.ks_lower_bound.copy(),
            "ks_uniform_lower_bound": float(self.ks_uniform_lower_bound),
            "nonsingular_acc": nonsingular_acc.copy(),
            "reaching_linear": reaching_linear.copy(),
            "reaching_terminal": reaching_terminal.copy(),
            "robust_wrench": robust_wrench.copy(),
            "robust_gain": self.robust_gain.copy(),
            "robust_slope": float(robust_slope_scheduled),
            "robust_slope_hard": float(self.robust_slope),
            "robust_boundary_scale": float(boundary_scale),
            "robust_boundary_soft_scale": float(self.robust_boundary_soft_scale),
            "uncertainty_upper_bound": self.uncertainty_upper_bound.copy(),
            "rbf_input": rbf_info["input"].copy(),
            "rbf_features": rbf_info["features"].copy(),
            "rbf_wrench": rbf_wrench.copy(),
            "rbf_wrench_unclipped": rbf_info["wrench_unclipped"].copy(),
            "rbf_weight_dot_norm": float(np.linalg.norm(rbf_info["weight_dot"])),
            "rbf_weight_norm": float(np.linalg.norm(self.rbf_weights)),
            "rbf_enabled": bool(self.rbf_enabled),
            "wrench_cmd_raw": wrench_cmd_raw.copy(),
            "wrench_cmd": wrench_cmd.copy(),
            "wrench_limits": wrench_limits_scheduled.copy(),
            "wrench_limits_hard": self.wrench_limits.copy(),
            "wrench_soft_scale": self.wrench_soft_scale.copy(),
            "wrench_saturated": bool(np.any(np.abs(wrench_cmd_raw - wrench_cmd) > 1e-12)),
            "internal_wrench_feedforward_scale": self.internal_wrench_feedforward_scale.copy(),
            "internal_wrench_feedforward": internal_wrench_feedforward.copy(),
            "use_dr0": bool(self.use_dr0),
            "task_frame": "world" if self.use_dr0 else "arm_base",
            "task_term": task_term.copy(),
            "task_term_limits": task_term_limit.copy(),
            "task_term_limits_hard": self.task_term_limits.copy(),
            "task_term_soft_scale": self.task_term_soft_scale.copy(),
            "dr0": None if dr0 is None else dr0.copy(),
            "dr0_rotational_inertia_floor": self.dr0_rotational_inertia_floor.copy(),
            "jacobian_world": (
                self.eef_jacobian_in_world.copy()
                if jac_world is None
                else jac_world.copy()
            ),
            "use_bias_compensation": self.use_bias_compensation,
            "bias_torque": bias_torque.copy(),
            "torque_raw": torque_raw.copy(),
            "torque": torque.copy(),
            "torque_limits": self.torque_limits.copy(),
            "torque_saturated": bool(np.any(np.abs(torque_raw - torque) > 1e-12)),
            "qvel": qvel.copy(),
            "jacobian": jac_rel.copy(),
            "si_world": si_world.copy(),
            "si_base": self._rotate_spatial_to_base(si_world, base_rot),
            "internal_wrench_world": internal_wrench_world.copy(),
            "internal_wrench_base": internal_wrench_base.copy(),
            "base_twist_world": self.base_twist_world.copy(),
            "control_mode": "ntsmc_rbf_impedance_tracking",
        }
        return torque.copy()

    def _scheduled_gains(self, internal_wrench, softness_alpha=None):
        """Return effective/raw alpha and gains for the internal-wrench norm."""
        internal_wrench = self._require6(internal_wrench, "internal_wrench")
        internal_force_norm = float(np.linalg.norm(internal_wrench))
        if softness_alpha is None:
            alpha_raw = float(np.clip(
                (internal_force_norm - self.internal_force_low)
                / (self.internal_force_high - self.internal_force_low),
                0.0,
                1.0,
            ))
        else:
            alpha_raw = float(np.clip(softness_alpha, 0.0, 1.0))
        alpha = alpha_raw if self.gain_scheduling_enabled else 0.0
        kv_scheduled = self.kv0 + alpha * self.kv_delta
        if softness_alpha is None:
            ks_scheduled = (1.0 - alpha) * self.ks0 + alpha * self.ks_min
        else:
            ks_scheduled = self._log_interp_positive(self.ks0, self.ks_min, alpha)
        return alpha, alpha_raw, internal_force_norm, kv_scheduled, ks_scheduled

    @staticmethod
    def _log_interp_positive(hard, soft, alpha):
        return np.exp((1.0 - alpha) * np.log(hard) + alpha * np.log(soft))

    @property
    def eef_pose_in_base_frame(self):
        base_pos, base_rot = self._base_pose_world()
        eef_pos = self.data.site_xpos[self.eef_site_id].copy()
        eef_rot = self.data.site_xmat[self.eef_site_id].reshape(3, 3).copy()

        pos_rel = base_rot.T @ (eef_pos - base_pos)
        rot_rel = base_rot.T @ eef_rot
        return np.concatenate([pos_rel, normalize_quat_wxyz(mat2quat(rot_rel))])

    @property
    def eef_pose_in_world(self):
        """Return the end-effector pose in the world frame."""
        eef_pos = self.data.site_xpos[self.eef_site_id].copy()
        eef_rot = self.data.site_xmat[self.eef_site_id].reshape(3, 3).copy()
        return np.concatenate([eef_pos, normalize_quat_wxyz(mat2quat(eef_rot))])

    @property
    def eef_jacobian_in_base_frame(self):
        base_rot = self.data.xmat[self.arm_base_body_id].reshape(3, 3).copy()
        mujoco.mj_jacSite(self.model, self.data, self.jacp, self.jacr, self.eef_site_id)
        jac_world = np.vstack([self.jacp[:, self.dof_adrs], self.jacr[:, self.dof_adrs]])
        rot6 = np.zeros((6, 6), dtype=np.float64)
        rot6[:3, :3] = base_rot.T
        rot6[3:, 3:] = base_rot.T
        return rot6 @ jac_world

    @property
    def eef_jacobian_in_world(self):
        """Return the current world-frame Jacobian for the six arm joints."""
        mujoco.mj_jacSite(self.model, self.data, self.jacp, self.jacr, self.eef_site_id)
        return np.vstack([self.jacp[:, self.dof_adrs], self.jacr[:, self.dof_adrs]])

    @property
    def eef_twist_in_world(self):
        """Return the complete current EEF twist in world coordinates."""
        mujoco.mj_jacSite(self.model, self.data, self.jacp, self.jacr, self.eef_site_id)
        return np.concatenate([
            self.jacp @ self.data.qvel,
            self.jacr @ self.data.qvel,
        ])

    def _dr0_world(self):
        """Return ``(Dr0, Jr)`` from the current arm configuration."""
        if self.arm_dynamics is None:
            raise ValueError(
                "use_dr0=True requires the matching PinocchioArmDynamics "
                "instance via arm_dynamics"
            )
        jac_world = self.eef_jacobian_in_world
        qpos = self.data.qpos[self.qpos_adrs]
        mass = np.asarray(self.arm_dynamics.mass_matrix(qpos), dtype=np.float64)
        if mass.shape != (6, 6):
            raise ValueError(f"arm_dynamics.mass_matrix must return (6, 6), got {mass.shape}")
        jac_pinv = np.linalg.pinv(jac_world)
        dr0 = jac_pinv.T @ mass @ jac_pinv
        if np.any(self.dr0_rotational_inertia_floor > 0.0):
            dr0 = dr0.copy()
            dr0[3:, 3:] += np.diag(self.dr0_rotational_inertia_floor)
        return dr0, jac_world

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

    def _rbf_compensation(
        self,
        qvel,
        target_rel_twist,
        target_rel_acc,
        pose_error_paper,
        twist_error_paper,
        sliding_surface,
        update,
    ):
        input_vec = self._rbf_input(
            qvel=qvel,
            target_rel_twist=target_rel_twist,
            target_rel_acc=target_rel_acc,
            pose_error_paper=pose_error_paper,
            twist_error_paper=twist_error_paper,
        )
        features = self._rbf_features(input_vec)
        wrench_unclipped = features @ self.rbf_weights
        wrench = np.clip(wrench_unclipped, -self.rbf_output_limit, self.rbf_output_limit)

        adaptive_signal = self.beta * np.power(np.abs(twist_error_paper) + 1e-9, self.p_over_q - 1.0) * sliding_surface
        weight_dot = -self.rbf_adaptation_gain * np.outer(features, adaptive_signal)
        if self.rbf_leak > 0.0:
            weight_dot -= self.rbf_leak * self.rbf_weights

        if update:
            self.rbf_weights = np.clip(
                self.rbf_weights + self.timestep * weight_dot,
                -self.rbf_weight_limit,
                self.rbf_weight_limit,
            )
            self.rbf_time += self.timestep

        return {
            "input": input_vec,
            "features": features,
            "wrench": wrench,
            "wrench_unclipped": wrench_unclipped,
            "adaptive_signal": adaptive_signal,
            "weight_dot": weight_dot,
        }

    def _rbf_input(
        self,
        qvel,
        target_rel_twist,
        target_rel_acc,
        pose_error_paper,
        twist_error_paper,
    ):
        qpos = self.data.qpos[self.qpos_adrs]
        raw = np.concatenate([
            qpos,
            qvel,
            target_rel_twist,
            target_rel_acc,
            pose_error_paper,
            twist_error_paper,
        ]).astype(np.float64)
        return raw / self.rbf_input_scale

    def _rbf_features(self, input_vec):
        diff = input_vec.reshape(1, -1) - self.rbf_centers
        dist_sq = np.einsum("ij,ij->i", diff, diff)
        return np.exp(-dist_sq / (2.0 * self.rbf_width * self.rbf_width))

    @staticmethod
    def _sig_power(value, power):
        value = np.asarray(value, dtype=np.float64)
        return np.sign(value) * np.power(np.abs(value), float(power))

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

    @staticmethod
    def _expand3(value, name):
        arr = np.asarray(value, dtype=np.float64)
        if arr.ndim == 0:
            return np.full(3, float(arr), dtype=np.float64)
        arr = arr.reshape(-1)
        if arr.shape != (3,):
            raise ValueError(f"{name} must be scalar or shape (3,), got {arr.shape}")
        return arr.copy()

    def _expand_rbf_input(self, value, name):
        arr = np.asarray(value, dtype=np.float64)
        if arr.ndim == 0:
            scale = np.full(self.rbf_input_dim, float(arr), dtype=np.float64)
        else:
            scale = arr.reshape(-1).copy()
        if scale.shape != (self.rbf_input_dim,):
            raise ValueError(f"{name} must be scalar or shape ({self.rbf_input_dim},), got {scale.shape}")
        if np.any(np.abs(scale) < 1e-12):
            raise ValueError(f"{name} must not contain zeros")
        return scale

    def _expand_joint(self, value, name):
        arr = np.asarray(value, dtype=np.float64)
        if arr.ndim == 0:
            return np.full(self.arm_joint_ids.shape[0], float(arr), dtype=np.float64)
        arr = arr.reshape(-1)
        if arr.shape != self.arm_joint_ids.shape:
            raise ValueError(f"{name} must be scalar or shape {self.arm_joint_ids.shape}, got {arr.shape}")
        return arr.copy()
