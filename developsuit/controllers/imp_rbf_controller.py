import numpy as np
import mujoco

from developsuit.utils.transform_utils import mat2quat, normalize_quat_wxyz, quat2axisangle, quat2mat


class SingleArmImpedanceTorqueController:
    """Single-arm torque controller for the impedance reference ``x_c``.

    This is an experimental version of the paper's final tracking layer.  The
    unknown dynamics term can be compensated either by the paper-style scalar
    adaptive RBF bound or by a conventional full-weight RBFNN that outputs all
    six arm-joint torques.  The public modes are ``z`` for debug tracking,
    ``paper`` for scalar-RBF homotopy, and ``full_rbf`` for full-weight-RBF
    homotopy.  The controller does not command the mobile base or gripper.

    The input reference pose is expressed in the world frame as
    ``[x, y, z, qw, qx, qy, qz]``.  At every control step, the controller reads
    the actual moving arm-base pose, converts target/current end-effector poses
    into that base frame, and uses only the selected 6 arm-joint Jacobian
    columns to generate joint torques.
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
        task_kp=(400.0, 400.0, 400.0, 80.0, 80.0, 80.0),
        task_damping_ratio=1.0,
        joint_damping=2.0,
        torque_limits=np.inf,
        jacobian_rcond=1e-4,
        use_jdot_qdot=True,
        si_feedback_gain=(2.0, 2.0, 2.0, 2.0, 2.0, 2.0),
        z_damping_k1=20.0,
        z_damping_k2=0.0,
        use_internal_wrench_torque=False,
        use_model_compensation=False,
        use_bias_compensation=False,
        use_task_pd_baseline=False,
        use_rbf_compensation=False,
        rbf_num_centers=64,
        rbf_center_range=1.0,
        rbf_width=4.0,
        rbf_input_scale=1.0,
        rbf_theta_init=0.1,
        rbf_theta_min=0.0,
        rbf_theta_max=100.0,
        rbf_adaptation_gain=1.0,
        rbf_leak=1.0,
        rbf_varrho=0.1,
        rbf_varrho_decay=0.0,
        rbf_varrho_min=1e-3,
        rbf_torque_limit=np.inf,
        rbf_initial_scale=0.0,
        rbf_residual_scale=0.1,
        rbf_homotopy_ramp_steps=1000,
        full_rbf_adaptation_gain=1.0,
        full_rbf_leak=1e-3,
        full_rbf_weight_limit=100.0,
        full_rbf_torque_limit=np.inf,
        full_rbf_robust_d_init=0.0,
        full_rbf_robust_d_min=0.0,
        full_rbf_robust_d_max=1000.0,
        full_rbf_robust_gamma=1.0,
        full_rbf_robust_sigma=0.0,
        full_rbf_robust_rho=0.1,
        full_rbf_robust_rho_decay=1.0,
        full_rbf_robust_rho_min=0.0,
        full_rbf_initial_weights=None,
        rbf_seed=0,
        debug_control_law="paper",
        debug_z_gain=20.0,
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
        self.joint_damping = self._expand_joint(joint_damping, "joint_damping")
        self.torque_limits = self._expand_joint(torque_limits, "torque_limits")
        self.jacobian_rcond = float(jacobian_rcond)
        self.use_jdot_qdot = bool(use_jdot_qdot)
        self.si_feedback_gain = self._expand6(si_feedback_gain, "si_feedback_gain")
        self.z_damping_k1 = float(z_damping_k1)
        self.z_damping_k2 = float(z_damping_k2)
        self.use_internal_wrench_torque = bool(use_internal_wrench_torque)
        self.use_model_compensation = bool(use_model_compensation)
        self.use_bias_compensation = bool(use_bias_compensation)
        self.use_task_pd_baseline = bool(use_task_pd_baseline)
        self.use_rbf_compensation = bool(use_rbf_compensation)
        self.debug_control_law = str(debug_control_law)
        if self.debug_control_law not in ("paper", "z", "full_rbf"):
            raise ValueError(
                f"debug_control_law must be paper, z, or full_rbf, got {self.debug_control_law!r}"
            )
        self.debug_z_gain = self._expand_joint(debug_z_gain, "debug_z_gain")

        self.rbf_input_dim = 24
        self.rbf_num_centers = int(rbf_num_centers)
        if self.rbf_num_centers <= 0:
            raise ValueError(f"rbf_num_centers must be positive, got {self.rbf_num_centers}")
        self.rbf_center_range = float(rbf_center_range)
        self.rbf_width = float(rbf_width)
        if self.rbf_width <= 0.0:
            raise ValueError(f"rbf_width must be positive, got {self.rbf_width}")
        self.rbf_input_scale = self._expand_rbf_input(rbf_input_scale, "rbf_input_scale")
        self.rbf_theta_init = float(rbf_theta_init)
        self.rbf_theta_min = float(rbf_theta_min)
        self.rbf_theta_max = float(rbf_theta_max)
        self.rbf_adaptation_gain = float(rbf_adaptation_gain)
        self.rbf_leak = float(rbf_leak)
        self.rbf_varrho = float(rbf_varrho)
        self.rbf_varrho_decay = float(rbf_varrho_decay)
        self.rbf_varrho_min = float(rbf_varrho_min)
        self.rbf_torque_limit = self._expand_joint(rbf_torque_limit, "rbf_torque_limit")
        self.rbf_initial_scale = float(rbf_initial_scale)
        self.rbf_residual_scale = float(rbf_residual_scale)
        self.rbf_homotopy_ramp_steps = int(rbf_homotopy_ramp_steps)
        self.full_rbf_adaptation_gain = float(full_rbf_adaptation_gain)
        self.full_rbf_leak = float(full_rbf_leak)
        self.full_rbf_weight_limit = float(full_rbf_weight_limit)
        self.full_rbf_torque_limit = self._expand_joint(full_rbf_torque_limit, "full_rbf_torque_limit")
        self.full_rbf_robust_d_init = float(full_rbf_robust_d_init)
        self.full_rbf_robust_d_min = float(full_rbf_robust_d_min)
        self.full_rbf_robust_d_max = float(full_rbf_robust_d_max)
        self.full_rbf_robust_gamma = float(full_rbf_robust_gamma)
        self.full_rbf_robust_sigma = float(full_rbf_robust_sigma)
        self.full_rbf_robust_rho = float(full_rbf_robust_rho)
        self.full_rbf_robust_rho_decay = float(full_rbf_robust_rho_decay)
        self.full_rbf_robust_rho_min = float(full_rbf_robust_rho_min)

        rng = np.random.default_rng(int(rbf_seed))
        self.rbf_centers = rng.uniform(
            low=-self.rbf_center_range,
            high=self.rbf_center_range,
            size=(self.rbf_num_centers, self.rbf_input_dim),
        )
        self.rbf_centers[0] = 0.0
        self.rbf_theta_hat = float(np.clip(self.rbf_theta_init, self.rbf_theta_min, self.rbf_theta_max))
        self.full_rbf_initial_weights = self._coerce_full_rbf_weights(full_rbf_initial_weights)
        self.full_rbf_weights = self.full_rbf_initial_weights.copy()
        self.full_rbf_robust_d_hat = float(
            np.clip(self.full_rbf_robust_d_init, self.full_rbf_robust_d_min, self.full_rbf_robust_d_max)
        )
        self.rbf_time = 0.0

        self.qpos_adrs = self.model.jnt_qposadr[self.arm_joint_ids]
        self.dof_adrs = self.model.jnt_dofadr[self.arm_joint_ids]
        self.inverse_data = mujoco.MjData(self.model)
        self.full_mass = np.zeros((self.model.nv, self.model.nv), dtype=np.float64)
        self.jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        self.jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        self.body_jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        self.body_jacr = np.zeros((3, self.model.nv), dtype=np.float64)

        self._prev_jac_rel = None
        self._prev_rho_dot_d = None
        self.last_info = {}

    def reset(self):
        self._prev_jac_rel = None
        self._prev_rho_dot_d = None
        self.rbf_theta_hat = float(np.clip(self.rbf_theta_init, self.rbf_theta_min, self.rbf_theta_max))
        self.full_rbf_weights[:] = self.full_rbf_initial_weights
        self.full_rbf_robust_d_hat = float(
            np.clip(self.full_rbf_robust_d_init, self.full_rbf_robust_d_min, self.full_rbf_robust_d_max)
        )
        self.rbf_time = 0.0
        self.last_info = {}

    def set_full_rbf_initial_weights(self, weights, reset_weights=True):
        self.full_rbf_initial_weights = self._coerce_full_rbf_weights(weights)
        if reset_weights:
            self.full_rbf_weights[:] = self.full_rbf_initial_weights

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
        """Track the impedance reference with arm-joint torques.

        Args:
            x_c_pose_world: 7-D world pose ``[x, y, z, qw, qx, qy, qz]``.
            dx_c_world: optional 6-D world twist ``[vx, vy, vz, wx, wy, wz]``.
            ddx_c_world: optional 6-D world acceleration.
            si_world: optional 6-D paper coupling error ``s_i`` in world frame.
                When provided, the controller computes
                ``rho_dot_d = J^dagger (x_dot_c - Lambda s_i)``.
            internal_wrench_world: optional 6-D internal wrench ``F_I`` in
                world frame, used by the paper-style torque term ``J^T F_I``.

        Returns:
            The 6-D arm actuator torque command.
        """
        x_c_pose_world = self._require_pose7(x_c_pose_world, "x_c_pose_world")
        dx_c_world = np.zeros(6, dtype=np.float64) if dx_c_world is None else self._require6(dx_c_world, "dx_c_world")
        ddx_c_world = (
            np.zeros(6, dtype=np.float64)
            if ddx_c_world is None
            else self._require6(ddx_c_world, "ddx_c_world")
        )
        si_world = None if si_world is None else self._require6(si_world, "si_world")
        paper_preview_si_world = (
            None
            if paper_preview_si_world is None
            else self._require6(paper_preview_si_world, "paper_preview_si_world")
        )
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
        jdot_qdot = self._estimate_jdot_qdot(jac_rel, qvel)
        jac_pinv = np.linalg.pinv(jac_rel, rcond=self.jacobian_rcond)
        desired_task_acc_pd = target_rel_acc + self.task_kp * pose_error + self.task_kd * twist_error
        ddq_task_pd = jac_pinv @ (desired_task_acc_pd - jdot_qdot)
        nullspace = np.eye(self.arm_joint_ids.shape[0], dtype=np.float64) - jac_pinv @ jac_rel
        ddq_task_pd -= nullspace @ (self.joint_damping * qvel)
        mujoco.mj_fullM(self.model, self.full_mass, self.data.qM)
        mass = self.full_mass[np.ix_(self.dof_adrs, self.dof_adrs)]
        bias_torque = self.data.qfrc_bias[self.dof_adrs].copy()
        task_pd_baseline_torque = mass @ ddq_task_pd + bias_torque

        if si_world is None:
            self._prev_rho_dot_d = None
            si_rel = np.zeros(6, dtype=np.float64)
            internal_wrench_rel = np.zeros(6, dtype=np.float64)
            raw_internal_wrench_torque = np.zeros(self.arm_joint_ids.shape[0], dtype=np.float64)
            internal_wrench_torque = np.zeros(self.arm_joint_ids.shape[0], dtype=np.float64)
            raw_model_compensation_torque = np.zeros(self.arm_joint_ids.shape[0], dtype=np.float64)
            inverse_model_compensation_torque = np.zeros(self.arm_joint_ids.shape[0], dtype=np.float64)
            model_compensation_torque = np.zeros(self.arm_joint_ids.shape[0], dtype=np.float64)
            z_damping_gain = 0.0
            z_damping_torque = np.zeros(self.arm_joint_ids.shape[0], dtype=np.float64)
            full_rbf_info = self._empty_full_rbf_info()
            full_rbf_robust_info = self._empty_full_rbf_robust_info()
            full_rbf_z_torque = np.zeros(self.arm_joint_ids.shape[0], dtype=np.float64)
            rho_dot_d = jac_pinv @ target_rel_twist
            rho_ddot_d = None
            z = qvel - rho_dot_d
            desired_task_acc = desired_task_acc_pd
            ddq = ddq_task_pd
            control_mode = "task_space_pd"
        else:
            base_rot = self.data.xmat[self.arm_base_body_id].reshape(3, 3).copy()
            si_rel = self._rotate_spatial_to_base(si_world, base_rot)
            internal_wrench_rel = self._rotate_spatial_to_base(internal_wrench_world, base_rot)
            # 论文式期望广义速度：
            # rho_dot_d = J^dagger (x_dot_c - Lambda * s_i)。
            # 这里所有量都已经转到运动机械臂基座坐标系下。
            desired_task_twist = target_rel_twist - self.si_feedback_gain * si_rel
            rho_dot_d = jac_pinv @ desired_task_twist
            if self._prev_rho_dot_d is None:
                rho_ddot_d = jac_pinv @ (target_rel_acc - jdot_qdot)
            else:
                rho_ddot_d = (rho_dot_d - self._prev_rho_dot_d) / self.timestep
            self._prev_rho_dot_d = rho_dot_d.copy()

            # z_i = rho_dot_i - rho_dot_i,d。这里用论文式 RBFNN 标量上界
            # 来补偿未知动力学项 f_i(I_i)，不再直接调用全模型逆动力学。
            z = qvel - rho_dot_d
            desired_task_acc = target_rel_acc
            inverse_model_compensation_torque = self._model_compensation_torque(rho_dot_d, rho_ddot_d)
            rbf_info = self._rbf_compensation_torque(
                qvel=qvel,
                rho_dot_d=rho_dot_d,
                rho_ddot_d=rho_ddot_d,
                z=z,
                update=self.debug_control_law == "paper",
            )
            full_rbf_info = self._full_rbf_compensation_torque(
                qvel=qvel,
                rho_dot_d=rho_dot_d,
                rho_ddot_d=rho_ddot_d,
                z=z,
                target_torque=inverse_model_compensation_torque,
                update=self.debug_control_law == "full_rbf",
            )
            full_rbf_robust_info = self._full_rbf_robust_torque(
                z=z,
                update=self.debug_control_law == "full_rbf",
            )
            if self.debug_control_law == "full_rbf":
                raw_model_compensation_torque = full_rbf_info["torque_raw"]
            else:
                raw_model_compensation_torque = rbf_info["torque_raw"]
            if self.use_model_compensation or self.use_rbf_compensation:
                model_compensation_torque = raw_model_compensation_torque
            else:
                model_compensation_torque = np.zeros(self.arm_joint_ids.shape[0], dtype=np.float64)
            raw_internal_wrench_torque = jac_rel.T @ internal_wrench_rel
            if self.use_internal_wrench_torque:
                internal_wrench_torque = raw_internal_wrench_torque
            else:
                internal_wrench_torque = np.zeros(self.arm_joint_ids.shape[0], dtype=np.float64)
            z_damping_gain = self.z_damping_k1 + self.z_damping_k2 * np.linalg.norm(internal_wrench_rel)
            z_damping_torque = -z_damping_gain * (jac_rel.T @ (jac_rel @ z))
            full_rbf_z_torque = z_damping_torque.copy()

            # debug_z 调试控制律 1：
            #   tau = M(q) * (rho_ddot_d + Kz * (rho_dot_d - qdot)) + H(q, qdot)
            debug_qdd_cmd = rho_ddot_d + self.debug_z_gain * (rho_dot_d - qvel)
            debug_z_torque = mass @ debug_qdd_cmd + bias_torque
            #
            # debug_z 调试控制律 2：
            #   tau = M(q) * (rho_ddot_d - Kz * J^T * J * z) + H(q, qdot)
            # 手动切换时注释/取消注释下面两组赋值即可。
            # debug_qdd_cmd = rho_ddot_d - self.debug_z_gain * (jac_rel.T @ (jac_rel @ z))
            # debug_z_torque = mass @ debug_qdd_cmd + bias_torque
            ddq = rho_ddot_d
            control_mode = "scalar_rbf_homotopy_tracking"
            if self.debug_control_law == "z":
                control_mode = "debug_z_velocity_tracking"
            elif self.debug_control_law == "full_rbf":
                control_mode = "full_weight_rbf_homotopy_tracking"

        if si_world is None:
            bias_compensation_torque = bias_torque.copy()
            task_pd_torque = task_pd_baseline_torque.copy()
            torque = task_pd_baseline_torque
        else:
            task_pd_torque = task_pd_baseline_torque if self.use_task_pd_baseline else np.zeros_like(task_pd_baseline_torque)
            bias_compensation_torque = bias_torque if self.use_bias_compensation else np.zeros_like(bias_torque)
            if self.use_task_pd_baseline:
                bias_compensation_torque = np.zeros_like(bias_torque)
            if self.debug_control_law == "z":
                torque = debug_z_torque
            elif self.debug_control_law in ("paper", "full_rbf"):
                homotopy_alpha = self._current_rbf_homotopy_alpha()
                safe_torque = bias_torque + mass @ (rho_ddot_d - self.debug_z_gain * z)
                # 论文式力矩项：
                #   scalar rbf: tau_paper = J_sigma^T F_I + tau_rbf_bound + tau_z
                #   full_rbf:   tau_paper = J_sigma^T F_I + W^T phi - k*J^T*J*z
                #                         - d_hat*z/(||z||+rho)
                # 其中 full_rbf 的 z 项由 z_damping_k1/k2 控制；debug_z_gain
                # 只用于 debug_z 和同伦 safe_torque。
                # 其中 J_sigma^T F_I 对应 internal_wrench_torque，是否启用由
                # use_internal_wrench_torque 控制。
                if self.debug_control_law == "full_rbf":
                    paper_torque = (
                        internal_wrench_torque
                        + model_compensation_torque
                        + full_rbf_z_torque
                        + full_rbf_robust_info["torque"]
                    )
                else:
                    paper_torque = internal_wrench_torque + model_compensation_torque + z_damping_torque
                torque = (1.0 - homotopy_alpha) * safe_torque + homotopy_alpha * paper_torque
            else:
                raise RuntimeError(f"unsupported debug_control_law {self.debug_control_law!r}")
        torque = np.clip(torque, -self.torque_limits, self.torque_limits)

        if paper_preview_si_world is None:
            if si_world is None:
                paper_preview_si_rel = np.zeros(6, dtype=np.float64)
                paper_preview_internal_wrench_rel = np.zeros(6, dtype=np.float64)
                paper_preview_rho_dot_d = np.zeros(self.arm_joint_ids.shape[0], dtype=np.float64)
                paper_preview_rho_ddot_d = np.zeros(self.arm_joint_ids.shape[0], dtype=np.float64)
                paper_preview_z = np.zeros(self.arm_joint_ids.shape[0], dtype=np.float64)
                paper_preview_internal_wrench_torque = np.zeros(self.arm_joint_ids.shape[0], dtype=np.float64)
                paper_preview_model_compensation_torque = np.zeros(self.arm_joint_ids.shape[0], dtype=np.float64)
                paper_preview_z_damping_torque = np.zeros(self.arm_joint_ids.shape[0], dtype=np.float64)
                paper_preview_rbf_info = self._empty_rbf_info()
            else:
                paper_preview_si_rel = si_rel.copy()
                paper_preview_internal_wrench_rel = internal_wrench_rel.copy()
                paper_preview_rho_dot_d = rho_dot_d.copy()
                paper_preview_rho_ddot_d = np.zeros_like(rho_dot_d) if rho_ddot_d is None else rho_ddot_d.copy()
                paper_preview_z = z.copy()
                paper_preview_internal_wrench_torque = raw_internal_wrench_torque.copy()
                paper_preview_model_compensation_torque = raw_model_compensation_torque.copy()
                paper_preview_z_damping_torque = z_damping_torque.copy()
                paper_preview_rbf_info = dict(rbf_info)
        else:
            base_rot = self.data.xmat[self.arm_base_body_id].reshape(3, 3).copy()
            paper_preview_si_rel = self._rotate_spatial_to_base(paper_preview_si_world, base_rot)
            paper_preview_internal_wrench_rel = self._rotate_spatial_to_base(internal_wrench_world, base_rot)
            paper_preview_task_twist = target_rel_twist - self.si_feedback_gain * paper_preview_si_rel
            paper_preview_rho_dot_d = jac_pinv @ paper_preview_task_twist
            paper_preview_rho_ddot_d = jac_pinv @ (target_rel_acc - jdot_qdot)
            paper_preview_z = qvel - paper_preview_rho_dot_d
            paper_preview_rbf_info = self._rbf_compensation_torque(
                qvel=qvel,
                rho_dot_d=paper_preview_rho_dot_d,
                rho_ddot_d=paper_preview_rho_ddot_d,
                z=paper_preview_z,
                update=False,
            )
            paper_preview_model_compensation_torque = paper_preview_rbf_info["torque_raw"]
            paper_preview_internal_wrench_torque = jac_rel.T @ paper_preview_internal_wrench_rel
            paper_preview_z_damping_gain = self.z_damping_k1 + self.z_damping_k2 * np.linalg.norm(
                paper_preview_internal_wrench_rel
            )
            paper_preview_z_damping_torque = -paper_preview_z_damping_gain * (
                jac_rel.T @ (jac_rel @ paper_preview_z)
            )
        paper_preview_total_torque = (
            paper_preview_model_compensation_torque
            + paper_preview_internal_wrench_torque
            + paper_preview_z_damping_torque
        )

        if si_world is None:
            paper_condition_jz_norm_sq = 0.0
            paper_condition_damping_term = 0.0
            paper_condition_varrho_theta = 0.0
            paper_condition_margin = 0.0
        else:
            jz = jac_rel @ z
            paper_condition_jz_norm_sq = float(np.dot(jz, jz))
            paper_condition_damping_term = float(self.z_damping_k1 * paper_condition_jz_norm_sq)
            paper_condition_varrho_theta = float(rbf_info["varrho"] * self.rbf_theta_hat)
            paper_condition_margin = paper_condition_damping_term - paper_condition_varrho_theta

        self.data.ctrl[self.arm_actuator_ids] = torque
        self.last_info = {
            "target_rel_pose": target_rel_pose.copy(),
            "current_rel_pose": current_rel_pose.copy(),
            "target_rel_twist": target_rel_twist.copy(),
            "current_rel_twist": current_rel_twist.copy(),
            "pose_error": pose_error.copy(),
            "twist_error": twist_error.copy(),
            "si_world": si_world.copy() if si_world is not None else None,
            "si_base": si_rel.copy(),
            "si_feedback_gain": self.si_feedback_gain.copy(),
            "internal_wrench_world": internal_wrench_world.copy(),
            "internal_wrench_base": internal_wrench_rel.copy(),
            "use_internal_wrench_torque": bool(self.use_internal_wrench_torque),
            "raw_internal_wrench_torque": raw_internal_wrench_torque.copy(),
            "internal_wrench_torque": internal_wrench_torque.copy(),
            "use_model_compensation": bool(self.use_model_compensation),
            "use_bias_compensation": bool(self.use_bias_compensation),
            "use_task_pd_baseline": bool(self.use_task_pd_baseline),
            "task_pd_baseline_torque": task_pd_torque.copy(),
            "bias_compensation_torque": bias_compensation_torque.copy(),
            "use_rbf_compensation": bool(self.use_rbf_compensation),
            "safe_torque": safe_torque.copy() if si_world is not None and self.debug_control_law in ("paper", "full_rbf") else np.zeros(self.arm_joint_ids.shape[0], dtype=np.float64),
            "paper_torque": paper_torque.copy() if si_world is not None and self.debug_control_law in ("paper", "full_rbf") else np.zeros(self.arm_joint_ids.shape[0], dtype=np.float64),
            "inverse_model_compensation_torque": inverse_model_compensation_torque.copy(),
            "raw_model_compensation_torque": raw_model_compensation_torque.copy(),
            "rbf_input": rbf_info["input"].copy() if si_world is not None else np.zeros(self.rbf_input_dim),
            "rbf_features": rbf_info["features"].copy() if si_world is not None else np.zeros(self.rbf_num_centers),
            "rbf_ybar_norm_sq": float(rbf_info["ybar_norm_sq"]) if si_world is not None else 0.0,
            "rbf_denom": float(rbf_info["denom"]) if si_world is not None else 0.0,
            "rbf_varrho": float(rbf_info["varrho"]) if si_world is not None else self._current_rbf_varrho(),
            "rbf_initial_scale": float(self.rbf_initial_scale),
            "rbf_residual_scale": float(self.rbf_residual_scale),
            "rbf_enabled_step": int(round(self.rbf_time / self.timestep)),
            "rbf_homotopy_alpha": float(self._current_rbf_homotopy_alpha()),
            "rbf_homotopy_ramp_steps": int(self.rbf_homotopy_ramp_steps),
            "rbf_theta_hat": float(self.rbf_theta_hat),
            "rbf_theta_dot": float(rbf_info["theta_dot"]) if si_world is not None else 0.0,
            "rbf_excitation": float(rbf_info["excitation"]) if si_world is not None else 0.0,
            "paper_condition_k1": float(self.z_damping_k1),
            "paper_condition_jz_norm_sq": paper_condition_jz_norm_sq,
            "paper_condition_damping_term": paper_condition_damping_term,
            "paper_condition_varrho_theta": paper_condition_varrho_theta,
            "paper_condition_margin": paper_condition_margin,
            "paper_condition_satisfied": bool(paper_condition_margin >= 0.0),
            "rbf_torque_raw": raw_model_compensation_torque.copy(),
            "rbf_torque": model_compensation_torque.copy(),
            "full_rbf_torque": full_rbf_info["torque_raw"].copy(),
            "full_rbf_torque_unclipped": full_rbf_info["torque_unclipped"].copy(),
            "full_rbf_features_aug": full_rbf_info["features_aug"].copy(),
            "full_rbf_target_torque": full_rbf_info["target_torque"].copy(),
            "full_rbf_error": full_rbf_info["error"].copy(),
            "full_rbf_error_norm": float(np.linalg.norm(full_rbf_info["error"])),
            "full_rbf_weight_norm": float(np.linalg.norm(self.full_rbf_weights)),
            "full_rbf_weight_dot_norm": float(np.linalg.norm(full_rbf_info["weight_dot"])),
            "full_rbf_z_torque": full_rbf_z_torque.copy(),
            "full_rbf_robust_d_hat": float(self.full_rbf_robust_d_hat),
            "full_rbf_robust_d_dot": float(full_rbf_robust_info["d_dot"]),
            "full_rbf_robust_rho": float(full_rbf_robust_info["rho"]),
            "full_rbf_robust_excitation": float(full_rbf_robust_info["excitation"]),
            "full_rbf_robust_torque": full_rbf_robust_info["torque"].copy(),
            "qvel": qvel.copy(),
            "rho_dot_d": rho_dot_d.copy(),
            "rho_ddot_d": None if rho_ddot_d is None else rho_ddot_d.copy(),
            "z": z.copy(),
            "z_damping_gain": float(z_damping_gain),
            "z_damping_torque": z_damping_torque.copy(),
            "debug_control_law": self.debug_control_law,
            "debug_z_gain": self.debug_z_gain.copy(),
            "debug_qdd_cmd": debug_qdd_cmd.copy() if si_world is not None else np.zeros(self.arm_joint_ids.shape[0], dtype=np.float64),
            "debug_z_torque": debug_z_torque.copy() if si_world is not None else np.zeros(self.arm_joint_ids.shape[0], dtype=np.float64),
            "model_compensation_torque": model_compensation_torque.copy(),
            "paper_preview_si_base": paper_preview_si_rel.copy(),
            "paper_preview_internal_wrench_base": paper_preview_internal_wrench_rel.copy(),
            "paper_preview_rho_dot_d": paper_preview_rho_dot_d.copy(),
            "paper_preview_rho_ddot_d": paper_preview_rho_ddot_d.copy(),
            "paper_preview_z": paper_preview_z.copy(),
            "paper_preview_model_compensation_torque": paper_preview_model_compensation_torque.copy(),
            "paper_preview_rbf_input": paper_preview_rbf_info["input"].copy(),
            "paper_preview_rbf_ybar_norm_sq": float(paper_preview_rbf_info["ybar_norm_sq"]),
            "paper_preview_rbf_denom": float(paper_preview_rbf_info["denom"]),
            "paper_preview_rbf_varrho": float(paper_preview_rbf_info["varrho"]),
            "paper_preview_rbf_theta_hat": float(paper_preview_rbf_info["theta_hat"]),
            "paper_preview_rbf_excitation": float(paper_preview_rbf_info["excitation"]),
            "paper_preview_internal_wrench_torque": paper_preview_internal_wrench_torque.copy(),
            "paper_preview_z_damping_torque": paper_preview_z_damping_torque.copy(),
            "paper_preview_total_torque": paper_preview_total_torque.copy(),
            "desired_task_acc": desired_task_acc.copy(),
            "jdot_qdot": jdot_qdot.copy(),
            "ddq": ddq.copy(),
            "torque": torque.copy(),
            "torque_limits": self.torque_limits.copy(),
            "jacobian": jac_rel.copy(),
            "base_twist_world": self.base_twist_world.copy(),
            "control_mode": control_mode,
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

    def _model_compensation_torque(self, rho_dot_d, rho_ddot_d):
        """用 MuJoCo 逆动力学计算论文中的 f_i 项。

        对应
            f_i = M_i rho_ddot_i,d + C_i rho_dot_i,d + g_i

        这里把当前系统的 qpos 复制到一份临时 MjData，然后把本机械臂
        6个关节的 qvel/qacc 替换为 rho_dot_d/rho_ddot_d，再调用
        ``mj_inverse``。返回值是这6个机械臂关节上的逆动力学力矩。
        """
        self.inverse_data.qpos[:] = self.data.qpos
        self.inverse_data.qvel[:] = self.data.qvel
        self.inverse_data.qacc[:] = 0.0
        self.inverse_data.ctrl[:] = 0.0
        self.inverse_data.qfrc_applied[:] = 0.0
        self.inverse_data.xfrc_applied[:] = 0.0
        self.inverse_data.qvel[self.dof_adrs] = rho_dot_d
        self.inverse_data.qacc[self.dof_adrs] = rho_ddot_d
        if self.model.na:
            self.inverse_data.act[:] = self.data.act

        mujoco.mj_fwdPosition(self.model, self.inverse_data)
        mujoco.mj_fwdVelocity(self.model, self.inverse_data)
        mujoco.mj_inverse(self.model, self.inverse_data)
        return self.inverse_data.qfrc_inverse[self.dof_adrs].copy()

    def _rbf_compensation_torque(self, qvel, rho_dot_d, rho_ddot_d, z, update):
        """论文式 RBFNN 标量上界补偿项。

        原论文用 RBFNN 近似未知项
            f_i(I_i), I_i = [rho_i, rho_dot_i, rho_dot_i,d, rho_ddot_i,d].
        当前实验版不控制底盘，因此使用
            I_i = [q_arm, qdot_arm, rho_dot_d, rho_ddot_d].
        在线只更新标量 theta_hat，而不是完整权重矩阵。
        """
        input_vec = self._rbf_input(qvel, rho_dot_d, rho_ddot_d)
        features = self._rbf_features(input_vec)
        ybar_norm_sq = float(np.dot(features, features) + 1.0)
        z_norm_sq = float(np.dot(z, z))
        varrho = self._current_rbf_varrho()
        denom = float(np.sqrt(z_norm_sq * ybar_norm_sq + varrho * varrho))
        if denom < 1e-12:
            torque_raw = np.zeros(self.arm_joint_ids.shape[0], dtype=np.float64)
            excitation = 0.0
        else:
            torque_raw = -self.rbf_theta_hat * z * ybar_norm_sq / denom
            excitation = z_norm_sq * ybar_norm_sq / denom
        torque_limited = np.clip(torque_raw, -self.rbf_torque_limit, self.rbf_torque_limit)

        theta_dot = self.rbf_adaptation_gain * (excitation - self.rbf_leak * varrho * self.rbf_theta_hat)
        if update:
            self.rbf_theta_hat = float(
                np.clip(
                    self.rbf_theta_hat + self.timestep * theta_dot,
                    self.rbf_theta_min,
                    self.rbf_theta_max,
                )
            )
            self.rbf_time += self.timestep

        return {
            "input": input_vec,
            "features": features,
            "ybar_norm_sq": ybar_norm_sq,
            "z_norm_sq": z_norm_sq,
            "varrho": varrho,
            "denom": denom,
            "theta_hat": float(self.rbf_theta_hat),
            "theta_dot": float(theta_dot),
            "excitation": float(excitation),
            "torque_raw": torque_limited,
            "torque_unclipped": torque_raw,
        }

    def _full_rbf_compensation_torque(self, qvel, rho_dot_d, rho_ddot_d, z, target_torque, update):
        """完整权重 RBFNN 动力学拟合项。

        这里拟合的是 6 维关节动力学项：
            f(q, qdot, qd_dot, qd_ddot) = M(q) qd_ddot + C(q, qdot) qd_dot + g(q)

        target_torque 由 MuJoCo 逆动力学读出，仅作为日志中的拟合误差参考；
        权重更新使用 Lyapunov 型自适应律 ``W_dot = -Gamma phi z^T``。
        RBFNN 输出为
            tau_nn = Phi(I)^T W
        其中 W 是 (num_centers + 1) x 6 的完整权重矩阵，最后一维特征是
        常数 bias feature。
        """
        input_vec = self._rbf_input(qvel, rho_dot_d, rho_ddot_d)
        features = self._rbf_features(input_vec)
        features_aug = np.concatenate([features, np.array([1.0], dtype=np.float64)])
        z = np.asarray(z, dtype=np.float64).reshape(self.arm_joint_ids.shape[0])
        target_torque = np.asarray(target_torque, dtype=np.float64).reshape(self.arm_joint_ids.shape[0])

        torque_unclipped = features_aug @ self.full_rbf_weights
        error = target_torque - torque_unclipped
        feature_norm_sq = float(np.dot(features_aug, features_aug))
        denom = feature_norm_sq + self.rbf_varrho
        weight_dot = -self.full_rbf_adaptation_gain * np.outer(features_aug, z)
        if self.full_rbf_leak > 0.0:
            weight_dot -= self.full_rbf_leak * self.full_rbf_weights
        # 旧版监督拟合更新律：用 MuJoCo inverse dynamics 的 target torque 误差更新。
        # 这里按论文 Lyapunov 自适应律改为用 z 更新，因此保留旧公式作对照。
        # weight_dot = (
        #     self.full_rbf_adaptation_gain * np.outer(features_aug, error) / denom
        #     - self.full_rbf_leak * self.full_rbf_weights
        # )

        if update:
            self.full_rbf_weights = np.clip(
                self.full_rbf_weights + self.timestep * weight_dot,
                -self.full_rbf_weight_limit,
                self.full_rbf_weight_limit,
            )
            self.rbf_time += self.timestep
            torque_unclipped = features_aug @ self.full_rbf_weights
            error = target_torque - torque_unclipped

        torque_limited = np.clip(torque_unclipped, -self.full_rbf_torque_limit, self.full_rbf_torque_limit)
        return {
            "input": input_vec,
            "features": features,
            "features_aug": features_aug,
            "feature_norm_sq": feature_norm_sq,
            "denom": float(denom),
            "target_torque": target_torque.copy(),
            "error": error.copy(),
            "weight_dot": weight_dot.copy(),
            "torque_raw": torque_limited,
            "torque_unclipped": torque_unclipped.copy(),
        }

    def _full_rbf_robust_torque(self, z, update):
        """完整权重 RBFNN 的自适应鲁棒上界项。

        控制项：
            tau_robust = -d_hat * z / (||z|| + rho(t))

        自适应律：
            d_hat_dot = gamma_d * ||z||^2 / (||z|| + rho(t))
                        - sigma_d * rho(t) * d_hat
        """
        z = np.asarray(z, dtype=np.float64).reshape(self.arm_joint_ids.shape[0])
        z_norm = float(np.linalg.norm(z))
        rho = self._current_full_rbf_robust_rho()
        denom = z_norm + rho
        if denom <= 1e-12:
            torque = np.zeros(self.arm_joint_ids.shape[0], dtype=np.float64)
            excitation = 0.0
        else:
            torque = -self.full_rbf_robust_d_hat * z / denom
            excitation = z_norm * z_norm / denom

        d_dot = (
            self.full_rbf_robust_gamma * excitation
            - self.full_rbf_robust_sigma * rho * self.full_rbf_robust_d_hat
        )
        if update:
            self.full_rbf_robust_d_hat = float(
                np.clip(
                    self.full_rbf_robust_d_hat + self.timestep * d_dot,
                    self.full_rbf_robust_d_min,
                    self.full_rbf_robust_d_max,
                )
            )
            if denom > 1e-12:
                torque = -self.full_rbf_robust_d_hat * z / denom

        return {
            "z_norm": z_norm,
            "rho": rho,
            "denom": denom,
            "excitation": excitation,
            "d_hat": float(self.full_rbf_robust_d_hat),
            "d_dot": float(d_dot),
            "torque": torque,
        }

    def _rbf_input(self, qvel, rho_dot_d, rho_ddot_d):
        qpos = self.data.qpos[self.qpos_adrs]
        raw = np.concatenate([qpos, qvel, rho_dot_d, rho_ddot_d]).astype(np.float64)
        return raw / self.rbf_input_scale

    def _rbf_features(self, input_vec):
        diff = input_vec.reshape(1, -1) - self.rbf_centers
        dist_sq = np.einsum("ij,ij->i", diff, diff)
        return np.exp(-dist_sq / (self.rbf_width * self.rbf_width))

    def _current_rbf_varrho(self):
        decayed = self.rbf_varrho * np.exp(-self.rbf_varrho_decay * self.rbf_time)
        return float(max(self.rbf_varrho_min, decayed))

    def _current_rbf_homotopy_alpha(self):
        start = float(np.clip(self.rbf_initial_scale, 0.0, 1.0))
        end = float(np.clip(self.rbf_residual_scale, 0.0, 1.0))
        if self.rbf_homotopy_ramp_steps <= 0:
            return end
        step_index = max(0, int(round(self.rbf_time / self.timestep)))
        progress = min(1.0, step_index / float(self.rbf_homotopy_ramp_steps))
        return float(np.clip(start + (end - start) * progress, 0.0, 1.0))

    def _current_full_rbf_robust_rho(self):
        decayed = self.full_rbf_robust_rho * np.exp(-self.full_rbf_robust_rho_decay * self.rbf_time)
        return float(max(self.full_rbf_robust_rho_min, decayed))

    def _empty_rbf_info(self):
        return {
            "input": np.zeros(self.rbf_input_dim, dtype=np.float64),
            "features": np.zeros(self.rbf_num_centers, dtype=np.float64),
            "ybar_norm_sq": 0.0,
            "z_norm_sq": 0.0,
            "varrho": self._current_rbf_varrho(),
            "denom": 0.0,
            "theta_hat": float(self.rbf_theta_hat),
            "theta_dot": 0.0,
            "excitation": 0.0,
            "torque_raw": np.zeros(self.arm_joint_ids.shape[0], dtype=np.float64),
            "torque_unclipped": np.zeros(self.arm_joint_ids.shape[0], dtype=np.float64),
        }

    def _empty_full_rbf_info(self):
        feature_count = self.rbf_num_centers + 1
        return {
            "input": np.zeros(self.rbf_input_dim, dtype=np.float64),
            "features": np.zeros(self.rbf_num_centers, dtype=np.float64),
            "features_aug": np.zeros(feature_count, dtype=np.float64),
            "feature_norm_sq": 0.0,
            "denom": 0.0,
            "target_torque": np.zeros(self.arm_joint_ids.shape[0], dtype=np.float64),
            "error": np.zeros(self.arm_joint_ids.shape[0], dtype=np.float64),
            "weight_dot": np.zeros((feature_count, self.arm_joint_ids.shape[0]), dtype=np.float64),
            "torque_raw": np.zeros(self.arm_joint_ids.shape[0], dtype=np.float64),
            "torque_unclipped": np.zeros(self.arm_joint_ids.shape[0], dtype=np.float64),
        }

    def _empty_full_rbf_robust_info(self):
        return {
            "z_norm": 0.0,
            "rho": self._current_full_rbf_robust_rho(),
            "denom": self._current_full_rbf_robust_rho(),
            "excitation": 0.0,
            "d_hat": float(self.full_rbf_robust_d_hat),
            "d_dot": 0.0,
            "torque": np.zeros(self.arm_joint_ids.shape[0], dtype=np.float64),
        }

    def _estimate_jdot_qdot(self, jac_rel, qvel):
        if not self.use_jdot_qdot or self._prev_jac_rel is None:
            self._prev_jac_rel = jac_rel.copy()
            return np.zeros(6, dtype=np.float64)
        jdot_qdot = ((jac_rel - self._prev_jac_rel) / self.timestep) @ qvel
        self._prev_jac_rel = jac_rel.copy()
        return jdot_qdot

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

    def _coerce_full_rbf_weights(self, weights):
        expected_shape = (self.rbf_num_centers + 1, self.arm_joint_ids.shape[0])
        if weights is None:
            return np.zeros(expected_shape, dtype=np.float64)
        arr = np.asarray(weights, dtype=np.float64)
        if arr.shape != expected_shape:
            raise ValueError(f"full_rbf_initial_weights must have shape {expected_shape}, got {arr.shape}")
        return arr.copy()

    def _expand_joint(self, value, name):
        arr = np.asarray(value, dtype=np.float64)
        if arr.ndim == 0:
            return np.full(self.arm_joint_ids.shape[0], float(arr), dtype=np.float64)
        arr = arr.reshape(-1)
        if arr.shape != self.arm_joint_ids.shape:
            raise ValueError(f"{name} must be scalar or shape {self.arm_joint_ids.shape}, got {arr.shape}")
        return arr.copy()
