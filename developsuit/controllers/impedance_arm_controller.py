import numpy as np
import mujoco

from developsuit.utils.transform_utils import mat2quat, normalize_quat_wxyz, quat2axisangle, quat2mat


class SingleArmImpedanceTorqueController:
    """Single-arm torque controller for the impedance reference ``x_c``.

    This is a MuJoCo-model version of the paper's final tracking layer.  The
    RBFNN unknown-dynamics compensation is replaced by the mass matrix and bias
    terms read from MuJoCo.  The controller does not command the mobile base or
    gripper.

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
        self.debug_control_law = str(debug_control_law)
        if self.debug_control_law not in ("paper", "z"):
            raise ValueError(f"debug_control_law must be paper or z, got {self.debug_control_law!r}")
        self.debug_z_gain = self._expand_joint(debug_z_gain, "debug_z_gain")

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

        # =========================
        # 控制模式 1: task_space_pd
        # =========================
        # 触发条件：不传入 si_world。
        # 控制律：tau = M * qdd_task_pd + qfrc_bias。
        # 作用：普通任务空间PD computed-torque 跟踪，用作没有论文 s_i
        #      反馈时的默认稳定控制。
        if si_world is None:
            self._prev_rho_dot_d = None
            si_rel = np.zeros(6, dtype=np.float64)
            internal_wrench_rel = np.zeros(6, dtype=np.float64)
            raw_internal_wrench_torque = np.zeros(self.arm_joint_ids.shape[0], dtype=np.float64)
            internal_wrench_torque = np.zeros(self.arm_joint_ids.shape[0], dtype=np.float64)
            raw_model_compensation_torque = np.zeros(self.arm_joint_ids.shape[0], dtype=np.float64)
            model_compensation_torque = np.zeros(self.arm_joint_ids.shape[0], dtype=np.float64)
            z_damping_gain = 0.0
            z_damping_torque = np.zeros(self.arm_joint_ids.shape[0], dtype=np.float64)
            rho_dot_d = jac_pinv @ target_rel_twist
            rho_ddot_d = None
            z = qvel - rho_dot_d
            desired_task_acc = desired_task_acc_pd
            ddq = ddq_task_pd
            control_mode = "task_space_pd"
        else:
            # =========================
            # 论文相关控制模式的公共前置计算
            # =========================
            # 这些量会被下面 3 个模式共用：
            #   2. paper_si_velocity_tracking
            #   3. debug_z_velocity_tracking
            #
            # 论文速度参考：
            #   rho_dot_d = J^dagger * (x_dot_c - Lambda * s_i)
            # 速度误差：
            #   z = qdot - rho_dot_d
            # 其中所有任务空间量都先转到当前运动机械臂基座坐标系下。
            base_rot = self.data.xmat[self.arm_base_body_id].reshape(3, 3).copy()
            si_rel = self._rotate_spatial_to_base(si_world, base_rot)
            internal_wrench_rel = self._rotate_spatial_to_base(internal_wrench_world, base_rot)
            desired_task_twist = target_rel_twist - self.si_feedback_gain * si_rel
            rho_dot_d = jac_pinv @ desired_task_twist
            if self._prev_rho_dot_d is None:
                rho_ddot_d = jac_pinv @ (target_rel_acc - jdot_qdot)
            else:
                rho_ddot_d = (rho_dot_d - self._prev_rho_dot_d) / self.timestep
            self._prev_rho_dot_d = rho_dot_d.copy()

            # z_i = rho_dot_i - rho_dot_i,d。当前版本用 MuJoCo 的动力学
            # 矩阵和 bias 代替论文中的 RBFNN 未知动力学补偿。
            z = qvel - rho_dot_d
            desired_task_acc = target_rel_acc
            raw_model_compensation_torque = self._model_compensation_torque(rho_dot_d, rho_ddot_d)
            if self.use_model_compensation:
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

            debug_qdd_cmd = rho_ddot_d + self.debug_z_gain * (rho_dot_d - qvel)
            debug_z_torque = mass @ debug_qdd_cmd + bias_torque

            # 备选 debug_z 控制律，手动切换时取消下面两行注释，并注释上面两行：
            #   tau = M(q) * (rho_ddot_d - k * J^T * J * z) + H(q, qdot)
            # debug_qdd_cmd = rho_ddot_d - self.debug_z_gain * (jac_rel.T @ (jac_rel @ z))
            # debug_z_torque = mass @ debug_qdd_cmd + bias_torque

            # debug_z_torque = - self.debug_z_gain * z

            ddq = rho_ddot_d
            control_mode = "paper_si_velocity_tracking"
            if self.debug_control_law == "z":
                # 控制模式 3: debug_z_velocity_tracking
                control_mode = "debug_z_velocity_tracking"

        # =========================
        # 按控制模式选择最终力矩
        # =========================
        if si_world is None:
            # 控制模式 1: task_space_pd
            # tau = M * qdd_task_pd + qfrc_bias
            bias_compensation_torque = bias_torque.copy()
            task_pd_torque = task_pd_baseline_torque.copy()
            torque = task_pd_baseline_torque
        else:
            task_pd_torque = task_pd_baseline_torque if self.use_task_pd_baseline else np.zeros_like(task_pd_baseline_torque)
            bias_compensation_torque = bias_torque if self.use_bias_compensation else np.zeros_like(bias_torque)
            if self.use_task_pd_baseline:
                bias_compensation_torque = np.zeros_like(bias_torque)
            if self.debug_control_law == "z":
                # 控制模式 3: debug_z_velocity_tracking
                # tau = M * (rho_ddot_d - Kz * z) + qfrc_bias
                # 可手动改为：
                # tau = M * (rho_ddot_d - k * J^T * J * z) + qfrc_bias
                torque = debug_z_torque
            else:
                # 控制模式 2: paper_si_velocity_tracking
                # tau = optional_task_pd + optional_qfrc_bias
                #       + optional_model_compensation
                #       + optional_J^T_FI
                #       - k * J^T * J * z
                torque = task_pd_torque + bias_compensation_torque + model_compensation_torque + internal_wrench_torque + z_damping_torque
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
            else:
                paper_preview_si_rel = si_rel.copy()
                paper_preview_internal_wrench_rel = internal_wrench_rel.copy()
                paper_preview_rho_dot_d = rho_dot_d.copy()
                paper_preview_rho_ddot_d = np.zeros_like(rho_dot_d) if rho_ddot_d is None else rho_ddot_d.copy()
                paper_preview_z = z.copy()
                paper_preview_internal_wrench_torque = raw_internal_wrench_torque.copy()
                paper_preview_model_compensation_torque = raw_model_compensation_torque.copy()
                paper_preview_z_damping_torque = z_damping_torque.copy()
        else:
            base_rot = self.data.xmat[self.arm_base_body_id].reshape(3, 3).copy()
            paper_preview_si_rel = self._rotate_spatial_to_base(paper_preview_si_world, base_rot)
            paper_preview_internal_wrench_rel = self._rotate_spatial_to_base(internal_wrench_world, base_rot)
            paper_preview_task_twist = target_rel_twist - self.si_feedback_gain * paper_preview_si_rel
            paper_preview_rho_dot_d = jac_pinv @ paper_preview_task_twist
            paper_preview_rho_ddot_d = jac_pinv @ (target_rel_acc - jdot_qdot)
            paper_preview_z = qvel - paper_preview_rho_dot_d
            paper_preview_model_compensation_torque = self._model_compensation_torque(
                paper_preview_rho_dot_d,
                paper_preview_rho_ddot_d,
            )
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
            "raw_model_compensation_torque": raw_model_compensation_torque.copy(),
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

    def _expand_joint(self, value, name):
        arr = np.asarray(value, dtype=np.float64)
        if arr.ndim == 0:
            return np.full(self.arm_joint_ids.shape[0], float(arr), dtype=np.float64)
        arr = arr.reshape(-1)
        if arr.shape != self.arm_joint_ids.shape:
            raise ValueError(f"{name} must be scalar or shape {self.arm_joint_ids.shape}, got {arr.shape}")
        return arr.copy()
