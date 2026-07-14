import numpy as np
import mujoco


class MobilePiBotController:
    """Computed-torque controller for the dual mobile PiBot model.

    The controller accepts target positions for the selected actuated joints,
    computes desired joint accelerations with PD gains, maps them through the
    joint-space mass matrix, adds MuJoCo bias forces, and writes torque commands
    to the matching motor actuators.
    """

    def __init__(
        self,
        model,
        data,
        joint_ids,
        actuator_ids,
        timestep,
        kp,
        damping_ratio,
        ki=0.0,
        effort_limits=np.inf,
        mm=1.0,
    ):
        self.model = model
        self.data = data
        self.joint_ids = np.asarray(joint_ids, dtype=np.int32).reshape(-1)
        self.actuator_ids = np.asarray(actuator_ids, dtype=np.int32).reshape(-1)
        if self.joint_ids.shape != self.actuator_ids.shape:
            raise ValueError(
                f"joint_ids and actuator_ids must have same shape, got "
                f"{self.joint_ids.shape} and {self.actuator_ids.shape}"
            )

        self.qpos_adrs = self.model.jnt_qposadr[self.joint_ids]
        self.dof_adrs = self.model.jnt_dofadr[self.joint_ids]
        self.timestep = float(timestep)
        self.mm = float(mm)

        self.kp = self._expand(kp, "kp")
        self.damping_ratio = self._expand(damping_ratio, "damping_ratio")
        self.kd = 2.0 * np.sqrt(np.clip(self.kp, 1e-8, None)) * self.damping_ratio
        self.ki = self._expand(ki, "ki")
        self.effort_limits = self._expand(effort_limits, "effort_limits")
        self.integral = np.zeros(self.joint_ids.shape[0], dtype=np.float64)
        self.full_mass = np.zeros((self.model.nv, self.model.nv), dtype=np.float64)

    def reset(self):
        self.integral[:] = 0.0

    def set_pd_gains(self, kp=None, damping_ratio=None):
        if kp is not None:
            self.kp = self._expand(kp, "kp")
        if damping_ratio is not None:
            self.damping_ratio = self._expand(damping_ratio, "damping_ratio")
        self.kd = 2.0 * np.sqrt(np.clip(self.kp, 1e-8, None)) * self.damping_ratio

    def run(self, target_qpos, target_ddq_override=None, override_indices=None):
        target = np.asarray(target_qpos, dtype=np.float64).reshape(-1)
        if target.shape != self.joint_ids.shape:
            raise ValueError(f"target must have shape {self.joint_ids.shape}, got {target.shape}")

        qpos = self.data.qpos[self.qpos_adrs]
        qvel = self.data.qvel[self.dof_adrs]
        q_error = target - qpos
        self.integral += q_error * self.timestep

        target_ddq = (self.kp * q_error - self.kd * qvel + self.ki * self.integral) / self.mm
        if target_ddq_override is not None:
            if override_indices is None:
                raise ValueError("override_indices must be provided when target_ddq_override is used")
            override_indices = np.asarray(override_indices, dtype=np.int32).reshape(-1)
            target_ddq_override = np.asarray(target_ddq_override, dtype=np.float64).reshape(-1)
            if target_ddq_override.shape != override_indices.shape:
                raise ValueError(
                    f"target_ddq_override and override_indices must have same shape, got "
                    f"{target_ddq_override.shape} and {override_indices.shape}"
                )
            if np.any(override_indices < 0) or np.any(override_indices >= self.joint_ids.shape[0]):
                raise ValueError(f"override_indices out of range: {override_indices}")
            target_ddq[override_indices] = target_ddq_override
            self.integral[override_indices] = 0.0

        mujoco.mj_fullM(self.model, self.full_mass, self.data.qM)
        mass = self.full_mass[np.ix_(self.dof_adrs, self.dof_adrs)]
        torque = mass @ target_ddq
        torque += self.data.qfrc_bias[self.dof_adrs]

        self.data.ctrl[self.actuator_ids] = torque
        return torque.copy()

    def _expand(self, value, name):
        arr = np.asarray(value, dtype=np.float64)
        if arr.ndim == 0:
            return np.full(self.joint_ids.shape[0], float(arr), dtype=np.float64)
        arr = arr.reshape(-1)
        if arr.shape != self.joint_ids.shape:
            raise ValueError(f"{name} must be scalar or shape {self.joint_ids.shape}, got {arr.shape}")
        return arr.copy()
