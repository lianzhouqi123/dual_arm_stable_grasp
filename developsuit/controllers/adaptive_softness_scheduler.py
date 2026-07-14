from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from developsuit.utils.transform_utils import (
    normalize_quat_wxyz,
    quat2axisangle,
    quat2mat,
    mat2quat,
)


class AdaptiveSoftnessScheduler:
    """Continuous shared soft/hard scheduler for the dual-arm controller.

    ``alpha=0`` is the hard mode and ``alpha=1`` is the soft mode.  Local
    force/pose risk indicators are combined with a common-pair maximum so the
    two arms do not enter conflicting soft and hard modes while grasping the
    same object.
    """

    def __init__(
        self,
        timestep: float,
        internal_wrench_scale: Sequence[float],
        object_pose_scale: Sequence[float],
        alpha_nominal: float = 0.2,
        force_rise_start: float = 0.5,
        force_rise_full: float = 1.0,
        force_recovery_threshold: float = 0.35,
        pose_rise_start: float = 0.3,
        pose_rise_full: float = 1.0,
        tau_soft: float = 0.05,
        tau_hard: float = 1.0,
        force_low_dwell: float = 0.3,
        force_envelope_tau: float = 0.03,
        initial_alpha: Optional[float] = None,
        enabled: bool = True,
    ) -> None:
        self.timestep = float(timestep)
        self.internal_wrench_scale = self._require_positive_6d(
            internal_wrench_scale,
            "internal_wrench_scale",
        )
        self.object_pose_scale = self._require_positive_6d(
            object_pose_scale,
            "object_pose_scale",
        )
        self.alpha_nominal = self._require_unit_interval(alpha_nominal, "alpha_nominal")
        self.force_rise_start = float(force_rise_start)
        self.force_rise_full = float(force_rise_full)
        self.force_recovery_threshold = float(force_recovery_threshold)
        self.pose_rise_start = float(pose_rise_start)
        self.pose_rise_full = float(pose_rise_full)
        self.tau_soft = float(tau_soft)
        self.tau_hard = float(tau_hard)
        self.force_low_dwell = float(force_low_dwell)
        self.force_envelope_tau = float(force_envelope_tau)
        self.enabled = bool(enabled)

        if self.force_rise_start < 0.0 or self.force_rise_full <= self.force_rise_start:
            raise ValueError("force risk thresholds must satisfy 0 <= start < full")
        if self.pose_rise_start < 0.0 or self.pose_rise_full <= self.pose_rise_start:
            raise ValueError("pose risk thresholds must satisfy 0 <= start < full")
        if self.force_recovery_threshold < 0.0:
            raise ValueError("force_recovery_threshold must be nonnegative")
        if self.timestep <= 0.0:
            raise ValueError("timestep must be positive")
        if self.tau_soft <= 0.0 or self.tau_hard <= 0.0:
            raise ValueError("tau_soft and tau_hard must be positive")
        if self.force_low_dwell < 0.0 or self.force_envelope_tau <= 0.0:
            raise ValueError("force_low_dwell must be nonnegative and force_envelope_tau positive")

        self.initial_alpha = (
            self.alpha_nominal
            if initial_alpha is None
            else self._require_unit_interval(initial_alpha, "initial_alpha")
        )
        self.reset()

    def reset(self) -> None:
        initial_alpha = float(self.initial_alpha if self.enabled else 0.0)
        self.alpha = initial_alpha
        self.alpha_command = initial_alpha
        self.alpha_force_local = np.full(2, initial_alpha, dtype=np.float64)
        self.alpha_pose_local = np.full(2, initial_alpha, dtype=np.float64)
        self.alpha_command_local = np.full(2, initial_alpha, dtype=np.float64)
        self.rho_force_raw_local = np.zeros(2, dtype=np.float64)
        self.rho_force_local = np.zeros(2, dtype=np.float64)
        self.rho_pose = 0.0
        self.force_low_time = 0.0
        self.last_tau = self.tau_hard
        self.initialized = False

    def update(
        self,
        internal_wrench: Sequence[float],
        desired_internal_wrench: Sequence[float],
        object_pose_error: Optional[Sequence[float]] = None,
        dt: Optional[float] = None,
    ) -> float:
        """Update and return the common pair softness state."""
        internal_wrench = np.asarray(internal_wrench, dtype=np.float64).reshape(2, 6)
        desired_internal_wrench = np.asarray(desired_internal_wrench, dtype=np.float64).reshape(2, 6)
        if object_pose_error is None:
            object_pose_error = np.zeros(6, dtype=np.float64)
        object_pose_error = np.asarray(object_pose_error, dtype=np.float64).reshape(6)
        if not np.all(np.isfinite(internal_wrench)):
            raise ValueError("internal_wrench must be finite")
        if not np.all(np.isfinite(desired_internal_wrench)):
            raise ValueError("desired_internal_wrench must be finite")
        if not np.all(np.isfinite(object_pose_error)):
            raise ValueError("object_pose_error must be finite")

        dt = self.timestep if dt is None else float(dt)
        if dt <= 0.0:
            raise ValueError("dt must be positive")

        force_error = internal_wrench - desired_internal_wrench
        self.rho_force_raw_local = np.max(
            np.abs(force_error) / self.internal_wrench_scale.reshape(1, 6),
            axis=1,
        )
        if not self.initialized:
            self.rho_force_local = self.rho_force_raw_local.copy()
            self.initialized = True
        else:
            envelope_alpha = dt / (self.force_envelope_tau + dt)
            self.rho_force_local += envelope_alpha * (
                self.rho_force_raw_local - self.rho_force_local
            )

        self.rho_pose = float(np.max(np.abs(object_pose_error) / self.object_pose_scale))
        self.alpha_force_local = self._smoothstep_vector(
            self.rho_force_local,
            self.force_rise_start,
            self.force_rise_full,
        )
        pose_softness = self._smoothstep(
            self.rho_pose,
            self.pose_rise_start,
            self.pose_rise_full,
        )
        self.alpha_pose_local = np.full(
            2,
            self.alpha_nominal * (1.0 - pose_softness),
            dtype=np.float64,
        )
        self.alpha_command_local = np.maximum(
            self.alpha_force_local,
            self.alpha_pose_local,
        )
        self.alpha_command = float(np.max(self.alpha_command_local))

        if np.max(self.rho_force_local) < self.force_recovery_threshold:
            self.force_low_time += dt
        else:
            self.force_low_time = 0.0

        if not self.enabled:
            self.alpha = 0.0
            self.last_tau = self.tau_hard
            return self.alpha

        target_alpha = self.alpha_command
        if target_alpha <= self.alpha and self.force_low_time < self.force_low_dwell:
            target_alpha = self.alpha
        tau = self.tau_soft if target_alpha > self.alpha else self.tau_hard
        self.alpha += dt * (target_alpha - self.alpha) / tau
        self.alpha = float(np.clip(self.alpha, 0.0, 1.0))
        self.last_tau = float(tau)
        return self.alpha

    def state(self) -> dict:
        return {
            "enabled": bool(self.enabled),
            "alpha": float(self.alpha),
            "alpha_command": float(self.alpha_command),
            "alpha_force_local": self.alpha_force_local.copy(),
            "alpha_pose_local": self.alpha_pose_local.copy(),
            "alpha_command_local": self.alpha_command_local.copy(),
            "rho_force_raw_local": self.rho_force_raw_local.copy(),
            "rho_force_local": self.rho_force_local.copy(),
            "rho_pose": float(self.rho_pose),
            "force_low_time": float(self.force_low_time),
            "last_tau": float(self.last_tau),
            "force_low_dwell": float(self.force_low_dwell),
        }

    @staticmethod
    def pose_error_world(actual_pose: Sequence[float], desired_pose: Sequence[float]) -> np.ndarray:
        actual_pose = np.asarray(actual_pose, dtype=np.float64).reshape(7)
        desired_pose = np.asarray(desired_pose, dtype=np.float64).reshape(7)
        actual_rot = quat2mat(normalize_quat_wxyz(actual_pose[3:7]))
        desired_rot = quat2mat(normalize_quat_wxyz(desired_pose[3:7]))
        delta_quat = normalize_quat_wxyz(mat2quat(actual_rot @ desired_rot.T))
        if delta_quat[0] < 0.0:
            delta_quat = -delta_quat
        return np.concatenate([
            actual_pose[:3] - desired_pose[:3],
            quat2axisangle(delta_quat),
        ])

    @staticmethod
    def _smoothstep(value: float, start: float, full: float) -> float:
        if value <= start:
            return 0.0
        if value >= full:
            return 1.0
        eta = (value - start) / (full - start)
        return float(eta * eta * (3.0 - 2.0 * eta))

    @classmethod
    def _smoothstep_vector(cls, values: Sequence[float], start: float, full: float) -> np.ndarray:
        return np.asarray(
            [cls._smoothstep(float(value), start, full) for value in values],
            dtype=np.float64,
        )

    @staticmethod
    def _require_positive_6d(value: Sequence[float], name: str) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
        if arr.size == 1:
            arr = np.full(6, float(arr[0]), dtype=np.float64)
        if arr.shape != (6,):
            raise ValueError(f"{name} must be scalar or 6-D")
        if np.any(~np.isfinite(arr)) or np.any(arr <= 0.0):
            raise ValueError(f"{name} must contain finite positive values")
        return arr.copy()

    @staticmethod
    def _require_unit_interval(value: float, name: str) -> float:
        value = float(value)
        if not np.isfinite(value) or value < 0.0 or value > 1.0:
            raise ValueError(f"{name} must be in [0, 1]")
        return value
