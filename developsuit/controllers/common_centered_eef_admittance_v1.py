"""Experimental common-centered 6D EEF reference admittance.

This module owns only wrench decomposition, same-time low-rate coordination,
admittance state, and SE(3) reference composition. It never computes a
direct internal wrench command or changes the frozen common wrench law.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import null_space
from scipy.spatial.transform import Rotation


SQRT2 = float(np.sqrt(2.0))
H_C = np.c_[np.eye(6), np.eye(6)] / SQRT2


def _skew(value: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(value, dtype=float)
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def _rotate_spatial(value: np.ndarray, rotation: np.ndarray, *, inverse: bool = False) -> np.ndarray:
    operator = rotation.T if inverse else rotation
    return np.r_[operator @ value[:3], operator @ value[3:]]


def _wxyz(rotation: Rotation) -> np.ndarray:
    quaternion = rotation.as_quat()
    return np.r_[quaternion[3], quaternion[:3]]


def _rotation(quaternion_wxyz: np.ndarray) -> Rotation:
    q = np.asarray(quaternion_wxyz, dtype=float)
    return Rotation.from_quat(np.r_[q[1:], q[0]])


def _so3_left_jacobian(theta: np.ndarray) -> np.ndarray:
    angle = np.linalg.norm(theta)
    cross = _skew(theta)
    if angle < 1e-5:
        return np.eye(3) + .5 * cross + cross @ cross / 6.
    return (np.eye(3) + (1 - np.cos(angle)) / angle**2 * cross
            + (angle - np.sin(angle)) / angle**3 * (cross @ cross))


@dataclass(frozen=True)
class CommonCenteredBasis:
    grasp: np.ndarray
    common: np.ndarray
    internal: np.ndarray
    relative_motion: np.ndarray
    wrench_transform: np.ndarray
    wrench_transform_inverse: np.ndarray
    condition_wrench: float
    condition_motion: float

    @classmethod
    def from_grasp_points(cls, contact_points_body: np.ndarray,
                          com_body: np.ndarray) -> "CommonCenteredBasis":
        points = np.asarray(contact_points_body, dtype=float)
        com = np.asarray(com_body, dtype=float)
        if points.shape != (2, 3) or com.shape != (3,):
            raise ValueError("expected two body-frame grasp points and one COM")
        blocks = []
        for point in points:
            block = np.eye(6)
            block[3:, :3] = _skew(point - com)
            blocks.append(block)
        grasp = np.hstack(blocks)
        raw = np.vstack([np.eye(6), -np.linalg.solve(blocks[1], blocks[0])])
        factor = np.linalg.cholesky(raw.T @ raw)
        internal = np.linalg.solve(factor, raw.T).T
        common = H_C.T.copy()
        wrench_transform = np.c_[common, internal]
        condition_wrench = float(np.linalg.cond(wrench_transform))
        if np.linalg.matrix_rank(wrench_transform) != 12 or condition_wrench > 1e8:
            raise RuntimeError("[C N_I] is rank deficient or ill-conditioned")
        null = null_space(H_C)
        dual = internal.T @ null
        condition_motion = float(np.linalg.cond(dual))
        if np.linalg.matrix_rank(dual) != 6 or condition_motion > 1e8:
            raise RuntimeError("N_I.T @ ker(H_C) is rank deficient or ill-conditioned")
        relative_motion = np.linalg.solve(dual.T, null.T).T
        inverse = np.linalg.inv(wrench_transform)
        if (np.max(np.abs(grasp @ internal)) > 1e-10
                or np.max(np.abs(H_C @ relative_motion)) > 1e-12
                or np.max(np.abs(internal.T @ relative_motion - np.eye(6))) > 1e-12):
            raise RuntimeError("common/internal algebraic closure failed")
        return cls(grasp, common, internal, relative_motion, wrench_transform,
                   inverse, condition_wrench, condition_motion)

    def coordinates(self, contact_wrench_body: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pair = np.asarray(contact_wrench_body, dtype=float).reshape(12)
        coordinate = self.wrench_transform_inverse @ pair
        if not np.allclose(self.wrench_transform @ coordinate, pair, atol=1e-10, rtol=1e-10):
            raise RuntimeError("wrench coordinate reconstruction failed")
        return coordinate[:6], coordinate[6:]

    def measured_error(self, measured_world: np.ndarray, desired_static_world: np.ndarray,
                       rotation_world_body: np.ndarray) -> dict[str, np.ndarray]:
        measured = np.asarray([_rotate_spatial(w, rotation_world_body, inverse=True)
                               for w in np.asarray(measured_world)])
        desired = np.asarray([_rotate_spatial(w, rotation_world_body, inverse=True)
                              for w in np.asarray(desired_static_world)])
        common, internal = self.coordinates(measured)
        _, desired_lambda = self.coordinates(desired)
        preload = (self.internal @ desired_lambda).reshape(2, 6)
        if np.linalg.norm(self.grasp @ preload.reshape(12)) > 1e-10:
            raise RuntimeError("desired preload has common wrench")
        return {"common_measured": common, "lambda_measured": internal,
                "lambda_desired": desired_lambda, "desired_preload_body": preload,
                "e_internal": internal - desired_lambda,
                "contact_body": measured}


@dataclass(frozen=True)
class SameTimeWrenchPacket:
    sender: int
    tick: int
    timestamp: float
    contact_world: np.ndarray

    def __post_init__(self) -> None:
        if self.sender not in (0, 1) or self.tick < 0:
            raise ValueError("invalid sender/tick")
        contact = np.asarray(self.contact_world, dtype=float)
        if contact.shape != (6,) or not np.all(np.isfinite(contact)):
            raise ValueError("contact wrench must be finite (6,)")
        object.__setattr__(self, "contact_world", contact.copy())


def same_time_pair(first: SameTimeWrenchPacket,
                   second: SameTimeWrenchPacket) -> np.ndarray:
    packets = sorted((first, second), key=lambda item: item.sender)
    if (packets[0].sender != 0 or packets[1].sender != 1
            or packets[0].tick != packets[1].tick
            or abs(packets[0].timestamp - packets[1].timestamp) > 1e-12):
        raise RuntimeError("bilateral force packets are not from the same time")
    return np.vstack((packets[0].contact_world, packets[1].contact_world))


class CommonCenteredAdmittance:
    """3 Hz force coordination, held 1 kHz integration, no output clipping."""

    def __init__(self, error_scale: np.ndarray, displacement_allow: np.ndarray,
                 dt: float = .001, communication_ticks: int = 10):
        self.scale = np.asarray(error_scale, dtype=float).reshape(6).copy()
        self.allow = np.asarray(displacement_allow, dtype=float).reshape(6).copy()
        if np.any(self.scale <= 0) or np.any(self.allow <= 0):
            raise ValueError("calibration scale and displacement bound must be positive")
        self.dt = float(dt)
        self.communication_ticks = int(communication_ticks)
        self.cutoff_hz = 3.
        self.natural_hz = 2.5
        self.zeta = 1.
        omega = 2 * np.pi * self.natural_hz
        self.stiffness = self.scale / self.allow
        self.mass = self.stiffness / omega**2
        self.damping = 2 * self.zeta * self.stiffness / omega
        self.alpha = 1 - np.exp(-2 * np.pi * self.cutoff_hz * self.dt * self.communication_ticks)
        self.error_low = np.zeros(6)
        self.xi = np.zeros(6)
        self.nu = np.zeros(6)
        self.acceleration = np.zeros(6)
        self.last_packet_tick = -self.communication_ticks
        self.last_integrated_tick = -1

    def receive(self, tick: int, error: np.ndarray) -> None:
        if tick != self.last_packet_tick + self.communication_ticks:
            raise RuntimeError("force coordination must update at exactly 100 Hz")
        if not np.all(np.isfinite(error)):
            raise ValueError("nonfinite internal error")
        self.error_low += self.alpha * (np.asarray(error) - self.error_low)
        self.last_packet_tick = tick

    def step(self, tick: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if tick != self.last_integrated_tick + 1:
            raise RuntimeError("admittance must integrate at exactly 1 kHz")
        self.acceleration = (-self.error_low - self.damping * self.nu
                             - self.stiffness * self.xi) / self.mass
        self.nu += self.dt * self.acceleration
        self.xi += self.dt * self.nu
        self.last_integrated_tick = tick
        if not np.all(np.isfinite(np.r_[self.xi, self.nu, self.acceleration])):
            raise RuntimeError("nonfinite admittance state")
        return self.xi.copy(), self.nu.copy(), self.acceleration.copy()


def compose_eef_references(nominal_pose: np.ndarray, nominal_twist: np.ndarray,
                           nominal_acceleration: np.ndarray, object_rotation_world: np.ndarray,
                           object_twist_world: np.ndarray, object_acceleration_world: np.ndarray,
                           relative_motion: np.ndarray, xi: np.ndarray, nu: np.ndarray,
                           acceleration: np.ndarray) -> dict[str, np.ndarray]:
    """Compose body relative offsets with rigid EEF references through SO(3)."""
    poses = np.asarray(nominal_pose, dtype=float).reshape(2, 7).copy()
    twists = np.asarray(nominal_twist, dtype=float).reshape(2, 6).copy()
    accelerations = np.asarray(nominal_acceleration, dtype=float).reshape(2, 6).copy()
    rotation = np.asarray(object_rotation_world, dtype=float).reshape(3, 3)
    omega = np.asarray(object_twist_world, dtype=float).reshape(6)[3:]
    alpha = np.asarray(object_acceleration_world, dtype=float).reshape(6)[3:]
    offset = (relative_motion @ np.asarray(xi, dtype=float)).reshape(2, 6)
    offset_rate = (relative_motion @ np.asarray(nu, dtype=float)).reshape(2, 6)
    offset_accel = (relative_motion @ np.asarray(acceleration, dtype=float)).reshape(2, 6)
    if np.max(np.abs(H_C @ offset.reshape(12))) > 1e-12:
        raise RuntimeError("compliant reference changes common pose coordinate")
    for arm in range(2):
        body_p, body_theta = offset[arm, :3], offset[arm, 3:]
        body_v, body_theta_dot = offset_rate[arm, :3], offset_rate[arm, 3:]
        body_a, body_theta_ddot = offset_accel[arm, :3], offset_accel[arm, 3:]
        world_p = rotation @ body_p
        world_v = rotation @ body_v
        world_a = rotation @ body_a
        poses[arm, :3] += world_p
        poses[arm, 3:] = _wxyz(Rotation.from_rotvec(rotation @ body_theta)
                                  * _rotation(poses[arm, 3:]))
        twists[arm, :3] += world_v + np.cross(omega, world_p)
        accelerations[arm, :3] += (world_a + 2 * np.cross(omega, world_v)
                                   + np.cross(alpha, world_p)
                                   + np.cross(omega, np.cross(omega, world_p)))
        jacobian = _so3_left_jacobian(body_theta)
        if np.any(body_theta_dot):
            step = 1e-6 / max(np.linalg.norm(body_theta_dot), 1.)
            jacobian_dot = (_so3_left_jacobian(body_theta + step * body_theta_dot)
                            - _so3_left_jacobian(body_theta - step * body_theta_dot)) / (2 * step)
        else:
            jacobian_dot = np.zeros((3, 3))
        angular_rate = rotation @ (jacobian @ body_theta_dot)
        twists[arm, 3:] += angular_rate
        accelerations[arm, 3:] += (rotation @ (jacobian @ body_theta_ddot
                                               + jacobian_dot @ body_theta_dot)
                                    + np.cross(omega, angular_rate))
    return {"pose": poses, "twist": twists, "acceleration": accelerations,
            "offset_body": offset, "offset_rate_body": offset_rate,
            "offset_acceleration_body": offset_accel,
            "common_offset": H_C @ offset.reshape(12)}


def execute_incremental_arm_reference(
        nominal_pose: np.ndarray, nominal_twist: np.ndarray,
        nominal_acceleration: np.ndarray, compliant_pose: np.ndarray,
        compliant_twist: np.ndarray, compliant_acceleration: np.ndarray,
        frozen_eef_acceleration: np.ndarray, arm_mass_qq: np.ndarray,
        arm_jacobian: np.ndarray, arm_frame_bias_acceleration: np.ndarray,
        *, natural_hz: float = 2.5, jacobian_damping: float = .03) -> dict[str, np.ndarray]:
    """Feed the full incremental EEF reference to the unchanged inertia solve.

    The frozen common law supplies its own EEF acceleration. This routine adds
    only the difference between the compliant and rigid EEF references. It
    therefore vanishes exactly when the compliant branch is disabled and does
    not create an N_I wrench, force PI, or high-rate force feedback.
    """
    p_nom = np.asarray(nominal_pose, dtype=float).reshape(7)
    p_comp = np.asarray(compliant_pose, dtype=float).reshape(7)
    delta_pose = np.r_[p_comp[:3] - p_nom[:3],
                       (_rotation(p_comp[3:]) * _rotation(p_nom[3:]).inv()).as_rotvec()]
    delta_velocity = np.asarray(compliant_twist, dtype=float).reshape(6) - np.asarray(
        nominal_twist, dtype=float).reshape(6)
    delta_acceleration = np.asarray(compliant_acceleration, dtype=float).reshape(6) - np.asarray(
        nominal_acceleration, dtype=float).reshape(6)
    omega = 2 * np.pi * float(natural_hz)
    correction = delta_acceleration + 2 * omega * delta_velocity + omega**2 * delta_pose
    target = np.asarray(frozen_eef_acceleration, dtype=float).reshape(6) + correction
    jacobian = np.asarray(arm_jacobian, dtype=float).reshape(6, 6)
    bias = np.asarray(arm_frame_bias_acceleration, dtype=float).reshape(6)
    qdd = jacobian.T @ np.linalg.solve(
        jacobian @ jacobian.T + jacobian_damping**2 * np.eye(6), target - bias)
    torque = np.asarray(arm_mass_qq, dtype=float).reshape(6, 6) @ qdd
    if not np.all(np.isfinite(np.r_[correction, qdd, torque])):
        raise RuntimeError("nonfinite compliant arm reference execution")
    return {"delta_pose": delta_pose, "delta_velocity": delta_velocity,
            "delta_acceleration": delta_acceleration, "reference_acceleration_correction": correction,
            "a_eef_self": target, "qdd_star": qdd, "tau_self": torque,
            "task_accel_reconstruction_residual": jacobian @ qdd + bias - target}
