"""Small, dependency-free distributed MPC for the project's 6-D impedance layer.

The optimizer is deliberately self contained: SciPy/CasADi are optional and are
not required by the real-time loop.  A bounded coordinate-search backend gives a
deterministic first implementation and ``solve_callback`` is provided for later
OSQP/CasADi integration.  The prediction model uses world-frame position plus
SO(3) log coordinates, matching ``PiBotEnv`` and ``InternalForceImpedanceController``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Callable, Dict, Optional, Sequence

import numpy as np

from developsuit.utils.transform_utils import (
    axisangle2quat,
    normalize_quat_wxyz,
    quat_inverse,
    quat2axisangle,
    quat2mat,
    quat_multiply,
)


def _vec(value, size, name, positive=False):
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size == 1:
        arr = np.full(size, float(arr[0]))
    if arr.shape != (size,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite scalar or shape ({size},)")
    if positive and np.any(arr <= 0.0):
        raise ValueError(f"{name} must be positive")
    return arr.copy()


def normalize_quat_pose(pose):
    out = np.asarray(pose, dtype=np.float64).reshape(7).copy()
    if not np.all(np.isfinite(out)):
        raise ValueError("pose must be finite")
    out[3:7] = normalize_quat_wxyz(out[3:7])
    return out


@dataclass
class InternalForceMPCConfig:
    """All MPC parameters, in SI units and world-frame 6-D ordering."""

    horizon: int = 5
    dt: float = 0.01
    update_period: int = 10
    mass: Sequence[float] = (1.0, 1.0, 1.0, 0.1, 0.1, 0.1)
    omega_nominal: Sequence[float] = (10.0,) * 6
    zeta_nominal: Sequence[float] = (1.0,) * 6
    omega_min: Sequence[float] = (1.0,) * 6
    omega_max: Sequence[float] = (40.0,) * 6
    zeta_min: Sequence[float] = (0.2,) * 6
    zeta_max: Sequence[float] = (2.5,) * 6
    delta_omega_max: Sequence[float] = (4.0,) * 6
    delta_zeta_max: Sequence[float] = (0.35,) * 6
    xi_max: Sequence[float] = (0.05, 0.05, 0.05, 0.35, 0.35, 0.35)
    dxi_max: Sequence[float] = (2.0, 2.0, 2.0, 4.0, 4.0, 4.0)
    relative_stiffness: Optional[Sequence[float]] = None
    relative_damping: Optional[Sequence[float]] = None
    force_scale: Sequence[float] = (100.0, 100.0, 100.0, 20.0, 20.0, 20.0)
    compatibility_scale: Sequence[float] = (0.05, 0.05, 0.05, 0.25, 0.25, 0.25)
    velocity_compatibility_scale: Sequence[float] = (1.0, 1.0, 1.0, 2.0, 2.0, 2.0)
    xi_scale: Sequence[float] = (0.05, 0.05, 0.05, 0.35, 0.35, 0.35)
    q_force: float = 3.0
    q_compatibility: float = 2.0
    q_compatibility_velocity: float = 0.25
    q_xi: float = 0.2
    q_omega: float = 0.02
    q_zeta: float = 0.02
    r_omega: float = 0.2
    r_zeta: float = 0.2
    q_terminal: float = 0.5
    force_limit: Sequence[float] = (1.0,) * 6
    force_soft_penalty: float = 50.0
    search_iterations: int = 2
    search_fraction: float = 0.5
    max_neighbor_age: float = 0.25
    emergency_force_limit: Sequence[float] = (500.0, 500.0, 500.0, 100.0, 100.0, 100.0)

    def __post_init__(self):
        self.horizon = int(self.horizon)
        self.update_period = max(1, int(self.update_period))
        if self.horizon < 1 or self.dt <= 0.0:
            raise ValueError("horizon must be >= 1 and dt must be positive")
        for name in ("mass", "omega_nominal", "zeta_nominal", "omega_min", "omega_max",
                     "zeta_min", "zeta_max", "delta_omega_max", "delta_zeta_max", "xi_max",
                     "dxi_max", "force_scale", "compatibility_scale", "velocity_compatibility_scale",
                     "xi_scale", "force_limit", "emergency_force_limit"):
            setattr(self, name, _vec(getattr(self, name), 6, name, positive=name in {"mass", "force_scale", "compatibility_scale", "velocity_compatibility_scale", "xi_scale", "force_limit"}))
        self.relative_stiffness = None if self.relative_stiffness is None else _vec(self.relative_stiffness, 6, "relative_stiffness")
        self.relative_damping = None if self.relative_damping is None else _vec(self.relative_damping, 6, "relative_damping")
        if self.relative_stiffness is not None and np.any(self.relative_stiffness < 0.0):
            raise ValueError("relative_stiffness must be nonnegative")
        if self.relative_damping is not None and np.any(self.relative_damping < 0.0):
            raise ValueError("relative_damping must be nonnegative")
        if np.any(self.omega_max < self.omega_min) or np.any(self.zeta_max < self.zeta_min):
            raise ValueError("parameter maxima must be >= minima")


@dataclass
class NeighborPlan:
    pose: np.ndarray
    twist: np.ndarray
    timestamp: float
    dt: float
    frame: str = "world"
    valid: bool = True
    status: str = "solved"
    grasp_pose_object: Optional[np.ndarray] = None

    def __post_init__(self):
        self.pose = np.asarray(self.pose, dtype=np.float64).reshape(-1, 7).copy()
        self.twist = np.asarray(self.twist, dtype=np.float64).reshape(-1, 6).copy()
        if self.pose.shape[0] != self.twist.shape[0]:
            raise ValueError("neighbor pose/twist lengths must match")
        if self.grasp_pose_object is not None:
            self.grasp_pose_object = normalize_quat_pose(self.grasp_pose_object)

    @property
    def horizon(self):
        return self.pose.shape[0] - 1


@dataclass
class PredictionResult:
    xi: np.ndarray
    dxi: np.ndarray
    pose: np.ndarray
    twist: np.ndarray
    compatibility_error: np.ndarray
    compatibility_velocity: np.ndarray
    internal_wrench: np.ndarray
    object_pose: np.ndarray = field(default_factory=lambda: np.empty((0, 7)))
    object_twist: np.ndarray = field(default_factory=lambda: np.empty((0, 6)))
    cost_terms: Dict[str, float] = field(default_factory=dict)
    cost: float = np.inf


class InternalForceMPC:
    """One local MPC instance; neighbor data is read once per solve."""

    def __init__(self, config: Optional[InternalForceMPCConfig] = None, solve_callback: Optional[Callable] = None):
        self.config = config or InternalForceMPCConfig()
        c = self.config
        self.mass = c.mass.copy()
        self.omega = c.omega_nominal.copy()
        self.zeta = c.zeta_nominal.copy()
        self.previous_sequence = np.tile(np.concatenate([self.omega, self.zeta]), (c.horizon, 1))
        self.neighbor_plan: Optional[NeighborPlan] = None
        self.grasp_pose_object = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.solve_callback = solve_callback
        self.last_result: Optional[PredictionResult] = None
        self.last_status = "not_solved"
        self.last_solve_time = 0.0
        self.last_update_step = -10**9

    def reset(self):
        c = self.config
        self.omega = c.omega_nominal.copy()
        self.zeta = c.zeta_nominal.copy()
        self.previous_sequence[:] = np.concatenate([self.omega, self.zeta])
        self.neighbor_plan = None
        self.last_result = None
        self.last_status = "reset"

    def set_neighbor_plan(self, plan: Optional[NeighborPlan]):
        self.neighbor_plan = plan

    def set_grasp_pose_object(self, grasp_pose_object: Sequence[float]):
        self.grasp_pose_object = normalize_quat_pose(grasp_pose_object)

    def neighbor_plan_age(self, now: float) -> float:
        return np.inf if self.neighbor_plan is None else max(0.0, float(now) - self.neighbor_plan.timestamp)

    def _neighbor_prediction(self, now):
        c = self.config
        p = self.neighbor_plan
        if p is None or not p.valid or p.frame != "world" or self.neighbor_plan_age(now) > c.max_neighbor_age:
            return None
        idx = np.minimum(np.arange(c.horizon + 1), p.horizon)
        return p.pose[idx], p.twist[idx], p.grasp_pose_object

    @staticmethod
    def pose_to_vec(pose):
        pose = np.asarray(pose, dtype=np.float64).reshape(7)
        return np.concatenate([pose[:3], quat2axisangle(normalize_quat_wxyz(pose[3:7]))])

    @staticmethod
    def integrate_pose(pose, twist, dt):
        pose = np.asarray(pose, dtype=np.float64).reshape(7)
        twist = np.asarray(twist, dtype=np.float64).reshape(6)
        out = pose.copy()
        out[:3] += twist[:3] * dt
        out[3:7] = normalize_quat_wxyz(quat_multiply(axisangle2quat(twist[3:6] * dt), pose[3:7]))
        return out

    @staticmethod
    def apply_delta_pose(pose, delta):
        pose = np.asarray(pose, dtype=np.float64).reshape(7)
        delta = np.asarray(delta, dtype=np.float64).reshape(6)
        out = pose.copy()
        out[:3] += delta[:3]
        out[3:7] = normalize_quat_wxyz(quat_multiply(axisangle2quat(delta[3:6]), pose[3:7]))
        return out

    @staticmethod
    def pose_compose(first, second):
        first = normalize_quat_pose(first)
        second = normalize_quat_pose(second)
        out = first.copy()
        out[:3] = first[:3] + quat2mat(first[3:7]) @ second[:3]
        out[3:7] = normalize_quat_wxyz(quat_multiply(first[3:7], second[3:7]))
        return out

    @staticmethod
    def pose_inverse(pose):
        pose = normalize_quat_pose(pose)
        rot = quat2mat(pose[3:7])
        out = np.zeros(7, dtype=np.float64)
        out[:3] = -(rot.T @ pose[:3])
        out[3:7] = normalize_quat_wxyz(quat_inverse(pose[3:7]))
        return out

    @classmethod
    def relative_pose(cls, reference_pose, target_pose):
        return cls.pose_compose(cls.pose_inverse(reference_pose), target_pose)

    @staticmethod
    def _pose_average(first, second):
        first = normalize_quat_pose(first)
        second = normalize_quat_pose(second)
        out = np.zeros(7, dtype=np.float64)
        out[:3] = 0.5 * (first[:3] + second[:3])
        q = second[3:7].copy()
        if np.dot(first[3:7], q) < 0.0:
            q = -q
        out[3:7] = normalize_quat_wxyz(first[3:7] + q)
        return out

    @staticmethod
    def _object_twist_from_eef(eef_pose, eef_twist, grasp_pose_object):
        object_pose = InternalForceMPC.pose_compose(eef_pose, InternalForceMPC.pose_inverse(grasp_pose_object))
        object_twist = np.asarray(eef_twist, dtype=np.float64).reshape(6).copy()
        r_world = quat2mat(object_pose[3:7]) @ np.asarray(grasp_pose_object, dtype=np.float64).reshape(7)[:3]
        object_twist[:3] -= np.cross(object_twist[3:6], r_world)
        return object_pose, object_twist

    @staticmethod
    def _eef_twist_from_object(object_pose, object_twist, grasp_pose_object):
        object_twist = np.asarray(object_twist, dtype=np.float64).reshape(6)
        out = object_twist.copy()
        r_world = quat2mat(object_pose[3:7]) @ np.asarray(grasp_pose_object, dtype=np.float64).reshape(7)[:3]
        out[:3] += np.cross(object_twist[3:6], r_world)
        return out

    def predict(self, x_ed, dx_ed, xi, dxi, internal_wrench, candidate, neighbor_plan=None, desired_internal_wrench=None):
        c = self.config
        x_ed = np.asarray(x_ed, dtype=np.float64).reshape(c.horizon + 1, 7)
        dx_ed = np.asarray(dx_ed, dtype=np.float64).reshape(c.horizon + 1, 6)
        xi = np.asarray(xi, dtype=np.float64).reshape(6).copy()
        dxi = np.asarray(dxi, dtype=np.float64).reshape(6).copy()
        fi0 = np.asarray(internal_wrench, dtype=np.float64).reshape(6)
        desired = np.zeros(6) if desired_internal_wrench is None else np.asarray(desired_internal_wrench, dtype=np.float64).reshape(6)
        seq = np.asarray(candidate, dtype=np.float64).reshape(c.horizon, 12)
        neighbor = neighbor_plan if neighbor_plan is not None else self._neighbor_prediction(time.time())
        neighbor_available = neighbor is not None
        if neighbor is None:
            npose = ntwist = ngrasp = None
        else:
            if isinstance(neighbor, NeighborPlan):
                npose, ntwist, ngrasp = neighbor.pose, neighbor.twist, neighbor.grasp_pose_object
                ngrasp = self.grasp_pose_object.copy() if ngrasp is None else normalize_quat_pose(ngrasp)
            elif len(neighbor) == 2:
                npose, ntwist = neighbor
                ngrasp = self.grasp_pose_object.copy()
            else:
                npose, ntwist, ngrasp = neighbor
                ngrasp = self.grasp_pose_object.copy() if ngrasp is None else normalize_quat_pose(ngrasp)
            npose = np.asarray(npose, dtype=np.float64).reshape(-1, 7)
            ntwist = np.asarray(ntwist, dtype=np.float64).reshape(-1, 6)
        poses = [self.apply_delta_pose(x_ed[0], xi)]
        twists = [dx_ed[0] + dxi]
        xis, dxis, forces, rels, drel = [xi.copy()], [dxi.copy()], [fi0.copy()], [], []

        def object_consistency(eef_pose, eef_twist, neighbor_idx):
            local_object, local_object_twist = self._object_twist_from_eef(
                eef_pose, eef_twist, self.grasp_pose_object
            )
            if not neighbor_available:
                return local_object, local_object_twist, eef_pose, eef_twist
            idx = min(neighbor_idx, npose.shape[0] - 1)
            neighbor_object, neighbor_object_twist = self._object_twist_from_eef(
                npose[idx], ntwist[idx], ngrasp
            )
            object_pose = self._pose_average(local_object, neighbor_object)
            object_twist = 0.5 * (local_object_twist + neighbor_object_twist)
            consistent_eef = self.pose_compose(object_pose, self.grasp_pose_object)
            consistent_twist = self._eef_twist_from_object(
                object_pose, object_twist, self.grasp_pose_object
            )
            return object_pose, object_twist, consistent_eef, consistent_twist

        object_poses, object_twists = [], []
        object_pose, object_twist, consistent_pose, consistent_twist = object_consistency(poses[0], twists[0], 0)
        object_poses.append(object_pose)
        object_twists.append(object_twist)
        current_rel = self.pose_to_vec(poses[0]) - self.pose_to_vec(consistent_pose)
        current_drel = twists[0] - consistent_twist
        krel = c.relative_stiffness if c.relative_stiffness is not None else np.zeros(6)
        drel_gain = c.relative_damping if c.relative_damping is not None else np.zeros(6)
        for step in range(c.horizon):
            omega, zeta = seq[step, :6], seq[step, 6:]
            stiffness = self.mass * omega * omega
            damping = 2.0 * self.mass * zeta * omega
            object_pose, object_twist, consistent_pose, consistent_twist = object_consistency(poses[-1], twists[-1], step)
            rel = self.pose_to_vec(poses[-1]) - self.pose_to_vec(consistent_pose)
            rel_vel = twists[-1] - consistent_twist
            force = fi0 + krel * (rel - current_rel) + drel_gain * (rel_vel - current_drel)
            accel = (force - desired - damping * dxi - stiffness * xi) / self.mass
            dxi = np.clip(dxi + accel * c.dt, -c.dxi_max, c.dxi_max)
            xi = np.clip(xi + dxi * c.dt, -c.xi_max, c.xi_max)
            pose = self.apply_delta_pose(x_ed[step + 1], xi)
            poses.append(pose)
            next_twist = dx_ed[step + 1] + dxi
            twists.append(next_twist)
            next_object_pose, next_object_twist, _, _ = object_consistency(pose, next_twist, step + 1)
            object_poses.append(next_object_pose)
            object_twists.append(next_object_twist)
            xis.append(xi.copy()); dxis.append(dxi.copy()); forces.append(force.copy()); rels.append(rel.copy()); drel.append(rel_vel.copy())
        compatibility = np.zeros((c.horizon + 1, 6), dtype=np.float64)
        compatibility_velocity = np.zeros((c.horizon + 1, 6), dtype=np.float64)
        if rels:
            compatibility[1:] = np.asarray(rels)
            compatibility_velocity[1:] = np.asarray(drel)
        return PredictionResult(
            np.asarray(xis), np.asarray(dxis), np.asarray(poses), np.asarray(twists),
            compatibility, compatibility_velocity, np.asarray(forces),
            np.asarray(object_poses), np.asarray(object_twists),
        )

    def _cost(self, result, sequence, neighbor_available=True):
        c = self.config
        force_n = result.internal_wrench / c.force_scale
        rel_n = result.compatibility_error / c.compatibility_scale
        drel_n = result.compatibility_velocity / c.velocity_compatibility_scale
        xi_n = result.xi / c.xi_scale
        force_violation = np.maximum(np.abs(force_n) - c.force_limit, 0.0)
        terms = {
            "force": float(c.q_force * np.sum(force_n[1:] ** 2)),
            "compatibility": float(c.q_compatibility * np.sum(rel_n ** 2) if neighbor_available else 0.0),
            "compatibility_velocity": float(c.q_compatibility_velocity * np.sum(drel_n ** 2) if neighbor_available else 0.0),
            "xi": float(c.q_xi * np.sum(xi_n ** 2)),
            "nominal": float(c.q_omega * np.sum((sequence[:, :6] - c.omega_nominal) ** 2) + c.q_zeta * np.sum((sequence[:, 6:] - c.zeta_nominal) ** 2)),
            "rate": float(c.r_omega * np.sum(np.diff(np.vstack([np.concatenate([self.omega, self.zeta])[None, :], sequence]), axis=0)[:, :6] ** 2) + c.r_zeta * np.sum(np.diff(np.vstack([np.concatenate([self.omega, self.zeta])[None, :], sequence]), axis=0)[:, 6:] ** 2)),
            "force_slack": float(c.force_soft_penalty * np.sum(force_violation ** 2)),
        }
        result.cost_terms = terms
        result.cost = float(sum(terms.values()))
        return result.cost

    def _clip_sequence(self, sequence):
        c = self.config
        out = np.asarray(sequence, dtype=np.float64).reshape(c.horizon, 12).copy()
        out[:, :6] = np.clip(out[:, :6], c.omega_min, c.omega_max)
        out[:, 6:] = np.clip(out[:, 6:], c.zeta_min, c.zeta_max)
        previous = np.concatenate([self.omega, self.zeta])
        for k in range(c.horizon):
            out[k, :6] = np.clip(out[k, :6], previous[:6] - c.delta_omega_max, previous[:6] + c.delta_omega_max)
            out[k, 6:] = np.clip(out[k, 6:], previous[6:] - c.delta_zeta_max, previous[6:] + c.delta_zeta_max)
            previous = out[k]
        return out

    def solve(self, x_ed, dx_ed, xi, dxi, internal_wrench, timestamp=None, desired_internal_wrench=None, force=False):
        now = time.time() if timestamp is None else float(timestamp)
        start = time.perf_counter()
        c = self.config
        x_ed = np.asarray(x_ed, dtype=np.float64).reshape(-1, 7)
        dx_ed = np.asarray(dx_ed, dtype=np.float64).reshape(-1, 6)
        if x_ed.shape[0] < c.horizon + 1 or dx_ed.shape[0] < c.horizon + 1:
            raise ValueError("nominal pose/twist horizon must be N+1")
        if not force and self.last_result is not None and self.last_update_step >= 0:
            pass
        sequence = self._clip_sequence(np.roll(self.previous_sequence, -1, axis=0))
        sequence[-1] = sequence[-2] if c.horizon > 1 else sequence[-1]
        neighbor = self._neighbor_prediction(now)
        candidate_result = self.predict(x_ed[:c.horizon + 1], dx_ed[:c.horizon + 1], xi, dxi, internal_wrench, sequence, neighbor, desired_internal_wrench)
        best_cost = self._cost(candidate_result, sequence, neighbor is not None)
        if self.solve_callback is not None:
            sequence, candidate_result = self.solve_callback(self, sequence, candidate_result)
            sequence = self._clip_sequence(sequence)
            best_cost = self._cost(candidate_result, sequence, neighbor is not None)
        else:
            # Deterministic bounded coordinate search; no optimizer dependency is required.
            for _ in range(max(0, c.search_iterations)):
                improved = False
                for column in range(12):
                    step_size = float((c.delta_omega_max if column < 6 else c.delta_zeta_max)[column % 6]) * c.search_fraction
                    for direction in (-1.0, 1.0):
                        trial = sequence.copy(); trial[:, column] += direction * step_size
                        trial = self._clip_sequence(trial)
                        result = self.predict(x_ed[:c.horizon + 1], dx_ed[:c.horizon + 1], xi, dxi, internal_wrench, trial, neighbor, desired_internal_wrench)
                        cost = self._cost(result, trial, neighbor is not None)
                        if cost + 1e-12 < best_cost:
                            sequence, candidate_result, best_cost = trial, result, cost
                            improved = True
                if not improved:
                    break
        if not np.all(np.isfinite(sequence)) or not np.all(np.isfinite(candidate_result.pose)):
            self.last_status = "invalid"
            self.last_solve_time = time.perf_counter() - start
            return self.fallback_result(x_ed, dx_ed, xi, dxi, internal_wrench, desired_internal_wrench)
        self.previous_sequence = sequence.copy()
        self.omega = sequence[0, :6].copy(); self.zeta = sequence[0, 6:].copy()
        self.last_result = candidate_result
        self.last_status = "solved" if neighbor is not None else "solved_local_only"
        self.last_solve_time = time.perf_counter() - start
        return candidate_result

    def fallback_result(self, x_ed, dx_ed, xi, dxi, internal_wrench, desired_internal_wrench=None):
        c = self.config
        seq = np.tile(np.concatenate([self.omega, self.zeta]), (c.horizon, 1))
        return self.predict(np.asarray(x_ed)[:c.horizon + 1], np.asarray(dx_ed)[:c.horizon + 1], xi, dxi, internal_wrench, seq, None, desired_internal_wrench)

    def plan(self, result, timestamp=None):
        return NeighborPlan(
            result.pose, result.twist,
            time.time() if timestamp is None else float(timestamp), self.config.dt,
            status=self.last_status, grasp_pose_object=self.grasp_pose_object,
        )

    def state(self):
        return {"omega": self.omega.copy(), "zeta": self.zeta.copy(), "stiffness": self.mass * self.omega ** 2, "damping": 2.0 * self.mass * self.zeta * self.omega, "status": self.last_status, "solve_time": float(self.last_solve_time), "neighbor_age": self.neighbor_plan_age(time.time())}
