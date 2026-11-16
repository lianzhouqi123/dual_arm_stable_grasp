"""G2-G5 A4: local power-dual linear admittance and exact SO(3) execution.

Only the arm's completed contact residual and current local EEF motion enter
this module. No Secondary communication, modal projection or state clipping.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .local_admittance_primitives import compose_local, so3_jacobian_and_rate

CONTROL_VERSION = "A4_LINEAR_POWER_DUAL_G1_LOCAL_EEF_PD_1KHZ_G2G5"
# Shared rounded gains for both arms; the demo keeps the same values in its
# top-level configuration and this module is the actual A4 execution source.
LOCAL_KP = np.full(6, 440.0)
LOCAL_KD = np.full(6, 70.0)
FACTORS = {"B0": (True, True), "B1": (False, False),
           "B2": (True, False), "B3": (False, True)}


def virtual_jacobian(x):
    matrix = np.eye(6)
    matrix[3:, 3:] = so3_jacobian_and_rate(x[3:], np.zeros(3))[0]
    return matrix


class PowerDualAdmittance:
    def __init__(self, parameters):
        self.parameters = parameters
        self.x, self.v, self.acceleration = (np.zeros(6) for _ in range(3))
        self.last_tick, self.last = None, None
        # These fields also support existing plot/checkpoint readers.
        self.gamma, self.state, self.events = 1., "ACTIVE", []
        self.force_feedback_gain_multiplier = 1.

    @property
    def core(self):
        return self

    def rhs(self, state, residual):
        x, v = state[:6], state[6:]
        p = self.parameters
        force = -virtual_jacobian(x).T @ residual
        return np.r_[v, (force-p.D*v-p.k0*x)/p.M]

    def observe(self, tick, residual, enabled=True):
        r = np.asarray(residual, dtype=float)
        if r.shape != (6,) or not np.isfinite(r).all():
            raise RuntimeError("NONFINITE_OBSERVER_RESIDUAL")
        if self.last_tick is not None and tick != self.last_tick+1:
            raise RuntimeError("A4_LOCAL_1KHZ_CADENCE")
        state, h = np.r_[self.x, self.v], self.parameters.dt
        # Completed Observer residual is ZOH; every stage recomputes J_xi.
        k1 = self.rhs(state, r)
        k2 = self.rhs(state+h*k1/2, r)
        k3 = self.rhs(state+h*k2/2, r)
        k4 = self.rhs(state+h*k3, r)
        new = state+h*(k1+2*k2+2*k3+k4)/6
        if not np.isfinite(new).all():
            raise RuntimeError("NONFINITE_A4_STATE")
        self.x, self.v = new[:6].copy(), new[6:].copy()
        self.acceleration = self.rhs(new, r)[6:]
        force = -virtual_jacobian(self.x).T @ r
        p = self.parameters
        self.last_tick = tick
        self.last = dict(tick=tick, residual=r.copy(), force=force,
            x=self.x.copy(), v=self.v.copy(), acceleration=self.acceleration.copy(),
            ODE_residual=p.M*self.acceleration+p.D*self.v+p.k0*self.x-force)
        return self.last


def execute_local(node, nominal_pose, nominal_twist, nominal_acc,
                  actual_pose, actual_twist, *, force_reference=True, feedback=True):
    """Gate F/R in the same local chart, then compose physical acceleration.

    F=OFF masks the executed position/velocity/acceleration jet, retaining the
    shadow admittance. R=OFF zeros both P/D terms. Primary is added by caller.
    """
    relative = (Rotation.from_quat(actual_pose[[4, 5, 6, 3]]) *
                Rotation.from_quat(nominal_pose[[4, 5, 6, 3]]).inv())
    theta = relative.as_rotvec()
    jac = so3_jacobian_and_rate(theta, np.zeros(3))[0]
    actual = np.r_[actual_pose[:3]-nominal_pose[:3], theta]
    actual_v = np.r_[actual_twist[:3]-nominal_twist[:3],
        np.linalg.solve(jac, actual_twist[3:]-relative.apply(nominal_twist[3:]))]
    jet = np.array([node.x, node.v, node.acceleration]) if force_reference else np.zeros((3, 6))
    x, v, a = jet
    p = LOCAL_KP*(x-actual) if feedback else np.zeros(6)
    d = LOCAL_KD*(v-actual_v) if feedback else np.zeros(6)
    reference = compose_local(nominal_pose, nominal_twist, nominal_acc, x, v, a)
    controlled = compose_local(nominal_pose, nominal_twist, nominal_acc, x, v, a+p+d)
    return dict(pose=reference[0], twist=reference[1], acceleration=reference[2],
        control_acceleration=controlled[2], correction=controlled[2]-nominal_acc,
        effective_reference_jet=jet, local_actual=actual, local_actual_velocity=actual_v,
        position_feedback=p, velocity_feedback=d, physical_feedback=controlled[2]-reference[2],
        physical_feedforward=reference[2]-nominal_acc)
