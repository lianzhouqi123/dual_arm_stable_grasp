"""Eq. (7)-(11). This is a correction to a separately planned motion.

The source (8) and (10) disagree in sign. We implement the printed (9),
consistent with (7), (10), (11), and object-on-robot h. f^{-1} of a displacement
is given a LOCAL differential-IK interpretation, explicitly an adaptation.
No empirical K is accepted as a qualified weld material law.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from ..spatial import AdaptationBlocked, finite, inverse_velocity


@dataclass(frozen=True)
class LiuConfig:
    k: float = .5
    beta: float = .2
    update_s: float = .04  # source experimental 25 Hz; physics remains 1 kHz
    communication_s: float = .01
    min_singular: float = 1e-5


@dataclass(frozen=True)
class StiffnessEvidence:
    diagonal: np.ndarray
    provenance: str
    qualified_for_frozen_weld: bool = False

    def validate(self, plant=False):
        k = finite(self.diagonal, (6,))
        if np.any(k <= 0) or not self.provenance:
            raise ValueError('K needs six positive physical stiffnesses and provenance')
        if plant and not self.qualified_for_frozen_weld:
            raise AdaptationBlocked('Liu: no qualified finite object/environment K for frozen weld')
        return k


def equation7(displacements, desired_h, stiffness):
    e = finite(displacements)
    h = finite(desired_h, e.shape)
    k = finite(stiffness, (6,))
    return h+k*(e.sum(axis=0)-len(e)*e)


def joint_error_from_wrench(h_object_on_robot, desired_h, jacobian, stiffness, min_singular=1e-5):
    """f^{-1}(K^{-1}(h_ref-h)); Eq.(10) identifies this as q-q_d."""
    delta = (finite(desired_h, (6,))-finite(h_object_on_robot, (6,)))/finite(stiffness, (6,))
    return inverse_velocity(jacobian, delta, min_singular)


def equation9(local_joint_error, neighbor_joint_errors, config=LiuConfig()):
    local = finite(local_joint_error, (6,))
    peers = finite(neighbor_joint_errors)
    if peers.ndim != 2 or peers.shape[1] != 6 or len(peers) == 0:
        raise ValueError('Assumption 3: at least one received six-dimensional neighbor')
    return -config.k*(len(peers)*local-config.beta*peers.sum(axis=0))


def stability_margins(n, delay_bound, k, beta, gamma1, gamma2, gamma3):
    """Printed Eq.(28), a sufficient criterion, not a servo stability proof."""
    t = float(delay_bound)
    if t <= 0:
        raise ValueError('use a positive delay bound for Eq.(28)')
    return np.array([2*gamma1*k-2*gamma3*t*n**3*k*k-
                     (gamma2+gamma3/(2*t)+gamma1*beta*k)*n,
                     gamma3/(2*t)-gamma1*beta*k-2*gamma3*t*n*n*beta*beta*k*k,
                     gamma2-gamma3/(2*t)])


class LiuCorrection:
    """One local node. Neighbor packets contain error, stamp; no remote truth."""
    def __init__(self, stiffness: StiffnessEvidence, config=LiuConfig(), *, plant=False):
        self.stiffness = stiffness.validate(plant)
        self.config = config
        self.command = np.zeros(6)
        self.last_update = None
        self.local_error = np.zeros(6)

    def measure(self, h, href, jacobian):
        self.local_error = joint_error_from_wrench(h, href, jacobian, self.stiffness,
                                                  self.config.min_singular)
        return self.local_error.copy()

    def update(self, time, packets):
        if self.last_update is not None and time-self.last_update < self.config.update_s-1e-10:
            return self.command.copy()
        if any(stamp > time+1e-12 or time-stamp > .051 for stamp, _ in packets):
            raise AdaptationBlocked('Liu future/stale communication packet')
        self.command = equation9(self.local_error, [p for _, p in packets], self.config)
        self.last_update = float(time)
        return self.command.copy()


class VelocityServo:
    """1 kHz nominal arm computed-torque VELOCITY servo; no payload controller.

    tau_raw = h_arm + M_arm * gain * (qdot_plan + u - qdot).
    Contact loads and passive-base dynamics are NOT perfectly rejected. Hard
    raw torque gates precede actuation; clipping is never used to hide failure.
    """
    def __init__(self, gain=40., torque_limit=80.):
        self.gain, self.torque_limit = gain, torque_limit

    def output(self, nominal_velocity, correction, measured_velocity, mass, bias):
        desired = finite(nominal_velocity, (6,))+finite(correction, (6,))
        tau = finite(bias, (6,))+finite(mass, (6, 6)) @ (
            self.gain*(desired-finite(measured_velocity, (6,))))
        finite(tau, (6,))
        if np.max(abs(tau)) >= self.torque_limit:
            raise AdaptationBlocked('joint torque bound reached')
        return tau


class NominalMotionPlan:
    """Precomputed joint motion, independent of force correction and truth."""
    def __init__(self, times, q, qdot, desired_h):
        self.times = finite(times)
        self.q, self.qdot = finite(q), finite(qdot)
        self.desired_h = finite(desired_h)
        n = len(self.times)
        if self.q.shape != (n, 2, 6) or self.qdot.shape != self.q.shape or self.desired_h.shape != self.q.shape:
            raise ValueError('plan must contain nominal two-arm joint and wrench histories')
        if n < 2 or np.any(np.diff(self.times) <= 0):
            raise ValueError('strictly increasing plan times required')

    def at(self, time):
        if time < self.times[0]-1e-10 or time > self.times[-1]+1e-10:
            raise ValueError('time outside nominal plan')
        # The nominal plan may be known in advance; measured state may not.
        idx = max(0, np.searchsorted(self.times, time+1e-10, side='right')-1)
        return self.q[idx].copy(), self.qdot[idx].copy(), self.desired_h[idx].copy()
