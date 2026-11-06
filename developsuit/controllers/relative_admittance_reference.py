"""REF1: force-driven six-dimensional reference and actual relative feedback.

The two arms exchange their own reference jets and measured departures at
100 Hz. Between packets, execution uses only causal predictions of those
packets. Primary retains responsibility for Common acceleration; REF1 adds
only the projected Relative acceleration to the original inertia solve.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from developsuit.controllers.local_admittance_primitives import compose_local

SQRT2 = np.sqrt(2.)


@dataclass(frozen=True)
class RelativeReferenceSettings:
    natural_hz: float = 2.5
    position_gain_multiplier: float = 1.
    velocity_gain_multiplier: float = 1.
    dt: float = .001
    communication_ticks: int = 10

    def __post_init__(self):
        values = (self.natural_hz, self.position_gain_multiplier,
                  self.velocity_gain_multiplier, self.dt)
        if not all(np.isfinite(v) and v > 0 for v in values):
            raise ValueError('REF1 frequencies, gains and dt must be finite and positive')
        if self.dt != .001 or self.communication_ticks != 10:
            raise ValueError('REF1 requires 1 kHz execution and 100 Hz packets')


def skew(vector):
    x, y, z = np.asarray(vector)
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def jacobian_jet(theta, velocity, acceleration):
    """SO(3) left Jacobian and its two analytic time derivatives.

    The validated ten-term power series avoids small-angle cancellation for
    the milliradian virtual rotations used by the admittance.
    """
    K, Kd, Kdd = map(skew, (theta, velocity, acceleration))
    P = np.eye(3)
    Pd = np.zeros((3, 3))
    Pdd = Pd.copy()
    J, Jd, Jdd = P.copy(), Pd.copy(), Pd.copy()
    for n in range(1, 11):
        P, Pd, Pdd = P@K, Pd@K+P@Kd, Pdd@K+2*Pd@Kd+P@Kdd
        denominator = math.factorial(n+1)
        J += P/denominator
        Jd += Pd/denominator
        Jdd += Pdd/denominator
    return J, Jd, Jdd


def motion_jets(rotation, omega, alpha, radius_body):
    """Moving EEF-to-nominal-COM adjoint and inverse, with derivatives."""
    O, A = skew(omega), skew(alpha)
    Rt = rotation.T
    Rtd, Rtdd = -Rt@O, Rt@(O@O-A)
    L, Li = np.eye(6), np.eye(6)
    L[:3, 3:], Li[:3, 3:] = skew(radius_body), -skew(radius_body)

    def diag(matrix):
        result = np.zeros((6, 6))
        result[:3, :3] = result[3:, 3:] = matrix
        return result

    transform = (L@diag(Rt), L@diag(Rtd), L@diag(Rtdd))
    Rdot, Rdd = O@rotation, (A+O@O)@rotation
    inverse = (diag(rotation)@Li, diag(Rdot)@Li, diag(Rdd)@Li)
    return transform, inverse


def to_common(x, v, a, transform):
    J, Jd, Jdd = jacobian_jet(x[3:], v[3:], a[3:])
    rho = np.linalg.solve(J, x[:3])
    rhod = np.linalg.solve(J, v[:3]-Jd@rho)
    rhodd = np.linalg.solve(J, a[:3]-2*Jd@rhod-Jdd@rho)
    u, ud, udd = np.r_[rho, x[3:]], np.r_[rhod, v[3:]], np.r_[rhodd, a[3:]]
    T, Td, Tdd = transform
    return T@u, T@ud+Td@u, T@udd+2*Td@ud+Tdd@u


def from_common(z, zd, zdd, inverse):
    T, Td, Tdd = inverse
    u, ud, udd = T@z, T@zd+Td@z, T@zdd+2*Td@zd+Tdd@z
    J, Jd, Jdd = jacobian_jet(u[3:], ud[3:], udd[3:])
    return (np.r_[J@u[:3], u[3:]],
            np.r_[Jd@u[:3]+J@ud[:3], ud[3:]],
            np.r_[Jdd@u[:3]+2*Jd@ud[:3]+J@udd[:3], udd[3:]])


def actual_departure(pose, twist, nominal_pose, nominal_twist, transform):
    """Measured spatial log/velocity transported to the nominal payload COM."""
    Q = (Rotation.from_quat(pose[[4, 5, 6, 3]])
         * Rotation.from_quat(nominal_pose[[4, 5, 6, 3]]).inv())
    theta = Q.as_rotvec()
    theta_dot = np.linalg.solve(
        jacobian_jet(theta, np.zeros(3), np.zeros(3))[0],
        twist[3:]-Q.apply(nominal_twist[3:]))
    x = np.r_[pose[:3]-nominal_pose[:3], theta]
    xd = np.r_[twist[:3]-nominal_twist[:3], theta_dot]
    z, zd, _ = to_common(x, xd, np.zeros(6), transform)
    return np.asarray([z, zd])


class RelativeAdmittanceReference:
    def __init__(self, grasps, com, settings=RelativeReferenceSettings()):
        self.grasps = np.asarray(grasps).copy()
        self.com = np.asarray(com).copy()
        self.settings = settings
        self.omega = 2*np.pi*settings.natural_hz
        self.epoch = self.ref = self.actual = self.packet = None

    def receive(self, tick, nominal_poses, nominal_twists, nodes, poses, twists,
                rotation, omega, alpha):
        period = self.settings.communication_ticks
        if tick % period or (self.epoch is not None and tick-self.epoch != period):
            raise RuntimeError('REF1 exchange requires consecutive 100 Hz epochs')
        refs, actual = [], []
        for arm in range(2):
            transform, _ = motion_jets(rotation, omega, alpha,
                                       self.grasps[arm, :3]-self.com)
            node = nodes[arm]
            refs.append(to_common(node.x, node.v, node.acceleration, transform))
            actual.append(actual_departure(poses[arm], twists[arm], nominal_poses[arm],
                                           nominal_twists[arm], transform))
        self.packet = dict(tick=tick, ref=np.asarray(refs), actual=np.asarray(actual))
        self.ref = (self.packet['ref'][0]-self.packet['ref'][1])/SQRT2
        self.actual = (self.packet['actual'][0]-self.packet['actual'][1])/SQRT2
        self.epoch = tick

    def sample(self, tick, nominal_poses, nominal_twists, nominal_acc,
               rotation, omega, alpha):
        if self.epoch is None or not 0 <= tick-self.epoch < self.settings.communication_ticks:
            raise RuntimeError('REF1 packet missing, future or stale')
        age = (tick-self.epoch)*self.settings.dt
        z, v, a = self.ref
        ref = np.asarray([z+age*v+.5*age**2*a, v+age*a, a])
        actual = np.asarray([self.actual[0]+age*self.actual[1], self.actual[1]])
        error = ref[:2]-actual
        velocity_feedback = self.settings.velocity_gain_multiplier*(2*self.omega)*error[1]
        position_feedback = self.settings.position_gain_multiplier*(self.omega**2)*error[0]
        feedback = velocity_feedback+position_feedback
        references, raw = [], []
        for arm, sign in enumerate((1., -1.)):
            _, inverse = motion_jets(rotation, omega, alpha, self.grasps[arm, :3]-self.com)
            xva = from_common(*(sign*ref/SQRT2), inverse)
            references.append(compose_local(nominal_poses[arm], nominal_twists[arm],
                                            nominal_acc[arm], *xva))
            controlled = ref.copy()
            controlled[2] += feedback
            controlled_xva = from_common(*(sign*controlled/SQRT2), inverse)
            controlled_reference = compose_local(nominal_poses[arm], nominal_twists[arm],
                                                  nominal_acc[arm], *controlled_xva)
            raw.append(controlled_reference[2]-nominal_acc[arm])
        raw = np.asarray(raw)
        correction = raw-raw.mean(axis=0)
        return dict(pose=np.asarray([r[0] for r in references]),
                    twist=np.asarray([r[1] for r in references]),
                    acceleration=np.asarray([r[2] for r in references]),
                    correction=correction, relative_reference_jet=ref,
                    relative_actual_jet=actual, relative_error_jet=error,
                    relative_feedforward=ref[2].copy(), relative_feedback=feedback,
                    relative_position_feedback=position_feedback,
                    relative_velocity_feedback=velocity_feedback,
                    relative_command=ref[2]+feedback,
                    preprojection_correction=raw, age_s=age)
