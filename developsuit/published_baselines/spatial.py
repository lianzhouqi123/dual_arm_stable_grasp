"""Six-dimensional, power-consistent geometry. No plant or Primary dependency."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


class AdaptationBlocked(RuntimeError):
    """A required physical assumption has no qualified implementation."""


def finite(value, shape=None):
    a = np.asarray(value, dtype=float)
    if (shape is not None and a.shape != shape) or not np.isfinite(a).all():
        raise ValueError(f"expected finite {shape}, got {a.shape}")
    return a


def skew(r):
    x, y, z = finite(r, (3,))
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def point_twist_map(radius):
    """v_contact = J_r_i v_reference; linear/angular world order."""
    j = np.eye(6)
    j[:3, 3:] = -skew(radius)
    return j


def move_wrench(wrench, from_point, to_point):
    return point_twist_map(finite(from_point, (3,))-finite(to_point, (3,))).T @ finite(wrench, (6,))


def rotation(pose):
    return Rotation.from_quat(finite(pose, (7,))[[4, 5, 6, 3]]).as_matrix()


def pose_to_chart(pose, near=None):
    """RPY chart, source convention; fail at gimbal singularity, unwrap locally."""
    rpy = Rotation.from_matrix(rotation(pose)).as_euler('xyz')
    if near is not None:
        rpy += 2*np.pi*np.round((finite(near, (6,))[3:]-rpy)/(2*np.pi))
    x = np.r_[pose[:3], rpy]
    chart_map(x)  # reject singularity rather than silently using Euler rates as omega
    return x


def chart_to_pose(x):
    x = finite(x, (6,))
    q = Rotation.from_euler('xyz', x[3:]).as_quat()
    return np.r_[x[:3], q[[3, 0, 1, 2]]]


def chart_map(x):
    """Geometric twist = Upsilon_A(x) * [p_dot, RPY_dot]."""
    _, pitch, yaw = finite(x, (6,))[3:]
    if abs(np.cos(pitch)) < 1e-4:
        raise AdaptationBlocked('RPY analytic Jacobian singularity')
    cp, sp, cy, sy = np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    a = np.eye(6)
    a[3:, 3:] = [[cy*cp, -sy, 0], [sy*cp, cy, 0], [-sp, 0, 1]]
    return a


def chart_map_dot(x, dx):
    _, pitch, yaw = finite(x, (6,))[3:]
    _, dp, dy = finite(dx, (6,))[3:]
    cp, sp, cy, sy = np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    a = np.zeros((6, 6))
    a[3:, 3:] = [[-sy*dy*cp-cy*sp*dp, -cy*dy, 0],
                 [cy*dy*cp-sy*sp*dp, -sy*dy, 0], [-cp*dp, 0, 0]]
    return a


def geometric_to_chart(x, twist, acceleration):
    a = chart_map(x)
    dx = np.linalg.solve(a, finite(twist, (6,)))
    ddx = np.linalg.solve(a, finite(acceleration, (6,))-chart_map_dot(x, dx)@dx)
    return dx, ddx


def inverse_velocity(jacobian, velocity, min_singular=1e-5):
    """Exact full rank 6x6 solve. No silent damping or rank reduction."""
    j = finite(jacobian, (6, 6))
    s = np.linalg.svd(j, compute_uv=False)
    if s[-1] < min_singular:
        raise AdaptationBlocked(f'arm Jacobian singular/unqualified: sigma_min={s[-1]:.8g}')
    return np.linalg.solve(j, finite(velocity, (6,)))


def projected_rate(value, derivative, lower, upper):
    value, derivative = np.asarray(value), np.asarray(derivative)
    return np.where(((value <= lower) & (derivative < 0)) |
                    ((value >= upper) & (derivative > 0)), 0., derivative)


def rk4_linear_impedance(x, v, force, mass, damping, stiffness, dt):
    def rhs(y):
        return np.r_[y[6:], (force-damping*y[6:]-stiffness*y[:6])/mass]
    y = np.r_[x, v]
    a = rhs(y)
    b = rhs(y+dt*a/2)
    c = rhs(y+dt*b/2)
    d = rhs(y+dt*c)
    out = finite(y+dt*(a+2*b+2*c+d)/6, (12,))
    return out[:6], out[6:]
