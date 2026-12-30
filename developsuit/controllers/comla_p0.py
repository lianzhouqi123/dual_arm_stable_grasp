"""Frozen P0 local feedback. Arms are batched but never share residuals."""

import numpy as np
from scipy.spatial.transform import Rotation

M = np.array([27, 7, 2.2, 0.27, 0.65, 0.42])
D = np.array([900, 230, 75, 9, 21, 14])
K = np.array([21000, 5500, 1800, 210, 510, 340])
ALPHA = np.array([12, 8, 8, 3, 3, 3])
GAIN = 0.2331273982527773
POLE = 0.9722950887688491
BETA = 0.018
BASE_STD = np.array([0.00048, 0.00048, 0.000518, 0.0002, 0.00021, 0.00023])
ORIGINAL_STD = np.array([0.01, 0.01, 0.01, 0.004, 0.004, 0.005])


def rotation(p):
    return Rotation.from_quat(p[:, [4, 5, 6, 3]]).as_matrix()


def apply(A, x):
    return (A @ x[..., None])[..., 0]


class P0Feedback:
    """One call per completed 1 ms measurement. All states start at zero."""

    def __init__(self, grasps):
        cal = np.asarray(grasps)
        self.rel = rotation(cal).transpose(0, 2, 1)
        self.offset = cal[:, :3].copy()
        self.state = np.zeros((len(cal), 12))
        self.previous, self.chi, self.w, self.w_prev = np.zeros((4, len(cal), 6))

    def tick(self, residual, poses, jacobians):
        U = rotation(poses) @ self.rel
        r = apply(U, self.offset)
        T = np.zeros((len(U), 6, 6))
        T[:, :3, :3] = T[:, 3:, 3:] = U.transpose(0, 2, 1)
        x, y, z = r.T
        T[:, 3:, :3] = T[:, 3:, 3:] @ np.array(
            [[0 * x, -z, y], [z, 0 * x, -x], [-y, x, 0 * x]]
        ).transpose(2, 0, 1)
        mu = apply(T, residual)

        def rhs(s):
            velocity = s[:, 6:]
            return np.concatenate(
                (velocity, (-mu - D * velocity - K * s[:, :6]) / M), 1
            )

        s = self.state
        a = rhs(s)
        b = rhs(s + 0.0005 * a)
        c = rhs(s + 0.0005 * b)
        d = rhs(s + 0.001 * c)
        self.state = s + 0.001 * (a + 2 * b + 2 * c + d) / 6
        chi = mu - self.previous
        w = 2 * POLE * self.w - POLE**2 * self.w_prev + BETA * (chi - self.chi)
        request = GAIN * D * self.state[:, 6:] * ALPHA
        request[:, :3] -= w[:, :3]
        wrench = apply(np.linalg.inv(T), request)
        torque = apply(np.asarray(jacobians).transpose(0, 2, 1), wrench).ravel()
        self.previous, self.chi, self.w, self.w_prev = request.copy(), chi, w, self.w
        return dict(
            p0_mu=mu,
            p0_request=request,
            p0_torque=torque,
            p0_virtual=self.state.copy(),
            p0_chi=chi,
            p0_w=w,
            p0_w_previous=self.w_prev,
        )
