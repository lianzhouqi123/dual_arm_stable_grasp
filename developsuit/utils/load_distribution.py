from __future__ import annotations

from typing import Dict

import numpy as np


def solve_load_distribution_qp(
    grasp_matrix: np.ndarray,
    target_wrench: np.ndarray,
    safe_limits: np.ndarray,
    alpha_f: float = 1.0,
    alpha_tau: float = 1.0,
    tol: float = 1e-6,
) -> Dict[str, object]:
    """Solve a basic box-constrained equality QP for load distribution.

    The QP is

        min 0.5 u.T H u
        s.t. G u = W
             -safe <= u <= safe

    where ``u`` stacks per-EEF expected wrenches in world frame.
    """
    G = np.asarray(grasp_matrix, dtype=np.float64).reshape(6, -1)
    W = np.asarray(target_wrench, dtype=np.float64).reshape(6)
    safe = np.asarray(safe_limits, dtype=np.float64)
    if safe.ndim != 2 or safe.shape[1] != 6:
        raise ValueError(f"safe_limits must have shape (N, 6), got {safe.shape}")
    num_robots = safe.shape[0]
    if G.shape != (6, 6 * num_robots):
        raise ValueError(f"grasp_matrix must have shape (6, {6 * num_robots}), got {G.shape}")

    eps = 1e-6
    safe = np.maximum(np.abs(safe), eps)
    H_diag_by_robot = []
    for robot_id in range(num_robots):
        robot_safe = safe[robot_id]
        H_diag_by_robot.append(np.array([
            float(alpha_f) / robot_safe[0] ** 2,
            float(alpha_f) / robot_safe[1] ** 2,
            float(alpha_f) / robot_safe[2] ** 2,
            float(alpha_tau) / robot_safe[3] ** 2,
            float(alpha_tau) / robot_safe[4] ** 2,
            float(alpha_tau) / robot_safe[5] ** 2,
        ], dtype=np.float64))
    H_diag = np.concatenate(H_diag_by_robot)
    H = np.diag(H_diag)
    u_min = -safe.reshape(6 * num_robots)
    u_max = safe.reshape(6 * num_robots)

    inv_H_diag = 1.0 / H_diag
    gram = G @ (inv_H_diag[:, None] * G.T)
    try:
        lagrange = np.linalg.solve(gram, W)
    except np.linalg.LinAlgError:
        lagrange = np.linalg.lstsq(gram, W, rcond=None)[0]
    u_unconstrained = inv_H_diag * (G.T @ lagrange)
    u0 = np.clip(u_unconstrained, u_min, u_max)

    success = False
    message = ""
    u = u0.copy()
    try:
        from scipy.optimize import minimize

        constraints = ({
            "type": "eq",
            "fun": lambda x: G @ x - W,
            "jac": lambda x: G,
        },)
        result = minimize(
            fun=lambda x: 0.5 * float(x @ (H @ x)),
            x0=u0,
            jac=lambda x: H @ x,
            bounds=list(zip(u_min, u_max)),
            constraints=constraints,
            method="SLSQP",
            options={"ftol": float(tol), "maxiter": 200, "disp": False},
        )
        u = np.asarray(result.x, dtype=np.float64)
        success = bool(result.success)
        message = str(result.message)
    except Exception as exc:  # pragma: no cover - exercised only without scipy.
        message = f"scipy SLSQP unavailable or failed: {type(exc).__name__}: {exc}"
        if np.max(np.abs(G @ u_unconstrained - W)) <= tol and np.all(u_unconstrained >= u_min - tol) and np.all(u_unconstrained <= u_max + tol):
            u = u_unconstrained
            success = True

    balance_error = float(np.max(np.abs(G @ u - W)))
    lower_violation = float(np.max(np.maximum(u_min - u, 0.0)))
    upper_violation = float(np.max(np.maximum(u - u_max, 0.0)))
    bounds_violation = max(lower_violation, upper_violation)
    if balance_error > tol or bounds_violation > tol:
        success = False
        if not message:
            message = "QP equality or bound residual exceeds tolerance"

    if not success:
        u = np.zeros_like(u)

    return {
        "success": success,
        "message": message,
        "u": u.reshape(num_robots, 6),
        "u_stacked": u.copy(),
        "H": H,
        "H_diag": H_diag,
        "u_min": u_min.reshape(num_robots, 6),
        "u_max": u_max.reshape(num_robots, 6),
        "target_wrench": W.copy(),
        "balance_error": balance_error,
        "bounds_violation": bounds_violation,
    }
