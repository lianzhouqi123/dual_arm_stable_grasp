"""Compatibility helpers for supported MuJoCo Python API versions."""

from __future__ import annotations

import mujoco
import numpy as np


def fill_full_mass_matrix(model, data, destination: np.ndarray) -> np.ndarray:
    """Fill ``destination`` with the dense generalized inertia matrix.

    MuJoCo 3.11 changed ``mj_fullM`` from ``(model, dst, data.qM)`` to
    ``(model, data, dst)`` and removed the public ``MjData.qM`` field.  Select
    the matching binding at runtime so experiments remain reproducible with
    both the previous 3.5 environment and MuJoCo 3.11+.
    """

    destination = np.asarray(destination)
    expected_shape = (model.nv, model.nv)
    if destination.shape != expected_shape:
        raise ValueError(
            f"destination must have shape {expected_shape}, got {destination.shape}"
        )

    if hasattr(data, "qM"):
        mujoco.mj_fullM(model, destination, data.qM)
    else:
        mujoco.mj_fullM(model, data, destination)
    return destination


def full_mass_matrix(model, data) -> np.ndarray:
    """Return the dense generalized inertia matrix as a new array."""

    destination = np.empty((model.nv, model.nv), dtype=np.float64)
    return fill_full_mass_matrix(model, data, destination)
