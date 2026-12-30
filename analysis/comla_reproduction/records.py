"""Numerical fingerprints and internal force comparisons, independent of NPZ metadata."""

import hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def state(path):
    if (path / "q.npy").exists():
        return [
            np.load(path / f"{k}.npy", "r") for k in ("q", "tau", "forces", "sites")
        ]
    with np.load(path / "raw/B3/closed_loop.npz") as log:
        forces = np.stack([np.load(path / f"weld{i}.npy", "r") for i in range(2)], 1)
        return (
            log["qpos"],
            log["actual_applied_torque"],
            forces,
            np.load(path / "truePose.npy", "r"),
        )


def fingerprint(path):
    hashes = {}
    for name, x in zip(("q", "tau", "weld", "sites"), state(path)):
        if len(x) != 16500 or not np.isfinite(x).all():
            raise ValueError(f"Invalid {name} at {path}")
        hashes[name] = hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
    return hashes


def internal(path):
    q, _, weld, sites = (a[-8000:] for a in state(path))
    rot = Rotation.from_quat(q[:, [4, 5, 6, 3]]).as_matrix()
    f = weld[:, :, :3]
    moment = (rot[:, None] @ weld[:, :, 3:6, None])[..., 0] + np.cross(
        q[:, None, :3] - sites, f
    )
    r = sites - sites.mean(1, keepdims=True)
    skew = np.cross(np.eye(3), r[..., None, :])
    U = f.shape[1] * np.eye(3) + (skew @ skew.swapaxes(-1, -2)).sum(1)
    net = (moment + np.cross(r, f)).sum(1)
    u = np.linalg.solve(U, net[..., None])[..., 0]
    return f - f.mean(1, keepdims=True) + np.cross(r, u[:, None])


def force_rms(path, zero):
    delta = internal(path) - internal(zero)
    return float(np.sqrt(np.mean(np.sum(delta**2, axis=2))))


def diagnostic_checks(out, phases, full):
    """Check matrix entries directly, ignoring ZIP dates and member order."""
    import json

    expected = json.loads(Path(__file__).with_name("diagnostics.json").read_text())
    selected = {
        "3h1/snap/11_100.npz",
        "3h1/snap/11_12000.npz",
        "3h2/11_100.npz",
        "3h2/refined_11_100.npz",
        "3h2/11_12000.npz",
        "3h4/local/P1/R12000.npz",
        "3h4/local/P1/R12010.npz",
    }
    for tick in (100, 12000):
        selected.update(f"3h2/steps/11_{j}.npz" for j in range(tick, tick + 11))
    selected.update(f"3h2/fine/11_{j}.npz" for j in range(100, 111))
    verified = []
    for name, hashes in expected.items():
        phase = name.split("/")[0]
        if phase not in phases or not (full or phase == "3h3" or name in selected):
            continue
        if name.endswith(".npz"):
            with np.load(out / name) as z:
                actual = {
                    k: hashlib.sha256(np.ascontiguousarray(z[k])).hexdigest()
                    for k in hashes
                }
        else:
            actual = fingerprint(out / name)
        if actual != hashes:
            raise ValueError(f"Diagnostic differs from historical record: {name}")
        verified.append(name)
    return verified
