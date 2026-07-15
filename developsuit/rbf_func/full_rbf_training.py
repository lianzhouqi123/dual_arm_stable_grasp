from pathlib import Path

import numpy as np


def fit_full_rbf_weights(features_aug, targets, ridge_lambda=1e-4):
    """Fit ``Phi @ W ~= targets`` with ridge regression."""
    phi = np.asarray(features_aug, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    if phi.ndim != 2:
        raise ValueError(f"features_aug must be 2-D, got {phi.shape}")
    if y.ndim != 2 or y.shape[0] != phi.shape[0]:
        raise ValueError(f"targets must be (N, output_dim), got {y.shape} for features {phi.shape}")
    lam = float(ridge_lambda)
    if lam < 0.0:
        raise ValueError(f"ridge_lambda must be >= 0, got {lam}")

    normal_matrix = phi.T @ phi
    if lam > 0.0:
        normal_matrix = normal_matrix + lam * np.eye(phi.shape[1], dtype=np.float64)
    return np.linalg.solve(normal_matrix, phi.T @ y)


def load_full_rbf_weights(path):
    """Load saved full-RBF weights from an npz file."""
    with np.load(path) as data:
        if "full_rbf_weights" not in data:
            raise KeyError(f"{path} does not contain full_rbf_weights")
        return data["full_rbf_weights"].copy()


class FullRBFTrainingBuffer:
    """Collect full-RBF features and closed-chain target torques."""

    def __init__(self, subtract_fi=True):
        self.subtract_fi = bool(subtract_fi)
        self.features_aug = []
        self.targets = []
        self.phases = []
        self.grasp_active = []
        self.raw_targets = []
        self.fi_torques = []

    def __len__(self):
        return len(self.targets)

    def append_from_tracking(self, tracking, phase_name, grasp_active):
        if not tracking:
            return False
        if "full_rbf_features_aug" not in tracking or "full_rbf_target_torque" not in tracking:
            return False

        features_aug = np.asarray(tracking["full_rbf_features_aug"], dtype=np.float64).reshape(-1)
        raw_target = np.asarray(tracking["full_rbf_target_torque"], dtype=np.float64).reshape(6)
        fi_torque = np.asarray(tracking.get("raw_internal_wrench_torque", np.zeros(6)), dtype=np.float64).reshape(6)
        target = raw_target - fi_torque if self.subtract_fi else raw_target.copy()

        if not np.all(np.isfinite(features_aug)) or not np.all(np.isfinite(target)):
            return False

        self.features_aug.append(features_aug.copy())
        self.targets.append(target.copy())
        self.raw_targets.append(raw_target.copy())
        self.fi_torques.append(fi_torque.copy())
        self.phases.append(str(phase_name))
        self.grasp_active.append(bool(np.any(grasp_active)))
        return True

    def arrays(self):
        if len(self) == 0:
            raise ValueError("no full-RBF training samples were collected")
        return {
            "features_aug": np.vstack(self.features_aug),
            "targets": np.vstack(self.targets),
            "raw_targets": np.vstack(self.raw_targets),
            "fi_torques": np.vstack(self.fi_torques),
            "phases": np.asarray(self.phases, dtype=object),
            "grasp_active": np.asarray(self.grasp_active, dtype=bool),
        }

    def fit(self, ridge_lambda=1e-4):
        arrays = self.arrays()
        return fit_full_rbf_weights(arrays["features_aug"], arrays["targets"], ridge_lambda=ridge_lambda)

    def save_data(self, path):
        arrays = self.arrays()
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output_path, **arrays)
        return output_path

    def save_weights(self, path, weights, metadata=None):
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"full_rbf_weights": np.asarray(weights, dtype=np.float64)}
        if metadata:
            for key, value in metadata.items():
                payload[key] = value
        np.savez_compressed(output_path, **payload)
        return output_path
