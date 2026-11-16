from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / 'results/ch5_3_comparative_studies_20261030'
METHODS = {'Proposed': 'B0', 'Liu': 'LIU', 'Carriero': 'CARRIERO'}
HIST = ROOT / 'results/comparison_b0_published_runs/20261029_noise10hz_sigma10mm_monitor_full36'

def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def safe(value):
    if isinstance(value, np.ndarray): return safe(value.tolist())
    if isinstance(value, np.generic): return safe(value.item())
    if isinstance(value, Path): return str(value)
    if isinstance(value, dict): return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [safe(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value): return None
    return value

def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(safe(value), ensure_ascii=False, indent=2, allow_nan=False)+'\n')

def read(path): return json.loads(Path(path).read_text())

def hashes(root):
    return {str(p.relative_to(root)): sha(p) for p in sorted(root.rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'}

def configuration(scenario='legacy_36s'):
    # Freeze the comparison task from the current source tree.  The old
    # comparison archive is provenance only and is intentionally optional.
    cfg = dict(experiment='CH5_3_COMPARATIVE_STUDIES_20261030',
               white_noise_cutoff_hz=10, white_noise_translation_std_mm=10,
               white_noise_seed=20261025, initialization_seed=20261027,
               white_noise_rotation_std_rad=[.004,.004,.005],
               white_noise_ramp_s=.5, white_noise_clip_sigma=3.,
               limit_policy=dict(mode='MONITOR_ONLY', torque_reference_Nm=80.))
    cfg.update(dt_s=.001,
               duration_s=36., phase_windows={'Circle': [17000,25000], 'Disturbance': [26000,32000]},
               methods=list(METHODS), torque_aggregation='sqrt(sum(tau**2)/(N*12))',
               internal_aggregation='sqrt(sum(norm(wrench_arm)**2)/(N*2))',
               position_reference='actual and desired payload COM; desired body-origin pose transported using fixed MJCF body_ipos',
               evaluation='isolated official packet observer, causal completed packets transported to current actual EEF points; current grasp geometry; offline Moore-Penrose projection',
               secondary_relative=False, secondary_common_projection=False,
               standalone_inputs=True, historical_trajectory_reuse=False)
    from demo._shared.experiment_scenarios import scenario_plan
    cfg.update(scenario_plan(scenario))
    return cfg
