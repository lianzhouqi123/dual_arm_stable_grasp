"""Run every experiment variant in a source copy with historical reads forbidden."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("experiment", ["ablation", "comparison", "generalization"])
@pytest.mark.parametrize("scenario", ["legacy_36s", "circle_with_noise"])
def test_experiments_do_not_read_other_results(tmp_path, experiment, scenario):
    workspace = tmp_path / "workspace"
    for folder in ("demo", "developsuit", "configs"):
        shutil.copytree(ROOT / folder, workspace / folder,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    # Broken archives must not influence either preparation or physical execution.
    for name in (
        "comparison_b0_published_runs/20261029_noise10hz_sigma10mm_monitor_full36/EXPERIMENT_CONFIGURATION.json",
        "p7_c3_carriero_chen_qualification_v1/carriero/PARAMETERS_FROZEN_BEFORE_PHYSICS.json",
        "g2g5_primary_kinematic_snapshot_fix_and_a4_regression_v1/FROZEN_CONFIG.json",
        "p8_a8_admittance_relative_joint_optimization_v1/FROZEN_SELECTION.json",
    ):
        path = workspace / "results" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("historical inputs are intentionally unreadable JSON")

    output = workspace / "results" / "fresh"
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    (hooks / "sitecustomize.py").write_text('''import os, sys
history = os.environ["TEST_RESULTS_ROOT"] + os.sep
output = os.environ["TEST_OUTPUT_ROOT"] + os.sep
def guard(event, args):
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        path = os.path.abspath(os.fsdecode(args[0]))
        if path.startswith(history) and not path.startswith(output):
            raise RuntimeError("Historical result access forbidden: " + path)
sys.addaudithook(guard)
''')
    entries = {
        "ablation": ["demo/run_ablation_b0_b3_paper_v3.py", "--output"],
        "comparison": ["demo/demo_ch5_3_comparative_studies.py", "--out"],
        "generalization": ["demo/demo_ch5_4_generalization.py", "--run-all", "--headless", "--output"],
    }
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MUJOCO_GL="egl",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONPATH=str(hooks), G2G2_WORKSPACE=str(workspace),
               TEST_RESULTS_ROOT=str(workspace / "results"), TEST_OUTPUT_ROOT=str(output))
    result = subprocess.run([sys.executable, "-B", *entries[experiment], str(output),
                             "--duration", "8.51", "--scenario", scenario], cwd=workspace, env=env,
                            capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr

    if experiment == "ablation":
        paths = [output / "raw" / group / "closed_loop.npz" for group in ("B0", "B1", "B2", "B3")]
        for path in paths:
            status = json.loads((path.parent / "run_status.json").read_text())
            assert status["completed"] and status["failure"] is None
            assert status["physical_steps"] == 8510
        key = "time"
    elif experiment == "comparison":
        paths = [output / "raw" / f"{method}_raw.npz" for method in ("Proposed", "Liu", "Carriero")]
        for method in ("Proposed", "Liu", "Carriero"):
            status = json.loads((output / "audit" / f"{method}_run_status.json").read_text())
            assert status["failure"] is None
            assert status["actual_successful_physical_steps"] == 8510
        key = "time"
    else:
        paths = sorted((output / "raw").glob("*_RAW.npz"))
        assert len(paths) == 4
        for case in ("G1", "G2", "G3", "G4"):
            status = json.loads((output / "logs" / f"{case}_STATUS.json").read_text())
            assert status["completed"] and status["failure"] is None
            assert status["physical_steps"] == 10
        import gzip
        import pickle
        for archive_path in (output / "inputs").glob("*/ARCHIVED_INITIAL.pkl.gz"):
            with gzip.open(archive_path, "rb") as stream:
                archive = pickle.load(stream)
            assert archive["data"].eq_active.all(), "Grasp and gripper linkage constraints must remain active"
        key = "task_tick"
    for path in paths:
        with np.load(path, allow_pickle=False) as raw:
            assert len(raw[key]) == 10
            assert np.isfinite(raw["qpos"]).all()
    stop, lo, hi = (25000, 17000, 25000) if scenario == "circle_with_noise" else (36000, 26000, 32000)
    if experiment == "ablation":
        noise_path = output / "disturbance/matched_disturbance.npz"
        schedules = sorted((output / "full").glob("*/task_schedule.npz"))
    elif experiment == "comparison":
        noise_path = output / "raw/frozen_disturbance.npz"
        schedules = sorted((output / "full").glob("*/task_schedule.npz"))
    else:
        noise_path = output / "disturbances/G1_DISTURBANCE.npz"
        schedules = sorted((output / "inputs").glob("*/TASK_SCHEDULE.npz"))
    assert len(schedules) == len(paths)
    with np.load(noise_path, allow_pickle=False) as noise:
        assert len(noise["injected"]) == hi-lo
    for schedule_path in schedules:
        with np.load(schedule_path, allow_pickle=False) as schedule:
            assert len(schedule["time"]) == stop
            mount = schedule["mount_reference"]
            assert not mount[:lo].any() and not mount[hi:].any()
            assert mount[lo+500:hi-500].any()
            if scenario == "circle_with_noise":
                assert (schedule["phase_id"][lo:hi] == 6).all()
                assert np.linalg.norm(schedule["desired_twist"][lo:hi]) > 0
    assert not list((output / "figures").rglob("*.png"))
    assert not list(output.rglob("TESTS.log"))
    assert not (output / "logs" / "tests.log").exists()
