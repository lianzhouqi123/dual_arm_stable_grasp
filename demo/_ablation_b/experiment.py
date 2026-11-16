#!/usr/bin/env python3
"""B0--B3 live physics, checkpoints and raw NPZ storage.

Storage/replay plumbing extracted from the archived A-series runner. Control
is attached exclusively through the production G2-G5 A4 implementation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
import traceback
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo import demo_local_fullband_admittance_full_demo as base  # noqa: E402
from developsuit.controllers import local_fullband_admittance_fast as fast  # noqa: E402
from developsuit.controllers.a4_local_admittance import CONTROL_VERSION, FACTORS
from developsuit.runtime import local_fullband_checkpoint as checkpoint  # noqa: E402


# ========================= User-facing experiment configuration =========================
RUN_MODE = "full"  # "full" or "phase"
ABLATIONS = list(FACTORS)
PHASE_TO_RUN = "circle"
SEED = 20261027
SAVE_FULL_TIMESERIES = True
SAVE_CHECKPOINTS = True
VERIFY_REPLAY = True
RESULTS_ROOT = ROOT / "results/ablation_b0_b3_g2g5"
SCHEMA_VERSION = 2
EVALUATION_SCHEMA = "fullband_phase_metrics_v1"
WHITE_NOISE_CUTOFF_HZ = 3.0
ABLATION_NAMES = {
    "B0": "G2-G5 Primary + A4 (production demo)",
    "B1": "Primary-only", "B2": "A4 reference feedforward only",
    "B3": "Local EEF P/D only",
}
VALID_ABLATIONS = tuple(ABLATION_NAMES)
VALID_PHASES = ("circle", "disturbance")


def _json_safe(value):
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(v) for v in value]
    return value


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(value), ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _phase_window(name: str) -> tuple[int, int]:
    return base._phase_window(name)


def _source_hashes() -> dict[str, str]:
    paths = [p for folder in ("developsuit", "demo", "configs")
             for p in (ROOT / folder).rglob("*")
             if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"]
    return {str(p.relative_to(ROOT)): _sha(p) for p in paths}


def _set_seed() -> None:
    """Keep all stochastic sources deterministic and identical between groups."""
    base.RANDOM_SEED = int(SEED)
    base.WHITE_NOISE_SEED = int(SEED)
    np.random.seed(SEED)
    random.seed(SEED)


def _disturbance_table_id(schedule: dict) -> str:
    value = np.ascontiguousarray(schedule["mount_reference"])
    digest = hashlib.sha256()
    digest.update(value.dtype.str.encode("ascii"))
    digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
    digest.update(value.tobytes())
    return digest.hexdigest()


def _configure_for_run(ablation: str):
    """Configure only the imported demo module's per-process runtime values."""
    _set_seed()
    base.WHITE_NOISE_CUTOFF_HZ = WHITE_NOISE_CUTOFF_HZ
    params, calibration, rbf, well = base._configure()
    return params, calibration, rbf, well


def _attach(runtime, ablation: str, params, well):
    return fast.FastFullBandAdmittanceController.attach_a4(runtime, params, group=ablation)


def _derive_arrays(rows: list[dict], schedule: dict[str, np.ndarray], well):
    if not rows:
        return {}
    arrays = base._pack(rows)
    arrays = base.finish_plot_variables(arrays, well)
    indices = np.asarray(arrays["global_index"], dtype=np.int64)
    phase_id = np.asarray(schedule["phase_id"], dtype=np.int8)[indices]
    object_pose = np.asarray(arrays["object_pose"])
    desired_pose = np.asarray(arrays["desired_pose"])
    error = np.asarray(arrays["object_error"])
    internal = np.asarray(arrays["F_I_phys"]).reshape(len(rows), 2, 6)
    force = internal[:, :, :3]
    moment = internal[:, :, 3:]
    arrays.update(
        phase_id=phase_id,
        payload_position_actual=object_pose[:, :3],
        payload_position_desired=desired_pose[:, :3],
        payload_orientation_error_rotvec=error[:, 3:],
        position_error_xyz=error[:, :3],
        position_error_norm=np.linalg.norm(error[:, :3], axis=1),
        orientation_error_norm=np.linalg.norm(error[:, 3:], axis=1),
        contact_wrench_hat=np.asarray(arrays["F_contact"]),
        physical_internal_wrench=internal,
        internal_force_per_arm=force,
        internal_moment_per_arm=moment,
        internal_force_norm_per_arm=np.linalg.norm(force, axis=2),
        internal_moment_norm_per_arm=np.linalg.norm(moment, axis=2),
        internal_force_norm_stacked=np.linalg.norm(force.reshape(len(rows), -1), axis=1),
        internal_moment_norm_stacked=np.linalg.norm(moment.reshape(len(rows), -1), axis=1),
        joint_torque_applied=np.asarray(arrays["tau_applied"]),
        base_disturbance=np.asarray(schedule["mount_reference"])[indices],
        safety_status=np.ones(len(rows), dtype=np.int8),
        seed=np.full(len(rows), SEED, dtype=np.int64),
        schema_version=np.full(len(rows), SCHEMA_VERSION, dtype=np.int32),
        evaluation_schema=np.full(len(rows), EVALUATION_SCHEMA),
        model_source_hash=np.full(len(rows), _sha(base.XML_PATH)),
        control_version=np.full(len(rows), CONTROL_VERSION),
    )
    for field, shape in (("qpos", None), ("qvel", None), ("qacc_warmstart", None)):
        if field in arrays:
            arrays[field] = np.asarray(arrays[field])
    return arrays


def _phase_metrics(arrays: dict, schedule: dict, *, run_status: str):
    if not arrays:
        return {"schema_version": SCHEMA_VERSION, "status": run_status,
                "phases": {phase: {"status": "unavailable", "samples": 0}
                            for phase in VALID_PHASES}}
    formal = base.calculate_phase_metrics(arrays, schedule, base.PHASE_NAMES, base.CONTROL_DT,
                                          phases=VALID_PHASES,
                                          takeover_phase=base.TAKEOVER_EVALUATION_PHASE)
    phase_ids = np.asarray(arrays["phase_id"])
    error = np.asarray(arrays["object_error"])
    internal = np.asarray(arrays["F_I_phys"]).reshape(len(phase_ids), 2, 6)
    weighted = np.tile([1., 1., 1., base.INTERNAL_MOMENT_WEIGHT,
                        base.INTERNAL_MOMENT_WEIGHT, base.INTERNAL_MOMENT_WEIGHT], 2)
    for phase in VALID_PHASES:
        pid = base.PHASE_NAMES.index(phase)
        mask = phase_ids == pid
        entry = formal["phases"][phase]
        if not mask.any():
            entry.update(position_tolerance_3mm=False, orientation_tolerance_2deg=False,
                         full_12D_Internal_integral_JI=None)
            continue
        e = error[mask]
        fi = internal[mask]
        entry["position_axis_rms_mm"] = (1000 * np.sqrt(np.mean(e[:, :3] ** 2, axis=0))).tolist()
        entry["position_axis_peak_mm"] = (1000 * np.max(np.abs(e[:, :3]), axis=0)).tolist()
        entry["orientation_axis_rms_deg"] = np.rad2deg(np.sqrt(np.mean(e[:, 3:] ** 2, axis=0))).tolist()
        entry["orientation_axis_peak_deg"] = np.rad2deg(np.max(np.abs(e[:, 3:]), axis=0)).tolist()
        entry["stacked_internal_force_rms_N"] = float(np.sqrt(np.mean(
            np.sum(fi[:, :, :3] ** 2, axis=(1, 2)))))
        entry["stacked_internal_moment_rms_Nm"] = float(np.sqrt(np.mean(
            np.sum(fi[:, :, 3:] ** 2, axis=(1, 2)))))
        entry["full_12D_Internal_integral_JI"] = float(
            .5 * base.CONTROL_DT * np.sum((fi.reshape(len(fi), -1) * weighted) ** 2))
        entry["position_tolerance_3mm"] = bool(np.max(np.linalg.norm(e[:, :3], axis=1)) <= base.TASK_TRANSLATION_TOLERANCE_M)
        entry["orientation_tolerance_2deg"] = bool(np.max(np.linalg.norm(e[:, 3:], axis=1)) <= base.TASK_ROTATION_TOLERANCE_RAD)
        entry["complete_stage_data"] = entry.get("status") == "complete"
        if not entry["complete_stage_data"]:
            entry["metrics_note"] = "阶段样本不完整；不作为完整阶段RMS对照"
    return dict(schema_version=SCHEMA_VERSION, evaluation_schema=EVALUATION_SCHEMA,
                status=run_status, **formal)


def _save_npz(path: Path, arrays: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in arrays.items()
                                 if isinstance(v, np.ndarray)})


def _save_phase_cuts(arrays: dict, output_root: Path, ablation: str, source: str) -> None:
    if not arrays:
        return
    for phase in VALID_PHASES:
        mask = np.asarray(arrays["phase_id"]) == base.PHASE_NAMES.index(phase)
        if not mask.any():
            continue
        cut = {key: value[mask] for key, value in arrays.items()
               if isinstance(value, np.ndarray) and len(value) == len(mask)}
        suffix = "" if source == "full" else "_replay"
        _save_npz(output_root / "phase" / phase / f"{ablation}_{phase}{suffix}.npz", cut)


def _summary_rows(ablation: str, metrics: dict, run_mode: str, run_status: str):
    result = []
    for phase in VALID_PHASES:
        entry = metrics.get("phases", {}).get(phase, {})
        row = dict(ablation=ablation, configuration=ABLATION_NAMES[ablation], phase=phase,
                   run_mode=run_mode, run_status=run_status,
                   metric_status=entry.get("status", "unavailable"),
                   samples=entry.get("samples", 0), expected_samples=entry.get("expected_samples", 0),
                   position_rms_mm=entry.get("payload_position_rms_mm"),
                   position_peak_mm=entry.get("payload_position_max_mm"),
                   orientation_rms_deg=entry.get("payload_orientation_rms_deg"),
                   orientation_peak_deg=entry.get("payload_orientation_max_deg"),
                   arm1_internal_force_rms_N=(entry.get("arms", [{}, {}])[0].get("internal_force_rms_N")
                                              if entry.get("arms") else None),
                   arm2_internal_force_rms_N=(entry.get("arms", [{}, {}])[1].get("internal_force_rms_N")
                                              if entry.get("arms") else None),
                   arm1_internal_moment_rms_Nm=(entry.get("arms", [{}, {}])[0].get("internal_moment_rms_Nm")
                                                if entry.get("arms") else None),
                   arm2_internal_moment_rms_Nm=(entry.get("arms", [{}, {}])[1].get("internal_moment_rms_Nm")
                                                if entry.get("arms") else None),
                   stacked_internal_force_rms_N=entry.get("stacked_internal_force_rms_N"),
                   stacked_internal_moment_rms_Nm=entry.get("stacked_internal_moment_rms_Nm"),
                   full_12D_Internal_integral_JI=entry.get("full_12D_Internal_integral_JI"),
                   position_tolerance_3mm=entry.get("position_tolerance_3mm"),
                   orientation_tolerance_2deg=entry.get("orientation_tolerance_2deg"),
                   hard_safety=run_status == "complete")
        result.append(row)
    return result


def _write_summary(root: Path, rows: list[dict]) -> None:
    path = root / "metrics" / "ablation_summary.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["ablation", "phase"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# B0-B3 G2-G5消融汇总", "", "所有数值来自各配置自己的真实MuJoCo闭环数据；N/A表示阶段未完成或不存在。", ""]
    if rows:
        lines += ["| 配置 | 阶段 | 状态 | 样本 | 位置RMS/mm | 位置峰值/mm | 姿态RMS/deg | Internal Force RMS/N | JI |", "|---|---|---|---:|---:|---:|---:|---:|---:|"]
        for row in rows:
            def fmt(key):
                value = row.get(key)
                return "N/A" if value is None else f"{value:.6g}" if isinstance(value, (float, int)) else str(value)
            lines.append(f"| {row['ablation']} | {row['phase']} | {row['metric_status']} | {row['samples']} | {fmt('position_rms_mm')} | {fmt('position_peak_mm')} | {fmt('orientation_rms_deg')} | {fmt('stacked_internal_force_rms_N')} | {fmt('full_12D_Internal_integral_JI')} |")
    (root / "metrics" / "ablation_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _restore_checkpoint(root: Path, ablation: str, phase: str, runtime):
    manifest_path = root / "checkpoints" / ablation / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"缺少{ablation}的快照清单：{manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("schema_version") != SCHEMA_VERSION
            or manifest.get("evaluation_schema") != EVALUATION_SCHEMA
            or manifest.get("control_version") != CONTROL_VERSION
            or manifest.get("model_source_hash") != _sha(base.XML_PATH)):
        raise ValueError(f"快照清单的模型/控制/评价schema不匹配：{manifest_path}")
    if manifest.get("source_hashes") != _source_hashes():
        raise ValueError(f"控制器源码与快照来源不同，拒绝正式阶段恢复：{manifest_path}")
    entry = manifest.get("states", {}).get(phase)
    if entry is None:
        raise FileNotFoundError(f"缺少{ablation}/{phase}阶段快照")
    if entry.get("ablation") != ablation or manifest.get("seed") != SEED:
        raise ValueError(f"快照配置或seed不匹配：{manifest_path}")
    state_path = manifest_path.parent / entry["file"]
    state = checkpoint.load(state_path, expected_sha256=entry["sha256"])
    if state.get("parameters", {}).get("ABLATION_ID") != ablation:
        raise ValueError(f"快照内部配置不匹配：{state_path}")
    if (state.get("schema_version") != SCHEMA_VERSION
            or state.get("controller_config_id") != ablation
            or state.get("seed") != SEED
            or state.get("evaluation_schema") != EVALUATION_SCHEMA
            or state.get("model_hash") != _sha(base.XML_PATH)):
        raise ValueError(f"快照内部元数据不匹配：{state_path}")
    if state.get("provenance", {}).get("source_hashes") != _source_hashes():
        raise ValueError(f"快照控制器源码hash不匹配：{state_path}")
    checkpoint.restore(runtime, state, smoothing_ticks=base.COMM_SMOOTH_TICKS)
    return state, dict(path=str(state_path), sha256=entry["sha256"], ablation=ablation,
                       phase=phase, state_set=manifest.get("state_set"))


@contextmanager
def _patched_physics(environment, run_end):
    original_init = base.frozen._StandalonePregraspEnv.__init__
    original_pre_step = base.frozen._StandalonePregraspEnv.step
    original_mj_step = mujoco.mj_step

    def initialize(env, *args, **kwargs):
        original_init(env, *args, **kwargs)
        environment["env"] = env

    def advance(model, data, *args, **kwargs):
        if data is not environment.get("env").data:
            raise RuntimeError("ablation runner detected a second MuJoCo plant")
        if kwargs.get("nstep", 1) != 1 or (args and args[0] != 1):
            raise RuntimeError("ablation runner requires one 1ms physics step")
        if environment["global_index"] >= run_end:
            raise RuntimeError("physics step budget exceeded")
        original_mj_step(model, data, *args, **kwargs)
        environment["steps"] += 1
        environment["global_index"] += 1

    def record_pregrasp_step(env, target):
        index = environment["global_index"]
        joint = env._id(mujoco.mjtObj.mjOBJ_JOINT, base.frozen.OBJECT_FREEJOINT)
        address = int(env.model.jnt_qposadr[joint])
        item = dict(time=float(env.data.time), global_index=index,
                    qpos=env.data.qpos.copy(), qvel=env.data.qvel.copy(),
                    object_pose=env.data.qpos[address:address + 7].copy())
        original_pre_step(env, target)
        item["joint_torque_applied"] = env.data.ctrl[np.concatenate(env.arm_actuator_ids)].copy()
        environment["pre_rows"].append(item)

    base.frozen._StandalonePregraspEnv.__init__ = initialize
    base.frozen._StandalonePregraspEnv.step = record_pregrasp_step
    mujoco.mj_step = advance
    try:
        yield original_pre_step
    finally:
        base.frozen._StandalonePregraspEnv.__init__ = original_init
        base.frozen._StandalonePregraspEnv.step = original_pre_step
        mujoco.mj_step = original_mj_step


def _run_one(ablation: str, mode: str, phase: str, root: Path, *, max_steps: int | None,
             headless: bool, stop_tick: int | None = None) -> tuple[dict, list[dict]]:
    params, calibration, rbf, well = _configure_for_run(ablation)
    stage_only = mode == "phase"
    run_begin, run_end = _phase_window(phase) if stage_only else (0, round(base.SIM_DURATION_S / base.CONTROL_DT))
    if stop_tick is not None:
        if stage_only or not base.ACTIVE_START_TICK < stop_tick <= run_end:
            raise ValueError('Invalid full-task stop tick')
        run_end=stop_tick
    control_begin = max(base.ACTIVE_START_TICK, run_begin)
    environment = {"env": None, "steps": 0, "global_index": run_begin, "pre_rows": []}
    output = root / ("phase_runs" if stage_only else "full") / f"{ablation}_{phase if stage_only else 'full36'}"
    output.mkdir(parents=True, exist_ok=False)
    rows: list[dict] = []
    checkpoint_source = None
    runtime = None
    schedule = None
    disturbance = None
    run_error = None
    completed = False
    state_manifest = {"schema_version": SCHEMA_VERSION, "evaluation_schema": EVALUATION_SCHEMA,
                      "control_version": CONTROL_VERSION, "state_set": output.name,
                      "ablation": ablation, "seed": SEED,
                      "model_source_hash": _sha(base.XML_PATH),
                      "source_hashes": _source_hashes(), "states": {}}
    with _patched_physics(environment, run_end):
        try:
            if stage_only:
                env = base.frozen._StandalonePregraspEnv(base.XML_PATH, enable_viewer=False, mismatch=None)
                checkpoint_path = root / "checkpoints" / ablation / "manifest.json"
                if not checkpoint_path.is_file():
                    raise FileNotFoundError(f"缺少{ablation}的FULL快照，请先运行FULL：{checkpoint_path}")
                manifest = json.loads(checkpoint_path.read_text(encoding="utf-8"))
                state_path = checkpoint_path.parent / manifest["states"][phase]["file"]
                state_probe = checkpoint.load(state_path, expected_sha256=manifest["states"][phase]["sha256"])
                anchor_pose = state_probe["anchor_pose"]
                previous_tau = state_probe["common_history"]["previous"]
                schedule, disturbance = base._build_schedule(anchor_pose)
                runtime = base.ExperimentRuntime(base.frozen._setup(base.XML_PATH, existing_env=env), schedule,
                                                 calibration, rbf, previous_tau)
                _attach(runtime, ablation, params, well)
                state, checkpoint_source = _restore_checkpoint(root, ablation, phase, runtime)
                if state["global_index"] != run_begin:
                    raise ValueError(f"{ablation}/{phase}快照时间轴不匹配")
            else:
                _set_seed()
                _, initial, pregrasp_audit, env = base.frozen._run_precontroller_from_zero(
                    base.XML_PATH, enable_viewer=False if headless else True, mismatch=None,
                    measurement_adapter_type=base.GraspRotationMeasurementAdapter)
                _write_json(output / "pregrasp_audit.json", pregrasp_audit)
                if environment["global_index"] != base.ACTIVE_START_TICK:
                    raise RuntimeError("pregrasp did not produce the frozen 8.5s state")
                anchor_pose, previous_tau = initial["anchor_pose"], initial["previous_tau"]
                schedule, disturbance = base._build_schedule(anchor_pose)
                runtime = base.ExperimentRuntime(base.frozen._setup(base.XML_PATH, existing_env=env), schedule,
                                                 calibration, rbf, previous_tau)
                _attach(runtime, ablation, params, well)

            _save_npz(output / "task_schedule.npz", schedule)
            if disturbance is not None:
                _save_npz(output / "base_disturbance.npz", disturbance)
            if not stage_only:
                _save_npz(root / "common" / "task_schedule.npz", schedule)
                if disturbance is not None:
                    _save_npz(root / "common" / "base_disturbance.npz", disturbance)

            if not stage_only and SAVE_CHECKPOINTS:
                checkpoint_dir = root / "checkpoints" / ablation
                checkpoint_dir.mkdir(parents=True, exist_ok=False)

            steps_to_run = run_end - control_begin
            if max_steps is not None:
                steps_to_run = min(steps_to_run, max_steps)
            for local_step in range(steps_to_run):
                index = environment["global_index"]
                if index != control_begin + local_step:
                    raise RuntimeError("global tick drift")
                if not stage_only and SAVE_CHECKPOINTS and index in {_phase_window("circle")[0], _phase_window("disturbance")[0]}:
                    current_phase = "circle" if index == _phase_window("circle")[0] else "disturbance"
                    state = checkpoint.capture(
                        runtime, phase=current_phase, anchor_pose=anchor_pose,
                        parameters=dict(ABLATION_ID=ablation, SEED=SEED,
                                        CONTROL_VERSION=CONTROL_VERSION,
                                        SCHEMA_VERSION=SCHEMA_VERSION,
                                        EVALUATION_SCHEMA=EVALUATION_SCHEMA),
                        provenance=dict(ablation=ablation, phase=current_phase,
                                        control_version=CONTROL_VERSION,
                                        model_hash=_sha(base.XML_PATH), seed=SEED,
                                        disturbance_table_id=_disturbance_table_id(schedule),
                                        source_hashes=_source_hashes()))
                    state.update(schema_version=SCHEMA_VERSION, controller_config_id=ablation,
                                 model_hash=_sha(base.XML_PATH), timestep_s=base.CONTROL_DT,
                                 absolute_time_s=float(runtime.data.time), phase=current_phase,
                                 seed=SEED, disturbance_table_id=_disturbance_table_id(schedule),
                                 evaluation_schema=EVALUATION_SCHEMA)
                    path = checkpoint_dir / f"{current_phase}_start.pkl.gz"
                    digest = checkpoint.save(path, state)
                    state_manifest["states"][current_phase] = dict(
                        file=path.name, sha256=digest, ablation=ablation,
                        global_index=index, simulation_time_s=float(runtime.data.time),
                        disturbance_table_id=_disturbance_table_id(schedule))
                    _write_json(checkpoint_dir / "manifest.json", state_manifest)
                pre_state = dict(qpos=runtime.data.qpos.copy(), qvel=runtime.data.qvel.copy(),
                                 qacc_warmstart=runtime.data.qacc_warmstart.copy())
                row = base._sample(runtime, well)
                row.update(pre_state)
                rows.append(row)
                if index % 1000 == 0:
                    print(f"{ablation} t={index*.001:.3f}s rows={len(rows)}", flush=True)
                if max_steps is not None and local_step + 1 >= max_steps:
                    break
            completed = (max_steps is None and environment["global_index"] == run_end
                         and len(rows) == run_end - control_begin)
            if not stage_only and SAVE_CHECKPOINTS and completed:
                if set(state_manifest["states"]) != set(VALID_PHASES):
                    raise RuntimeError("both formal phase checkpoints were not captured")
                state_manifest["completed"] = True
                _write_json(checkpoint_dir / "manifest.json", state_manifest)
            arrays = _derive_arrays(rows, schedule, well)
            if SAVE_FULL_TIMESERIES and arrays:
                if stage_only:
                    _save_npz(root / "phase" / phase / f"{ablation}_{phase}_replay.npz", arrays)
                else:
                    _save_npz(root / "full" / f"{ablation}_full36.npz", arrays)
                    _save_phase_cuts(arrays, root, ablation, "full")
                    if environment["pre_rows"]:
                        _save_npz(output / "pregrasp_timeseries.npz",
                                  base._pack(environment["pre_rows"]))
            metrics = _phase_metrics(arrays, schedule,
                                     run_status="complete" if completed else "partial")
            metrics.update(ablation=ablation, configuration=ABLATION_NAMES[ablation],
                           run_mode=mode, phase_to_run=phase if stage_only else None,
                           seed=SEED, model_hash=_sha(base.XML_PATH),
                           checkpoint_source=checkpoint_source,
                           control_version=CONTROL_VERSION,
                           theory_interface_note=(
                               "G2-G5 linear power-dual local admittance, exact SO(3) local EEF P/D, "
                               "current kinematic snapshot and causal completed Observer packets."))
            metric_dir = root / "metrics" / ablation
            if stage_only:
                metric_dir = root / "metrics" / f"{ablation}_{phase}_phase"
            _write_json(metric_dir / "phase_metrics.json", metrics)
            (metric_dir / "phase_metrics.md").write_text(
                base.write_phase_metrics_markdown(metrics, metric_dir, f"{ablation}_{mode}", completed),
                encoding="utf-8")
            return metrics, _summary_rows(ablation, metrics, mode,
                                          "complete" if completed else "partial")
        except BaseException as exc:
            run_error = repr(exc)
            _write_json(output / "failure.json", dict(error=run_error,
                                                       traceback=traceback.format_exc(),
                                                       physical_steps=environment["steps"],
                                                       logged_steps=len(rows)))
            raise
        finally:
            status = "complete" if completed else "failure" if run_error else "partial"
            _write_json(output / "run_status.json", dict(
                status=status, run_mode=mode, ablation=ablation,
                planned_global_interval=[run_begin, run_end],
                final_global_index=environment["global_index"],
                physical_steps=environment["steps"], logged_closed_loop_samples=len(rows),
                pregrasp_samples=len(environment["pre_rows"]),
                exit_reason=("completed" if completed else "error" if run_error
                             else "smoke_step_limit" if max_steps is not None else "stopped_early"),
                error=run_error,
                safety=(dict(runtime.safety) if runtime is not None else None),
                model_source_hash=_sha(base.XML_PATH), seed=SEED,
                disturbance_table_id=(_disturbance_table_id(schedule) if schedule is not None else None)))
            if runtime is not None:
                try:
                    _save_npz(output / "terminal_state.npz", dict(
                        qpos=runtime.data.qpos, qvel=runtime.data.qvel,
                        qacc_warmstart=runtime.data.qacc_warmstart,
                        ctrl=runtime.data.ctrl, time=np.asarray(runtime.data.time)))
                except Exception:
                    pass
            if environment.get("env") is not None:
                try:
                    environment["env"].close()
                except Exception:
                    pass

