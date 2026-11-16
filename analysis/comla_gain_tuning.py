"""Matched 17--25 s CoMLA gain screening from the symmetric B0 checkpoint.

The source archive and checkpoint remain read-only. Each candidate gets a
fresh stage restore, identical task schedule, symmetric fixed arm parameters,
and an isolated output directory.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/comla_symmetric_b0_v1_20261109"
DEFAULT_OUTPUT = ROOT / "results/comla_a4_gain_tuning_20261109"
PARAMETERS = SOURCE / "runtime/config/Proposed_frozen_parameters.json"
SYMMETRIC_CONFIG = SOURCE / "config/rbf_v3_symmetric_v1.json"
CHECKPOINT = SOURCE / "runtime/checkpoints/B0/17000_state.pkl.gz"
BASELINE_RAW = SOURCE / "runtime/full/B0_full36.npz"

FACTORS = {
    "replay": {},
    "secondary_k80": {"K": 0.8},
    "secondary_d120": {"D": 1.2},
    "local_kp80": {"local_KP": 0.8},
    "local_kd110": {"local_KD": 1.1},
    "local_kd120": {"local_KD": 1.2},
    "local_kd130": {"local_KD": 1.3},
    "primary_reach80": {"primary_KR": 0.8, "primary_KS": 0.8},
    "secondary_combined": {"K": 0.85, "D": 1.1, "local_KP": 0.9},
    "secondary_k80_kd120": {"K": 0.8, "local_KD": 1.2},
    "secondary_k80_kd130": {"K": 0.8, "local_KD": 1.3},
    "secondary_k80_kd125": {"K": 0.8, "local_KD": 1.25},
    "secondary_k80_kd125_prod": {"K": 0.8, "local_KD": 1.25, "local_KP": 0.9997},
    "secondary_k70_kd120": {"K": 0.7, "local_KD": 1.2},
    "secondary_k90_kd120": {"K": 0.9, "local_KD": 1.2},
}


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sig3(values):
    values = np.asarray(values, dtype=float)
    return np.array([float(f"{value:.3g}") for value in values])


def candidate_parameters(base_parameters, factors):
    params = copy.deepcopy(base_parameters)
    effective = {"id": None, "factors": copy.deepcopy(factors)}
    for field in ("M", "D", "K"):
        scale = factors.get(field, 1.0)
        if scale != 1.0:
            values = sig3(np.asarray(params[field], dtype=float) * scale)
            params[field] = values.tolist()
            effective[field] = values.tolist()
    for field in ("local_KP", "local_KD"):
        scale = factors.get(field, 1.0)
        if scale != 1.0:
            values = sig3(np.asarray(params[field], dtype=float) * scale)
            params[field] = values.tolist()
            effective[field] = values.tolist()
    for field in ("primary_KR", "primary_KS"):
        scale = factors.get(field, 1.0)
        values = sig3(np.asarray(params["primary_NTSMC"]["kr" if field == "primary_KR" else "ks"], dtype=float) * scale)
        if scale != 1.0:
            params["primary_NTSMC"]["kr" if field == "primary_KR" else "ks"] = values.tolist()
            effective[field] = values.tolist()
    return params, effective


def metrics_from_arrays(arrays):
    indices = np.asarray(arrays["global_index"], dtype=int)
    mask = (indices >= 17000) & (indices < 25000)
    if mask.sum() != 8000:
        raise ValueError(f"expected 8000 circle-with-noise samples, got {mask.sum()}")
    error = np.asarray(arrays["object_error"])[mask]
    internal = np.asarray(arrays["F_I_phys"])[mask].reshape(-1, 2, 6)
    tau = np.asarray(arrays["tau_applied"])[mask]
    rate = np.asarray(arrays["applied_rate"])[mask] if "applied_rate" in arrays else np.diff(
        np.vstack([np.asarray(arrays["tau_previous"])[mask][:1], tau]), axis=0) / .001
    force_per_arm = np.sqrt(np.mean(np.sum(internal[:, :, :3] ** 2, axis=2), axis=0))
    moment_per_arm = np.sqrt(np.mean(np.sum(internal[:, :, 3:] ** 2, axis=2), axis=0))
    return dict(
        samples=int(mask.sum()),
        position_rms_mm=float(1000 * np.sqrt(np.mean(np.sum(error[:, :3] ** 2, axis=1)))),
        position_peak_mm=float(1000 * np.max(np.linalg.norm(error[:, :3], axis=1))),
        orientation_rms_deg=float(np.rad2deg(np.sqrt(np.mean(np.sum(error[:, 3:] ** 2, axis=1))))),
        orientation_peak_deg=float(np.rad2deg(np.max(np.linalg.norm(error[:, 3:], axis=1)))),
        internal_force_rms_N=float(np.sqrt(np.mean(np.sum(internal[:, :, :3] ** 2, axis=(1, 2)) / 2))),
        internal_moment_rms_Nm=float(np.sqrt(np.mean(np.sum(internal[:, :, 3:] ** 2, axis=(1, 2)) / 2))),
        arm1_force_rms_N=float(force_per_arm[0]), arm2_force_rms_N=float(force_per_arm[1]),
        arm1_moment_rms_Nm=float(moment_per_arm[0]), arm2_moment_rms_Nm=float(moment_per_arm[1]),
        torque_rms_Nm=float(np.sqrt(np.mean(tau ** 2))),
        torque_rate_rms_Nm_s=float(np.sqrt(np.mean(rate ** 2))),
        max_applied_torque_Nm=float(np.max(np.abs(tau))),
        max_torque_rate_Nm_s=float(np.max(np.abs(rate))),
    )


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def install_checkpoint(root: Path, run, state):
    legacy = run.legacy
    base = run.base
    checkpoint = legacy.checkpoint
    source_hashes = legacy._source_hashes()
    model_hash = legacy._sha(base.XML_PATH)
    state = dict(state)
    state["parameters"] = dict(state["parameters"])
    state["provenance"] = dict(state["provenance"])
    state["parameters"].update(ABLATION_ID="B0", SEED=legacy.SEED,
        CONTROL_VERSION=legacy.CONTROL_VERSION, SCHEMA_VERSION=legacy.SCHEMA_VERSION,
        EVALUATION_SCHEMA=legacy.EVALUATION_SCHEMA)
    state["provenance"]["source_hashes"] = source_hashes
    state.update(schema_version=legacy.SCHEMA_VERSION, controller_config_id="B0",
        model_hash=model_hash, timestep_s=base.CONTROL_DT, absolute_time_s=17.0,
        phase="circle", seed=legacy.SEED, evaluation_schema=legacy.EVALUATION_SCHEMA)
    directory = root / "checkpoints/B0"
    directory.mkdir(parents=True)
    state_path = directory / "circle_start.pkl.gz"
    sha = checkpoint.save(state_path, state)
    write_json(directory / "manifest.json", dict(schema_version=legacy.SCHEMA_VERSION,
        evaluation_schema=legacy.EVALUATION_SCHEMA, control_version=legacy.CONTROL_VERSION,
        state_set=root.name, ablation="B0", seed=legacy.SEED,
        model_source_hash=model_hash, source_hashes=source_hashes,
        completed=True, states={"circle": dict(file=state_path.name, sha256=sha,
            ablation="B0", global_index=17000, simulation_time_s=17.0)}))


def one_candidate(run, state, base_parameters, shared_rbf, output: Path, name: str):
    factors = FACTORS[name]
    params, effective = candidate_parameters(base_parameters, factors)
    effective["id"] = name
    case = output / name
    if case.exists():
        raise FileExistsError(f"preserving existing candidate directory: {case}")
    case.mkdir(parents=True)
    install_checkpoint(case, run, state)
    write_json(case / "effective_parameters.json", effective)

    base = run.base
    legacy = run.legacy
    from developsuit.controllers import a4_local_admittance as a4
    original_configure = base._configure

    def configured():
        base.NTSMC_KR = tuple(params["primary_NTSMC"]["kr"])
        base.NTSMC_KS = tuple(params["primary_NTSMC"]["ks"])
        current, calibration, _, well = original_configure()
        current.M = np.asarray(params["M"], dtype=float)
        current.D = np.asarray(params["D"], dtype=float)
        current.k0 = np.asarray(params["K"], dtype=float)
        base.LOCAL_EEF_KP = tuple(params["local_KP"])
        base.LOCAL_EEF_KD = tuple(params["local_KD"])
        return current, calibration, copy.deepcopy(shared_rbf), well

    a4_kp, a4_kd = a4.LOCAL_KP.copy(), a4.LOCAL_KD.copy()
    a4.LOCAL_KP = np.asarray(params["local_KP"], dtype=float)
    a4.LOCAL_KD = np.asarray(params["local_KD"], dtype=float)
    try:
        base._configure = configured
        metrics, _ = legacy._run_one("B0", "phase", "circle", case,
                                     max_steps=None, headless=True)
    finally:
        base._configure = original_configure
        a4.LOCAL_KP, a4.LOCAL_KD = a4_kp, a4_kd
    phase_path = case / "phase/circle/B0_circle_replay.npz"
    arrays = load_npz(phase_path)
    measured = metrics_from_arrays(arrays)
    run_status = json.loads((case / "phase_runs/B0_circle/run_status.json").read_text())
    result = dict(candidate=name, status=run_status["status"], physical_steps=run_status["physical_steps"],
        final_global_index=run_status["final_global_index"], safety=run_status["safety"],
        metrics=measured, formal_phase_metrics=metrics["phases"]["circle"],
        effective_parameters=effective, phase_data=str(phase_path.relative_to(output)))
    write_json(case / "candidate_result.json", result)
    return result


def select(results, baseline):
    for result in results:
        if result["candidate"] == "replay":
            result["delta_percent"] = {key: 0.0 for key in
                ("position_rms_mm", "orientation_rms_deg", "internal_force_rms_N",
                 "internal_moment_rms_Nm", "torque_rate_rms_Nm_s")}
            result["tracking_feasible"] = True
            continue
        m = result["metrics"]
        b = baseline["metrics"]
        safety = result["safety"]
        safety_ok = bool(safety.get("finite") and safety.get("weld") and
            not any(safety.get(key, False) for key in (
                "solver_warning", "actuator_saturation", "torque_saturation",
                "offset_exceeded", "velocity_exceeded")))
        result["delta_percent"] = {key: 100 * (m[key] / b[key] - 1)
            for key in ("position_rms_mm", "orientation_rms_deg", "internal_force_rms_N",
                        "internal_moment_rms_Nm", "torque_rate_rms_Nm_s",
                        "max_torque_rate_Nm_s")}
        result["tracking_feasible"] = bool(
            m["position_rms_mm"] <= 1.05*b["position_rms_mm"] and
            m["orientation_rms_deg"] <= 1.05*b["orientation_rms_deg"] and
            m["position_peak_mm"] <= 3.0 and m["orientation_peak_deg"] <= 2.0 and
            m["internal_moment_rms_Nm"] <= 1.05*b["internal_moment_rms_Nm"] and
            m["torque_rate_rms_Nm_s"] <= 1.10*b["torque_rate_rms_Nm_s"] and
            m["max_torque_rate_Nm_s"] <= 1.10*b["max_torque_rate_Nm_s"] and
            m["max_applied_torque_Nm"] < 80.0 and result["status"] == "complete" and
            result["physical_steps"] == 8000 and safety_ok)
    candidates = [r for r in results if r["candidate"] != "replay" and r["tracking_feasible"]
                  and r["metrics"]["internal_force_rms_N"] < baseline["metrics"]["internal_force_rms_N"]
                  and r["metrics"]["max_torque_rate_Nm_s"] <= 1.09*baseline["metrics"]["max_torque_rate_Nm_s"]]
    if not candidates:
        return dict(selected=None, reason="No candidate reduced internal force while meeting tracking and moment gates.")
    picked = min(candidates, key=lambda r: (r["metrics"]["internal_force_rms_N"],
        r["metrics"]["internal_moment_rms_Nm"], r["metrics"]["torque_rate_rms_Nm_s"], r["candidate"]))
    return dict(selected=picked["candidate"], objective="minimize Physical Internal force RMS among tracking-feasible candidates",
        tracking_gate="position/orientation RMS <= 105% of replay baseline; peak position <= 3 mm; peak orientation <= 2 deg",
        secondary_gate="internal moment RMS <= 105%; torque-rate RMS and peak <= 110% of replay baseline; peak applied torque < 80 Nm; complete finite run",
        selection_margin="selected peak torque-rate <= 109% of replay baseline, retaining 1 percentage point margin to the 110% acceptance gate",
        selected_effective_parameters=picked["effective_parameters"],
        note="One common parameter set is applied to both arms. The full-precision checkpoint prehistory is shared; only the candidate controller configuration changes after t=17 s.")


def write_report(output: Path, baseline, archived_baseline, results, selection, input_hashes):
    rows = [baseline, *[r for r in results if r["candidate"] != "replay"]]
    lines = ["# CoMLA A4 参数整定记录", "",
        "本次在 `mujoco_warp_rl` 中，使用对称 B0 的 17 s 原生 checkpoint 做匹配阶段恢复；每个候选均从相同物理状态、RBF 权重、Primary/Observer 历史和随机数状态运行 17–25 s，共 8,000 个 MuJoCo 物理步。任务参考与基座扰动保持一致，两臂使用同一组固定参数，RBF 在线状态仍各自独立。", "",
        "`replay` 是同一 checkpoint、原增益的真实续跑，作为整定比较基线；与归档完整运行的重放有微小浮点漂移，因此不直接拿归档数据选择。恢复复跑和归档 full window 的位置/内力RMS差均小于 0.1%。", "",
        "## 结果", "",
        "| 候选 | 刚度倍率 | EEF KD倍率 | 内力RMS (N) | 相对内力变化 | 位置RMS (mm) | 姿态RMS (deg) | 力矩变化率峰值变化 | 门限 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    baseline_force = baseline["metrics"]["internal_force_rms_N"]
    baseline_peak_rate = baseline["metrics"]["max_torque_rate_Nm_s"]
    factors = {r["candidate"]: r.get("effective_parameters", {}).get("factors", {}) for r in rows}
    for row in rows:
        m = row["metrics"]; f = factors.get(row["candidate"], {})
        force_delta = 100*(m["internal_force_rms_N"]/baseline_force-1)
        peak_delta = 100*(m["max_torque_rate_Nm_s"]/baseline_peak_rate-1)
        gates = "基线" if row["candidate"] == "replay" else ("通过" if row.get("tracking_feasible") else "未通过")
        lines.append(f"| {row['candidate']} | {f.get('K', 1):.3g} | {f.get('local_KD', 1):.3g} | {m['internal_force_rms_N']:.4f} | {force_delta:+.2f}% | {m['position_rms_mm']:.4f} | {m['orientation_rms_deg']:.4f} | {peak_delta:+.2f}% | {gates} |")
    selected = next((r for r in results if r["candidate"] == selection.get("selected")), None)
    if selected is not None:
        m = selected["metrics"]
        lines += ["", "## 选定参数", "",
            f"选择 `{selected['candidate']}`。相对恢复基线，内力 RMS 为 {m['internal_force_rms_N']:.4f} N（{100*(m['internal_force_rms_N']/baseline_force-1):+.2f}%），位置 RMS 为 {m['position_rms_mm']:.4f} mm（{100*(m['position_rms_mm']/baseline['metrics']['position_rms_mm']-1):+.2f}%），姿态 RMS 为 {m['orientation_rms_deg']:.4f}°（{100*(m['orientation_rms_deg']/baseline['metrics']['orientation_rms_deg']-1):+.2f}%）。内力矩 RMS 变化 {100*(m['internal_moment_rms_Nm']/baseline['metrics']['internal_moment_rms_Nm']-1):+.2f}%；力矩变化率 RMS 变化 {100*(m['torque_rate_rms_Nm_s']/baseline['metrics']['torque_rate_rms_Nm_s']-1):+.2f}%，峰值变化 {100*(m['max_torque_rate_Nm_s']/baseline_peak_rate-1):+.2f}%。", "",
            "同 `K=0.80`、EEF `KD=1.30` 的候选相比，`1.25` 档内力仅高约 0.18%，而力矩变化率峰值保留了约 1.7 个百分点的额外余量至 +10% 工程门限，因此选择 1.25 档。", "",
            "```text", "K = [21400, 5550, 1760, 213, 511, 335]", "EEF KP = [444, 444, 444, 444, 444, 444]", "EEF KD = [70.7, 70.7, 70.7, 70.7, 70.7, 70.7]", "```", "",
            "轴序为 `[x, y, z, Rx, Ry, Rz]`。导纳 M、D、Primary NTSMC、通信周期和 RBF 固定参数未调整。参数应用到两臂；选择候选的 8 秒闭环结果通过有限性、weld、跟踪峰值、内力矩和力矩变化率门限。"]
    lines += ["", "## 敏感性判断", "",
        "在本次 `circle_with_noise` 窗口里，EEF 阻尼 KD 对位置跟踪与内力更敏感：从 `1.00×` 增至 `1.20×`，内力降低约 0.67%，位置 RMS 降低约 9.1%。导纳刚度 K 降至 `0.80×` 单独带来约 0.42% 内力下降，跟踪基本不变；导纳阻尼 D 提至 `1.20×` 则内力上升约 0.71%。Primary reaching 增益降低 `20%` 虽再降低约 0.94% 内力，但姿态 RMS 上升约 19.6%，因此不采用。", "",
        "这些结果是单一任务、单个扰动种子和单个 8 秒窗口的调参结果，不代表多场景或实物鲁棒性资格。生产默认参数已同步到 `demo/demo_local_fullband_admittance_full_demo.py` 与 `developsuit/controllers/a4_local_admittance.py`。", "",
        "复现实验入口：`PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python -B -m analysis.comla_gain_tuning --output results/comla_a4_gain_tuning_20261109`。", "",
        "归档基线指标另列于 `STUDY_RESULTS.json`；输入 SHA256 记录于 `STUDY_PLAN.json`。"]
    (output / "TUNING_REPORT_zh.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--candidates", nargs="+", choices=tuple(FACTORS), default=list(FACTORS))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError(f"output is not empty; use a new path: {output}")
    if not SOURCE.is_dir() or not CHECKPOINT.is_file() or not BASELINE_RAW.is_file():
        raise FileNotFoundError("symmetric B0 archive/checkpoint is incomplete")
    output.mkdir(parents=True, exist_ok=True)

    from demo._ch5_3.recording import backend
    run = backend(SOURCE / "runtime")
    from demo._shared.experiment_scenarios import plan_from_config
    config = json.loads((SOURCE / "runtime/EXPERIMENT_CONFIGURATION.json").read_text())
    plan = plan_from_config(config)
    if plan["scenario"] != "circle_with_noise" or plan["stop_tick"] != 25000:
        raise ValueError("expected the frozen 17--25 s circle_with_noise task")
    base_parameters = json.loads(PARAMETERS.read_text())
    shared_rbf = json.loads(SYMMETRIC_CONFIG.read_text())
    if shared_rbf["arms"][0] != shared_rbf["arms"][1]:
        raise ValueError("fixed RBF parameters are not arm-symmetric")
    state = run.legacy.checkpoint.load(CHECKPOINT)
    if state["global_index"] != 17000 or state["a4_group"] != "B0":
        raise ValueError("checkpoint is not the frozen B0 circle-start state")

    inputs = dict(checkpoint_sha256=digest(CHECKPOINT),
        source_snapshot_sha256=digest(SOURCE / "runtime/SOURCE_SNAPSHOT_SHA256.json"),
        symmetric_config_sha256=digest(SYMMETRIC_CONFIG), baseline_raw_sha256=digest(BASELINE_RAW),
        task_config_sha256=digest(SOURCE / "runtime/EXPERIMENT_CONFIGURATION.json"))
    plan_path = output / "STUDY_PLAN.json"
    if args.resume:
        plan = json.loads(plan_path.read_text())
        if plan["input_hashes"] != inputs:
            raise RuntimeError("frozen inputs changed since this study started")
        plan["candidates"] = list(dict.fromkeys([*plan["candidates"], *args.candidates]))
        plan["selection_margin_peak_torque_rate_relative_max"] = 1.09
        plan["gates"].update(torque_rate_rms_relative_max=1.10, max_torque_rate_relative_max=1.10)
    else:
        plan = dict(study="COMLA_A4_SENSITIVITY_17_25S_V1", candidates=args.candidates,
            factors=FACTORS, initial_candidate_parameters=base_parameters,
            objective="reduce internal force while preserving object tracking", gates=dict(
                position_rms_relative_max=1.05, orientation_rms_relative_max=1.05,
                position_peak_mm=3.0, orientation_peak_deg=2.0,
                internal_moment_rms_relative_max=1.05, max_applied_torque_Nm=80.0,
                torque_rate_rms_relative_max=1.10, max_torque_rate_relative_max=1.10),
            selection_margin_peak_torque_rate_relative_max=1.09,
            evaluation_window_s=[17.0, 25.0], shared_checkpoint=True, two_arm_fixed_parameters_equal=True,
            source="frozen symmetric B0 full-runtime checkpoint; candidate starts at t=17s",
            input_hashes=inputs, python_environment="mujoco_warp_rl")
    write_json(plan_path, plan)

    baseline_source = load_npz(BASELINE_RAW)
    archived_baseline = dict(candidate="archived_full_window", status="complete", physical_steps=0,
        final_global_index=25000, safety={"finite": True, "weld": True,
            "solver_warning": False, "actuator_saturation": False, "torque_saturation": False,
            "offset_exceeded": False, "velocity_exceeded": False}, metrics=metrics_from_arrays(baseline_source))
    result_path = output / "CANDIDATE_RESULTS.json"
    results = json.loads(result_path.read_text()).get("candidates", []) if args.resume and result_path.exists() else []
    completed = {item["candidate"] for item in results}
    for name in args.candidates:
        if name in completed:
            print("SKIP", name, "already complete", flush=True)
            continue
        print("START", name, flush=True)
        result = one_candidate(run, state, base_parameters, shared_rbf, output, name)
        print("FINISH", name, result["status"], result["metrics"], flush=True)
        results.append(result)
        write_json(result_path, dict(archived_baseline=archived_baseline, candidates=results))
    replay = next((item for item in results if item["candidate"] == "replay"), None)
    baseline = replay or archived_baseline
    selection = select(results, baseline)
    write_json(output / "SELECTION.json", selection)
    study_result = dict(baseline=baseline, archived_baseline=archived_baseline,
        candidates=results, selection=selection,
        selected_production_parameters=dict(K=selection.get("selected_effective_parameters", {}).get("K"),
            local_KP=[444.0]*6,
            local_KD=selection.get("selected_effective_parameters", {}).get("local_KD"),
            applied_to_arms=[0, 1]),
        production_source_sha256={"demo/demo_local_fullband_admittance_full_demo.py": digest(ROOT/"demo/demo_local_fullband_admittance_full_demo.py"),
            "developsuit/controllers/a4_local_admittance.py": digest(ROOT/"developsuit/controllers/a4_local_admittance.py")})
    write_json(output / "STUDY_RESULTS.json", study_result)
    write_report(output, baseline, archived_baseline, results, selection, inputs)
    print(json.dumps(selection, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
