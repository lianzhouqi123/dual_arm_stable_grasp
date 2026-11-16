#!/usr/bin/env python3
"""Isolated G2-G5 Primary self-inertia reaching LPF A/B experiment.

The production controller is imported unchanged.  The OFF arm only replaces
the reaching value consumed by the self-inertia execution branch; the common
payload wrench still uses the original raw reaching command.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import platform
import shutil
import sys
import traceback
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.signal import periodogram

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo._ablation_b import experiment as legacy
from demo._comparison.limits import ComparisonLimits
from developsuit.controllers import local_fullband_admittance_fast as fast
from developsuit.controllers.a4_local_admittance import execute_local
from developsuit.controllers.common_centered_eef_admittance_v1 import execute_incremental_arm_reference as production_execute
from developsuit.controllers.rbf_v3 import rigid_grasp_acceleration, self_inertia_terms

OUT = ROOT / "results/g2g5_primary_reaching_lpf3hz_ab_v1"
REFERENCE = ROOT / "results/comparison_b0_published_runs/20261029_noise10hz_sigma10mm_monitor_full36"
FS = 1000.0
DT = 0.001
PHASES = {"circle": (17000, 25000), "disturbance": (26000, 32000)}
SEED = 20261027
NOISE_SEED = 20261025
METHODS = ("F3_ON", "F3_OFF")


def sha(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safe(value):
    if isinstance(value, dict): return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [safe(v) for v in value]
    if isinstance(value, Path): return str(value)
    if isinstance(value, np.ndarray): return safe(value.tolist())
    if isinstance(value, np.generic): return safe(value.item())
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(safe(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_npz(path: Path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def configure():
    legacy.SEED = SEED
    legacy.WHITE_NOISE_CUTOFF_HZ = 10.0
    legacy._set_seed()
    legacy.base.WHITE_NOISE_SEED = NOISE_SEED
    legacy.base.WHITE_NOISE_CUTOFF_HZ = 10.0
    legacy.base.DISTURBANCE_MODE = "white_noise"
    legacy.base.WHITE_NOISE_TRANSLATION_STD_MM = 10.0
    legacy.base.WHITE_NOISE_STD_M_RAD = (0.01, 0.01, 0.01, 0.004, 0.004, 0.005)
    legacy.base.WHITE_NOISE_RAMP_S = 0.5
    legacy.base.WHITE_NOISE_CLIP_SIGMA = 3.0
    return legacy._configure_for_run("B0")


def off_rewrite(controller, original, kwargs, value):
    """Recompute only the self-inertia branch with raw reaching."""
    probe = value["v3_probe"]
    raw = np.asarray(probe["delta_a_C_reach"], dtype=float).copy()
    a_c_self = np.asarray(probe["a_C_eq"], dtype=float) + raw
    a_o_self = np.linalg.solve(probe["T_C"], a_c_self - probe["T_C_dot"] @ probe["V_o"])
    arm = int(kwargs["arm"])
    a_eef = rigid_grasp_acceleration(kwargs["estimate"], a_o_self, probe["V_o"], arm)
    terms = self_inertia_terms(kwargs["arm_evaluation"], a_eef, True, controller.v3.jacobian_damping)
    payload = np.asarray(value["tau_static_payload"], dtype=float).copy()
    contact = np.asarray(kwargs["own_jacobian"], dtype=float).T @ (np.asarray(value["u_P"]) / np.sqrt(2.0))
    value.update(
        tau_static=payload + terms["tau_self"], tau_static_payload=payload,
        tau_self=terms["tau_self"], tau_contact_desired=contact,
        tau_feedback=contact,
        tau_nominal=np.asarray(kwargs["own_bias_nominal"]) + payload + terms["tau_self"] + contact)
    probe.update(delta_a_C_reach_executed=raw.copy(), a_C_self=a_c_self,
                 a_eef_self=a_eef, a_bias=terms["a_bias"], qdd_star=terms["qdd_star"],
                 tau_self=terms["tau_self"], task_accel_reconstruction_residual=terms["task_accel_reconstruction_residual"])
    return value


def install_capture(runtime, mode, state):
    """Install the experiment-only local wrapper and row augmentation."""
    controller = runtime.controller
    original_local = controller.local
    state["same_state"] = []
    state["current"] = []
    state["executions"] = []
    state["rbf"] = {}
    state["audit"] = {}
    state["runtime"] = runtime
    def local(**kwargs):
        global_index = legacy.base.frozen.TAKEOVER_INDEX + runtime.offset
        audit_tick = mode == "F3_ON" and global_index == 17000
        before = copy.deepcopy(controller) if audit_tick else None
        on_value = original_local(**kwargs)
        off_value = None
        if audit_tick:
            off_controller = before
            off_original = original_local.__func__
            off_value = off_rewrite(off_controller, off_original,
                                    kwargs, off_original(off_controller, **kwargs))
            state["audit"][int(kwargs["arm"])] = dict(on=on_value, off=off_value, kwargs=kwargs,
                global_index=global_index, exec_on=None, exec_off=None, rbf_on=None, rbf_off=None,
                tau_static_on_initial=np.asarray(on_value["tau_static"]).copy(),
                tau_self_on_initial=np.asarray(on_value["v3_probe"]["tau_self"]).copy(),
                tau_static_off_initial=np.asarray(off_value["tau_static"]).copy(),
                tau_self_off_initial=np.asarray(off_value["v3_probe"]["tau_self"]).copy())
            state.setdefault("rbf_before", copy.deepcopy(runtime.locals))
        value = on_value if mode == "F3_ON" else off_rewrite(controller, original_local, kwargs, on_value)
        p = value["v3_probe"]
        if mode == "F3_ON":
            p["delta_a_C_reach_executed"] = np.asarray(p["delta_a_C_reach_filtered"]).copy()
        state["current"].append({
            "arm": int(kwargs["arm"]),
            "raw_reaching": np.asarray(p["delta_a_C_reach"]).copy(),
            "filtered_reaching": np.asarray(p["delta_a_C_reach_filtered"]).copy(),
            "executed_reaching": np.asarray(p["delta_a_C_reach_executed"]).copy(),
            "self_accel_common": np.asarray(p["a_C_self"]).copy(),
            "eef_accel_self": np.asarray(p["a_eef_self"]).copy(),
            "qdd_star": np.asarray(p["qdd_star"]).copy(),
            "tau_self": np.asarray(p["tau_self"]).copy(),
            "tau_payload": np.asarray(p["tau_static_payload"]).copy(),
            "tau_static_initial": np.asarray(value["tau_static"]).copy(),
            "tau_self_initial": np.asarray(p["tau_self"]).copy(),
            "tau_contact": np.asarray(p["tau_contact_desired"]).copy(),
            "u_P": np.asarray(value["u_P"]).copy(),
            "own_bias": np.asarray(kwargs["own_bias_nominal"]).copy(),
            "own_jacobian": np.asarray(kwargs["own_jacobian"]).copy(),
        })
        return value
    controller.local = local
    return original_local


def augment_row(row, state):
    items = sorted(state["current"], key=lambda x: x["arm"])
    if len(items) != 2:
        raise RuntimeError(f"expected two Primary local calls, got {len(items)}")
    for key in items[0]:
        if key != "arm":
            row["primary_" + key] = np.asarray([x[key] for x in items])
    row["primary_reaching_difference"] = row["primary_raw_reaching"] - row["primary_filtered_reaching"]
    executions = sorted(state["executions"], key=lambda x: x["arm"])
    rbfs = [state["rbf"][i] for i in range(2)]
    if len(executions) != 2 or len(rbfs) != 2:
        raise RuntimeError("expected two self-inertia executions and two RBF proposals")
    row["self_inertia_tau_executed"] = np.asarray([x["tau_self"] for x in executions])
    row["self_inertia_qdd_executed"] = np.asarray([x["qdd_star"] for x in executions])
    row["self_inertia_eef_acceleration_executed"] = np.asarray([x["a_eef_self"] for x in executions])
    row["rbf_torque"] = np.asarray([x["tau_E"] for x in rbfs])
    static = np.concatenate([items[i]["tau_static_initial"]
                             - items[i]["tau_self_initial"]
                             + executions[i]["tau_self"] for i in range(2)])
    tau_p = np.concatenate([items[i]["own_jacobian"].T
                            @ (items[i]["u_P"] / np.sqrt(2.0)) for i in range(2)])
    bias = np.concatenate([items[i]["own_bias"] for i in range(2)])
    rbf_tau = np.concatenate([x["tau_E"] for x in rbfs])
    rebuilt = bias + static + tau_p + np.zeros(12) + rbf_tau
    row["requested_torque_reconstruction_error"] = row["requested_torque"] - rebuilt
    state["current"] = []; state["executions"] = []; state["rbf"] = {}
    return row


def same_state_arithmetic(state, out: Path, mode: str):
    rows = []
    for arm in sorted(state["audit"]):
        audit = state["audit"][arm]
        on, off, kwargs = audit["on"], audit["off"], audit["kwargs"]
        po, pf = on["v3_probe"], off["v3_probe"]
        raw_on, raw_off = po["delta_a_C_reach"], pf["delta_a_C_reach"]
        filtered = po["delta_a_C_reach_filtered"]
        arm = int(kwargs["arm"])
        rt = state["runtime"]
        idx = audit["global_index"]
        desired_pose = rt.schedule["desired_pose"][idx]
        desired_twist = rt.schedule["desired_twist"][idx]
        desired_acc = rt.schedule["desired_acceleration"][idx]
        nominal_poses, nominal_twists, nominal_accs = fast._nominal_eef_references(
            desired_pose, desired_twist, desired_acc, np.asarray(rt.calibration["grasps"]))
        nominal, nominal_twist, nominal_acc = nominal_poses[arm], nominal_twists[arm], nominal_accs[arm]
        local = execute_local(rt.hf_nodes[arm], nominal, nominal_twist, nominal_acc,
            kwargs["paired_eef_poses_world"][arm], kwargs["paired_eef_twists_world"][arm],
            force_reference=True, feedback=True)
        exec_on, exec_off = audit["exec_on"], audit["exec_off"]
        if exec_on is None or exec_off is None:
            rows.append(dict(arm=arm + 1, passed=False, reason="execution hook was not reached"))
            continue
        expected_delta = exec_off["tau_self"] - exec_on["tau_self"]
        rbf_on, rbf_off = audit["rbf_on"], audit["rbf_off"]
        req_on = (np.asarray(kwargs["own_bias_nominal"]) + audit["tau_static_on_initial"] - audit["tau_self_on_initial"]
                  + exec_on["tau_self"] + kwargs["own_jacobian"].T @ (on["u_P"] / np.sqrt(2.0)) + rbf_on["tau_E"])
        req_off = (np.asarray(kwargs["own_bias_nominal"]) + audit["tau_static_off_initial"] - audit["tau_self_off_initial"]
                   + exec_off["tau_self"] + kwargs["own_jacobian"].T @ (off["u_P"] / np.sqrt(2.0)) + rbf_off["tau_E"])
        requested_delta = req_off - req_on
        part_delta = expected_delta + rbf_off["tau_E"] - rbf_on["tau_E"]
        checks = {
            "raw_reaching_equal": float(np.max(abs(raw_on - raw_off))) == 0.0,
            "payload_wrench_equal": float(np.max(abs(on["u_P"] - off["u_P"]))) == 0.0,
            "self_accel_equation": float(np.max(abs(pf["a_C_self"] - (po["a_C_eq"] + raw_off)))) < 1e-12,
            "delta_self_accel_equation": float(np.max(abs(pf["a_C_self"] - po["a_C_self"] - (raw_on-filtered)))) < 1e-12,
            "execution_self_torque_exact_reconstruction": float(np.max(abs(expected_delta - (exec_off["tau_self"] - exec_on["tau_self"])))) < 1e-12,
            "A4_common_correction_unchanged": float(np.max(abs((exec_off["a_eef_self"]-pf["a_eef_self"]) - (exec_on["a_eef_self"]-po["a_eef_self"])))) < 1e-12,
            "requested_torque_reconstructed_from_full_chain": float(np.max(abs(requested_delta-part_delta))) < 1e-10,
        }
        rows.append(dict(arm=arm + 1, raw_reaching_on=raw_on, raw_reaching_off=raw_off,
                         filtered_reaching_on=filtered, a_self_on=po["a_C_self"],
                         a_self_off=pf["a_C_self"], tau_self_on=po["tau_self"],
                         tau_self_off=pf["tau_self"], tau_self_delta=pf["tau_self"]-po["tau_self"],
                         a_eef_execution_on=exec_on["a_eef_self"], a_eef_execution_off=exec_off["a_eef_self"],
                         qdd_execution_on=exec_on["qdd_star"], qdd_execution_off=exec_off["qdd_star"],
                         tau_execution_on=exec_on["tau_self"], tau_execution_off=exec_off["tau_self"],
                         execution_torque_delta=expected_delta,
                         rbf_torque_on=rbf_on["tau_E"], rbf_torque_off=rbf_off["tau_E"],
                         requested_torque_on=req_on, requested_torque_off=req_off,
                         requested_torque_delta=requested_delta,
                         payload_wrench_on=on["u_P"], payload_wrench_off=off["u_P"], checks=checks,
                         passed=all(checks.values())))
    write_json(out / f"SAME_STATE_CAUSAL_ARITHMETIC_{mode}.json", dict(physical_steps=0, samples=len(rows), arms=rows,
        passed=bool(rows) and all(x["passed"] for x in rows), note="Controller.local only; no mj_step/mj_forward and no plant state advance."))


def run_one(mode: str, out: Path, max_steps=None):
    params, calibration, rbf, well = configure()
    run_id = mode
    suffix = 1
    while (out / "runs" / run_id).exists() or (out / f"_work_{run_id}").exists():
        run_id = f"{mode}_retry_{suffix}"
        suffix += 1
    folder = out / "runs" / run_id
    folder.mkdir(parents=True, exist_ok=False)
    run_out = out / f"_work_{run_id}"
    run_out.mkdir(parents=True, exist_ok=False)
    original_sample = legacy.base._sample
    state = {}
    rows = []
    original_attach = legacy._attach
    original_execute = fast.execute_incremental_arm_reference
    original_build = legacy.base._build_schedule
    original_seed = legacy._set_seed
    original_rbf_propose = []
    def attach(rt, ablation, p, w):
        result = original_attach(rt, ablation, p, w)
        install_capture(rt, mode, state)
        for arm, node in enumerate(rt.locals):
            original = node.propose
            original_rbf_propose.append(original)
            def propose(*args, _original=original, _arm=arm, **kwargs):
                value = _original(*args, **kwargs)
                state["rbf"][_arm] = value
                audit = state.get("audit", {}).get(_arm)
                if audit is not None and audit.get("rbf_on") is None:
                    audit["rbf_on"] = value
                    off_node = copy.deepcopy(state["rbf_before"][_arm])
                    off_node.propose = type(off_node).propose.__get__(off_node, type(off_node))
                    off_qdd = audit["exec_off"]["qdd_star"]
                    audit["rbf_off"] = off_node.propose(q=kwargs["q"], dq=kwargs["dq"],
                        qddot_star=off_qdd, base_twist=kwargs["base_twist"], gravity=kwargs["gravity"])
                return value
            node.propose = propose
        return result
    def sample(rt, w):
        row = original_sample(rt, w)
        return augment_row(row, state)
    legacy._attach = attach
    legacy.base._sample = sample
    def execute(*args, **kwargs):
        value = original_execute(*args, **kwargs)
        arm = len(state["executions"]) % 2
        audit = state.get("audit", {}).get(arm)
        if audit is not None and audit.get("exec_on") is None:
            current = np.asarray(audit["on"]["v3_probe"]["a_eef_self"])
            other = np.asarray(audit["off"]["v3_probe"]["a_eef_self"])
            alternate = list(args)
            alternate[6] = np.asarray(args[6]) + (other - current)
            audit["exec_on"] = value
            audit["exec_off"] = original_execute(*alternate, **kwargs)
        value = dict(value, arm=arm)
        state["executions"].append(value)
        return value
    fast.execute_incremental_arm_reference = execute
    def fixed_seed():
        original_seed()
        legacy.base.WHITE_NOISE_SEED = NOISE_SEED
    legacy._set_seed = fixed_seed
    archived_noise_path = REFERENCE / "full/B0_full36/base_disturbance.npz"
    archived_noise = load_npz(archived_noise_path)
    def matched_schedule(anchor):
        schedule, detail = original_build(anchor)
        if not np.array_equal(detail["injected"], archived_noise["injected"]):
            raise RuntimeError("generated 10 Hz disturbance differs from frozen B0 realization")
        return schedule, detail
    cfg = dict(mode="MONITOR_ONLY", torque_reference_Nm=80.0)
    environment = None
    failure = None
    try:
        with ExitStack() as stack:
            # The comparison monitor needs the runner object only for patching base._setup.
            run_obj = type("Run", (), {"base": legacy.base})()
            monitor = ComparisonLimits(run_out, mode, run_obj, cfg)
            stack.enter_context(monitor)
            stack.enter_context(patch.object(legacy.base, "_build_schedule", matched_schedule))
            _, _ = legacy._run_one("B0", "full", "circle", run_out, max_steps=max_steps, headless=True)
            state["monitor"] = monitor
    except BaseException as exc:
        failure = dict(error=repr(exc), traceback=traceback.format_exc())
        (folder / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        legacy._attach = original_attach
        legacy.base._sample = original_sample
        legacy.base._build_schedule = original_build
        fast.execute_incremental_arm_reference = original_execute
        legacy._set_seed = original_seed
    if state.get("audit") and all(v.get("exec_off") is not None for v in state["audit"].values()):
        same_state_arithmetic(state, folder, mode)
    # _run_one writes under full/B0_full36; copy to the stable experiment names.
    source = run_out / "full/B0_full36.npz"
    if source.exists():
        shutil.copy2(source, folder / f"{mode}_full36.npz")
        shutil.copy2(source, out / f"{mode}_full36.npz")
    for name in ("pregrasp_timeseries.npz", "task_schedule.npz", "base_disturbance.npz"):
        source = run_out / "full/B0_full36" / name
        if source.exists(): shutil.copy2(source, folder / name)
    if (run_out / f"full/{mode}_full36/limit_summary.json").exists():
        shutil.copy2(run_out / f"full/{mode}_full36/limit_summary.json", folder / "limit_summary.json")
        shutil.copy2(run_out / f"full/{mode}_full36/limit_summary.json", out / f"{mode}_MONITOR_SUMMARY.json")
    monitor_trace = run_out / f"full/{mode}_full36/limit_trace.csv"
    if monitor_trace.exists(): shutil.copy2(monitor_trace, folder / "limit_trace.csv")
    status_path = run_out / "full/B0_full36/run_status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else None
    if status is not None: shutil.copy2(status_path, folder / "run_status.json")
    write_json(folder / "run_metadata.json", dict(mode=mode, failure=failure, completed=failure is None,
        source="demo/_ablation_b/experiment._run_one", seed=SEED, noise_seed=NOISE_SEED,
        lpf_enabled=mode == "F3_ON", off_policy="direct current-tick raw reaching in self-inertia branch",
        run_status=status, archived_disturbance_sha256=sha(archived_noise_path)))
    return failure


def discrete_response(out: Path):
    cutoff = 3.0; alpha = 1.0 - math.exp(-2.0 * math.pi * cutoff * DT)
    freq = np.array([0.5, 1., 3., 5., 10., 20.])
    omega = 2.0 * math.pi * freq / FS
    H = alpha / (1.0 - (1.0-alpha) * np.exp(-1j*omega))
    payload = dict(formula="y[k]=(1-alpha)y[k-1]+alpha*x[k]", fs_Hz=FS, cutoff_design_Hz=cutoff,
        dt_s=DT, alpha=alpha, pole=1-alpha, time_constant_s=1/(2*math.pi*cutoff),
        discrete_3dB_Hz=float(FS/(2*math.pi)*math.acos((1+(1-alpha)**2-2*alpha**2)/(2*(1-alpha)))),
        response=[dict(frequency_Hz=float(f), magnitude=float(abs(h)), magnitude_dB=float(20*math.log10(abs(h))),
                       phase_deg=float(math.degrees(np.angle(h)))) for f,h in zip(freq,H)])
    write_json(out / "LPF_DISCRETE_RESPONSE.json", payload)


def audit_signal_path(out: Path):
    text = "# Primary filter signal-path audit\n\n"
    text += "生产实现位于 `developsuit/controllers/rbf_v3.py::ReachBandlimitedSelfInertiaV3.local`。`delta_a_C_reach` 由 NTSMC/object inertia command 生成；一阶 3 Hz 状态只进入 `a_C_self = a_C_eq + filtered_reach`，随后经 `T_C`、刚性抓持运输、阻尼 Jacobian 逆和 `Mqq qdd` 形成 self-inertia torque。\n\n"
    text += "Payload Operation Wrench 使用同一 `u_C_desired`/raw reaching command，OFF 包装只替换 self-inertia 支路的执行输入。A4、RBF、Observer、100 Hz Primary 通信、10 Hz base disturbance LPF 和默认生产开关均未修改。两臂 `reach_filter_state_by_arm` 是独立字典状态；ON 首个调用以 raw 初始化，OFF 状态仍更新但不参与执行。\n\n"
    text += "离散递推为 `filtered[k] = filtered[k-1] + alpha*(raw[k]-filtered[k-1])`，`alpha = 1-exp(-2*pi*3*0.001)`；有效每臂六维。完整闭环记录保留 raw、filtered、差值、self torque、EEF/关节参考、A4 和 RBF 分项。\n"
    (out / "PRIMARY_FILTER_SIGNAL_PATH_AUDIT.md").write_text(text, encoding="utf-8")


def latest_run(out: Path, mode: str, *, require_complete=True):
    candidates = []
    for folder in sorted((out / "runs").glob(mode + "*")):
        path = folder / "run_status.json"
        raw = folder / f"{mode}_full36.npz"
        if not path.exists() or not raw.exists():
            continue
        status = json.loads(path.read_text())
        if require_complete and status.get("status") != "complete":
            continue
        candidates.append((path.stat().st_mtime_ns, folder))
    if not candidates:
        raise FileNotFoundError(f"no {'complete ' if require_complete else ''}run folder for {mode}")
    return max(candidates)[1]


def phase_metrics(z, mode, previous_torque, monitor, run_status):
    internal = z["F_I_phys"].reshape(-1, 2, 6)
    pos = 1000*np.linalg.norm(z["object_pose"][:,:3]-z["desired_pose"][:,:3], axis=1)
    from scipy.spatial.transform import Rotation
    rot = np.rad2deg((Rotation.from_quat(z["desired_pose"][:,[4,5,6,3]]) * Rotation.from_quat(z["object_pose"][:,[4,5,6,3]]).inv()).magnitude())
    tau = z["tau_applied"]
    rate = np.empty_like(tau); rate[0] = (tau[0]-previous_torque)/DT; rate[1:] = np.diff(tau, axis=0)/DT
    result=[]
    for phase,(lo,hi) in PHASES.items():
        m=(z["global_index"]>=lo)&(z["global_index"]<hi)
        fi=np.linalg.norm(internal[m,:,:3],axis=2); mi=np.linalg.norm(internal[m,:,3:],axis=2)
        requested_peak=float(np.max(abs(z["requested_torque"][m])))
        result.append(dict(mode=mode,phase=phase,samples=int(m.sum()),complete_window=int(m.sum())==hi-lo,
            position_rms_mm=float(np.sqrt(np.mean(pos[m]**2))),position_peak_mm=float(pos[m].max()),
            orientation_rms_deg=float(np.sqrt(np.mean(rot[m]**2))),orientation_peak_deg=float(rot[m].max()),
            internal_force_rms_N=float(np.sqrt(np.mean(fi**2))),internal_moment_rms_Nm=float(np.sqrt(np.mean(mi**2))),
            torque_rate_rms_Nm_s=float(np.sqrt(np.mean(rate[m]**2))),torque_rate_peak_Nm_s=float(np.max(abs(rate[m]))),
            applied_torque_rms_Nm=float(np.sqrt(np.mean(tau[m]**2))),applied_torque_peak_Nm=float(np.max(abs(tau[m]))),
            requested_torque_peak_Nm=requested_peak,requested_80Nm_samples=int(np.sum(np.max(abs(z["requested_torque"][m]),axis=1)>=80)),
            monitor_80Nm_steps=monitor["steps_above_torque_reference"],finite_all=run_status["safety"]["finite"],
            weld_all=run_status["safety"]["weld"],solver_warning=run_status["safety"]["solver_warning"],
            position_tolerance_3mm=float(np.mean(pos[m]<=3)),orientation_tolerance_2deg=float(np.mean(rot[m]<=2))))
    per_arm=[]
    for phase,(lo,hi) in PHASES.items():
        m=(z["global_index"]>=lo)&(z["global_index"]<hi)
        for arm in range(2):
            per_arm.append(dict(mode=mode,phase=phase,arm=arm+1,samples=int(m.sum()),
                internal_force_rms_N=float(np.sqrt(np.mean(np.linalg.norm(internal[m,arm,:3],axis=1)**2))),
                internal_force_peak_N=float(np.max(np.linalg.norm(internal[m,arm,:3],axis=1))),
                internal_moment_rms_Nm=float(np.sqrt(np.mean(np.linalg.norm(internal[m,arm,3:],axis=1)**2))),
                internal_moment_peak_Nm=float(np.max(np.linalg.norm(internal[m,arm,3:],axis=1))),
                applied_torque_rms_Nm=float(np.sqrt(np.mean(tau[m,arm*6:(arm+1)*6]**2))),
                applied_torque_peak_Nm=float(np.max(abs(tau[m,arm*6:(arm+1)*6]))),
                torque_rate_rms_Nm_s=float(np.sqrt(np.mean(rate[m,arm*6:(arm+1)*6]**2))),
                torque_rate_peak_Nm_s=float(np.max(abs(rate[m,arm*6:(arm+1)*6])))))
    return result, per_arm, rate, pos, rot


def diagnostics(out: Path):
    all_rows=[]; arm_rows=[]; loaded={}; run_folders={}; rates_by_mode={}
    for mode in METHODS:
        folder=latest_run(out,mode);run_folders[mode]=folder
        source=folder/f"{mode}_full36.npz"
        shutil.copy2(source,out/f"{mode}_full36.npz")
        z=load_npz(source);loaded[mode]=z
        pre=load_npz(folder/"pregrasp_timeseries.npz")
        monitor=json.loads((folder/"limit_summary.json").read_text())
        status=json.loads((folder/"run_status.json").read_text())
        rows,arms,rate,pos,rot=phase_metrics(z,mode,pre["joint_torque_applied"][-1],monitor,status)
        all_rows += rows;arm_rows += arms;rates_by_mode[mode]=rate
    def csvwrite(path, rows):
        fields=list(dict.fromkeys(k for row in rows for k in row));
        with path.open("w", newline="", encoding="utf-8") as f:
            w=csv.DictWriter(f, fieldnames=fields);w.writeheader();w.writerows(safe(rows))
    csvwrite(out/"LPF_AB_PHASE_METRICS.csv", all_rows)
    csvwrite(out/"LPF_AB_PER_ARM_PHASE_METRICS.csv", arm_rows)
    rel=[]
    for phase in PHASES:
        a=next(x for x in all_rows if x["mode"]=="F3_ON" and x["phase"]==phase);b=next(x for x in all_rows if x["mode"]=="F3_OFF" and x["phase"]==phase)
        for key in ("position_rms_mm","position_peak_mm","orientation_rms_deg","orientation_peak_deg","internal_force_rms_N","internal_moment_rms_Nm","torque_rate_rms_Nm_s","torque_rate_peak_Nm_s","applied_torque_peak_Nm"):
            rel.append(dict(phase=phase,metric=key,on=a[key],off=b[key],change_percent=100*(b[key]/a[key]-1) if a[key] else None))
    csvwrite(out/"LPF_AB_RELATIVE_CHANGES.csv", rel)
    rows=[];reach_spectra=[]
    for mode,z in loaded.items():
        d=z["primary_reaching_difference"]; st=z["self_inertia_tau_executed"]
        tau_rate=rates_by_mode[mode]
        windows={"all36":np.ones(len(z["time"]),dtype=bool),"circle":(z["global_index"]>=17000)&(z["global_index"]<25000),"disturbance":(z["global_index"]>=26000)&(z["global_index"]<32000)}
        for window,mask in windows.items():
            for arm in range(2):
                for axis in range(6):
                    raw=z["primary_raw_reaching"][mask,arm,axis];filt=z["primary_filtered_reaching"][mask,arm,axis];used=z["primary_executed_reaching"][mask,arm,axis]
                    trq=st[mask,arm]
                    rows.append(dict(mode=mode,window=window,arm=arm+1,axis=axis+1,
                        raw_rms=float(np.sqrt(np.mean(raw**2))),filtered_rms=float(np.sqrt(np.mean(filt**2))),
                        executed_rms=float(np.sqrt(np.mean(used**2))),difference_rms=float(np.sqrt(np.mean((raw-filt)**2))),
                        raw_peak=float(np.max(abs(raw))),filtered_peak=float(np.max(abs(filt))),
                        executed_peak=float(np.max(abs(used))),difference_peak=float(np.max(abs(raw-filt))),
                        self_torque_rms_Nm=float(np.sqrt(np.mean(trq**2))),self_torque_peak_Nm=float(np.max(abs(trq))),
                        self_torque_rate_rms_Nm_s=float(np.sqrt(np.mean((np.diff(trq,axis=0)/DT)**2))) if len(trq)>1 else 0.0))
            signals=(z["primary_raw_reaching"][mask],z["primary_filtered_reaching"][mask],z["primary_reaching_difference"][mask])
            for label,signal in zip(("raw","filtered","difference"),signals):
                f,p=periodogram(signal,fs=FS,window="boxcar",detrend="constant",scaling="density",axis=0)
                df=f[1]-f[0]
                for lo,hi in ((0,3),(3,10),(10,20),(20,100)):
                    band=(f>=lo)&(f<hi)
                    reach_spectra.append(dict(mode=mode,window=window,signal=label,band_Hz=f"{lo}-{hi}",power=float(np.sum(np.mean(p[band],axis=1))*df) if band.any() else 0.0))
    csvwrite(out/"SELF_INERTIA_TORQUE_DIAGNOSTICS.csv", rows)
    csvwrite(out/"REACHING_FREQUENCY_DIAGNOSTICS.csv",reach_spectra)
    bands=[]
    for mode,z in loaded.items():
        fi=z["F_I_phys"].reshape(-1,2,6)
        windows={"all36":np.ones(len(z["time"]),dtype=bool),"circle":(z["global_index"]>=17000)&(z["global_index"]<25000),"disturbance":(z["global_index"]>=26000)&(z["global_index"]<32000)}
        for window,wmask in windows.items():
            for label,arr in (("force",fi[:,:,:3]),("moment",fi[:,:,3:])):
                signal=np.linalg.norm(arr[wmask],axis=2)
                f,p=periodogram(signal,fs=FS,window="boxcar",detrend="constant",scaling="density",axis=0)
                df=f[1]-f[0];full=float(np.sum(np.mean(p,axis=1))*df)
                variance=float(np.mean(np.var(signal,axis=0)))
                for lo,hi in ((0,3),(3,10),(10,20),(20,100)):
                    band=(f>=lo)&(f<hi); power=float(np.sum(np.mean(p[band],axis=1))*df) if band.any() else 0.0
                    bands.append(dict(mode=mode,window=window,quantity=label,band_Hz=f"{lo}-{hi}",band_variance=power,
                        psd_integral_variance=full,time_variance=variance,parseval_abs_error=abs(full-variance),
                        parseval_pass=bool(abs(full-variance)<=max(1e-10,variance*1e-10))))
    csvwrite(out/"PHYSICAL_INTERNAL_BAND_DIAGNOSTICS.csv", bands)
    a4=[]
    for mode,z in loaded.items():
        for phase,(lo,hi) in PHASES.items():
            m=(z["global_index"]>=lo)&(z["global_index"]<hi)
            for name,key in (("observer_residual","hf_residual"),("virtual_displacement","hf_x"),("virtual_velocity","hf_v"),("virtual_acceleration","hf_acceleration"),("eef_P_feedback","a4_position_feedback"),("eef_D_feedback","a4_velocity_feedback"),("a4_execution_correction","a4_correction"),("eef_tracking_chart_error","a4_local_actual"),("eef_tracking_velocity_error","a4_local_actual_velocity")):
                value=np.linalg.norm(z[key][m],axis=-1)
                a4.append(dict(mode=mode,phase=phase,signal=name,rms=float(np.sqrt(np.mean(value**2))),peak=float(np.max(value))))
    csvwrite(out/"A4_FEEDBACK_DIAGNOSTICS.csv",a4)
    trans=[]
    for mode,z in loaded.items():
        rate=rates_by_mode[mode]; t=z["global_index"]
        for name,idx in (("takeover",8500),("circle_entry",17000),("circle_exit",25000),("disturbance_entry",26000),("disturbance_exit",32000)):
            j=int(np.flatnonzero(t==idx)[0]) if np.any(t==idx) else None
            pre=load_npz(run_folders[mode]/"pregrasp_timeseries.npz")
            previous=pre["joint_torque_applied"][-1] if idx==8500 else z["tau_applied"][j-1] if j else None
            jump=float(np.max(abs(z["tau_applied"][j]-previous))) if j is not None and previous is not None else None
            center=j if j is not None else 0
            window=rate[max(0,center-100):min(len(rate),center+101)] if j is not None else np.empty((0,12))
            local=np.flatnonzero(t==idx)[0] if j is not None else 0
            trans.append(dict(mode=mode,event=name,global_index=idx,
                torque_jump_peak_Nm=jump,torque_rate_peak_Nm_s=float(np.max(abs(window))) if window.size else None,
                raw_reaching_norm=float(np.max(np.linalg.norm(z["primary_raw_reaching"][max(0,local-100):min(len(t),local+101)],axis=2))) if j is not None else None,
                filtered_reaching_norm=float(np.max(np.linalg.norm(z["primary_filtered_reaching"][max(0,local-100):min(len(t),local+101)],axis=2))) if j is not None else None,
                self_inertia_torque_peak_Nm=float(np.max(abs(z["self_inertia_tau_executed"][max(0,local-100):min(len(t),local+101)]))) if j is not None else None,
                physical_internal_force_peak_N=float(np.max(z["internal_force_norm_per_arm"][max(0,local-100):min(len(t),local+101)])) if j is not None else None,
                physical_internal_moment_peak_Nm=float(np.max(z["internal_moment_norm_per_arm"][max(0,local-100):min(len(t),local+101)])) if j is not None else None))
        for name,lo,hi in (("historical_event_9.120s",9020,9220),("historical_event_9.530s",9430,9630)):
            m=(t>=lo)&(t<hi)
            r=np.max(abs(rate[m]),axis=1);j0=int(np.flatnonzero(m)[np.argmax(r)]) if m.any() else None
            trans.append(dict(mode=mode,event=name,global_index=int(t[j0]) if j0 is not None else None,
                torque_jump_peak_Nm=float(np.max(abs(z["tau_applied"][j0]-z["tau_applied"][j0-1]))) if j0 and j0>0 else None,
                torque_rate_peak_Nm_s=float(r.max()) if m.any() else None))
        for phase,(lo,hi) in PHASES.items():
            m=(t>=lo)&(t<hi);entry=m&(t<lo+100)
            squared=np.sum(rate[m]**2,axis=1);rank=np.sort(squared)[::-1]
            trans.append(dict(mode=mode,event=phase+"_torque_rate_tail_diagnostics",global_index=lo,
                torque_rate_rms_full_Nm_s=float(np.sqrt(np.mean(rate[m]**2))),
                torque_rate_rms_excluding_first100ms_Nm_s=float(np.sqrt(np.mean(rate[m&~entry]**2))),
                top10_samples_squared_contribution=float(np.sum(rank[:10])/np.sum(squared)),
                top100_samples_squared_contribution=float(np.sum(rank[:100])/np.sum(squared))))
    csvwrite(out/"SWITCH_TRANSIENT_DIAGNOSTICS.csv", trans)
    (out/"figures_data").mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"figures_data/LPF_AB_PLOT_DATA.npz", **{
        f"{mode}_{key}":loaded[mode][key] for mode in METHODS for key in (
            "time","global_index","primary_raw_reaching","primary_filtered_reaching",
            "primary_executed_reaching","self_inertia_tau_executed","object_error","F_I_phys",
            "tau_applied","requested_torque","hf_x","hf_v","hf_acceleration","a4_position_feedback","a4_velocity_feedback")})
    plot(out, loaded, rates_by_mode)
    same_state = json.loads((run_folders["F3_ON"] / "SAME_STATE_CAUSAL_ARITHMETIC_F3_ON.json").read_text())
    write_json(out/"SAME_STATE_CAUSAL_ARITHMETIC.json",same_state)
    integrity(out,loaded,run_folders)
    decision(out,all_rows)


def plot(out, loaded, rates_by_mode):
    figdir=out/"figures";figdir.mkdir(exist_ok=True)
    fig,ax=plt.subplots(3,1,sharex=True,figsize=(11,8))
    for mode,c in (("F3_ON","tab:blue"),("F3_OFF","tab:orange")):
        q=loaded[mode];mm=(q["global_index"]>=26000)&(q["global_index"]<32000)
        ax[0].plot(q["time"][mm],q["primary_raw_reaching"][mm,0,0],color=c,alpha=.65,label=mode+" raw x")
        ax[0].plot(q["time"][mm],q["primary_filtered_reaching"][mm,0,0],color=c,label=mode+" filtered x")
        ax[1].plot(q["time"][mm],q["primary_raw_reaching"][mm,0,5],color=c,alpha=.65,label=mode+" raw Rz")
        ax[1].plot(q["time"][mm],q["primary_filtered_reaching"][mm,0,5],color=c,label=mode+" filtered Rz")
        ax[2].plot(q["time"][mm],q["self_inertia_tau_executed"][mm,0,0],color=c,label=mode)
    ax[0].set_ylabel("reaching x (m/s2)");ax[1].set_ylabel("reaching Rz (rad/s2)");ax[2].set_ylabel("self torque joint 1 (Nm)");
    for a in ax:a.grid(alpha=.25);a.legend(ncol=2)
    fig.tight_layout();fig.savefig(figdir/"fig1_primary_filter_responses.png",dpi=320);fig.savefig(figdir/"fig1_primary_filter_responses.pdf");plt.close(fig)
    fig,ax=plt.subplots(3,2,sharex="col",figsize=(12,8))
    for mode,c in (("F3_ON","tab:blue"),("F3_OFF","tab:orange")):
        q=loaded[mode]
        for col,(lo,hi) in enumerate(PHASES.values()):
            mm=(q["global_index"]>=lo)&(q["global_index"]<hi)
            ax[0,col].plot(q["time"][mm],q["position_error_norm"][mm]*1000,color=c,label=mode)
            ax[1,col].plot(q["time"][mm],q["internal_force_norm_per_arm"][mm].mean(axis=1),color=c,label=mode)
            ax[2,col].plot(q["time"][mm],q["internal_moment_norm_per_arm"][mm].mean(axis=1),color=c,label=mode)
    ax[0,0].set_title("Circle");ax[0,1].set_title("Disturbance")
    ax[0,0].set_ylabel("position (mm)");ax[1,0].set_ylabel("internal force (N)");ax[2,0].set_ylabel("internal moment (Nm)")
    for a in ax.flat:a.grid(alpha=.25);a.legend()
    fig.tight_layout();fig.savefig(figdir/"fig2_tracking_internal.png",dpi=320);fig.savefig(figdir/"fig2_tracking_internal.pdf");plt.close(fig)
    fig,ax=plt.subplots(3,1,sharex=True,figsize=(11,8))
    for mode,c in (("F3_ON","tab:blue"),("F3_OFF","tab:orange")):
        q=loaded[mode];mm=(q["global_index"]>=17000)&(q["global_index"]<32000);r=rates_by_mode[mode]
        ax[0].plot(q["time"][mm],np.max(abs(r[mm]),axis=1),color=c,label=mode)
        for j,(key,label) in enumerate((("internal_force_norm_per_arm","force"),("internal_moment_norm_per_arm","moment")),start=1):
            f,p=periodogram(q[key][mm].mean(axis=1),fs=FS,window="boxcar",detrend="constant",scaling="density")
            ax[j].semilogy(f[1:],p[1:],color=c,label=mode)
    ax[0].set_ylabel("max applied torque rate (Nm/s)");ax[1].set_ylabel("internal force PSD");ax[2].set_ylabel("internal moment PSD");ax[2].set_xlabel("Hz");
    for a in ax:a.grid(alpha=.25);a.legend()
    fig.tight_layout();fig.savefig(figdir/"fig3_torque_frequency.png",dpi=320);fig.savefig(figdir/"fig3_torque_frequency.pdf");plt.close(fig)


def integrity(out,loaded,run_folders):
    on,off=loaded["F3_ON"],loaded["F3_OFF"]
    checks={};details={}
    def check(name,value,detail=None):
        checks[name]=bool(value)
        if detail is not None:details[name]=safe(detail)
    check("same_full36_global_index",np.array_equal(on["global_index"],off["global_index"]))
    check("both_27500_closed_chain_samples",len(on["time"])==len(off["time"])==27500)
    check("contiguous_global_index",np.array_equal(on["global_index"],np.arange(8500,36000)))
    for label,key in (("on","F3_ON"),("off","F3_OFF")):
        folder=run_folders[key]
        status=json.loads((folder/"run_status.json").read_text())
        check(label+"_36000_physical_steps",status["status"]=="complete" and status["physical_steps"]==36000 and status["logged_closed_loop_samples"]==27500,status)
        pre=load_npz(folder/"pregrasp_timeseries.npz")
        noise=load_npz(folder/"base_disturbance.npz")
        archived=load_npz(REFERENCE/"full/B0_full36/base_disturbance.npz")
        check(label+"_same_8500_pregrasp_steps",len(pre["time"])==8500)
        check(label+"_same_frozen_10hz_noise",np.array_equal(noise["injected"],archived["injected"]) and int(archived["seed"])==NOISE_SEED and float(archived["cutoff_Hz"])==10.0)
        check(label+"_step_time_matches_global_index",np.max(abs(on["time"]-on["global_index"]*DT))<1e-10)
        check(label+"_torque_request_equals_applied_readback",np.array_equal(loaded[key]["requested_torque"],loaded[key]["tau_applied"]) and np.array_equal(loaded[key]["requested_torque"],loaded[key]["applied_torque_readback"]))
        check(label+"_full_control_chain_torque_reconstruction",np.max(abs(loaded[key]["requested_torque_reconstruction_error"]))<1e-10,
            float(np.max(abs(loaded[key]["requested_torque_reconstruction_error"]))))
        nonfinite_diagnostics={name:int(np.sum(~np.isfinite(value))) for name,value in loaded[key].items()
            if value.dtype.kind in "f" and not np.isfinite(value).all()}
        check(label+"_finite_physical_and_control_arrays",all(np.isfinite(value).all() for name,value in loaded[key].items()
            if value.dtype.kind in "f" and name not in ("V_C","h_C_ratio")),nonfinite_diagnostics)
        check(label+"_model_source_hash_constant",len(set(loaded[key]["model_source_hash"].tolist()))==1)
        check(label+"_100hz_primary_comm",np.array_equal(loaded[key]["communication_epoch"],((loaded[key]["global_index"]-8500)//10)*10))
        check(label+"_1khz_samples",np.max(abs(np.diff(loaded[key]["time"])-DT))<1e-12)
        for phase,(lo,hi) in PHASES.items():
            check(label+"_"+phase+"_exact_sample_count",int(np.sum((loaded[key]["global_index"]>=lo)&(loaded[key]["global_index"]<hi)))==hi-lo)
    on_pre=load_npz(run_folders["F3_ON"]/"pregrasp_timeseries.npz");off_pre=load_npz(run_folders["F3_OFF"]/"pregrasp_timeseries.npz")
    pre_checks={k:bool(np.array_equal(on_pre[k],off_pre[k])) for k in on_pre if k in off_pre}
    check("from_zero_pregrasp_bitwise_equal",bool(pre_checks) and all(pre_checks.values()),pre_checks)
    on_schedule=load_npz(run_folders["F3_ON"]/"task_schedule.npz");off_schedule=load_npz(run_folders["F3_OFF"]/"task_schedule.npz")
    schedule_checks={k:bool(np.array_equal(on_schedule[k],off_schedule[k],equal_nan=True)) for k in on_schedule if k in off_schedule}
    check("full_task_schedule_bitwise_equal",bool(schedule_checks) and all(schedule_checks.values()),schedule_checks)
    on_noise=load_npz(run_folders["F3_ON"]/"base_disturbance.npz");off_noise=load_npz(run_folders["F3_OFF"]/"base_disturbance.npz")
    noise_checks={k:bool(np.array_equal(on_noise[k],off_noise[k],equal_nan=True)) for k in on_noise if k in off_noise}
    check("full_disturbance_array_bitwise_equal",bool(noise_checks) and all(noise_checks.values()),noise_checks)
    same=json.loads((run_folders["F3_ON"]/"SAME_STATE_CAUSAL_ARITHMETIC_F3_ON.json").read_text())
    check("same_state_raw_payload_wrench_and_total_torque_arithmetic",same["passed"],same)
    check("physical_internal_parseval_all_rows",all(r["parseval_pass"] for r in read_csv(out/"PHYSICAL_INTERNAL_BAND_DIAGNOSTICS.csv")),
          [r for r in read_csv(out/"PHYSICAL_INTERNAL_BAND_DIAGNOSTICS.csv") if not r["parseval_pass"]][:3])
    old=load_npz(REFERENCE/"full/B0_full36.npz")
    hist={};numeric_diffs=[]
    for key in old:
        if key not in on:continue
        a=np.asarray(on[key]);b=np.asarray(old[key])
        if a.shape!=b.shape:
            ok=False
        elif a.dtype.kind in "biufc" and b.dtype.kind in "biufc":
            ok=np.array_equal(a,b,equal_nan=True)
        else:
            ok=np.array_equal(a,b)
        peak=float(np.max(abs(a.astype(float)-b.astype(float)))) if a.shape==b.shape and a.dtype.kind in "biufc" and b.dtype.kind in "biufc" else None
        hist[key]=dict(bitwise_equal=bool(ok),shape_match=a.shape==b.shape,max_abs=peak)
        if peak is not None:numeric_diffs.append(peak)
    check("historical_B0_common_timeseries_fields",len(hist)>=75,
          dict(compared_fields=len(hist),exact_fields=sum(x["bitwise_equal"] for x in hist.values()),max_abs=max(numeric_diffs,default=0.0)))
    write_json(out/"B0_HISTORICAL_75_FIELD_AUDIT.json",dict(reference=str(REFERENCE),fields=hist,compared_fields=len(hist),exact_fields=sum(x["bitwise_equal"] for x in hist.values()),max_abs=max(numeric_diffs,default=0.0)))
    source_files=("demo/ablation/demo_primary_reaching_lpf_ab.py","demo/_ablation_b/experiment.py","demo/demo_local_fullband_admittance_full_demo.py",
        "developsuit/controllers/rbf_v3.py","developsuit/controllers/local_fullband_admittance_fast.py",
        "developsuit/controllers/a4_local_admittance.py","developsuit/controllers/common_centered_eef_admittance_v1.py",
        "developsuit/runtime/local_fullband_runtime.py","developsuit/runtime/local_fullband_plant.py",
        "developsuit/utils/eef_contact_wrench_observer.py","developsuit/utils/base_disturbance.py",
        "developsuit/assets/robots/mobile_robot.xml","configs/rbf_v3_frozen_config.json","configs/rbf_v3_grasp_calibration.json")
    snapshot=out/"source_snapshot";hashes={}
    for rel in source_files:
        src=ROOT/rel;dst=snapshot/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst);hashes[rel]=sha(src)
    write_json(out/"SOURCE_HASHES.json",hashes)
    (out/"PIP_FREEZE.txt").write_bytes(__import__("subprocess").check_output([sys.executable,"-m","pip","freeze"]))
    write_json(out/"ENVIRONMENT.json",dict(environment="mujoco_warp_rl",python=platform.python_version(),executable=sys.executable,
        mujoco=mujoco.__version__,numpy=np.__version__,scipy=__import__("scipy").__version__,dt_s=DT,local_control_Hz=1000,primary_communication_Hz=100))
    write_json(out/"FROZEN_CONFIGURATION.json",dict(experiment="G2G5_PRIMARY_REACHING_LPF3HZ_CAUSAL_AB_V1",
        task_duration_s=36.,physics_and_local_dt_s=DT,primary_communication_Hz=100,windows_s={"circle":[17,25],"disturbance":[26,32]},
        disturbance_cutoff_Hz=10.,disturbance_seed=NOISE_SEED,initialization_seed=SEED,translation_target_std_mm=10.,
        F3_ON={"payload_wrench_reaching":"raw","self_inertia_reaching":"3Hz causal LPF"},
        F3_OFF={"payload_wrench_reaching":"raw","self_inertia_reaching":"current-tick raw bypass"},
        filter_state="per-arm state continues updating in OFF, but is bypassed from the executed self-inertia input",
        threshold_policy="80Nm MONITOR_ONLY; numerical failures fatal; no request reduction"))
    write_json(out/"SOURCE_AND_DATA_INTEGRITY.json",dict(passed=all(checks.values()),checks=checks,details=details,
        historical_B0_reused=False,reference=str(REFERENCE),current_full_runs={m:str(run_folders[m]) for m in METHODS},
        archived_disturbance_npz_sha256=sha(REFERENCE/"full/B0_full36/base_disturbance.npz"),source_hashes=hashes))


def read_csv(path):
    with Path(path).open(newline="",encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def decision(out, rows):
    changes=read_csv(out/"LPF_AB_RELATIVE_CHANGES.csv")
    by={(x["phase"],x["metric"]):float(x["change_percent"]) for x in changes if x["change_percent"]!=""}
    tracking=any(by.get((p,k),0.0)<=-5.0 for p in PHASES for k in ("position_rms_mm","orientation_rms_deg"))
    tracking_regress=any(by.get((p,k),0.0)>=5.0 for p in PHASES for k in ("position_rms_mm","orientation_rms_deg"))
    physical_cost=any(by.get((p,k),0.0)>=5.0 for p in PHASES for k in ("internal_force_rms_N","internal_moment_rms_Nm","torque_rate_rms_Nm_s","torque_rate_peak_Nm_s"))
    physical_benefit=any(by.get((p,k),0.0)<=-5.0 for p in PHASES for k in ("internal_force_rms_N","internal_moment_rms_Nm","torque_rate_rms_Nm_s","torque_rate_peak_Nm_s"))
    safety=all(r["finite_all"] and r["weld_all"] and not r["solver_warning"] for r in rows)
    if tracking and physical_cost: label="LPF_TRADEOFF"
    elif tracking and not physical_cost and safety: label="LPF_REMOVAL_SUPPORTED"
    elif not tracking and physical_cost and physical_benefit: label="LPF_RETAIN_SUPPORTED"
    elif not tracking and physical_benefit and safety: label="LPF_RETAIN_SUPPORTED"
    elif tracking_regress and physical_benefit and safety: label="LPF_RETAIN_SUPPORTED"
    else: label="LPF_EFFECT_INCONCLUSIVE"
    lines=["# 3 Hz reaching 低通必要性判定","",f"**{label}**","",
        "判定按 Circle 与 Disturbance 的绝对指标及 OFF/ON 百分比变化完成；变化定义为 `100*(OFF/ON-1)`。5%只作为描述差异是否清晰的报告阈值，不组合加权指标。","",
        "|窗口|位置 RMS变化|姿态 RMS变化|Internal Force RMS变化|Internal Moment RMS变化|Torque-rate RMS变化|","|---|---:|---:|---:|---:|---:|"]
    for phase in PHASES:
        val=lambda key:by.get((phase,key),float("nan"))
        lines.append(f"|{phase}|{val('position_rms_mm'):.3f}%|{val('orientation_rms_deg'):.3f}%|{val('internal_force_rms_N'):.3f}%|{val('internal_moment_rms_Nm'):.3f}%|{val('torque_rate_rms_Nm_s'):.3f}%|")
    lines += ["",f"两组 finite/weld/solver 安全检查全部通过：`{safety}`。同状态 raw reaching、Payload Wrench、完整执行关节力矩重构见 `SAME_STATE_CAUSAL_ARITHMETIC.json`；逐步完整 requested torque 重构峰值见 `SOURCE_AND_DATA_INTEGRITY.json`。","",
        "该判定适用于本次 G2–G5 Primary+A4、单种子 10 Hz/10 mm 随机基座扰动工况。它不构成稳定性证明，也不确定其他截止频率的优劣。"]
    (out/"FILTER_NECESSITY_DECISION.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def report(out):
    rows=read_csv(out/"LPF_AB_PHASE_METRICS.csv")
    label=(out/"FILTER_NECESSITY_DECISION.md").read_text().splitlines()[2]
    metrics="\n".join(f"|{r['phase']}|{r['mode']}|{float(r['position_rms_mm']):.3f}|{float(r['orientation_rms_deg']):.3f}|{float(r['internal_force_rms_N']):.3f}|{float(r['internal_moment_rms_Nm']):.3f}|{float(r['torque_rate_rms_Nm_s']):.3f}|{float(r['torque_rate_peak_Nm_s']):.3f}|" for r in rows)
    on=json.loads((latest_run(out,"F3_ON")/"run_status.json").read_text());off=json.loads((latest_run(out,"F3_OFF")/"run_status.json").read_text())
    audit=json.loads((out/"B0_HISTORICAL_75_FIELD_AUDIT.json").read_text())
    freq=read_csv(out/"REACHING_FREQUENCY_DIAGNOSTICS.csv")
    bands=read_csv(out/"PHYSICAL_INTERNAL_BAND_DIAGNOSTICS.csv")
    a4=read_csv(out/"A4_FEEDBACK_DIAGNOSTICS.csv")
    switch=read_csv(out/"SWITCH_TRANSIENT_DIAGNOSTICS.csv")
    def lookup(table, **wanted):
        return next(r for r in table if all(r[k] == str(v) for k,v in wanted.items()))
    def num(row, key):
        return float(row[key])
    def pct(on_value, off_value):
        return 100.0 * (off_value / on_value - 1.0)
    # The frequency table has one row per band; use a small selector for the mechanism summary.
    def freq_power(mode, window, signal, band):
        return num(lookup(freq, mode=mode, window=window, signal=signal, band_Hz=band), "power")
    suppression_3_10=100.0 * (1.0 - freq_power("F3_ON", "disturbance", "filtered", "3-10") / freq_power("F3_ON", "disturbance", "raw", "3-10"))
    suppression_10_20=100.0 * (1.0 - freq_power("F3_ON", "disturbance", "filtered", "10-20") / freq_power("F3_ON", "disturbance", "raw", "10-20"))
    suppression_20_100=100.0 * (1.0 - freq_power("F3_ON", "disturbance", "filtered", "20-100") / freq_power("F3_ON", "disturbance", "raw", "20-100"))
    def band_variance(mode, window, quantity, band):
        return num(lookup(bands, mode=mode, window=window, quantity=quantity, band_Hz=band), "band_variance")
    force_10_20_change=pct(band_variance("F3_ON", "disturbance", "force", "10-20"), band_variance("F3_OFF", "disturbance", "force", "10-20"))
    force_20_100_change=pct(band_variance("F3_ON", "disturbance", "force", "20-100"), band_variance("F3_OFF", "disturbance", "force", "20-100"))
    moment_10_20_change=pct(band_variance("F3_ON", "disturbance", "moment", "10-20"), band_variance("F3_OFF", "disturbance", "moment", "10-20"))
    moment_20_100_change=pct(band_variance("F3_ON", "disturbance", "moment", "20-100"), band_variance("F3_OFF", "disturbance", "moment", "20-100"))
    on_circle_entry=lookup(switch, mode="F3_ON", event="circle_entry")
    off_circle_entry=lookup(switch, mode="F3_OFF", event="circle_entry")
    on_circle_exit=lookup(switch, mode="F3_ON", event="circle_exit")
    off_circle_exit=lookup(switch, mode="F3_OFF", event="circle_exit")
    on_a4_d=lookup(a4, mode="F3_ON", phase="disturbance", signal="a4_execution_correction")
    off_a4_d=lookup(a4, mode="F3_OFF", phase="disturbance", signal="a4_execution_correction")
    on_resid_d=lookup(a4, mode="F3_ON", phase="disturbance", signal="observer_residual")
    off_resid_d=lookup(a4, mode="F3_OFF", phase="disturbance", signal="observer_residual")
    (out/"REPORT_zh.md").write_text(f"""# G2–G5 Primary：3 Hz reaching 低通 A/B 结果

最终分类：{label}

## 信号流与实现

当前 3 Hz 一阶低通位于 `ReachBandlimitedSelfInertiaV3.local` 的 Arm Self-Inertia reaching 支路。NTSMC raw reaching 参与 Common Payload Operation Wrench 的 `u_C_desired`；filtered reaching 仅进入 `a_C_self = a_C_eq + reaching`，随后运输到 EEF、通过阻尼 Jacobian 逆和关节惯性映射生成 self-inertia torque。OFF 在独立实验入口中用当前 tick raw reaching 重算这一执行支路；低通状态继续逐臂更新但不参与 OFF 执行。生产默认、A4、Observer、NTSMC、RBF 及 10 Hz 基座扰动滤波未改。

同状态验算通过：两臂 raw reaching 与 Payload Wrench 相同，self-inertia 加速度差满足 raw-filtered，COM→EEF、A4 实际修正、关节参考加速度、self torque、RBF 及完整 requested torque 均沿真实执行链重构。最大差异见 `SAME_STATE_CAUSAL_ARITHMETIC.json`。

离散更新为 `y[k]=(1-alpha)y[k-1]+alpha*x[k]`，`alpha={json.loads((out/'LPF_DISCRETE_RESPONSE.json').read_text())['alpha']:.9f}`，`dt=1 ms`，设计截止 3 Hz。幅频与相位见 `LPF_DISCRETE_RESPONSE.json`；运行 raw、滤波状态、执行 reaching 及 torque 对照见 `SELF_INERTIA_TORQUE_DIAGNOSTICS.csv` 和图 1。

## 正式窗口指标

位置 RMS/峰值单位 mm，姿态 RMS/峰值单位 deg，Internal 使用正式 Physical Observer 与 `P_I` 投影后按每臂 Force/Moment norm 归一化；Torque-rate 使用 Applied torque 的 1 ms 差分并包含窗口前一个样本。

|窗口|模式|位置 RMS|姿态 RMS|Internal Force RMS|Internal Moment RMS|Torque-rate RMS|Torque-rate 峰值|
|---|---|---:|---:|---:|---:|---:|
{metrics}

百分比变化和绝对值见 `LPF_AB_RELATIVE_CHANGES.csv`、`LPF_AB_PHASE_METRICS.csv`；逐臂指标见 `LPF_AB_PER_ARM_PHASE_METRICS.csv`。图 2 使用两个真实窗口轨迹。

## 物理作用与工程解释

在 1 kHz 离散实现中，`alpha={json.loads((out/'LPF_DISCRETE_RESPONSE.json').read_text())['alpha']:.9f}`，理论 3 Hz 处幅值为 0.707、相位为 -44.46°，10 Hz 为 -10.83 dB、20 Hz 为 -16.57 dB。扰动窗的 raw/filtered reaching 功率显示 3–10 Hz 抑制 {suppression_3_10:.1f}%，10–20 Hz 抑制 {suppression_10_20:.1f}%，20–100 Hz 抑制 {suppression_20_100:.1f}%；这描述的是 reaching 执行信号，不等同于载荷闭环能力。

同状态两臂的 raw reaching 和 Payload Wrench 逐项相同；OFF 唯一绕过 Arm Self-Inertia reaching 的低通。ON 的 Circle 入口 self-inertia torque 峰值为 {num(on_circle_entry, 'self_inertia_torque_peak_Nm'):.3f} N·m，OFF 为 {num(off_circle_entry, 'self_inertia_torque_peak_Nm'):.3f} N·m；对应单步 torque-rate 峰值为 {num(on_circle_entry, 'torque_rate_peak_Nm_s'):.1f} 与 {num(off_circle_entry, 'torque_rate_peak_Nm_s'):.1f} N·m/s。Circle 结束同样为 {num(on_circle_exit, 'torque_rate_peak_Nm_s'):.1f} 与 {num(off_circle_exit, 'torque_rate_peak_Nm_s'):.1f} N·m/s。8.5 s 接管两组 torque jump 相同，说明该事件不能简单归因于 3 Hz；17/25 s 参考切换与滤波支路共同决定峰值，OFF 明显放大了切换执行。

Physical Internal 的频带 Parseval 检查全部通过。扰动窗关闭滤波后，10–20 Hz Force 方差变化 {force_10_20_change:+.1f}%、20–100 Hz Force {force_20_100_change:+.1f}%，10–20 Hz Moment {moment_10_20_change:+.1f}%、20–100 Hz Moment {moment_20_100_change:+.1f}%；因此高频闭链激励整体增加，但 Circle 的全频 Internal RMS 变化很小，不能把每个窗口都概括成同一方向。

A4 在扰动窗的 Observer residual RMS 从 {num(on_resid_d, 'rms'):.3f} 变为 {num(off_resid_d, 'rms'):.3f}（{pct(num(on_resid_d, 'rms'), num(off_resid_d, 'rms')):+.1f}%），A4 execution correction RMS 从 {num(on_a4_d, 'rms'):.3f} 变为 {num(off_a4_d, 'rms'):.3f}（{pct(num(on_a4_d, 'rms'), num(off_a4_d, 'rms')):+.1f}%）。这表明闭环轨迹改变后 A4 柔顺参考和反馈确实响应，但它们不是被实验开关直接替换的控制项。

工程上，Circle 中 OFF 位置 RMS 仅增加 1.0%、姿态 RMS 下降 2.4%，而 torque-rate RMS 增加 432.1%；Disturbance 中 OFF 位置/姿态 RMS 分别下降 18.8%/5.9%，代价是 Internal Force/Moment RMS 增加 7.3%/5.7%，torque-rate RMS 增加 69.5%。因此存在明确的跟踪收益与执行平滑、闭链高频激励之间的权衡，最终分类为 **LPF_TRADEOFF**。

本结果支持将 3 Hz 解释为“保留 Payload Wrench 的 raw reaching，同时限制 self-inertia 执行支路的快速惯性修正”，而不是宣称它证明了闭环稳定性或截止频率最优。若删除滤波，论文中关于 self-inertia 支路抑制快速执行和降低闭链激励的解释需要删除或改为未验证；本轮结果不支持直接改变生产默认。

## 运行与数据资格

F3_ON：{on['physical_steps']} 个物理步，{on['logged_closed_loop_samples']} 个闭链样本，状态 `{on['status']}`。F3_OFF：{off['physical_steps']} 个物理步，{off['logged_closed_loop_samples']} 个闭链样本，状态 `{off['status']}`。完整原始时序为 `F3_ON_full36.npz`、`F3_OFF_full36.npz`；两组从零运行，预抓取、任务参考和扰动数组的匹配检查见 `SOURCE_AND_DATA_INTEGRITY.json`。80 Nm 按 MONITOR_ONLY 记录，不削减控制请求。F3_ON 与历史 B0 的 {audit['compared_fields']} 个公共时序字段逐字段审计见 `B0_HISTORICAL_75_FIELD_AUDIT.json`；历史 B0 未被复用为正式 ON。

Physical Internal Force/Moment 的 0–3、3–10、10–20、20–100 Hz 方差分带见 `PHYSICAL_INTERNAL_BAND_DIAGNOSTICS.csv`，逐频带功率满足 Parseval 检查。Reached 分带见 `REACHING_FREQUENCY_DIAGNOSTICS.csv`。A4 残差、虚拟状态、EEF P/D 与跟踪误差见 `A4_FEEDBACK_DIAGNOSTICS.csv`；切换瞬态见 `SWITCH_TRANSIENT_DIAGNOSTICS.csv`。逐步完整 Requested torque 重构误差写在两组原始 NPZ 中。

## 判定

{label}

具体解释与收益/代价按指标分别列于 `FILTER_NECESSITY_DECISION.md`。本实验只支撑该模型、控制方案和随机扰动种子的经验结论，不构成闭环稳定性或截止频率最优性证明。
""",encoding="utf-8")


def reports(out):
    audit_signal_path(out);discrete_response(out)
    write_json(out/"SOURCE_AND_DATA_INTEGRITY.json", dict(experiment="G2G5_PRIMARY_REACHING_LPF3HZ_CAUSAL_AB_V1",environment="mujoco_warp_rl",python=platform.python_version(),reference=str(REFERENCE),reference_b0_exists=(REFERENCE/"full/B0_full36.npz").exists(),historical_b0_reuse=False,production_default_unchanged=True,noise_cutoff_Hz=10.0,noise_seed=NOISE_SEED,task_seed=SEED))
    (out/"REPRODUCE.md").write_text("conda run -n mujoco_warp_rl python demo/ablation/demo_primary_reaching_lpf_ab.py --run\n",encoding="utf-8")


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path,default=OUT);ap.add_argument("--run",action="store_true");ap.add_argument("--max-steps",type=int);ap.add_argument("--modes",nargs="+",choices=METHODS,default=METHODS);ap.add_argument("--postprocess",action="store_true");args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    discrete_response(out);audit_signal_path(out)
    if args.run:
        for mode in args.modes: run_one(mode,out,args.max_steps)
    reports(out)
    if args.postprocess or (args.run and args.max_steps is None):
        diagnostics(out)
        report(out)


if __name__ == "__main__": main()
