"""Frozen-source review, control conditions and matched archive checks."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from .composite_metrics import METRICS, VARIANTS, analyze_run, sha, safe

SOURCE_MAP = [
    ("Primary", "developsuit/controllers/rbf_v3.py", "DeployableCommonPD / object_inertia_command; NTSMC terminal map and reaching law"),
    ("n-arm Primary", "developsuit/g2b_n3/primary.py", "Primary.local, common_kinematics; H_C=[I ... I]/sqrt(n), zero executed relative command"),
    ("Secondary", "developsuit/controllers/a4_local_admittance.py", "PowerDualAdmittance.rhs/observe, execute_local; local six-axis residual and exact SO(3) EEF P/D"),
    ("CoMLA execution", "developsuit/controllers/local_fullband_admittance_fast.py", "attach_a4, step; completed packets, F/R gates, Primary + A4 + local RBF"),
    ("n-arm execution", "developsuit/g2g2_a4_n_arm/runtime.py", "Runtime.compute/apply; per-arm A4, own RBF and original 80 Nm execution guard"),
    ("Observer", "developsuit/p4_s3b/observer.py", "LocalGraspCalibratedWrenchEstimator; calibrated_contact_from_measurement"),
    ("n-arm Observer", "developsuit/g2a_n3/measurement.py", "NArmWrenchEstimator uses the same calibrated_contact_from_measurement and distal inertia subtraction"),
    ("RBF", "developsuit/controllers/rbf_v3.py", "RBFV3LocalArm / LocalArmResidualAdaptationV2.propose/update; no analysis-time tuning"),
    ("Liu", "developsuit/published_baselines_v2/liu_adapted/controller.py", "LiuAdapted.step; original Eq9 correction, 25 Hz correction hold and local velocity PI"),
    ("Carriero", "developsuit/published_baselines_v4/carriero_2025/controller.py", "Estimator / internal_projector / CarrieroAdapted.step; local six-dimensional admittance and own velocity PI"),
    ("Circle", "developsuit/runtime/local_fullband_plant.py", "_tracking_offsets / _build_task_schedule; 25 mm YZ circle, 2 s period, fixed desired orientation"),
    ("Scenario", "demo/_shared/experiment_scenarios.py", "scenario_plan / noisy_circle_schedule; 17–25 s simultaneous task; no concatenated separated phases"),
    ("Noise", "developsuit/utils/base_disturbance.py", "filtered_white_noise; independent six-axis PCG64 child streams, causal Butterworth filter"),
    ("n-arm Noise", "developsuit/ch5_4_generalization/disturbance.py", "generate; independent n streams, additional finite-sequence translation STD calibration"),
    ("Geometry", "developsuit/ch5_4_generalization/grasp_scene.py", "generate_standalone_model / build_standalone_case; frozen MJCF and zero-step closed-chain IK state"),
    ("Ablation entry", "demo/run_ablation_b0_b3_paper_v3.py", "B0–B3; actual F/R switches are checked from RAW"),
    ("Comparison entry", "demo/demo_ch5_3_comparative_studies.py", "Proposed/CoMLA, Liu, Carriero; own controller implementations"),
    ("Generalization entry", "demo/demo_ch5_4_generalization.py", "G1–G4; n=2/3/3/4 and preserved per-arm gains"),
    ("Old ablation metrics", "demo/_ablation_paper_v3/evaluate.py", "Older body-origin position and untransported causal wrench; not used for new tables"),
    ("Old comparison metrics", "analysis/ch5_3_independent_metrics.py", "COM and current-EEF moment transport; only source reviewed, shared new calculator used"),
    ("Old generalization metrics", "developsuit/ch5_4_generalization/evaluate.py", "Body-origin position and just-completed packet; new analysis consistently uses causal t-1 ms packet"),
]

# Existing immutable archives retain the module's original location.
SOURCE_ALIASES = {
    "demo/_shared/experiment_scenarios.py": ("demo/_experiment_scenarios.py",),
}


def source_review(source, inputs):
    source = Path(source)
    entries = []
    manifest=source/"SOURCE_SNAPSHOT_SHA256.json"
    hashes=inputs.json(manifest) if manifest.exists() else inputs.json(source/"SOURCE_HASHES.json").get("protected_before",{}) if (source/"SOURCE_HASHES.json").exists() else {}
    for component, relative, description in SOURCE_MAP:
        frozen_relative = next((candidate for candidate in (relative, *SOURCE_ALIASES.get(relative, ()))
                                if (source/"source_snapshot"/candidate).is_file()), relative)
        frozen = source/"source_snapshot"/frozen_relative
        current = Path(__file__).resolve().parents[1]/relative
        item = dict(component=component, source=frozen_relative, current_source=relative, implementation=description,
                    frozen_path=str(frozen), status="NOT_AVAILABLE")
        if frozen.exists():
            frozen_hash = sha(inputs.track(frozen))
            item.update(status="PASS", frozen_sha256=frozen_hash,
                        original_frozen_manifest_matches=hashes.get(frozen_relative)==frozen_hash,
                        current_workspace_matches_frozen=sha(current)==frozen_hash if current.exists() else False)
            if frozen_relative in hashes and hashes[frozen_relative]!=frozen_hash:item['status']='FAIL'
        entries.append(item)
    return entries


def _literal(node):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id=="dict":
        return {kw.arg: _literal(kw.value) for kw in node.keywords}
    return ast.literal_eval(node)


def literal_parameters(path, names, inputs):
    if not path.exists(): return {"status": "NOT_AVAILABLE", "path": str(path)}
    tree = ast.parse(inputs.track(path).read_text())
    result = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    try: result[target.id] = _literal(node.value)
                    except (ValueError, TypeError): result[target.id] = ast.unparse(node.value)
    return result


def controller_audit(kind, source, results, inputs):
    source = Path(source)
    snapshot = source/"source_snapshot"
    task = literal_parameters(snapshot/"demo/demo_local_fullband_admittance_full_demo.py",
        {"CIRCLE_RADIUS_M", "CIRCLE_PERIOD_S", "LIFT_HEIGHT_M", "PHASE_NAMES", "PHASE_DURATIONS_S", "LOCAL_EEF_KP", "LOCAL_EEF_KD"}, inputs)
    audit = dict(task_parameters=task, source_review=source_review(source, inputs),
                 actual_switches={r.row["variant"]: r.diagnostics.get("factor_flags", {}) for r in results},
                 policy={"status": "PASS", "controller_modified": False, "simulation_rerun": False,
                         "archive_modified": False, "physical_steps_during_analysis": 0},
                 implementation_disclosures=[
                    "The current executed Secondary is local linear power-dual A4 plus exact SO(3) EEF P/D; old REF1/relative/Common Secondary execution paths are off. Primary Common-motion coordination remains active.",
                    "F=OFF masks the executed admittance position/velocity/acceleration jet. Shadow admittance integration and the Observer continue. R=OFF zeros both local EEF P and D corrections; Primary and RBF remain active.",
                    "Payload position is consistently the physical COM. Original ablation/generalization scripts used the body origin; their tables must not be mixed with the new COM tables.",
                    "Official observer-based wrench only; no weld-reaction ground truth is substituted. Moments are transported to current EEFs, all methods evaluated using the previous completed 1 ms packet.",
                    "V-B/V-C use MONITOR_ONLY guards with unmodified XML actuator constraints; V-D retains the 80 Nm execution stop. The actual recorded torque and saturation are checked independently.",
                    "Generalization starts from newly generated static IK closed-chain states at task 8.5 s. Ablation/comparison execute physical pregrasp from zero to 8.5 s.",
                    "V-D grasp symmetry is about the payload cylinder axis, not its offset COM. Its translation disturbance uses finite-sequence STD calibration; V-B/V-C retain stationary impulse-energy scaling.",
                    "Liu/Carriero are platform-adapted implementations with their own velocity PI lower layer. This is not a direct verification of the ideal lower-layer assumptions of the original papers.",
                 ])
    freeze = source/("configs/FROZEN_PARAMETERS.json" if kind=="ablation" else "config/Proposed_frozen_parameters.json" if kind=="comparison" else "inputs/FROZEN_CONFIG.json")
    if freeze.exists(): audit["frozen_parameters"] = inputs.json(freeze)
    if kind == "comparison":
        audit["external_parameters"] = {m: inputs.json(source/"configs"/f"{m}.json") for m in ("LIU", "CARRIERO") if (source/"configs"/f"{m}.json").exists()}
        audit["Liu_servo"] = literal_parameters(snapshot/"developsuit/published_baselines_v2/configuration.py", {"SERVO"}, inputs)
        audit["Carriero_servo"] = literal_parameters(snapshot/"developsuit/published_baselines_v4/carriero_2025/configuration.py", {"SERVO", "C1"}, inputs)
        audit["conditions"] = dict(CoMLA=dict(local_hz=1000, Primary_communication_hz=100, smoother_ms=5, transport_delay_ms=0),
            Liu=dict(local_hz=1000, communication_hz=100, transport_delay_ms=1, correction_hz=25, lower="own nominal M/h velocity PI"),
            Carriero=dict(local_hz=1000, communication_hz=100, transport_delay_ms=1, admittance_hz=1000, lower="own nominal M/h velocity PI"))
    if kind == "generalization":
        geometry = {r.row["variant"]: r.diagnostics.get("geometry", {}) for r in results}
        audit["geometry"] = geometry
        frozen_configs = {}
        for case in VARIANTS[kind]:
            p = source/"validation"/f"{case}_INITIALIZATION.json"
            if p.exists(): frozen_configs[case]=inputs.json(p)
        audit["runtime_frozen_config_checks"] = {case: frozen_configs.get(case, {}).get("frozen_config_equal", False) for case in VARIANTS[kind]}
        audit["no_per_configuration_gain_tuning"] = len(frozen_configs)==4 and all(item.get("frozen_config_equal") for item in frozen_configs.values())
    essential={"Primary", "Secondary", "CoMLA execution", "Observer", "RBF", "Circle", "Scenario", "Noise"}
    essential.add({"ablation":"Ablation entry", "comparison":"Comparison entry", "generalization":"Generalization entry"}[kind])
    if kind=="comparison": essential.update({"Liu", "Carriero"})
    if kind=="generalization": essential.update({"n-arm Primary", "n-arm execution", "n-arm Observer", "n-arm Noise", "Geometry"})
    audit['missing_essential_sources']=[item['source'] for item in audit['source_review'] if item['component'] in essential and item['status']=='NOT_AVAILABLE']
    failed=any(item['status']=='FAIL' for item in audit['source_review'])
    if kind=="generalization": failed |= not audit['no_per_configuration_gain_tuning']
    audit['status']='FAIL' if failed else 'NOT_AVAILABLE' if audit['missing_essential_sources'] or not freeze.exists() else 'PASS'
    return audit


def matched_audit(results, inputs):
    available = [r for r in results if r.curves]
    if not available: return dict(status="NOT_AVAILABLE", reason="No RAW packages")
    first = available[0]
    checks = {}
    for current in available:
        same_n = current.row["n"]==first.row["n"]
        key = current.row["variant"]
        checks[key] = dict(same_evaluation_time=np.array_equal(first.curves["time_s"], current.curves["time_s"]),
            same_n=same_n,
            same_payload_reference=bool(np.allclose(first.curves["desired_payload_COM_world"], current.curves["desired_payload_COM_world"], rtol=0, atol=1e-12)),
            same_input=np.array_equal(first.curves["base_disturbance"], current.curves["base_disturbance"]) if same_n else None)
        if current.row["variant"].startswith("B") or current.row["variant"] in ("Proposed", "Liu", "Carriero"):
            a = inputs.npz(first.paths["raw"], ("qpos", "qvel"))
            b = inputs.npz(current.paths["raw"], ("qpos", "qvel"))
            checks[key]["same_initial_qpos"] = bool(np.array_equal(a["qpos"][0], b["qpos"][0]))
            checks[key]["same_initial_qvel"] = bool(np.array_equal(a["qvel"][0], b["qvel"][0]))
    is_generalization = first.row["variant"].startswith("G")
    passed = all(item["same_evaluation_time"] for item in checks.values())
    if not is_generalization:
        passed &= all(all(item.values()) for item in checks.values())
    return dict(status="PASS" if passed else "FAIL", comparisons=checks,
        interpretation=("Different robot count/grasp geometry necessarily has different initial states and input dimensions; identical seeds are not identical physical states." if is_generalization else "Identical nominal reference, initial q/dq, and actual injected six-axis sequences within this matched comparison."))


def b0_comla_consistency(kind, source, own_results, peer_source, inputs):
    if kind not in ("ablation", "comparison"): return dict(status="NOT_APPLICABLE")
    peer_kind = "comparison" if kind=="ablation" else "ablation"
    own_variant, peer_variant = ("B0", "Proposed") if kind=="ablation" else ("Proposed", "B0")
    own = next(r for r in own_results if r.row["variant"]==own_variant)
    peer = analyze_run(peer_kind, peer_variant, peer_source, inputs)
    if own.row["status"]!="PASS" or peer.row["status"]!="PASS":
        return dict(status="NOT_AVAILABLE", own_status=own.row["status"], peer_status=peer.row["status"], peer_data=str(peer_source))
    fields = {key: dict(own=own.row[key], peer=peer.row[key], difference=own.row[key]-peer.row[key],
                       equal=bool(np.isclose(own.row[key], peer.row[key], rtol=1e-12, atol=1e-10))) for key in METRICS}
    arrays = {}
    pairs = [("qpos", "qpos"), ("actual_applied_torque", "applied_joint_torque"),
             ("contact_control_world", "eval_contact_world_sample")]
    aresult, bresult = (own, peer) if kind=="ablation" else (peer, own)
    a = inputs.npz(aresult.paths["raw"], [p[0] for p in pairs])
    b = inputs.npz(bresult.paths["raw"], [p[1] for p in pairs])
    for ak, bk in pairs:
        arrays[ak] = dict(bitwise_equal=np.array_equal(a[ak], b[bk]), max_absolute_difference=float(np.max(abs(a[ak]-b[bk]))))
    same_model = sha(inputs.track(own.paths["model"]))==sha(inputs.track(peer.paths["model"]))
    input_equal = np.array_equal(own.curves["base_disturbance"], peer.curves["base_disturbance"])
    primary_keys = [("developsuit/controllers/rbf_v3.py"), ("developsuit/controllers/a4_local_admittance.py"),
                    ("developsuit/controllers/local_fullband_admittance_fast.py"), ("developsuit/p4_s3b/observer.py")]
    sources_equal = {}
    for relative in primary_keys:
        a_path, b_path = Path(source)/"source_snapshot"/relative, Path(peer_source)/"source_snapshot"/relative
        sources_equal[relative] = (sha(inputs.track(a_path))==sha(inputs.track(b_path))) if a_path.exists() and b_path.exists() else False
    passed = same_model and input_equal and all(sources_equal.values()) and all(v["equal"] for v in fields.values()) and all(v["bitwise_equal"] for v in arrays.values())
    return dict(status="PASS" if passed else "FAIL", peer_data=str(peer_source),
                original_archives="Two existing independent physical runs; no additional rollout performed. Formal metrics recomputed by the same function.",
                same_model=same_model, same_disturbance=input_equal, frozen_control_sources_equal=sources_equal,
                metrics=fields, raw_arrays=arrays,
                position_reference_resolution="Both use physical COM and the same fixed body_ipos. Old body-origin versus COM table mismatch is not propagated.")
