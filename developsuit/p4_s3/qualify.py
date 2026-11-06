"""P4-S3 local observer qualification and strict information-firewall tests.

This module generates fresh pregrasp state and performs dry counterfactuals;
it never uses a saved trajectory as a control input. These checks do not
certify Stage A accuracy or Stage C/D closed-loop performance.
"""
from __future__ import annotations

import copy
import hashlib
import time
import json
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from demo import demo_local_fullband_admittance_full_demo as demo
from developsuit.controllers import local_fullband_admittance_fast as fast
from developsuit.runtime import local_fullband_plant as frozen
from developsuit.runtime.local_fullband_runtime import ExperimentRuntime


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/p4_s3_local_physical_observer_repair_v2"


class _StopBeforeIntegration(RuntimeError):
    pass


def _safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return _safe(value.tolist())
    if isinstance(value, np.generic):
        return _safe(value.item())
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_safe(value), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _packet_arrays(packet) -> list[np.ndarray]:
    return [
        packet.sensor_wrench, packet.sensor_position_world, packet.sensor_rotation_world,
        packet.eef_position_world, packet.eef_rotation_world,
        packet.body_positions_world,
        packet.body_rotations_world, packet.body_velocities_world,
        packet.body_accelerations_world, packet.joint_position,
        packet.joint_velocity, packet.joint_acceleration_causal,
        packet.base_pose_world, packet.base_twist_world,
        packet.base_acceleration_causal, packet.local_joint_position,
        packet.local_joint_velocity, packet.body_ids,
        np.array([packet.timestamp,packet.sample_available_time,packet.weld_torque_scale]),
    ]


def _packet_difference(left, right) -> float:
    return max(float(np.max(np.abs(a - b))) for a, b in zip(_packet_arrays(left), _packet_arrays(right)))


def _prepare() -> tuple[dict[str, Any], Any, dict[str, Any], dict[str, Any], Any]:
    demo.PRIMARY_VIRTUAL_REFERENCE_KAPPA = 2.0
    params, calibration, rbf, well = demo._configure()
    pre, initial, audit, env = frozen._run_precontroller_from_zero(
        demo.XML_PATH, enable_viewer=False, mismatch=None)
    schedule, _ = demo._build_schedule(initial["anchor_pose"])
    runtime = ExperimentRuntime(
        frozen._setup(demo.XML_PATH, existing_env=env), schedule,
        calibration, rbf, initial["previous_tau"])
    demo._attach_fullband(runtime, params, well, fast_mode=True)
    return dict(pre=pre, initial=initial, audit=audit), runtime, params, calibration, env


def _mutate_remote(data, setup, arm: int, field: str) -> None:
    model=setup['model']
    root=frozen._id(model,mujoco.mjtObj.mjOBJ_BODY,('base_link','base_link_2')[arm])
    bodies=frozen._descendants(model,root)
    joints=np.array([j for j in range(model.njnt) if int(model.jnt_bodyid[j]) in bodies],dtype=int)
    # Every remote robot joint is scalar in the frozen scene, including mount,
    # chassis and fingers. The shared payload is excluded.
    qids=model.jnt_qposadr[joints];vids=model.jnt_dofadr[joints]
    if field=='qpos':data.qpos[qids]+=np.linspace(.11,.16,len(qids))
    elif field=='qvel':data.qvel[vids]+=np.linspace(.21,.26,len(vids))
    elif field=='ctrl':
        actuator=int(setup['arm_actuators'][6*arm+1]);data.ctrl[actuator]+=1.
    elif field=='qfrc_applied':data.qfrc_applied[vids]+=np.linspace(.41,.46,len(vids))
    elif field=='xfrc_applied':data.xfrc_applied[bodies]+=np.arange(1.,7.)
    elif field=='qacc_warmstart':data.qacc_warmstart[vids]+=np.linspace(.51,.56,len(vids))
    else:raise KeyError(field)


def observer_isolation(env) -> dict[str, Any]:
    estimator = frozen.NominalWrenchEstimator(demo.XML_PATH)
    adapter = frozen.LocalMeasurementAdapter(demo.XML_PATH)
    baseline_packets = adapter.collect_local_measurement_packets(env.model, env.data)
    baseline_contact = estimator.estimate(baseline_packets)
    records = {}
    fields = ("qpos", "qvel", "ctrl", "qfrc_applied", "xfrc_applied", "qacc_warmstart")
    for receiver in (0, 1):
        sender = 1 - receiver
        record = {}
        for field in fields:
            branch_data = mujoco.MjData(env.model)
            mujoco.mj_copyData(branch_data, env.model, env.data)
            setup = frozen._setup(demo.XML_PATH, existing_env=None)
            # The packet adapter uses the passed model/data pair; no forward is
            # performed after this mutation, so the local sample is frozen.
            _mutate_remote(branch_data, setup, sender, field)
            branch_estimator = frozen.NominalWrenchEstimator(demo.XML_PATH)
            branch_adapter = frozen.LocalMeasurementAdapter(demo.XML_PATH)
            branch_packets = branch_adapter.collect_local_measurement_packets(env.model, branch_data)
            branch_contact = branch_estimator.estimate(branch_packets)
            record[field] = {
                "packet_change": _packet_difference(baseline_packets[receiver], branch_packets[receiver]),
                "observer_change": float(np.max(np.abs(baseline_contact[receiver] - branch_contact[receiver]))),
                "sender": sender,
                "physical_steps": 0,
            }
            branch_data = None
        records[str(receiver)] = record
    passed = all(
        value["packet_change"] == 0.0 and value["observer_change"] == 0.0
        for record in records.values() for value in record.values()
    )
    return {
        "strict_comm100_observer_passed": passed,
        "fields": fields,
        "records": records,
        "formal_observer_input": "LocalMeasurementPacket only",
        "observer_mj_forward_calls": 0,
        "scope":"remote chassis, mount, arm and gripper generalized coordinates; ctrl joint 2 +1Nm",
        "physical_integration_steps_per_branch": 0,
    }


def physical_coupling_probe(env) -> dict[str, Any]:
    """Show that allowed physical feedback remains distinct from software leakage."""
    estimator = frozen.NominalWrenchEstimator(demo.XML_PATH)
    adapter = frozen.LocalMeasurementAdapter(demo.XML_PATH)
    rows = {}
    for receiver in (0, 1):
        sender = 1 - receiver
        setup = frozen._setup(demo.XML_PATH)
        outputs=[]
        for delta in (0.,1.):
            data = mujoco.MjData(env.model)
            mujoco.mj_copyData(data, env.model, env.data)
            actuator = int(setup["arm_actuators"][6 * sender + 1])
            data.ctrl[actuator] += delta
            q,dq,t=data.qpos.copy(),data.qvel.copy(),float(data.time)
            mujoco.mj_step(env.model, data)
            sample=frozen.LocalMeasurementAdapter(demo.XML_PATH).collect_local_measurement_packets(
                env.model,data,sample_qpos=q,sample_qvel=dq,sample_time=t)
            outputs.append((sample,estimator.estimate(sample)))
        rows[str(receiver)] = {
            "sender": sender, "remote_torque_delta_Nm":1.,
            "physical_steps_per_branch": 1,
            "local_packet_change_after_physics": _packet_difference(outputs[0][0][receiver],outputs[1][0][receiver]),
            "local_observer_change_after_physics":float(np.max(abs(outputs[0][1][receiver]-outputs[1][1][receiver]))),
            "allowed_physical_sensor_feedback": True,
        }
    return {"separate_from_software_firewall": True, "records": rows}


def control_chain_isolation(base_runtime) -> dict[str, Any]:
    """Run the actual local control tick with integration blocked."""
    # Advance once so the 100 Hz packet cache is already established; branches
    # at tick 1 cannot publish the mutated sender state.
    bootstrap_packets=[dict(arm=p.arm,sample_time_s=p.timestamp,available_time_s=p.sample_available_time)
        for p in base_runtime.measurement_adapter.last_packets]
    first_started=time.perf_counter()
    base_runtime.step()
    first_tick_ms=1000*(time.perf_counter()-first_started)
    fields = ("qpos", "qvel", "ctrl", "qfrc_applied", "xfrc_applied", "qacc_warmstart")
    result = {}
    raw = {}
    np.savez_compressed(OUT/'FROZEN_FIXTURE_RAW.npz',time=base_runtime.data.time,
        qpos=base_runtime.data.qpos,qvel=base_runtime.data.qvel,ctrl=base_runtime.data.ctrl,
        sensordata=base_runtime.data.sensordata,cacc=base_runtime.data.cacc,cvel=base_runtime.data.cvel,
        **{f'arm{p.arm}_{name}':value for p in base_runtime.measurement_adapter.last_packets
            for name,value in vars(p).items()})
    original_step = mujoco.mj_step
    branch_timings=[]

    def blocked(*args, **kwargs):
        raise _StopBeforeIntegration()

    def branch(remote_arm: int, field: str, legacy=False):
        setup = frozen._setup(demo.XML_PATH)
        mujoco.mj_copyData(setup["data"], setup["model"], base_runtime.data)
        rt = ExperimentRuntime(setup, base_runtime.schedule, base_runtime.calibration,
                               json.loads((ROOT / "configs/rbf_v3_frozen_config.json").read_text()),
                               base_runtime.previous)
        params, _, _, well = demo._configure()
        demo._attach_fullband(rt, params, well, fast_mode=True)
        # Preserve the exact local controller/packet state at the frozen tick.
        rt.offset = base_runtime.offset
        rt.controller = copy.deepcopy(base_runtime.controller)
        rt.smoothers = copy.deepcopy(base_runtime.smoothers)
        rt.packets = copy.deepcopy(base_runtime.packets)
        rt.locals = copy.deepcopy(base_runtime.locals)
        rt.hf_nodes = copy.deepcopy(base_runtime.hf_nodes)
        rt.shared_rotation = None if base_runtime.shared_rotation is None else base_runtime.shared_rotation.copy()
        rt._last_plot_coordinate = copy.deepcopy(base_runtime._last_plot_coordinate)
        rt.measurement_adapter._causal = copy.deepcopy(base_runtime.measurement_adapter._causal)
        rt.measurement_adapter.last_packets = copy.deepcopy(base_runtime.measurement_adapter.last_packets)
        if field is not None:
            _mutate_remote(rt.data, setup, remote_arm, field)
        own = slice(6 * (1 - remote_arm), 6 * (2 - remote_arm))
        captured={}
        original_estimate=rt.wrench_estimator.estimate
        if legacy:
            from developsuit.p4_s3.legacy_reference import load_legacy_class
            old=load_legacy_class()(demo.XML_PATH)
            original_estimate=lambda packets: old.estimate(rt.model,rt.data)
        def observe(packets):
            value=original_estimate(packets)
            captured['observer']=value.copy()
            return value
        rt.wrench_estimator.estimate=observe
        started=time.perf_counter()
        mujoco.mj_step = blocked
        try:
            try:
                rt.step()
            except _StopBeforeIntegration:
                pass
        finally:
            mujoco.mj_step = original_step
            branch_timings.append(1000*(time.perf_counter()-started))
        packet = rt.measurement_adapter.last_packets[1 - remote_arm]
        receiver=1-remote_arm
        details=dict(observer=captured['observer'][receiver],
            reaching=rt.controller.reach_filter_state_by_arm[receiver].copy(),
            admittance=np.r_[rt.hf_nodes[receiver].x,rt.hf_nodes[receiver].v,rt.hf_nodes[receiver].acceleration],
            rbf_reference=rt.locals[receiver].reference.qdot_r.copy())
        return rt.data.ctrl[setup["arm_actuators"][own]].copy(), packet,details

    # Baseline branch is reconstructed with no remote mutation for each field.
    for receiver in (0, 1):
        sender = 1 - receiver
        record = {}
        for field in fields:
            own_base, packet_base, details_base = branch(sender, None)
            own_changed, packet_changed, details_changed = branch(sender, field)
            for label,tau,details in (('baseline',own_base,details_base),('mutated',own_changed,details_changed)):
                raw[f'arm{receiver}_{field}_{label}_tau']=tau
                for name,value in details.items():
                    raw[f'arm{receiver}_{field}_{label}_{name}']=value
            record[field] = {
                "observer_packet_change": _packet_difference(packet_base, packet_changed),
                "final_own_torque_change": float(np.max(np.abs(own_base - own_changed))),
                "control_state_changes":{k:float(np.max(abs(details_base[k]-details_changed[k]),initial=0)) for k in details_base},
                "physical_steps": 0,
            }
        result[str(receiver)] = record
    historical={}
    for receiver in (0,1):
        baseline,_,bdetails=branch(1-receiver,None,legacy=True)
        changed,_,details=branch(1-receiver,'ctrl',legacy=True)
        raw[f'legacy_arm{receiver}_baseline_tau']=baseline
        raw[f'legacy_arm{receiver}_mutated_tau']=changed
        raw[f'legacy_arm{receiver}_baseline_observer']=bdetails['observer']
        raw[f'legacy_arm{receiver}_mutated_observer']=details['observer']
        historical[str(receiver)]=dict(
            classification='NONCOMPLIANT',remote_torque_delta_Nm=1.,physical_steps=0,
            observer_change=float(np.max(abs(details['observer']-bdetails['observer']))),
            own_next_torque_change=float(np.max(abs(changed-baseline))))
    np.savez_compressed(OUT/'CONTROL_CHAIN_COUNTERFACTUAL_RAW.npz',**raw)
    return {
        "bootstrap_packets":bootstrap_packets,
        "historical_A0_reproduction":historical,
        "strict_full_control_chain_passed": all(
            row["observer_packet_change"] == 0.0 and row["final_own_torque_change"] == 0.0 and all(v==0 for v in row["control_state_changes"].values())
            for arm in result.values() for row in arm.values()
        ),
        "computation_ms":dict(first_applied_fixture_tick=first_tick_ms,dry_branch_mean=float(np.mean(branch_timings)),dry_branch_peak=float(np.max(branch_timings)),dry_branch_count=len(branch_timings),scope="qualification fixture only, not 36s runtime timing"),
        "fixture_time_s":float(base_runtime.data.time),
        "frozen_tick":int(base_runtime.offset),
        "records": result,
        "tested_chain": ["local_measurement_adapter", "observer", "primary", "local_reaching", "full_band_admittance", "RBF", "final_torque"],
        "physical_integration_steps_per_branch": 0,
    }


def acceleration_audit(env) -> dict[str, Any]:
    estimator = frozen.NominalWrenchEstimator(demo.XML_PATH)
    adapter = frozen.LocalMeasurementAdapter(demo.XML_PATH)
    packets = adapter.collect_local_measurement_packets(env.model, env.data)
    qacc_errors, body_errors = [], []
    for packet in packets:
        arm = packet.arm
        ids = adapter.dof_adrs[arm]
        qacc_errors.append(packet.joint_acceleration_causal - env.data.qacc[ids])
        expected = []
        for body_id in packet.body_ids:
            a = np.zeros(6)
            mujoco.mj_objectAcceleration(env.model, env.data, mujoco.mjtObj.mjOBJ_BODY,
                                         int(body_id), a, 0)
            expected.append(a)
        body_errors.append(packet.body_accelerations_world - np.asarray(expected))
    qacc_errors = np.asarray(qacc_errors)
    body_errors = np.asarray(body_errors)
    return {
        "causal_kinematics_status": "INITIALIZATION_ONLY; trajectory accuracy is in STAGE_A_ACCURACY.json",
        "causal_joint_acceleration_rms": np.sqrt(np.mean(qacc_errors ** 2, axis=0)),
        "causal_joint_acceleration_peak": np.max(np.abs(qacc_errors), axis=0),
        "sensor_proxy_body_acceleration_rms": np.sqrt(np.mean(body_errors ** 2, axis=(0, 1))),
        "sensor_proxy_body_acceleration_peak": float(np.max(np.abs(body_errors))),
        "formal_source": frozen.LOCAL_ACCELERATION_SOURCE,
        "future_samples": 0,
        "zero_phase_filters": 0,
        "observer_distal_compensation_retained": True,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    context, runtime, params, calibration, env = _prepare()
    try:
        from developsuit.p4_s3.contracts import check
        _write(OUT / "PHYSICAL_CONTRACT_CHECKS.json",check(env))
        chain = control_chain_isolation(runtime)
        observer = observer_isolation(env)
        physical = physical_coupling_probe(env)
        acceleration = acceleration_audit(env)
        _write(OUT / "MEASUREMENT_TIMELINE.json",dict(
            pregrasp_last_sample_s=chain["bootstrap_packets"][0]["sample_time_s"],
            pregrasp_available_s=chain["bootstrap_packets"][0]["available_time_s"],
            frozen_tick_time_s=float(runtime.data.time),
            packets=[dict(arm=p.arm,sample_time_s=p.timestamp,
                available_time_s=p.sample_available_time,
                age_at_control_s=float(runtime.data.time)-p.timestamp)
                for p in runtime.measurement_adapter.last_packets],
            acquisition_after_completed_step=True,observer_forward_calls=0,
            bootstrap="last completed pregrasp sample before weld activation, not activation forward",
            integrator=int(runtime.model.opt.integrator)))
        _write(OUT / "OBSERVER_INFORMATION_ISOLATION.json", observer)
        _write(OUT / "PHYSICAL_COUPLING_SEPARATE_PROBE.json", physical)
        _write(OUT / "LOCAL_ACCELERATION_AUDIT.json", acceleration)
        _write(OUT / "CONTROL_CHAIN_FIREWALL.json", chain)
        _write(OUT / "STAGE_B_STATUS.json", {
            "classification": "PENDING_PHYSICAL_AND_CLOSED_LOOP_QUALIFICATION" if observer["strict_comm100_observer_passed"] and chain["strict_full_control_chain_passed"] else "P4S3-COMMUNICATION-LEAKAGE",
            "observer_information_isolation": observer["strict_comm100_observer_passed"],
            "full_control_chain_isolation": chain["strict_full_control_chain_passed"],
            "acceleration_source": frozen.LOCAL_ACCELERATION_SOURCE,
            "short_closed_loop": "NOT_RUN",
            "matched_36s": "NOT_RUN",
            "reason": "Stage B only; consult STAGE_A_ACCURACY.json and final QUALIFICATION_STATUS.json for physical/closed-loop gates.",
        })
        _write(OUT / "PREGRASP_AUDIT.json", context["audit"])
        print(json.dumps(_safe({"observer": observer, "chain": chain, "acceleration": acceleration}), ensure_ascii=False, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
