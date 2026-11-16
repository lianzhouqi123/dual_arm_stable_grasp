"""One numerical definition for all CoMLA composite-transport experiments.

No simulator/controller import, pickle loading, smoothing, or physical integration.
The canonical contact is the completed t-1 ms official Observer packet, transported
to each current EEF in world axes; the resultant grasp origin is the actual COM.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "results/circle_with_noise_20261108"
VARIANTS = {"ablation": ("B0", "B1", "B2", "B3"),
            "comparison": ("Proposed", "Liu", "Carriero"),
            "generalization": ("G1", "G2", "G3", "G4")}
LABELS = {"G1": "N2_140", "G2": "N3_COM120", "G3": "N3_ASYMMETRIC", "G4": "N4_SYMMETRIC"}
ARMS = {"G1": 2, "G2": 3, "G3": 3, "G4": 4}
METRICS = ("position_rms_mm", "position_peak_mm", "orientation_rms_deg", "orientation_peak_deg",
           "internal_force_rms_N", "internal_moment_rms_Nm", "torque_rate_rms_Nm_s",
           "max_applied_torque_Nm", "max_torque_rate_Nm_s")
WINDOW = (17000, 25000)


def safe(value):
    if isinstance(value, dict): return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)): return [safe(v) for v in value]
    if isinstance(value, np.ndarray): return safe(value.tolist())
    if isinstance(value, np.generic): return safe(value.item())
    if isinstance(value, Path): return str(value)
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Inputs:
    """Track every archive actually opened and reject mutations after analysis."""
    def __init__(self): self.before = {}

    def track(self, path):
        path = Path(path).resolve()
        if path not in self.before: self.before[path] = sha(path)
        return path

    def json(self, path): return read(self.track(path))

    def npz(self, path, keys=None):
        path = self.track(path)
        with np.load(path, allow_pickle=False) as data:
            return {k: data[k] for k in (data.files if keys is None else keys) if k in data.files}

    def verify(self):
        changed = [str(p) for p, digest in self.before.items() if sha(p) != digest]
        if changed: raise RuntimeError("Input changed during offline analysis: " + repr(changed))
        return {str(p): digest for p, digest in sorted(self.before.items())}


def skew(v):
    v = np.asarray(v)
    result = np.zeros(v.shape[:-1] + (3, 3))
    x, y, z = np.moveaxis(v, -1, 0)
    result[..., 0, 1] = -z; result[..., 0, 2] = y
    result[..., 1, 0] = z; result[..., 1, 2] = -x
    result[..., 2, 0] = -y; result[..., 2, 1] = x
    return result


def grasp_matrix(points, com):
    points, com = np.asarray(points), np.asarray(com)
    n = points.shape[-2]
    G = np.zeros(points.shape[:-2] + (6, 6*n))
    for arm in range(n):
        G[..., :3, 6*arm:6*arm+3] = np.eye(3)
        G[..., 3:, 6*arm+3:6*arm+6] = np.eye(3)
        G[..., 3:, 6*arm:6*arm+3] = skew(points[..., arm, :] - com)
    return G


def transport_wrench(contact, source, target):
    result = np.array(contact, dtype=float, copy=True)
    result[..., 3:] += np.cross(np.asarray(source)-np.asarray(target), result[..., :3])
    return result


def project_internal(points, com, contact, chunk=512):
    """Euclidean P_I=I-pinv(G)G, all 6n channels; no desired Internal subtraction."""
    n = contact.shape[1]
    internal = np.empty_like(contact)
    audit = dict(minimum_rank=6, minimum_singular_value=float("inf"),
                 nullspace_norm_max=0., projector_idempotency_max=0., projector_symmetry_max=0.,
                 pinv_vs_full_row_rank_solve_max=0.)
    for start in range(0, len(contact), chunk):
        stop = start+chunk
        G = grasp_matrix(points[start:stop], com[start:stop])
        pinv = np.linalg.pinv(G, rcond=1e-12)
        P = np.eye(6*n)-pinv@G
        flat = contact[start:stop].reshape(-1, 6*n)
        fi = (P@flat[..., None])[..., 0]
        internal[start:stop] = fi.reshape(-1, n, 6)
        singular = np.linalg.svd(G, compute_uv=False)
        audit["minimum_rank"] = min(audit["minimum_rank"], int(np.min(np.sum(singular>singular[:, :1]*1e-12, axis=1))))
        audit["minimum_singular_value"] = min(audit["minimum_singular_value"], float(singular.min()))
        audit["nullspace_norm_max"] = max(audit["nullspace_norm_max"], float(np.linalg.norm((G@fi[..., None])[..., 0], axis=1).max()))
        audit["projector_idempotency_max"] = max(audit["projector_idempotency_max"], float(np.max(abs(P@P-P))))
        audit["projector_symmetry_max"] = max(audit["projector_symmetry_max"], float(np.max(abs(P-P.swapaxes(-1, -2)))))
        if audit["minimum_rank"] == 6:
            alternative = np.eye(6*n)-G.swapaxes(-1, -2)@np.linalg.solve(G@G.swapaxes(-1, -2), G)
            audit["pinv_vs_full_row_rank_solve_max"] = max(audit["pinv_vs_full_row_rank_solve_max"], float(np.max(abs(P-alternative))))
    audit["status"] = "PASS" if (audit["minimum_rank"] == 6 and audit["nullspace_norm_max"]<1e-8
        and audit["projector_idempotency_max"]<1e-10 and audit["projector_symmetry_max"]<1e-10) else "FAIL"
    # The actual geometric dual map used by the n-arm Primary.
    H = np.tile(np.eye(6), (1, n))/np.sqrt(n)
    blocks = np.tile(np.eye(6), (n, 1, 1))
    blocks[:, :3, 3:] = -skew(points[0]-com[0])
    B = blocks.reshape(1, 6*n, 6)
    T = H@B
    audit["common_extraction_shape"] = list(H.shape)
    audit["common_H_Ht_error"] = float(np.max(abs(H@H.T-np.eye(6))))
    audit["common_dual_geometry_error"] = float(np.max(abs(grasp_matrix(points[:1], com[:1])@H.T-T.swapaxes(-1, -2))))
    if audit["common_H_Ht_error"]>=1e-10 or audit["common_dual_geometry_error"]>=1e-10:
        audit["status"] = "FAIL"
    return internal, audit


def instant_internal(internal):
    return (np.sqrt(np.mean(np.sum(internal[..., :3]**2, axis=-1), axis=1)),
            np.sqrt(np.mean(np.sum(internal[..., 3:]**2, axis=-1), axis=1)))


def weighted_rms(values, weights):
    values, weights = np.asarray(values), np.asarray(weights)
    if len(values) != len(weights) or not len(values) or np.any(weights<=0):
        raise ValueError("Positive sample durations and nonempty matching values required")
    square = np.mean(values.reshape(len(values), -1)**2, axis=1)
    return float(np.sqrt(np.sum(weights*square)/np.sum(weights)))


def torque_rates(tau, timestamps, ticks):
    """Use the preceding actual sample; never differentiate across a missing tick."""
    tau = np.asarray(tau).reshape(len(tau), -1)
    rate = np.full_like(tau, np.nan, dtype=float)
    dt = np.diff(timestamps)
    valid = (np.diff(ticks)==1) & (dt>0) & np.isfinite(dt)
    indices = np.flatnonzero(valid)+1
    rate[indices] = np.diff(tau, axis=0)[valid]/dt[valid, None]
    return rate, valid


def pose_errors(actual, desired, actual_com):
    Ra = Rotation.from_quat(actual[:, [4, 5, 6, 3]])
    Rd = Rotation.from_quat(desired[:, [4, 5, 6, 3]])
    offsets = Ra.inv().apply(actual_com-actual[:, :3])
    offset = np.median(offsets, axis=0)
    desired_com = desired[:, :3]+Rd.apply(np.broadcast_to(offset, (len(actual), 3)).copy())
    reconstructed = actual[:, :3]+Ra.apply(np.broadcast_to(offset, (len(actual), 3)).copy())
    ep = np.linalg.norm(desired_com-actual_com, axis=1)*1000
    eR = np.rad2deg((Rd*Ra.inv()).magnitude())
    return ep, eR, desired_com, dict(reference="payload COM, SI body_ipos fixed in payload frame",
        COM_offset_body_m=offset, COM_offset_constancy_max_m=float(np.max(abs(offsets-offset))),
        COM_reconstruction_max_m=float(np.max(abs(reconstructed-actual_com))),
        quaternion_norm_error=float(max(np.max(abs(np.linalg.norm(actual[:, 3:], axis=1)-1)), np.max(abs(np.linalg.norm(desired[:, 3:], axis=1)-1)))))


def model_geometry(path, inputs):
    tree = ET.parse(inputs.track(path)).getroot()
    body = tree.find("./worldbody/body[@name='transport_object']")
    sites = body.findall("site")
    grasps = [site for site in sites if site.get("name", "").startswith("grasp_on_object_")]
    positions = np.array([np.fromstring(site.get("pos", "0 0 0"), sep=" ") for site in grasps])
    cylinder = body.find("geom[@name='transport_object_geom']")
    center = np.fromstring(cylinder.get("pos", "0 0 0"), sep=" ")
    xy = positions[:, :2]-center[:2]
    joints={};qpos=0;dof=0
    for element in tree.find('worldbody').iter():
        if element.tag not in ('joint','freejoint'):continue
        joint_type='free' if element.tag=='freejoint' else element.get('type','hinge')
        nq,nv={'free':(7,6),'ball':(4,3),'slide':(1,1),'hinge':(1,1)}[joint_type]
        joints[element.get('name')]=dict(qpos=qpos,dof=dof,stiffness=float(element.get('stiffness','0')))
        qpos+=nq;dof+=nv
    mounts=[];mount_qpos=[];stiffness=[];bases=[]
    for arm in range(len(grasps)):
        suffix='' if arm==0 else f'_{arm+1}'
        mount=[joints[name+suffix] for name in ('mount_dx','mount_dy','mount_dz','mount_roll','mount_pitch','mount_yaw')]
        mounts.append([j['dof'] for j in mount]);mount_qpos.append([j['qpos'] for j in mount]);stiffness.append([j['stiffness'] for j in mount])
        bases.append([joints[name+suffix]['qpos'] for name in ('base_x','base_y','base_yaw')])
    return dict(n=len(grasps), grasp_positions_body_m=positions,
                cylinder_axis_angles_deg=np.mod(np.rad2deg(np.arctan2(xy[:, 1], xy[:, 0])), 360),
                grasp_radius_m=np.linalg.norm(xy, axis=1),
                payload_cylinder_radius_m=float(cylinder.get("size").split()[0]),
                payload_mass_kg=sum(float(geom.get("mass", 0)) for geom in body.findall("geom")),
                symmetry_reference="payload cylinder axis; COM is offset from this axis",
                mount_dofs=mounts,mount_qpos=mount_qpos,mount_stiffness=stiffness,base_planar_qpos=bases,
                model_nq=qpos,model_nv=dof)


def paths_for(kind, variant, source):
    if kind == "ablation":
        folder = source/"raw"/variant
        return dict(raw=folder/"closed_loop.npz", status=folder/"run_status.json",
                    schedule=source/"full"/f"{variant}_full36/task_schedule.npz",
                    model=source/"source_snapshot/developsuit/assets/robots/mobile_robot.xml",
                    config=source/"EXPERIMENT_CONFIGURATION.json", noise=source/"disturbance/matched_disturbance.npz")
    if kind == "comparison":
        internal = {"Proposed": "B0", "Liu": "LIU", "Carriero": "CARRIERO"}[variant]
        return dict(raw=source/"raw"/f"{variant}_raw.npz", status=source/"audit"/f"{variant}_run_status.json",
                    schedule=source/"full"/f"{internal}_full36/task_schedule.npz",
                    model=source/"source_snapshot/developsuit/assets/robots/mobile_robot.xml",
                    config=source/"EXPERIMENT_CONFIGURATION.json", noise=source/"raw/frozen_disturbance.npz")
    folder = source/"inputs"/LABELS[variant]
    return dict(raw=source/"raw"/f"{variant}_{LABELS[variant]}_RAW.npz", status=source/"logs"/f"{variant}_STATUS.json",
                schedule=folder/"TASK_SCHEDULE.npz", model=folder/"model.xml",
                config=source/"CONFIG_FROZEN.json", noise=source/"disturbances"/f"{variant}_DISTURBANCE.npz")


RAW_KEYS = ("time", "global_index", "task_tick", "native_time", "post_native_time", "native_time_after",
    "qpos", "qvel", "object_pose", "desired_pose", "payload_pose_actual", "payload_pose_desired",
    "payload_pos", "payload_quat", "payload_pos_des", "payload_quat_des", "payload_COM_world",
    "evaluation_payload_COM_world", "eval_payload_COM_world", "eval_payload_rotation_world",
    "evaluation_payload_rotation_world", "actual_eef_pose_fresh", "eef_pose_world", "eval_eef_points_world",
    "contact_control_world", "raw_sensor_time", "eval_contact_world_sample", "eval_measurement_eef_points_world",
    "eval_observer_timestamp", "physical_contact_wrench", "observer_sample_time", "eef_from_packet",
    "actual_applied_torque", "applied_joint_torque", "applied_torque", "requested_torque", "requested_joint_torque",
    "base_disturbance", "shared_disturbance", "disturbance_applied_reference", "disturbance_active",
    "base_mount_qpos", "base_mount_position", "base_mount_velocity", "base_pose_world", "weld_active", "weld_active_logged",
    "weld_constraint_rows", "weld_constraint_residual", "warning_counts", "solver_warning_count", "finite",
    "force_reference_enabled", "eef_feedback_enabled", "primary_calls", "execution_calls", "RBF_torque",
    "a4_effective_reference_jet", "a4_position_feedback", "a4_velocity_feedback", "primary_eef_acceleration",
    "local_RBF_update_counts", "control_tick", "communication_epoch", "measurement_feedback_age",
    "communication_age_s", "control_updated", "control_update_index", "correction_update",
    "grasp_matrix", "eval_grasp_matrix", "reference_monitor_exceeded", "actuator_ctrl_readback",
    "actuator_qfrc_readback", "actual_generalized_arm_torque", "actuator_qfrc_readback",
    "applied_torque_readback", "installed_control", "joint_limit_exceeded", "applied_saturation",
    "actual_qfrc_applied","qfrc_applied_logged","disturbance_applied_generalized_force")


@dataclass
class Result:
    row: dict
    diagnostics: dict
    curves: dict
    source: Path
    paths: dict


def unavailable(kind, variant, source, reason, status="NOT_AVAILABLE"):
    return Result(dict(method="CoMLA" if variant=="Proposed" else variant,
                       variant=variant, n=ARMS.get(variant, 2), status=status,
                       **dict.fromkeys(METRICS)), dict(status=status, reason=reason), {}, source,
                  paths_for(kind, variant, source))


def analyze_run(kind, variant, source, inputs):
    source = Path(source).resolve()
    paths = paths_for(kind, variant, source)
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing: return unavailable(kind, variant, source, {"missing": missing})
    try:
        return _analyze_run(kind, variant, source, paths, inputs)
    except (ValueError, KeyError, IndexError, np.linalg.LinAlgError) as exc:
        return unavailable(kind, variant, source, repr(exc), "FAIL")


def _analyze_run(kind, variant, source, paths, inputs):
    cfg, status = inputs.json(paths["config"]), inputs.json(paths["status"])
    if cfg.get("scenario") != "circle_with_noise" or cfg.get("disturbance_window_ticks") != list(WINDOW):
        raise ValueError("Not the frozen simultaneous composite task; separated stages are rejected")
    schedule = inputs.npz(paths["schedule"], ("time", "phase_id", "desired_pose", "desired_twist", "mount_reference"))
    raw = inputs.npz(paths["raw"], RAW_KEYS)
    geometry = model_geometry(paths["model"], inputs)
    raw_schema=(paths['raw'].parent/'RAW_SCHEMA.json' if kind=='ablation' else source/'raw'/f'{variant}_SCHEMA.json' if kind=='generalization' else source/'audit'/f'{variant}_RAW_SCHEMA.json')
    seal=inputs.json(raw_schema) if raw_schema.exists() else {}
    original_digest=seal.get('raw_sha256',seal.get('sha256'))
    archive_hash_ok=original_digest is None or sha(paths['raw'])==original_digest
    ticks = raw.get("global_index", raw.get("task_tick")).astype(int)
    time = ticks*.001
    physical_time = raw.get("native_time", raw["time"])
    after = raw.get("native_time_after", raw.get("post_native_time"))
    weights = after-physical_time
    mask = (ticks>=WINDOW[0]) & (ticks<WINDOW[1])
    indices = np.flatnonzero(mask)
    if not len(indices): raise ValueError("Formal evaluation window missing")
    complete = np.array_equal(ticks[mask], np.arange(*WINDOW))
    n = geometry["n"]
    if kind == "ablation":
        actual, desired, com = raw["object_pose"], raw["desired_pose"], raw["evaluation_payload_COM_world"]
        points = raw["actual_eef_pose_fresh"][..., :3]
        contact, stamps = raw["contact_control_world"], raw["raw_sensor_time"]
        sample_ticks = np.rint(stamps*1000).astype(int)
        sample_indices = np.searchsorted(ticks, sample_ticks)
        valid = (sample_indices<len(ticks)) & (sample_indices>=0)
        clipped = np.clip(sample_indices, 0, len(ticks)-1)
        valid &= ticks[clipped] == sample_ticks
        source_points = points[clipped, np.arange(n)]
        saved_R = raw["evaluation_payload_rotation_world"]
        tau = raw["actual_applied_torque"]
        req = raw["requested_torque"]
        native_noise = raw["base_disturbance"]
    elif kind == "comparison":
        actual, desired, com = raw["payload_pose_actual"], raw["payload_pose_desired"], raw["eval_payload_COM_world"]
        points = raw["eval_eef_points_world"]
        contact, stamps = raw["eval_contact_world_sample"], raw["eval_observer_timestamp"]
        source_points = raw["eval_measurement_eef_points_world"]
        valid = np.isfinite(stamps)
        saved_R = raw["eval_payload_rotation_world"]
        tau, req = raw["applied_joint_torque"], raw["requested_joint_torque"]
        native_noise = raw["shared_disturbance"]
    else:
        actual = np.c_[raw["payload_pos"], raw["payload_quat"]]
        desired = np.c_[raw["payload_pos_des"], raw["payload_quat_des"]]
        com, points = raw["payload_COM_world"], raw["eef_pose_world"][..., :3]
        saved_R = Rotation.from_quat(actual[:, [4, 5, 6, 3]]).as_matrix()
        # V-D logs the newly completed t packet. Select its t-1 packet to
        # match the causal evaluation phase used in V-B and V-C.
        target = ticks[:, None]-1
        recorded = np.rint(raw["observer_sample_time"]*1000).astype(int)
        shifted = np.maximum(np.arange(len(ticks))-1, 0)
        contact = raw["physical_contact_wrench"][shifted]
        stamps = raw["observer_sample_time"][shifted]
        source_points = raw["eef_from_packet"][shifted]
        valid = recorded[shifted] == target
        tau, req = raw["applied_torque"], raw["requested_torque"]
        native_noise = raw["disturbance_applied_reference"]
    tau, req = tau.reshape(len(ticks), -1), req.reshape(len(ticks), -1)
    if tau.shape[1] != 6*n: raise ValueError("6n actuator channels required")
    age = time[:, None]-stamps
    packet_ok = bool(valid[mask].all() and np.max(abs(age[mask]-.001))<1e-8)
    transported = transport_wrench(contact[mask], source_points[mask], points[mask])
    internal, projection = project_internal(points[mask], com[mask], transported)
    force, moment = instant_internal(internal)
    position, orientation, desired_com, pose_audit = pose_errors(actual, desired, com)
    rate, continuous = torque_rates(tau, physical_time, ticks)
    rate_mask = mask & np.isfinite(rate).all(axis=1)
    original_body_points = np.einsum("nji,naj->nai", saved_R[mask], points[mask]-com[mask, None, :])
    native_G = grasp_matrix(original_body_points, np.zeros_like(com[mask])) if kind != "generalization" else grasp_matrix(points[mask], com[mask])
    saved_G = raw.get("eval_grasp_matrix", raw["grasp_matrix"])[mask]
    projection["saved_grasp_geometry_error"] = float(np.max(abs(native_G-saved_G)))
    expected = schedule["mount_reference"][ticks]
    noise_ok = np.array_equal(expected, native_noise)
    if geometry['model_nq']!=raw['qpos'].shape[1]:raise ValueError('Frozen MJCF joint addresses do not match RAW qpos')
    qfrc=raw.get('actual_qfrc_applied',raw.get('qfrc_applied_logged'))
    actual_mount_force=(qfrc[:,np.asarray(geometry['mount_dofs'])] if qfrc is not None else raw.get('disturbance_applied_generalized_force'))
    mount_stiffness=np.asarray(geometry['mount_stiffness'])
    force_error=float(np.max(abs(actual_mount_force-native_noise*mount_stiffness))) if actual_mount_force is not None else None
    physical_noise_ok=force_error is not None and force_error<1e-8
    inside = schedule["mount_reference"][WINDOW[0]:WINDOW[1]]
    tracking = schedule["desired_twist"][WINDOW[0]:WINDOW[1], :3]
    task_ok = (len(schedule["time"])==25000 and complete and (np.linalg.norm(tracking, axis=1)>0).all()
               and np.any(inside) and not schedule["mount_reference"][:WINDOW[0]].any() and noise_ok)
    if "disturbance_active" in raw: task_ok &= np.array_equal(raw["disturbance_active"], mask)
    row = dict(method="CoMLA" if variant=="Proposed" else variant, variant=variant, n=n,
               position_rms_mm=weighted_rms(position[mask], weights[mask]), position_peak_mm=float(position[mask].max()),
               orientation_rms_deg=weighted_rms(orientation[mask], weights[mask]), orientation_peak_deg=float(orientation[mask].max()),
               internal_force_rms_N=weighted_rms(force, weights[mask]), internal_moment_rms_Nm=weighted_rms(moment, weights[mask]),
               torque_rate_rms_Nm_s=weighted_rms(rate[rate_mask], weights[rate_mask]),
               max_applied_torque_Nm=float(np.max(abs(tau[mask]))), max_torque_rate_Nm_s=float(np.max(abs(rate[rate_mask]))))
    weld = raw.get("weld_active_logged", raw.get("weld_active"))
    warning_counts = raw.get("warning_counts")
    warning_count = int(np.max(warning_counts, axis=0).sum()) if warning_counts is not None else None
    finite = all(np.isfinite(a).all() for a in (raw["qpos"], raw["qvel"], tau, req, contact))
    if "finite" in raw: finite &= bool(raw["finite"].all())
    saturation = np.abs(tau-req)>1e-8
    completed = bool(status.get("completed", status.get("status")=="complete")) and not status.get("failure")
    expected_steps = 16500 if kind=="generalization" else 25000
    cadence = np.array_equal(ticks, np.arange(8500, 25000)) and np.max(abs(weights-.001))<1e-8
    control_count = len(ticks)
    comm = {"status": "NOT_AVAILABLE", "communication_update_count": None}
    calls_path = source/"raw"/f"{variant}_control_calls.json"
    events_path = source/"raw"/f"{variant}_communication_events.json"
    if kind == "comparison" and calls_path.exists() and events_path.exists():
        calls, events = inputs.json(calls_path), inputs.json(events_path)
        control_count = len(calls)
        sends = [e for e in events if e["event"]=="send"]
        receives = [e for e in events if e["event"]=="receive"]
        sender_times = np.unique([e["time"] for e in sends if e["sender"]==0])
        latency = [e.get("latency_s", 0.) for e in receives]
        comm = dict(status="PASS", communication_update_count=len(sender_times), send_packet_count=len(sends),
                    receive_packet_count=len(receives), median_communication_interval_s=float(np.median(np.diff(sender_times))),
                    receive_latency_min_s=float(min(latency)), receive_latency_max_s=float(max(latency)), evidence="recorded send/receive events")
    elif "communication_epoch" in raw or "control_tick" in raw:
        epochs = raw["communication_epoch"] if "communication_epoch" in raw else raw["control_tick"]//10
        count = len(np.unique(epochs))
        comm = dict(status="PASS", communication_update_count=count, median_communication_interval_s=.010,
                    expected_directed_packets=count*n*(n-1), evidence=("recorded communication_epoch" if kind=="ablation" else "reconstructed from recorded control_tick and frozen tick%10 branch; network events not exported"))
    validity = dict(finite_all=bool(finite), grasp_constraints_active=bool(weld.all()) if weld is not None else None,
        grasp_constraints_active_per_arm=np.all(weld, axis=0) if weld is not None else None,
        solver_failure_count=warning_count, max_applied_torque=row["max_applied_torque_Nm"],
        torque_saturation_fraction=float(np.mean(saturation)), torque_80Nm_exceeded_samples=int(np.sum(np.max(abs(tau), axis=1)>=80)),
        control_update_count=control_count, communication_update_count=comm["communication_update_count"],
        actual_simulation_duration=float(status["physical_steps"]*.001), actual_task_start_s=8.5 if kind=="generalization" else 0.,
        actual_task_end_s=float(after[-1]), evaluation_duration=float(np.sum(weights[mask])), raw_sample_count=len(ticks),
        evaluation_sample_count=int(mask.sum()), rate_difference_count=int(rate_mask.sum()),
        physics_steps=status["physical_steps"], complete_run=completed, cadence_pass=bool(cadence),
        maximum_step_error_s=float(np.max(abs(weights-.001))),
        whole_run_max_applied_torque_Nm=float(np.max(abs(tau))), whole_run_max_requested_torque_Nm=float(np.max(abs(req))))
    if "weld_constraint_rows" in raw: validity["six_weld_rows_each"] = bool((raw["weld_constraint_rows"]==6).all())
    if "reference_monitor_exceeded" in raw: validity["reference_monitor_exceeded_rows"] = int(np.any(raw["reference_monitor_exceeded"], axis=1).sum())
    checks = dict(complete_window=complete, composite_task_simultaneous=bool(task_ok),
        physical_mount_input_matches_K_reference=physical_noise_ok,
        original_RAW_sidecar_hash=archive_hash_ok,
        causal_packet_phase=packet_ok, COM_reference=pose_audit["COM_offset_constancy_max_m"]<1e-9,
        physical_internal_projection=projection["status"]=="PASS" and projection["saved_grasp_geometry_error"]<1e-9,
        finite=bool(finite), constraints=bool(weld.all()) if weld is not None else False,
        no_solver_warning=warning_count==0, no_saturation=not saturation.any(), torque_reference=float(np.max(abs(tau)))<80,
        run_completed=completed and status["physical_steps"]==expected_steps, cadence=bool(cadence),
        complete_rate_window=int(rate_mask.sum())==8000)
    flags = {}
    if kind=="ablation":
        expected_flags = {"B0": (1, 1), "B1": (0, 0), "B2": (1, 0), "B3": (0, 1)}[variant]
        flags = dict(expected=expected_flags,
            F_values=np.unique(raw["force_reference_enabled"]), R_values=np.unique(raw["eef_feedback_enabled"]),
            primary_calls_values=np.unique(raw["primary_calls"]), execution_calls_values=np.unique(raw["execution_calls"]),
            RBF_torque_peak_Nm=float(np.max(abs(raw["RBF_torque"]))),
            effective_admittance_jet_peak=float(np.max(abs(raw["a4_effective_reference_jet"]))),
            EEF_position_feedback_peak=float(np.max(abs(raw["a4_position_feedback"]))),
            EEF_velocity_feedback_peak=float(np.max(abs(raw["a4_velocity_feedback"]))))
        checks["actual_factor_flags"] = bool(np.all(raw["force_reference_enabled"]==expected_flags[0]) and np.all(raw["eef_feedback_enabled"]==expected_flags[1]))
        checks["Primary_both_arms_each_step"] = bool(np.all(raw["primary_calls"]==n) and np.all(raw["execution_calls"]==n))
        if not expected_flags[0]: checks["F_off_execution_jet_zero"] = flags["effective_admittance_jet_peak"]==0
        if not expected_flags[1]: checks["R_off_PD_zero"] = flags["EEF_position_feedback_peak"]==flags["EEF_velocity_feedback_peak"]==0
    formal_status = "PASS" if all(checks.values()) else "FAIL"
    row["status"] = formal_status
    per_arm = [dict(method=row["method"], n=n, arm=arm+1,
        internal_force_rms_N=weighted_rms(np.linalg.norm(internal[:, arm, :3], axis=1), weights[mask]),
        internal_moment_rms_Nm=weighted_rms(np.linalg.norm(internal[:, arm, 3:], axis=1), weights[mask])) for arm in range(n)]
    noise_values = inputs.npz(paths["noise"], ("injected", "filtered", "raw_white", "seed", "cutoff_Hz", "ramp_s", "clip_sigma", "calibration"))
    disturbances = dict(seed=int(noise_values["seed"]), filtered_RMS=np.sqrt(np.mean(noise_values["filtered"]**2, axis=0)),
        filtered_STD=np.std(noise_values["filtered"], axis=0), applied_RMS=np.sqrt(np.mean(noise_values["injected"]**2, axis=0)),
        applied_STD=np.std(noise_values["injected"], axis=0), applied_peak=np.max(abs(noise_values["injected"]), axis=0),
        cutoff_Hz=float(noise_values["cutoff_Hz"]), independent_raw_streams=all(not np.array_equal(noise_values["raw_white"][:, i], noise_values["raw_white"][:, j]) for i in range(n) for j in range(i)),
        actual_input_matches_schedule=noise_ok, input_array_sha256=hashlib.sha256(np.ascontiguousarray(native_noise).tobytes()).hexdigest(),
        calibration=noise_values.get("calibration", "stationary impulse-energy calibration; no finite-sequence correction"))
    base_motion = raw['qpos'][:,np.asarray(geometry['mount_qpos'])]
    disturbances['physical_mount_force_error_max']=force_error
    disturbances['physical_interface_verified']=physical_noise_ok
    if base_motion is not None:
        disturbances["actual_base_mount_RMS"] = np.sqrt(np.mean(base_motion[mask]**2, axis=0))
        disturbances["actual_base_mount_peak"] = np.max(abs(base_motion[mask]), axis=0)
    diagnostics = dict(status=formal_status, checks=checks, validity=validity, projection=projection, pose=pose_audit,
        RAW_provenance=dict(original_sidecar_sha256=original_digest,current_sha256=sha(paths['raw']),
                            original_sidecar_hash_available=original_digest is not None),
        geometry=geometry, factor_flags=flags, communication=comm, disturbances=disturbances, per_arm=per_arm,
        observer=dict(official_source="calibrated_contact_from_measurement; local F/T minus distal inertia; no constraint reaction substitution",
            canonical_packet_age_s=.001, evaluation_packet_age_min_s=float(age[mask].min()), evaluation_packet_age_max_s=float(age[mask].max()),
            packet_reference_transport_max_Nm=float(np.max(abs(transported[..., 3:]-contact[mask, :, 3:]))),
            acquisition=("current-completed packet shifted to previous completed sample" if kind=="generalization" else "previous completed control/evaluation packet")),
        initialization=dict(physics_pregrasp_steps=0 if kind=="generalization" else 8500,
                            protocol="fresh IK static closed-chain state at task t=8.5s" if kind=="generalization" else "from-zero dynamic grasp 0–8.5s"),
        source_status=status)
    diagnostics['pose']['body_origin_position_rms_mm_diagnostic_only'] = weighted_rms(
        1000*np.linalg.norm(desired[mask, :3]-actual[mask, :3], axis=1), weights[mask])
    diagnostics['validity'].update(position_3mm_exceeded_samples=int(np.sum(position[mask]>3)),
        orientation_2deg_exceeded_samples=int(np.sum(orientation[mask]>2)),
        tracking_reference_satisfied=bool(np.max(position[mask])<=3 and np.max(orientation[mask])<=2),
        maximum_torque_rate_time_s=float(time[mask][np.argmax(np.max(abs(rate[mask]), axis=1))]))
    curves = dict(time_s=time[mask], relative_time_s=time[mask]-17., sample_duration_s=weights[mask],
        position_error_mm=position[mask], orientation_error_deg=orientation[mask],
        internal_force_N=force, internal_moment_Nm=moment, internal_wrench_world=internal,
        observer_contact_world_at_current_eef=transported, torque_rate_Nm_s=rate[mask], applied_torque_Nm=tau[mask],
        actual_payload_COM_world=com[mask], desired_payload_COM_world=desired_com[mask],
        base_disturbance=native_noise[mask], actual_base_mount=base_motion[mask] if base_motion is not None else np.empty((len(indices), 0)))
    curves['actual_base_planar_pose']=raw['qpos'][mask][:,np.asarray(geometry['base_planar_qpos'])]
    curves['actual_mount_generalized_force']=actual_mount_force[mask] if actual_mount_force is not None else np.empty((len(indices),0))
    # Retain diagnostics for failed archives, but never promote them to formal table values.
    if formal_status != "PASS":
        diagnostics["nonformal_diagnostic_metrics"] = {k: row[k] for k in METRICS}
        row.update(dict.fromkeys(METRICS))
    return Result(row, diagnostics, curves, source, paths)
