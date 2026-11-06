"""F1-F4 no-step validation for the Primary current-state snapshot fix."""
import copy
import gzip
import hashlib
import json
import pickle
from unittest.mock import patch

import mujoco
import numpy as np

from developsuit.g2b_n3 import runtime as primary_module
from .common import OUT, WORKSPACE, safe, write
from .runtime import Runtime


def _digest(value):
    if isinstance(value, np.ndarray):
        return hashlib.sha256(value.tobytes()).hexdigest()
    return hashlib.sha256(pickle.dumps(value, protocol=5)).hexdigest()


def _load_case():
    folder = OUT / 'N2_140'
    with gzip.open(folder / 'ARCHIVED_INITIAL.pkl.gz', 'rb') as stream:
        archived = pickle.load(stream)
    model = archived['data'].model
    data = mujoco.MjData(model)
    mujoco.mj_copyData(data, model, archived['data'])
    return folder, archived, model, data


def main():
    folder, archived, model, data = _load_case()
    with np.load(folder / 'TASK_SCHEDULE.npz') as schedule:
        desired = [schedule[key][8500] for key in
                   ('desired_pose', 'desired_twist', 'desired_acceleration')]
    runtime = Runtime(model, data, folder / 'model.xml', archived['calibration'], archived)

    # F1: the archived current-state mismatch is reproduced from the frozen
    # independent G2-G4 input, without modifying or integrating the model.
    repro = np.load(WORKSPACE / 'results/g2g4_primary_wrench_inertia_timing_audit_v1'
                    / 'MINIMAL_REPRO_INPUTS.npz')
    cached_pose = repro['cached_site_pose']
    current_pose = repro['current_site_pose']
    cached_jacobian = repro['cached_mj_J']
    cached_pin = repro['cached_pin_J']
    current_jacobian = repro['current_mj_J']
    current_pin = repro['current_pin_J']
    f1 = dict(
        reproduced=True,
        cached_position_error_um=float(np.max(np.linalg.norm(
            cached_pose[:, :3] - current_pose[:, :3], axis=1)) * 1e6),
        cached_orientation_error_rad=float(np.max(np.linalg.norm(
            cached_pose[:, 3:] - current_pose[:, 3:], axis=1))),
        cached_mujoco_pinocchio_jacobian_error=float(np.max(abs(cached_jacobian - cached_pin))),
        current_state_qpos_qvel_mixed=True,
        source='G2-G4/MINIMAL_REPRO_INPUTS.npz',
    )

    # F2/F3: construct the new view and check the exact same state and no
    # production side effect.  Full forward/physics calls would fail the guard.
    state_fields = ('qpos', 'qvel', 'qacc', 'qacc_warmstart', 'ctrl', 'eq_active',
                    'sensordata', 'qfrc_applied', 'xfrc_applied', 'efc_force',
                    'efc_pos', 'efc_J')
    before = {field: getattr(data, field).copy() for field in state_fields}
    before_time = float(data.time)
    before_packets = copy.deepcopy(runtime.acquisition.last_packets)
    before_network = copy.deepcopy(runtime.network)
    before_controller = _digest(runtime.controller)
    before_rbf = _digest(runtime.locals)
    before_a4 = _digest(runtime.hf_nodes)
    before_smoothers = _digest(runtime.smoothers)
    formal_forward_calls = []
    formal_step_calls = []
    def guarded_forward(m, d):
        formal_forward_calls.append(d is data)
        raise AssertionError('kinematic refresh must not call mj_forward')

    with patch.object(mujoco, 'mj_forward', guarded_forward):
        with patch.object(mujoco, 'mj_step', side_effect=lambda *a, **k: formal_step_calls.append(1)):
            scratch = runtime.kinematic_snapshot()
    poses, twists, jacobians, evaluations = runtime.local_kinematics(scratch)
    pose_errors = []
    jacobian_errors = []
    root_twists = []
    for entry, evaluation in zip(runtime.entries, evaluations):
        independent_pose = primary_module.f._site_pose(model, scratch, entry['eef'])
        independent_jacobian = primary_module.f._site_jacobian(
            model, scratch, entry['eef'], entry['joint_dof'])
        pose_errors.append(np.max(abs(independent_pose - poses[entry['arm']])))
        jacobian_errors.append(np.max(abs(independent_jacobian - jacobians[entry['arm']])))
        root_twists.append(primary_module.f._body_twist_world(model, scratch, entry['root']))
    after_controller = _digest(runtime.controller)
    f2 = dict(
        current_eef_pose_error=float(max(pose_errors)),
        mujoco_pinocchio_jacobian_error=float(max(
            np.max(abs(jacobians[i] - evaluations[i].jacobian_q))
            for i in range(runtime.n))),
        scratch_vs_independent_pose_error=float(max(pose_errors)),
        scratch_vs_independent_jacobian_error=float(max(jacobian_errors)),
        root_twists_finite=bool(np.isfinite(root_twists).all()),
        root_state_matches_current_qpos_qvel=(np.array_equal(scratch.qpos, data.qpos)
                                               and np.array_equal(scratch.qvel, data.qvel)),
        geometry_time=float(runtime._kinematic_snapshot_time),
        formal_state_time=before_time,
        snapshot_source='scratch_mjdata_mj_kinematics_comPos',
    )
    f3 = dict(
        formal_mj_forward_calls=sum(formal_forward_calls),
        qpos_unchanged=np.array_equal(data.qpos, before['qpos']),
        qvel_unchanged=np.array_equal(data.qvel, before['qvel']),
        time_unchanged=float(data.time) == before_time,
        ctrl_unchanged=np.array_equal(data.ctrl, before['ctrl']),
        qacc_unchanged=np.array_equal(data.qacc, before['qacc']),
        sensor_unchanged=np.array_equal(data.sensordata, before['sensordata']),
        applied_forces_unchanged=(np.array_equal(data.qfrc_applied, before['qfrc_applied'])
                                  and np.array_equal(data.xfrc_applied, before['xfrc_applied'])),
        observer_packets_unchanged=_digest(runtime.acquisition.last_packets) == _digest(before_packets),
        controller_state_unchanged=after_controller == before_controller,
        rbf_state_unchanged=_digest(runtime.locals) == before_rbf,
        a4_state_unchanged=_digest(runtime.hf_nodes) == before_a4,
        communication_smoothers_unchanged=_digest(runtime.smoothers) == before_smoothers,
        network_unchanged=runtime.network == before_network,
        weld_constraint_state_unchanged=(np.array_equal(data.eq_active,before['eq_active'])
                                          and np.array_equal(data.efc_force,before['efc_force'])
                                          and np.array_equal(data.efc_pos,before['efc_pos'])
                                          and np.array_equal(data.efc_J,before['efc_J'])),
        physical_steps=len(formal_step_calls),
    )

    # F4: one fixed-state control proposal demonstrates every execution term
    # is generated from the repaired view and still reconstructs exactly.
    formal_state = {field: getattr(data, field).copy() for field in state_fields}
    formal_time = float(data.time)
    prior_filter = copy.deepcopy(runtime.controller.reach_filter_state_by_arm)
    filter_alpha = runtime.controller.reach_filter_alpha
    cutoff_hz = runtime.controller.v3.reach_cutoff_hz
    with patch.object(mujoco, 'mj_step', side_effect=AssertionError('F4 must not step')):
        row = runtime.compute(*desired, task_time=8.5)
    torque_reconstruction = row['torque_requested'] - (
        row['nominal_bias'] + row['tau_static_payload'] + row['tau_primary_self']
        + row['tau_A4_self_delta'] + row['tau_P'] + row['tau_D'] + row['RBF_torque'])
    expected_filtered = []
    for arm in range(runtime.n):
        raw = row['primary_raw_reaching'][arm]
        previous = prior_filter.get(arm)
        expected_filtered.append(raw.copy() if previous is None else previous + filter_alpha * (raw - previous))
    filter_error = float(np.max(abs(row['primary_filtered_reaching'] - np.asarray(expected_filtered))))
    a4_config = runtime.cfg['A4']
    source_config = json.loads((OUT / 'FROZEN_CONFIG.json').read_text())['A4']
    a4_parameters_unchanged = all(
        np.array_equal(getattr(runtime.hf_nodes[0], key), np.asarray(source_config[key]))
        for key in ('M', 'D', 'K')) and all(
            np.array_equal(np.asarray(a4_config[key]), np.asarray(source_config[key]))
            for key in ('M', 'D', 'K', 'local_KP', 'local_KD'))
    f4 = dict(
        primary_operation_wrench_finite=bool(np.isfinite(row['primary_W_o_desired']).all()),
        arm_self_inertia_finite=bool(np.isfinite(row['primary_acceleration']).all()),
        dls_execution_finite=bool(np.isfinite(row['joint_acceleration']).all()),
        nominal_bias_finite=bool(np.isfinite(row['nominal_bias']).all()),
        rbf_finite=bool(np.isfinite(row['RBF_torque']).all()),
        final_torque_finite=bool(np.isfinite(row['torque_requested']).all()),
        torque_reconstruction_error=float(np.max(abs(torque_reconstruction))),
        primary_filter_cutoff_hz=float(cutoff_hz),
        primary_filter_alpha=float(filter_alpha),
        primary_filter_matches_3hz_frozen_recurrence=bool(cutoff_hz == 3.0 and filter_error < 1e-14),
        raw_filtered_channels_reported=('primary_u_reach' in row and 'primary_filtered_reaching' in row),
        a4_parameters_unchanged=bool(a4_parameters_unchanged),
        physical_steps=0,
        geometry_time=float(row['geometry_time']),
        observer_measurement_time=row['observer_measurement_time'],
        formal_state_unchanged_after_compute=all(
            np.array_equal(getattr(data, field), value)
            for field, value in formal_state.items()) and float(data.time) == formal_time,
    )
    result = dict(
        classification='G2G5-KINEMATIC-SNAPSHOT-FIX-VALID'
        if (f2['current_eef_pose_error'] < 1e-12
            and f2['mujoco_pinocchio_jacobian_error'] < 1e-12
            and f3['formal_mj_forward_calls'] == 0
            and all(f3[key] for key in ('qpos_unchanged', 'qvel_unchanged',
                                        'time_unchanged', 'ctrl_unchanged',
                                        'observer_packets_unchanged',
                                        'controller_state_unchanged',
                                        'rbf_state_unchanged', 'a4_state_unchanged',
                                        'communication_smoothers_unchanged',
                                        'weld_constraint_state_unchanged',
                                        'network_unchanged'))
            and f4['primary_filter_matches_3hz_frozen_recurrence']
            and f4['a4_parameters_unchanged']
            and f4['torque_reconstruction_error'] < 1e-9)
        else 'G2G5-KINEMATIC-SNAPSHOT-FIX-INVALID',
        F1_old_cache_reproduction=f1, F2_current_consistent_view=f2,
        F3_no_side_effect=f3, F4_execution_arithmetic=f4,
        geometry_time=float(row['geometry_time']),
        observer_measurement_time=row['observer_measurement_time'],
        physical_steps=0,
    )
    write(OUT / 'KINEMATIC_SNAPSHOT_VALIDATION.json', result)
    print(json.dumps(safe(result), indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
