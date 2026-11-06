"""Independent sampled replay of the repaired snapshot in all four rollouts."""
import gzip
import json
import pickle
from unittest.mock import patch

import mujoco
import numpy as np

from .common import OUT, safe, write
from .runtime import Runtime


LABELS = ('N2_140', 'N3_COM120', 'N3_ASYMMETRIC', 'N4_SYMMETRIC')


def validate(label):
    folder = OUT / label
    with gzip.open(folder / 'ARCHIVED_INITIAL.pkl.gz', 'rb') as stream:
        archived = pickle.load(stream)
    model = archived['data'].model
    data = mujoco.MjData(model)
    mujoco.mj_copyData(data, model, archived['data'])
    runtime = Runtime(model, data, folder / 'model.xml', archived['calibration'], archived)
    with np.load(folder / 'RAW.npz') as source:
        raw = {key: source[key].copy() for key in source.files}
    count = len(raw['time'])
    indices = np.unique(np.r_[np.arange(0, count, 1000), count - 1]).astype(int)
    pose_errors = []
    jacobian_errors = []
    root_pose_errors = []
    root_twist_errors = []
    eef_twist_errors = []
    state_errors = []
    forbidden = dict(forward=0, step=0)

    def no_forward(*args, **kwargs):
        forbidden['forward'] += 1
        raise AssertionError('sampled validation cannot call mj_forward')

    def no_step(*args, **kwargs):
        forbidden['step'] += 1
        raise AssertionError('sampled validation cannot integrate physics')

    with patch.object(mujoco, 'mj_forward', no_forward), patch.object(mujoco, 'mj_step', no_step):
        for index in indices:
            data.qpos[:] = raw['qpos'][index]
            data.qvel[:] = raw['qvel'][index]
            data.time = float(raw['geometry_time'][index])
            view = runtime.kinematic_snapshot()
            poses, twists, jacobians, evaluations = runtime.local_kinematics(view)
            state_errors.append(max(float(np.max(abs(view.qpos - raw['qpos'][index]))),
                                    float(np.max(abs(view.qvel - raw['qvel'][index]))),
                                    abs(float(view.time) - float(raw['geometry_time'][index]))))
            pose_errors.append(float(np.max(abs(poses - raw['actual_eef_pose'][index]))))
            jacobian_errors.append(float(np.max(abs(
                jacobians - np.array([evaluation.jacobian_q for evaluation in evaluations])))))
            root_pose = np.array([np.r_[view.xpos[r['root']], view.xquat[r['root']]]
                                  for r in runtime.entries])
            root_twist = np.array([__import__(
                'developsuit.runtime.local_fullband_plant', fromlist=['_body_twist_world']
            )._body_twist_world(model, view, r['root']) for r in runtime.entries])
            root_pose_errors.append(float(np.max(abs(root_pose - raw['root_pose_world'][index]))))
            root_twist_errors.append(float(np.max(abs(root_twist - raw['root_twist_world'][index]))))
            eef_twist_errors.append(float(np.max(abs(twists - raw['actual_eef_twist'][index]))))

    geometry_error = float(np.max(abs(raw['geometry_time'] - raw['time'])))
    observer_age = raw['geometry_time'][:, None] - raw['observer_measurement_time']
    observer_age_peak = float(np.max(abs(observer_age)))
    published = raw['primary_motion_packet_published'].astype(bool)
    motion_time_error = float(np.max(abs(
        raw['primary_motion_packet_time'][published] - raw['geometry_time'][published])))
    motion_pose_error = float(np.max(abs(
        raw['primary_motion_packet_eef_pose'][published] - raw['actual_eef_pose'][published])))
    motion_twist_error = float(np.max(abs(
        raw['primary_motion_packet_eef_twist'][published] - raw['actual_eef_twist'][published])))
    result = dict(
        samples=len(indices),
        sampled_task_indices=indices,
        max_state_copy_error=max(state_errors),
        max_eef_pose_error=max(pose_errors),
        max_mujoco_pinocchio_jacobian_error=max(jacobian_errors),
        max_root_pose_error=max(root_pose_errors),
        max_root_twist_error=max(root_twist_errors),
        max_eef_twist_error=max(eef_twist_errors),
        geometry_time_error_peak_s=geometry_error,
        observer_measurement_age_peak_s=observer_age_peak,
        primary_motion_published_rows=int(np.sum(published)),
        primary_motion_time_error_peak_s=motion_time_error,
        primary_motion_eef_pose_error_peak=motion_pose_error,
        primary_motion_eef_twist_error_peak=motion_twist_error,
        full_task_steps=count,
        full_task_complete=bool(count == 27500 and raw['tick'][-1] - raw['tick'][0] == 27499),
        forbidden_forward_calls=forbidden['forward'],
        forbidden_physical_steps=forbidden['step'],
    )
    result['passed'] = bool(
        result['full_task_complete']
        and result['max_state_copy_error'] == 0.0
        and result['max_eef_pose_error'] < 1e-12
        and result['max_mujoco_pinocchio_jacobian_error'] < 1e-12
        and result['max_root_pose_error'] < 1e-12
        and result['max_root_twist_error'] < 1e-12
        and result['max_eef_twist_error'] < 1e-12
        and result['geometry_time_error_peak_s'] < 1e-12
        and result['observer_measurement_age_peak_s'] <= 0.001 + 1e-9
        and result['primary_motion_time_error_peak_s'] < 1e-12
        and result['primary_motion_eef_pose_error_peak'] < 1e-12
        and result['primary_motion_eef_twist_error_peak'] < 1e-12
        and result['forbidden_forward_calls'] == 0
        and result['forbidden_physical_steps'] == 0)
    return result


def main():
    cases = {label: validate(label) for label in LABELS}
    result = dict(
        classification='G2G5-KINEMATIC-SNAPSHOT-FIX-VALID'
        if all(value['passed'] for value in cases.values())
        else 'G2G5-KINEMATIC-SNAPSHOT-FIX-INVALID',
        cases=cases,
        additional_physical_steps=0,
    )
    write(OUT / 'FOUR_CASE_KINEMATIC_REPLAY.json', result)
    print(json.dumps(safe(result), indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
