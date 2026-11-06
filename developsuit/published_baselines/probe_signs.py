"""Offline same-state sign audit. No physical steps or controller feedback."""
from __future__ import annotations
import numpy as np
import mujoco
from .plant_interface import OUT, write_json
from .spatial import move_wrench, point_twist_map
from developsuit.runtime import local_fullband_plant as plant


def main():
    with np.load(OUT/'same_state_wrench_probe.npz') as f:
        probe = {k: f[k].copy() for k in f.files}
    initial = np.load(OUT/'fresh_initial_state.npz')
    pre = np.load(OUT/'fresh_pregrasp_timeseries.npz')
    setup = plant._setup(plant.XML_DEFAULT)
    model, data = setup['model'], setup['data']
    for name in ('qpos', 'qvel', 'act', 'ctrl', 'qacc_warmstart', 'eq_active'):
        getattr(data, name)[:] = initial[name]
    data.time = float(initial['time'])
    observer = plant.NominalWrenchEstimator(plant.XML_DEFAULT)
    truth, observed = [], []
    for tau in probe['tau']:
        data.ctrl[setup['arm_actuators']] = tau
        mujoco.mj_forward(model, data)
        physics = plant._physics_sample(setup)  # OFFLINE DIAGNOSTIC ONLY
        reference = data.xpos[setup['object_body']]
        truth.append([move_wrench(w, physics['com_position'], reference) for w in physics['arm_wrenches']])
        observed.append(observer.estimate(model, data))
    truth, observed = np.array(truth), np.array(observed)
    radii = pre['eef_pose'][-1, :, :3]-pre['object_pose'][-1, :3]
    dw = probe['contact_world']-probe['contact_world'][0]
    observer_reference = np.array([[point_twist_map(radii[i]).T@f[i] for i in range(2)] for f in dw])
    truth_difference = truth-truth[0]
    command = probe['input_reference_internal']
    truth_scores = np.einsum('ki,ki->k', command, (truth_difference[:, 0]-truth_difference[:, 1])/2)
    observer_scores = np.einsum('ki,ki->k', command, (observer_reference[:, 0]-observer_reference[:, 1])/2)
    np.savez_compressed(OUT/'probe_sign_diagnostic.npz', ground_weld_at_reference=truth,
                        observer_recomputed=observed, ground_signed_response=truth_scores,
                        observed_signed_response=observer_scores)
    result = dict(scope='offline scratch reconstruction of this run; no physical integration or controller use',
                  physical_steps=0, offline_state_reconstruction=1,
                  axis_and_sign_order=['Fx-', 'Fx+', 'Fy-', 'Fy+', 'Fz-', 'Fz+',
                                       'Tx-', 'Tx+', 'Ty-', 'Ty+', 'Tz-', 'Tz+'],
                  ground_weld_response_scores=truth_scores[1:], observer_response_scores=observer_scores[1:],
                  observer_recompute_max_error=float(np.max(abs(observed-probe['contact_world']))),
                  Tz_negative_in_observer=bool(np.all(observer_scores[-2:] < 0)),
                  Tz_negative_in_weld_diagnostic=bool(np.all(truth_scores[-2:] < 0)),
                  all_six_plant_directions_qualified=False, ground_truth_used_in_control=False,
                  interpretation='Tz reversal appears in both Observer and weld diagnostic; not an Observer-only sign flip. Dynamic interface remains unqualified.')
    write_json(OUT/'probe_sign_diagnostic.json', result)
    return result


if __name__ == '__main__':
    main()
