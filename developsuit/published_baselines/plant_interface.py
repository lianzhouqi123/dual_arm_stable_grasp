"""Original-model micro audit, NOT a Liu or Zeng performance experiment.

The material-law admission gate remains closed. From zero, run only the
frozen 8.5 s grasp protocol and 250 ms independent velocity-servo interface.
No historical states, future measurements, Primary or H1 are executed.
"""
from __future__ import annotations
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import mujoco
import numpy as np
from .spatial import point_twist_map
from .liu.controller import VelocityServo
from .liu.planning import build_nominal_plan
from developsuit.runtime import local_fullband_plant as plant
from developsuit.controllers.local_fullband_admittance_fast import FastPlotRecorder
from demo.demo_local_fullband_admittance_full_demo import _build_schedule

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/p7_c0_published_baseline_qualification_v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_safe(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {k: json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    return x


def write_json(path, value):
    path.write_text(json.dumps(json_safe(value), indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def protected_hashes():
    paths = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
    return {p: sha(ROOT/p) for p in paths if p and (ROOT/p).is_file()}


def evaluator(setup):
    model = setup['model']
    return SimpleNamespace(model=model, data=setup['data'], setup=setup,
                           _plot_data=mujoco.MjData(model),
                           _plot_observer=plant.NominalWrenchEstimator(plant.XML_DEFAULT),
                           wrench_estimator=plant.NominalWrenchEstimator(plant.XML_DEFAULT))


def original_hard_safety(setup, tau):
    """Same checks and strict raw bound as the original active control path."""
    model, data = setup['model'], setup['data']
    if np.max(abs(tau)) >= plant.JOINT_TORQUE_LIMIT_NM:
        raise RuntimeError('joint torque bound reached')
    limited = np.asarray(model.actuator_ctrllimited)[setup['arm_actuators']].astype(bool)
    limits = np.asarray(model.actuator_ctrlrange)[setup['arm_actuators']]
    if np.any(((tau < limits[:, 0]) | (tau > limits[:, 1])) & limited):
        raise RuntimeError('actuator control range reached')
    physics = plant._physics_sample(setup)  # existing HARD SAFETY only
    if not data.eq_active[setup['equality_ids']].all():
        raise RuntimeError('weld lost')
    if plant._warning_count(data):
        raise RuntimeError('MuJoCo solver warning')
    if not np.isfinite(np.r_[data.qpos, data.qvel, data.qacc, tau, physics['arm_wrenches'].reshape(-1)]).all():
        raise RuntimeError('nonfinite state/control')
    return physics


def same_state_probe(setup, bias):
    """Fixed q,v; change a small internal torque input, recompute sensors only.

    This is a solver/material compatibility diagnostic, never a controller
    signal or a fitted empirical stiffness. No mj_step in this function.
    """
    model, data = setup['model'], setup['data']
    d = mujoco.MjData(model)
    local = dict(setup, data=d)
    observer = plant.NominalWrenchEstimator(plant.XML_DEFAULT)
    tau0 = bias.evaluate(data)
    jac = np.array([plant._site_jacobian(model, data, site, setup['arm_dofs'][i*6:(i+1)*6])
                    for i, site in enumerate(setup['site_ids'])])
    ref = data.xpos[setup['object_body']].copy()
    radii = data.site_xpos[setup['site_ids']]-ref
    inputs = [np.zeros(6)]
    for axis in range(6):
        for sign in (-1., 1.):
            w = np.zeros(6)
            w[axis] = sign*(.2 if axis < 3 else .01)
            inputs.append(w)
    rows = []
    for wrench in inputs:
        mujoco.mj_copyData(d, model, data)
        tau = tau0.copy()
        for i, sign in enumerate((1., -1.)):
            contact = np.linalg.solve(point_twist_map(radii[i]).T, sign*wrench)
            tau[i*6:(i+1)*6] += jac[i].T@contact
        d.ctrl[setup['arm_actuators']] = tau
        mujoco.mj_forward(model, d)
        observed = observer.estimate(model, d)
        strains = []
        for i, equality in enumerate(setup['equality_ids']):
            target_site = int(model.eq_obj2id[equality])
            strains.append(plant._pose_error(plant._site_pose(model, d, setup['site_ids'][i]),
                                            plant._site_pose(model, d, target_site)))
        original_hard_safety(local, tau)
        rows.append(dict(input_reference_internal=wrench, tau=tau, contact_world=observed,
                         strains=np.asarray(strains), qpos=d.qpos.copy(), qvel=d.qvel.copy(), time=d.time))
    arrays = {k: np.asarray([r[k] for r in rows]) for k in rows[0]}
    np.savez_compressed(OUT/'same_state_wrench_probe.npz', **arrays)
    dw = arrays['contact_world']-arrays['contact_world'][0]
    dx = arrays['strains']-arrays['strains'][0]
    return dict(physics_steps=0, cases=len(rows), wrench_change_peak_by_axis=np.max(abs(dw), axis=(0, 1)),
                contact_strain_change_max=float(np.max(abs(dx))),
                qpos_change_max=float(np.max(abs(arrays['qpos']-arrays['qpos'][0]))),
                qvel_change_max=float(np.max(abs(arrays['qvel']-arrays['qvel'][0]))),
                conclusion='constraint wrench changes with input at the same configuration/velocity; no geometry-only mechanical K identified')


def evaluate_window(arrays):
    e, fi = arrays['object_error'], arrays['F_I_phys']
    w = np.tile([1., 1., 1., 4.523821833545546, 4.523821833545546, 4.523821833545546], 2)
    preload_dev = arrays['F_contact']-arrays['desired_preload_body'].reshape(-1, 12)
    return dict(scope='250 ms interface diagnostic ONLY; not a qualified paper-controller result',
                samples=len(e),
                tracking_6d_RMSE=np.sqrt(np.mean(e**2, axis=0)), tracking_6d_peak=np.max(abs(e), axis=0),
                position_peak_m=float(np.max(np.linalg.norm(e[:, :3], axis=1))),
                orientation_peak_rad=float(np.max(np.linalg.norm(e[:, 3:], axis=1))),
                internal_12d_RMS=np.sqrt(np.mean(fi**2, axis=0)),
                internal_12d_peak=np.max(abs(fi), axis=0),
                internal_force_RMS_N=float(np.sqrt(np.mean(np.sum(fi[:, [0, 1, 2, 6, 7, 8]]**2, axis=1)))),
                internal_moment_RMS_Nm=float(np.sqrt(np.mean(np.sum(fi[:, [3, 4, 5, 9, 10, 11]]**2, axis=1)))),
                JI=float(.5*.001*np.sum((fi*w)**2)),
                contact_12d_RMS=np.sqrt(np.mean(arrays['F_contact']**2, axis=0)),
                contact_12d_peak=np.max(abs(arrays['F_contact']), axis=0),
                nominal_preload_deviation_12d_RMS=np.sqrt(np.mean(preload_dev**2, axis=0)),
                torque_peak_Nm=float(np.max(abs(arrays['tau_applied']))),
                torque_rate_RMS_Nm_per_s=float(np.sqrt(np.mean(arrays['applied_rate']**2))),
                recovery_time_s=None, task_completion_rate=None,
                communication_messages=0, communication_payload_bytes=0,
                control_ms_mean=float(np.mean(arrays['control_wall_s'])*1000),
                control_ms_p95=float(np.quantile(arrays['control_wall_s'], .95)*1000))


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    required = ['LIU_FORMULA_TO_CODE.md', 'ZENG_FORMULA_TO_CODE.md',
                'ASSUMPTION_COMPATIBILITY.md', 'BASELINE_INTERFACE_SPEC.md']
    for name in required:
        if not (OUT/name).is_file():
            raise RuntimeError(f'Phase A audit missing: {name}')
    before = protected_hashes()
    manifest = dict(date=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                    command='python -m developsuit.published_baselines.plant_interface',
                    python=sys.executable, python_version=platform.python_version(), mujoco=mujoco.__version__,
                    git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT).decode().strip(),
                    protected_inputs=before,
                    phase_a_hashes={p: sha(OUT/p) for p in required},
                    papers={p.name: sha(p) for p in ROOT.glob('*.pdf')},
                    no_primary_h1_or_lf_execution=True,
                    diagnosis_only=True, max_postgrasp_steps=250)
    write_json(OUT/'input_manifest_before.json', manifest)
    started = time.perf_counter()
    pre, initial, pre_audit, env = plant._run_precontroller_from_zero(plant.XML_DEFAULT, enable_viewer=False)
    rows = []
    failure = None
    probe = None
    try:
        setup = plant._setup(plant.XML_DEFAULT, existing_env=env)
        model, data = setup['model'], setup['data']
        if model.opt.timestep != .001:
            raise RuntimeError('original 1ms timestep required')
        schedule, burst = _build_schedule(initial['anchor_pose'])
        np.savez_compressed(OUT/'generated_task_schedule.npz', **schedule)
        np.savez_compressed(OUT/'generated_physical_burst.npz', **{k: v for k, v in burst.items() if not isinstance(v, dict)})
        np.savez_compressed(OUT/'fresh_pregrasp_timeseries.npz', **pre)
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(model, spec))
        mujoco.mj_getState(model, data, state, spec)
        np.savez_compressed(OUT/'fresh_initial_state.npz', state=state, spec=int(spec), **{
            k: v for k, v in initial.items() if isinstance(v, np.ndarray) or isinstance(v, (int, float))})
        bias = plant.NominalArmBiasProvider(plant.XML_DEFAULT, model)
        evaluation = evaluator(setup)
        probe = same_state_probe(setup, bias)
        servo = VelocityServo(gain=40.)
        previous = initial['previous_tau'].copy()
        q0 = data.qpos[np.concatenate(bias.qpos)].reshape(2, 6).copy()
        calibration = plant._load_calibration(ROOT/'configs/rbf_v3_grasp_calibration.json')
        from developsuit.controllers.rbf_v3 import grasp_blocks_from_points, minimum_norm_static_contacts
        nominal_G = grasp_blocks_from_points(calibration['com'], calibration['grasps'][:, :3])
        nominal_preload = minimum_norm_static_contacts(nominal_G, calibration['mass'])
        roots = np.array([np.r_[data.xpos[root], data.xquat[root]] for root in bias.root_ids])
        nominal_plan, planning_audit = build_nominal_plan(schedule, calibration, roots, q0)
        np.savez_compressed(OUT/'liu_nominal_motion_plan.npz', time=nominal_plan.times,
                            q=nominal_plan.q, qdot=nominal_plan.qdot, desired_h=nominal_plan.desired_h)
        write_json(OUT/'liu_nominal_planning_audit.json', planning_audit)
        # Offline FK verification: no physical integration and no future state.
        plan_samples = np.unique(np.r_[np.arange(0, len(nominal_plan.times), 20),
                                      len(nominal_plan.times)-1]).astype(int)
        plan_errors = []
        for k in plan_samples:
            targets = plant._eef_desired_poses(schedule['desired_pose'][8500+k], calibration['grasps'])
            for arm, dynamics in enumerate(bias.arms):
                nominal = dynamics.evaluate(roots[arm], np.zeros(6), nominal_plan.q[k, arm], nominal_plan.qdot[k, arm])
                error = plant._pose_error(targets[arm], nominal.eef_pose_world)
                plan_errors.append(np.r_[nominal_plan.times[k], arm, error])
        plan_errors = np.array(plan_errors)
        np.savez_compressed(OUT/'liu_nominal_plan_fk_samples.npz', samples=plan_errors)
        write_json(OUT/'liu_nominal_plan_kinematic_audit.json', dict(
            samples=len(plan_errors), physical_steps=0,
            eef_position_peak_m=float(np.max(np.linalg.norm(plan_errors[:, 2:5], axis=1))),
            eef_orientation_peak_rad=float(np.max(np.linalg.norm(plan_errors[:, 5:8], axis=1))),
            interpretation='offline 25Hz IK/spline reference accuracy; not actual robot or payload tracking'))
        joints_sigma = []
        for tick in range(250):
            index = plant.ACTIVE_START_INDEX+tick
            sensor_time = float(data.time) if tick == 0 else float(data.time)-.001
            raw_ft_cached = np.array([np.r_[
                data.sensordata[model.sensor_adr[evaluation.wrench_estimator.force_ids[arm]]:
                                model.sensor_adr[evaluation.wrench_estimator.force_ids[arm]]+3],
                data.sensordata[model.sensor_adr[evaluation.wrench_estimator.torque_ids[arm]]:
                                model.sensor_adr[evaluation.wrench_estimator.torque_ids[arm]]+3]] for arm in range(2)])
            cached_contact = evaluation.wrench_estimator.estimate(model, data)
            plot = FastPlotRecorder.sample(evaluation)  # exact original evaluation only
            jac = np.array([plant._site_jacobian(model, data, site, setup['arm_dofs'][i*6:(i+1)*6])
                            for i, site in enumerate(setup['site_ids'])])
            sigmas = np.array([np.linalg.svd(j, compute_uv=False)[-1] for j in jac])
            joints_sigma.append(sigmas)
            # Pure, independent nominal zero-velocity motion plan for THIS
            # interface hold; no controller or future reference is borrowed.
            qd = np.zeros((2, 6))
            nominal_bias = bias.evaluate(data)
            tau = []
            t0 = time.perf_counter()
            for arm, dynamics in enumerate(bias.arms):
                root = bias.root_ids[arm]
                model_eval = dynamics.evaluate(np.r_[data.xpos[root], data.xquat[root]], np.zeros(6),
                                              data.qpos[bias.qpos[arm]], data.qvel[bias.dofs[arm]])
                tau.append(servo.output(qd[arm], np.zeros(6), data.qvel[bias.dofs[arm]],
                                        model_eval.mass_qq, nominal_bias[arm*6:(arm+1)*6]))
            tau = np.concatenate(tau)
            control_wall = time.perf_counter()-t0
            plant._apply_frozen_plant_protocol(setup, index, schedule['mount_reference'])
            data.ctrl[setup['arm_actuators']] = tau
            mujoco.mj_forward(model, data)
            physics = original_hard_safety(setup, tau)
            actual_pose = data.qpos[setup['object_qpos']:setup['object_qpos']+7].copy()
            # Common nominal static support workpoint, independent of Primary.
            # Use the same nominal mass/COM/grasp priors for all eligible methods.
            # Nominal object orientation is constant in the original task.
            row = dict(time=float(data.time), global_index=index, raw_sensor_time=sensor_time,
                       nominal_compensation_time=float(data.time), evaluation_sensor_time=float(data.time),
                       qpos=data.qpos.copy(), qvel=data.qvel.copy(), qacc=data.qacc.copy(),
                       object_pose=actual_pose, desired_pose=schedule['desired_pose'][index].copy(),
                       object_error=plant._pose_error(schedule['desired_pose'][index], actual_pose),
                       tau_applied=tau, applied_rate=(tau-previous)/.001,
                       cached_observer_contact_world=cached_contact, liu_h_object_on_robot=-cached_contact,
                       raw_sensor=raw_ft_cached,
                       desired_preload_body=nominal_preload, jacobian_min_singular=sigmas,
                       nominal_q_hold=q0, nominal_velocity=qd, correction=np.zeros((2, 6)),
                       control_wall_s=control_wall, support_contact_count=physics['support_contact_count'],
                       weld_active=data.eq_active[setup['equality_ids']].copy(), **plot)
            rows.append(row)
            mujoco.mj_step(model, data)
            previous = tau.copy()
        completed = len(rows) == 250
    except Exception as exc:
        failure = dict(type=type(exc).__name__, message=str(exc), time_s=float(env.data.time),
                       category='control interface diagnostic failure; not a paper-method failure')
        completed = False
    finally:
        env.close()
    arrays = {k: np.asarray([r[k] for r in rows]) for k in rows[0]} if rows else {}
    if arrays:
        np.savez_compressed(OUT/'interface_hold_timeseries.npz', **arrays)
    after = protected_hashes()
    result = dict(scope='ORIGINAL MODEL INTERFACE DIAGNOSTIC; NOT PHASE C METHOD QUALIFICATION',
                  completed=completed, failure=failure, pregrasp=pre_audit,
                  full_method_admission=dict(liu='BLOCKED_K', zeng='BLOCKED_KO_AND_PASSIVE_BASE'),
                  simulated_pregrasp_steps=8500, simulated_interface_steps=len(rows),
                  simulated_end_time_s=float(env.data.time), same_state_probe=probe,
                  protected_inputs_unchanged=before == after,
                  changed_protected_paths=[p for p in before if before[p] != after.get(p)],
                  state_replay_count=0, historical_logs_loaded=0,
                  wall_time_s=time.perf_counter()-started,
                  metrics=evaluate_window(arrays) if arrays else None,
                  jacobian_min_singular_over_window=np.min(np.asarray(joints_sigma), axis=0) if joints_sigma else None,
                  physical_timestep_s=.001,
                  sensor_phase='cached control: previous raw/current nominal; evaluation: fresh scratch only')
    write_json(OUT/'plant_interface_results.json', result)
    print(json.dumps(json_safe(result), ensure_ascii=False, indent=2))
    if arrays:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(10, 6))
        t = arrays['time']
        axes[0, 0].plot(t, arrays['object_error'][:, :3]*1000)
        axes[0, 0].set(title='Interface hold: payload position error', ylabel='mm')
        axes[0, 1].plot(t, np.rad2deg(arrays['object_error'][:, 3:]))
        axes[0, 1].set(title='Orientation error', ylabel='deg')
        axes[1, 0].plot(t, arrays['F_I_phys'][:, [0, 1, 2, 6, 7, 8]])
        axes[1, 0].set(title='Physical Internal force (6 channels)', ylabel='N')
        axes[1, 1].plot(t, arrays['tau_applied'])
        axes[1, 1].set(title='Applied joint torques', ylabel='Nm')
        for ax in axes.flat:
            ax.set_xlabel('Original task time (s)')
        fig.tight_layout()
        fig.savefig(OUT/'interface_hold.png', dpi=150)
        plt.close(fig)
    if not before == after or failure:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
