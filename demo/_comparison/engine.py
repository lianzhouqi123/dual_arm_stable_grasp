"""Execute unchanged published control laws on the common frozen B task.

Only the measurement/plant adapter is new: it presents the original controller
interfaces using the same calibrated packet observer and plant as B0.
"""
from __future__ import annotations

import gzip
import pickle
import time
import traceback
from types import SimpleNamespace

import mujoco
import numpy as np

from .common import EXPERIMENT, PHASES, read_json, write_json


def save_state(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, 'wb', compresslevel=3) as stream:
        pickle.dump(value, stream, protocol=5)


def normalize(z, schedule, method, run):
    n = len(z['time'])
    index = z['global_index'].astype(np.int64)
    error = z['object_error']
    internal = z['F_I_phys'].reshape(n, 2, 6)
    z.update(phase_id=schedule['phase_id'][index],
        payload_position_actual=z['object_pose'][:, :3],
        payload_position_desired=z['desired_pose'][:, :3],
        payload_orientation_error_rotvec=error[:, 3:], position_error_xyz=error[:, :3],
        position_error_norm=np.linalg.norm(error[:, :3], axis=1),
        orientation_error_norm=np.linalg.norm(error[:, 3:], axis=1),
        internal_force_norm_stacked=np.linalg.norm(internal[:, :, :3].reshape(n, 6), axis=1),
        internal_moment_norm_stacked=np.linalg.norm(internal[:, :, 3:].reshape(n, 6), axis=1),
        base_disturbance=schedule['mount_reference'][index],
        seed=np.full(n, run.SEED, dtype=np.int64),
        schema_version=np.full(n, run.legacy.SCHEMA_VERSION, dtype=np.int32),
        evaluation_schema=np.full(n, run.legacy.EVALUATION_SCHEMA),
        model_source_hash=np.full(n, run.legacy._sha(run.base.XML_PATH)),
        control_version=np.full(n, run.legacy.CONTROL_VERSION),
        comparison_version=np.full(n, EXPERIMENT), comparison_method=np.full(n, method))
    return z


def save_raw(out, method, arrays, schedule):
    np.savez_compressed(out / f'full/{method}_full36.npz', **arrays)
    for phase, (lo, hi) in PHASES.items():
        mask = (arrays['global_index'] >= lo) & (arrays['global_index'] < hi)
        if mask.any():
            directory = out / 'phase' / phase
            directory.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(directory / f'{method}_{phase}.npz',
                                **{key: value[mask] for key, value in arrays.items()})


class Measurements:
    """Original local interface with B0's calibrated, causal packet observer."""
    def __init__(self, run, setup, env):
        from developsuit.p4_s3b.observer import (GraspRotationMeasurementAdapter,
                                                 LocalGraspCalibratedWrenchEstimator)
        self.run, self.s = run, setup
        self.plant = run.base.frozen
        self.bias = self.plant.NominalArmBiasProvider(run.base.XML_PATH, setup['model'])
        self.adapter = env.local_measurement_adapter
        self.observer = LocalGraspCalibratedWrenchEstimator(run.base.XML_PATH)
        self.evaluation = SimpleNamespace(model=setup['model'], data=setup['data'], setup=setup,
            _plot_data=mujoco.MjData(setup['model']),
            _plot_adapter=GraspRotationMeasurementAdapter(run.base.XML_PATH),
            _plot_observer=LocalGraspCalibratedWrenchEstimator(run.base.XML_PATH))

    def local(self):
        plant, s = self.plant, self.s
        m, d = s['model'], s['data']
        poses, twists, jac, dq = plant._local_measurements(s, self.bias)
        evaluations, roots, root_twists = [], [], []
        for i, arm in enumerate(self.bias.arms):
            root = self.bias.root_ids[i]
            pose = np.r_[d.xpos[root], d.xquat[root]]
            twist = plant._body_twist_world(m, d, root)
            evaluations.append(arm.evaluate(pose, twist, d.qpos[self.bias.qpos[i]], d.qvel[self.bias.dofs[i]]))
            roots.append(pose)
            root_twists.append(twist)
        packets = self.adapter.last_packets
        return dict(poses=poses, twists=twists, jacobians=jac,
            q=np.asarray([d.qpos[q] for q in self.bias.qpos]), dq=dq.reshape(2, 6),
            mass=np.asarray([e.mass_qq for e in evaluations]),
            bias=self.bias.evaluate(d).reshape(2, 6), evaluations=evaluations,
            root_poses=np.asarray(roots), root_twists=np.asarray(root_twists),
            contact=self.observer.estimate(packets), raw_ft=np.asarray([p.sensor_wrench for p in packets]),
            packet_time=np.asarray([p.timestamp for p in packets]))

    def row(self, index, schedule, previous, tau, local, wall):
        d, s = self.s['data'], self.s
        plot = self.run.base.FastPlotRecorder.sample(self.evaluation)
        pose = d.qpos[s['object_qpos']:s['object_qpos'] + 7].copy()
        return dict(time=float(d.time), global_index=index, qpos=d.qpos.copy(), qvel=d.qvel.copy(),
            qacc_warmstart=d.qacc_warmstart.copy(), qacc=d.qacc.copy(), object_pose=pose,
            desired_pose=schedule['desired_pose'][index].copy(),
            object_error=self.plant._pose_error(schedule['desired_pose'][index], pose),
            tau_applied=tau.copy(), requested_torque=tau.copy(), applied_rate=(tau-previous)/.001,
            raw_ft=local['raw_ft'], contact_control_world=local['contact'],
            raw_sensor_time=local['packet_time'], actual_eef_pose=local['poses'],
            evaluation_payload_rotation_world=self.evaluation._plot_data.xmat[s['object_body']].reshape(3,3).copy(),
            evaluation_payload_COM_world=self.evaluation._plot_data.xipos[s['object_body']].copy(),
            control_wall_s=wall, weld_active=d.eq_active[s['equality_ids']].copy(),
            solver_warning_count=self.plant._warning_count(d), **plot)


def make_controller(method, out, run, io, schedule, calibration, previous):
    local = io.local()
    params = read_json(out / f'configs/{method}.json')
    if method == 'LIU':
        from developsuit.published_baselines_v2.liu_adapted.controller import LiuAdapted
        return LiuAdapted(params, schedule, calibration, local)
    if method == 'CARRIERO':
        from developsuit.published_baselines_v4.carriero_2025.controller import CarrieroAdapted
        return CarrieroAdapted(params, schedule, local, calibration['grasps'], True, start_time=8.5)
    raise ValueError(f'Unsupported active baseline: {method}')


def run_baseline(method, out, run, end_tick):
    from developsuit.published_baselines_v2 import common
    assert common.plant is run.base.frozen
    folder = out / f'full/{method}_full36'
    folder.mkdir(parents=True, exist_ok=False)
    _, calibration, _, _ = run.legacy._configure_for_run('B0')
    environment = dict(env=None, steps=0, global_index=0, pre_rows=[])
    env = None
    rows, failure, schedule = [], None, None
    started = time.monotonic()
    control_period = .001
    control_updates = 0
    with run.legacy._patched_physics(environment, end_tick):
        try:
            _, initial, audit, env = run.base.frozen._run_precontroller_from_zero(
                run.base.XML_PATH, enable_viewer=False, mismatch=None,
                measurement_adapter_type=run.base.GraspRotationMeasurementAdapter)
            s = run.base.frozen._setup(run.base.XML_PATH, existing_env=env)
            schedule, disturbance = run.base._build_schedule(initial['anchor_pose'])
            write_json(folder / 'pregrasp_audit.json', audit)
            np.savez_compressed(folder / 'task_schedule.npz', **schedule)
            np.savez_compressed(folder / 'base_disturbance.npz', **disturbance)
            io = Measurements(run, s, env)
            previous = initial['previous_tau'].copy()
            controller = make_controller(method, out, run, io, schedule, calibration, previous)
            last_extra, last_update_index = {}, None
            for index in range(8500, end_tick):
                if index in (17000, 26000):
                    checkpoint = out / f'checkpoints/{method}'
                    save_state(checkpoint / f'{index}_native.pkl.gz', s['data'])
                    save_state(checkpoint / f'{index}_controller.pkl.gz', controller)
                    write_json(checkpoint / f'{index}_auxiliary.json', dict(global_index=index,
                        previous_tau=previous.tolist(), source='own live FULL',
                        note='Native/controller snapshots; CLI currently supports from-zero FULL only.'))
                stamp = time.monotonic()
                local = io.local()
                update_controller = True
                tau, last_extra = controller.step(float(s['data'].time), index, local)
                last_update_index = index
                control_updates += 1
                tau = np.asarray(tau).reshape(12)
                row = io.row(index, schedule, previous, tau, local, time.monotonic()-stamp)
                row.update(last_extra)
                row['control_updated'] = update_controller
                row['control_update_index'] = last_update_index
                row['control_period_s'] = control_period
                row['controller_age_s'] = (index-last_update_index)*.001
                try:
                    common.apply(s, schedule, index, tau)
                except Exception:
                    np.savez_compressed(folder / 'rejected_request.npz', global_index=index, tau_requested=tau,
                                        last_applied_tau=s['data'].ctrl[s['arm_actuators']].copy())
                    raise
                row['applied_torque_readback'] = s['data'].ctrl[s['arm_actuators']].copy()
                q, dq, t = s['data'].qpos.copy(), s['data'].qvel.copy(), float(s['data'].time)
                mujoco.mj_step(s['model'], s['data'])
                rows.append(row)
                io.adapter.collect_local_measurement_packets(s['model'], s['data'],
                    sample_qpos=q, sample_qvel=dq, sample_time=t)
                previous = tau.copy()
                common.hard_safety(s, previous)
                if (index+1) % 1000 == 0:
                    print(method, 'physical time', float(s['data'].time), flush=True)
            save_state(folder / 'terminal_native.pkl.gz', s['data'])
            save_state(folder / 'terminal_controller.pkl.gz', controller)
            if hasattr(controller, 'bus'):
                write_json(folder / 'communication_events.json', controller.bus.events)
        except Exception as error:
            failure = dict(error=repr(error), traceback=traceback.format_exc(),
                           global_index=environment['global_index'], physics_steps=environment['steps'])
            write_json(folder / 'failure.json', failure)
        finally:
            if rows:
                arrays = normalize(common.pack(rows), schedule, method, run)
                save_raw(out, method, arrays, schedule)
            if environment['pre_rows']:
                np.savez_compressed(folder / 'pregrasp_timeseries.npz', **common.pack(environment['pre_rows']))
            status = dict(method=method, status='failure' if failure else 'complete' if end_tick == getattr(run,'TASK_PLAN',{'stop_tick':36000})['stop_tick'] else 'partial',
                physical_steps=environment['steps'], pregrasp_steps=len(environment['pre_rows']),
                closed_loop_samples=len(rows), final_global_index=environment['global_index'],
                from_zero=True, reused_historical_data=False, failure=failure,
                torque_reference_Nm=80., wall_seconds=time.monotonic()-started,
                control_frequency_hz=1000, control_period_s=control_period,
                control_updates=control_updates)
            write_json(folder / 'run_status.json', status)
            if env is not None:
                env.close()
    return status


def configure_runtime(run, configuration):
    """Comparison process only; the saved configuration is the source of truth."""
    base, legacy = run.base, run.legacy
    from demo._shared.experiment_scenarios import LEGACY, plan_from_config, noisy_circle_schedule
    run.TASK_PLAN=plan_from_config(configuration)
    # The shared demo defaults to 25 s. Explicit legacy runs still need all 36 s.
    base.SIM_DURATION_S = run.TASK_PLAN['duration_s']
    if run.TASK_PLAN['scenario']!=LEGACY:
        base._build_schedule=lambda anchor: noisy_circle_schedule(base,anchor,configuration)
        legacy.VALID_PHASES=('circle',)
    run.SEED = legacy.SEED = configuration['initialization_seed']
    legacy.WHITE_NOISE_CUTOFF_HZ = configuration['white_noise_cutoff_hz']
    original_seed = legacy._set_seed
    def seed():
        original_seed()
        base.WHITE_NOISE_SEED = configuration['white_noise_seed']
    legacy._set_seed = seed
    base.DISTURBANCE_MODE = 'white_noise'
    base.WHITE_NOISE_CUTOFF_HZ = configuration['white_noise_cutoff_hz']
    base.WHITE_NOISE_TRANSLATION_STD_MM = configuration['white_noise_translation_std_mm']
    base.WHITE_NOISE_STD_M_RAD = ((base.WHITE_NOISE_TRANSLATION_STD_MM * .001,) * 3
                                + tuple(configuration['white_noise_rotation_std_rad']))
    base.WHITE_NOISE_RAMP_S = configuration['white_noise_ramp_s']
    base.WHITE_NOISE_CLIP_SIGMA = configuration['white_noise_clip_sigma']
    base.frozen.JOINT_TORQUE_LIMIT_NM = configuration['limit_policy']['torque_reference_Nm']


def run_b0(out, run, end_tick):
    """Use the current production A4 step, preserving a prefix even on numerical failure."""
    folder = out/'full/B0_full36'
    folder.mkdir(parents=True, exist_ok=False)
    params, calibration, rbf, well = run.legacy._configure_for_run('B0')
    write_json(out/'configs/B0.json', dict(variant=run.base.CONTROL_VARIANT,
        F=True, R=True, M=params.M.tolist(), D=params.D.tolist(), K=params.k0.tolist(), gF=1.,
        local_KP=run.base.LOCAL_EEF_KP, local_KD=run.base.LOCAL_EEF_KD,
        primary_communication_hz=100, local_control_hz=1000))
    environment = dict(env=None, steps=0, global_index=0, pre_rows=[])
    rows, failure, schedule, env, runtime = [], None, None, None, None
    started = time.monotonic()
    with run.legacy._patched_physics(environment, end_tick):
        try:
            _, initial, audit, env = run.base.frozen._run_precontroller_from_zero(
                run.base.XML_PATH, enable_viewer=False, mismatch=None,
                measurement_adapter_type=run.base.GraspRotationMeasurementAdapter)
            setup = run.base.frozen._setup(run.base.XML_PATH, existing_env=env)
            schedule, disturbance = run.base._build_schedule(initial['anchor_pose'])
            write_json(folder/'pregrasp_audit.json', audit)
            np.savez_compressed(folder/'task_schedule.npz', **schedule)
            np.savez_compressed(folder/'base_disturbance.npz', **disturbance)
            runtime = run.base.ExperimentRuntime(setup, schedule, calibration, rbf, initial['previous_tau'])
            run.base._attach_fullband(runtime, params, well)
            for index in range(8500, end_tick):
                if index in (17000, 26000):
                    state = run.cp.capture(runtime, phase='circle' if index == 17000 else 'disturbance',
                        anchor_pose=initial['anchor_pose'], parameters=dict(group='B0'),
                        provenance=dict(comparison=EXPERIMENT))
                    save_state(out/f'checkpoints/B0/{index}_state.pkl.gz', state)
                pre = {key:getattr(setup['data'], key).copy() for key in ('qpos','qvel','qacc_warmstart')}
                geometry = runtime.kinematic_snapshot()
                er = geometry.xmat[setup['object_body']].reshape(3,3).copy()
                com = geometry.xipos[setup['object_body']].copy()
                row = run.base._sample(runtime, well)
                row.update(pre, evaluation_payload_rotation_world=er, evaluation_payload_COM_world=com,
                    control_updated=True, control_update_index=index, control_period_s=.001, controller_age_s=0.)
                packets = runtime.last_local_measurements
                row.update(raw_ft=np.array([p.sensor_wrench for p in packets]),
                    raw_sensor_time=np.array([p.timestamp for p in packets]),
                    contact_control_world=np.array([n.context['contact'] for n in runtime.hf_nodes]))
                rows.append(row)
                if (index+1) % 1000 == 0:
                    print('B0 physical time',float(setup['data'].time),flush=True)
        except Exception as error:
            failure = dict(error=repr(error), traceback=traceback.format_exc(),
                global_index=environment['global_index'], physics_steps=environment['steps'])
            write_json(folder/'failure.json', failure)
        finally:
            if rows:
                save_raw(out, 'B0', normalize(run.base._pack(rows),schedule,'B0',run), schedule)
            if environment['pre_rows']:
                np.savez_compressed(folder/'pregrasp_timeseries.npz', **run.base._pack(environment['pre_rows']))
            if env is not None:
                save_state(folder/'terminal_native.pkl.gz', env.data)
                env.close()
            status = dict(method='B0',status='failure' if failure else 'complete' if end_tick==getattr(run,'TASK_PLAN',{'stop_tick':36000})['stop_tick'] else 'partial',
                physical_steps=environment['steps'],pregrasp_steps=len(environment['pre_rows']),
                closed_loop_samples=len(rows),final_global_index=environment['global_index'],
                from_zero=True,reused_historical_data=False,failure=failure,
                safety=dict(runtime.safety) if runtime else None,wall_seconds=time.monotonic()-started)
            write_json(folder/'run_status.json',status)
    return status

