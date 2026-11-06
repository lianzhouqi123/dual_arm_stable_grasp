"""Independent from-zero paper runs, continuous checkpoints, hard stop at 32 s."""
from __future__ import annotations
import argparse
import gzip
import json
import pickle
import time
import mujoco
import numpy as np
from .common import (OUT, ROOT, DT, plant, prepare, Measurements, pack, write_json,
                     apply, save_data, initialize_manifest, sha)
from .configuration import freeze, LIU, ZENG


def run(method, candidate):
    initialize_manifest(); freeze()
    a = json.loads((OUT/'physical_probes_results.json').read_text())
    assert a['status'] == 'A-PHYSICAL-EXECUTION-PASS'
    directory = OUT/'closed_loop'/candidate['name']
    if directory.exists(): raise RuntimeError(f'Branch already exists: {directory}; preserve evidence')
    directory.mkdir(exist_ok=True, parents=True)
    write_json(directory/'source_hashes_at_run.json', {str(p.relative_to(ROOT)): sha(p)
        for p in sorted((ROOT/'developsuit/published_baselines_v2').rglob('*.py'))})
    warmup = None
    if method == 'zeng':
        from .zeng import ObserverWarmup
        warmup = ObserverWarmup()
        original_pre_step = plant._StandalonePregraspEnv.step
        def observe_pre_step(env, target):
            original_pre_step(env, target)
            if env.data.time < 8.5-1e-9: warmup.observe_env(env)
        plant._StandalonePregraspEnv.step = observe_pre_step
        try: pre, initial, audit, env, setup, sched, burst = prepare()
        finally: plant._StandalonePregraspEnv.step = original_pre_step
        np.savez_compressed(directory/'own_observer_pregrasp_warmup.npz', **pack(warmup.rows))
    else: pre, initial, audit, env, setup, sched, burst = prepare()
    np.savez_compressed(directory/'pregrasp.npz', **pre)
    np.savez_compressed(directory/'task_schedule.npz', **sched)
    np.savez_compressed(directory/'physical_burst.npz', **{k: v for k, v in burst.items() if not isinstance(v, dict)})
    write_json(directory/'parameters.json', candidate)
    write_json(directory/'pregrasp_audit.json', audit)
    local_io = Measurements(setup)
    local = local_io.local()
    calibration = plant._load_calibration(ROOT/'configs/rbf_v3_grasp_calibration.json')
    if method == 'liu':
        from .liu import LiuAdapted
        controller = LiuAdapted(candidate, sched, calibration, local)
        write_json(directory/'nominal_plan_audit.json', controller.planning_audit)
        np.savez_compressed(directory/'nominal_motion_plan.npz', time=controller.plan.times,
            q=controller.plan.q, dq=controller.plan.qdot, desired_h=controller.plan.desired_h)
    else:
        from .zeng import ZengAdapted
        controller = ZengAdapted(candidate, sched, local, initial['anchor_pose'], warmup=warmup)
        np.savez_compressed(directory/'controller_initialization.npz',
            coordinate_metrics=np.array(controller.coordinate_metrics),
            eef_chart_anchors=np.array([c.anchor for c in controller.charts]),
            root_chart_anchors=np.array([c.anchor for c in controller.root_charts]),
            observer_state=controller.observers.state,observer_gains=controller.observers.gains,
            RBF_centers=controller.neural[0].centers)
    previous = initial['previous_tau'].copy()
    rows, checkpoints, failure = [], [], None
    started = time.perf_counter()
    try:
        for index in range(8500, 32000):
            t0 = time.perf_counter()
            local = local_io.local()
            # Root actual state is passed to Zeng node 0 only. It is never a
            # controller input for Liu, nor a direct follower state source.
            if method == 'zeng':
                root_actual = setup['data'].qpos[setup['object_qpos']:setup['object_qpos']+7].copy()
                tau, extra = controller.step(float(setup['data'].time), index, local, root_actual)
            else: tau, extra = controller.step(float(setup['data'].time), index, local)
            wall = time.perf_counter()-t0
            row = local_io.evaluation_row(index, sched, previous, tau, wall, local)
            row.update(extra)
            row.update(raw_sensor_time=float(setup['data'].time)-(DT if index > 8500 else 0),
                       compensation_time=float(setup['data'].time), evaluation_time=float(setup['data'].time))
            try: apply(setup, sched, index, tau)
            except Exception as ex:
                failure = dict(time_s=float(setup['data'].time), global_index=index,
                    reason=str(ex), proposed_tau=np.asarray(tau), proposed_extra=extra,
                    last_valid_input_time_s=float(rows[-1]['time']) if rows else None,
                    last_completed_physical_time_s=float(setup['data'].time),
                    classification='VALID-CLOSED-LOOP / SAFETY-TERMINATED')
                break
            rows.append(row)
            mujoco.mj_step(setup['model'], setup['data'])
            previous = np.asarray(tau).reshape(12).copy()
            if index+1 in (10500, 17000, 25000, 32000):
                end = (index+1)/1000
                save_data(directory/f'checkpoint_{end:g}s_mjdata.pkl.gz', setup['data'])
                with gzip.open(directory/f'checkpoint_{end:g}s_controller.pkl.gz', 'wb') as stream:
                    pickle.dump(controller, stream, protocol=5)
                checkpoints.append(dict(time_s=end, samples=len(rows), source='own continuous physical branch',
                                        qpos_hash=__import__('hashlib').sha256(setup['data'].qpos.tobytes()).hexdigest()))
                write_json(directory/'checkpoints.json', checkpoints)
                print(method, candidate['name'], 'checkpoint', end, flush=True)
            if (index+1) % 1000 == 0:
                print(method, candidate['name'], (index+1)/1000, 'tau', float(np.max(abs(tau))), flush=True)
    except Exception as ex:
        import traceback
        failure = dict(time_s=float(setup['data'].time), reason=str(ex), type=type(ex).__name__,
            classification='IMPLEMENTATION-INVALID', traceback=traceback.format_exc(),
            last_valid_input_time_s=float(rows[-1]['time']) if rows else None)
    finally: env.close()
    arrays = pack(rows)
    if arrays: np.savez_compressed(directory/'closed_loop.npz', **arrays)
    save_data(directory/'terminal_mjdata.pkl.gz', setup['data'])
    write_json(directory/'communication_events.json', controller.bus.events)
    end = float(setup['data'].time)
    result = dict(method=method, candidate=candidate['name'], takeover_s=8.5,
        end_time_s=end, valid_postgrasp_samples=len(rows), valid_postgrasp_duration_s=len(rows)*DT,
        reached_10_5_s=end >= 10.5-1e-8, reached_17_s=end >= 17-1e-8,
        reached_25_s=end >= 25-1e-8, reached_32_s=end >= 32-1e-8,
        checkpoints=checkpoints, failure=failure, wall_s=time.perf_counter()-started,
        started_from_zero=True, Ours_states_used=False, Ours_outputs_used=False,
        completion_definition='current 32s qualification target, not formal 36s',
        online_weld_force_used=False, observer='unchanged formal Physical Contact Wrench',
        parameter_file_sha256=sha(directory/'parameters.json'))
    write_json(directory/'run_result.json', result)
    print(json.dumps({k: v for k, v in result.items() if k not in ('failure','checkpoints')}, ensure_ascii=False), flush=True)
    if failure: print('STOP', failure['time_s'], failure['reason'], failure['classification'], flush=True)
    return result


def main():
    p = argparse.ArgumentParser(); p.add_argument('method', choices=['liu','zeng']); p.add_argument('--candidate', type=int, default=1)
    args = p.parse_args()
    if args.method=='zeng' and args.candidate==3:
        from .coordinate_profile import Z3,register
        register();candidates=ZENG+[Z3]
    else:candidates = LIU if args.method == 'liu' else ZENG
    if not 1 <= args.candidate <= len(candidates): raise SystemExit('Candidate outside frozen budget')
    run(args.method, candidates[args.candidate-1])


if __name__ == '__main__': main()
