"""Stage A only: reproduce frozen Ours-no-R1 up to 19 s for diagnosis states."""
from __future__ import annotations
import copy
import json
import time
import mujoco
import numpy as np
from .common import OUT, ARCHIVE, initialize_manifest, write_json, sha, save_data, platform_support, pack


def main():
    initialize_manifest()
    from demo import demo_local_fullband_admittance_full_demo as demo
    from developsuit.runtime.local_fullband_runtime import ExperimentRuntime
    old = json.loads((ARCHIVE/'run_audit.json').read_text())
    hashes = json.loads((ARCHIVE/'source_hashes.json').read_text())
    from .common import ROOT
    bad = [p for p, h in hashes.items() if sha(ROOT/p) != h]
    assert not bad, bad
    assert not old['controller']['R1_enabled'] and not old['controller']['LF']
    assert old['controller']['highpass'] is False and old['controller']['rho'] == .6
    write_json(OUT/'ours_archive_audit.json', dict(eligible=True, definition='Ours-no-R1',
        completed=old['completed'], source_hashes_match=True,
        R1=False, LF=False, highpass=False, input=old['controller']['input'],
        archive_read_only=True, full36_rerun=False, diagnostics_only_regeneration_to_s=19.))
    p, calibration, rbf, well = demo._configure()
    pre, initial, audit, env = demo.frozen._run_precontroller_from_zero(demo.XML_PATH, enable_viewer=False)
    sched, burst = demo._build_schedule(initial['anchor_pose'])
    np.savez_compressed(OUT/'diagnostic_task_schedule.npz', **sched)
    np.savez_compressed(OUT/'diagnostic_burst.npz', **{k: v for k, v in burst.items() if not isinstance(v, dict)})
    rt = ExperimentRuntime(demo.frozen._setup(demo.XML_PATH, existing_env=env), sched, calibration, rbf, initial['previous_tau'])
    demo._attach_fullband(rt, p, well)
    archive = np.load(ARCHIVE/'closed_loop_timeseries.npz')
    rows, checkpoint_audits = [], {}
    started = time.perf_counter()
    try:
        for index in range(8500, 19000):
            support = platform_support(rt.setup)
            row = rt.step()
            err = np.max(abs(row['object_pose']-archive['object_pose'][index-8500]))
            rows.append(dict(time=row['time'], archive_object_max_abs_difference=err, **support))
            tick = index+1
            if tick in (16000, 19000):
                name = 'S1' if tick == 16000 else 'S2'
                path = OUT/f'{name}_full_mjdata.pkl.gz'
                save_data(path, rt.data)
                np.savez_compressed(OUT/f'{name}_mechanical_state.npz', qpos=rt.data.qpos,
                    qvel=rt.data.qvel, act=rt.data.act, ctrl=rt.data.ctrl,
                    qacc_warmstart=rt.data.qacc_warmstart, eq_active=rt.data.eq_active,
                    sensordata=rt.data.sensordata, time=rt.data.time,
                    previous_tau=rt.previous, nominal_plant_hash=rt.setup['nominal_plant_hash'])
                tail = rows[-100:]
                checkpoint_audits[name] = dict(time_s=float(rt.data.time),
                    support_normal_peak_last100ms_N=max(r['support_normal_N'] for r in tail),
                    support_normal_impulse_last100ms_Ns=sum(r['support_normal_impulse_Ns'] for r in tail),
                    weld_active=rt.data.eq_active[rt.setup['equality_ids']].tolist(),
                    archive_object_max_abs_difference=float(err), full_state_sha256=sha(path),
                    source='frozen Ours-no-R1 regeneration; Stage A use only')
                print(name, checkpoint_audits[name], flush=True)
            if tick % 1000 == 0: print('diagnostic state generation', tick/1000, flush=True)
    finally: env.close()
    np.savez_compressed(OUT/'diagnostic_state_generation.npz', **pack(rows))
    write_json(OUT/'diagnostic_states_audit.json', dict(states=checkpoint_audits,
        original_pregrasp=audit, wall_s=time.perf_counter()-started,
        full36_rerun=False, snapshots_for_independent_paper_control=False))


if __name__ == '__main__': main()
