"""Independent short-prefix replay and terminal safety; no historical writes."""
import gzip,json,pickle
from pathlib import Path
import mujoco
import numpy as np
from developsuit.published_baselines_v2.common import (ROOT,DT,plant,load_data,clone_setup,Measurements,
    apply,hard_safety,pack,write_json,platform_support,sha)
from .shared_audit import OUT,C1,verify


def main():
    targets=[]
    for method,filename in [('carriero','trajectory.npz'),('chen','closed_loop.npz')]:
        for path in sorted((OUT/method).rglob(filename)):
            if 'source_at_run' not in path.parts:targets.append((method,path))
    terminals=[];integrity=[]
    for method,path in targets:
        model=mujoco.MjModel.from_xml_path(str(plant.XML_DEFAULT));model.opt.timestep=DT
        data=load_data(path.parent/'terminal_mjdata.pkl.gz',model);setup=clone_setup(model,data)
        hard_safety(setup,data.ctrl[setup['arm_actuators']]);z=dict(np.load(path))
        assert np.allclose(np.diff(z['time']),DT,rtol=0,atol=1e-10)
        assert z['weld_active'].all() and not z['solver_warning_count'].any()
        assert abs(z['tau_applied']).max()<80
        assert all(np.isfinite(a).all() for a in z.values() if np.issubdtype(a.dtype,np.number))
        assert abs(np.einsum('nij,nj->ni',z['P_I'],z['F_contact'])-z['F_I_phys']).max()<1e-10
        core=['controller.py','configuration.py']+(['run.py'] if method=='carriero' else ['geometry.py','run_physical.py'])
        source=ROOT/'developsuit/published_baselines_v4'/('carriero_2025' if method=='carriero' else 'chen_2026')
        same={name:sha(source/name)==sha(path.parent/'source_at_run'/name) for name in core};assert all(same.values())
        terminals.append(dict(path=str(path.parent.relative_to(OUT)),time_s=float(data.time),
            original_safety_passed=True,weld_active=data.eq_active[setup['equality_ids']],support=platform_support(setup)))
        integrity.append(dict(path=str(path.relative_to(OUT)),samples=len(z['time']),core_source_matches_current=same))
    replay_dir=OUT/'shared_audit/independent_replays';replay_dir.mkdir(exist_ok=False)
    replays=[]
    for state in ['S1','S2']:
        jobs=[('carriero','NEW_ON'),('carriero','NEW_OFF'),('chen','CHEN-NATIVE-EVENT'),('chen','CHEN-EVENT-OPEN-DIAGNOSTIC')]
        for method,variant in jobs:
            model=mujoco.MjModel.from_xml_path(str(plant.XML_DEFAULT));model.opt.timestep=DT
            data=load_data(C1/f'{state}_full_mjdata.pkl.gz',model);setup=clone_setup(model,data);io=Measurements(setup)
            local=io.local();sched=dict(np.load(C1/'diagnostic_task_schedule.npz'))
            if method=='carriero':
                from .carriero_2025.controller import CarrieroAdapted
                from .carriero_2025.configuration import C1 as parameters
                grasps=np.array(json.loads((ROOT/'configs/rbf_v3_grasp_calibration.json').read_text())['grasp_pose_object'])
                controller=CarrieroAdapted(parameters,sched,local,grasps,variant=='NEW_ON',start_time=float(data.time))
                source=OUT/method/'short_windows'/state/variant/'trajectory.npz'
                extra_keys=['carriero_internal','carriero_reference_chart','servo_velocity_command','servo_integral_torque']
            else:
                from .chen_2026.controller import ChenAdapted
                from .chen_2026.configuration import PARAMETERS
                from .chen_2026.run_physical import calibration
                controller=ChenAdapted(PARAMETERS,sched,calibration(),local,force_refresh=variant!='CHEN-NATIVE-EVENT')
                source=OUT/method/'short_windows/C3'/f'{state}_{variant}'/'closed_loop.npz'
                extra_keys=['phat','vhat','Mbar','tau_request','event_triggered','peer_age_s']
            previous=data.ctrl[setup['arm_actuators']].copy();start=int(round(data.time/DT));rows=[]
            for tick in range(start,start+10):
                local=io.local();tau,extra=controller.step(float(data.time),tick,local)
                row=io.evaluation_row(tick,sched,previous,tau,0.,local);row.update(extra)
                apply(setup,sched,tick,tau);rows.append(row);mujoco.mj_step(model,data);previous=np.asarray(tau).ravel()
            hard_safety(setup,data.ctrl[setup['arm_actuators']]);actual=pack(rows);original=dict(np.load(source))
            keys=['qpos','qvel','qacc','tau_applied','raw_ft','F_I_phys','F_contact']+extra_keys
            errors={k:float(np.max(abs(actual[k].astype(float)-original[k][:10].astype(float)))) for k in keys}
            assert all(e==0 for e in errors.values()),errors
            np.savez_compressed(replay_dir/f'{method}_{state}_{variant}_10ms.npz',**{k:actual[k] for k in keys})
            replays.append(dict(method=method,state=state,variant=variant,physical_steps=10,bitwise_equal=True,max_errors=errors))
    write_json(OUT/'shared_audit/REPLAY_TERMINAL_AND_SOURCE_AUDIT.json',dict(passed=True,terminals=terminals,
        data_integrity=integrity,native_replays=replays,replay_steps=80,
        note='replays are independent evidence only, never appended to original histories'))
    write_json(OUT/'PROTECTED_FILES_HASH_AUDIT.json',verify())
    print('verified',len(targets),'branches and',len(replays),'native replays')


if __name__=='__main__':main()
