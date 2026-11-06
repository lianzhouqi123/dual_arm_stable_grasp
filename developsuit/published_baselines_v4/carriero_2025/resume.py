"""Continue the actual250ms state, without resetting mechanics or controller."""
import gzip,json,pickle,time,traceback
import mujoco
import numpy as np
from .configuration import OUT,C1,freeze
from developsuit.published_baselines_v2.common import (ROOT,DT,plant,load_data,clone_setup,Measurements,
    hard_safety,apply,pack,save_data,write_json)
CACHE=ROOT/'results/p7_c1_published_baseline_physical_adaptation_v2'


def resume(state,on):
    freeze();label='NEW_ON' if on else 'NEW_OFF';folder=OUT/'short_windows'/state/label
    old=json.loads((folder/'run_result.json').read_text());assert not old['failure'] and old['samples']==250
    assert not (folder/'run_result_at_250ms.json').exists()
    write_json(folder/'run_result_at_250ms.json',old)
    z=dict(np.load(folder/'trajectory.npz'))
    assert z['weld_active'].all() and z['support_normal_N'].max()==0
    model=mujoco.MjModel.from_xml_path(str(plant.XML_DEFAULT));model.opt.timestep=DT
    data=load_data(folder/'checkpoint_250ms_mjdata.pkl.gz',model);setup=clone_setup(model,data)
    with gzip.open(folder/'checkpoint_250ms_controller.pkl.gz','rb') as f:controller=pickle.load(f)
    start=int(round(data.time/DT));original_start=int(round(old['start_time_s']/DT));end=original_start+1000
    assert start==original_start+250
    io=Measurements(setup);io.last_eef_twist=z['eef_twist'][-1].copy()
    previous=data.ctrl[setup['arm_actuators']].copy();np.testing.assert_array_equal(previous,z['tau_applied'][-1])
    sched=dict(np.load(CACHE/'diagnostic_task_schedule.npz'));rows=[];failure=None;started=time.perf_counter()
    try:
        for index in range(start,end):
            t=time.perf_counter();local=io.local();tau,extra=controller.step(float(data.time),index,local)
            wall=time.perf_counter()-t;row=io.evaluation_row(index,sched,previous,tau,wall,local);row.update(extra)
            row.update(raw_sensor_time=float(data.time)-DT,compensation_time=float(data.time),evaluation_time=float(data.time),tau_requested=np.asarray(tau).ravel().copy())
            try:apply(setup,sched,index,tau)
            except Exception as ex:
                failure=dict(time_s=float(data.time),reason=str(ex),requested_tau=tau,requested_terms=extra,
                    classification='VALID-CLOSED-LOOP / SAFETY-TERMINATED',last_applied_tau=previous);break
            rows.append(row);mujoco.mj_step(model,data);previous=tau.ravel().copy()
    except Exception as ex:
        failure=dict(time_s=float(data.time),reason=str(ex),classification='IMPLEMENTATION-INVALID',traceback=traceback.format_exc())
    if rows:
        new=pack(rows);combined={k:np.concatenate([z[k],new[k]],axis=0) for k in z}
        np.savez_compressed(folder/'trajectory.npz',**combined)
    else:combined=z
    try:hard_safety(setup,data.ctrl[setup['arm_actuators']]);terminal=dict(passed=True)
    except Exception as ex:
        terminal=dict(passed=False,reason=str(ex))
        if failure is None:failure=dict(time_s=float(data.time),reason=str(ex),classification='TERMINAL-SAFETY-TERMINATED')
    save_data(folder/'terminal_mjdata.pkl.gz',data)
    with gzip.open(folder/'terminal_controller.pkl.gz','wb') as f:pickle.dump(controller,f,protocol=5)
    write_json(folder/'communication_events.json',controller.bus.events)
    result=dict(old,end_time_s=float(data.time),samples=len(combined['time']),duration_s=len(combined['time'])*DT,
        failure=failure,terminal_safety=terminal,wall_s=old['wall_s']+time.perf_counter()-started,
        checkpoints=old['checkpoints']+([1.] if len(combined['time'])==1000 else []),
        actual_250ms_state_continued=True,mechanical_or_controller_reset_at_250ms=False)
    write_json(folder/'run_result.json',result)
    print(label,state,result['samples'],failure,flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--state',choices=['S1','S2'],required=True);p.add_argument('--off',action='store_true');a=p.parse_args()
    resume(a.state,not a.off)
