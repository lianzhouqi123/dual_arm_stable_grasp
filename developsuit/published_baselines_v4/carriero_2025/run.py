"""P7-C4: new direct velocity servo, independent frozen physical branches."""
from __future__ import annotations
import argparse,copy,gzip,json,pickle,time,traceback
from pathlib import Path
import mujoco
import numpy as np
from developsuit.published_baselines_v2.common import (ROOT,DT,plant,prepare,Measurements,
    apply,pack,save_data,load_data,clone_setup,write_json,sha,platform_support)
from .controller import CarrieroAdapted
from .configuration import OUT,C1,SERVO,freeze
V2=ROOT/'results/p7_c1_published_baseline_physical_adaptation_v2'

def sources(directory):
    files=list(Path(__file__).parent.glob('*.py'))
    write_json(directory/'source_hashes_at_run.json',{str(p.relative_to(ROOT)):sha(p) for p in files})
    target=directory/'source_at_run';target.mkdir()
    for p in files:(target/p.name).write_bytes(p.read_bytes())

def branch(parameters,kind,state=None,compliance=True,max_end=17.):
    freeze()
    A=json.loads((OUT/'phase_A_test_results.json').read_text());assert A['passed']
    label='NEW_ON' if compliance else 'NEW_OFF'
    directory=OUT/('short_windows' if kind=='short' else 'continuous')/(state or 'from_zero')/label
    if directory.exists():raise RuntimeError(f'Preserve existing branch {directory}')
    directory.mkdir(parents=True);sources(directory)
    write_json(directory/'parameters.json',parameters)
    write_json(directory/'servo_parameters.json',SERVO)
    env=None;replay={}
    if kind=='short':
        states=json.loads((V2/'diagnostic_states_audit.json').read_text())['states']
        proof=states[state]
        assert proof['support_normal_peak_last100ms_N']==0 and proof['support_normal_impulse_last100ms_Ns']==0
        assert all(proof['weld_active'])
        model=mujoco.MjModel.from_xml_path(str(plant.XML_DEFAULT))
        model.opt.timestep=DT
        data=load_data(V2/f'{state}_full_mjdata.pkl.gz',model);setup=clone_setup(model,data)
        sched=dict(np.load(V2/'diagnostic_task_schedule.npz'))
        saved=np.load(V2/f'{state}_mechanical_state.npz')
        replay={k:float(np.max(abs(np.asarray(getattr(data,k),float)-np.asarray(saved[k],float))))
            for k in ('qpos','qvel','ctrl','qacc_warmstart','eq_active','sensordata')}
        assert max(replay.values())==0
        previous=data.ctrl[setup['arm_actuators']].copy() # Evaluation rate only.
        start=int(round(data.time/DT));end=start+250
        proof.update(actual_initial_support=platform_support(setup),replay_max_errors=replay)
        write_json(directory/'snapshot_audit.json',proof)
    else:
        pre,initial,audit,env,setup,sched,burst=prepare()
        data=setup['data'];model=setup['model'];start=8500;end=round(max_end/DT)
        previous=initial['previous_tau'].copy()
        np.savez_compressed(directory/'pregrasp.npz',**pre)
        np.savez_compressed(directory/'task_schedule.npz',**sched)
        np.savez_compressed(directory/'physical_burst.npz',**{k:v for k,v in burst.items() if not isinstance(v,dict)})
        write_json(directory/'pregrasp_audit.json',audit)
    io=Measurements(setup);local=io.local()
    calibration=json.loads((ROOT/'configs/rbf_v3_grasp_calibration.json').read_text())
    grasps=np.array(calibration['grasp_pose_object'])
    controller=CarrieroAdapted(parameters,sched,local,grasps,compliance,start_time=float(data.time))
    np.savez_compressed(directory/'controller_initialization.npz',
        eef_charts=np.array([c.anchor for c in controller.charts]),
        references=np.array([n.xr for n in controller.nodes]),estimator=np.zeros((2,6)))
    rows=[];failure=None;checkpoints=[];started=time.perf_counter()
    try:
        for index in range(start,end):
            before=time.perf_counter();local=io.local()
            tau,extra=controller.step(float(data.time),index,local)
            wall=time.perf_counter()-before
            row=io.evaluation_row(index,sched,previous,tau,wall,local);row.update(extra)
            row.update(raw_sensor_time=float(data.time)-(0 if kind=='continuous' and index==8500 else DT),
                compensation_time=float(data.time),evaluation_time=float(data.time),
                tau_requested=np.asarray(tau).ravel().copy())
            try:apply(setup,sched,index,tau)
            except Exception as ex:
                failure=dict(time_s=float(data.time),reason=str(ex),requested_tau=tau,
                    requested_terms=extra,classification='VALID-CLOSED-LOOP / SAFETY-TERMINATED',
                    last_applied_tau=previous,last_valid_time_s=float(rows[-1]['time']) if rows else None)
                break
            rows.append(row);mujoco.mj_step(model,data);previous=tau.ravel().copy()
            if kind=='continuous' and index+1 in (10500,17000):
                t=(index+1)*DT;save_data(directory/f'checkpoint_{t:g}s_mjdata.pkl.gz',data)
                with gzip.open(directory/f'checkpoint_{t:g}s_controller.pkl.gz','wb') as stream:pickle.dump(controller,stream,protocol=5)
                checkpoints.append(t);print(label,'checkpoint',t,flush=True)
            if kind=='short' and index-start+1 in (10,50,250,1000):
                checkpoints.append((index-start+1)*DT)
                if index-start+1==250:
                    save_data(directory/'checkpoint_250ms_mjdata.pkl.gz',data)
                    with gzip.open(directory/'checkpoint_250ms_controller.pkl.gz','wb') as stream:pickle.dump(controller,stream,protocol=5)
            if (index+1)%1000==0:print(label,kind,state,'time',data.time,'tau',np.max(abs(tau)),flush=True)
    except Exception as ex:
        failure=dict(time_s=float(data.time),reason=str(ex),traceback=traceback.format_exc(),classification='IMPLEMENTATION-INVALID')
    finally:
        if env is not None:env.close()
    if rows:np.savez_compressed(directory/'trajectory.npz',**pack(rows))
    terminal_safety=None
    try:
        from developsuit.published_baselines_v2.common import hard_safety
        hard_safety(setup,data.ctrl[setup['arm_actuators']]);terminal_safety=dict(passed=True)
    except Exception as ex:
        terminal_safety=dict(passed=False,reason=str(ex))
        if failure is None:failure=dict(time_s=float(data.time),reason=str(ex),classification='TERMINAL-SAFETY-TERMINATED')
    save_data(directory/'terminal_mjdata.pkl.gz',data)
    with gzip.open(directory/'terminal_controller.pkl.gz','wb') as stream:pickle.dump(controller,stream,protocol=5)
    write_json(directory/'communication_events.json',controller.bus.events)
    result=dict(candidate=parameters['name'],kind=kind,state=state,compliance=compliance,
        start_time_s=start*DT,end_time_s=float(data.time),samples=len(rows),duration_s=len(rows)*DT,
        failure=failure,checkpoints=checkpoints,wall_s=time.perf_counter()-started,
        replay_max_errors=replay,from_zero=kind=='continuous',Ours_states_used=kind=='short',
        Ours_controller_outputs_used=False,Ours_controller_internal_states_used=False,
        initialization='zero consensus/empty peer cache, own nominal EEF reference, own zero PI torque integral; no Ours state/output copied',
        next_step_1s_rule='same instance extends beyond 250ms only after first250ms finite and original safety passed',
        terminal_safety=terminal_safety,formal36s_run=False,
        servo_configuration_count=1,reference_acceleration_differentiation=False)
    write_json(directory/'run_result.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('failure','replay_max_errors')},ensure_ascii=False),flush=True)
    if failure:print('FAILURE',failure['time_s'],failure['reason'],flush=True)
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['short','continuous'])
    parser.add_argument('--state',choices=['S1','S2'])
    parser.add_argument('--off',action='store_true');a=parser.parse_args()
    if a.mode=='short' and a.state is None:raise SystemExit('Need --state')
    branch(C1,a.mode,a.state,not a.off)

if __name__=='__main__':main()
