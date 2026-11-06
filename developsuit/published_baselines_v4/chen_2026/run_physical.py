"""P7-C4 one event-open matched diagnostic; no source-DOB repair invented."""
import argparse,copy,gzip,hashlib,json,pickle,time,traceback
from pathlib import Path
import mujoco
import numpy as np
from .configuration import OUT,ROOT,PARAMETERS,MODES,freeze
from .controller import ChenAdapted
from .geometry import move,R
from developsuit.published_baselines_v2.common import (DT,plant,prepare,Measurements,apply,hard_safety,pack,save_data,load_data,clone_setup)

HISTORICAL=ROOT/'results/p7_c1_published_baseline_physical_adaptation_v2'

def dump(path,x):
    def safe(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        if isinstance(v,dict):return {str(k):safe(a) for k,a in v.items()}
        if isinstance(v,(tuple,list)):return [safe(a) for a in v]
        return v
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(safe(x),ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def calibration():
    path=ROOT/'configs/rbf_v3_grasp_calibration.json'
    raw=json.loads(path.read_text());x=plant._load_calibration(path);x['raw_payload']=raw['payload_nominal'];return x

def source_snapshot(directory):
    own=Path(__file__).parent
    for f in own.glob('*.py'):
        dest=directory/'source_at_run'/f.name;dest.parent.mkdir(exist_ok=True,parents=True);dest.write_bytes(f.read_bytes())
    dump(directory/'source_hashes_at_run.json',{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in own.glob('*.py')})

def one(state,mode,target_s=.25):
    candidate=PARAMETERS
    assert state in ('S1','S2') and mode in MODES and target_s==.25
    variant=mode
    assert (OUT/'interface_tests.json').exists() and json.loads((OUT/'interface_tests.json').read_text())['passed']
    freeze()
    short=state is not None
    directory=OUT/('short_windows' if short else 'continuous')/candidate['name']/(f'{state}_{variant}' if short else 'from_zero')
    if directory.exists():raise RuntimeError(f'Preserve existing evidence: {directory}')
    directory.mkdir(parents=True)
    source_snapshot(directory);dump(directory/'parameters.json',candidate)
    environment=None
    if short:
        model=mujoco.MjModel.from_xml_path(str(plant.XML_DEFAULT));model.opt.timestep=DT
        data=load_data(HISTORICAL/f'{state}_full_mjdata.pkl.gz',model)
        setup=clone_setup(model,data)
        sched=dict(np.load(HISTORICAL/'diagnostic_task_schedule.npz'))
        burst=dict(np.load(HISTORICAL/'diagnostic_burst_schedule.npz')) if (HISTORICAL/'diagnostic_burst_schedule.npz').exists() else None
        start_index=int(round(data.time/DT));end_index=start_index+int(round(target_s/DT))
        initial_time=float(data.time)
        dump(directory/'initialization.json',dict(snapshot_source=str(HISTORICAL/f'{state}_full_mjdata.pkl.gz'),
            native_cache_restored=True,initial_forward_on_plant=False,physical_dt_s=float(model.opt.timestep),
            initial_sensor_cache_stamp_s=initial_time-DT,initial_ctrl_is_old_snapshot=True,
            first_controller_tau_is_new_independent_chen=True,Ours_controller_states_copied=False,
            own_distributed_initial='root desired now; follower own EEF static grasp object pose; reference peer delivered after1ms',
            variant=variant,state=state))
    else:
        pre,initial,audit,environment,setup,sched,burst=prepare();model,data=setup['model'],setup['data']
        start_index=8500;end_index=int(round(target_s/DT));initial_time=float(data.time)
        np.savez_compressed(directory/'pregrasp.npz',**pre);dump(directory/'pregrasp_audit.json',audit)
        np.savez_compressed(directory/'task_schedule.npz',**sched)
        np.savez_compressed(directory/'physical_burst.npz',**{k:v for k,v in burst.items() if not isinstance(v,dict)})
    io=Measurements(setup);local=io.local()
    controller=ChenAdapted(candidate,sched,calibration(),local,
        disable_internal=mode=='CHEN-MOTION-ONLY-DIAGNOSTIC',force_refresh=mode!='CHEN-NATIVE-EVENT')
    if variant.startswith('internal_seed_'):
        # Prespecified physical-sign perturbation, not a tuned candidate or main
        # controller. Opposite local reference wrenches, zero common net wrench.
        part=variant.split('_');axis=0 if part[2]=='Fx' else 5
        amp=.2 if axis==0 else .01;sgn=1 if part[3]=='plus' else -1
        controller.nodes[0].internal_integral[axis]=sgn*amp
        controller.nodes[1].internal_integral[axis]=-sgn*amp
    previous=data.ctrl[setup['arm_actuators']].copy() if short else initial['previous_tau'].copy()
    rows=[];failure=None;checkpoints=[];started=time.perf_counter()
    try:
        for index in range(start_index,end_index):
            before=time.perf_counter();local=io.local();tau,extra=controller.step(float(data.time),index,local)
            wall=time.perf_counter()-before
            row=io.evaluation_row(index,sched,previous,tau,wall,local);row.update(extra)
            row.update(raw_sensor_time=float(data.time)-(DT if short or index>8500 else 0.),compensation_time=float(data.time),evaluation_time=float(data.time))
            try:apply(setup,sched,index,tau)
            except Exception as ex:
                failure=dict(time_s=float(data.time),tick=index,reason=str(ex),kind='SAFETY-TERMINATED',
                    proposed_tau=tau,calculated_request=extra['tau_request'],proposed_extra=extra,
                    last_legal_tau=previous,last_legal_control_time_s=float(rows[-1]['time']) if rows else None,
                    illegal_request_not_applied=True)
                break
            row['tau_requested']=tau.copy()
            rows.append(row)
            mujoco.mj_step(model,data);previous=tau.copy()
            if index-start_index+1==50:
                hard_safety(setup,data.ctrl[setup['arm_actuators']])
                save_data(directory/'checkpoint_50ms_mjdata.pkl.gz',data)
                with gzip.open(directory/'checkpoint_50ms_controller.pkl.gz','wb') as f:pickle.dump(controller,f,protocol=5)
                checkpoints.append(dict(duration_s=.05,original_safety_passed=True,same_state_continues=True))
            if not short and index+1 in (10500,17000):
                end=(index+1)/1000
                save_data(directory/f'checkpoint_{end:g}s_mjdata.pkl.gz',data)
                with gzip.open(directory/f'checkpoint_{end:g}s_controller.pkl.gz','wb') as f:pickle.dump(controller,f,protocol=5)
                checkpoints.append(dict(time_s=end,samples=len(rows),own_continuous_state=True))
                print(candidate['name'],'checkpoint',end,flush=True)
    except Exception as ex:
        failure=dict(time_s=float(data.time),reason=str(ex),kind='IMPLEMENTATION-INVALID',traceback=traceback.format_exc())
    finally:
        if environment is not None:environment.close()
    if rows:np.savez_compressed(directory/'closed_loop.npz',**pack(rows))
    terminal_safety=None
    try:
        hard_safety(setup,data.ctrl[setup['arm_actuators']]);terminal_safety=dict(passed=True)
    except Exception as ex:
        terminal_safety=dict(passed=False,reason=str(ex))
        if failure is None:failure=dict(time_s=float(data.time),reason=str(ex),kind='TERMINAL-SAFETY-TERMINATED')
    save_data(directory/'terminal_mjdata.pkl.gz',data)
    with gzip.open(directory/'terminal_controller.pkl.gz','wb') as f:pickle.dump(controller,f,protocol=5)
    dump(directory/'communication_events.json',controller.bus.events)
    dump(directory/'control_events.json',[dict(arm=i,calculation_ticks=n.calculation_ticks,updates=n.updates) for i,n in enumerate(controller.nodes)])
    summary=dict(method=mode,DOB_version='CHEN-PRINTED-DOB',candidate=candidate['name'],state=state,terminal_safety=terminal_safety,
        variant=variant,start_s=initial_time,requested_end_s=end_index/1000,end_s=float(data.time),
        valid_samples=len(rows),valid_duration_s=len(rows)*DT,physical_dt_s=DT,local_control_dt_s=.002,
        communication_period_s=.002,communication_latency_s=.001,wall_s=time.perf_counter()-started,
        failure=failure,checkpoints=checkpoints,started_from_zero=not short,
        last_legal_tau_peak_Nm=float(np.max(abs(previous))),
        source_DOB_fixed_time_qualification=False,
        completion_is_qualification_only=True,formal36_run=False,diagnostic_mode=mode!='CHEN-NATIVE-EVENT')
    dump(directory/'run_result.json',summary)
    print(candidate['name'],state,variant,'steps',len(rows),'end',data.time,'failure',None if failure is None else failure['reason'],flush=True)
    return summary

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--state',choices=['S1','S2'],required=True)
    parser.add_argument('--mode',choices=MODES,required=True);a=parser.parse_args()
    one(a.state,a.mode)

if __name__=='__main__':main()
