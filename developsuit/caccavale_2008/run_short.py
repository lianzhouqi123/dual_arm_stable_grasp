"""Actual serial CPU MuJoCo diagnostic windows; no full task or gain search."""
import argparse,gzip,json,pickle,shutil,time,traceback
import mujoco
import numpy as np
from .common import *
from .controller import CaccavaleAdapted
from developsuit.published_baselines_v2.common import load_data,clone_setup,Measurements,hard_safety,apply,pack,save_data,platform_support


def checkpoint(folder,label,setup,c,io,previous):
    save_data(folder/f'{label}_mjdata.pkl.gz',setup['data'])
    with gzip.open(folder/f'{label}_controller.pkl.gz','wb') as f:pickle.dump(c,f,protocol=5)
    write_json(folder/f'{label}_auxiliary.json',dict(time_s=float(setup['data'].time),next_global_index=int(round(setup['data'].time/DT)),
        previous_tau=previous,last_eef_twist=io.last_eef_twist,
        nominal_observer_filter_state='none; native caches retained',controller_models_restore='attach new io.bias.arms kinematic model instances; no controller law/state is copied from another method'))


def run(state,mode,duration_ms=250):
    A=json.loads((OUT/'PHASE_A_RESULTS.json').read_text());assert A['C0_C1_math_interface_gate_pass']
    if mode!='C0':
        result=json.loads((OUT/f'short_windows/{state}/C0/run_result.json').read_text())
        if result['failure'] is not None or result['accepted_steps']<250:
            return dict(skipped=True,reason='C0 inner-loop physical gate not complete',state=state,mode=mode)
    freeze=json.loads((OUT/'PARAMETERS_FROZEN_BEFORE_PHYSICS.json').read_text());p=freeze['adapted']
    assert sha(CODE/'controller.py')==freeze['controller_sha256']['controller.py']
    folder=OUT/'short_windows'/state/mode
    if folder.exists():raise RuntimeError(f'Preserve existing real branch: {folder}')
    folder.mkdir(parents=True)
    write_json(folder/'command.json',dict(module='developsuit.caccavale_2008.run_short',state=state,mode=mode,duration_ms=duration_ms,
        python_executable='/home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python',source_at_start={str(f.relative_to(ROOT)):sha(f) for f in CODE.glob('*.py')},
        original_safety_preserved=True,source_printed_external_qualified=False,
        purpose='PRINTED_EQ22_DIAGNOSTIC' if mode in ['C2','C3'] else 'INDEPENDENT_INNER_INTERNAL_QUALIFICATION'))
    model=mujoco.MjModel.from_xml_path(str(plant.XML_DEFAULT));model.opt.timestep=DT
    data=load_data(INPUT/f'{state}_full_mjdata.pkl.gz',model)
    cached={k:np.asarray(getattr(data,k)).copy() for k in ['qpos','qvel','qacc_warmstart','sensordata','site_xpos','site_xmat','ctrl','eq_active']}
    setup=clone_setup(model,data);assert all(np.array_equal(getattr(data,k),v) for k,v in cached.items())
    previous=data.ctrl[setup['arm_actuators']].copy();hard_safety(setup,previous)
    io=Measurements(setup);local=io.local();schedule=dict(np.load(OUT/'task_schedule.npz'))
    start=int(round(data.time/DT));grasps=np.asarray(json.loads((ROOT/'configs/rbf_v3_grasp_calibration.json').read_text())['grasp_pose_object'])
    target=tuple(schedule[k][start] for k in ['desired_pose','desired_twist','desired_acceleration'])
    c=CaccavaleAdapted(p,mode,local,grasps,io.bias.arms,target)
    checkpoint(folder,'initial',setup,c,io,previous)
    write_json(folder/'INITIALIZATION_AUDIT.json',dict(native_cache_unchanged=True,initial_time_s=float(data.time),
        initial_support=platform_support(setup),controller_PID_integral_initial=[pid.integral for pid in c.pid],
        initial_qr=c.qr,initial_dqr=c.dqr,external_initialization='current desired COM pose/twist only',
        internal_initialization='current external rigid map with physical grasp orientations',
        base_acceleration_first_tick_assumption='zero world root acceleration; no previous controller/derivative state imported',
        previous_saved_control_used_only='original native sensor causality and first evaluated torque-rate; never fed to PID/reference',
        all_modes_same_native_mechanical_state=True,Ours_controller_state_or_bias_torque_used=False))
    rows=[];attempts=[];failure=None;stages=[];clock=time.perf_counter()
    for index in range(start,start+duration_ms):
        try:
            wall=time.perf_counter();local=io.local()
            target=tuple(schedule[k][index] for k in ['desired_pose','desired_twist','desired_acceleration'])
            tau,extra=c.step(float(data.time),index,local,target);elapsed=time.perf_counter()-wall
            row=io.evaluation_row(index,schedule,previous,tau,elapsed,local);row.update(extra)
            row.update(tau_requested=tau.ravel().copy(),last_applied_tau=previous.copy(),request_accepted=True,
                raw_sensor_time=float(data.time)-DT,compensation_time=float(data.time),evaluation_time=float(data.time))
            try:apply(setup,schedule,index,tau)
            except Exception as ex:
                row['request_accepted']=False;row['tau_applied']=previous.copy();attempts.append(row)
                failure=dict(time_s=float(data.time),global_index=index,reason=str(ex),kind='ORIGINAL_HARD_SAFETY_REJECTION',
                    requested_tau=tau,last_applied_tau=previous,requested_components=extra,request_not_applied=True)
                break
            attempts.append(row);rows.append(row);mujoco.mj_step(model,data);previous=tau.ravel().copy()
            completed=index-start+1
            if completed in [10,50,250,1000]:
                hard_safety(setup,previous);checkpoint(folder,f'checkpoint_{completed}ms',setup,c,io,previous)
                stage=dict(duration_ms=completed,physics_time_s=float(data.time),original_safety_pass=True,
                    max_requested_tau_to_date_Nm=float(max(abs(r['tau_requested']).max() for r in rows)),same_instance=True)
                stages.append(stage);print(state,mode,stage,flush=True)
        except Exception as ex:
            failure=dict(time_s=float(data.time),global_index=index,reason=str(ex),traceback=traceback.format_exc(),kind='EXECUTION_OR_NUMERICAL_FAILURE');break
    if rows:np.savez_compressed(folder/'trajectory.npz',**pack(rows))
    if attempts:np.savez_compressed(folder/'attempted_control_ticks.npz',**pack(attempts))
    checkpoint(folder,'terminal',setup,c,io,previous)
    try:hard_safety(setup,previous);terminal_safe=True
    except Exception as ex:
        terminal_safe=False
        if failure is None:failure=dict(time_s=float(data.time),reason=str(ex),kind='ORIGINAL_TERMINAL_SAFETY_FAILURE')
    result=dict(state=state,mode=mode,planned_ms=duration_ms,accepted_steps=len(rows),attempted_steps=len(attempts),
        initial_time_s=start*DT,terminal_time_s=float(data.time),duration_s=len(rows)*DT,
        failure=failure,stages=stages,terminal_original_safety_pass=terminal_safe,wall_time_s=time.perf_counter()-clock,
        same_controller_and_plant_instance_across10_50_250ms=True,parameter_configuration=p['name'],
        pure_PID_no_inverse_dynamics=True,central_full_wrench_reads=len(attempts),logical_wrench_values_per_read=12,
        wrench_memory_sample_bytes=sum(np.asarray(r['contact_control_world']).nbytes for r in attempts),
        logical_sample_bytes_are_not_network_packet_telemetry=True,
        source_equilibrium_qualification=mode in ['C0','C1'],
        scientific_role='PRINTED_EQ22_DIAGNOSTIC_ONLY' if mode in ['C2','C3'] else 'SHORT_WINDOW_QUALIFICATION',
        no_1s_extension_reason='Printed Eq22 fails independent physical equilibrium/restoring gate, so no full-C3 ready claim or extension' if mode in ['C2','C3'] else 'C0/C1 protocol stops at250ms',
        full36_run=False,old_controllers_not_executed=True)
    write_json(folder/'run_result.json',result);write_json(folder/'safety_events.json',[] if failure is None else [failure])
    print(state,mode,'completed',len(rows),'failure',None if failure is None else failure['reason'],flush=True)
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--state',choices=['S1','S2']);parser.add_argument('--mode',choices=['C0','C1','C2','C3']);parser.add_argument('--all',action='store_true');a=parser.parse_args()
    if a.all:
        results=[]
        for mode in ['C0','C1','C3']:
            for state in ['S1','S2']:results.append(run(state,mode))
        results.append(run('S1','C2',50));write_json(OUT/'REAL_BRANCH_RESULTS.json',results)
    else:run(a.state,a.mode,50 if a.mode=='C2' else 250)
    verify()


if __name__=='__main__':main()
