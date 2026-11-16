"""Wrap the unchanged G2-G5 Runtime; add task input and aligned full-rate RAW."""
import argparse
from contextlib import contextmanager
import gzip
import os
import pickle
import time
import traceback
from unittest.mock import patch
import numpy as np
from .configuration import *
from demo._shared.experiment_scenarios import SCENARIOS,plan_from_config,run_duration

LIFT_START_TICK = 9500  # lift阶段的第一个全局tick；在该tick控制计算前设置断点可停在lift之前


@contextmanager
def _live_viewer(model, data, enabled):
    """Own one passive viewer for one physical scene rollout."""
    if not enabled:
        yield None
        return
    import mujoco.viewer

    viewer = mujoco.viewer.launch_passive(model, data)
    try:
        viewer.sync()
        yield viewer
    finally:
        viewer.close()

def bind(out):
    # Only the config location changes; every controller parameter is byte-copied.
    os.environ['G2G2_OUT']=str(out/'inputs')
    from developsuit.g2g2_a4_n_arm import common
    common.OUT=out/'inputs'

def load_runtime(out,case):
    import mujoco
    bind(out)
    from developsuit.g2g2_a4_n_arm.runtime import Runtime
    label=CASES[case][0]; folder=out/'inputs'/label
    with gzip.open(folder/'ARCHIVED_INITIAL.pkl.gz','rb') as f: archive=pickle.load(f)
    m=archive['data'].model; d=mujoco.MjData(m); mujoco.mj_copyData(d,m,archive['data'])
    rt=Runtime(m,d,folder/'model.xml',archive['calibration'],archive)
    cfg=read(out/'inputs/FROZEN_CONFIG.json')
    for section,obj in [('primary_NTSMC',rt.controller.v3),('primary_PD',rt.controller.config)]:
        for key,val in cfg[section].items(): np.testing.assert_allclose(getattr(obj,key),val,rtol=0,atol=1e-14)
    assert rt.n==CASES[case][2] and not hasattr(rt,'ref')
    assert rt.cfg==cfg and m.opt.timestep==DT
    assert all(d.eq_active[r['equality']] for r in rt.entries)
    axis=m.geom('transport_object_geom').pos[:2]
    angles=np.rad2deg(np.arctan2(rt.calibration['grasps'][:,1]-axis[1],rt.calibration['grasps'][:,0]-axis[0]))%360
    if case=='G2': np.testing.assert_allclose(angles,[0,120,240],atol=1e-8)
    if case=='G4': np.testing.assert_allclose(angles,[0,90,180,270],atol=1e-8)
    return rt,archive,angles

def run_case(out,case, *, enable_live_viewer=False,stop_tick=None):
    import mujoco
    from developsuit.g2a_n3.measurement import NArmWrenchEstimator
    from developsuit.g2b_n3.primary import blocks,decompose_contacts
    from developsuit.p4_s3b.recording import ArrayRecorder
    from developsuit.runtime import local_fullband_plant as f
    np.random.seed(read(out/'inputs/FROZEN_CONFIG.json')['seed'])
    plan=plan_from_config(read(out/'CONFIG_FROZEN.json'))
    stop_tick=plan['stop_tick'] if stop_tick is None else stop_tick
    noise_lo,noise_hi=plan['disturbance_window_ticks']
    rt,archive,angles=load_runtime(out,case); m,d=rt.model,rt.data; n=rt.n
    support_geom=m.geom('fixed_transport_support').id
    m.geom_rgba[support_geom,3]=0.0
    folder=out/'inputs'/CASES[case][0]
    with np.load(folder/'TASK_SCHEDULE.npz') as z: schedule={k:z[k] for k in z.files}
    with np.load(out/'disturbances'/f'{case}_DISTURBANCE.npz') as z: noise={k:z[k] for k in z.files}
    # Every old sine/burst branch is removed by replacing the complete mount schedule.
    schedule['mount_reference']=mount_schedule(noise,plan,n)
    observer=NArmWrenchEstimator(m,rt.entries); arrays=ArrayRecorder(stop_tick-START)
    payload=m.body('transport_object').id; joint=m.joint('transport_object_freejoint'); qa=joint.qposadr[0]; va=joint.dofadr[0]
    mount_ids=np.array([[m.joint(name+('' if i==0 else f'_{i+1}')).id for name in f.MOUNT1_JOINTS] for i in range(n)])
    mount_q=m.jnt_qposadr[mount_ids]; mount_v=m.jnt_dofadr[mount_ids]; stiffness=m.jnt_stiffness[mount_ids]
    com_angles=np.rad2deg(np.arctan2(rt.calibration['grasps'][:,1]-rt.calibration['com'][1],rt.calibration['grasps'][:,0]-rt.calibration['com'][0]))%360
    write(out/'validation'/f'{case}_INITIALIZATION.json',dict(n=n,axis_angles_deg=angles,COM_angles_deg=com_angles,initial_native_time=d.time,
        archive_sha256=sha(folder/'ARCHIVED_INITIAL.pkl.gz'),model_sha256=sha(folder/'model.xml'),
        exact_archive_state=all(np.array_equal(getattr(d,k),getattr(archive['data'],k)) for k in ('qpos','qvel','sensordata','qacc','eq_active')),
        frozen_config_equal=rt.cfg==read(out/'inputs/FROZEN_CONFIG.json'),actuators=rt.actuators,mount_joint_ids=mount_ids,mount_stiffness=stiffness))
    source=mujoco.mj_step; steps=0; ledger=[]; failure=None; near=0; started=time.perf_counter(); previous_actual=rt.previous.reshape(n,6).copy()
    def advance(model,data,*args,**kwargs):
        nonlocal steps
        if model is not m or data is not d or args or kwargs: raise RuntimeError('UNEXPECTED_PHYSICAL_STEP')
        before=float(data.time); source(m,d); steps+=1; ledger.append([before,float(d.time)])
    with _live_viewer(m, d, enable_live_viewer) as viewer, patch.object(mujoco,'mj_step',advance):
        for idx in range(START,stop_tick):
            if idx == LIFT_START_TICK:
                pass  # 在此行打断点：已完成8.5–9.5s，尚未计算lift阶段控制
            before_steps=steps; p=None
            try:
                q=d.qpos.copy(); v=d.qvel.copy(); native=float(d.time)
                p=rt.compute(*[schedule[k][idx] for k in ('desired_pose','desired_twist','desired_acceleration')],task_time=idx*DT)
                # Private scratch is current before-step geometry; packets collected by apply use this same state.
                geom=rt._kinematic_data; com=geom.xipos[payload].copy()
                points=np.array([geom.site_xpos[e['eef']] for e in rt.entries]); G=np.hstack(blocks(com,points))
                root=p['root_pose_world'].copy(); eef=p['actual_eef_pose'].copy()
                rt.apply(p,schedule['mount_reference'][idx]); contacts=observer.estimate(rt.acquisition.last_packets)
                parts=decompose_contacts(contacts,G); applied=d.actuator_force[rt.actuators].copy()
                fields=('hf_x','hf_v','hf_acceleration','hf_force','residual','desired_contact','primary_acceleration',
                    'A4_delta_acceleration','primary_filtered_reaching','primary_raw_reaching','RBF_weight_norm','local_RBF_update_counts',
                    'reference_position_peak','reference_velocity_peak','reference_acceleration_peak','reference_jerk_peak',
                    'old_REF1_delta','old_Common_projection_delta','internal_JTF_torque','LF_torque')
                row={k:p[k].copy() for k in fields}
                j=idx-noise_lo; active=0<=j<noise_hi-noise_lo; zero=np.zeros((n,6))
                wrench_res=[]; weld_rows=[]
                for e in rt.entries:
                    mask=(d.efc_type[:d.nefc]==mujoco.mjtConstraint.mjCNSTR_EQUALITY)&(d.efc_id[:d.nefc]==e['equality'])
                    weld_rows.append(int(np.sum(mask)))
                    residual=d.efc_pos[:d.nefc][mask]; wrench_res.append(residual if residual.shape==(6,) else np.full(6,np.nan))
                packet_points=np.array([packet.eef_position_world for packet in rt.acquisition.last_packets])
                reference_exceeded=np.array([np.any(p['reference_'+k+'_peak']>np.array(rt.cfg['monitor_limits'][k])*(1+1e-10)) for k in ('position','velocity','acceleration','jerk')])
                row.update(time=idx*DT,task_tick=idx,phase=int(schedule['phase_id'][idx]),native_time=native,native_time_after=float(d.time),
                    control_tick=p['tick'],physical_step=steps,qpos=q,qvel=v,post_qpos=d.qpos.copy(),post_qvel=d.qvel.copy(),
                    payload_pos=q[qa:qa+3],payload_quat=q[qa+3:qa+7],payload_pos_des=p['desired_payload_pose'][:3],payload_quat_des=p['desired_payload_pose'][3:],
                    payload_twist=v[va:va+6],payload_COM_world=com,eef_pose_world=eef,grasp_r_world=points-com,eef_from_packet=packet_points,
                    observer_sample_time=np.array([a.timestamp for a in rt.acquisition.last_packets]),
                    observer_use_time=float(d.time),observer_raw_FT=np.array([a.sensor_wrench for a in rt.acquisition.last_packets]),
                    physical_contact_wrench=contacts,grasp_matrix=G,physical_common_wrench=parts['Common'],physical_internal_wrench=parts['Internal'],
                    physical_internal_force=parts['Internal'][:,:3],physical_internal_moment=parts['Internal'][:,3:],
                    desired_internal_wrench=(parts['projector']@p['desired_contact'].ravel()).reshape(n,6),
                    requested_torque=p['torque_requested'].reshape(n,6),applied_torque=applied,
                    applied_torque_rate=(applied-previous_actual)/DT,actuator_ctrl_readback=d.ctrl[rt.actuators].copy(),
                    actuator_qfrc_readback=d.qfrc_actuator[np.array([e['joint_dof'] for e in rt.entries])].copy(),
                    disturbance_raw_white=noise['raw_white'][j] if active else zero,
                    disturbance_active=active,
                    disturbance_raw_input=noise['raw_input'][j] if active else zero,
                    disturbance_filtered=noise['filtered'][j] if active else zero,
                    disturbance_applied_reference=schedule['mount_reference'][idx],
                    disturbance_applied_generalized_force=d.qfrc_applied[mount_v].copy(),
                    base_mount_qpos=q[mount_q],base_mount_qvel=v[mount_v],base_pose_world=root,base_twist_world=p['root_twist_world'],
                    base_mount_qpos_after=d.qpos[mount_q].copy(),base_mount_qvel_after=d.qvel[mount_v].copy(),
                    random_seed=SEED,robot_ids=np.arange(n),weld_active=np.array([d.eq_active[e['equality']] for e in rt.entries]),
                    weld_constraint_rows=np.array(weld_rows),weld_constraint_residual=np.array(wrench_res),
                    solver_niter=d.solver_niter.copy(),solver_warning_count=sum(w.number for w in d.warning),
                    warning_counts=np.array([w.number for w in d.warning]),
                    finite=bool(np.isfinite(np.r_[d.qpos,d.qvel,d.qacc,applied.ravel(),contacts.ravel()]).all()),
                    requested_hard_limit=np.any(abs(p['torque_requested'])>=80),applied_saturation=np.abs(applied-d.ctrl[rt.actuators])>1e-10,
                    reference_monitor_exceeded=reference_exceeded,
                    torque_decomposition_error=p['torque_requested']-(p['nominal_bias']+p['tau_static_payload']+p['tau_primary_self']+p['tau_A4_self_delta']+p['tau_P']+p['tau_D']+p['RBF_torque']),
                    command_reconstruction_error=p['command_reconstruction_error'],
                    payload_qfrc_applied=d.qfrc_applied[va:va+6].copy(),payload_xfrc_applied=d.xfrc_applied[payload].copy())
                arrays.append(row); previous_actual=applied.copy()
                if viewer is not None and steps % 10 == 0:
                    viewer.sync()
                if steps!=before_steps+1 or abs(d.time-native-DT)>1e-9: raise RuntimeError('PHYSICAL_CADENCE_FAILURE')
                if not row['finite']: raise RuntimeError('NONFINITE_PHYSICAL_STATE')
                if row['solver_warning_count']: raise RuntimeError('SOLVER_WARNING')
                if not row['weld_active'].all() or not np.all(row['weld_constraint_rows']==6): raise RuntimeError('WELD_INVALID')
                if not np.array_equal(applied,row['requested_torque']): raise RuntimeError('APPLIED_REQUESTED_TORQUE_MISMATCH')
                if np.max(abs(applied))>=80: raise RuntimeError('APPLIED_TORQUE_HARD_LIMIT')
                if np.any(row['payload_qfrc_applied']) or np.any(row['payload_xfrc_applied']): raise RuntimeError('IDEAL_PAYLOAD_SUPPORT')
                if any(payload in m.geom_bodyid[np.array(c.geom)] for c in d.contact): raise RuntimeError('UNDECLARED_PAYLOAD_CONTACT')
                if max(np.max(abs(row['command_reconstruction_error'])),np.max(abs(row['torque_decomposition_error'])))>1e-9: raise RuntimeError('COMMAND_DECOMPOSITION_MISMATCH')
                np.testing.assert_allclose(packet_points,points,rtol=0,atol=1e-12)
                near=near+1 if np.max(abs(applied))>=78.4 else 0
                if near>=20: raise RuntimeError('PERSISTENT_NEAR_SATURATION')
                if arrays.used%1000==0:
                    write(out/'logs'/f'{case}_PROGRESS.json',dict(samples=arrays.used,physical_steps=steps,task_time=idx*DT,wall_s=time.perf_counter()-started))
                    print(case,arrays.used,f'/{stop_tick-START}',f't={idx*DT:.3f}',flush=True)
            except Exception as exc:
                candidate=rt.last_candidate
                failure=dict(task_time=idx*DT,native_time=float(d.time),physical_step_taken=steps>before_steps,
                    physical_steps=steps,samples=arrays.used,error=repr(exc),traceback=traceback.format_exc(),
                    candidate_torque_peak_Nm=float(np.max(abs(candidate['torque_requested']))) if candidate else None)
                if candidate: np.savez_compressed(out/'raw'/f'{case}_FAILED_CANDIDATE.npz',**{k:v for k,v in candidate.items() if isinstance(v,(np.ndarray,int,float,bool,np.integer))})
                write(out/'logs'/f'{case}_FAILURE.json',failure); print(failure,flush=True); break
    arrays.save(raw_path(out,case)); np.savez_compressed(out/'raw'/f'{case}_STEP_LEDGER.npz',times=np.array(ledger))
    values=arrays.values()
    schema={k:dict(shape=v.shape,dtype=str(v.dtype)) for k,v in values.items()}
    write(out/'raw'/f'{case}_SCHEMA.json',dict(arrays=schema,
        units='SI: m, s, rad, N, Nm; quaternion wxyz; twist [linear,angular]; wrench [Fx,Fy,Fz,Mx,My,Mz]',
        frames='EEF/contact and COM in world axes. Contact moments at each EEF. Base mount slide/hinge coordinates in original model joint axes.',
        timing='time=task pre-step tick. qpos/payload/eef/G at t. Observer packet collected after mj_step with timestamp native t and before-step geometry. applied torque held over [t,t+.001). post_qpos at t+.001.',
        source='fresh physical rollout; unchanged G2G5 Runtime.compute/apply',raw_sha256=sha(raw_path(out,case))))
    status=dict(case=case,label=CASES[case][0],n=n,planned_steps=stop_tick-START,physical_steps=steps,samples=arrays.used,
        completed=failure is None and steps==stop_tick-START,partial=stop_tick<plan['stop_tick'],
        scenario=plan['scenario'],scenario_duration_s=plan['duration_s'],requested_duration_s=stop_tick*DT,
        failure=failure,wall_s=time.perf_counter()-started,
        max_requested_Nm=float(np.max(abs(values['requested_torque']))) if arrays.used else None,
        max_applied_Nm=float(np.max(abs(values['applied_torque']))) if arrays.used else None)
    write(out/'logs'/f'{case}_STATUS.json',status); print(status,flush=True)
    return status

def main(argv=None,default_scenario=LEGACY):
    p=argparse.ArgumentParser(__doc__); modes=p.add_mutually_exclusive_group(required=True)
    for flag in ('run-all','postprocess-only','render-only','validate-only','prepare-only'): modes.add_argument('--'+flag,action='store_true')
    p.add_argument('--case',nargs='+',choices=[*CASES,*[v[0] for v in CASES.values()]],help='选择一个或多个场景；默认运行全部场景')
    display=p.add_mutually_exclusive_group()
    display.add_argument('--viewer',action='store_true',help='物理仿真过程中打开MuJoCo窗口')
    display.add_argument('--headless',action='store_true',help='关闭实时窗口，使用无窗口后端')
    p.add_argument('--output',type=Path,default=DEFAULT_OUT)
    p.add_argument('--scenario',choices=SCENARIOS,default=default_scenario)
    p.add_argument('--duration',type=float,help='Optional partial run stop time; default is the selected scenario end')
    args=p.parse_args(argv)
    out=protect_output(args.output)
    plan=scenario_plan(args.scenario)
    try:duration=run_duration(args.duration,plan)
    except ValueError as exc:p.error(str(exc))
    if (args.run_all or args.prepare_only) and args.output==DEFAULT_OUT:
        if args.scenario!=LEGACY:out=out.with_name(out.name+'_'+args.scenario)
        if out.exists():out=out.with_name(out.name+'_'+datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_%f'))
    cases=[resolve_case(value) for value in args.case] if args.case else list(CASES)
    enable_live_viewer=bool(args.viewer and not args.headless)
    if args.run_all or args.prepare_only:
        prepare(out,cases,args.scenario)
        print('OUTPUT',out,flush=True)
        if args.prepare_only: return
        statuses={}
        for case in cases:
            try: statuses[case]=run_case(out,case,enable_live_viewer=enable_live_viewer,stop_tick=round(duration/DT))
            except Exception as exc:
                statuses[case]=dict(case=case,completed=False,physical_steps=0,samples=0,failure=dict(error=repr(exc),traceback=traceback.format_exc()))
                write(out/'logs'/f'{case}_STATUS.json',statuses[case])
                traceback.print_exc()
        write(out/'logs/RUN_STATUS.json',statuses)
        if any(not status['completed'] for status in statuses.values()):raise SystemExit(2)
        return
    if args.postprocess_only:
        # Explicitly reject all physical integration during postprocessing.
        import mujoco
        from .report import postprocess
        with patch.object(mujoco,'mj_step',side_effect=AssertionError('POSTPROCESS_CANNOT_ADVANCE_PHYSICS')): postprocess(out)
    if args.render_only:
        from .render import render_all
        render_all(out)
    if args.postprocess_only or args.validate_only:
        from .validate import validate
        result=validate(out)
        print('VALIDATION:',result['passed'],flush=True)
        if not result['passed']: raise SystemExit(2)
if __name__=='__main__': main()
