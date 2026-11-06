"""Uniform offline metrics. Never rank cumulative costs on unequal windows."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .common import OUT, ROOT, ARCHIVE, DT, write_json
from developsuit.published_baselines.spatial import point_twist_map, move_wrench

MOMENT_WEIGHT=4.523821833545546
WINDOWS=[('available',8.5,36.),('C_0_10.5',8.5,10.5),('pre_Circle',8.5,17.),
         ('weld_hold',8.5,9.5),('lift',9.5,14.5),('final_hold',14.5,17.),
         ('Circle',17.,25.),('Disturbance',26.,32.),('matched_8.5_32',8.5,32.)]


def nominal_static_contact(z,mask):
    from developsuit.runtime import local_fullband_plant as p
    c=p._load_calibration(ROOT/'configs/rbf_v3_grasp_calibration.json')
    G=np.hstack([point_twist_map(g[:3]-c['com']).T for g in c['grasps']])
    rd=Rotation.from_quat(z['desired_pose'][mask][:,[4,5,6,3]]).as_matrix()
    ra=Rotation.from_quat(z['object_pose'][mask][:,[4,5,6,3]]).as_matrix()
    gravity_body=np.einsum('nji,j->ni',rd,np.array([0.,0.,c['mass']*9.81]))
    net=np.c_[gravity_body,np.zeros_like(gravity_body)]
    nominal=(np.linalg.pinv(G,rcond=1e-12)@net.T).T.reshape(-1,2,6)
    force_world=np.einsum('nij,naj->nai',rd,nominal[:,:,:3])
    moment_world=np.einsum('nij,naj->nai',rd,nominal[:,:,3:])
    pnom=z['desired_pose'][mask,:3,None].transpose(0,2,1)+np.einsum('nij,aj->nai',rd,c['grasps'][:,:3])
    pactual=z['actual_eef_pose_fresh'][mask,:,:3]
    moment_world+=np.cross(pnom-pactual,force_world)
    force_body=np.einsum('nji,naj->nai',ra,force_world)
    moment_body=np.einsum('nji,naj->nai',ra,moment_world)
    return np.concatenate([force_body,moment_body],axis=2).reshape(-1,12)


def metrics(z,mask):
    e=z['object_error'][mask];f=z['F_I_phys'][mask].reshape(-1,12);contact=z['F_contact'][mask].reshape(-1,12)
    t=z['tau_applied'][mask];rate=z['applied_rate'][mask]
    w=np.tile([1,1,1,MOMENT_WEIGHT,MOMENT_WEIGHT,MOMENT_WEIGHT],2)
    target=nominal_static_contact(z,mask)
    expected_internal=np.einsum('nij,nj->ni',z['P_I'][mask],target)
    preload_error=f-expected_internal
    p=np.linalg.norm(e[:,:3],axis=1);r=np.linalg.norm(e[:,3:],axis=1)
    weighted_internal=np.linalg.norm(f*w,axis=1)
    result=dict(samples=len(e),duration_s=len(e)*DT,
        position_RMSE_mm=float(np.sqrt(np.mean(p*p))*1000),position_peak_mm=float(p.max()*1000),
        orientation_RMSE_deg=float(np.rad2deg(np.sqrt(np.mean(r*r)))),orientation_peak_deg=float(np.rad2deg(r.max())),
        tolerance_3mm_2deg_fraction=float(np.mean((p<=.003)&(r<=np.deg2rad(2)))),
        Internal_force_RMS_N=float(np.sqrt(np.mean(np.sum(f[:,[0,1,2,6,7,8]]**2,axis=1)))),
        Internal_moment_RMS_Nm=float(np.sqrt(np.mean(np.sum(f[:,[3,4,5,9,10,11]]**2,axis=1)))),
        Internal_force_peak_N=float(np.max(np.linalg.norm(f.reshape(-1,2,6)[:,:,:3],axis=2))),
        Internal_moment_peak_Nm=float(np.max(np.linalg.norm(f.reshape(-1,2,6)[:,:,3:],axis=2))),
        Internal_force_stacked_peak_N=float(np.max(np.linalg.norm(f[:,[0,1,2,6,7,8]],axis=1))),
        Internal_moment_stacked_peak_Nm=float(np.max(np.linalg.norm(f[:,[3,4,5,9,10,11]],axis=1))),
        Internal_weighted12D_RMS=float(np.sqrt(np.mean(weighted_internal**2))),
        Internal_weighted12D_peak=float(np.max(weighted_internal)),
        JI=float(.5*DT*np.sum((f*w)**2)),torque_RMS_Nm=float(np.sqrt(np.mean(t*t))),
        torque_peak_Nm=float(np.max(abs(t))),torque_rate_RMS_Nm_s=float(np.sqrt(np.mean(rate*rate))),
        torque_rate_peak_Nm_s=float(np.max(abs(rate))),
        static_contact_deviation_force_RMS_N=float(np.sqrt(np.mean(np.sum((contact-target)[:,[0,1,2,6,7,8]]**2,axis=1)))),
        static_contact_deviation_moment_RMS_Nm=float(np.sqrt(np.mean(np.sum((contact-target)[:,[3,4,5,9,10,11]]**2,axis=1)))),
        Physical_preload_deviation_force_RMS_N=float(np.sqrt(np.mean(np.sum(preload_error[:,[0,1,2,6,7,8]]**2,axis=1)))),
        Physical_preload_deviation_moment_RMS_Nm=float(np.sqrt(np.mean(np.sum(preload_error[:,[3,4,5,9,10,11]]**2,axis=1)))))
    # Task-derived nominal EEF targets, independent of either controller's
    # corrective state. Every comparison uses the same frozen grasp geometry.
    from developsuit.runtime import local_fullband_plant as plant
    calibration=plant._load_calibration(ROOT/'configs/rbf_v3_grasp_calibration.json')
    rd=Rotation.from_quat(z['desired_pose'][mask][:,[4,5,6,3]]).as_matrix()
    expected_p=z['desired_pose'][mask,:3,None].transpose(0,2,1)+np.einsum('nij,aj->nai',rd,calibration['grasps'][:,:3])
    grasp_r=Rotation.from_quat(calibration['grasps'][:,[4,5,6,3]]).as_matrix()
    expected_r=np.einsum('nij,ajk->naik',rd,grasp_r)
    actual=z['actual_eef_pose_fresh'][mask]
    actual_r=Rotation.from_quat(actual[:,:,[4,5,6,3]].reshape(-1,4)).as_matrix().reshape(-1,2,3,3)
    er=Rotation.from_matrix((expected_r@actual_r.transpose(0,1,3,2)).reshape(-1,3,3)).as_rotvec().reshape(-1,2,3)
    for arm in range(2):
        ep=np.linalg.norm(expected_p[:,arm]-actual[:,arm,:3],axis=1)
        ea=np.linalg.norm(er[:,arm],axis=1)
        result[f'EEF_{arm+1}_task_position_RMS_mm']=float(np.sqrt(np.mean(ep**2))*1000)
        result[f'EEF_{arm+1}_task_orientation_RMS_deg']=float(np.rad2deg(np.sqrt(np.mean(ea**2))))
        result[f'EEF_{arm+1}_task_position_peak_mm']=float(ep.max()*1000)
        result[f'EEF_{arm+1}_task_orientation_peak_deg']=float(np.rad2deg(ea.max()))
    for i,label in enumerate(['x_m','y_m','z_m','Rx_rad','Ry_rad','Rz_rad']):
        result[f'tracking_{label}_RMSE']=float(np.sqrt(np.mean(e[:,i]**2)))
        result[f'tracking_{label}_peak']=float(np.max(abs(e[:,i])))
    for i in range(12):
        result[f'Internal_{i+1}_RMS']=float(np.sqrt(np.mean(f[:,i]**2)))
        result[f'Internal_{i+1}_peak']=float(np.max(abs(f[:,i])))
        result[f'Contact_{i+1}_RMS']=float(np.sqrt(np.mean(contact[:,i]**2)))
        result[f'Contact_{i+1}_peak']=float(np.max(abs(contact[:,i])))
    if 'support_normal_N' in z:
        result.update(support_force_peak_N=float(np.max(z['support_normal_N'][mask])),
                      support_impulse_Ns=float(np.sum(z['support_normal_impulse_Ns'][mask])),
                      weld_active_fraction=float(np.mean(z['weld_active'][mask].all(axis=1))))
    if 'control_wall_s' in z:
        a=z['control_wall_s'][mask]*1000
        result.update(measurement_and_controller_ms_mean=float(np.mean(a)),
                      measurement_and_controller_ms_p95=float(np.quantile(a,.95)))
    if 'communication_age_s' in z:
        ages=z['communication_age_s'][mask];valid=ages[ages>=0]
        if len(valid):result.update(peer_age_ms_max=float(valid.max()*1000),peer_age_ms_mean=float(valid.mean()*1000))
    if 'liu_correction' in z:
        result.update(liu_correction_peak_rad_s=float(np.max(abs(z['liu_correction'][mask]))),
                      velocity_servo_error_RMS_rad_s=float(np.sqrt(np.mean(z['servo_velocity_error'][mask]**2))),
                      nominal_joint_error_RMS_rad=float(np.sqrt(np.mean(z['nominal_joint_error'][mask]**2))))
    if 'zeng_tank' in z:
        result.update(tank_min=float(np.min(z['zeng_tank'][mask])),tank_max=float(np.max(z['zeng_tank'][mask])),
            power_duality_error_max=float(np.max(abs(z['zeng_power_duality_error'][mask]))),
            hold_power_error_abs_integral=float(DT*np.sum(abs(z['zeng_tank_hold_power_error'][mask]))),
            actual_observer_RMS_m_rad=float(np.sqrt(np.mean(z['zeng_actual_observer_error'][mask]**2))),
            desired_observer_RMS_m_rad=float(np.sqrt(np.mean(z['zeng_desired_observer_error'][mask]**2))))
        for source in ('actual','desired'):
            observer_error=z[f'zeng_{source}_observer_error'][mask]
            result[f'{source}_observer_position_RMS_m']=float(np.sqrt(np.mean(np.sum(observer_error[:,:,:3]**2,axis=2))))
            result[f'{source}_observer_rotation_chart_RMS_rad']=float(np.sqrt(np.mean(np.sum(observer_error[:,:,3:]**2,axis=2))))
        result['zeng_impedance_position_correction_peak_m']=float(np.max(np.linalg.norm(z['zeng_impedance_delta'][mask,:,:3],axis=2)))
        result['zeng_impedance_rotation_chart_correction_peak_rad']=float(np.max(np.linalg.norm(z['zeng_impedance_delta'][mask,:,3:],axis=2)))
        # Only offline: map each feedback to its own EEF and object axes before
        # comparing with formal 12D Physical Internal. Definitions stay distinct.
        indices=np.flatnonzero(mask);as_contact=[];closures=[]
        for k in indices:
            R=Rotation.from_quat(z['object_pose'][k,[4,5,6,3]]).as_matrix()
            stack=[];closure=np.zeros(6)
            for arm in range(2):
                fi=z['zeng_internal_reference'][k,arm];ref=z['zeng_observer_states'][k,arm,0,:3]
                ee=z['eef_pose'][k,arm,:3]
                fe=move_wrench(fi,ref,ee)
                stack.extend(np.r_[R.T@fe[:3],R.T@fe[3:]])
                closure+=move_wrench(fi,ref,z['object_pose'][k,:3])
            as_contact.append(stack);closures.append(closure)
        diff=np.array(as_contact)-f
        result.update(zeng_feedback_vs_Physical_force_RMS_N=float(np.sqrt(np.mean(np.sum(diff[:,[0,1,2,6,7,8]]**2,axis=1)))),
            zeng_feedback_vs_Physical_moment_RMS_Nm=float(np.sqrt(np.mean(np.sum(diff[:,[3,4,5,9,10,11]]**2,axis=1)))),
            causal_internal_closure_force_peak_N=float(np.max(np.linalg.norm(np.array(closures)[:,:3],axis=1))),
            causal_internal_closure_moment_peak_Nm=float(np.max(np.linalg.norm(np.array(closures)[:,3:],axis=1))))
    return result


def main():
    rows=[];branches={};comms={}
    archive=dict(np.load(ARCHIVE/'closed_loop_timeseries.npz'))
    jobs=[('Ours-no-R1','archive',archive,None)]
    for folder in sorted((OUT/'closed_loop').iterdir()):
        if not (folder/'run_result.json').exists():continue
        run=json.loads((folder/'run_result.json').read_text());branches[folder.name]=run
        jobs.append((run['method'],folder.name,dict(np.load(folder/'closed_loop.npz')) if (folder/'closed_loop.npz').exists() else {},run))
        events=json.loads((folder/'communication_events.json').read_text())
        regular=[e for e in events if e['stamp']>=8.5-1e-9]
        intervals=[]
        for sender in (0,1):
            times=[e['stamp'] for e in events if e['sender']==sender]
            intervals.extend(np.diff(times).tolist())
        comms[folder.name]=dict(total_events_with_pregrasp=len(events),closed_loop_messages=len(regular),
            closed_loop_payload_bytes=sum(e['payload_bytes'] for e in regular),
            payload_sizes_bytes=sorted(set(e['payload_bytes'] for e in events)),
            minimum_per_sender_publish_interval_s=min(intervals) if intervals else None,
            max_frequency_budget_pass=not intervals or min(intervals)>=.01-1e-8,
            latency_s=.001,transport='in-process causal packet queue; excludes network headers',
            controller_mean_tick_wall_ms_including_logs=run['wall_s']/max(1,run['valid_postgrasp_samples'])*1000)
    for method,name,z,run in jobs:
        run_fields=dict(run_classification='frozen archive: completed' if run is None else
            run['failure']['classification'] if run['failure'] else 'VALID-CLOSED-LOOP / PERFORMANCE-LIMITED',
            run_completed_physical_time_s=36. if run is None else run['end_time_s'],
            run_reached_32s=True if run is None else run['reached_32_s'],
            run_recovery_time_s=None,run_recovery_status='N/A: no matched new post-32s observations',
            run_population_completion_rate=None,
            run_population_rate_status='N/A: deterministic single qualification case, no trial population')
        for label,start,end in WINDOWS:
            if name=='archive' and label=='available': end=36.
            elif label=='available':end=float(run['end_time_s'])
            elif name=='archive' and label=='matched_8.5_32':end=32.
            if not z:
                rows.append(dict(method=method,candidate=name,window=label,status='unavailable',**run_fields));continue
            mask=(z['time']>=start-1e-8)&(z['time']<end-1e-8)
            count=int(mask.sum())
            if count==0:
                rows.append(dict(method=method,candidate=name,window=label,status='unavailable',**run_fields));continue
            complete=label=='available' or count==int(round((end-start)/DT))
            status='terminated-fragment' if label=='available' and run and run['failure'] else 'complete' if complete else 'partial'
            if run:
                events=json.loads((OUT/'closed_loop'/name/'communication_events.json').read_text())
                events=[e for e in events if start-1e-8<=e['stamp']<z['time'][mask][-1]+DT-1e-8]
                network=dict(window_messages=len(events),window_payload_bytes=sum(e['payload_bytes'] for e in events),
                             communication_scope='causal logical packets, excludes network headers')
            else:
                network=dict(window_messages=None,window_payload_bytes=None,
                             communication_scope='N/A: archive has no packet telemetry')
            rows.append(dict(method=method,candidate=name,window=label,**run_fields,**network,
                status=status,window_start_s=start,
                observed_end_s=float(z['time'][mask][-1]+DT),requested_end_s=end,
                **metrics(z,mask)))
    columns=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/'COMPARISON_METRICS.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    write_json(OUT/'comparison_metrics.json',rows)
    write_json(OUT/'communication_audit.json',comms)
    # Recovery cannot be evaluated from a fresh 32s end without post-input data.
    write_json(OUT/'qualification_status.json',dict(
        phase_A='A-PHYSICAL-EXECUTION-PASS',
        liu_stage_B='LIU-ADAPTED-READY',
        liu_stage_C='VALID-CLOSED-LOOP / PERFORMANCE-LIMITED',liu_32s_schedule_completed=True,
        zeng_stage_B='ZENG-ADAPTED-READY: equation, information and actuator interfaces executable',
        zeng_stage_C='VALID-CLOSED-LOOP / SAFETY-TERMINATED',
        zeng_actuation_incompatible=False,
        zeng_feasibility_scope='local compatible task drive and finite dynamic execution verified; successful closed-loop tracking not established',
        formal36_run_this_round=False,next_formal36_ready=dict(liu=True,zeng=False),
        tuning=dict(liu_candidates_executed=1,zeng_candidates_executed=3),
        recovery_time_s=None,recovery_reason='new runs stop at 32s; no post-disturbance recovery interval',branches=branches))
    print('metric rows',len(rows),'columns',len(columns))


if __name__=='__main__':main()
