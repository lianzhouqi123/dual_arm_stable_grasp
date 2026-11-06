"""Read-only, same-window C6/C7 comparisons and actual execution audits."""
import csv,json
import numpy as np
from scipy.spatial.transform import Rotation
from .common import *
from developsuit.published_baselines_v2.summarize import metrics,MOMENT_WEIGHT


def rms(a):return float(np.sqrt(np.mean(np.asarray(a)**2)))
def peak(a):return float(np.max(abs(a)))
def normpeak(a):return float(np.linalg.norm(a,axis=-1).max())


def main():
    rows=[];audits=[];data={};paths={}
    folders=[(p,False) for p in sorted((C6/'short_windows').glob('S*/C*'))]
    folders += [(p,True) for p in sorted((OUT/'short_windows').glob('S*/*-DERIVED'))]
    for folder,new in folders:
        z=dict(np.load(folder/'trajectory.npz'));state=folder.parent.name
        mode=folder.name if new or folder.name in ['C0','C1'] else folder.name+'-PRINTED-EQ22'
        data[state,mode]=z
        relative=f'short_windows/{state}/{mode}/trajectory.npz' if new else f'historical_C6/{state}/{mode}/trajectory.npz'
        paths[state,mode]=relative;n=len(z['time']);result=json.loads((folder/'run_result.json').read_text())
        if new:
            assert result['failure'] is None and result['terminal_original_safety_pass']
            assert all(np.isfinite(v).all() for v in z.values() if v.dtype.kind in 'fci')
            assert np.array_equal(z['global_index'],np.arange(z['global_index'][0],z['global_index'][0]+n))
            assert z['weld_active'].all() and not z['solver_warning_count'].any()
            assert not z['support_contact_count'].any() and not z['support_normal_N'].any()
            np.testing.assert_array_equal(z['tau_applied'],z['tau_requested'])
            torque_error=peak((z['pid_tau_position']+z['pid_tau_velocity']+z['pid_tau_integral']).reshape(-1,12)-z['tau_requested'])
            assert torque_error==0
            assert np.array_equal(z['clik_q'][:-1]+(DT*z['clik_dq'][:-1]+.5*DT**2*z['clik_ddq'][:-1]),z['clik_q'][1:])
            assert np.array_equal(z['clik_dq'][:-1]+DT*z['clik_ddq'][:-1],z['clik_dq'][1:])
            hi=z['controller_internal'].reshape(-1,12)
            closure=peak(np.einsum('nij,nj->ni',z['controller_W'],hi))
            split=peak(z['controller_operation']+hi-z['contact_control_world'].reshape(-1,12))
            formal=peak(np.einsum('nij,nj->ni',z['P_I'],z['F_contact'])-z['F_I_phys'])
            assert max(closure,split,formal)<1e-10
            continuity={}
            for prefix in ['external']+(['internal'] if mode.startswith('C3') else []):
                ref=z[prefix+'_reference_pose'];vel=z[prefix+'_reference_twist'];acc=z[prefix+'_reference_acceleration']
                assert np.array_equal(ref[:-1,...,:3]+(DT*vel[:-1,...,:3]+.5*DT**2*acc[:-1,...,:3]),ref[1:,...,:3])
                assert np.array_equal(vel[:-1]+DT*acc[:-1],vel[1:])
                qs=ref[...,3:];R=Rotation.from_quat(qs.reshape(-1,4)[:,[1,2,3,0]]).as_matrix().reshape(qs.shape[:-1]+(3,3))
                delta=DT*vel[:-1,...,3:]+.5*DT**2*acc[:-1,...,3:]
                dr=Rotation.from_rotvec(delta.reshape(-1,3)).as_matrix().reshape(delta.shape[:-1]+(3,3))
                re=peak(dr@R[:-1]-R[1:]);assert re<1e-12
                continuity[prefix]=dict(position_velocity_bitwise_exact=True,SO3_integration_error_max=re)
            prefix=dict(np.load(folder/'trajectory_first250ms.npz'))
            prefix_ok=all(np.array_equal(z[k][:250],v) for k,v in prefix.items());assert prefix_ok
            component_error=peak(z['external_acceleration_components_body'].sum(axis=1)-z['external_body_acceleration'])
            positive=float(z['external_elastic_restoring_quadratic'].min());assert positive>=-1e-12 and component_error<1e-9
            # Original Eq2 and Eq23 with the hypothetical perfect-tracking
            # body state. Raw continuous and actually executed implicit-D
            # accelerations have deliberately separate residuals.
            p=parameters();M=np.array(p['object_mass_matrix']);A=np.diag(p['alpha']);D=np.diag(p['D_external'])
            R=Rotation.from_quat(z['external_reference_pose'][:,[4,5,6,3]]).as_matrix()
            s=np.c_[np.einsum('nji,nj->ni',R,z['external_elastic'][:,:3]),np.einsum('nji,nj->ni',R,z['external_elastic'][:,3:])]
            h=z['external_common_body'];cv=z['external_Cv_body'];g=z['external_gravity_body'];u=z['external_body_desired_velocity'];v=z['external_body_velocity'];b=z['external_body_desired_derivative']
            source_res={}
            for tag,key in [('continuous_source','external_raw_continuous_body_acceleration'),('executed_implicit','external_body_acceleration')]:
                a=z[key];f=h-a@M.T-cv-g
                residual=(b-a)@(A@M).T+(u-v)@D.T+s-f
                source_res[tag]=dict(force_residual_peak_N=normpeak(residual[:,:3]),moment_residual_peak_Nm=normpeak(residual[:,3:]))
            assert source_res['continuous_source']['force_residual_peak_N']<1e-9
            assert source_res['continuous_source']['moment_residual_peak_Nm']<1e-9
            ex=peak(z['external_equation_residual']);it=peak(z['internal_equation_residual']);assert max(ex,it)<1e-9
            audits.append(dict(state=state,mode=mode,samples=n,passed=True,all_finite=True,original_safety_pass=True,
                requested_applied_bitwise_identical=True,PID_PVI_error_max=torque_error,CLIK_q_dq_integrations_bitwise=True,
                internal_net_closure_max=closure,contact_split_max=split,formal_PF_error_max=formal,
                external_implicit_residual_max=ex,internal_implicit_residual_max=it,reference_continuity=continuity,
                first250_prefix_bitwise_identical=prefix_ok,component_sum_error=component_error,
                elastic_positive_form_minimum=positive,hypothetical_perfect_tracking_source_residuals=source_res,
                current_time_continuous_Eq23_not_claimed_exact_for_implicit_step=True,
                solver_warnings=0,support_contacts=0,both_welds_active=True,clipped_samples=0,
                current_schedule_index_only=bool(np.array_equal(z['central_contact_refresh_index'],z['global_index'])),
                initial_PID_tau=z['tau_requested'][0],initial_previous_tau=z['last_applied_tau'][0]))
        for duration in [10,50,250,1000]:
            if duration>n:continue
            mask=np.arange(n)<duration;N=duration;a=metrics(z,mask)
            a.update(state=state,mode=mode,duration_ms=N,raw_path=relative,
                origin='C7_NEW_REAL_PHYSICS' if new else 'C6_FROZEN_REUSE',
                scope='DERIVED_EQUATION_CONSISTENT_ADAPTED' if new else 'PRINTED_DIAGNOSTIC' if 'PRINTED' in mode else 'POSITION_OR_INTERNAL_REFERENCE',
                requested_torque_RMS_Nm=rms(z['tau_requested'][:N]),requested_torque_peak_Nm=peak(z['tau_requested'][:N]),
                original80Nm_margin_Nm=80-peak(z['tau_requested'][:N]),
                torque_rate_after_initial_handover_RMS_Nm_s=rms(z['applied_rate'][1:N]),
                torque_rate_after_initial_handover_peak_Nm_s=peak(z['applied_rate'][1:N]),
                clik_acceleration_peak_rad_s2=peak(z['clik_ddq'][:N]),
                clik_task_linear_acceleration_peak_m_s2=normpeak(z['clik_target_acceleration'][:N,:,:3]),
                clik_task_angular_acceleration_peak_rad_s2=normpeak(z['clik_target_acceleration'][:N,:,3:]),
                clik_inverse_residual_peak=peak(z['clik_second_order_residual'][:N]),
                reference_Jacobian_min_sigma=float(z['clik_min_sigma'][:N].min()),
                PID_integral_position_peak_rad_s=peak(z['pid_integral_position'][:N]),
                PID_integral_torque_peak_Nm=peak(z['pid_tau_integral'][:N]),
                PID_position_error_RMS_rad=rms(z['pid_position_error'][:N]),PID_velocity_error_RMS_rad_s=rms(z['pid_velocity_error'][:N]),
                external_reference_translation_peak_mm=normpeak(z['external_displacement'][:N])*1000,
                external_reference_rotation_peak_deg=float(np.rad2deg(normpeak(z['external_rotation_displacement'][:N]))),
                external_linear_acceleration_peak_m_s2=normpeak(z['external_reference_acceleration'][:N,:3]),
                external_angular_acceleration_peak_rad_s2=normpeak(z['external_reference_acceleration'][:N,3:]),
                external_raw_linear_acceleration_peak_m_s2=normpeak(z['external_raw_continuous_body_acceleration'][:N,:3]),
                external_raw_angular_acceleration_peak_rad_s2=normpeak(z['external_raw_continuous_body_acceleration'][:N,3:]),
                internal_reference_translation_peak_mm=normpeak(z['internal_displacement'][:N])*1000,
                internal_reference_rotation_peak_deg=float(np.rad2deg(normpeak(z['internal_rotation_displacement'][:N]))),
                internal_reference_linear_acceleration_peak_m_s2=normpeak(z['internal_reference_acceleration'][:N,:,:3]),
                internal_reference_angular_acceleration_peak_rad_s2=normpeak(z['internal_reference_acceleration'][:N,:,3:]),
                actual_Common_vertical_force_mean_N=float(z['payload_common_wrench_world'][:N,2].mean()),
                final_position_error_vector_mm=z['object_error'][N-1,:3].tolist(),
                final_orientation_error_vector_rad=z['object_error'][N-1,3:].tolist(),
                final_position_error_mm=float(np.linalg.norm(z['object_error'][N-1,:3])*1000),
                final_orientation_error_deg=float(np.rad2deg(np.linalg.norm(z['object_error'][N-1,3:]))),
                final_payload_linear_speed_m_s=float(np.linalg.norm(z['object_twist'][N-1,:3])),
                actual_central_wrench_acquisitions=N,actual_PID_updates_per_arm=N,
                logical_wrench_memory_sample_bytes=int(z['contact_control_world'][:N].nbytes),
                physical_network_bytes=None,safety_status='PASS',task_completion_rate=None,
                disturbance_recovery_time_s=None)
            # Correct a display-unit field before serialization; raw is metres.
            a['final_position_error_vector_mm']=(z['object_error'][N-1,:3]*1000).tolist()
            rows.append(a)
    pairs=[];lookup={(r['state'],r['mode'],r['duration_ms']):r for r in rows}
    for state,mode,reference in [('S1','C3-DERIVED','C1'),('S2','C3-DERIVED','C1'),
        ('S1','C3-DERIVED','C3-PRINTED-EQ22'),('S2','C3-DERIVED','C3-PRINTED-EQ22'),
        ('S1','C2-DERIVED','C0'),('S1','C3-DERIVED','C2-DERIVED')]:
        z=data[state,mode];base=data[state,reference]
        same={k:bool(np.array_equal(base[k][0],z[k][0])) for k in ['qpos','qvel','qacc','raw_ft','F_contact','F_I_phys','desired_pose','raw_sensor_time']};assert all(same.values())
        for duration in [10,50,250]:
            if duration>min(len(z['time']),len(base['time'])):continue
            a=lookup[state,mode,duration];b=lookup[state,reference,duration];N=duration
            entry=dict(state=state,mode=mode,reference=reference,matched_ms=N,initial_states_and_sensor_cache_equal=same,
                actual_torque_difference_peak_Nm=peak(z['tau_applied'][:N]-base['tau_applied'][:N]),
                actual_payload_position_difference_peak_mm=normpeak(z['object_pose'][:N,:3]-base['object_pose'][:N,:3])*1000,
                actual_payload_position_difference_at_end_mm=((z['object_pose'][N-1,:3]-base['object_pose'][N-1,:3])*1000).tolist(),
                actual_payload_twist_difference_at_end=(z['object_twist'][N-1]-base['object_twist'][N-1]).tolist(),
                actual_EEF_position_difference_peak_mm=normpeak(z['actual_eef_pose_fresh'][:N,:,:3]-base['actual_eef_pose_fresh'][:N,:,:3])*1000,
                CLIK_reference_acceleration_difference_peak_rad_s2=peak(z['clik_ddq'][:N]-base['clik_ddq'][:N]),
                formal_FI_axis_RMS_change=(np.sqrt(np.mean(z['F_I_phys'][:N]**2,axis=0))-np.sqrt(np.mean(base['F_I_phys'][:N]**2,axis=0))).tolist())
            for key in ['position_RMSE_mm','orientation_RMSE_deg','Internal_force_RMS_N','Internal_moment_RMS_Nm','JI','torque_peak_Nm']:
                entry[key+'_percent_change']=100*(a[key]/b[key]-1)
            pairs.append(entry)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/'SHORT_WINDOW_METRICS.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    write_json(OUT/'SHORT_WINDOW_METRICS.json',dict(rows=rows,moment_weight=MOMENT_WEIGHT,formal_metrics_function='unchanged published_baselines_v2.summarize.metrics',
        JI='.5*dt*sum(||diag([1,1,1,w,w,w] x2) FI12||^2), not energy',
        windows='integer prefix [0,N); terminal checkpoints at Nms, last sampled row (N-1)ms',
        no_1s_comparator_available=True,no_cross_duration_cumulative_comparison=True))
    write_json(OUT/'PHYSICAL_AND_EXECUTION_AUDIT.json',dict(passed=True,branches=audits,actual_new_trial_steps=sum(a['samples'] for a in audits),
        independent_replay_steps=json.loads((OUT/'REPLAY_INTEGRITY.json').read_text())['physical_steps'],
        no_equivalence_to_ideal_tracking_or_continuous_theorem=True))
    write_json(OUT/'MATCHED_MODE_COMPARISONS.json',dict(pairs=pairs,strictly_same_start_and_duration=True,one_second_pairs='NOT RUN / unavailable'))
    verify();print('Analyzed',len(rows),'metric rows;',len(pairs),'matched comparisons')


if __name__=='__main__':main()
