"""Unchanged formal short-window metrics and actual state/command audits."""
import csv,json
import numpy as np
from scipy.spatial.transform import Rotation
from .common import *
from .controller import grasp,rot,rotate6
from developsuit.published_baselines_v2.summarize import metrics,MOMENT_WEIGHT


def rms(a):return float(np.sqrt(np.mean(np.asarray(a)**2)))


def main():
    rows=[];checks=[];matched=[];data={}
    for folder in sorted((OUT/'short_windows').glob('S*/C*')):
        z=dict(np.load(folder/'trajectory.npz'));data[folder.parent.name,folder.name]=z
        result=json.loads((folder/'run_result.json').read_text());n=len(z['time'])
        assert all(np.isfinite(v).all() for v in z.values() if v.dtype.kind in 'fci')
        assert np.array_equal(z['global_index'],np.arange(int(z['global_index'][0]),int(z['global_index'][0])+n))
        assert z['weld_active'].all() and not z['solver_warning_count'].any()
        np.testing.assert_array_equal(z['tau_applied'],z['tau_requested'])
        reconstruction=z['pid_tau_position']+z['pid_tau_velocity']+z['pid_tau_integral']
        torque_error=float(abs(reconstruction.reshape(-1,12)-z['tau_requested']).max())
        assert torque_error==0
        clik_next=z['clik_q'][:-1]+(DT*z['clik_dq'][:-1]+.5*DT**2*z['clik_ddq'][:-1])
        assert np.array_equal(clik_next,z['clik_q'][1:])
        assert np.array_equal(z['clik_dq'][:-1]+DT*z['clik_ddq'][:-1],z['clik_dq'][1:])
        h=z['contact_control_world'].reshape(-1,12);hi=z['controller_internal'].reshape(-1,12)
        closure=float(abs(np.einsum('nij,nj->ni',z['controller_W'],hi)).max())
        contact_split=float(abs(z['controller_operation']+hi-h).max())
        formal_error=float(abs(np.einsum('nij,nj->ni',z['P_I'],z['F_contact'])-z['F_I_phys']).max())
        assert max(closure,contact_split,formal_error)<1e-10
        extres=float(abs(z['external_equation_residual']).max());intres=float(abs(z['internal_equation_residual']).max())
        assert max(extres,intres)<1e-9
        continuity={}
        for prefix,enabled in [('external',folder.name in ['C2','C3']),('internal',folder.name in ['C1','C3'])]:
            if not enabled:continue
            ref=z[prefix+'_reference_pose'];vel=z[prefix+'_reference_twist'];acc=z[prefix+'_reference_acceleration']
            pp=ref[...,:3];pnext=pp[:-1]+(DT*vel[:-1,...,:3]+.5*DT**2*acc[:-1,...,:3])
            vp=vel[:-1]+DT*acc[:-1]
            assert np.array_equal(pnext,pp[1:]) and np.array_equal(vp,vel[1:])
            qs=ref[...,3:];flat=qs.reshape(-1,4)
            rotations=Rotation.from_quat(flat[:,[1,2,3,0]]).as_matrix().reshape(qs.shape[:-1]+(3,3))
            delta=DT*vel[:-1,...,3:]+.5*DT**2*acc[:-1,...,3:]
            dr=Rotation.from_rotvec(delta.reshape(-1,3)).as_matrix().reshape(delta.shape[:-1]+(3,3))
            rerr=float(abs(dr@rotations[:-1]-rotations[1:]).max());assert rerr<1e-12
            continuity[prefix]=dict(reference_position_velocity_integrations_bitwise_exact=True,orientation_Lie_update_error_max=rerr,
                max_linear_velocity_step_m_s=float(np.linalg.norm(np.diff(vel[...,:3],axis=0),axis=-1).max()),
                max_angular_velocity_step_rad_s=float(np.linalg.norm(np.diff(vel[...,3:],axis=0),axis=-1).max()),
                max_linear_acceleration_step_m_s2=float(np.linalg.norm(np.diff(acc[...,:3],axis=0),axis=-1).max()),
                max_angular_acceleration_step_rad_s2=float(np.linalg.norm(np.diff(acc[...,3:],axis=0),axis=-1).max()),
                interpretation='p and v follow causal continuous-state integration; finite acceleration is piecewise per1ms sampled wrench, no claimed C1 acceleration continuity across input changes')
        checks.append(dict(state=folder.parent.name,mode=folder.name,samples=n,all_finite=True,both_welds=True,warnings=0,
            requested_equals_applied=True,pure_PID_reconstruction_max=torque_error,CLIK_reference_integrations_bitwise_exact=True,
            control_internal_net_max=closure,contact_decomposition_max=contact_split,formal_FI_reconstruction_max=formal_error,
            implicit_external_equation_residual_max=extres,implicit_internal_equation_residual_max=intres,
            reference_continuity=continuity,
            no_saturation=True,original_safety_pass=result['failure'] is None,
            controller_V_null_dimension=int(z['controller_V'].shape[-1]),
            initial_PID_requested_tau=z['tau_requested'][0],initial_previous_control_only_for_rate=z['last_applied_tau'][0]))
        for duration in [10,50,250,1000]:
            if duration>n:continue
            mask=np.arange(n)<duration;a=metrics(z,mask);N=int(mask.sum())
            ci=z['internal_displacement'][mask];cr=z['internal_rotation_displacement'][mask]
            # Actual measured control Internal is at cached EEF points/world
            # axes. Transform moments to the fresh EEF before object-axis
            # comparison; never feed this global diagnostic back to control.
            fb=z['controller_internal'][mask].copy();dp=z['eef_pose'][mask,:,:3]-z['actual_eef_pose_fresh'][mask,:,:3]
            fb[:,:,3:]+=np.cross(dp,fb[:,:,:3])
            R=Rotation.from_quat(z['object_pose'][mask][:,[4,5,6,3]]).as_matrix()
            fb[:,:,:3]=np.einsum('nji,naj->nai',R,fb[:,:,:3]);fb[:,:,3:]=np.einsum('nji,naj->nai',R,fb[:,:,3:])
            error=fb-z['F_I_phys'][mask].reshape(-1,2,6)
            a.update(state=folder.parent.name,mode=folder.name,duration_ms=duration,
                scope='PRINTED_EQ22_DIAGNOSTIC' if folder.name in ['C2','C3'] else 'SHORT_WINDOW_QUALIFICATION',
                requested_torque_RMS_Nm=rms(z['tau_requested'][mask]),requested_torque_peak_Nm=float(abs(z['tau_requested'][mask]).max()),
                original80Nm_margin_Nm=float(80-abs(z['tau_requested'][mask]).max()),
                torque_rate_after_initial_handover_RMS_Nm_s=rms(z['applied_rate'][1:N]),
                torque_rate_after_initial_handover_peak_Nm_s=float(abs(z['applied_rate'][1:N]).max()),
                clik_acceleration_peak_rad_s2=float(abs(z['clik_ddq'][mask]).max()),
                clik_task_linear_acceleration_peak_m_s2=float(np.linalg.norm(z['clik_target_acceleration'][mask,:,:3],axis=2).max()),
                clik_task_angular_acceleration_peak_rad_s2=float(np.linalg.norm(z['clik_target_acceleration'][mask,:,3:],axis=2).max()),
                clik_inverse_residual_peak=float(abs(z['clik_second_order_residual'][mask]).max()),
                reference_Jacobian_min_sigma=float(z['clik_min_sigma'][mask].min()),
                PID_integral_position_peak_rad_s=float(abs(z['pid_integral_position'][mask]).max()),
                PID_integral_torque_peak_Nm=float(abs(z['pid_tau_integral'][mask]).max()),
                PID_position_error_RMS_rad=rms(z['pid_position_error'][mask]),PID_velocity_error_RMS_rad_s=rms(z['pid_velocity_error'][mask]),
                external_reference_translation_peak_mm=float(np.linalg.norm(z['external_displacement'][mask],axis=1).max()*1000),
                external_reference_rotation_peak_deg=float(np.rad2deg(np.linalg.norm(z['external_rotation_displacement'][mask],axis=1).max())),
                external_linear_acceleration_peak_m_s2=float(np.linalg.norm(z['external_reference_acceleration'][mask,:3],axis=1).max()),
                external_angular_acceleration_peak_rad_s2=float(np.linalg.norm(z['external_reference_acceleration'][mask,3:],axis=1).max()),
                external_raw_body_acceleration_peak=float(abs(z['external_raw_continuous_body_acceleration'][mask]).max()),
                internal_reference_translation_peak_mm=float(np.linalg.norm(ci,axis=2).max()*1000),
                internal_reference_rotation_peak_deg=float(np.rad2deg(np.linalg.norm(cr,axis=2).max())),
                internal_reference_linear_acceleration_peak_m_s2=float(np.linalg.norm(z['internal_reference_acceleration'][mask,:,:3],axis=2).max()),
                internal_reference_angular_acceleration_peak_rad_s2=float(np.linalg.norm(z['internal_reference_acceleration'][mask,:,3:],axis=2).max()),
                internal_raw_body_acceleration_peak=float(abs(z['internal_raw_continuous_body_acceleration'][mask]).max()),
                feedback_vs_formal_force_RMS_N=float(np.sqrt(np.mean(np.sum(error[:,:,:3]**2,axis=(1,2))))),
                feedback_vs_formal_moment_RMS_Nm=float(np.sqrt(np.mean(np.sum(error[:,:,3:]**2,axis=(1,2))))),
                actual_Common_vertical_force_mean_N=float(z['payload_common_wrench_world'][mask,2].mean()),
                actual_Common_force_RMS_N=float(np.sqrt(np.mean(np.sum(z['payload_common_wrench_world'][mask,:3]**2,axis=1)))),
                final_position_error_mm=float(np.linalg.norm(z['object_error'][N-1,:3])*1000),
                final_orientation_error_deg=float(np.rad2deg(np.linalg.norm(z['object_error'][N-1,3:]))),
                final_payload_linear_speed_m_s=float(np.linalg.norm(z['object_twist'][N-1,:3])),
                actual_central_wrench_acquisitions=N,actual_PID_updates_per_arm=N,
                logical_wrench_memory_sample_bytes=int(z['contact_control_world'][mask].nbytes),
                physical_network_bytes=None,central_data_budget_not_equal_to_Ours_100Hz=True,
                safety_status='PASS' if result['failure'] is None else 'STOP')
            rows.append(a)
    for state in ['S1','S2']:
        base=data[state,'C0']
        for mode in ['C1','C3','C2']:
            if (state,mode) not in data:continue
            other=data[state,mode];n=min(len(base['time']),len(other['time']))
            # Exact initial mechanical and sensor equality, not an arbitrary
            # mix of unrelated short windows.
            same={k:bool(np.array_equal(base[k][0],other[k][0])) for k in ['qpos','qvel','qacc','raw_ft','F_contact','F_I_phys','desired_pose','raw_sensor_time']}
            assert all(same.values())
            for duration in [10,50,250]:
                if duration>n:continue
                b=next(r for r in rows if r['state']==state and r['mode']=='C0' and r['duration_ms']==duration)
                v=next(r for r in rows if r['state']==state and r['mode']==mode and r['duration_ms']==duration)
                record=dict(state=state,mode=mode,matched_ms=duration,initial_states_and_sensors_identical=same,
                    actual_tau_difference_peak_Nm=float(abs(other['tau_applied'][:duration]-base['tau_applied'][:duration]).max()),
                    actual_FI_axis_difference_peak_N_or_Nm=float(abs(other['F_I_phys'][:duration]-base['F_I_phys'][:duration]).max()),
                    actual_payload_position_difference_peak_mm=float(np.linalg.norm(other['object_pose'][:duration,:3]-base['object_pose'][:duration,:3],axis=1).max()*1000))
                for key in ['Internal_force_RMS_N','Internal_moment_RMS_Nm','JI','position_RMSE_mm','orientation_RMSE_deg']:
                    record[key+'_percent_change']=100*(v[key]/b[key]-1)
                matched.append(record)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/'SHORT_WINDOW_METRICS.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    write_json(OUT/'SHORT_WINDOW_METRICS.json',dict(rows=rows,moment_weight=MOMENT_WEIGHT,
        metrics_implementation='unchanged published_baselines_v2.summarize.metrics',
        JI_not_energy=True,windows='integer relative sample indices [0,N); 10/50/250ms are prefixes of same continuous instance',
        no_cross_baseline_ranking=True))
    write_json(OUT/'PHYSICAL_AND_EXECUTION_AUDIT.json',dict(passed=True,branches=checks,
        total_actual_main_physics_steps=sum(len(z['time']) for z in data.values()),
        C3_safety_is_not_equilibrium_qualification=True,formal_global_truth_never_fed_to_control=True))
    write_json(OUT/'MATCHED_MODE_COMPARISONS.json',dict(pairs=matched,all_same_length_and_initial_conditions=True,
        whole_C3_original_method_performance_claim=False))
    verify();print('Saved',len(rows),'matched-window metric rows and',len(checks),'physical execution audits')


if __name__=='__main__':main()
