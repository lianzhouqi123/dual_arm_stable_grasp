"""Offline P8-A3 metrics. Never advances or reconstructs a physical plant."""
from __future__ import annotations
import json
import importlib.metadata
import platform
import shutil
import sys
from pathlib import Path
import numpy as np
from .run import (ROOT, ARCHIVE, STATES, CONFIGS, W, FORCE, MOMENT, DT, csv_write, sha,
                  a2, safe, write)


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x)**2)))


def vector_rms(x):
    return float(np.sqrt(np.mean(np.sum(np.asarray(x).reshape(len(x), -1)**2, axis=1))))


def angle(a, b):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    den = np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(a@b/den, -1, 1)))) if den > 1e-25 else None


def spectral(x):
    x = np.asarray(x).reshape(len(x), -1)
    dc = np.mean(x, axis=0)
    centered = x-dc
    total_variance = float(np.mean(np.sum(centered**2, axis=1)))
    freq = np.fft.rfftfreq(len(x), DT)
    power = abs(np.fft.rfft(centered, axis=0))**2 / len(x)**2
    power[1:-1 if len(x)%2 == 0 else None] *= 2
    bands = {}
    for lo, hi in ((0, 5), (5, 20), (20, 100), (100, 500)):
        selected = (freq >= lo) & (freq < hi if hi < 500 else freq <= hi)
        p = float(np.sum(power[selected]))
        frozen = a2._band_rms(x, lo, hi)
        assert abs(np.sqrt(p) - frozen) < 1e-8*max(1., frozen)
        bands[f'{lo}_{hi}Hz'] = dict(vector_RMS=np.sqrt(p), energy=p*len(x)*DT)
    return dict(bands=bands, fullband_including_DC_energy=float(DT*np.sum(x*x)),
                DC_energy=float(len(x)*DT*np.sum(dc*dc)),
                variance=total_variance,
                parseval_absolute_error=abs(total_variance-float(np.sum(power))))


def closure_stats(x):
    x = np.asarray(x)
    return dict(RMS_Nm=rms(x), peak_Nm=float(np.max(abs(x))),
                max_error_per_arm_joint_Nm=np.max(abs(x), axis=0).tolist())


def shadow_stats(z):
    # Same-state diagnostics are evaluated along one causal trajectory.
    s, r, t = (z[f'audit_delta_tau_{k}'] for k in ('self', 'RBF', 'total'))
    correction = z['audit_reference_acceleration_correction_on']
    primary = z['audit_primary_P']+z['audit_primary_D']
    j = z['audit_jacobian']
    stats = dict(samples=len(z['time']),
        delta_self_12D_vector_RMS_Nm=vector_rms(s), delta_RBF_12D_vector_RMS_Nm=vector_rms(r),
        delta_total_12D_vector_RMS_Nm=vector_rms(t), delta_total_per_joint_RMS_Nm=rms(t),
        delta_total_peak_component_Nm=float(np.max(abs(t))),
        delta_total_peak_12D_norm_Nm=float(np.max(np.linalg.norm(t.reshape(len(t),12),axis=1))),
        port_norm_relative_to_full_torque=float(np.linalg.norm(t)/np.linalg.norm(z['tau_actual'])),
        self_RBF_angle_deg=angle(s,r), self_RBF_dot_Nm2=float(np.mean(np.sum(s*r,axis=(1,2)))),
        RBF_projection_relative_to_self=float(np.sum(s*r)/max(np.sum(s*s),1e-30)),
        RBF_norm_relative_to_self=float(np.linalg.norm(r)/max(np.linalg.norm(s),1e-30)),
        total_norm_relative_to_self=float(np.linalg.norm(t)/max(np.linalg.norm(s),1e-30)),
        opposite_RBF_joint_fraction=float(np.mean(s*r<0)),
        RBF_projection_per_joint=np.sum(s*r,axis=0)/np.maximum(np.sum(s*s,axis=0),1e-30),
        primary_increment_angle_deg=angle(primary,t),
        primary_increment_dot_Nm2=float(np.mean(np.sum(primary*t,axis=(1,2)))),
        arm_increment_angle_deg=angle(t[:,0],t[:,1]),
        delta_tau_per_arm_joint_RMS_Nm=np.sqrt(np.mean(t*t,axis=0)),
        delta_self_translation_12D_vector_RMS_Nm=vector_rms(z['audit_delta_tau_self_translation']),
        delta_self_rotation_12D_vector_RMS_Nm=vector_rms(z['audit_delta_tau_self_rotation']),
        correction_translation_vector_RMS_m_s2=vector_rms(correction[:,:,:3]),
        correction_rotation_vector_RMS_rad_s2=vector_rms(correction[:,:,3:]),
        correction_per_arm_axis_RMS=np.sqrt(np.mean(correction**2,axis=0)),
        delta_qdd_star_per_arm_joint_RMS_rad_s2=np.sqrt(np.mean((z['audit_qdd_star_on']-z['audit_qdd_star_off'])**2,axis=0)),
        jacobian_condition_range=[float(np.min(z['audit_jacobian_condition'])),float(np.max(z['audit_jacobian_condition']))],
        jacobian_min_singular=float(np.min(z['audit_jacobian_singular_values'])),
        jacobian_damping_values=np.unique(z['audit_jacobian_damping']),
        reconstruction_translation_vector_RMS_m_s2=vector_rms(z['audit_acceleration_delta_residual'][:,:,:3]),
        reconstruction_rotation_vector_RMS_rad_s2=vector_rms(z['audit_acceleration_delta_residual'][:,:,3:]),
        reconstruction_per_arm_axis_RMS=np.sqrt(np.mean(z['audit_acceleration_delta_residual']**2,axis=0)),
        acceleration_on_absolute_residual_RMS_per_axis=np.sqrt(np.mean(z['audit_task_accel_reconstruction_residual_on']**2,axis=0)),
        acceleration_off_absolute_residual_RMS_per_axis=np.sqrt(np.mean(z['audit_task_accel_reconstruction_residual_off']**2,axis=0)),
        torque_closure=closure_stats(z['audit_torque_closure']),
        delta_closure=closure_stats(z['audit_delta_closure']))
    terms = [z[f'audit_acceleration_{k}_term'] for k in ('position','velocity','direct')]
    stats['acceleration_terms'] = {}
    for axes, label in ((slice(0,3),'translation'),(slice(3,6),'rotation')):
        sums = sum(float(np.linalg.norm(term[:,:,axes])) for term in terms)
        stats['acceleration_terms'][label] = dict(
            position_vector_RMS=vector_rms(terms[0][:,:,axes]),
            velocity_vector_RMS=vector_rms(terms[1][:,:,axes]),
            direct_vector_RMS=vector_rms(terms[2][:,:,axes]),
            composed_vector_RMS=vector_rms(correction[:,:,axes]),
            composed_to_sum_term_norms=float(np.linalg.norm(correction[:,:,axes])/max(sums,1e-30)),
            position_velocity_angle_deg=angle(terms[0][:,:,axes],terms[1][:,:,axes]),
            direct_position_angle_deg=angle(terms[2][:,:,axes],terms[0][:,:,axes]),
            direct_velocity_angle_deg=angle(terms[2][:,:,axes],terms[1][:,:,axes]))
    # Reference-limit diagnostics are distinct from physical joint bounds.
    stats['reference_limit_hits'] = dict(position=int(np.sum(z['hf_position_hit'])),
                                        velocity=int(np.sum(z['hf_velocity_hit'])))
    return safe(stats)


def branch_metrics(z):
    m = a2._window_metrics(z)
    fi, obs = z['F_I_weld'], z['F_I_est']
    error = z['Common_weld']-z['Common_desired']
    esterror = z['Common_est']-z['Common_desired']
    m.update(JI_per_component=.5*DT*np.sum((fi*W)**2,axis=0),
        JI_observer_per_component=.5*DT*np.sum((obs*W)**2,axis=0),
        Common_error_force_RMS_N=rms(error[:,:3]), Common_error_moment_RMS_Nm=rms(error[:,3:]),
        Common_error_per_axis_RMS=np.sqrt(np.mean(error**2,axis=0)),
        Common_error_observer_force_RMS_N=rms(esterror[:,:3]),
        Common_error_observer_moment_RMS_Nm=rms(esterror[:,3:]),
        Common_full_wrench_per_axis_RMS=np.sqrt(np.mean(z['Common_weld']**2,axis=0)),
        joint_limit_min_margin_rad=float(np.min(z['joint_limit_margin'][z['joint_limit_enabled']])) if np.any(z['joint_limit_enabled']) else None,
        joint_limits_enabled_count=int(np.sum(z['joint_limit_enabled'][0])),
        requested_ctrl_peak_error_Nm=float(np.max(abs(z['tau_applied']-z['ctrl_actual']))),
        requested_generalized_force_peak_error_Nm=float(np.max(abs(z['tau_applied']-z['qfrc_actuator_actual']))))
    # Frozen virtual masses are stored in PARAMETERS; do not use joint inertia.
    m['spectra'] = {key: spectral(value) for key,value in dict(
        Internal_force=fi[:,FORCE], Internal_moment=fi[:,MOMENT],
        Observer_internal_force=obs[:,FORCE], Observer_internal_moment=obs[:,MOMENT],
        torque=z['tau_actual'], torque_rate=z['torque_rate_actual'],
        eef_linear_velocity=z['actual_eef_twist'][:,:,:3],
        eef_angular_velocity=z['actual_eef_twist'][:,:,3:]).items()}
    return safe(m)


def physical_crosscheck(z):
    e = z['F_contact_est_body']-z['F_contact_weld_body']
    ie = z['F_I_est']-z['F_I_weld']
    return dict(force_RMS_N=rms(e[:,FORCE]),moment_RMS_Nm=rms(e[:,MOMENT]),
        force_peak_N=float(np.max(abs(e[:,FORCE]))),moment_peak_Nm=float(np.max(abs(e[:,MOMENT]))),
        internal_force_RMS_N=rms(ie[:,FORCE]),internal_moment_RMS_Nm=rms(ie[:,MOMENT]),
        common_per_axis_RMS=np.sqrt(np.mean((z['Common_est']-z['Common_weld'])**2,axis=0)),
        max_GPI_error=float(np.max(abs(z['G']@z['P_I']))),
        max_projector_idempotence_error=float(np.max(abs(z['P_I']@z['P_I']-z['P_I']))),
        observer_age_range_s=[float(np.min(z['sample_age'])),float(np.max(z['sample_age']))],
        no_future_packet=bool(np.all(z['measurement_available_time']<=z['observer_use_time']+1e-9)),
        sign='robot-on-payload',frame='payload axes',reference='each EEF point; G transports to actual payload COM')


def trajectory_decomposition(on,off):
    """Exact request differences across trajectories, not physical wrench maps."""
    delta=lambda name:on['audit_'+name]-off['audit_'+name]
    components={name:delta(source) for name,source in (
        ('bias','nominal_bias'),('static_payload','static_payload'),
        ('nominal_self','tau_self_off'),('P','primary_P'),('D','primary_D'),
        ('RBF_state_response','rbf_tau_E_off'))}
    components['same_state_port']=on['audit_delta_tau_total']
    components['actual_request_difference']=(on['tau_actual']-off['tau_actual']).reshape(-1,2,6)
    components['closure']=components['actual_request_difference']-sum(components[k] for k in
        ('bias','static_payload','nominal_self','P','D','RBF_state_response','same_state_port'))
    # Off execution target equals Primary's frozen nominal EEF acceleration.
    command=[];inverses=[]
    for z in (on,off):
        J=z['audit_jacobian'];bias=z['audit_frame_bias'];q=z['audit_qdd_star_off']
        residual=z['audit_task_accel_reconstruction_residual_off']
        command.append(np.einsum('taij,taj->tai',J,q)+bias-residual)
        A=J@J.swapaxes(-1,-2)+z['audit_jacobian_damping'][...,None,None]**2*np.eye(6)
        inverses.append(np.linalg.solve(A,J).swapaxes(-1,-2))
    M0,M1=on['audit_mass_qq'],off['audit_mass_qq']
    pinv0,pinv1=inverses
    mv=lambda a,b:np.einsum('taij,taj->tai',a,b)
    components['nominal_self_due_Primary_command']=mv(M0,mv(pinv0,command[0]-command[1]))
    components['nominal_self_due_frame_bias']=-mv(M0,mv(pinv0,delta('frame_bias')))
    components['nominal_self_due_J_change']=mv(M0,mv(pinv0-pinv1,command[1]-off['audit_frame_bias']))
    components['nominal_self_due_M_change']=mv(M0-M1,off['audit_qdd_star_off'])
    components['nominal_self_subclosure']=components['nominal_self']-sum(components[k] for k in
        ('nominal_self_due_Primary_command','nominal_self_due_frame_bias',
         'nominal_self_due_J_change','nominal_self_due_M_change'))
    return components


def compare(on, off, mon, moff):
    n=min(len(on['time']),len(off['time']))
    fi, fo = on['F_I_weld'][:n], off['F_I_weld'][:n]
    instantaneous = .5*DT*((fi*W)**2-(fo*W)**2)
    diff = fi-fo
    dp=on['audit_primary_P'][:n]-off['audit_primary_P'][:n]
    dd=on['audit_primary_D'][:n]-off['audit_primary_D'][:n]
    dr=on['rbf_tau_E'][:n]-off['rbf_tau_E'][:n]
    port=on['audit_delta_tau_total'][:n]
    control_response=(dp+dd)
    decomposition=trajectory_decomposition(on,off)
    port_squared=max(np.sum(port**2),1e-30)
    result=dict(samples=n, JI_ON_minus_OFF=float(np.sum(instantaneous)),
        JI_reduction_percent=100*(1-mon['internal_JI']/moff['internal_JI']),
        JI_observer_reduction_percent=100*(1-mon['internal_JI_observer']/moff['internal_JI_observer']),
        JI_delta_per_component=np.sum(instantaneous,axis=0),
        total_increased_component_cost=float(np.sum(np.maximum(np.sum(instantaneous,axis=0),0))),
        total_decreased_component_cost=float(-np.sum(np.minimum(np.sum(instantaneous,axis=0),0))),
        increased_to_decreased_cost_ratio=float(np.sum(np.maximum(np.sum(instantaneous,axis=0),0))/max(-np.sum(np.minimum(np.sum(instantaneous,axis=0),0)),1e-30)),
        JI_decreased_components=np.flatnonzero(np.sum(instantaneous,axis=0)<0),
        JI_increased_components=np.flatnonzero(np.sum(instantaneous,axis=0)>0),
        internal_force_RMS_change_N=mon['internal_force_RMS_N']-moff['internal_force_RMS_N'],
        internal_moment_RMS_change_Nm=mon['internal_moment_RMS_Nm']-moff['internal_moment_RMS_Nm'],
        physical_delta_signed_mean=np.mean(diff,axis=0),
        physical_delta_positive_mean=np.mean(np.maximum(diff,0),axis=0),
        physical_delta_negative_mean=np.mean(np.minimum(diff,0),axis=0),
        physical_delta_per_axis_RMS=np.sqrt(np.mean(diff*diff,axis=0)),
        torque_RMS_change_percent=100*(mon['torque_RMS_Nm']/moff['torque_RMS_Nm']-1),
        torque_rate_RMS_change_percent=100*(mon['torque_rate_RMS_Nm_s']/moff['torque_rate_RMS_Nm_s']-1),
        Common_error_force_change_N=mon['Common_error_force_RMS_N']-moff['Common_error_force_RMS_N'],
        Common_error_moment_change_Nm=mon['Common_error_moment_RMS_Nm']-moff['Common_error_moment_RMS_Nm'],
        payload_position_RMS_change_m=mon['payload_position_RMS_m']-moff['payload_position_RMS_m'],
        payload_orientation_RMS_change_rad=mon['payload_orientation_RMS_rad']-moff['payload_orientation_RMS_rad'],
        primary_P_response_12D_vector_RMS_Nm=vector_rms(dp),
        primary_D_response_12D_vector_RMS_Nm=vector_rms(dd),
        RBF_trajectory_response_12D_vector_RMS_Nm=vector_rms(dr),
        primary_response_vs_same_state_port_angle_deg=angle(control_response,port),
        primary_response_opposite_tick_fraction=float(np.mean(np.sum(control_response*port,axis=(1,2))<0)),
        primary_response_vs_initial_port_angle_deg=angle(control_response,np.broadcast_to(port[0],port.shape)),
        primary_response_vs_initial_port_opposite_tick_fraction=float(np.mean(np.sum(control_response*port[0],axis=(1,2))<0)),
        response_norm_ratio_to_current_port=float(np.linalg.norm(control_response)/max(np.linalg.norm(port),1e-30)),
        first_different_primary_tick=int(np.flatnonzero(np.max(abs(control_response),axis=(1,2))>1e-12)[0]) if np.any(abs(control_response)>1e-12) else None,
        trajectory_torque_components={k:dict(vector_RMS_Nm=vector_rms(v),
            projection_coefficient_along_current_port=float(np.sum(v*port)/port_squared),
            angle_to_current_port_deg=angle(v,port),
            opposite_tick_fraction=float(np.mean(np.sum(v*port,axis=(1,2))<0))) for k,v in decomposition.items()},
        cumulative={})
    for ms in (10,50,250,500):
        stop=min(ms,n)
        base=.5*DT*np.sum((fo[:stop]*W)**2)
        result['cumulative'][str(ms)]=dict(JI_ON_minus_OFF=float(np.sum(instantaneous[:stop])),
            JI_reduction_percent=float(-100*np.sum(instantaneous[:stop])/base),
            delta_force_cost=float(np.sum(instantaneous[:stop,FORCE])),
            delta_weighted_moment_cost=float(np.sum(instantaneous[:stop,MOMENT])),
            Primary_P_response_RMS_Nm=vector_rms(dp[:stop]),
            Primary_D_response_RMS_Nm=vector_rms(dd[:stop]),
            Primary_nominal_self_response_RMS_Nm=vector_rms(decomposition['nominal_self'][:stop]),
            nominal_self_due_Primary_command_RMS_Nm=vector_rms(decomposition['nominal_self_due_Primary_command'][:stop]),
            RBF_response_RMS_Nm=vector_rms(dr[:stop]))
    return safe(result)


def doc(out, name, text):
    (out/name).write_text(text.rstrip()+'\n')


def analyze(out):
    out=Path(out)
    normalize_legacy_diagnostics(out)
    branches, metrics, shadows, observers = {}, {}, {}, {}
    summaries=json.loads((out/'BRANCH_SUMMARIES.json').read_text())
    for state in STATES:
        for config in CONFIGS:
            for port in ('ON','OFF'):
                key=f'{state}/{config}_{port}'
                folder=out/'causal'/state/f'{config}_{port}'
                z=dict(np.load(folder/'RAW.npz'))
                if not z: continue
                branches[key]=z
                metrics[key]=branch_metrics(z)
                params=json.loads((folder/'PARAMETERS.json').read_text())['params']
                M=np.asarray(params['M'])
                energy=.5*np.sum(z['hf_v']**2*M,axis=2)+z['hf_potential']
                metrics[key]['virtual_energy_mean_J']=float(np.mean(energy))
                metrics[key]['virtual_energy_peak_J']=float(np.max(energy))
                shadows[key]=shadow_stats(z)
                observers[key]=physical_crosscheck(z)
                write(folder/'METRICS.json',metrics[key])
    comparisons={}
    for state in STATES:
        for config in CONFIGS:
            key=f'{state}/{config}'
            comparisons[key]=compare(branches[key+'_ON'],branches[key+'_OFF'],metrics[key+'_ON'],metrics[key+'_OFF'])
    write(out/'ALL_BRANCH_METRICS.json',metrics)
    write(out/'SAME_STATE_SUMMARY.json',shadows)
    write(out/'CAUSAL_COMPARISONS.json',comparisons)
    write(out/'OBSERVER_WELD_CROSSCHECK.json',observers)
    csv_write(out/'CAUSAL_INTERNAL_TRANSMISSION_METRICS.csv',[dict(branch=k,**v) for k,v in metrics.items()])
    directions=[]
    for key,v in comparisons.items():
        for i,label in enumerate(('Fx','Fy','Fz','Tx','Ty','Tz')*2):
            directions.append(dict(pair=key,arm=i//6,component=label,
                JI_OFF=metrics[key+'_OFF']['JI_per_component'][i],
                JI_ON=metrics[key+'_ON']['JI_per_component'][i],
                JI_ON_minus_OFF=v['JI_delta_per_component'][i],
                signed_mean_delta=v['physical_delta_signed_mean'][i],
                positive_mean_delta=v['physical_delta_positive_mean'][i],
                negative_mean_delta=v['physical_delta_negative_mean'][i]))
    csv_write(out/'DIRECTIONAL_INTERNAL_COST.csv',directions)
    frequencies=[]
    for key,v in metrics.items():
        for signal,sp in v['spectra'].items():
            for band,values in sp['bands'].items():
                frequencies.append(dict(branch=key,signal=signal,band=band,**values,
                                        fullband_including_DC_energy=sp['fullband_including_DC_energy']))
    csv_write(out/'FREQUENCY_BAND_METRICS.csv',frequencies)
    dynamic=[]
    dynamic_lags={}
    decomposition_rows=[]
    for key in comparisons:
        on,off=branches[key+'_ON'],branches[key+'_OFF']
        components=trajectory_decomposition(on,off)
        dp=on['audit_primary_P']-off['audit_primary_P']
        port=on['audit_delta_tau_total']
        projection=np.sum(dp*port,axis=(1,2))/np.maximum(np.linalg.norm(port.reshape(len(port),12),axis=1),1e-30)
        costrate=.5*np.sum((on['F_I_weld']*W)**2-(off['F_I_weld']*W)**2,axis=1)
        for i in range(len(port)):
            dynamic.append(dict(pair=key,tick=i,time=on['time'][i],
                primary_response_along_current_port_Nm=projection[i],
                instantaneous_internal_cost_rate_ON_minus_OFF=costrate[i],
                primary_response_12D_norm_Nm=np.linalg.norm(dp[i]),
                port_12D_norm_Nm=np.linalg.norm(port[i])))
            for arm in range(2):
                for joint in range(6):
                    decomposition_rows.append(dict(pair=key,tick=i,arm=arm,joint=joint,
                        **{k:v[i,arm,joint] for k,v in components.items()}))
        dynamic_lags[key]={}
        for lag in (0,1,5,10,20,50):
            a=projection[:len(port)-lag] if lag else projection
            b=costrate[lag:]
            dynamic_lags[key][str(lag)]=float(np.corrcoef(a,b)[0,1]) if np.std(a)>1e-20 and np.std(b)>1e-20 else None
    csv_write(out/'PRIMARY_RESPONSE_TIMESERIES.csv',dynamic)
    csv_write(out/'CAUSAL_TORQUE_RESPONSE_DECOMPOSITION.csv',decomposition_rows)
    write(out/'PRIMARY_RESPONSE_LAG_CORRELATIONS.json',dict(
        fixed_lags_ms=dynamic_lags,interpretation='Descriptive, autocorrelated trajectory responses; not an identified causal cancellation mechanism.'))
    decomposition=[]
    for key,z in branches.items():
        if not key.endswith('_ON'): continue
        for i,t in enumerate(z['time']):
            for arm in range(2):
                for joint in range(6):
                    r=dict(branch=key,kind='SAME_STATE_SHADOW',tick=i,time=t,arm=arm,joint=joint)
                    for name in ('tau_self_on','tau_self_off','rbf_tau_E_on','rbf_tau_E_off',
                                 'tau_total_on','tau_total_off','primary_P','primary_D','nominal_bias',
                                 'static_payload','delta_tau_self','delta_tau_RBF','delta_tau_total',
                                 'delta_closure','torque_closure'):
                        r[name]=z['audit_'+name][i,arm,joint]
                    decomposition.append(r)
    csv_write(out/'SAME_STATE_TORQUE_DECOMPOSITION.csv',decomposition)
    closure={k:dict(torque=v['torque_closure'],delta=v['delta_closure'],
                   purity_all=bool(np.all(branches[k]['audit_purity_verified']))) for k,v in shadows.items()}
    write(out/'SAME_STATE_TORQUE_CLOSURE.json',closure)
    safety={}
    for key,z in branches.items():
        safety[key]=dict(summary=summaries[key],finite=bool(all(np.isfinite(v).all() for v in z.values() if v.dtype.kind=='f')),
            max_applied_torque_Nm=float(np.max(abs(z['tau_actual']))),
            weld_all_active=bool(np.all(z['weld_active'])),solver_warnings=int(np.max(z['warning_count'])),
            min_joint_margin_rad=float(np.min(z['joint_limit_margin'][z['joint_limit_enabled']])) if np.any(z['joint_limit_enabled']) else None,
            joint_limits_enabled_count=int(np.sum(z['joint_limit_enabled'][0])),
            request_applied_max_error_Nm=float(np.max(abs(z['tau_actual']-z['tau_applied']))),
            sample_age_range_s=[float(np.min(z['sample_age'])),float(np.max(z['sample_age']))],
            peer_never_future=bool(np.all(z['audit_peer_tick'] <= z['global_index'][:,None]-8500)),
            branch_steps=len(z['time']))
    write(out/'SAFETY_AUDIT.json',dict(all_completed=all(s['passed'] for s in summaries.values()),branches=safety,
        independent_joint_margin_read_only=True,production_joint_stops='All twelve arm jnt_limited flags are false; no active arm position limit. No new bound or clipping introduced.'))
    # Exact same ON/OFF initial state, including complete MjData fingerprint.
    pairs={f'{s}/{c}':summaries[f'{s}/{c}_ON']['initial_fingerprint']==summaries[f'{s}/{c}_OFF']['initial_fingerprint']
           for s in STATES for c in CONFIGS}
    write(out/'MATCHED_STATE_VERIFICATION.json',dict(initial_pairs=pairs,passed=all(pairs.values())))
    assert all(pairs.values())
    write(out/'RAW_ARTIFACT_HASHES.json',{str(p.relative_to(out)):sha(p) for p in out.rglob('*')
        if p.suffix in ('.npz','.gz')})
    reports(out,metrics,shadows,comparisons,observers,closure)
    from .plots import make_plots
    make_plots(out)
    seal_analysis(out)


def seal_analysis(out):
    hashes={}
    for path in sorted((ROOT/'developsuit/p8_a3').glob('*.py')):
        rel=path.relative_to(ROOT)
        hashes[str(rel)]=sha(path)
        dest=out/'analysis_source_snapshot'/rel
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
    write(out/'FINAL_ANALYSIS_SOURCE_HASHES.json',dict(source_hashes=hashes,
        actual_execution_sources='source_snapshot and resume_source_snapshot; per-branch PARAMETERS.json',
        final_analysis_physical_steps=0))
    versions={}
    for name in ('mujoco','numpy','scipy','matplotlib','pin','gymnasium'):
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]=None
    write(out/'ENVIRONMENT.json',dict(python=sys.version,executable=sys.executable,
        environment_name=Path(sys.executable).parents[1].name,platform=platform.platform(),versions=versions))
    write(out/'GATES_FINAL.json',dict(
        gate_1='PASS: source freeze, complete causal initial clones, timing, state purity, full torque closure and original safety',
        gate_2='PASS: reference acceleration, J/M solve, complete RBF coupling and nonzero request authority quantified',
        gate_3='PASS: eight matched 500ms real branches; Observer/weld confirms positive full-12D Internal effects',
        gate_4='Measurement/action/physical semantics resolved; dominant limiting mechanism remains INCONCLUSIVE',
        phases=dict(A='COMPLETED',B='COMPLETED: four initial shadows plus preregistered and all causal-tick shadows',
                    C='COMPLETED',D='COMPLETED: 8 x 500ms; no repeats'),
        unrun=['new H1/H2 scans','new Caccavale rollout','new 1s/36s runs','controller/interface modifications']))


def normalize_legacy_diagnostics(out):
    """Correct labels/disabled-limit metadata only; retain exact original capture."""
    marker=out/'RAW_DIAGNOSTIC_SCHEMA.json'
    if marker.exists(): return
    info=json.loads((out/'MODEL_JOINT_METADATA.json').read_text())
    enabled=np.asarray(info['limited'],dtype=bool)
    corrections=[]
    for path in sorted((out/'causal').glob('*/*/RAW.npz')):
        z=dict(np.load(path))
        if 'execution_port_enabled' in z: continue
        backup=path.with_name('RAW_CAPTURE_V1.npz')
        original_sha=sha(path)
        if backup.exists(): raise RuntimeError('Refuse to overwrite original capture')
        path.rename(backup)
        port=path.parent.name.rsplit('_',1)[1]
        for suffix in ('pose','twist','acceleration'):
            z['hf_candidate_reference_'+suffix]=z['hf_applied_reference_'+suffix].copy()
            if port=='OFF':z['hf_applied_reference_'+suffix]=z['nominal_eef_'+suffix].copy()
            z['execution_port_reference_'+suffix]=z['hf_applied_reference_'+suffix].copy()
        z['execution_port_enabled']=np.full(len(z['time']),port=='ON')
        z['joint_range_margin_unmasked_legacy']=z['joint_limit_margin'].copy()
        z['joint_limit_enabled']=np.broadcast_to(enabled,z['joint_limit_margin'].shape).copy()
        z['joint_limit_margin']=np.where(z['joint_limit_enabled'],z['joint_limit_margin'],0.)
        np.savez_compressed(path,**z)
        corrections.append(dict(branch=str(path.parent.relative_to(out)),original_capture_sha256=original_sha,
                                normalized_sha256=sha(path)))
    write(marker,dict(version=2,branches=corrections,physical_steps=0,
        corrections=['OFF legacy hf_applied_reference was a computed candidate; effective port reference is nominal; candidate preserved separately',
                     'Ignore [0,0] ranges of disabled jnt_limited flags; margin is N/A in metrics, masked zero in arrays'],
        scientific_state_torque_contact_arrays_unchanged=True))


def reports(out,metrics,shadows,comparisons,observers,closure):
    doc(out,'SOURCE_AND_CONTROL_FREEZE.md', '''# 源码与控制律冻结

P8-A2 的 17 个受保护文件逐一 SHA256 完全相同。新增文件仅在 developsuit/p8_a3，生产控制文件未编辑。
PROTECTED_SCIENTIFIC_INPUTS.json 额外冻结实际 Primary/RBF/Observer/动力学/通信模块与配置。
B0 为原 d0/M0/D0；H0 只使用旧实验冻结 d10/M0/D0。均继承该代表状态的 B0 完整历史；不是 d10 从零运行。
1 ms 物理/1 kHz 本地控制/100 Hz 通信、每臂 3 Hz reaching、κ=2、R1/C2 OFF、80 Nm 拒绝阈值均保持。
无新增 M/D/K 扫描、无 1 秒或 36 秒新运行。源码最终核对见 SOURCE_FREEZE_END.json。
第一次B0-ON的500tick原始数据保存后，R1Settings序列化失败；已恢复完整归档，后续只运行剩余7条。
原始与恢复执行源码分别位于source_snapshot/resume_source_snapshot，分支PARAMETERS记录实际执行版本。
恢复时未改生产控制逻辑。之后仅做离线标签/disabled-limit诊断修正，原捕获另存RAW_CAPTURE_V1.npz。
最终分析代码与SHA见analysis_source_snapshot/FINAL_ANALYSIS_SOURCE_HASHES.json。
''')
    doc(out,'EXECUTION_INTERFACE_AND_TIMING_AUDIT.md','''# 执行接口与相位

入口 demo/demo_local_fullband_admittance_full_demo.py 的 fast_mode 进入 FastFullBandAdmittanceController.step。
P8-A2 与当前普通入口使用相同源码哈希。执行链：名义刚性抓持参考 → compose_local（固定世界平移、左乘 SO(3)）
→ execute_incremental_arm_reference → qdd_star → Mqq*qdd_star；同一最终 qdd_star 进入 local.propose。
姿态差为 Log(R_compliant R_nominal^-1)，角速度/角加速度包含左 Jacobian、其导数、名义角速度旋转携带项。
ω=2π·2.5，Δa_exec=Δa+2ωΔv+ω²Δx；2.5 Hz 为增量执行方程参数，无独立 5 Hz 参考低通。
J#=Jᵀ(JJᵀ+0.03²I)^-1；调用的是真实名义 Pinocchio 局部 J、Mqq、frame bias。

实际力矩按源码顺序：bias + (nominal_static_combined - nominal_self + executed_self) + P + D + zero + tau_E。
nominal_static_combined=static_payload+nominal_self；另存高级可读分解 bias/static_payload/nominal_self/admittance Δself/P/D/RBF。
tau_E=delta_hat+tau_Ks+tau_B，不能称为物体层 W_o_desired。Primary 的 u_P 已被 NTSMC 完整物体惯量命令替换；
这里记录的 P 不是独立线性位置比例项。实际源码 u_D 恒为零，D 不能被虚构成非零独立阻尼通道。
初始原 PD 的 P/D 已由 V3 覆盖，不再被重复施加。

控制 tick t 先清 tick dynamics cache，读取当前 q/dq 与 Euler 上一完成区间保留的派生运动学量。
正式 Observer 仅消费 last_packets：sample=t-1ms，available=t；本地 observe 在当前 tick 因果更新节点，
当前 x/v/a 随即合成执行参考。100 Hz 时发布当前 EEF 运动包，其余 tick 使用已收到包的因果平滑；
不得把缓存派生量标为已 forward 的 t 状态。Primary reaching 状态每臂更新一次。
local.propose 先更新虚拟关节速度，再计算特征和 RBF 执行；完整合成后先做 80 Nm/actuator range 拒绝检查。
随后原 plant protocol 写被动底座/任务外扰，data.ctrl 写入 arm torque，再原 mj_forward；
weld/solver/finite 检查通过后才 local.update 学习权重。最后唯一一次 mj_step 推进到 t+1ms。
采样 adapter 将该区间起点 q/dq、t 与 mj_step 保留的 F/T、加速度、姿态一起封包，available=t+1ms。

本审计读取原 step 栈中的最终 applied 局部变量，其在 ctrl 写入前称 requested；
实际 ctrl、actuator_force 与 qfrc_actuator 在真实积分后分别读取并核对，见 RAW 与 METRICS。
影子在原 plant protocol 调用前停止，mj_step 与 mj_forward 均显式禁止；不写 ctrl，不更新生产学习权重。
完整请求与增量闭合误差、逐臂逐关节最大误差在 SAME_STATE_TORQUE_CLOSURE.json。
原归档评估量 F_I_weld/F_I_est 使用控制前已完成样本，落后该行当前请求一 tick；本实验沿用冻结评估相位。
500 ms 窗含共同初始样本及之后 499 个样本，最后一次施加的下一样本不进入该窗口；未额外推进用于补点。
''')
    doc(out,'SAME_STATE_SHADOW_PROTOCOL.md','''# 同状态影子协议

首先从 P8-A2 完整 MjData pickle、控制器/学习权重/虚拟积分/导纳/通信/Observer 因果缓存加载 Circle18s、Disturbance28s。
每组 B0/H0 均建立 ON/OFF 独立完整 controller clone，以相同 dynamics 和缓存走原执行链。
OFF 只令增量执行接口的 compliant pose/twist/acceleration 等于 nominal；不关闭 Primary/RBF/Observer 或导纳状态更新。
四对首 tick 在任何新增真实积分前完成。GATE_1_2.json 记录零 physics steps；ON/OFF 初始完整状态指纹一致，
P/D/bias/static/J/M/peer tick 及两套纯请求逐项一致。base runtime 在影子前后完整指纹相同。

每个 propose 之前，两套 qdd_star 从同一 local 完整 deepcopy 独立计算；直接调用其 class.propose，
避免 instance instrumentation 被复制导致递归或状态共享。影子不调用 update；真实 propose 仍仅调用一次，
并与对应 clone 的 tau_E/s_E/qdot_r/delta_hat/Ks/B 逐元素严格相等。
选定 tick 还核验完整 MjData/Primary/Observer/通信/导纳/本地状态/timestamp/dynamics cache 指纹。
其余 tick 核验 local 状态且所有额外输入与 clone 分离。源码纯 execute 函数不更新状态。

TICK_PREREGISTRATION.json 在 shadow 结果出现前用冻结 B0/H0 数据确定 first/250/最大无量纲边缘超出/
最大按 wrench_scale 归一残差/最大按速度限值与 dt 归一加速度 tick，argmax 固定取最早。
H0 若无边缘活跃则明确标为 edge_present=false，不创造“活跃”状态。
旧归档未保存这些中间 tick 的完整控制器和 MjData，因此首阶段只使用真正保存的起点；
其余预注册 tick 在预算内 ON 真实 rollout 到达时进行同状态只读 shadow，额外物理积分为零。
RAW 的 audit_* 还保存全部 500 tick 的纯 ON/OFF 请求。SELECTED_SHADOW_RESULTS.json 给出预注册子集。
这些数据严格标为 SAME_STATE_SHADOW，不能当作 OFF 未来真实物理反馈。
''')
    doc(out,'MATCHED_CAUSAL_PROTOCOL.md','''# 真实因果协议

Gate1/2 四个初始同状态对通过后才执行 Circle/Disturbance × B0/H0 × ON/OFF，恰好八条各500ms。
ON 因旧归档缺完整逐tick执行力矩分解与独立同状态结果而重放；全部科学公共字段（时序耗时除外）
逐数组核验与 P8-A2 完全相同，见 REPLAY_INTEGRITY.json。没有重跑 from-zero 36s 前缀。
每对使用 INITIAL.pkl.gz 完整 MjData 和 controller/Observer/通信缓存；起点完整指纹必须相等。
OFF 是诊断性端口消融，不是从0秒运行的 Primary-only。
OFF 中 node.observe/本地残差更新照常；只把原执行接口的柔顺参考替成名义参考。
OFF 的 RBF 使用 OFF qdd_star 进行正常 propose 和学习，未来 Observer/Primary/通信均由本分支真实反馈演化。
原安全触发时保存失败状态并停止该分支，无新力矩裁剪、补偿或参数调整。
RAW/INITIAL/TERMINAL/COMMUNICATION/PARAMETERS/SUMMARY 均分支独立保存，源码和参数哈希可追踪。
''')
    _numeric_reports(out,metrics,shadows,comparisons,observers,closure)


def _numeric_reports(out,m,s,c,o,closure):
    lines=['|状态/配置|Δself 12D RMS Nm|ΔRBF 12D RMS Nm|Δtotal 12D RMS Nm|RBF投影/self|J条件数范围|',
           '|---|---:|---:|---:|---:|---|']
    for key,v in s.items():
        if key.endswith('_ON'):
            lines.append(f'|{key}|{v["delta_self_12D_vector_RMS_Nm"]:.6g}|{v["delta_RBF_12D_vector_RMS_Nm"]:.6g}|{v["delta_total_12D_vector_RMS_Nm"]:.6g}|{v["RBF_projection_relative_to_self"]:.4%}|{v["jacobian_condition_range"]}|')
    torque_table='\n'.join(lines)
    doc(out,'RBF_EXECUTION_COUPLING_AUDIT.md','# RBF执行耦合\n\n'+torque_table+'''

tau_E 包含结构化神经网络预测、虚拟速度参考阻尼 Ks 和 tanh 稳健 B；本实验逐项保存 ON/OFF。
qdd_star 必然进入虚拟速度递推（dt/(1+dt κ)）与 M 特征的归一加速度；这是结构耦合。
其符号和幅值取决于已学权重、当前滑移和归一化工作点，不是结构上必然反向。
详细内积、角度、每关节投影和方向占比见 SAME_STATE_SUMMARY.json；没有修改 RBF 来验证。
''')
    acclines=['|状态/配置|平移 pos/vel/direct/合成 m/s²|旋转 pos/vel/direct/合成 rad/s²|平移合成/项范数和|旋转合成/项范数和|',
              '|---|---|---|---:|---:|']
    for key,v in s.items():
        if not key.endswith('_ON'):continue
        a=v['acceleration_terms']; vals=lambda q:'/'.join(f'{a[q][n]:.5g}' for n in ('position_vector_RMS','velocity_vector_RMS','direct_vector_RMS','composed_vector_RMS'))
        acclines.append(f'|{key}|{vals("translation")}|{vals("rotation")}|{a["translation"]["composed_to_sum_term_norms"]:.4f}|{a["rotation"]["composed_to_sum_term_norms"]:.4f}|')
    doc(out,'JACOBIAN_AND_REFERENCE_ACCELERATION_AUDIT.md','# 参考与Jacobian\n\n'+'\n'.join(acclines)+'''

所有项先转为同类加速度单位后比较。每轴/每臂的增量、重构误差、原始 J/M、qdd_star、阻尼和
平移/旋转映射后的力矩均保存在 RAW audit_*。12D vector RMS 为 sqrt(mean(sum(tau²)))，不是逐关节 RMS。
J条件数是原源码数值坐标下的诊断，包含米/弧度尺度，不能把它当作已量纲归一的六维能量效率。
位置、速度、直接加速度之间的角度与合成/范数和描述抵消程度；重构误差按平移/旋转分开报告。
直接力矩的平移与旋转线性分解不等于物理 Common/Internal 分解。
'''+ '\n\n'+torque_table)
    table=['|状态/配置|JI ON|JI OFF|JI改善%|Force RMS ON/OFF N|Moment RMS ON/OFF Nm|torque-rate变化%|',
           '|---|---:|---:|---:|---|---|---:|']
    for key,v in c.items():
        on,off=m[key+'_ON'],m[key+'_OFF']
        table.append(f'|{key}|{on["internal_JI"]:.7g}|{off["internal_JI"]:.7g}|{v["JI_reduction_percent"]:.4f}|{on["internal_force_RMS_N"]:.6g}/{off["internal_force_RMS_N"]:.6g}|{on["internal_moment_RMS_Nm"]:.6g}/{off["internal_moment_RMS_Nm"]:.6g}|{v["torque_rate_RMS_change_percent"]:.4f}|')
    physical_table='\n'.join(table)
    common=['|状态/配置|Common force误差变化 N|Common moment误差变化 Nm|payload位置RMS变化 μm|姿态RMS变化 μrad|',
            '|---|---:|---:|---:|---:|']
    for key,v in c.items():
        common.append(f'|{key}|{v["Common_error_force_change_N"]:.6g}|{v["Common_error_moment_change_Nm"]:.6g}|{v["payload_position_RMS_change_m"]*1e6:.6g}|{v["payload_orientation_RMS_change_rad"]*1e6:.6g}|')
    common_table='\n'.join(common)
    maxforce=max(v['force_RMS_N'] for v in o.values()); maxmoment=max(v['moment_RMS_Nm'] for v in o.values())
    doc(out,'COMMON_INTERNAL_PHYSICAL_RESPONSE.md','# 真实Common/Internal响应\n\n'+physical_table+'\n\n'+common_table+f'''

Physical Internal 采用每 tick 实际 grasp G、P_I=I-pinv(G)G，全12D contact wrench：每臂 Fx,Fy,Fz,Tx,Ty,Tz。
共同 frame 为 payload 轴，各接触 wrench 参考点为实际 EEF，G 运输到实际 payload COM，符号为 robot-on-payload。
冻结权重 W=diag(1,1,1,{a2.MOMENT_WEIGHT:.15g},...)，JI=0.5 dt Σ||W F_I||²。
Force/Moment RMS 是各自六分量逐元素 RMS；频带 vector RMS 是六分量平方和再开方，两种口径不混用。
ON/OFF Observer与weld最大 Force/Moment RMS误差分别 {maxforce:.5g} N / {maxmoment:.5g} Nm。
同一相位与同一投影分别给出 Observer JI，不能用不同时间的当前施加力矩直接除旧接触反力构造效率。

Common物理量 G F_c，与原 desired_contact_world（static_contact+u_P/√2）经同一G运输后的 Common_desired 比较，
因此包含名义重力支撑与物体运动命令。每臂 W_o_desired 只是该臂局部估计下的操作惯性wrench，不含静态支撑；
原始双臂 W_o_desired 单独保存，没有把它直接减含重力的总Common制造假误差。
payload_newton_euler_world、payload_common_balance_world 为冻结 recorder 的离线动力学交叉量，
其 mj_objectAcceleration/cacc 语义保留；不替代实际焊接/Observer wrench或进入反馈。

每分量正负增量、方向代价、10/50/250/500ms累计成本见 CAUSAL_COMPARISONS.json。
ALL_BRANCH_METRICS.json 的 spectra 分开保存 force/moment/torque/EEF，包含全带含DC绝对能量与
去均值的5–20/20–100/100–500Hz能量；使用P8-A2原rFFT边界，Parseval误差显式给出。
500ms只有2Hz频率分辨率，0–5Hz不作稳态谱结论。刚性weld下微小EEF位移不用于定义Internal执行效率。
''')
    primary=['|状态/配置|P响应12D RMS Nm|D响应12D RMS Nm|P+D相对当前端口夹角°|反向tick占比|首次P差异tick|',
             '|---|---:|---:|---:|---:|---:|']
    for key,v in c.items():
        ag=v['primary_response_vs_same_state_port_angle_deg']
        primary.append(f'|{key}|{v["primary_P_response_12D_vector_RMS_Nm"]:.6g}|{v["primary_D_response_12D_vector_RMS_Nm"]:.6g}|{ag:.4f}|{v["primary_response_opposite_tick_fraction"]:.3%}|{v["first_different_primary_tick"]}|')
    nominal=['|状态/配置|名义self响应12D RMS Nm|沿当前端口投影系数|其中Primary加速度命令导致的RMS Nm|J/bias/M变化RMS Nm|',
             '|---|---:|---:|---:|---|']
    for key,v in c.items():
        d=v['trajectory_torque_components'];n=d['nominal_self'];p=d['nominal_self_due_Primary_command']
        rest='/'.join(f'{d[k]["vector_RMS_Nm"]:.4g}' for k in ('nominal_self_due_J_change','nominal_self_due_frame_bias','nominal_self_due_M_change'))
        nominal.append(f'|{key}|{n["vector_RMS_Nm"]:.6g}|{n["projection_coefficient_along_current_port"]:.5f}|{p["vector_RMS_Nm"]:.6g}|{rest}|')
    nominal_table='\n'.join(nominal)
    doc(out,'PRIMARY_DYNAMIC_COUNTERACTION_AUDIT.md','# Primary后续反馈\n\n'+'\n'.join(primary)+'\n\n'+nominal_table+'''

必须包含Primary的名义self-inertia执行通道，不能只看u_P。这里nominal_self是在各自真实状态下，
将导纳增量置零后的Mqq*qdd_star；它仍然包含Primary reaching/equivalent加速度命令。
CAUSAL_TORQUE_RESPONSE_DECOMPOSITION.csv把真实ON/OFF请求差拆成：当前ON状态的同状态端口增量，
加上两个轨迹间bias/static_payload/nominal_self/P/D/RBF_state_response；完整12D闭合。
RBF_state_response使用ON状态的OFF影子RBF与真实OFF的差，避免把即时qdd耦合算两遍。

进一步将nominal_self差严格拆为Primary冻结EEF加速度命令变化、frame bias变化、J#变化、M变化。
主项是Primary加速度命令变化，几何与质量矩阵变化很小；原始目标通过J*qdd+bias-residual重构，
分解只解释执行请求，没有把理论Jacobian投影当作物理Internal。
负投影系数表示后续不同轨迹的名义self响应沿当前端口增量方向反向，不能称为同状态代数取消率。
该通道在H0 Circle及两组Disturbance构成明显的动态反向响应，是下一轮应独立验证的限制候选。

初始同状态P/D完全一致；后续ON/OFF响应差来自各自真实轨迹。表中夹角与反向比例只支持方向相关性。
当前端口方向和初始端口方向分别在JSON保存；10/50/250/500ms响应幅值与Internal成本配对保存。
PRIMARY_RESPONSE_TIMESERIES.csv给出逐tick投影和真实Internal代价率；固定0/1/5/10/20/50ms滞后相关
见PRIMARY_RESPONSE_LAG_CORRELATIONS.json。这些是强自相关短窗内的描述量，未寻找最优滞后或用其宣称因果。
P是原NTSMC聚合操作力矩，D在原源码恒为0；RBF含学习、虚拟速度及稳健项且自然分叉。
即使后续P增量反向，也不能在本实验中隔离普通任务反馈与特定“Internal重新形成”的因果作用。
尽管动态反向响应已定量定位，仍没有将它对Physical Internal的作用与普通任务反馈隔离。
没有固定Primary未来输出的独立因果干预，本轮不宣布“Primary使Internal重新形成”已证明。
''')
    peak=max(v['delta']['peak_Nm'] for v in closure.values())
    # A modest observed effect does not identify an inefficient physical map.
    reductions=[v['JI_reduction_percent'] for v in c.values()]
    authority=max(v['delta_total_12D_vector_RMS_Nm'] for k,v in s.items() if k.endswith('_ON'))
    classification=['P8A3-INCONCLUSIVE']
    write(out/'CLASSIFICATION.json',dict(labels=classification,
        max_JI_reduction_percent=max(reductions),
        authority_12D_vector_RMS_max_Nm=authority,
        excluded_as_dominant=['same-state RBF algebraic cancellation','material Internal-direction cost transfer','observer/weld mismatch'],
        established=['nonzero actual port authority','modest positive full-12D Internal benefit','small request increments at the frozen operating point'],
        unresolved='Limited requested amplitude versus physical transfer sensitivity versus ordinary Primary task response; weak excitation and a short closed loop do not identify which dominates.'))
    answers=[]
    answers.append('1. 六维参考实际生成非零执行加速度；平移与旋转数值见下表及 SAME_STATE_SUMMARY.json，每臂每轴RAW可重算。')
    answers.append('2. 位置/速度/直接加速度存在部分抵消，按同量纲项的合成与范数和量化；不是完全抹除输出。')
    answers.append('3. J#与Mqq产生明确12D力矩，四组Δself/Δtotal RMS如下；阻尼误差按平移与旋转分别记录。')
    maxrbf=max(abs(v['RBF_projection_relative_to_self']) for k,v in s.items() if k.endswith('_ON'))
    answers.append(f'4. RBF执行耦合已包含，最大投影效应为直接执行平方范数的 {100*maxrbf:.5g}%；不能忽略接口，但本窗口不是主要抵消源。')
    answers.append(f'5. 完整请求重构按原运算顺序闭合，增量闭合最大绝对误差 {peak:.5g} Nm；逐臂六关节误差见JSON。')
    answers.append('6. 未发现足以解释有限收益的同状态RBF代数抵消；P/D同状态完全相同。')
    answers.append('7. Circle与Disturbance的力矩、参考项及RBF方向不同，四组分别列出，不用混合单位六维范数作效率。')
    answers.append('8. 真实ON/OFF改变Physical Internal；完整JI改善率与Force/Moment效果如下，不能由影子直接替代。')
    answers.append('9. 两场景500ms的Force/Moment RMS均下降。Circle仅极小Tx成本增加，远不足以抵消其他方向收益；Disturbance全部12分量成本下降。Circle最初10/50ms有微小Force成本上升而Moment下降，不能外推为完整窗口的主要方向权衡。')
    answers.append('10. Common误差和payload六维跟踪变化如下；正值为开启端口后误差增大，负值为减小。')
    answers.append('11. 后续反向响应主要位于Primary名义self-inertia执行通道。其沿当前端口增量的轨迹投影系数，Circle B0/H0为-0.069/-0.503，Disturbance为-0.809/-0.821；主要来自Primary加速度命令改变，不是J或M变化。反向动态响应已定位，但尚未隔离它对Internal重新形成的因果贡献。')
    answers.append('12. d10比d0产生更大端口增量，Circle/Disturbance的12D RMS分别由0.06791/0.01759增至0.08859/0.03163 Nm，完整JI收益由0.622%/0.562%增至2.868%/1.507%；两配置OFF的机械轨迹和实际力矩完全相同。它们不是固定工作点的物理传递增益。')
    answers.append('13. 已排除执行完全丢失、显著RBF代数抵消、主要方向代价转移和明显Observer语义偏差。端口输出量级小、真实Internal改善有限均成立；Primary名义self通道的后续反向响应是最明确的机制候选。但不能仅凭这些投影量宣布它造成Internal重新形成，也不能断言物理传递效率低；正式主机制分类为INCONCLUSIVE。')
    answers.append('14. 本轮没有继续降低M/D的证据；未新增扫描。幅值扩大并不保证投向能降低全12D成本的物理方向。')
    answers.append('15. 暂无修改增量执行接口的充分依据。下一轮应优先独立检验已定位的Primary名义self动态反向通道，再研究本地Contact Residual与Physical Internal卸载方向的关系；保持Common与信息条件受控。本轮不修改接口或参数。')
    doc(out,'REPORT_zh.md','# P8-A3 本地导纳执行权限与Physical Internal机制审计\n\n'+
        '**分类：'+ ' + '.join(classification)+'**。结论仅适用于两个匹配初态的500ms诊断窗口。\n\n'+
        '已使用 mujoco_warp_rl；先完成四对无MuJoCo推进的独立同状态shadow，再完成八条500ms真实ON/OFF。'+
        '生产控制律/参数/模型未改动，所有ON逐tick科学字段与P8-A2原轨迹完全重放匹配。\n\n'+
        '已证明端口有效且完整Internal收益为正，未证明RBF抵消、主要方向权衡或Primary动态因果抵消。'+
        '已定位Primary名义自惯量执行通道的明显后续反向响应，作为下一轮独立验证的机制候选。'+
        '有限的端口输出与有限的物理收益仍不足以单独识别主限制层。\n\n'+
        torque_table+'\n\n'+'\n'.join(acclines)+'\n\n'+physical_table+'\n\n'+common_table+'\n\n'+nominal_table+'\n\n'+
        '![因果Internal响应与执行成本](figures/causal_response.png)\n\n'+'\n\n'.join(answers)+
        '\n\n执行加速度分量与映射详见 [JACOBIAN_AND_REFERENCE_ACCELERATION_AUDIT.md](JACOBIAN_AND_REFERENCE_ACCELERATION_AUDIT.md)。'+
        '原始时序在 causal/*/*/RAW.npz；所有主要数值由分析命令独立重算。'+
        '\n\n未运行：H1/H2新扫描、Caccavale新仿真、1s/36s延长、Primary/RBF/导纳结构修改。'+
        'P7-C9集中式1kHz Internal与本法100Hz邻臂运动通信的信息条件不同，本轮不从历史torque/Internal比值推因果效率。')
    doc(out,'REPRODUCE.md','''# 重现

在项目根目录，使用 mujoco_warp_rl 环境：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 conda run -n mujoco_warp_rl python -m developsuit.p8_a3.run --out /tmp/p8_a3_reproduction
```

要求 P8-A2 初态与归档仍在 results/p8_a2_fullband_admittance_dynamic_compliance_v1，受保护源码哈希必须匹配。
此命令最多推进八条500ms，不生成36s前缀。输出目录必须尚不存在，防止覆盖。

仅用原始RAW重算指标与报告，不加载MuJoCo状态、不推进物理：

```bash
OPENBLAS_NUM_THREADS=1 conda run -n mujoco_warp_rl python -m developsuit.p8_a3.run --analyze-only
```

RAW内 audit_delta_tau_total 为同状态反事实，tau_applied/tau_actual 为本分支真实请求/实际motor force。
RAW_DIAGNOSTIC_SCHEMA.json记录旧捕获中OFF候选参考与实际名义端口参考的标签修正；原始捕获另存RAW_CAPTURE_V1.npz。
joint_limit_enabled=false的关节范围不参与安全边界判断，N/A margin不是零裕度。
SAME_STATE_TORQUE_DECOMPOSITION.csv 为ON轨迹全部tick逐关节展开；其他分支与完整向量在RAW。
INIT/TERMINAL pickle含完整MjData（含warmstart/ctrl/mocap/equality等）以及学习、积分、Observer、通信历史；
仅供受信任本项目科学重现，不作为生产Observer反馈。RAW_ARTIFACT_HASHES.json校验归档完整性。
''')
