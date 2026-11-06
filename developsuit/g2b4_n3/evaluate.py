"""One evaluator for both controls; estimate/truth and causal costs separated."""
import gzip
import pickle
import shutil

from developsuit.g2b2_n3.evaluate import metrics
from .common import *

WINDOWS={'cooperative':(8.5,36.),'Circle':(17.,25.),'Disturbance':(26.,32.),'Recovery':(32.,36.)}
SEGMENTS=('static','short','transition17','T1_FULL_CONTROL','T0_PRIMARY_ONLY')


def governor_metrics(z):
    if not len(z.get('time',[])):return dict(samples=0)
    raw=z['raw_modal_reference'];gov=z['governed_modal_reference'];scale=np.asarray(read('FROZEN_CONFIG.json')['HF']['displacement'])
    raw_energy=np.mean((raw[:,0]/scale)**2,axis=(0,2));gov_energy=np.mean((gov[:,0]/scale)**2,axis=(0,2))
    utilization=np.sqrt(gov_energy/np.maximum(raw_energy,1e-30));utilization=np.where(raw_energy<1e-25,1,utilization)
    active=z['governor_active'][:,0];longest=0;current=0
    for value in active:current=current+1 if value else 0;longest=max(longest,current)
    phase_lag=[]
    # Diagnostic phase match against CURRENT and PAST raw positions only. This
    # is not claimed to be a unique time-delay representation of governance.
    for k in np.flatnonzero(active):
        lo=max(0,k-200);error=(raw[lo:k+1,0]-gov[k,0])/scale
        distance=np.sum(error**2,axis=(1,2))
        # In a tie prefer the newest available sample, avoiding invented lag
        # on a constant reference sequence.
        nearest=lo+len(distance)-1-int(np.argmin(distance[::-1]));phase_lag.append((k-nearest)*DT)
    coef=z['governor_modal_quintic'];jerk=np.stack((6*coef[:,3],24*coef[:,4],60*coef[:,5]),axis=1)/DT**3
    stationary=np.divide(-jerk[:,1],2*jerk[:,2],out=np.zeros_like(jerk[:,1]),where=np.abs(jerk[:,2])>1e-30)
    interior=jerk[:,0]+jerk[:,1]*stationary+jerk[:,2]*stationary**2
    interior=np.where((stationary>0)&(stationary<1),abs(interior),0)
    jerk_peak=np.maximum(np.maximum(abs(jerk[:,0]),abs(jerk.sum(axis=1))),interior)
    raw_p=z['governor_raw_position_extrema'];raw_v=z['governor_raw_velocity_extrema'];p=hf_parameters()
    raw_ratio=np.maximum(np.max(raw_p/p.displacement,axis=(1,2)),np.max(raw_v/p.velocity,axis=(1,2)))
    return dict(samples=len(raw),active_ticks=int(active.sum()),activation_fraction=float(active.mean()),
        longest_active_s=longest*DT,maximum_exact_target_refresh_age_s=float(z['governor_refresh_age_s'].max()),
        mean_exact_target_refresh_age_s=float(z['governor_refresh_age_s'][:,0].mean()),
        nearest_past_phase_match_lag_max_s=max(phase_lag,default=0.),nearest_past_phase_match_lag_mean_s=float(np.mean(phase_lag)) if phase_lag else 0.,
        phase_match_scope='active ticks only, normalized modal position; not an exact pure-delay identification',
        modal_position_RMS_utilization=utilization,position_error_RMS_per_mode=np.sqrt(np.mean((raw[:,0]-gov[:,0])**2,axis=(0,2))),
        velocity_error_RMS_per_mode=np.sqrt(np.mean((raw[:,1]-gov[:,1])**2,axis=(0,2))),
        governed_actual_relative_position_error_RMS_per_mode=np.sqrt(np.mean(z['modal_error'][:,0]**2,axis=(0,2))),
        governed_actual_relative_velocity_error_RMS_per_mode=np.sqrt(np.mean(z['modal_error'][:,1]**2,axis=(0,2))),
        reference_acceleration_component_peak=float(np.max(abs(gov[:,2]))),
        modal_jerk_polynomial_coefficient_peak=float(np.max(abs(jerk))),
        modal_jerk_exact_interval_peak_per_mode_axis=np.max(jerk_peak,axis=0),
        REF1_execution_acceleration_RMS_per_arm=np.sqrt(np.mean(z['correction']**2,axis=(0,2))),
        raw_candidate_unsafe_ticks=int(np.sum(raw_ratio>1+1e-10)),raw_candidate_worst_ratio=float(raw_ratio.max()),
        governed_reference_worst_position_ratio=float(np.max(z['reference_interval_position']/p.displacement)) if z['reference_interval_position'].size else 0.,
        governed_reference_worst_velocity_ratio=float(np.max(z['reference_interval_velocity']/p.velocity)) if z['reference_interval_velocity'].size else 0.,
        position_margin_per_reference_group_axis=1-np.max(z['reference_interval_position']/p.displacement,axis=0) if z['reference_interval_position'].size else [],
        velocity_margin_per_reference_group_axis=1-np.max(z['reference_interval_velocity']/p.velocity,axis=0) if z['reference_interval_velocity'].size else [],
        modal_receiver_disagreement_peak=float(z['modal_receiver_disagreement'].max()),
        certified_used_reference_difference=float(np.max(abs(z['certified_used_EEF_reference_error']))),
        Relative_command_reconstruction_error=float(np.max(abs(z['governor_modal_command_error']))),
        control_authority_pass=bool(np.all(utilization>=.5) and np.max(z['governor_refresh_age_s'])<=.2+1e-12),
        local_compute_mean_s=np.mean(z['local_compute_s'],axis=0),
        dispatch_mean_s=float(np.mean(z['dispatch_compute_total_s'])),full_tick_mean_s=float(np.mean(z['python_full_tick_s'])))


def evaluate(z):
    observer=metrics(z)
    if not observer.get('samples'):return dict(observer=observer,truth=dict(samples=0),governor=dict(samples=0))
    truth=metrics(dict(z,Physical_Internal18=z['Physical_Internal_truth18'],Physical_Common_error=z['Physical_Common_truth_error'],
        Physical_Common_error_stitched=z['Physical_Common_truth']-z['Common_desired_stitched']))
    return dict(observer=observer,truth=truth,governor=governor_metrics(z))


def run():
    raw={};results={};tasks={};governor_data={};extrema={};consistency={};causal=load(OUT/'GOVERNOR_CAUSAL_EXECUTION.npz')
    for name in SEGMENTS:
        path=OUT/name/'RAW.npz'
        if not path.exists():continue
        z=load(path);raw[name]=z;s=read(name+'/SUMMARY.json')
        results[name]=dict(summary=s,metrics=evaluate(z))
        if name in ('transition17','T1_FULL_CONTROL'):
            results[name]['event_windows']={}
            for event in (17.,25.,26.,32.):
                mask=(z['task_time']>=event-1e-9)&(z['task_time']<event+.501-1e-9)
                results[name]['event_windows'][str(event)]=evaluate({key:value[mask] for key,value in z.items()})
        for key in ('time','task_time','governed_modal_reference','raw_modal_reference','modal_command','modal_actual','modal_error',
            'REF1_local_reference_jet','joint_acceleration','final_eef_acceleration','applied_torque','RBF_sE','RBF_torque',
            'governor_modal_command_error','certified_used_EEF_reference_error','actual_stitched_EEF_Common'):
            causal[name+'_'+key]=z[key]
        for key in ('time','task_time','tick','raw_modal_reference','governed_modal_reference','governor_progress','governor_active','governor_refresh_age_s','governor_reference_error','governor_modal_quintic'):
            governor_data[name+'_'+key]=z[key]
        for key in ('time','task_time','reference_interval_position','reference_interval_velocity','reference_bounds_valid','governor_raw_position_extrema','governor_raw_velocity_extrema'):
            extrema[name+'_'+key]=z[key]
        for key in ('tick','task_time','receiver_modal_reference','modal_receiver_disagreement','packet_sequence','packet_age_s','communication_deliveries'):
            consistency[name+'_'+key]=z[key]
        if name in ('T0_PRIMARY_ONLY','T1_FULL_CONTROL'):
            tasks[name]=dict(summary=s,windows={})
            for phase,(lo,hi) in WINDOWS.items():
                mask=(z['task_time']>=lo-1e-9)&(z['task_time']<hi-1e-9)
                tasks[name]['windows'][phase]=evaluate({key:value[mask] for key,value in z.items()})
        if name=='short':shutil.copy2(path,OUT/'N3_SHORT_WINDOW.npz')
        if name=='transition17':shutil.copy2(path,OUT/'N3_17S_TRANSITION.npz')
        if name.startswith('T'):shutil.copy2(path,OUT/('N3_'+name+'.npz'))
    if governor_data:np.savez_compressed(OUT/'REFERENCE_GOVERNOR_STATE.npz',**governor_data)
    if extrema:np.savez_compressed(OUT/'REFERENCE_CONTINUOUS_EXTREMA.npz',**extrema)
    if consistency:
        base=load(OUT/'THREE_RECEIVER_TIMELINE.npz');base.update(consistency);np.savez_compressed(OUT/'THREE_RECEIVER_TIMELINE.npz',**base)
    np.savez_compressed(OUT/'GOVERNOR_CAUSAL_EXECUTION.npz',**causal)
    comparison={};matched={}
    if len(tasks)==2:
        import hashlib
        for name in tasks:
            with gzip.open(OUT/name/'INITIAL.pkl.gz','rb') as stream:s=pickle.load(stream)
            matched[name]=hashlib.sha256(s['data'].__getstate__()).hexdigest()
        for phase in WINDOWS:
            a=tasks['T0_PRIMARY_ONLY']['windows'][phase]['truth'];b=tasks['T1_FULL_CONTROL']['windows'][phase]['truth']
            if a.get('samples') and a['samples']==b.get('samples'):
                comparison[phase]=dict(samples=a['samples'],JI18_change_percent=100*(b['JI18']/a['JI18']-1),
                    force_JI_change_percent=100*(b['JI_force']/a['JI_force']-1),moment_JI_change_percent=100*(b['JI_moment_weighted']/a['JI_moment_weighted']-1),
                    torque_rate_change_percent=100*(b['torque_rate_component_RMS_Nm_s']/a['torque_rate_component_RMS_Nm_s']-1),
                    position_RMSE_change_m=b['position_RMSE_m']-a['position_RMSE_m'],
                    Common_force_RMS_change_N=b['Common_force_error_norm_RMS_N']-a['Common_force_error_norm_RMS_N'],
                    Common_moment_RMS_change_Nm=b['Common_moment_error_norm_RMS_Nm']-a['Common_moment_error_norm_RMS_Nm'])
        complete=all(v['summary']['completed'] for v in tasks.values()) and len(set(matched.values()))==1
        gate(9,complete,'TASK_METRICS.json',status='PASS' if complete else 'ASSESSED_INCOMPLETE')
    historical={}
    if 'transition17' in raw:
        a=load(B3/'T1_FULL_CONTROL/RAW.npz');b=raw['transition17'];n=min(len(a['time']),len(b['time']))
        historical=dict(samples=n,window='same logical8.5–17.080s prefix only',
            errors={key:float(np.max(abs(a[key][:n]-b[key][:n]))) for key in ('payload_pose','applied_torque','hf_raw_jet','modal_reference')},
            no_hypothetical_ungoverned_post_failure_trajectory=True)
    write(OUT/'TASK_METRICS.json',dict(scope='GRASPED_COOPERATIVE_TASK',segments=results,tasks=tasks,comparison=comparison,
        matched_initial_native_sha256=matched,historical_matched_prefix=historical))
    write(OUT/'COMMON_INTERNAL_METRICS.json',dict(segments={name:dict(observer=v['metrics']['observer'],independent_weld_truth=v['metrics']['truth']) for name,v in results.items()},
        comparison=comparison,contact_dimension=18,internal_kernel_dimension=12,moment_weight=WEIGHT,
        definition='.5dt sum((P_I F)^2 with force weight1, moment WEIGHT); G6x18 about true payloadCOM; each contact at ownEEF',
        no_REF1_or_governor_only_attribution=True))
    write(OUT/'EXECUTION_COST_METRICS.json',dict(segments={name:dict(governor=v['metrics']['governor'],execution={key:value for key,value in v['metrics']['truth'].items()
        if key.startswith(('torque','local_compute','python_full_tick','communication','actual_100','packet','reference'))}) for name,v in results.items()},
        comparison=comparison,historical_matched_prefix=historical,hard_realtime_1kHz_claim=False))
    return raw,results,tasks,comparison


if __name__=='__main__':run()
