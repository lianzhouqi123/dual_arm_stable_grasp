"""One n3 physical evaluator, distinct task/structure/effect classifications."""
from .common import *

WINDOWS={'grasp_phase':(8.5,36.),'Circle':(17.,25.),'Disturbance':(26.,32.),'Recovery':(32.,36.)}


def norm_rms(x):return np.sqrt(np.mean(np.sum(np.asarray(x)**2,axis=-1),axis=0))


def metrics(z):
    if not len(z.get('time',[])):return dict(samples=0)
    fi=z['Physical_Internal18'];force=fi[:,:,:3];moment=fi[:,:,3:];error=z['object_error'];ce=z['Physical_Common_error']
    W=np.tile([1,1,1,WEIGHT,WEIGHT,WEIGHT],3)
    tau=z['applied_torque'];rate=z['torque_rate'];pos=np.linalg.norm(error[:,:3],axis=1);ori=np.linalg.norm(error[:,3:],axis=1)
    p=hf_parameters();bound_p=z['reference_interval_position'];bound_v=z['reference_interval_velocity']
    return dict(samples=len(pos),duration_s=len(pos)*DT,position_RMSE_m=float(np.sqrt(np.mean(pos**2))),position_peak_m=float(pos.max()),
        orientation_RMSE_rad=float(np.sqrt(np.mean(ori**2))),orientation_peak_rad=float(ori.max()),
        task_tolerance_fraction=float(np.mean((pos<=.003)&(ori<=np.deg2rad(2)))),final_error=error[-1],
        JI18=float(.5*DT*np.sum((fi.reshape(-1,18)*W)**2)),JI_force=float(.5*DT*np.sum(force**2)),JI_moment_weighted=float(.5*DT*WEIGHT**2*np.sum(moment**2)),
        Internal_force_norm_RMS_per_arm_N=norm_rms(force),Internal_moment_norm_RMS_per_arm_Nm=norm_rms(moment),
        Internal_force_component_peak_N=np.max(abs(force),axis=(0,2)),Internal_moment_component_peak_Nm=np.max(abs(moment),axis=(0,2)),
        Common_force_error_norm_RMS_N=float(norm_rms(ce[:,:3])),Common_moment_error_norm_RMS_Nm=float(norm_rms(ce[:,3:])),
        Common_error_axis_RMS=np.sqrt(np.mean(ce**2,axis=0)),Common_error_axis_peak=np.max(abs(ce),axis=0),
        Common_stitched_error_axis_RMS=np.sqrt(np.mean(z['Physical_Common_error_stitched']**2,axis=0)),
        torque_RMS_per_arm_Nm=np.sqrt(np.mean(tau**2,axis=(0,2))),torque_peak_per_arm_Nm=np.max(abs(tau),axis=(0,2)),
        torque_rate_RMS_per_arm_Nm_s=np.sqrt(np.mean(rate**2,axis=(0,2))),torque_rate_peak_per_arm_Nm_s=np.max(abs(rate),axis=(0,2)),
        torque_component_RMS_Nm=float(np.sqrt(np.mean(tau**2))),torque_rate_component_RMS_Nm_s=float(np.sqrt(np.mean(rate**2))),
        request_applied_error=float(np.max(abs(z['requested_torque']-tau))),
        EEF_Common_linear_component_peak=float(np.max(abs(z['actual_stitched_EEF_Common'][:,:3]))),
        EEF_Common_angular_component_peak=float(np.max(abs(z['actual_stitched_EEF_Common'][:,3:]))),
        full_coordinated_Common_peak=float(np.max(abs(z['full_coordinated_EEF_Common']))),
        reference_position_ratio=float(np.max(bound_p/p.displacement)) if bound_p.size else 0.,
        reference_velocity_ratio=float(np.max(bound_v/p.velocity)) if bound_v.size else 0.,reference_intervals_passed=bool(z['reference_bounds_valid'].all()),
        actual_transition_ticks=int(np.sum(z['transition_active'].any(axis=1))),
        finite=bool(z['post_finite'].all()),weld_all=bool(z['weld_active'].all()),solver_warnings=int(z['warning_count'].max()),
        near_saturation_samples=int(np.sum(np.max(abs(tau),axis=(1,2))>=78.4)),
        ideal_support_zero=bool(not z['payload_qfrc_applied'].any() and not z['payload_xfrc_applied'].any() and not z['support_contact_count'].any()),
        payload_balance_axis_RMS=np.sqrt(np.mean(z['payload_balance_error']**2,axis=0)),
        observer_weld_force_component_RMS=float(np.sqrt(np.mean(z['observer_weld_error'][:,:,:3]**2))),
        observer_weld_moment_component_RMS=float(np.sqrt(np.mean(z['observer_weld_error'][:,:,3:]**2))),
        RBF_weights_final_norm=z['RBF_weight_norm'][-1],HF_reference_position_axis_peak=np.max(abs(z['hf_interface_reference_jet'][:,:,0]),axis=(0,1)),
        HF_raw_position_axis_peak=np.max(abs(z['hf_raw_jet'][:,:,0]),axis=(0,1)),
        relative_mode_position_RMS=np.sqrt(np.mean(z['modal_error'][:,0]**2,axis=0)),relative_mode_velocity_RMS=np.sqrt(np.mean(z['modal_error'][:,1]**2,axis=0)),
        packet_age_range=[float(z['packet_age_s'].min()),float(z['packet_age_s'].max())],
        feedback_measurement_age_range=[float(z['measurement_feedback_age'].min()),float(z['measurement_feedback_age'].max())],
        communication_deliveries=int(z['communication_deliveries'].sum()),communication_bytes=int(z['communication_bytes'].sum()),
        actual_100Hz_epochs=int(np.sum(z['communication_deliveries']>0)),local_update_counts=z['local_RBF_update_counts'][-1]-z['local_RBF_update_counts'][0]+1,
        local_compute_mean_s=np.mean(z['local_compute_s'],axis=0),local_compute_peak_s=np.max(z['local_compute_s'],axis=0),
        python_full_tick_mean_s=float(z['python_full_tick_s'].mean()),python_full_tick_peak_s=float(z['python_full_tick_s'].max()),
        hard_realtime_1kHz_claim=False)


def classification(gates):
    g=gates['gates']
    if not g['G1']['passed']:return 'G2B2-N2-REGRESSION-FAIL'
    if any(g[f'G{i}']['status']=='FAIL' for i in range(2,7)):return 'G2B2-N3-STRUCTURE-FAIL'
    if g['G7']['status']=='FAIL':return 'G2B2-REFERENCE-TRANSITION-FAIL'
    if g['G8']['status']=='FAIL':return 'G2B2-N3-STATIC-FAIL'
    if g['G9']['status']=='FAIL':return 'G2B2-N3-SHORT-MOTION-FAIL'
    if g['G10']['status']=='FAIL':return 'G2B2-N3-TASK-TRACKING-FAIL'
    if g['G10']['passed'] and g['G11']['passed']:return 'G2B2-N3-TASK-AND-REF1-EFFECT-QUALIFIED'
    if g['G10']['passed']:return 'G2B2-N3-TASK-QUALIFIED'
    if g['G8']['passed'] and g['G9']['passed']:return 'G2B2-N3-SHORT-LOOP-QUALIFIED'
    return 'G2B2-N3-STRUCTURE-QUALIFIED'


def set_gate(name,passed,evidence,status=None):
    gates=json.loads((OUT/'GATE_RESULTS.json').read_text())
    gates['gates'][name]=dict(passed=bool(passed),status=status or ('PASS' if passed else 'FAIL'),evidence=evidence)
    gates['classification']=classification(gates)
    write(OUT/'GATE_RESULTS.json',gates)


def mark_reference_failure(summary):
    if summary.get('failure') and 'REFERENCE_TRANSITION' in summary['failure']['error']:
        set_gate('G7',False,summary['failure'])


def static_gate():
    z=load(OUT/'N3_STATIC_500MS.npz');s=json.loads((OUT/'static/SUMMARY.json').read_text());m=metrics(z)
    n=min(100,len(z.get('time',[])))
    balance=float(np.mean(z['Physical_Common'][-n:,2])) if n else None
    weight=float(np.sum([.25*9.81]))
    support_valid=bool(n and m['ideal_support_zero'] and abs(balance-weight)<=.25)
    passed=bool(s['completed'] and m.get('samples')==500 and support_valid and m['task_tolerance_fraction']==1 and m['reference_intervals_passed'])
    write(OUT/'STATIC_METRICS.json',dict(summary=s,metrics=m,physical_support=dict(last_mean_vertical_contact_N=balance,gravity_N=weight,
        actual_ideal_support_zero=m.get('ideal_support_zero'),balance_pass=support_valid),passed=passed))
    mark_reference_failure(s);set_gate('G8',passed,'STATIC_METRICS.json')
    print('STATIC GATE',passed,'balance',balance,'weight',weight,'failure',s['failure'],flush=True)


def short_gate():
    z=load(OUT/'N3_SHORT_2S.npz');s=json.loads((OUT/'short/SUMMARY.json').read_text());m=metrics(z)
    passed=bool(s['completed'] and m.get('samples')==2000 and m['task_tolerance_fraction']==1 and m['reference_intervals_passed'] and m['ideal_support_zero'])
    write(OUT/'SHORT_METRICS.json',dict(summary=s,metrics=m,passed=passed))
    mark_reference_failure(s);set_gate('G9',passed,'SHORT_METRICS.json')
    print('SHORT GATE',passed,'failure',s['failure'],flush=True)


def task_gates():
    results={}
    for label in ('T0_PRIMARY_ONLY','T1_FULL_CONTROL'):
        folder=OUT/'tasks'/label
        if not (folder/'SUMMARY.json').exists():continue
        z=load(folder/'RAW.npz');s=json.loads((folder/'SUMMARY.json').read_text());values={}
        for phase,(lo,hi) in WINDOWS.items():
            mask=(z.get('task_time',np.array([]))>=lo-1e-9)&(z.get('task_time',np.array([]))<hi-1e-9)
            values[phase]=metrics({k:v[mask] for k,v in z.items()})
        results[label]=dict(summary=s,windows=values)
        if label=='T1_FULL_CONTROL':
            m=values['grasp_phase'];passed=bool(s['completed'] and m.get('samples')==27500 and m['task_tolerance_fraction']==1 and m['reference_intervals_passed'] and m['ideal_support_zero'])
            mark_reference_failure(s);set_gate('G10',passed,'N3_TASK_METRICS.json')
    comparison={}
    if len(results)==2:
        for phase in WINDOWS:
            t0=results['T0_PRIMARY_ONLY']['windows'][phase];t1=results['T1_FULL_CONTROL']['windows'][phase]
            if t0.get('samples') and t1.get('samples') and t0['samples']==t1['samples']:
                comparison[phase]=dict(samples=t0['samples'],JI18_change_percent=100*(t1['JI18']/t0['JI18']-1),
                    position_RMSE_difference_m=t1['position_RMSE_m']-t0['position_RMSE_m'],torque_rate_change_percent=100*(t1['torque_rate_component_RMS_Nm_s']/t0['torque_rate_component_RMS_Nm_s']-1))
        complete=all(v['summary']['completed'] for v in results.values())
        benefit=complete and comparison.get('grasp_phase',{}).get('JI18_change_percent',0)<0
        set_gate('G11',benefit,dict(comparison=complete,measured_internal_benefit=benefit),status='PASS' if benefit else 'ASSESSED_NO_BENEFIT' if complete else 'INCOMPLETE')
    write(OUT/'N3_TASK_METRICS.json',dict(scope='GRASP_PHASE_TASK_VALIDATION',tasks=results,comparison=comparison,
        actual_P8A8_windows=WINDOWS,comparison_note='same N3 geometry only; never compare18D total directly against old n2 JI208.622338'))
    write(OUT/'N3_PHYSICAL_INTERNAL_METRICS.json',dict(weight=WEIGHT,definition='.5*dt*sum18(W*P_I*F_contact_completed)^2, world axes at ownEEF; G about actualCOM',
        tasks=results,comparison=comparison))


if __name__=='__main__':task_gates()
