"""One Observer-based full-12D evaluator; weld is an offline cross-check."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from developsuit.p4_s3b.common import write
from developsuit.p8_a3.run import W,FORCE,MOMENT,csv_write
from developsuit.p8_a5.analyze import metrics as archived_metrics,load,rms
from .run import OUT,ROOT,STATES,CONFIGS


def metrics(z,n=None):
    n=min(n or len(z.get('time',[])),len(z.get('time',[])))
    if not n:return dict(samples=0)
    q={k:v[:n] for k,v in z.items()}
    formal=dict(q,F_I_weld=q['F_I_est'])
    m=archived_metrics(formal)
    m.update(JI_source='formal packet-only Physical Contact-Wrench Observer',
        JI_weld_crosscheck=float(.0005*np.sum((q['F_I_weld']*W)**2)),
        observer_internal_weld_axis_RMS=np.sqrt(np.mean((q['F_I_est']-q['F_I_weld'])**2,axis=0)).tolist(),
        JI_six_direction=np.asarray(m['JI_per_component']).reshape(2,6).sum(axis=0).tolist(),
        Common_observer_wrench_error_axis_RMS=np.sqrt(np.mean((q['Common_est']-q['Common_desired'])**2,axis=0)).tolist(),
        Common_weld_crosscheck_error_axis_RMS=np.sqrt(np.mean((q['Common_weld']-q['Common_desired'])**2,axis=0)).tolist(),
        mapping_original_linear_axis_RMS=np.sqrt(np.mean(q['exec_mapping_error_original'][:,:,:3]**2,axis=0)).tolist(),
        mapping_original_linear_axis_peak=np.max(abs(q['exec_mapping_error_original'][:,:,:3]),axis=0).tolist(),
        mapping_executed_linear_axis_RMS=np.sqrt(np.mean(q['exec_mapping_error_executed'][:,:,:3]**2,axis=0)).tolist(),
        mapping_common_axis_RMS=np.sqrt(np.mean(q['exec_mapping_error_common']**2,axis=0)).tolist(),
        mapping_relative_axis_RMS=np.sqrt(np.mean(q['exec_mapping_error_relative']**2,axis=0)).tolist(),
        executed_acceleration_axis_RMS=np.sqrt(np.mean(q['exec_a_eef_self']**2,axis=0)).tolist(),
        qdd_axis_RMS=np.sqrt(np.mean(q['exec_qdd_star']**2,axis=0)).tolist(),
        Jacobian_acceleration_residual_RMS=rms(q['exec_task_accel_reconstruction_residual']),
        self_inertia_tau_RMS_Nm=rms(q['exec_tau_self']),
        relative_interface_tau_RMS_Nm=rms(q['exec_admittance_tau_self']),
        relative_interface_acceleration_RMS=rms(q['exec_reference_acceleration_correction']))
    # Relative orientation must be R_E0^T R_E1: the world-left product used
    # in an older diagnostic also changes under a common payload rotation.
    eef=q['actual_eef_pose']
    r0=Rotation.from_quat(eef[:,0,[4,5,6,3]]);r1=Rotation.from_quat(eef[:,1,[4,5,6,3]])
    relative=r0.inv()*r1
    m['relative_rotation_change_RMS_rad']=rms((relative[0].inv()*relative).as_rotvec())
    m['relative_rotation_definition']='R_E0.T R_E1, expressed in EEF0; changes from first sample; common rotation invariant'
    m['internal_component_peak']=np.max(abs(q['F_I_est']),axis=0).tolist()
    for label,key in (('linear',slice(0,3)),('angular',slice(3,6))):
        m['EEF_'+label+'_velocity_axis_RMS']=np.sqrt(np.mean(q['actual_eef_twist'][:,:,key]**2,axis=0)).tolist()
        m['EEF_'+label+'_speed_peak']=float(np.max(np.linalg.norm(q['actual_eef_twist'][:,:,key],axis=2)))
    if 'exec_REF_relative_error_jet' in q:
        m.update(REF_relative_error_axis_RMS=np.sqrt(np.mean(q['exec_REF_relative_error_jet']**2,axis=0)).tolist(),
            REF_common_acceleration_peak=float(np.max(abs(q['exec_reference_acceleration_correction'].sum(axis=1)/np.sqrt(2)))),
            REF_packet_age_range_s=[float(q['exec_coord_age_s'].min()),float(q['exec_coord_age_s'].max())])
    return m


def analyze(out=OUT):
    out=Path(out);summaries=json.loads((out/'RUN_SUMMARIES.json').read_text())
    arrays={k:load(out/'branches'/s['state']/s['config']/'RAW.npz') for k,s in summaries.items()}
    values={k:metrics(z) for k,z in arrays.items()};comparison={}
    for key,z in arrays.items():
        state,name=key.split('/');h=arrays[state+'/H0'];n=min(len(z.get('time',[])),len(h.get('time',[])))
        if not n:comparison[key]=dict(samples=0,JI_change_percent=None);continue
        v,b=metrics(z,n),metrics(h,n)
        comparison[key]=dict(samples=n,duration_s=n*.001,full_2s=bool(n==2000 and summaries[key]['completed']),
            metrics=v,H0_equal_prefix=b,JI_change_percent=100*(v['JI']/b['JI']-1),
            weld_JI_change_percent=100*(v['JI_weld_crosscheck']/b['JI_weld_crosscheck']-1),
            torque_rate_change_percent=100*(v['torque_rate_RMS_Nm_s']/b['torque_rate_RMS_Nm_s']-1),
            trajectory_difference={k:dict(RMS=rms(z[k][:n]-h[k][:n]),peak=float(np.max(abs(z[k][:n]-h[k][:n])))) for k in
                ('exec_P','exec_nominal_self','exec_tau_self','exec_rbf_tau_E','exec_qdd_star','exec_a_eef_self','tau_actual')})
    write(out/'ALL_METRICS.json',values);write(out/'EQUAL_PREFIX_COMPARISONS.json',comparison)
    write(out/'PHYSICAL_INTERNAL_METRICS.json',dict(source='formal Physical Contact-Wrench Observer; MuJoCo weld offline only',
        weight_factor=W,quadratic_weights=W**2,branches={k:{x:v for x,v in m.items() if x.startswith(('JI','internal_','observer_'))} for k,m in values.items()},comparisons=comparison))
    write(out/'PAYLOAD_TRACKING_METRICS.json',{k:{x:v for x,v in m.items() if x.startswith(('position_','orientation_','error_','Common_','relative_')) or x=='joint_tolerance_fraction'} for k,m in values.items()})
    write(out/'TORQUE_AND_EXECUTION_METRICS.json',{k:{x:v for x,v in m.items() if x.startswith(('torque_','request_','generalized_','Primary_','nominal_','RBF_','self_','relative_interface_','executed_','qdd_','Jacobian_','REF_','mapping_','EEF_'))} for k,m in values.items()})
    rows=[]
    for name in CONFIGS:
        row=dict(config=name)
        for state,label in zip(STATES,('Circle','Disturbance')):
            key=state+'/'+name;m=values[key];c=comparison[key];s=summaries[key]
            for k in ('JI','JI_weld_crosscheck','internal_force_RMS_N','internal_moment_RMS_Nm','position_RMSE_m',
                      'orientation_RMSE_rad','joint_tolerance_fraction','torque_RMS_Nm','torque_rate_RMS_Nm_s','torque_rate_peak_Nm_s','torque_peak_Nm'):
                row[label+'_'+k]=m.get(k)
            row.update({label+'_JI_change_percent':c.get('JI_change_percent'),label+'_torque_rate_change_percent':c.get('torque_rate_change_percent'),
                label+'_observed_samples':m.get('samples',0),label+'_compared_samples':c['samples'],label+'_completed':s['completed'],label+'_failure':s['failure'] and s['failure']['error']})
        rows.append(row)
    csv_write(out/'MATCHED_RESULTS.csv',rows)
    interaction={}
    for state in STATES:
        ms={n:values[state+'/'+n] for n in CONFIGS}
        if all(m.get('samples')==2000 for m in ms.values()):
            interaction[state]={k:ms['G1+REF1'][k]-ms['G1'][k]-ms['REF1'][k]+ms['H0'][k] for k in ('JI','position_RMSE_m','orientation_RMSE_rad','torque_rate_RMS_Nm_s')}
    write(out/'INTERACTION.json',dict(definition='combination - G1 - REF1 + H0; descriptive non-additivity',values=interaction))
    from .diagnostics import reference_diagnostics
    reference_diagnostics(out,arrays)
    write(out/'SAFETY_EVENTS.json',dict(physical_steps=sum(s['physical_steps'] for s in summaries.values()),
        completed=sum(s['completed'] for s in summaries.values()),branches=summaries,no_small_extra_torque_gate=True,performance_tolerance_not_stop=True))
    # Selection is recorded after inspecting both absolute and relative costs.
    from .report import reports
    reports(out,arrays,values,comparison,summaries)
    from .plots import plots
    plots(out,arrays)
    print('OFFLINE METRICS',flush=True)
    for row in rows:print(row,flush=True)

if __name__=='__main__':analyze()
