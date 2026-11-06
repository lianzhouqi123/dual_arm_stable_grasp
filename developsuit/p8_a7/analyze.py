"""One frozen Observer full12D metric evaluator for native and matched histories."""
import json
from pathlib import Path
import numpy as np
from developsuit.p4_s3b.common import write
from developsuit.p8_a3.run import csv_write,W
from developsuit.p8_a6.analyze import metrics,load,rms
from developsuit.p8_a6.full_evaluate import WINDOWS
from .run import ROOT,OUT,A6,STATES,sha
from .control import CONFIGS


def changes(a,b):
    return {k:100*(a[k]/b[k]-1) if b[k] else None for k in ('JI','internal_force_RMS_N','internal_moment_RMS_Nm',
        'position_RMSE_m','orientation_RMSE_rad','torque_RMS_Nm','torque_rate_RMS_Nm_s','torque_rate_peak_Nm_s')}


def long_values(path):
    z=load(path);values={}
    for label,lo,hi in WINDOWS:
        mask=(z['global_index']>=lo)&(z['global_index']<hi)
        values[label]=metrics({k:v[mask] for k,v in z.items()})
    return z,values


def mechanism(z):
    n=len(z.get('time',[]))
    if not n:return dict(samples=0)
    out=dict(samples=n,admittance_x_axis_RMS=np.sqrt(np.mean(z['hf_x']**2,axis=(0,1))),
        admittance_v_axis_RMS=np.sqrt(np.mean(z['hf_v']**2,axis=(0,1))),
        admittance_a_axis_RMS=np.sqrt(np.mean(z['hf_acceleration']**2,axis=(0,1))),
        contact_residual_axis_RMS=np.sqrt(np.mean(z['hf_residual']**2,axis=(0,1))),
        interface_acceleration_RMS=rms(z['exec_reference_acceleration_correction']),
        interface_tau_RMS_Nm=rms(z['exec_tau_self']-z['exec_nominal_self']),
        interface_qdd_RMS=rms(z['exec_qdd_star']-z['exec_nominal_qdd']),
        RBF_tau_RMS_Nm=rms(z['exec_rbf_tau_E']))
    if 'exec_REF_relative_reference_jet' in z:
        r=z['exec_REF_relative_reference_jet'];a=z['exec_REF_relative_actual_jet'];omega=2*np.pi*2.5
        enabled=bool(z['exec_REF_use_actual_relative_error_feedback'][0])
        reference_part=2*omega*r[:,1]+omega**2*r[:,0]
        actual_part=-2*omega*a[:,1]-omega**2*a[:,0]
        if not enabled:reference_part*=0;actual_part*=0
        sync=(z['global_index']-8500)%10==0
        out.update(reference_jet_axis_RMS=np.sqrt(np.mean(r*r,axis=0)),actual_jet_axis_RMS=np.sqrt(np.mean(a*a,axis=0)),
            relative_error_axis_RMS=np.sqrt(np.mean(z['exec_REF_relative_error_jet']**2,axis=0)),
            feedforward_axis_RMS=np.sqrt(np.mean(z['exec_REF_relative_feedforward']**2,axis=0)),
            reference_restoring_feedback_axis_RMS=np.sqrt(np.mean(reference_part**2,axis=0)),
            actual_state_feedback_axis_RMS=np.sqrt(np.mean(actual_part**2,axis=0)),
            full_feedback_axis_RMS=np.sqrt(np.mean(z['exec_REF_relative_feedback']**2,axis=0)),
            Common_postprojection_peak=float(np.max(abs(z['exec_reference_acceleration_correction'].sum(axis=1)))),
            force_port_enabled=bool(z['exec_REF_use_force_driven_relative_reference'][0]),feedback_enabled=enabled,
            reference_port_peak=float(np.max(abs(r))),feedback_peak=float(np.max(abs(z['exec_REF_relative_feedback']))),
            correction_peak=float(np.max(abs(z['exec_reference_acceleration_correction']))),
            qdd_nominal_difference_peak=float(np.max(abs(z['exec_qdd_star']-z['exec_nominal_qdd']))),
            self_nominal_difference_peak=float(np.max(abs(z['exec_tau_self']-z['exec_nominal_self']))),
            sync_torque_rate_RMS_Nm_s=rms(z['torque_rate_actual'][sync]),nonsync_torque_rate_RMS_Nm_s=rms(z['torque_rate_actual'][~sync]))
        if not out['force_port_enabled'] and out['feedback_enabled']:
            from .prediction import audit
            out['actual_state_prediction_audit']=audit(z)
    return out


def analyze(out=OUT,*,reports=True):
    out=Path(out);long_arrays={};long_metrics={}
    files={'V0':out/'full36/G1_ONLY_FULL36/active/RAW.npz','V1':A6/'full36/RAW.npz'}
    zero=out/'full36/ZERO_REFERENCE_NATIVE_FULL36/active/RAW.npz'
    if zero.exists():files['V2_NATIVE']=zero
    for name,path in files.items():long_arrays[name],long_metrics[name]=long_values(path)
    full_comparison={phase:dict(V0=long_metrics['V0'][phase],V1=long_metrics['V1'][phase],
        change_percent=changes(long_metrics['V1'][phase],long_metrics['V0'][phase])) for phase,_,_ in WINDOWS}
    if 'V2_NATIVE' in long_metrics:
        for phase,lo,hi in WINDOWS:
            a=long_metrics['V2_NATIVE'][phase]
            n=a.get('samples',0)
            full_comparison[phase].update(V2_NATIVE=a,V2_compared_samples=n)
            if n:
                prefix={}
                for name in ('V0','V1'):
                    z=long_arrays[name];mask=(z['global_index']>=lo)&(z['global_index']<hi)
                    prefix[name]=metrics({k:v[mask][:n] for k,v in z.items()})
                full_comparison[phase].update(V2_vs_V0_percent=changes(a,prefix['V0']),
                                             V1_vs_V2_percent=changes(prefix['V1'],a),native_equal_prefix_metrics=prefix)
    write(out/'FULL36_METRICS.json',long_metrics);write(out/'FULL36_COMPARISON.json',full_comparison)
    rows=[]
    for phase,_,_ in WINDOWS:
        for name,ms in long_metrics.items():
            m=ms[phase];rows.append(dict(phase=phase,config=name,**{k:m.get(k) for k in
                ('samples','JI','JI_weld_crosscheck','internal_force_RMS_N','internal_moment_RMS_Nm','position_RMSE_m','position_peak_m',
                 'orientation_RMSE_rad','orientation_peak_rad','joint_tolerance_fraction','torque_RMS_Nm','torque_rate_RMS_Nm_s','torque_rate_peak_Nm_s','torque_peak_Nm')}))
    csv_write(out/'FULL36_COMPARISON.csv',rows)
    summaries_path=out/'RUN_SUMMARIES.json';arrays={};values={};comparisons={};pairs={};mechanisms={}
    summaries=json.loads(summaries_path.read_text()) if summaries_path.exists() else {}
    rows=[]
    for key,s in summaries.items():
        state,name=key.split('/');z=load(out/'branches'/state/name/'RAW.npz');arrays[key]=z
        values[key]=metrics(z);mechanisms[key]=mechanism(z)
    for key,z in arrays.items():
        state,name=key.split('/');comparisons[key]={}
        for baseline in ('V0','V1'):
            if state+'/'+baseline not in arrays:continue
            h=arrays[state+'/'+baseline];n=min(len(z.get('time',[])),len(h.get('time',[])))
            if not n:comparisons[key][baseline]=dict(samples=0);continue
            comparisons[key][baseline]=dict(samples=n,duration_s=.001*n,
                full_2s=n==2000 and summaries[key]['completed'],change_percent=changes(metrics(z,n),metrics(h,n)))
        m=values[key];row=dict(state=state,config=name,label=CONFIGS[name]['label'],history='PORT_INTERVENTION',
            **{k:m.get(k) for k in ('samples','JI','internal_force_RMS_N','internal_moment_RMS_Nm','position_RMSE_m','orientation_RMSE_rad',
                'joint_tolerance_fraction','torque_RMS_Nm','torque_rate_RMS_Nm_s','torque_rate_peak_Nm_s','torque_peak_Nm')},
            completed=s['completed'],failure=s['failure'] and s['failure']['error'])
        for base in ('V0','V1'):
            comp=comparisons[key].get(base,{})
            row['JI_vs_'+base+'_percent']=comp.get('change_percent',{}).get('JI');row['compared_'+base+'_samples']=comp.get('samples',0)
        rows.append(row)
    for state in STATES:
        pairs[state]={}
        for a,b in (('V1','V2'),('V1','V3'),('V2','V4'),('V3','V4'),('V1','V4')):
            if state+'/'+a not in arrays or state+'/'+b not in arrays:continue
            za,zb=arrays[state+'/'+a],arrays[state+'/'+b];n=min(len(za.get('time',[])),len(zb.get('time',[])))
            if n:pairs[state][a+'_vs_'+b]=dict(samples=n,change_percent=changes(metrics(za,n),metrics(zb,n)),
                JI_difference=metrics(za,n)['JI']-metrics(zb,n)['JI'])
    if rows:csv_write(out/'REF1_ABLATION_RESULTS.csv',rows)
    write(out/'PORT_METRICS.json',values);write(out/'PORT_EQUAL_PREFIX_COMPARISONS.json',comparisons)
    write(out/'MECHANISM_PAIR_COMPARISONS.json',pairs);write(out/'MECHANISM_METRICS.json',mechanisms)
    write(out/'PHYSICAL_INTERNAL_METRICS.json',dict(weight_factor=W,quadratic_weights=W**2,Observer_primary=True,weld_offline_only=True,
        ports={k:{p:v for p,v in m.items() if p.startswith(('JI','internal_','observer_'))} for k,m in values.items()},
        full36={name:{phase:{p:v for p,v in m.items() if p.startswith(('JI','internal_','observer_'))} for phase,m in ms.items()} for name,ms in long_metrics.items()}))
    write(out/'PAYLOAD_TRACKING_METRICS.json',{k:{p:v for p,v in m.items() if p.startswith(('position_','orientation_','error_','Common_')) or p=='joint_tolerance_fraction'} for k,m in values.items()})
    write(out/'TORQUE_AND_EXECUTION_METRICS.json',{k:{p:v for p,v in m.items() if p.startswith(('torque_','nominal_','Primary_','RBF_','self_','relative_','EEF_','qdd_'))} for k,m in values.items()})
    full_summaries={}
    for label in ('G1_ONLY_FULL36','ZERO_REFERENCE_NATIVE_FULL36'):
        p=out/'full36'/label/'SUMMARY.json'
        if p.exists():full_summaries[label]=json.loads(p.read_text())
    smoke=json.loads((out/'DEFAULT_ENTRY_SMOKE.json').read_text())
    write(out/'SAFETY_EVENTS.json',dict(full36=full_summaries,matched=summaries,default_entry_smoke=smoke,
        newly_executed_physical_steps=sum(s['physical_steps'] for s in full_summaries.values())+sum(s['physical_steps'] for s in summaries.values())+sum(s['physical_steps'] for s in smoke.values()),
        reused_A6_physical_steps=36000,no_new_small_torque_gate=True,performance_tolerance_not_stop=True,no_tuning_or_retry=True))
    print('FULL36', {p:{k:round(v,6) if v is not None else None for k,v in a['change_percent'].items()} for p,a in full_comparison.items() if p in ('active','Circle','Disturbance','Recovery')},flush=True)
    for row in rows:print('PORT',row,flush=True)
    if reports:
        from .report import report
        from .plots import plots
        report(out,long_metrics,full_comparison,values,comparisons,pairs,mechanisms,summaries)
        plots(out,long_arrays,arrays)
    return long_metrics,values,pairs

if __name__=='__main__':analyze()
