"""Frozen Observer metrics, finite factorial contrasts and performance selection."""
import json
from pathlib import Path
import numpy as np
from developsuit.p4_s3b.common import write
from developsuit.p8_a3.run import csv_write,W,FORCE,MOMENT
from developsuit.p8_a6.analyze import metrics,load,rms
from developsuit.p8_a6.full_evaluate import WINDOWS
from .run import ROOT,OUT,A7,A6,STATES,ROUND1,sha


def mech(z):
    r=z['exec_REF_relative_reference_jet'];error=z['exec_REF_relative_error_jet']
    m=dict(virtual_translation_RMS_m=rms(z['hf_x'][:,:,:3]),virtual_rotation_RMS_rad=rms(z['hf_x'][:,:,3:]),
        relative_reference_translation_RMS_m=rms(r[:,0,:3]),relative_reference_rotation_RMS_rad=rms(r[:,0,3:]),
        relative_error_translation_RMS_m=rms(error[:,0,:3]),relative_error_rotation_RMS_rad=rms(error[:,0,3:]),
        relative_velocity_error_axis_RMS=np.sqrt(np.mean(error[:,1]**2,axis=0)),
        feedforward_axis_RMS=np.sqrt(np.mean(z['exec_REF_relative_feedforward']**2,axis=0)),
        position_feedback_axis_RMS=np.sqrt(np.mean(z['exec_REF_relative_position_feedback']**2,axis=0)),
        velocity_feedback_axis_RMS=np.sqrt(np.mean(z['exec_REF_relative_velocity_feedback']**2,axis=0)),
        force_before_axis_RMS=np.sqrt(np.mean(z['exec_force_input_before_multiplier']**2,axis=(0,1))),
        force_after_axis_RMS=np.sqrt(np.mean(z['exec_force_input_after_multiplier']**2,axis=(0,1))),
        lifecycle_gamma_range=[float(z['exec_lifecycle_gamma'].min()),float(z['exec_lifecycle_gamma'].max())],
        nonlinear_edge_fraction=float(np.mean(z['hf_nonlinear_edge_active'])),
        position_limit_fraction=float(np.mean(z['hf_position_hit'])),velocity_limit_fraction=float(np.mean(z['hf_velocity_hit'])),
        interface_self_RMS_Nm=rms(z['exec_admittance_tau_self']),RBF_RMS_Nm=rms(z['exec_rbf_tau_E']))
    return m


def round_metrics(out,round_name):
    folder=out/round_name
    if not (folder/'RUN_SUMMARIES.json').exists():return {},{},{}
    cfg=json.loads((folder/'CONFIGS.json').read_text());summaries=json.loads((folder/'RUN_SUMMARIES.json').read_text())
    arrays={key:load(folder/'branches'/key/'RAW.npz') for key in summaries}
    center={s:load(out/'round1/branches'/s/'C0/RAW.npz') for s in STATES}
    results={};rows=[]
    for name,theta in cfg.items():
        row=dict(config=name,g_F=theta[0],k_P=theta[1],k_D=theta[2]);parts={};eligible=True
        for state,short in zip(STATES,('Circle','Disturbance')):
            key=state+'/'+name
            if key not in arrays:eligible=False;continue
            z=arrays[key];n=min(len(z.get('time',[])),len(center[state]['time']))
            if not n:eligible=False;parts[state]=dict(samples=0);continue
            m,b=metrics(z,n),metrics(center[state],n)
            parts[state]=dict(metrics=m,center_same_prefix=b,ratio=m['JI']/b['JI'],mechanism=mech({k:v[:n] for k,v in z.items()}),
                              samples=n,completed=summaries[key]['completed'])
            eligible &= bool(summaries[key]['completed'] and n==2000 and m['joint_tolerance_fraction']==1.)
            for k in ('JI','internal_force_RMS_N','internal_moment_RMS_Nm','internal_force_peak_N','internal_moment_peak_Nm',
                      'position_RMSE_m','orientation_RMSE_rad','position_peak_m','orientation_peak_rad','joint_tolerance_fraction',
                      'torque_RMS_Nm','torque_rate_RMS_Nm_s','torque_rate_peak_Nm_s'):
                row[short+'_'+k]=m[k]
            row.update({short+'_JI_ratio':m['JI']/b['JI'],short+'_JI_change_percent':100*(m['JI']/b['JI']-1),
                        short+'_samples':n,short+'_completed':summaries[key]['completed']})
        L=.5*sum(p['ratio'] for p in parts.values()) if len(parts)==2 and all('ratio' in p for p in parts.values()) else None
        row.update(L=L,eligible=eligible);rows.append(row)
        results[name]=dict(theta=theta,L=L,eligible=eligible,states=parts)
    write(folder/'METRICS.json',results);csv_write(out/(round_name.upper()+'_RESULTS.csv'),rows)
    csv_write(out/(round_name.upper()+'_CONFIGS.csv'),[dict(config=n,g_F=t[0],k_P=t[1],k_D=t[2]) for n,t in cfg.items()])
    return results,arrays,summaries


def factorial(out,results):
    corners=[n for n in ROUND1 if n!='C0']
    if any(n not in results or not results[n]['eligible'] for n in corners):
        write(out/'ROUND1_FACTORIAL.json',dict(complete=False,reason='incomplete/unsafe/task-ineligible corners; no saturated contrast inference'));return
    signs=np.array([[1 if v==hi else -1 for v,hi in zip(ROUND1[n],(1.4,1.5,1.5))] for n in corners])
    targets={'L':np.array([results[n]['L'] for n in corners])}
    for state in STATES:targets[state]=np.array([results[n]['states'][state]['ratio'] for n in corners])
    effects={};rows=[]
    for title,ids in (('g_F',(0,)),('k_P',(1,)),('k_D',(2,)),('g_F*k_P',(0,1)),('g_F*k_D',(0,2)),('k_P*k_D',(1,2)),('g_F*k_P*k_D',(0,1,2))):
        contrast=np.prod(signs[:,ids],axis=1);effects[title]={}
        for label,y in targets.items():
            beta=float(np.mean(y*contrast));effects[title][label]=dict(beta=beta,effect_high_minus_low=2*beta)
            rows.append(dict(term=title,target=label,beta=beta,effect=2*beta))
    write(out/'ROUND1_FACTORIAL.json',dict(complete=True,levels='coded -1/+1',effects=effects,
        convention='beta=mean(y*product(signs)); effect=2beta. Pair effect is one-half difference of conditional main effects.',
        note='8 deterministic corners, no replicates/no significance inference. C0=(1,1,1) is reference, not arithmetic midpoint(1.05,1.05,1.05). No true dynamics model is fitted.'))
    csv_write(out/'ROUND1_EFFECTS.csv',rows)
    lines=['# 第一轮全因子效应与交互','',
           '|项|双场景L效应|Circle归一化JI效应|Disturbance归一化JI效应|','|---|---:|---:|---:|']
    for term,e in effects.items():lines.append('|'+term+'|'+'|'.join(f'{e[k]["effect_high_minus_low"]:+.8f}' for k in ('L',*STATES))+'|')
    lines.extend(['','负值表示高水平在对应对比中降低目标。交互用2β约定；具体条件效应仍需逐对看，不能当作刚性闭链动力学模型或统计显著性。',
        'C0并非各高低水平的严格算术中点，不能用它与截距的差直接认定曲率。'])
    (out/'ROUND1_INTERACTIONS.md').write_text('\n'.join(lines)+'\n')


def select(results):
    eligible=[(name,r) for name,r in results.items() if r['eligible'] and r['L'] is not None]
    if not eligible:return None
    lowest=min(r['L'] for _,r in eligible)
    near=[(n,r) for n,r in eligible if r['L']<=lowest+5e-4]
    def key(item):
        name,r=item;both=all(v['ratio']<1 for v in r['states'].values())
        tracking=max(v['metrics'][q]/v['center_same_prefix'][q] for v in r['states'].values() for q in ('position_RMSE_m','orientation_RMSE_rad'))
        return (not both,tracking,r['L'])
    return min(near,key=key)


def windows(path):
    z=load(path);result={}
    if not len(z.get('time',[])):return z,{name:dict(samples=0) for name,_,_ in WINDOWS}
    for name,lo,hi in WINDOWS:
        mask=(z['global_index']>=lo)&(z['global_index']<hi);result[name]=metrics({k:v[mask] for k,v in z.items()})
    return z,result


def analyze(out=OUT,*,make_reports=True):
    out=Path(out);all_results={};all_arrays={};summaries={}
    for round_name in ('round1','round2'):
        r,z,s=round_metrics(out,round_name);all_results.update(r);all_arrays.update(z);summaries.update({round_name+'/'+k:v for k,v in s.items()})
    if (out/'round1/METRICS.json').exists():factorial(out,json.loads((out/'round1/METRICS.json').read_text()))
    choice=select(all_results);write(out/'CURRENT_SELECTION.json',dict(config=choice[0],**{k:v for k,v in choice[1].items() if k!='states'}) if choice else {})
    write(out/'SHORT_WINDOW_METRICS.json',all_results)
    full_paths={'G1_ONLY':A7/'full36/G1_ONLY_FULL36/active/RAW.npz','C0':out/'full36/C0_REPLAY_FULL36/active/RAW.npz'}
    best=out/'full36/OPTIMIZED_FULL36/active/RAW.npz'
    if best.exists():full_paths['OPTIMIZED']=best
    full={};native_arrays={}
    for name,path in full_paths.items():native_arrays[name],full[name]=windows(path)
    held={};held_arrays={}
    for name in ('G1_ONLY','C0','OPTIMIZED'):
        path=out/'full36'/('HELDOUT_'+name)/'active/RAW.npz'
        if path.exists():held_arrays[name],held[name]=windows(path)
    write(out/'FULL36_METRICS.json',full);write(out/'HELDOUT_METRICS.json',held)
    for label,values in (('FULL36_COMPARISON',full),('HELDOUT_COMPARISON',held)):
        rows=[]
        for method,phases in values.items():
            for phase,m in phases.items():
                row=dict(method=method,phase=phase,**{k:m.get(k) for k in ('samples','JI','internal_force_RMS_N','internal_moment_RMS_Nm',
                    'position_RMSE_m','orientation_RMSE_rad','position_peak_m','orientation_peak_rad','joint_tolerance_fraction','torque_RMS_Nm','torque_rate_RMS_Nm_s','torque_rate_peak_Nm_s')})
                if phase in values.get('C0',{}) and m.get('samples')==values['C0'][phase].get('samples') and m.get('samples'):
                    row['JI_vs_C0_percent']=100*(m['JI']/values['C0'][phase]['JI']-1)
                if phase in values.get('G1_ONLY',{}) and m.get('samples')==values['G1_ONLY'][phase].get('samples') and m.get('samples'):
                    row['JI_vs_G1_percent']=100*(m['JI']/values['G1_ONLY'][phase]['JI']-1)
                rows.append(row)
        csv_write(out/(label+'.csv'),rows)
    write(out/'PHYSICAL_INTERNAL_METRICS.json',dict(weight_factor=W,quadratic_weights=W**2,primary='formal Physical Observer; weld offline cross-check',
        short=all_results,native=full,heldout=held))
    write(out/'PAYLOAD_TRACKING_METRICS.json',dict(short={n:{s:{k:v for k,v in p.get('metrics',{}).items() if k.startswith(('position_','orientation_','error_','Common_')) or k=='joint_tolerance_fraction'} for s,p in r['states'].items()} for n,r in all_results.items()},native=full,heldout=held))
    native_summary={}
    for path in (out/'full36').glob('*/SUMMARY.json'):native_summary[path.parent.name]=json.loads(path.read_text())
    write(out/'SAFETY_EVENTS.json',dict(short=summaries,native=native_summary,
        real_steps=sum(v['physical_steps'] for v in summaries.values())+sum(v['physical_steps'] for v in native_summary.values()),
        no_torque_rate_selection=True,no_extra_soft_gate=True,no_failed_run_tuning=True))
    print('SHORT',[(n,round(r['L'],8) if r['L'] is not None else None,r['eligible']) for n,r in all_results.items()],flush=True)
    if choice:print('CURRENT',choice[0],choice[1]['theta'],choice[1]['L'],flush=True)
    if make_reports:
        from .report import report
        report(out,all_results,full,held,choice)
        from .plots import plots
        plots(out,all_results,native_arrays,held_arrays)
    return all_results,full,held

if __name__=='__main__':analyze()
