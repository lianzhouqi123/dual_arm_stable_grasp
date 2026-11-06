"""Uniform frozen Physical evaluation; diagnostics are explicitly named."""
import csv,json
from pathlib import Path
import numpy as np
from developsuit.published_baselines_v2.common import ROOT,DT,write_json
from developsuit.published_baselines_v2.summarize import metrics
from developsuit.published_baselines_v3.summarize import controller_metrics
from .shared_audit import OUT,OLD


def calculate(z,mask,method):
    r=metrics(z,mask);r.update(controller_metrics(z,mask,method))
    rate=z['applied_rate'][mask];start=np.flatnonzero(mask)
    keep=start!=0
    if keep.any():r.update(torque_rate_excluding_run_handover_RMS_Nm_s=float(np.sqrt(np.mean(rate[keep]**2))),
        torque_rate_excluding_run_handover_peak_Nm_s=float(np.max(abs(rate[keep]))))
    pos=np.linalg.norm(z['object_error'][mask,:3],axis=1)*1000
    r.update(position_first_mm=float(pos[0]),position_last_mm=float(pos[-1]))
    n=max(2,len(pos)//4)
    if len(pos)>3:r['position_last_quarter_slope_mm_s']=float(np.polyfit(np.arange(n)*DT,pos[-n:],1)[0])
    if method=='Carriero':
        r.update(servo_velocity_error_RMS_rad_s=float(np.sqrt(np.mean(z['servo_velocity_error'][mask]**2))),
            servo_velocity_command_peak_rad_s=float(abs(z['servo_velocity_command'][mask]).max()),
            servo_kinematic_residual_peak=float(abs(z['servo_kinematic_residual'][mask]).max()),
            servo_measured_twist_identity_residual_peak=float(abs(z['servo_measurement_identity'][mask]).max()),
            servo_reference_linear_velocity_error_RMS_m_s=float(np.sqrt(np.mean(np.sum(z['servo_twist_error'][mask,:,:3]**2,axis=2)))),
            servo_reference_angular_velocity_error_RMS_rad_s=float(np.sqrt(np.mean(np.sum(z['servo_twist_error'][mask,:,3:]**2,axis=2)))),
            servo_saturation_count=int(z['servo_saturated'][mask].sum()),
            requested_torque_peak_Nm=float(abs(z['tau_requested'][mask]).max()))
    else:
        r.update(native_rule_events_arm1=int(z['native_event_condition_triggered'][mask,0].sum()),
                 native_rule_events_arm2=int(z['native_event_condition_triggered'][mask,1].sum()),
                 threshold_min_Nm=float(z['event_threshold'][mask].min()),threshold_max_Nm=float(z['event_threshold'][mask].max()),
                 requested_torque_peak_Nm=float(abs(z['tau_requested'][mask]).max()))
        # A model residual is observable offline, whereas the source's fbar is
        # not a separately known physical input in this adapted closed chain.
        idx=np.flatnonzero(mask&z['local_calculated'][:,0])
        if len(idx)>3:
            xdd=np.gradient(z['actual_object_chart_velocity'][idx],.002,axis=0,edge_order=2)
            effective=z['tau_held'][idx]-z['hbar'][idx]-np.einsum('naij,naj->nai',z['Mbar'][idx],xdd)
            error=z['disturbance_hat'][idx]-effective
            r['DOB_vs_effective_total_residual_RMS_Nm']=float(np.sqrt(np.mean(error[1:-1]**2)))
            r['DOB_true_source_disturbance_error']='N/A: residual includes actual Internal, model mismatch and derivative error'
    return r


def load():
    jobs=[]
    for method,folder,filename in [('Carriero','carriero','trajectory.npz'),('Chen','chen','closed_loop.npz')]:
        for p in sorted((OUT/folder).rglob(filename)):
            if 'source_at_run' in p.parts:continue
            run=json.loads((p.parent/'run_result.json').read_text());z=dict(np.load(p))
            variant=('NEW_ON' if run['compliance'] else 'NEW_OFF') if method=='Carriero' else run['method']
            state=run.get('state') or 'from_zero';scope='continuous' if state=='from_zero' else 'short'
            jobs.append(dict(method=method,state=state,scope=scope,variant=variant,path=p,z=z,run=run,
                events=json.loads((p.parent/'communication_events.json').read_text())))
    return jobs


def main():
    jobs=load();rows=[];summary=[];paired=[]
    for job in jobs:
        method,state,variant,scope=(job[k] for k in ('method','state','variant','scope'))
        z,run,events=(job[k] for k in ('z','run','events'));t=z['time'];start=float(t[0]);end=float(t[-1]+DT)
        windows=[('available',start,end)]
        if scope=='short':windows += [('first50ms',start,start+.05),('first250ms',start,start+.25),('first1s',start,start+1.)] if method=='Carriero' else [('first50ms',start,start+.05),('first250ms',start,start+.25)]
        else:windows += [('active_8_5_10_5',8.5,10.5),('active_8_5_17',8.5,17.),('lift',9.5,14.5),('final_hold',14.5,17.)]
        for name,a,b in windows:
            mask=(t>=a-1e-8)&(t<b-1e-8);complete=mask.sum()==int(round((b-a)/DT))
            row=dict(method=method,variant=variant,state=state,scope=scope,window=name,status='complete' if complete else 'unavailable',
                source_evidence='new full raw timeseries + source snapshots + native state',source_path=str(job['path'].relative_to(ROOT)),
                window_start_s=a,requested_duration_s=b-a,actual_run_duration_s=len(t)*DT,
                source_DOB_qualified=False if method=='Chen' else None,formal36=False,diagnostic=scope=='short' or method=='Chen',
                safety_failure=bool(run['failure']),from_original_zero=scope=='continuous')
            if complete:
                row.update(calculate(z,mask,method));ev=[e for e in events if a-1e-8<=e['stamp']<b-1e-8]
                row.update(window_peer_packets=len(ev),window_peer_payload_bytes=sum(e['payload_bytes'] for e in ev))
                ages=z['communication_age_s'][mask] if method=='Carriero' else z['peer_age_s'][mask]
                ages=ages[ages>=0]
                row.update(peer_age_mean_ms=float(ages.mean()*1000) if len(ages) else None,peer_age_peak_ms=float(ages.max()*1000) if len(ages) else None)
            rows.append(row)
            if name=='available':summary.append(row)
    # Preserve provenance: historical CSV still exists; original full short
    # raw directories do not. No new simulations are attributed to C3.
    for old in csv.DictReader((OLD/'COMPARISON_METRICS.csv').open()):
        if old['method']=='Carriero' and old['candidate']=='C1' and old['variant']=='OFF' and old['window'] in ('available','prefix_250ms'):
            selected={k:float(old[k]) for k in ['position_RMSE_mm','orientation_RMSE_deg','Internal_force_RMS_N','Internal_moment_RMS_Nm','JI','torque_peak_Nm','torque_rate_peak_Nm_s']}
            rows.append(dict(method='Carriero-C3-OLD-LOWER',variant='OLD_OFF',state=old['state'],scope='short',window=old['window'],
                status='retained metric summary only',source_evidence='C3 CSV retained; original full raw unavailable before C4',
                requested_duration_s=old['duration_s'],source_path=str((OLD/'COMPARISON_METRICS.csv').relative_to(ROOT)),**selected))
    for state in ['S1','S2']:
        pairs=[('Carriero','NEW_ON','NEW_OFF'),('Chen','CHEN-EVENT-OPEN-DIAGNOSTIC','CHEN-MOTION-ONLY-DIAGNOSTIC'),('Chen','CHEN-EVENT-OPEN-DIAGNOSTIC','CHEN-NATIVE-EVENT')]
        for method,a,b in pairs:
            aa=next(j for j in jobs if j['method']==method and j['state']==state and j['variant']==a)
            bb=next(j for j in jobs if j['method']==method and j['state']==state and j['variant']==b)
            for n in ([250,1000] if method=='Carriero' else [50,250]):
                za,zb=aa['z'],bb['z'];assert len(za['time'])>=n and len(zb['time'])>=n
                np.testing.assert_array_equal(za['qpos'][0],zb['qpos'][0]);np.testing.assert_array_equal(za['qvel'][0],zb['qvel'][0])
                ma=calculate(za,np.arange(len(za['time']))<n,method);mb=calculate(zb,np.arange(len(zb['time']))<n,method)
                comparisons={k:dict(A=ma[k],B=mb[k],percent_change=100*(ma[k]/mb[k]-1) if mb[k] else None) for k in
                    ['position_RMSE_mm','orientation_RMSE_deg','Internal_force_RMS_N','Internal_moment_RMS_Nm','JI','torque_peak_Nm','torque_rate_RMS_Nm_s']}
                paired.append(dict(method=method,state=state,A=a,B=b,matched_duration_s=n*DT,initial_mechanics_bitwise_equal=True,
                    comparisons=comparisons,applied_tau_difference_peak_Nm=float(abs(za['tau_applied'][:n]-zb['tau_applied'][:n]).max()),
                    Physical_Internal_difference_peak=float(abs(za['F_I_phys'][:n]-zb['F_I_phys'][:n]).max()),
                    payload_position_difference_peak_m=float(np.linalg.norm(za['object_pose'][:n,:3]-zb['object_pose'][:n,:3],axis=1).max())))
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/'COMPARISON_METRICS.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    write_json(OUT/'shared_audit/BRANCH_SUMMARY.json',summary)
    write_json(OUT/'shared_audit/MATCHED_COMPARISONS.json',paired)
    write_json(OUT/'shared_audit/COMPARISON_METRICS.json',rows)
    from .chen_2026.source_audit import gate
    from .chen_2026.configuration import PARAMETERS
    gates=[];directory=OUT/'chen/gate_reconstruction';directory.mkdir(exist_ok=True)
    for j in jobs:
        if j['method']!='Chen' or j['variant']=='CHEN-MOTION-ONLY-DIAGNOSTIC':continue
        r,a=gate(j['z'],PARAMETERS)
        np.savez_compressed(directory/f"{j['state']}_{j['variant']}.npz",**a,
            tau_applied=j['z']['tau_applied'],tau_held=j['z']['tau_held'])
        r.update(state=j['state'],mode=j['variant'],actual_updates_per_arm=j['z']['event_triggered'].sum(axis=0).tolist(),
            native_rule_events_per_arm=j['z']['native_event_condition_triggered'].sum(axis=0).tolist())
        gates.append(r)
    write_json(OUT/'chen/NEW_FULL_WINDOW_EVENT_GATE_AUDIT.json',gates)
    print('branches',len(jobs),'metric rows',len(rows),'matched pairs',len(paired))


if __name__=='__main__':main()
