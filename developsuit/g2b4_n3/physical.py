"""Actual MuJoCo stages, continuous-reference certificates and causal ledger."""
import gzip
import pickle
import time
from unittest.mock import patch

from developsuit.g2b3_n3.physics import capture as b3capture,NativeRecorder,body_pose,small_motion
from developsuit.g2a_n3.measurement import NArmWrenchEstimator
from developsuit.p4_s3b.recording import ArrayRecorder
from developsuit.g2b2_n3.evaluate import metrics
from .common import *
from .runtime import Runtime,fresh,restore,snapshot


def segment(rt,label,desired,*,task_start=8.5,mount=None,native_window=None):
    folder=OUT/label;folder.mkdir(exist_ok=False);snapshot(rt,folder/'INITIAL.pkl.gz')
    arrays=ArrayRecorder(len(desired));ledger=[];contacts=[];failure=None;steps=0;near=0;last=None;native=None
    observer=NArmWrenchEstimator(rt.model,rt.entries);started=time.perf_counter();limits=read('PREREGISTERED_GATES.json')
    original=mujoco.mj_step
    def advance(m,d,*args,**kwargs):
        nonlocal steps
        assert m is rt.model and d is rt.data and not args and not kwargs
        before=float(d.time);original(m,d);steps+=1;ledger.append((before,float(d.time)))
    with patch.object(mujoco,'mj_step',advance):
        for k,(pose,twist,acc) in enumerate(desired):
            task_time=task_start+k*DT;wall=time.perf_counter();before=steps;q,v=rt.data.qpos.copy(),rt.data.qvel.copy()
            try:
                last=rt.compute(pose,twist,acc,task_time=task_time)
                last.update(desired_payload_pose=np.asarray(pose).copy(),desired_payload_twist=np.asarray(twist).copy(),desired_payload_acceleration=np.asarray(acc).copy())
                rt.apply(last,None if mount is None else mount[k])
                row,scope=b3capture(rt,last,q,v,observer)
                for key in ('raw_modal_reference','governed_modal_reference','receiver_modal_reference','governor_progress','governor_active',
                    'governor_refresh_age_s','governor_raw_position_extrema','governor_raw_velocity_extrema','governor_modal_quintic',
                    'governor_reference_error','governor_raw_local_reference'):row[key]=last[key]
                actual=last['REF1']['relative_actual_jet'];governed=last['governed_modal_reference'];omega=2*np.pi*2.5
                expected=governed[2]+1.8*(2*omega)*(governed[1]-actual[1])+1.8*omega**2*(governed[0]-actual[0])
                row.update(governor_modal_command_error=last['REF1']['relative_command']-expected,
                    certified_used_EEF_reference_error=last['REF1_local_reference_jet']-np.array([rt.ref[0].governor.last_local[i] for i in range(rt.n)]) if rt.governor_enabled and rt.secondary_enabled else np.zeros((rt.n,3,6)),
                    modal_receiver_disagreement=float(np.max(abs(last['receiver_modal_reference']-last['receiver_modal_reference'][0]))),
                    RBF_sE=np.array([p['s_E'] for p in last['rbf_proposals']]),
                    python_full_tick_s=time.perf_counter()-wall)
                arrays.append(row);contacts.append(dict(time=row['time'],tick=row['tick'],**scope))
                if native_window and native_window[0]-1e-10<=task_time<native_window[1]-1e-10:
                    if native is None:native=NativeRecorder(folder,rt)
                    native.append(rt,dict(task_time=task_time,reference=last['governed_modal_reference'],formal=row['formal_contact_completed'],truth=row['ground_contact_crosscheck']))
                if steps!=before+1 or abs(ledger[-1][1]-ledger[-1][0]-DT)>1e-9:raise RuntimeError('physical cadence failure')
                if not row['contact_scope_pass']:raise RuntimeError('CONTACT_SCOPE_UNDECLARED_CONTACT')
                if not row['post_finite'] or row['warning_count'] or not row['weld_active'].all():raise RuntimeError('physical finite/weld/solver failure')
                if not np.array_equal(row['applied_torque'],row['requested_torque']):raise RuntimeError('applied actuator torque mismatch')
                if np.max(abs(row['governor_modal_command_error']))>1e-10 or np.max(abs(row['certified_used_EEF_reference_error']))>1e-12:
                    raise RuntimeError('certified reference differs from controller input')
                if row['modal_receiver_disagreement']>1e-12:raise RuntimeError('modal receiver disagreement')
                if row['support_contact_count'] or np.any(row['payload_qfrc_applied']) or np.any(row['payload_xfrc_applied']):raise RuntimeError('ideal payload support')
                error=row['observer_weld_error']
                if np.max(np.linalg.norm(error[:,:3],axis=1))>1e-8 or np.max(np.linalg.norm(error[:,3:],axis=1))>1e-4:raise RuntimeError('OBSERVER_WELD_ONLY_ERROR')
                internal=row['Physical_Internal_truth18']
                if np.max(abs(internal[:,:3]))>50 or np.max(abs(internal[:,3:]))>5:raise RuntimeError('physical Internal threshold')
                near=near+1 if np.max(abs(row['applied_torque']))>=78.4 else 0
                if near>=20:raise RuntimeError('persistent saturation')
                if np.linalg.norm(row['object_error'][:3])>.003 or np.linalg.norm(row['object_error'][3:])>np.deg2rad(2):raise RuntimeError('payload3mm/2deg tolerance')
                if k%250==249:
                    print(label,k+1,'/',len(desired),'task',task_time,'governor',row['governor_active'][0],flush=True)
                    write(folder/'PROGRESS.json',dict(rows=arrays.used,steps=steps,task_time=task_time))
            except Exception as exc:
                failure=dict(index=k,time=float(rt.data.time),task_time=task_time,error=repr(exc),physical_step_taken=steps>before)
                snapshot(rt,folder/'FIRST_FAILURE.pkl.gz',failure)
                if last is not None:
                    current=steps>before or (last['tick']==rt.tick and abs(last['time_s']-float(rt.data.time))<1e-9)
                    filename='FIRST_FAILURE_PROPOSAL.npz' if current else 'LAST_APPLIED_PROPOSAL.npz'
                    np.savez_compressed(folder/filename,**{key:value for key,value in last.items() if isinstance(value,(np.ndarray,int,float,bool))})
                write(folder/'FAILURE.json',failure);break
    if native:native.close()
    arrays.save(folder/'RAW.npz');np.savez_compressed(folder/'STEP_LEDGER.npz',times=np.asarray(ledger))
    with gzip.open(folder/'CONTACT_PAIRS.pkl.gz','wb',compresslevel=1) as stream:pickle.dump(contacts,stream,protocol=5)
    snapshot(rt,folder/'TERMINAL.pkl.gz',failure)
    if rt.network:np.savez_compressed(folder/'COMMUNICATION.npz',**{key:np.array([r[key] for r in rt.network]) for key in rt.network[0]})
    summary=dict(label=label,completed=failure is None and steps==len(desired),physical_steps=steps,samples=arrays.used,
        requested_steps=len(desired),failure=failure,wall_s=time.perf_counter()-started,secondary=rt.secondary_enabled,
        governor=rt.governor_enabled,native_full_ticks=0 if native is None else native.count,no_parameter_rescue=True)
    write(folder/'SUMMARY.json',summary)
    z=load(folder/'RAW.npz');m=metrics(z);write(folder/'METRICS.json',m)
    print(summary,flush=True)
    if failure:
        if 'REFERENCE_' in failure['error'] or 'ReferenceInfeasible' in failure['error']:
            gate(6,False,failure)
    return summary


def static():
    require(1,2,3,4,5)
    assert read('SOFTWARE_CAUSALITY_AND_PROGRESS.json')['passed']
    source={str(p.relative_to(ROOT)):sha(p) for p in Path(__file__).parent.glob('*.py')}
    write(OUT/'FROZEN_SOURCE_BEFORE_PHYSICS.json',source)
    rt=fresh();anchor=body_pose(rt);s=segment(rt,'static',[(anchor,np.zeros(6),np.zeros(6))]*500)
    if s['completed']:
        z=load(OUT/'static/RAW.npz');balance=float(np.mean(z['Physical_Common_truth'][-100:,2]))
        if abs(balance-.25*9.81)>.25:s['completed']=False;s['failure']=dict(error='static gravity balance',vertical_mean_N=balance)
    return s


def short():
    assert read('static/SUMMARY.json')['completed']
    rt=restore(OUT/'static/TERMINAL.pkl.gz','short');anchor=body_pose(rt)
    s=segment(rt,'short',small_motion(anchor),task_start=9.)
    if s['completed']:gate(6,True,'all actual static+short intervals; bounded progress; original certificate unchanged')
    return s


def transition():
    require(1,2,3,4,5,6)
    rt=restore(B3/'T1_FULL_CONTROL/INITIAL.pkl.gz','transition');schedule=load(B3/'TASK_SCHEDULE.npz')
    # Complete, legally archived pre-prefix state; never reset the rejected
    # post-compute state to fake a pre-compute checkpoint.
    desired=list(zip(*(schedule[k][8500:17501] for k in ('desired_pose','desired_twist','desired_acceleration'))))
    s=segment(rt,'transition17',desired,task_start=8.5,mount=schedule['mount_reference'][8500:17501],native_window=(17.,17.501))
    gate(7,s['completed'],'static+short+transition17/SUMMARY.json')
    return s


def task(label):
    require(1,2,3,4,5,6,7)
    if label=='T0_PRIMARY_ONLY':require(8)
    # Use exactly the same original complete grasped initial condition for
    # T0/T1, D3, and the B3 historical prefix; only Secondary execution differs.
    rt=restore(B3/'T1_FULL_CONTROL/INITIAL.pkl.gz','task',secondary=label=='T1_FULL_CONTROL')
    schedule=load(B3/'TASK_SCHEDULE.npz')
    desired=list(zip(*(schedule[k][8500:] for k in ('desired_pose','desired_twist','desired_acceleration'))))
    s=segment(rt,label,desired,task_start=8.5,mount=schedule['mount_reference'][8500:])
    if label=='T1_FULL_CONTROL':gate(8,s['completed'],label+'/SUMMARY.json')
    return s


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('static','short','transition','T1_FULL_CONTROL','T0_PRIMARY_ONLY'));a=parser.parse_args()
    with configured():
        if a.stage=='static':static()
        elif a.stage=='short':short()
        elif a.stage=='transition':transition()
        else:task(a.stage)
