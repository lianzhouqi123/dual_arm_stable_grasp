"""True N3 autonomous physics with complete histories and first-failure capture."""
import argparse
import time
from scipy.spatial.transform import Rotation
from developsuit.p4_s3b.recording import ArrayRecorder
from developsuit.g2a_n3.measurement import NArmWrenchEstimator
from developsuit.g2a_n3.oracles import weld_oracle
from developsuit.g2b_n3.primary import blocks,decompose_contacts
from .common import *
from .runtime import Runtime

FIELDS=('controller','locals','hf_nodes','smoothers','ref','previous','tick','time_origin','last_motion_epoch','read_counts',
    'last_reference_jet','last_applied_tick','network')


def snapshot(rt,path,metadata=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise FileExistsError(path)
    with gzip.open(path,'wb',compresslevel=3) as stream:
        pickle.dump(dict(data=rt.data,calibration=rt.calibration,state={k:getattr(rt,k) for k in FIELDS},
            acquisition=rt.acquisition,observer_count=rt.observer.estimate_count,metadata=metadata),stream,protocol=5)


def restore(path,secondary=True):
    with gzip.open(path,'rb') as stream:saved=pickle.load(stream)
    model=copy.copy(saved['data'].model);data=mujoco.MjData(model);mujoco.mj_copyData(data,model,saved['data'])
    rt=Runtime(model,data,XML,saved['calibration'],secondary_enabled=secondary,transition_enabled=True,
        tick=saved['state']['tick'],previous=saved['state']['previous'])
    for k,v in saved['state'].items():setattr(rt,k,copy.deepcopy(v))
    rt.acquisition=copy.deepcopy(saved['acquisition']);rt.observer.estimate_count=saved['observer_count']
    return rt


def fresh():
    m,d=make_state();rt=Runtime(m,d,XML,calibration_n3(m),transition_enabled=True)
    rt.acquisition.collect(m,d)
    return rt


def body_pose(rt):
    adr=rt.model.joint('transport_object_freejoint').qposadr[0]
    return rt.data.qpos[adr:adr+7].copy()


def small_motion(anchor,count=2000):
    delta=np.array([.002,.001,.001]);rot=np.array([.005,-.004,.003]);R0=Rotation.from_quat(anchor[[4,5,6,3]])
    rows=[];T=count*DT
    for k in range(count):
        s=k/(count-1);w=s**3*(10-15*s+6*s*s);wd=30*s*s*(1-s)**2/T;wdd=60*s*(1-s)*(1-2*s)/T**2
        q=(Rotation.from_rotvec(w*rot)*R0).as_quat();pose=np.r_[anchor[:3]+delta*w,q[[3,0,1,2]]]
        rows.append((pose,np.r_[delta*wd,rot*wd],np.r_[delta*wdd,rot*wdd]))
    return rows


def task_schedule(anchor):
    schedule=f._build_task_schedule(anchor,demo.TRAJECTORY_TYPE)
    burst=demo.noise_burst(seed=20261012,fc=20.,fs=1000.,sigma=.00012,count=500,burst_steps=250,ramp_steps=20)
    schedule['mount_reference'][29000:29500,:,0]+=burst['injected'][:,None]
    # Every robot gets the original per-mount joint-coordinate disturbance.
    # This repeats the port definition, not the per-base force amplitude.
    two=schedule['mount_reference'];schedule['mount_reference']=np.concatenate([two,two[:,:1]],axis=1)
    return schedule,burst


def capture(rt,row,q_before,v_before,diag_observer):
    m,d=rt.model,rt.data;payload=m.body('transport_object').id
    contacts=diag_observer.estimate(rt.acquisition.last_packets)
    points=np.array([d.site_xpos[r['eef']] for r in rt.entries]);COM=d.xipos[payload].copy();R=d.xmat[payload].reshape(3,3).copy()
    G=np.hstack(blocks(COM,points));parts=decompose_contacts(contacts,G)
    truth=weld_oracle(m,d,rt.entries);ground=truth['at_eef']
    requested=row['torque_requested'].reshape(3,6);actual=d.actuator_force[rt.actuators].copy()
    primaryW=np.array([out['v3_probe']['W_o_desired'] for out in row['primary_outputs']])
    for i,est in enumerate(row['object_estimates']):primaryW[i,3:]+=np.cross(est.payload_COM_est-COM,primaryW[i,:3])
    primaryW[:,:3]-=m.body_mass[payload]*m.opt.gravity
    target=primaryW[0].copy();stitched=G@row['desired_contact'].ravel()
    adr=m.joint('transport_object_freejoint').dofadr[0];omega=R@v_before[adr+3:adr+6]
    accel=(d.qvel[adr:adr+6]-v_before[adr:adr+6])/DT;alpha=R@accel[3:];rCOM=COM-d.xpos[payload]
    COMacc=accel[:3]+np.cross(alpha,rCOM)+np.cross(omega,np.cross(omega,rCOM))
    Q=d.ximat[payload].reshape(3,3);I=Q@np.diag(m.body_inertia[payload])@Q.T
    balance=np.r_[m.body_mass[payload]*(COMacc-m.opt.gravity),I@alpha+np.cross(omega,I@omega)]
    residual=[]
    for e in rt.entries:
        mask=(d.efc_type[:d.nefc]==mujoco.mjtConstraint.mjCNSTR_EQUALITY)&(d.efc_id[:d.nefc]==e['equality'])
        value=d.efc_pos[:d.nefc][mask];assert value.shape==(6,)
        residual.append(value.copy())
    support=m.geom('fixed_transport_support').id;object_geoms=set(np.flatnonzero(m.geom_bodyid==payload));support_contacts=0
    for c in d.contact:
        if (c.geom[0]==support and c.geom[1] in object_geoms) or (c.geom[1]==support and c.geom[0] in object_geoms):support_contacts+=1
    ref=row['REF1'];rawkeys=('primary_acceleration','correction','final_eef_acceleration','joint_acceleration','nominal_bias','static_torque','tau_P','tau_D',
        'residual','desired_contact','hf_x','hf_v','hf_acceleration','hf_force','gamma','hf_previous_reference_jet','hf_raw_previous_jet','hf_interface_reference_jet','hf_raw_jet',
        'REF1_local_reference_jet','previous_REF1_local_reference_jet','transition_active','actual_stitched_EEF_Common','full_coordinated_EEF_Common','RBF_weight_norm',
        'local_RBF_update_counts','nominal_pose','nominal_twist','nominal_acceleration','local_compute_s','compute_total_s','dispatch_compute_total_s')
    result={k:np.asarray(row[k]).copy() for k in rawkeys}
    result.update(time=row['time_s'],task_time=row['task_time_s'],tick=row['tick'],qpos=q_before,qvel=v_before,
        post_qpos=d.qpos.copy(),post_qvel=d.qvel.copy(),payload_pose=body_pose(rt),payload_twist=np.r_[v_before[adr:adr+3],omega],
        object_error=f._pose_error(row['desired_payload_pose'],body_pose(rt)),desired_payload_pose=row['desired_payload_pose'],
        desired_payload_twist=row['desired_payload_twist'],desired_payload_acceleration=row['desired_payload_acceleration'],
        actual_eef_pose=np.array([f._site_pose(m,d,r['eef']) for r in rt.entries]),actual_EEF_points=points,actual_COM=COM,payload_rotation=R,
        formal_contact_completed=contacts,formal_contact_feedback_used=row['contacts'],raw_FT=np.array([p.sensor_wrench for p in rt.acquisition.last_packets]),
        ground_contact_crosscheck=ground,observer_weld_error=contacts-ground,G=G,P_I=parts['projector'],Physical_Internal18=parts['Internal'],
        Physical_Common=parts['Common'],Common_desired_primary_canonical=target,Common_desired_primary_per_local=primaryW,
        Common_desired_stitched=stitched,Physical_Common_error=parts['Common']-target,Physical_Common_error_stitched=parts['Common']-stitched,
        payload_Newton_Euler_contact_required=balance,payload_balance_error=parts['Common']-balance,
        payload_qfrc_applied=d.qfrc_applied[adr:adr+6].copy(),payload_xfrc_applied=d.xfrc_applied[payload].copy(),support_contact_count=support_contacts,
        applied_torque=actual,requested_torque=requested,torque_rate=row['torque_rate'].reshape(3,6),
        RBF_torque=np.array([p['tau_E'] for p in row['rbf_proposals']]),RBF_qdot_reference=np.array([n.reference.qdot_r for n in rt.locals]),
        modal_reference=ref['relative_reference_jet'],modal_actual=ref['relative_actual_jet'],modal_error=ref['relative_error_jet'],modal_command=ref['relative_command'],
        raw_EEF_correction=ref['preprojection_correction'],packet_age_s=ref['age_s'],packet_sequence=row['tick']//10,
        communication_deliveries=row['communication_count'],communication_bytes=sum(v['wire_bytes'] for v in rt.network[-row['communication_count']:]) if row['communication_count'] else 0,
        measurement_feedback_age=row['measurement_age'],measurement_completed_time=np.array([p.timestamp for p in rt.acquisition.last_packets]),
        measurement_available_time=np.array([p.sample_available_time for p in rt.acquisition.last_packets]),
        weld_active=np.array([d.eq_active[r['equality']] for r in rt.entries]),weld_constraint_residual=np.array(residual),solver_niter=d.solver_niter.copy(),
        warning_count=sum(w.number for w in d.warning),post_finite=bool(np.isfinite(np.r_[d.qpos,d.qvel,d.qacc,actual.ravel(),contacts.ravel()]).all()),
        reference_interval_position=row['reference_interval_position'],reference_interval_velocity=row['reference_interval_velocity'],
        reference_bounds_valid=row['reference_bounds_valid'],joint_range_diagnostic=row['joint_limits_ok'],secondary_enabled=rt.secondary_enabled)
    return result


def segment(rt,folder,label,desired,*,task_start=8.5,mount=None,stop_tracking=True):
    folder.mkdir(parents=True,exist_ok=False);snapshot(rt,folder/'INITIAL.pkl.gz',dict(label=label))
    rows=ArrayRecorder(len(desired));diag=NArmWrenchEstimator(rt.model,rt.entries);failure=None;physical_steps=0;near=0;started=time.perf_counter();ledger=[]
    source=mujoco.mj_step
    def advance(m,d,*args,**kwargs):
        nonlocal physical_steps
        assert m is rt.model and d is rt.data and not args and kwargs.get('nstep',1)==1
        t=float(d.time);result=source(m,d,*args,**kwargs);physical_steps+=1;ledger.append((t,float(d.time)));return result
    limits=json.loads((OUT/'PREREGISTERED_GATES.json').read_text());last=None
    with patch.object(mujoco,'mj_step',advance):
        for k,(pose,twist,acc) in enumerate(desired):
            before=physical_steps;wall=time.perf_counter();q,v=rt.data.qpos.copy(),rt.data.qvel.copy()
            try:
                last=rt.compute(pose,twist,acc,task_time=task_start+k*DT)
                last.update(desired_payload_pose=np.asarray(pose).copy(),desired_payload_twist=np.asarray(twist).copy(),desired_payload_acceleration=np.asarray(acc).copy())
                rt.apply(last,None if mount is None else mount[k])
                row=capture(rt,last,q,v,diag);row['python_full_tick_s']=time.perf_counter()-wall;rows.append(row)
                if physical_steps!=before+1 or abs(ledger[-1][1]-ledger[-1][0]-DT)>1e-9:raise RuntimeError('1ms physical cadence')
                if not row['post_finite'] or row['warning_count'] or not row['weld_active'].all():raise RuntimeError('finite/weld/solver failure')
                if not np.array_equal(row['applied_torque'],row['requested_torque']):raise RuntimeError('actuator request not actually applied')
                if row['support_contact_count'] or np.any(row['payload_qfrc_applied']) or np.any(row['payload_xfrc_applied']):raise RuntimeError('payload has external ideal support/contact')
                if np.max(abs(row['Physical_Internal18'][:,:3]))>limits['physical_Internal_component_abort_N'] or np.max(abs(row['Physical_Internal18'][:,3:]))>limits['physical_Internal_moment_component_abort_Nm']:
                    raise RuntimeError('physical Internal hard diagnostic threshold')
                near=near+1 if np.max(abs(row['applied_torque']))>=.98*80 else 0
                if near>=20:raise RuntimeError('persistent near saturation')
                tracking=np.linalg.norm(row['object_error'][:3])<=.003 and np.linalg.norm(row['object_error'][3:])<=np.deg2rad(2)
                if stop_tracking and not tracking:raise RuntimeError('short-window payload3mm/2deg tolerance exceeded')
                if k%250==249:
                    print(label,k+1,'/',len(desired),'physical',float(rt.data.time),'task',row['task_time'],flush=True)
                    write(folder/'PROGRESS.json',dict(rows=rows.used,physical_steps=physical_steps,task_time=row['task_time']))
            except Exception as exc:
                failure=dict(step=k,time=float(rt.data.time),task_time=task_start+k*DT,error=repr(exc),physical_step_taken=physical_steps>before)
                write(folder/'FAILURE.json',failure)
                if last is not None:
                    serial={key:value for key,value in last.items() if isinstance(value,(np.ndarray,float,int,bool))}
                    np.savez_compressed(folder/'FIRST_FAILURE_PROPOSAL.npz',**serial)
                break
    rows.save(folder/'RAW.npz');np.savez_compressed(folder/'STEP_LEDGER.npz',times=np.asarray(ledger))
    snapshot(rt,folder/'TERMINAL.pkl.gz',dict(label=label,failure=failure))
    if rt.network:np.savez_compressed(folder/'COMMUNICATION.npz',**{key:np.array([v[key] for v in rt.network]) for key in rt.network[0]})
    summary=dict(label=label,completed=failure is None and physical_steps==len(desired),physical_steps=physical_steps,rows=rows.used,
        terminal_time=float(rt.data.time),task_start=task_start,failure=failure,wall_s=time.perf_counter()-started,
        secondary_enabled=rt.secondary_enabled,transition_enabled=rt.transition_enabled,no_parameter_rescue=True)
    write(folder/'SUMMARY.json',summary);print(summary,flush=True)
    return summary


def shadow():
    rt=fresh();anchor=body_pose(rt);before=rt.data.qpos.copy();row=rt.compute(anchor,np.zeros(6),np.zeros(6),task_time=8.5)
    assert np.array_equal(before,rt.data.qpos) and rt.data.time==0
    np.savez_compressed(OUT/'N3_SHADOW.npz',**{k:v for k,v in row.items() if isinstance(v,(np.ndarray,float,int,bool))})
    write(OUT/'N3_SHADOW.json',dict(passed=bool(row['reference_bounds_valid'] and np.isfinite(row['torque_requested']).all()),
        physical_steps=0,peak_requested_torque=float(np.max(abs(row['torque_requested']))),applied=False))


def static():
    prerequisites();shadow();rt=fresh();anchor=body_pose(rt)
    result=segment(rt,OUT/'static','STATIC_500MS',[(anchor,np.zeros(6),np.zeros(6)) for _ in range(500)])
    import shutil
    shutil.copy2(OUT/'static/RAW.npz',OUT/'N3_STATIC_500MS.npz')
    from .evaluate import static_gate
    static_gate()


def short():
    gate=json.loads((OUT/'GATE_RESULTS.json').read_text());assert all(gate['gates'][f'G{k}']['passed'] for k in range(1,9))
    rt=restore(OUT/'static/TERMINAL.pkl.gz');anchor=body_pose(rt)
    result=segment(rt,OUT/'short','SMOOTH_2S',small_motion(anchor),task_start=9.)
    import shutil
    shutil.copy2(OUT/'short/RAW.npz',OUT/'N3_SHORT_2S.npz')
    from .evaluate import short_gate
    short_gate()


def task(label):
    gate=json.loads((OUT/'GATE_RESULTS.json').read_text());assert all(gate['gates'][f'G{k}']['passed'] for k in range(1,10))
    assert label in ('T0_PRIMARY_ONLY','T1_FULL_CONTROL')
    rt=restore(OUT/'static/TERMINAL.pkl.gz',secondary=label=='T1_FULL_CONTROL')
    anchor=body_pose(rt);schedule,burst=task_schedule(anchor);folder=OUT/'tasks'/label
    # The task logical8.5s starts at the same autonomous physical0.5s state.
    desired=list(zip(*(schedule[k][8500:] for k in ('desired_pose','desired_twist','desired_acceleration'))))
    result=segment(rt,folder,label,desired,task_start=8.5,mount=schedule['mount_reference'][8500:],stop_tracking=False)
    np.savez_compressed(folder/'TASK_SCHEDULE.npz',**schedule);np.savez_compressed(folder/'BURST.npz',**burst)
    import shutil
    shutil.copy2(folder/'RAW.npz',OUT/('N3_PRIMARY_ONLY_TASK.npz' if label.startswith('T0') else 'N3_FULL_CONTROL_TASK.npz'))
    from .evaluate import task_gates
    task_gates()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=('static','short','task'));parser.add_argument('--label',default='T1_FULL_CONTROL')
    args=parser.parse_args()
    with configured():
        if args.phase=='static':static()
        elif args.phase=='short':short()
        else:task(args.label)


if __name__=='__main__':main()
