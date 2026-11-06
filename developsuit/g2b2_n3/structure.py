"""Reuse G2-B probes, plus LEGACY EEF, distributed stitching and geometry."""
from types import SimpleNamespace
from scipy.spatial.transform import Rotation
from developsuit.g2b_n3 import structures as old
from developsuit.g2b_n3.relative import CoordinatedReference
from developsuit.g2b_n3.network import Message,AlignedRound
from developsuit.g2b_n3.primary import nominal_references,blocks,decompose_contacts
from developsuit.controllers.relative_admittance_reference import RelativeReferenceSettings
from .common import *
from .runtime import Runtime
from .transition import ReferenceTransition,certify


def relative(cal):
    rng=np.random.default_rng(260030);rows=[];H=helmert(3)
    settings=RelativeReferenceSettings(position_gain_multiplier=1.8,velocity_gain_multiplier=1.8)
    for case in range(24):
        grasps=np.array(cal['grasps']).copy()
        if case>=12:
            grasps[:,:3]+=rng.normal(size=(3,3))*.015
            for g in grasps:g[3:]=Rotation.from_rotvec(rng.normal(size=3)*.3).as_quat()[[3,0,1,2]]
        R=Rotation.from_rotvec(rng.normal(size=3)*.25).as_matrix();pose=np.r_[[.01,-.02,.5],Rotation.from_matrix(R).as_quat()[[3,0,1,2]]]
        twist=rng.normal(size=6)*.1;acc=rng.normal(size=6)*.2
        refs=rng.normal(size=(3,3,6))*np.r_[[1e-5]*3,[1e-4]*3];actual=rng.normal(size=(3,2,6))*1e-5
        if case%6==0:refs[:]=0;actual[:]=0
        if case%6==1:refs[:]=refs[0];actual[:]=actual[0]
        if case%6 in (2,3):
            modes=rng.normal(size=(3,2,6))*1e-4;modes[:,1 if case%6==2 else 0]=0
            refs=np.einsum('ia,jak->ijk',H,modes);actual[:]=0
        poses,vel,ac=nominal_references(pose,twist,acc,grasps)
        def sample(gs,pp,vv,aa,rotation,omega,alpha,ref,act):
            r=CoordinatedReference(gs,cal['com'],settings,projection='legacy_eef')
            for i in (2,0,1):r.receive(Message(i,0,0,0.,2,np.r_[ref[i].ravel(),act[i].ravel()]).encode(),0)
            return r.sample(0,pp,vv,aa,rotation,omega,alpha)
        out=sample(grasps,poses,vel,ac,R,twist[3:],acc[3:],refs,actual)
        perm=np.array([2,0,1]);p=sample(grasps[perm],poses[perm],vel[perm],ac[perm],R,twist[3:],acc[3:],refs[perm],actual[perm])
        Q=Rotation.from_rotvec(rng.normal(size=3)*.5).as_matrix();rot_pose=poses.copy();rot_pose[:,:3]=poses[:,:3]@Q.T
        for i,pp in enumerate(poses):rot_pose[i,3:]=Rotation.from_matrix(Q@f.quat2mat(pp[3:])).as_quat()[[3,0,1,2]]
        def rv(v):return np.c_[v[:,:3]@Q.T,v[:,3:]@Q.T]
        rotated=sample(grasps,rot_pose,rv(vel),rv(ac),Q@R,Q@twist[3:],Q@acc[3:],refs,actual)
        projected=out['preprojection_correction']-out['preprojection_correction'].mean(axis=0)
        G=np.hstack(blocks(R@np.asarray(cal['com']),grasps[:,:3]@R.T))
        force=rng.normal(size=(3,6));parts=decompose_contacts(force,G)
        rows.append(dict(case=case,grasps=grasps,H=H,reference=refs,actual=actual,modal_command=out['relative_command'],
            raw=out['preprojection_correction'],projected=out['correction'],expected=projected,
            common=out['correction'].mean(axis=0),permutation_error=p['correction'][np.argsort(perm)]-out['correction'],
            world_rotation_error=rotated['correction']-rv(out['correction']),G=G,contacts=force,Internal=parts['Internal'],
            Internal_closure=G@parts['Internal'].ravel(),nominal_pose=poses,nominal_twist=vel,nominal_acceleration=ac))
    z={k:np.asarray([r[k] for r in rows]) for k in rows[0]};np.savez_compressed(OUT/'N3_REF1_MODE_AND_PROJECTION.npz',**z)
    P=np.kron(np.eye(3)-np.ones((3,3))/3,np.eye(6))
    summary=dict(orthogonal=float(np.max(abs(H.T@H-np.eye(2)))),H_common=float(np.max(abs(H.T@np.ones(3)))),
        projector_idempotence=float(np.max(abs(P@P-P))),projector_symmetry=float(np.max(abs(P-P.T))),rank=int(np.linalg.matrix_rank(P)),
        direct_EEF_formula_error=float(np.max(abs(z['projected']-z['expected']))),EEF_Common_linear=float(np.max(abs(z['common'][:,:3]))),
        EEF_Common_angular=float(np.max(abs(z['common'][:,3:]))),permutation=float(np.max(abs(z['permutation_error']))),
        world_rotation_kinematic=float(np.max(abs(z['world_rotation_error']))),Internal_closure=float(np.max(abs(z['Internal_closure']))),
        asymmetric_probes=12,physical_asymmetric_cases=0)
    summary['passed']=summary['rank']==12 and max(v for k,v in summary.items() if k not in ('rank','asymmetric_probes','physical_asymmetric_cases'))<1e-10
    write(OUT/'N3_REF1_RESULTS.json',summary);return summary


def communication(cal):
    # Retain and rerun all original negative-wire tests and500tick packet log.
    factory=lambda *a,**k:CoordinatedReference(*a,**dict(k,projection='legacy_eef'))
    with patch.object(old,'OUT',OUT),patch.object(old,'CoordinatedReference',factory):base=old.communication_tests(cal)
    saved=load(OUT/'N3_COMMUNICATION_TIMELINE.npz');H=helmert(3)
    p=np.array([0.,0,.5,1,0,0,0]);poses,v,a=nominal_references(p,np.zeros(6),np.zeros(6),cal['grasps'])
    receivers=[factory(cal['grasps'],cal['com'],RelativeReferenceSettings(position_gain_multiplier=1.8,velocity_gain_multiplier=1.8)) for _ in range(3)]
    commands=[];full=[];stitched=[]
    for tick in range(500):
        if tick%10==0:
            for coord in receivers:
                for raw in saved['REF1_packet_bytes'][tick//10]:coord.receive(raw.tobytes(),tick)
        outputs=[r.sample(tick,poses,v,a,np.eye(3),np.zeros(3),np.zeros(3)) for r in receivers]
        commands.append(np.array([o['correction'] for o in outputs]));full.append(np.array([o['correction'].mean(axis=0) for o in outputs]))
        stitched.append(np.array([outputs[i]['correction'][i] for i in range(3)]))
    saved.update(receiver_full_EEF_correction=np.array(commands),full_coordinated_Common=np.array(full),actual_owned_stitched_correction=np.array(stitched),
        actual_owned_stitched_Common=np.array(stitched).mean(axis=1))
    np.savez_compressed(OUT/'N3_COMMUNICATION_TIMELINE.npz',**saved)
    base.update(actual_stitched_linear_Common=float(np.max(abs(saved['actual_owned_stitched_Common'][:,:3]))),
        actual_stitched_angular_Common=float(np.max(abs(saved['actual_owned_stitched_Common'][:,3:]))),
        full_coordinated_Common=float(np.max(abs(saved['full_coordinated_Common']))))
    base['passed'] &= max(base['actual_stitched_linear_Common'],base['actual_stitched_angular_Common'])<1e-10
    write(OUT/'N3_COMMUNICATION_RESULTS.json',base);return base


def transitions(cal):
    # An actual original HF update sequence at the frozen G1 grasp, including
    # independent per-arm response, no new MuJoCo integration.
    m,d=make_state();r=Runtime(m,d,XML,cal,transition_enabled=True);r.acquisition.collect(m,d)
    pose=d.qpos[m.joint('transport_object_freejoint').qposadr[0]:][:7].copy()
    row=r.compute(pose,np.zeros(6),np.zeros(6),task_time=8.5)
    # Audit adapter endpoints and derivative-aware blend on fixed deterministic
    # small legal reference jets around every declared event.
    probes=[];rng=np.random.default_rng(260031);parameters=hf_parameters()
    for event in EVENTS:
        trans=ReferenceTransition();trans.last=np.zeros((3,6));last=trans.last.copy()
        for tick in range(301):
            time_s=event+tick*DT;phase=(time_s-event)*2*np.pi*2
            amp=np.r_[[2e-6]*3,[1e-5]*3]
            raw=np.array([amp*np.sin(phase),amp*4*np.pi*np.cos(phase),-amp*(4*np.pi)**2*np.sin(phase)])
            out,active=trans.sample(time_s,raw);certificate=certify(last,out,parameters)
            probes.append(dict(event=event,tick=tick,time=time_s,raw=raw,actual=out,active=active,
                position_max=certificate['position'],velocity_max=certificate['velocity'],certificate_pass=certificate['passed'],
                normal_unchanged=bool(active or np.array_equal(out,raw))))
            last=out.copy()
    z={k:np.asarray([p[k] for p in probes]) for k in probes[0]}
    np.savez_compressed(OUT/'N3_REFERENCE_CONTINUITY.npz',**z,shadow_first_hf_jet=row['hf_interface_reference_jet'],
        shadow_first_raw_hf_jet=row['hf_raw_jet'],shadow_first_interval_position=row['reference_interval_position'],shadow_first_interval_velocity=row['reference_interval_velocity'])
    passed=bool(row['reference_bounds_valid'] and z['certificate_pass'].all() and z['normal_unchanged'].all())
    summary=dict(passed=passed,first_G1_reference_pass=row['reference_bounds_valid'],event_cases=len(EVENTS),
        interface_probe_samples=len(probes),normal_intervals_bit_exact=bool(z['normal_unchanged'].all()),
        duration=TRANSITION_DURATION,physics_steps=0,
        meaning='certified frozen first command + independent adapter jet probes; every subsequent realized reference interval is checked before actuation, not an assertion that every future raw input is feasible')
    write(OUT/'REFERENCE_TRANSITION_RESULTS.json',summary);return summary


def run():
    n2=json.loads((OUT/'N2_REGRESSION_RESULTS.json').read_text());assert n2['N2_LEGACY_EQUIVALENCE_PASS']
    def forbid(*a,**k):raise AssertionError('physical integration not authorized in structure phase')
    with configured(),patch.object(mujoco,'mj_step',forbid):
        m,d=make_state();cal=calibration_n3(m);write(OUT/'FROZEN_N3_CALIBRATION.json',cal)
        with patch.object(old,'OUT',OUT),patch.object(old,'Runtime',Runtime):
            primary=old.primary_tests(cal);execution=old.execution_tests(cal,m,d);observer=old.observer_tests(m)
        rel=relative(cal);comm=communication(cal);transition=transitions(cal)
    import shutil
    for source,target in (('N3_PRIMARY_MAPPING.npz','N3_PRIMARY_STRUCTURE.npz'),('N3_OBSERVER_OUTPUTS.npz','N3_OBSERVER_REPLAY.npz')):
        shutil.copy2(OUT/source,OUT/target)
    summary=dict(primary=primary,relative=rel,communication=comm,execution=execution,observer=observer,reference_transition=transition)
    write(OUT/'N3_STRUCTURE_RESULTS.json',summary)
    statuses={1:n2['N2_LEGACY_EQUIVALENCE_PASS'],2:primary['passed'],3:rel['passed'],4:comm['passed'] and execution['same_coordination_after_remote_mutation'],
        5:observer['passed'],6:execution['passed'],7:transition['passed']}
    gates={f'G{i}':dict(passed=bool(statuses.get(i,False)),status='PASS' if statuses.get(i,False) else 'NOT_RUN') for i in range(1,13)}
    for i in range(1,8):
        if not gates[f'G{i}']['passed']:gates[f'G{i}']['status']='FAIL'
    write(OUT/'GATE_RESULTS.json',dict(classification='G2B2-N3-STRUCTURE-QUALIFIED' if all(statuses.values()) else 'G2B2-N3-STRUCTURE-FAIL',
        gates=gates,physical_steps=0,scope='A/B/C offline prerequisite only; every actual interval checked, no physical support qualification yet'))
    write(OUT/'EFFECTIVE_COMPUTE_SOURCE.json',Runtime.source_record)
    print({k:v['passed'] for k,v in summary.items()},flush=True)


if __name__=='__main__':run()
