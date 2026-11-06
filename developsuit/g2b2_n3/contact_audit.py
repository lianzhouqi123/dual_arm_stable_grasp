"""OFFLINE ONLY: distinguish weld reaction from total physical grasp wrench.

No feedback kernel imports this module. Frozen-state forward reconstruction
uses saved q/dq/torques, never mj_step, to diagnose transient finger contacts.
"""
from developsuit.g2a_n3.oracles import weld_oracle
from developsuit.g2a_n3.measurement import NArmAcquisition,NArmWrenchEstimator,torque_map
from .common import *


def total_contact(m,d,entries):
    payload=m.body('transport_object').id;extra=np.zeros((len(entries),6));counts=np.zeros(len(entries),int);unknown=[]
    for ci,c in enumerate(d.contact):
        b1,b2=map(int,m.geom_bodyid[c.geom])
        if payload not in (b1,b2) or c.efc_address<0:continue
        other=b1 if b2==payload else b2
        owners=[i for i,r in enumerate(entries) if other in r['distal']]
        if len(owners)!=1:unknown.append([ci,b1,b2]);continue
        arm=owners[0];local=np.zeros(6);mujoco.mj_contactForce(m,d,ci,local)
        R=c.frame.reshape(3,3);sign=1. if b2==payload else -1.
        F=sign*(R.T@local[:3]);M=sign*(R.T@local[3:])
        M+=np.cross(c.pos-d.site_xpos[entries[arm]['eef']],F)
        extra[arm]+=np.r_[F,M];counts[arm]+=1
    return extra,counts,unknown


def reconstruct(source,label,indices):
    z=load(source);m,d=make_state();entries=registry(m);records=[]
    observer=NArmWrenchEstimator(m,entries)
    for index in indices:
        d.qpos[:]=z['qpos'][index];d.qvel[:]=z['qvel'][index];d.time=float(z['time'][index])
        d.ctrl[:]=0.;d.qfrc_applied[:]=0.;d.xfrc_applied[:]=0.
        for arm,r in enumerate(entries):
            suffix='' if arm==0 else f'_{arm+1}';gripper=m.joint('Left_1_Joint_gripper_left'+suffix).id
            d.ctrl[m.actuator('gripper_left'+suffix).id]=18*(-.4-d.qpos[m.jnt_qposadr[gripper]])-.9*d.qvel[m.jnt_dofadr[gripper]]
            actuators=[np.flatnonzero(m.actuator_trnid[:,0]==m.dof_jntid[v])[0] for v in r['joint_dof']]
            d.ctrl[actuators]=z['applied_torque'][index,arm]
        mujoco.mj_forward(m,d)
        acquisition=NArmAcquisition(m,entries);packets=acquisition.collect(m,d)
        formal=observer.estimate(packets);weld=weld_oracle(m,d,entries)['at_eef']
        contact,count,unknown=total_contact(m,d,entries)
        if unknown:raise RuntimeError(('payload contact outside registered distal subtrees',unknown))
        truth=weld+contact
        maps=np.array([torque_map(p) for p in packets])
        contact_moment_at_g=np.array([contact[i,3:]+np.cross(p.eef_position_world-p.weld_robot_position_world,contact[i,:3]) for i,p in enumerate(packets)])
        predicted=np.einsum('aij,aj->ai',maps-np.eye(3)[None],contact_moment_at_g)
        moment_error=formal[:,3:]-truth[:,3:]
        records.append(dict(index=index,time=z['time'][index],qpos=z['qpos'][index],qvel=z['qvel'][index],
            applied_torque=z['applied_torque'][index],reconstructed_formal=formal,recorded_formal=z['formal_contact_completed'][index],
            weld_only=weld,collision_contact=contact,collision_count=count,total_physical=truth,
            formal_minus_total=formal-truth,reconstruction_difference=formal-z['formal_contact_completed'][index],
            physical_torque_map=maps,contact_moment_at_weld_robot_point=contact_moment_at_g,predicted_mixed_contact_moment_bias=predicted,
            unexplained_moment_residual=moment_error-predicted))
    arrays={k:np.asarray([r[k] for r in records]) for k in records[0]}
    np.savez_compressed(OUT/(label+'_TOTAL_CONTACT_AUDIT.npz'),**arrays)
    summary=dict(source=str(source),sample_indices=list(map(int,indices)),physical_steps=0,forward_only=True,
        reconstructed_formal_force_difference_peak=float(np.max(abs(arrays['reconstruction_difference'][:,:,:3]))),
        reconstructed_formal_moment_difference_peak=float(np.max(abs(arrays['reconstruction_difference'][:,:,3:]))),
        formal_total_force_error_peak=float(np.max(abs(arrays['formal_minus_total'][:,:,:3]))),
        formal_total_moment_error_peak=float(np.max(abs(arrays['formal_minus_total'][:,:,3:]))),
        contact_samples=int(np.sum(arrays['collision_count'].sum(axis=1)>0)),
        moment_bias_reconstruction_peak=float(np.max(abs(arrays['unexplained_moment_residual']))),
        documented_sign_source='MuJoCo3.11 engine_core_smooth.c mj_rnePostConstraint: frame transpose, negative for geom1, positive for geom2',
        source_url='https://github.com/google-deepmind/mujoco/blob/3.11.0/src/engine/engine_core_smooth.c#L2237-L2275')
    write(OUT/(label+'_TOTAL_CONTACT_AUDIT.json'),summary)
    print(label,summary,flush=True)
    return summary


def geometry_timeline():
    data={};summary={}
    for label,file in (('STATIC','N3_STATIC_500MS.npz'),('SHORT','N3_SHORT_2S.npz')):
        source=load(OUT/file);m,d=make_state();entries=registry(m);payload=m.body('transport_object').id;counts=[]
        for q in source['qpos']:
            d.qpos[:]=q;mujoco.mj_fwdPosition(m,d)
            row=np.zeros(3,int)
            for c in d.contact:
                pair=list(map(int,m.geom_bodyid[c.geom]))
                if payload not in pair or c.efc_address<0:continue
                other=pair[0] if pair[1]==payload else pair[1]
                owners=[i for i,r in enumerate(entries) if other in r['distal']]
                if len(owners)!=1:raise RuntimeError('unregistered body/payload geometric contact')
                row[owners[0]]+=1
            counts.append(row)
        counts=np.asarray(counts);mask=counts.sum(axis=1)>0
        data.update({label+'_time':source['time'],label+'_counts':counts})
        summary[label]=dict(samples=len(counts),all_saved_physical_poses_checked=True,contact_ticks=int(mask.sum()),
            first_contact_time=float(source['time'][mask][0]) if mask.any() else None,
            last_contact_time=float(source['time'][mask][-1]) if mask.any() else None,
            physical_steps=0,geometry_only=True)
    np.savez_compressed(OUT/'PAYLOAD_CONTACT_GEOMETRY_TIMELINE.npz',**data)
    write(OUT/'PAYLOAD_CONTACT_GEOMETRY_TIMELINE.json',summary)
    return summary


def run():
    def forbid(*args,**kwargs):raise AssertionError('contact audit never integrates physics')
    with patch.object(mujoco,'mj_step',forbid):
        static=reconstruct(OUT/'N3_STATIC_500MS.npz','STATIC',np.array([0,1,2,3,4,5,10,15,20,30,40,50,75,100,249,499]))
        short=reconstruct(OUT/'N3_SHORT_2S.npz','SHORT',np.array([0,10,100,500,1000,1500,1999]))
        geometry=geometry_timeline()
    write(OUT/'TOTAL_CONTACT_AUDIT.json',dict(static=static,short=short,physical_steps=0,
        geometry=geometry,observer_source_modified=False,ground_truth_feedback=False))
    prior_gates=json.loads((ROOT/'results/g2a_n3_physical_observer_qualification_v1/NUMERICAL_QUALIFICATION_GATES.json').read_text())
    if static['contact_samples'] and static['formal_total_moment_error_peak']>prior_gates['algebra_abs']:
        # This does not revoke the unchanged G2A no-contact qualification.
        # It prevents extending that scope to mixed weld+finger-contact data.
        from .evaluate import set_gate
        set_gate('G5',False,dict(interface_replay_pass=True,original_G2A_scope_preserved=True,
            failed_new_physical_scope='mixed weld and actual distal/payload collision wrench',
            error_peak_Nm=static['formal_total_moment_error_peak'],cause='weld pseudo-couple map is also applied to an additional already-physical collision moment',
            source='STATIC_TOTAL_CONTACT_AUDIT.npz',scope_rule='original G2A unexpected_contact_allowed=False; this is a new mixed-contact domain, not a retuned performance-error threshold'))
        first=load(OUT/'STATIC_TOTAL_CONTACT_AUDIT.npz')
        mask=first['collision_count'].sum(axis=1)>0
        first_index=int(first['index'][mask][0])
        recorded=load(OUT/'N3_STATIC_500MS.npz')
        np.savez_compressed(OUT/'FIRST_MIXED_CONTACT_RECORDED_SAMPLE.npz',**{k:v[first_index] for k,v in recorded.items()})
        write(OUT/'FIRST_DETECTED_MEASUREMENT_FAILURE.json',dict(physical_steps_at_discovery=2500,new_physical_steps_after_discovery=0,
            earliest_saved_probe_index=first_index,current_full_native_and_controller_snapshot='short/TERMINAL.pkl.gz',
            transient_recorded_q_dq_controls='N3_STATIC_500MS.npz',reconstructed_frozen_states='STATIC_TOTAL_CONTACT_AUDIT.npz',
            limitation='full native controller checkpoint at earliest mixed-contact transient was not saved before this offline discovery; initial and terminal full histories plus exact recorded first physical/command/reference/RBF diagnostic sample preserved',
            control_or_model_changes=False,no_long_task_started=True))
        write(OUT/'OFFICIAL_SOURCE_REFERENCE.json',dict(source='MuJoCo3.11.0 mj_rnePostConstraint',
            url='https://github.com/google-deepmind/mujoco/blob/3.11.0/src/engine/engine_core_smooth.c#L2237-L2275',
            verified_rule='contact frame transpose to world; negative on geom1 and positive on geom2',
            no_control_or_observer_source_imported_from_web=True))


if __name__=='__main__':run()
