"""Raw mathematical, serialized communication and frozen execution evidence.

All operations here are nonintegrating structural tests. No plot or shadow
output is labeled as a physical short-loop result.
"""
import copy
import gzip
import pickle
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import mujoco
from scipy.spatial.transform import Rotation
from developsuit.controllers import rbf_v3 as old
from developsuit.controllers.relative_admittance_reference import RelativeReferenceSettings,RelativeAdmittanceReference,motion_jets,to_common,from_common
from developsuit.controllers.local_admittance_primitives import compose_local,so3_jacobian_and_rate
from developsuit.g2a_n3.measurement import NArmWrenchEstimator
from developsuit.g1_n3.scene import names
from .common import *
from .primary import ObjectEstimator,common_kinematics,object_command,nominal_references,radial_preload,decompose_contacts
from .runtime import Runtime
from .relative import CoordinatedReference,owned_message
from .network import Message,AlignedRound


def calibration_n3(m):
    p=m.body('transport_object').id
    return dict(mass=float(m.body_mass[p]),com=m.body_ipos[p].copy(),
        grasps=np.array([np.r_[m.site_pos[m.site(names(i)['grasp']).id],m.site_quat[m.site(names(i)['grasp']).id]] for i in range(3)]))


def primary_tests(cal):
    rng=np.random.default_rng(260026);records=[];fusion=[]
    nominal=demo.frozen._v3_controller().v3
    for k in range(24):
        R=Rotation.from_rotvec(rng.normal(size=3)*.25);pose=np.r_[rng.normal(size=3)*.1,R.as_quat()[[3,0,1,2]]]
        twist=rng.normal(size=6)*.3;acc=rng.normal(size=6)*.5
        if k<6:twist[:]=0;acc[:]=np.eye(6)[k]*.2
        eef,_,_=nominal_references(pose,np.zeros(6),np.zeros(6),cal['grasps'])
        radii=np.array([R.as_matrix()@(g[:3]-cal['com']) for g in cal['grasps']])
        measured_twist=np.array([np.r_[twist[:3]+np.cross(twist[3:],r),twist[3:]] for r in radii])
        estimator=ObjectEstimator(cal['mass'],cal['com'],cal['grasps']);estimate=estimator.estimate(eef,measured_twist,k*DT)
        T,Td,_=common_kinematics(estimate,twist[3:]);VC=T@twist;eq=T@acc+Td@twist
        command=object_command(estimate,VC,eq,np.zeros(6),nominal.body_inertia)
        mapped=np.array([old.rigid_grasp_acceleration(estimate,acc,twist,i) for i in range(3)])
        expected=np.array([np.r_[acc[:3]+np.cross(acc[3:],r)+np.cross(twist[3:],np.cross(twist[3:],r)),acc[3:]] for r in radii])
        operation=np.tile(command['u_C_desired']/np.sqrt(3),(3,1));G=estimate.G_est
        gravity=np.array([0,0,cal['mass']*9.81,0,0,0.]);load=(np.linalg.pinv(G,rcond=1e-12)@gravity).reshape(3,6)
        preload=radial_preload(cal['grasps'],cal['com'],R.as_matrix(),1.)
        records.append(dict(pose=pose,twist_COM=twist,acceleration_COM=acc,radii=radii,mapped=mapped,expected=expected,G=G,
            desired_operation=operation,desired_static=load,unit_radial_preload=preload,
            operation_reconstructed=G@operation.ravel(),operation_expected=command['W_o_desired'],
            gravity_reconstructed=G@load.ravel(),gravity_expected=gravity,preload_common=G@preload.ravel(),
            object_accel_recovered=command['a_o_star'],kinematic_duality=command['T_C_G_duality_residual']))
        change=eef.copy();change[2,:3]+=[.003,0,0];changed=estimator.estimate(change,measured_twist,k*DT)
        signs=eef.copy();signs[1,3:]*=-1;gauge=estimator.estimate(signs,measured_twist,k*DT)
        fusion.append(dict(pose_expected=pose,pose_estimated=estimate.object_pose_est,
            orientation_error=Rotation.from_matrix(old.quat2mat(estimate.object_pose_est[3:])@R.as_matrix().T).as_rotvec(),
            third_arm_position_effect=changed.object_pose_est[:3]-estimate.object_pose_est[:3],
            quaternion_gauge_rotation_error=old.quat2mat(gauge.object_pose_est[3:])-old.quat2mat(estimate.object_pose_est[3:])))
    np.savez_compressed(OUT/'N3_PRIMARY_MAPPING.npz',**{key:np.asarray([r[key] for r in records]) for key in records[0]})
    np.savez_compressed(OUT/'N3_OBJECT_STATE_FUSION_RAW.npz',**{key:np.asarray([r[key] for r in fusion]) for key in fusion[0]})
    result=dict(COM_to_EEF_peak=float(max(np.max(abs(r['mapped']-r['expected'])) for r in records)),
        operation_reconstruction_peak=float(max(np.max(abs(r['operation_reconstructed']-r['operation_expected'])) for r in records)),
        gravity_reconstruction_peak=float(max(np.max(abs(r['gravity_reconstructed']-r['gravity_expected'])) for r in records)),
        unit_preload_closure_peak=float(max(np.max(abs(r['preload_common'])) for r in records)),
        G_rank_min=min(np.linalg.matrix_rank(r['G']) for r in records),kernel_dimension=12,
        pose_position_peak=float(max(np.max(abs(r['pose_estimated'][:3]-r['pose_expected'][:3])) for r in fusion)),
        pose_rotation_peak=float(max(np.max(abs(r['orientation_error'])) for r in fusion)),
        third_arm_weight=1/3,third_arm_position_effect=np.asarray(fusion[0]['third_arm_position_effect']),
        quaternion_gauge_peak=float(max(np.max(abs(r['quaternion_gauge_rotation_error'])) for r in fusion)),
        allocator='same actual P8A8: pinv(G,rcond1e-12) for static gravity; H_C.T common effort for dynamic operation, no newQP',
        payload_dynamics_count=1,radial_preload_runtime_N=0.,normalization='sum/sqrt(n)',regularization='SVD rcond1e-12 cutoff; no newly added damped allocator')
    result['passed']=bool(result['G_rank_min']==6 and all(result[k]<1e-10 for k in ('COM_to_EEF_peak','operation_reconstruction_peak','gravity_reconstruction_peak','unit_preload_closure_peak','pose_position_peak','pose_rotation_peak','quaternion_gauge_peak')))
    write(OUT/'N3_OBJECT_STATE_FUSION_TESTS.json',result);return result


def recover_owned_COM(correction,xva,nominal_twist,nominal_acc,grasps,com,R,omega,alpha):
    recovered=[]
    for i,(x,v,_) in enumerate(xva):
        J,Jd=so3_jacobian_and_rate(x[3:],v[3:]);Q=Rotation.from_rotvec(x[3:]);relative_omega=J@v[3:]
        offset=Jd@v[3:]+np.cross(relative_omega,Q.apply(nominal_twist[i,3:]))+Q.apply(nominal_acc[i,3:])-nominal_acc[i,3:]
        angular=np.linalg.solve(J,correction[i,3:]-offset)
        local_acc=np.r_[correction[i,:3],angular];T,_=motion_jets(R,omega,alpha,grasps[i,:3]-com)
        recovered.append(to_common(x,v,local_acc,T)[2])
    return np.asarray(recovered)


def reference_tests(cal):
    settings=RelativeReferenceSettings(position_gain_multiplier=1.8,velocity_gain_multiplier=1.8)
    R=np.eye(3);pose=np.array([0,0,.5,1.,0,0,0]);np_,nv,na=nominal_references(pose,np.zeros(6),np.zeros(6),cal['grasps'])
    rng=np.random.default_rng(260027);H=helmert(3);rows=[]
    for case in range(12):
        if case>=5:
            rot=Rotation.from_rotvec(rng.normal(size=3)*.2);R=rot.as_matrix()
            moving_pose=np.r_[[.02,-.01,.5],rot.as_quat()[[3,0,1,2]]]
            moving_twist=rng.normal(size=6)*.2;moving_acc=rng.normal(size=6)*.3
            omega=moving_twist[3:];alpha=moving_acc[3:]
            np_,nv,na=nominal_references(moving_pose,moving_twist,moving_acc,cal['grasps'])
        else:omega=np.zeros(3);alpha=np.zeros(3)
        modal_ref=rng.normal(size=(3,2,6))*np.array([1e-5]*3+[1e-4]*3)
        modal_actual=rng.normal(size=(2,2,6))*np.array([1e-5]*3+[1e-4]*3)
        if case==0:modal_ref[:]=0;modal_actual[:]=0
        elif case==1:modal_ref[:]=0;modal_actual[:]=0 # insert a pure Common owned reference below
        elif case==2:modal_ref[:,1]=0;modal_actual[:,1]=0
        elif case==3:modal_ref[:,0]=0;modal_actual[:,0]=0
        owned=np.einsum('ia,jak->ijk',H,modal_ref);actual=np.einsum('ia,jak->ijk',H,modal_actual)
        if case==1:owned+=np.ones((3,3,6))*1e-5
        receivers=[CoordinatedReference(cal['grasps'],cal['com'],settings) for _ in range(3)]
        wires=[Message(i,0,0,0.,2,np.r_[owned[i].ravel(),actual[i].ravel()]).encode() for i in range(3)]
        for r in receivers:
            for wire in wires[::-1]:r.receive(wire,0)
        result=receivers[0].sample(0,np_,nv,na,R,omega,alpha)
        recovered=recover_owned_COM(result['correction'],result['command_xva'],nv,na,cal['grasps'],cal['com'],R,omega,alpha)
        permutation=np.array([2,0,1]);permuted=CoordinatedReference(cal['grasps'][permutation],cal['com'],settings)
        for i,physical in enumerate(permutation):permuted.receive(Message(i,0,0,0.,2,np.r_[owned[physical].ravel(),actual[physical].ravel()]).encode(),0)
        other=permuted.sample(0,np_[permutation],nv[permutation],na[permutation],R,omega,alpha)
        rows.append(dict(case=case,H=H,modal_reference_input=modal_ref,modal_reference=result['relative_reference_jet'],modal_actual=result['relative_actual_jet'],
            modal_command=result['relative_command'],owned_command=result['COM_acceleration_correction'],mapped_EEF=result['correction'],
            recovered_COM=recovered,COM_mean=recovered.mean(axis=0),nominal_pose=np_,nominal_twist=nv,nominal_acceleration=na,
            nominal_rotation=R,nominal_omega=omega,nominal_alpha=alpha,
            permutation_error=other['correction'][np.argsort(permutation)]-result['correction']))
    np.savez_compressed(OUT/'N3_RELATIVE_MODE_TESTS.npz',**{key:np.asarray([r[key] for r in rows]) for key in rows[0]})
    # Matched legal, small-angle n2 counterexample through the untouched old
    # implementation, not a fitted toy projector.
    R=np.eye(3);pose=np.array([0,0,.5,1.,0,0,0])
    cal2=demo.frozen._load_calibration(demo.CALIBRATION_PATH);g=np.asarray(cal2['grasps']);c=np.asarray(cal2['com'])
    p2,v2,a2=nominal_references(pose,np.zeros(6),np.zeros(6),g)
    z=np.array([0.,0,0,0,0,.0003]);nodes=[];xvas=[]
    for i,sign in enumerate((1.,-1.)):
        _,inverse=motion_jets(R,np.zeros(3),np.zeros(3),g[i,:3]-c)
        x,v,a=from_common(sign*z/np.sqrt(2),np.zeros(6),np.zeros(6),inverse)
        nodes.append(SimpleNamespace(x=x,v=v,acceleration=a));xvas.append(np.array([x,v,a]))
    original=RelativeAdmittanceReference(g,c,settings);original.receive(0,p2,v2,nodes,p2,v2,R,np.zeros(3),np.zeros(3))
    orig=original.sample(0,p2,v2,a2,R,np.zeros(3),np.zeros(3))
    recovered=recover_owned_COM(orig['correction'],xvas,v2,a2,g,c,R,np.zeros(3),np.zeros(3))
    np.savez_compressed(OUT/'N2_COMMON_COUNTEREXAMPLE.npz',reference_mode=z,owned_xva=xvas,legacy_EEF_raw=orig['preprojection_correction'],
        legacy_EEF_final=orig['correction'],recovered_COM_acceleration=recovered,COM_mean=recovered.mean(axis=0),grasps=g,com=c)
    result=dict(H3=H,H2=helmert(2),orthogonality_peak=float(np.max(abs(H.T@H-np.eye(2)))),
        common_orthogonality_peak=float(np.max(abs(H.T@np.ones(3)))),projector_peak=float(np.max(abs(H@H.T-(np.eye(3)-np.ones((3,3))/3)))),
        COM_recovery_peak=float(max(np.max(abs(r['recovered_COM']-r['owned_command'])) for r in rows)),
        COM_mean_peak=float(max(np.max(abs(r['COM_mean'])) for r in rows)),
        permutation_peak=float(max(np.max(abs(r['permutation_error'])) for r in rows)),
        legacy_n2_EEF_mean=orig['correction'].mean(axis=0),legacy_n2_COM_mean=recovered.mean(axis=0),
        legacy_n2_COM_violation_peak=float(np.max(abs(recovered.mean(axis=0)))),
        independent_modes=2,motion_dimension=12,physical_internal_dimension=12,
        same_dimension_does_not_identify_motion_and_wrench_spaces=True)
    result['passed']=all(result[key]<1e-10 for key in ('orthogonality_peak','common_orthogonality_peak','projector_peak','COM_recovery_peak','COM_mean_peak','permutation_peak'))
    write(OUT/'N3_RELATIVE_MODE_TESTS.json',result);return result


def communication_tests(cal):
    settings=RelativeReferenceSettings(position_gain_multiplier=1.8,velocity_gain_multiplier=1.8)
    receivers=[CoordinatedReference(cal['grasps'],cal['com'],settings) for _ in range(3)]
    pose=np.array([0,0,.5,1.,0,0,0]);poses,vel,acc=nominal_references(pose,np.zeros(6),np.zeros(6),cal['grasps'])
    timeline=[];bytes_=[];motion_bytes=[];deliveries=[]
    for tick in range(500):
        if tick%10==0:
            values=[];motion=[]
            for i in range(3):
                w=(i+1)*2.;t=tick*DT;z=np.ones(6)*1e-5*np.sin(w*t+i);v=np.ones(6)*1e-5*w*np.cos(w*t+i);a=-w*w*z
                actual=np.array([.8*z,.9*v]);values.append(Message(i,tick//10,tick,t,2,np.r_[z,v,a,actual.ravel()]).encode())
                motion.append(Message(i,tick//10,tick,t,1,np.r_[poses[i],vel[i]]).encode())
            bytes_.append(np.stack([np.frombuffer(w,dtype=np.uint8) for w in values]));motion_bytes.append(np.stack([np.frombuffer(w,dtype=np.uint8) for w in motion]))
            for i,r in enumerate(receivers):
                for j in (2,0,1):
                    r.receive(values[j],tick)
                    if i!=j:
                        deliveries.append([tick,j,i,2,len(values[j])]);deliveries.append([tick,j,i,1,len(motion[j])])
        started=__import__('time').perf_counter();rows=[r.sample(tick,poses,vel,acc,np.eye(3),np.zeros(3),np.zeros(3)) for r in receivers]
        timeline.append(dict(tick=tick,age_s=np.array([r['age_s'] for r in rows]),
            modal_ref=np.array([r['relative_reference_jet'] for r in rows]),modal_actual=np.array([r['relative_actual_jet'] for r in rows]),
            modal_command=np.array([r['relative_command'] for r in rows]),compute_s=__import__('time').perf_counter()-started))
    np.savez_compressed(OUT/'N3_COMMUNICATION_TIMELINE.npz',**{k:np.asarray([r[k] for r in timeline]) for k in timeline[0]},
        REF1_packet_bytes=np.array(bytes_),EEF_packet_bytes=np.array(motion_bytes),remote_deliveries=np.array(deliveries))
    negative={}
    def reject(name,fn):
        try:fn();negative[name]=False
        except (ValueError,RuntimeError):negative[name]=True
    wire=[Message(i,0,0,0.,2,np.zeros(30)).encode() for i in range(3)]
    r=AlignedRound(3);r.receive(wire[0],0);r.receive(wire[1],0)
    reject('incomplete_round',lambda:r.sample(0));r.receive(wire[2],0)
    reject('duplicate',lambda:r.receive(wire[2],0));reject('stale',lambda:r.sample(10))
    reject('future',lambda:AlignedRound(3).receive(Message(0,1,10,.01,2,np.zeros(30)).encode(),0))
    reject('foreign_sender',lambda:AlignedRound(3).receive(Message(3,0,0,0.,2,np.zeros(30)).encode(),0))
    reject('truncated_wire',lambda:Message.decode(wire[0][:-8]))
    reject('off_epoch',lambda:Message(0,0,1,.001,2,np.zeros(30)))
    mixed=AlignedRound(3);mixed.receive(wire[0],0)
    reject('mixed_timestamps',lambda:mixed.receive(Message(1,0,0,.0001,2,np.zeros(30)).encode(),0))
    ages=np.array([r['age_s'] for r in timeline]);commands=np.array([r['modal_command'] for r in timeline])
    result=dict(control_tick_calls=500,receiver_local_samples=1500,communication_epochs=50,dt=DT,
        actual_remote_deliveries=len(deliveries),REF1_wire_bytes=272,EEF_wire_bytes=136,
        remote_wire_bytes=sum(x[-1] for x in deliveries),maximum_packet_age_s=float(ages.max()),
        receiver_command_difference=float(np.max(abs(commands[:,1:]-commands[:,:1]))),negative_tests=negative,
        fallback='stop before actuation at missing/future/stale round; never replace with current remote truth',
        clock_scope='500 actual software coordination iterations on1ms logical clock; no plant integration, no hard-real-time claim')
    result['passed']=all(negative.values()) and result['receiver_command_difference']==0 and np.allclose(ages,np.tile((np.arange(500)%10)[:,None]*DT,(1,3)),rtol=0,atol=1e-15)
    write(OUT/'THREE_PARTY_COMMUNICATION_TESTS.json',result);return result


def execution_tests(cal,m,d):
    r=Runtime(m,d,XML,cal);r.acquisition.collect(m,d)
    pose=np.array([0.,0,.5,1,0,0,0]);row=r.compute(pose,np.zeros(6),np.zeros(6))
    data={k:row[k] for k in ('primary_acceleration','correction','final_eef_acceleration','joint_acceleration','torque_requested','nominal_bias','static_torque','tau_P','tau_D','actuator_blocks','offline_C2_extrema','gamma','local_compute_s','compute_total_s','contacts','residual','desired_contact','hf_x','hf_v','hf_acceleration','F_I_est18','P_I_est18','Common_est')}
    data['RBF_torque']=np.array([p['tau_E'] for p in row['rbf_proposals']]);data['H']=helmert(3)
    np.savez_compressed(OUT/'N3_EXECUTION_RECONSTRUCTION.npz',**data)
    # Full frozen-state controller permutation, carrying static priors with the
    # physical instances rather than reassigning them by a new label.
    permutation=np.array([2,0,1]);m2,d2=make_state();entries=registry(m2,order=permutation)
    for label,physical in enumerate(permutation):entries[label]['rbf_template']=int(physical%2)
    cal2=dict(cal,grasps=cal['grasps'][permutation]);other=Runtime(m2,d2,XML,cal2,entries=entries);other.acquisition.collect(m2,d2)
    mb,db=make_state();history_base=Runtime(mb,db,XML,cal);history_base.acquisition.collect(mb,db)
    rng=np.random.default_rng(260028);histories=[]
    for i,node in enumerate(history_base.locals):
        histories.append(dict(weights={k:rng.normal(size=w.shape)*1e-4 for k,w in node.weights.items()},
            qdot=rng.normal(size=6)*1e-4,reach=rng.normal(size=6)*1e-3,
            x=rng.normal(size=6)*np.r_[[3e-6]*3,[3e-5]*3],v=rng.normal(size=6)*np.r_[[1e-5]*3,[1e-4]*3]))
    for target,order in ((history_base,np.arange(3)),(other,permutation)):
        for logical,physical in enumerate(order):
            h=histories[physical];target.locals[logical].weights=copy.deepcopy(h['weights'])
            target.locals[logical].reference._qdot_r=h['qdot'].copy();target.locals[logical].update_count=10
            target.controller.reach_filter_state_by_arm[logical]=h['reach'].copy()
            target.hf_nodes[logical].core.x=h['x'].copy();target.hf_nodes[logical].core.v=h['v'].copy()
    baseline_history=history_base.compute(pose,np.zeros(6),np.zeros(6));permuted=other.compute(pose,np.zeros(6),np.zeros(6))
    permerr=float(np.max(abs(permuted['torque_requested'].reshape(3,6)[np.argsort(permutation)]-baseline_history['torque_requested'].reshape(3,6))))
    weight_error=max(np.max(abs(other.locals[logical].weights[k]-history_base.locals[physical].weights[k])) for logical,physical in enumerate(permutation) for k in ('M','C','B','G'))
    np.savez_compressed(OUT/'N3_EXECUTION_PERMUTATION.npz',permutation=permutation,
        baseline_torque=baseline_history['torque_requested'].reshape(3,6),permuted_torque=permuted['torque_requested'].reshape(3,6),
        initial_qdot=[h['qdot'] for h in histories],initial_HF_x=[h['x'] for h in histories],initial_HF_v=[h['v'] for h in histories],
        initial_reaching=[h['reach'] for h in histories],RBF_update_error_peak=weight_error,
        **{f'initial_arm{i}_{k}':h['weights'][k] for i,h in enumerate(histories) for k in ('M','C','B','G')},
        **{f'baseline_updated_arm{i}_{k}':l.weights[k] for i,l in enumerate(history_base.locals) for k in ('M','C','B','G')},
        **{f'permuted_updated_arm{i}_{k}':l.weights[k] for i,l in enumerate(other.locals) for k in ('M','C','B','G')})
    # Two identical software tick0 histories, then a tick1 remote-only state
    # mutation while OWN measurements and all communication bytes stay fixed.
    fire=[]
    for mutated in (False,True):
        mm,dd=make_state();rr=Runtime(mm,dd,XML,cal);rr.acquisition.collect(mm,dd)
        rr.compute(pose,np.zeros(6),np.zeros(6));dd.time=.001
        if mutated:
            dd.qpos[rr.entries[2]['joint_qpos']]+=.0002;dd.qvel[rr.entries[2]['joint_dof']]+=.01
            mujoco.mj_forward(mm,dd)
        out=rr.compute(pose,np.zeros(6),np.zeros(6));fire.append(out)
    fire_error=float(np.max(abs(fire[0]['torque_requested'][:6]-fire[1]['torque_requested'][:6])))
    np.savez_compressed(OUT/'REMOTE_TRUTH_FIREWALL.npz',baseline_local0_torque=fire[0]['torque_requested'][:6],
        mutated_remote_local0_torque=fire[1]['torque_requested'][:6],baseline_mode=fire[0]['REF1']['relative_command'],mutated_mode=fire[1]['REF1']['relative_command'])
    independence=all(not np.shares_memory(r.locals[i].weights[k],r.locals[j].weights[k]) for i in range(3) for j in range(i) for k in ('M','C','B','G'))
    independence&=all(not np.shares_memory(r.hf_nodes[i].core.x,r.hf_nodes[j].core.x) for i in range(3) for j in range(i))
    result=dict(frozen_state_computation_only=True,physical_steps=0,G0_not_run_pending_structural_gate=True,
        actuator_blocks=r.actuators,total_output_size=len(row['torque_requested']),torque_peak_Nm=float(np.max(abs(row['torque_requested']))),
        finite=bool(np.isfinite(row['torque_requested']).all()),joint_limits_ok=row['joint_limits_ok'],
        independent_RBF_HF_state=bool(independence),update_counts=[l.update_count for l in r.locals],
        unified_acceleration_residual=float(np.max(abs(row['final_eef_acceleration']-row['primary_acceleration']-row['correction']))),
        torque_reconstruction_error=float(np.max(abs(row['torque_requested']-(row['nominal_bias']+row['static_torque']+row['tau_P']+row['tau_D']+data['RBF_torque'].ravel())))),
        permutation_torque_peak=permerr,permutation_nonzero_RBF_weight_update_peak=float(weight_error),
        permutation_history_note='fixed seed260028 small nonzero controller-state software fixture; not a physical rollout or gain change',
        remote_truth_local0_torque_difference=fire_error,
        same_coordination_after_remote_mutation=bool(np.array_equal(fire[0]['REF1']['relative_command'],fire[1]['REF1']['relative_command'])),
        gamma=row['gamma'],R1_enabled=False,C2_enabled=False,
        offline_C2_position_ratio_max=float(np.max(row['offline_C2_extrema'][:,0]/np.asarray(frozen_config()['HF']['displacement']))),
        offline_C2_velocity_ratio_max=float(np.max(row['offline_C2_extrema'][:,1]/np.asarray(frozen_config()['HF']['velocity']))),
        compute_wall_s=row['compute_total_s'],local_wall_s=row['local_compute_s'])
    result['passed']=bool(result['finite'] and result['joint_limits_ok'] and result['independent_RBF_HF_state'] and result['total_output_size']==18
        and result['torque_peak_Nm']<80 and max(result['unified_acceleration_residual'],result['torque_reconstruction_error'],permerr,weight_error,fire_error)<1e-9
        and result['same_coordination_after_remote_mutation'])
    write(OUT/'N3_EXECUTION_RECONSTRUCTION.json',result);return result


def observer_tests(m):
    source=ROOT/'results/g2a_n3_physical_observer_qualification_v1';formal=load(source/'FORMAL_OBSERVER_REPLAY.npz')
    obs=NArmWrenchEstimator(m,registry(m));outputs=[];reference=[];times=[];ages=[];case=[]
    for cid,folder in enumerate(sorted((source/'cases').iterdir())):
        with gzip.open(folder/'PACKETS.pkl.gz','rb') as stream:packets=pickle.load(stream)
        baseline=load(folder/'EVALUATED.npz')['formal_replay']
        new=np.array([obs.estimate(batch) for batch in packets]);outputs.extend(new);reference.extend(baseline)
        times.extend([batch[0].timestamp for batch in packets]);ages.extend([batch[0].sample_available_time-batch[0].timestamp for batch in packets]);case.extend([cid]*len(packets))
    values=np.array(outputs);ref=np.array(reference)
    np.savez_compressed(OUT/'N3_OBSERVER_OUTPUTS.npz',case_id=case,time_s=times,measurement_age_s=ages,estimate=values,G2A_reference=ref,
        arm_id=np.arange(3),axes=['Fx','Fy','Fz','Tx','Ty','Tz'],frame='world',reference='EEF',provenance='replay G2A saved physical samples, no new physics')
    ci=load(source/'COMMON_INTERNAL_RECONSTRUCTION.npz');decomposed=[decompose_contacts(w,G) for w,G in zip(values,ci['G'])]
    internal=np.array([x['Internal'] for x in decomposed]);common=np.array([x['Common'] for x in decomposed]);PI=np.array([x['projector'] for x in decomposed])
    np.savez_compressed(OUT/'N3_PHYSICAL_INTERNAL_REPLAY.npz',case_id=case,time_s=times,G=ci['G'],P_I=PI,contacts=values,
        Internal18=internal,Common6=common,G2A_Internal18=ci['internal'],G2A_Common6=ci['common'],
        frame='world',reference='each ownEEF; Common at payloadCOM',source='G2A physical geometry replay, no new G2B closed loop')
    internal_delta=float(np.max(abs(internal-ci['internal'])));common_delta=float(np.max(abs(common-ci['common'])))
    result=dict(passed=np.array_equal(values,ref) and max(internal_delta,common_delta)<1e-10,
        maximum_delta=float(np.max(abs(values-ref))),samples=len(values),
        Physical_Internal_replay_peak=internal_delta,Physical_Common_replay_peak=common_delta,
        phase_age_peak=float(np.max(ages)),G2A_source=str(source),new_physical_steps=0,oracle_used_as_feedback=False)
    write(OUT/'OBSERVER_INTERFACE_TESTS.json',result);return result


def run():
    def forbidden_step(*args,**kwargs):raise AssertionError('physical integration forbidden until all structure gates pass')
    with patch.object(mujoco,'mj_step',forbidden_step):
        m,d=make_state();cal=calibration_n3(m);write(OUT/'FROZEN_N3_CALIBRATION.json',cal)
        results=dict(primary=primary_tests(cal),relative=reference_tests(cal),communication=communication_tests(cal),
            execution=execution_tests(cal,m,d),observer=observer_tests(m))
    write(OUT/'STRUCTURAL_RESULTS.json',results)
    print({k:v['passed'] for k,v in results.items()},flush=True)


if __name__=='__main__':run()
