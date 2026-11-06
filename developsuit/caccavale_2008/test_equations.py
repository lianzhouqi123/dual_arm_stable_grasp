"""Independent identities and physical sign tests, including source failures."""
import ast,json,traceback
import mujoco
import numpy as np
import pinocchio as pin
from scipy.linalg import expm
from .common import *
from .controller import *
from developsuit.published_baselines_v2.common import load_data,clone_setup,Measurements,hard_safety


def main():
    parameters=json.loads((OUT/'PARAMETERS_FROZEN_BEFORE_PHYSICS.json').read_text())['adapted']
    records=[]
    def check(name,group,fn,source_condition=False):
        try:
            detail=fn();passed=bool(detail.pop('passed',True));error=None
        except Exception as ex:passed=False;detail={};error=traceback.format_exc()
        records.append(dict(name=name,group=group,passed=passed,source_condition=source_condition,detail=detail,error=error))
        print(name,passed,flush=True)
    rng=np.random.default_rng(62008)
    points=np.array([[-.22,0.,0.],[.22,.02,.01]]);origin=np.array([.02,-.03,.01]);W=grasp(points,origin)
    h=rng.normal(size=12);common,op,hi,V,P,inverse=split_wrench(W,h)
    check('A1_wrench_moment_transport','grasp',lambda:dict(passed=np.allclose(common,np.r_[h[:3]+h[6:9],h[3:6]+h[9:]+np.cross(points[0]-origin,h[:3])+np.cross(points[1]-origin,h[6:9])]),net=common))
    check('A1_rank6_null_dimension6','grasp',lambda:dict(passed=np.linalg.matrix_rank(W)==6 and V.shape==(12,6),shape=V.shape))
    check('A1_internal_closure_and_contact_reconstruction','grasp',lambda:dict(passed=np.max(abs(W@hi))<1e-12 and np.max(abs(op+hi-h))<1e-12,closure_max=float(abs(W@hi).max()),reconstruction_max=float(abs(op+hi-h).max())))
    check('A1_projector_and_right_inverse','grasp',lambda:dict(passed=np.allclose(P@P,P) and np.allclose(P,P.T) and np.allclose(W@inverse,np.eye(6))))
    force=np.zeros(12);force[0]=1.;force[6]=-1.
    # Non-collinear grasp points can also require balancing contact moments.
    squeezing=V@np.array([1.,-.3,.2,.1,.1,-.1])
    check('A1_positive_negative_wrench_linearity','grasp',lambda:dict(passed=np.allclose(split_wrench(W,-squeezing)[2],-split_wrench(W,squeezing)[2])))
    U=Rotation.from_rotvec([.3,-.2,.1]).as_matrix();B=np.zeros((12,12))
    for j in range(4):B[3*j:3*j+3,3*j:3*j+3]=U
    Wu=grasp(points@U.T,origin@U.T)
    check('A1_rigid_frame_covariance','grasp',lambda:dict(passed=np.allclose(split_wrench(Wu,B@h)[2],B@hi,atol=1e-12)))
    zero=np.zeros(3);I=np.eye(3);kp=np.array([650.,650.,800.]);ko=np.array([1.5,1.5,10.])
    check('A2_geometric_zero_error','spring',lambda:dict(passed=np.array_equal(spring(zero,I,zero,I,kp,ko)[0],np.zeros(6))))
    for sign in [-1,1]:
        check(f'A2_single_axis_rotation_{sign}','spring',lambda sign=sign:dict(passed=spring(zero,Rotation.from_rotvec([sign*.01,0,0]).as_matrix(),zero,I,kp,ko)[0][3]*sign>0))
    pd=np.array([.02,-.03,.01]);pr=np.array([-.01,.02,.03]);Rd=Rotation.from_rotvec([.1,.2,-.2]).as_matrix();Rr=Rotation.from_rotvec([-.3,.1,.1]).as_matrix()
    se,_=spring(pd,Rd,pr,Rr,kp,ko);su,_=spring(U@pd,U@Rd,U@pr,U@Rr,kp,ko)
    check('A2_finite_spring_covariance','spring',lambda:dict(passed=np.allclose(su,rotate6(U,se),atol=1e-12)))
    eps=1e-6;small=spring(zero,Rotation.from_rotvec([eps,-eps,eps]).as_matrix(),zero,I,kp,ko)[0][3:]
    check('A2_small_angle_rotational_stiffness','spring',lambda:dict(passed=np.allclose(small/eps,np.array(ko)*[1,-1,1],atol=2e-5)))
    # Physical static load: Eq2 says he=g. Printed Eq22 then yields -2g.
    desired=dict(p=zero.copy(),R=I.copy(),v=np.zeros(6),a=np.zeros(6));s=MotionState(zero,I,np.zeros(6))
    gravity=np.r_[0.,0.,parameters['mass_kg']*9.81,0.,0.,0.]
    a,terms=external_acceleration(s,desired,gravity,parameters)
    check('A2_EQ22_PHYSICAL_STATIC_EQUILIBRIUM','external_source',lambda:dict(passed=np.linalg.norm(a)<1e-12,
        acceleration_world=a,raw_continuous_body_acceleration=terms['external_raw_continuous_body_acceleration'],
        expected_equilibrium=np.zeros(6),right_hand_static_residual=-2*gravity,reason='Eq2 he=g; printed Eq22 right side=-he-g=-2g'),True)
    d2={**desired,'p':np.array([0.,.001,0.])}
    sa,st=external_acceleration(s,d2,-gravity,parameters)
    check('A2_EQ22_SPRING_RESTORING_DIRECTION','external_source',lambda:dict(passed=sa[1]>0,
        artificial_cancel_gravity_input=-gravity,desired_y=.001,actual_reference_acceleration_y=float(sa[1]),
        reason='Cancels constant printed bias to isolate sign: +hDelta on LHS gives negative restoring acceleration'),True)
    check('A2_external_implicit_equation_reconstruction','numerical',lambda:dict(passed=abs(terms['external_equation_residual']).max()<1e-12,max_residual=float(abs(terms['external_equation_residual']).max())))
    ds={**desired,'a':np.array([.2,-.1,.3,.01,.02,.03])}
    fwd,ft=external_acceleration(s,ds,-gravity,parameters)
    check('A2_external_inertial_feedforward_retained','structure',lambda:dict(passed=np.linalg.norm(fwd)>0 and np.allclose(ft['external_equation_residual'],0),body_acceleration=fwd))
    vd=np.ones(6)*.01;diss=-vd@np.diag(parameters['D_external'])@vd
    check('A2_damping_power_nonpositive','spring',lambda:dict(passed=diss<0,power=float(diss)))
    ia,it=internal_acceleration(MotionState(zero,I,np.zeros(6)),desired,np.zeros(6),parameters)
    check('A3_zero_internal_equilibrium','internal',lambda:dict(passed=np.array_equal(ia,np.zeros(6))))
    for axis in [0,1,2,3,4,5]:
        ht=np.zeros(6);ht[axis]=1.;ap,tp=internal_acceleration(MotionState(zero,I,np.zeros(6)),desired,ht,parameters)
        an,tn=internal_acceleration(MotionState(zero,I,np.zeros(6)),desired,-ht,parameters)
        check(f'A3_axis{axis}_signed_second_order_acceleration','internal',lambda axis=axis,ap=ap,an=an,tp=tp:dict(passed=ap[axis]<0 and np.allclose(an,-ap) and np.max(abs(tp['internal_equation_residual']))<1e-12,
            positive_robot_on_object_reference_acceleration=ap))
    # Independent 1D exact continuous second-order response checks the entire
    # mass/damper/spring path, rather than mirroring its implementation.
    test_p={**parameters,'Kp_internal':[370.]*3,'D_internal':[1000.]*3+[80.]*3,'M_internal':[2.]*6}
    st=MotionState(zero,I,np.zeros(6));history=[]
    for k in range(1000):
        aa,_=internal_acceleration(st,desired,np.array([1.,0,0,0,0,0]),test_p);st.advance(aa);history.append(np.r_[st.p,st.v])
    F=np.array([[0.,1.,0.],[-370./2,-1000./2,-1./2],[0.,0.,0.]])
    exact=expm(F)@np.array([0.,0.,1.])
    check('A3_constant_force_1s_second_order_response','internal',lambda:dict(passed=st.p[0]<0 and abs(st.p[0]-exact[0])<5e-7 and np.isfinite(history).all(),displacement=float(st.p[0]),independent_continuous_exact=float(exact[0]),error=float(abs(st.p[0]-exact[0]))))
    moving=dict(p=pd,R=Rd,v=np.array([.1,-.2,.1,.2,.1,-.1]),a=np.array([.2,.3,-.1,.01,.02,.03]))
    ma,_=internal_acceleration(MotionState(moving['p'],moving['R'],moving['v']),moving,np.zeros(6),parameters)
    check('A3_rigid_moving_zero_input_acceleration','internal',lambda:dict(passed=np.allclose(ma,moving['a'],atol=1e-12)))
    model=mujoco.MjModel.from_xml_path(str(plant.XML_DEFAULT));model.opt.timestep=DT
    data=load_data(INPUT/'S1_full_mjdata.pkl.gz',model);setup=clone_setup(model,data);io=Measurements(setup);local=io.local()
    arm=io.bias.arms[0];root=local['root_poses'][0];q=local['q'][0]
    vroot=np.array([.03,-.02,.01,.1,-.08,.07]);dq=np.array([.1,-.08,.03,.02,-.01,.04]);qdd=np.array([.3,-.2,.1,-.1,.06,.02]);aroot=np.array([.2,-.1,.03,.1,.2,-.1])
    ev=arm.evaluate(root,vroot,q,dq)
    check('A4_first_order_mobile_velocity_identity','kinematics',lambda:dict(passed=np.allclose(ev.eef_twist_world,ev.jacobian_q@dq+ev.jacobian_base@vroot)))
    zero_base=arm.evaluate(root,np.zeros(6),q,dq)
    check('A4_fixed_base_velocity_identity','kinematics',lambda:dict(passed=np.allclose(zero_base.eef_twist_world,zero_base.jacobian_q@dq)))
    qpin,vpin=arm.state_vectors(root,vroot,q,dq);effect=np.r_[aroot[:3]-np.cross(vroot[3:],vroot[:3]),aroot[3:]]
    apin=np.r_[arm.base_velocity_pin(root,effect),qdd]
    eps=1e-6
    before=arm.frame_twist(qpin,vpin);after=arm.frame_twist(pin.integrate(arm.model,qpin,eps*vpin+.5*eps**2*apin),vpin+eps*apin)
    analytic=ev.jacobian_q@qdd+ev.frame_bias_acceleration+ev.jacobian_base@effect
    check('A4_full_second_order_mobile_FD_reconstruction','kinematics',lambda:dict(passed=np.max(abs((after-before)/eps-analytic))<2e-6,max_error=float(abs((after-before)/eps-analytic).max())))
    shifted=q.copy();shifted[1]+=eps;ee=arm.evaluate(root,vroot,shifted,dq)
    fd=np.r_[(ee.eef_pose_world[:3]-ev.eef_pose_world[:3])/eps,Rotation.from_matrix(rot(ee.eef_pose_world)@rot(ev.eef_pose_world).T).as_rotvec()/eps]
    check('A4_Jacobian_direction_from_configuration_FD','kinematics',lambda:dict(passed=np.max(abs(fd-ev.jacobian_q[:,1]))<1e-6,max_error=float(abs(fd-ev.jacobian_q[:,1]).max())))
    target=dict(p=ev.eef_pose_world[:3],R=rot(ev.eef_pose_world),v=ev.eef_twist_world,a=analytic)
    recovered,cl=clik_acceleration(ev,target,vroot,aroot,parameters)
    check('A4_CLIK_acceleration_recovers_prescribed_joint_acceleration','kinematics',lambda:dict(passed=np.max(abs(recovered-qdd))<1e-9,max_error=float(abs(recovered-qdd).max())))
    pid=JointPID(parameters);tp,logs=pid.step(np.ones(6)*.01,np.ones(6)*.02,np.zeros(6),np.zeros(6))
    check('A4_PID_polarity_integral_and_decomposition','PID',lambda:dict(passed=(tp>0).all() and np.allclose(tp,logs['pid_tau_position']+logs['pid_tau_velocity']+logs['pid_tau_integral']) and np.allclose(pid.integral,.00001)))
    grasps=np.asarray(json.loads((ROOT/'configs/rbf_v3_grasp_calibration.json').read_text())['grasp_pose_object'])
    task=dict(np.load(OUT/'task_schedule.npz'));idx=16000;target=tuple(task[k][idx] for k in ['desired_pose','desired_twist','desired_acceleration'])
    modes=[]
    for mode in MODES:
        c=CaccavaleAdapted(parameters,mode,local,grasps,io.bias.arms,target);tau,extra=c.step(float(data.time),idx,local,target)
        modes.append((mode,tau,extra))
    check('A5_all_four_modes_finite_and_PID_pure','structure',lambda:dict(passed=all(np.isfinite(t).all() and np.allclose(t,e['pid_tau_position']+e['pid_tau_velocity']+e['pid_tau_integral']) for mode,t,e in modes)))
    check('A5_OFF_has_exact_reference_bypass','structure',lambda:dict(passed=all(np.array_equal(e['external_displacement'],np.zeros(3)) for mode,t,e in modes if mode in ['C0','C1']) and all(np.array_equal(e['internal_displacement'],np.zeros((2,3))) for mode,t,e in modes if mode in ['C0','C2'])))
    check('A5_independent_initial_q_reference_and_zero_integral','structure',lambda:dict(passed=all(np.array_equal(e['clik_q'],local['q']) and np.array_equal(e['pid_integral_position'],np.zeros((2,6))) for mode,t,e in modes)))
    integration_errors=[];switch_checks=[]
    switcher=CaccavaleAdapted(parameters,'C0',local,grasps,io.bias.arms,target)
    for step,mode in enumerate(['C0','C1','C3','C2','C0']):
        switcher.mode=mode;oldq=switcher.qr.copy();olddq=switcher.dqr.copy()
        tau,e=switcher.step(float(data.time)+step*DT,idx+step,local,target)
        integration_errors.append(float(abs(switcher.qr-(oldq+DT*olddq+.5*DT**2*e['clik_ddq'])).max()))
        integration_errors.append(float(abs(switcher.dqr-(olddq+DT*e['clik_ddq'])).max()))
        switch_checks.append(bool(np.isfinite(tau).all() and (mode not in ['C0','C2'] or np.array_equal(e['internal_displacement'],np.zeros((2,3)))) and (mode not in ['C0','C1'] or np.array_equal(e['external_displacement'],np.zeros(3)))))
    check('A5_actual_joint_reference_state_integration','structure',lambda:dict(passed=max(integration_errors)<1e-14,max_error=max(integration_errors),roundoff_tolerance=1e-14))
    check('A5_C0_C1_C3_C2_C0_live_mode_switch_semantics','structure',lambda:dict(passed=all(switch_checks),sequence=['C0','C1','C3','C2','C0']))
    tree=ast.parse((CODE/'controller.py').read_text());imports=[ast.unparse(n) for n in ast.walk(tree) if isinstance(n,(ast.Import,ast.ImportFrom))]
    check('A5_no_previous_controller_or_MuJoCo_import','information',lambda:dict(passed=not any(any(word in line for word in ['mujoco','developsuit','rbf','Primary','Carriero']) for line in imports),imports=imports))
    check('A5_timestamp_and_both_PID_refresh','information',lambda:dict(passed=all(e['centralized_sensor_time']<data.time and np.array_equal(e['PID_refresh_index'],[idx,idx]) for mode,t,e in modes)))
    def safety_reject():
        try:hard_safety(setup,np.ones(12)*80.)
        except RuntimeError as ex:return dict(passed='torque' in str(ex),reason=str(ex))
        return dict(passed=False)
    check('A5_original80Nm_rejection_still_active','safety',safety_reject)
    implementation=[x for x in records if not x['source_condition']];source=[x for x in records if x['source_condition']]
    result=dict(completed=True,recorded_at=now(),tests=records,
        implementation_identity_tests_pass=all(x['passed'] for x in implementation),
        C0_C1_math_interface_gate_pass=all(x['passed'] for x in implementation),
        printed_external_source_physical_conditions_pass=all(x['passed'] for x in source),
        full_original_controller_qualification_pass=all(x['passed'] for x in records),
        blocked_conditions=[x['name'] for x in records if not x['passed']],
        C3_only_allowed_as_printed_equation_diagnostic=True,
        no_corrected_external_law_or_gain_search=True)
    write_json(OUT/'PHASE_A_RESULTS.json',result)
    verify();print('Implementation identities',result['implementation_identity_tests_pass'],'full source qualification',result['full_original_controller_qualification_pass'])


if __name__=='__main__':main()
