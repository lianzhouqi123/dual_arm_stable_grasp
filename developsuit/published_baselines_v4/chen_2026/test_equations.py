"""Small independent tests, including source inconsistencies as failures of claims."""
import copy,json,hashlib
import numpy as np
from scipy.spatial.transform import Rotation
from .configuration import OUT,ROOT,PARAMETERS,freeze
CANDIDATES=[PARAMETERS]
from .geometry import (R,quat,point,move,chart,pose,A,Adot,reconstruct,object_dynamics,coupled_dynamics)
from .controller import sig,positive_adapt,Bus,Node,ChenAdapted

def write(path,data):path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')

def dob_counterexample():
    # Entire printed21+23, adaptation and velocity feedback; unit scalar M=1.
    # d enters plant vdot=tau-d. No observer term is flipped in isolation.
    dt=.0001;v=vs=vd=0.;l3=l5=.1;p=CANDIDATES[0];rows=[];d=1.
    for k in range(20000):
        fhat=vd-p['lambda4']*v;tau=-2*v+fhat;s=v-vs;z=l3*np.sign(s)
        acceleration_est=tau-fhat
        vsdot=acceleration_est+.1*sig(s,.5)+.1*sig(s,1.2)+z
        vddot=.1*acceleration_est+.1*sig(z,.5)+.1*sig(z,1.2)+l5*np.sign(z)
        drive3=abs(s);drive5=abs(z)
        # Explicit dt sufficiently small; no gain clipping or sign adjustment.
        l3+=dt*(2*drive3-.1*l3**.5-.1*l3**1.2)
        l5+=dt*(2*drive5-.1*l5**.5-.1*l5**1.2)
        v+=dt*(tau-d);vs+=dt*vsdot;vd+=dt*vddot
        if k%10==0:rows.append([k*dt,v,fhat,vs,vd,s,z,l3,l5,tau])
    a=np.asarray(rows);np.savez_compressed(OUT/'DOB_printed_complete_scalar.npz',time=a[:,0],v=a[:,1],fhat=a[:,2],vsigma=a[:,3],vd=a[:,4],Ssigma=a[:,5],varsigma=a[:,6],lambda3=a[:,7],lambda5=a[:,8],tau=a[:,9])
    # Exact sign mismatch at Sdot=0 from22: varsigma=-M^-1(f-fhat),
    # whereas paragraph following22 writes the plus sign.
    return dict(full_printed21_23_and_control_pair=True,plant='vdot=tau-1; tau=-2v+fhat',
        dt_s=dt,duration_s=2.,true_disturbance=1.,final_fhat=float(a[-1,2]),
        final_velocity=float(a[-1,1]),max_abs_fhat=float(np.max(abs(a[:,2]))),
        initial_wrong_injection_sign=float(a[1,6]),
        equilibrium_algebra='Eq22 at Sdot=0 gives varsigma=-Mbar^-1(f-fhat), source sentence claims plus',
        fixed_time_qualification_pass=False,
        interpretation='Printed dynamics retained. This counterexample is not a proof about all parameters or physical plant; no hidden DOB sign repair.')

def main():
    freeze();checks=[]
    def check(name,test):
        value=test();checks.append(dict(name=name,passed=True,details=value))
    rng=np.random.default_rng(20261022)
    def frame():
        r=np.array([.2,-.1,.03]);v=rng.normal(size=6);f=rng.normal(size=6)
        error=abs(f@(point(r)@v)-(point(r).T@f)@v);assert error<1e-14
        fonly=np.array([0.,1.,0.,0.,0.,0.]);assert np.allclose(move(fonly,r,np.zeros(3))[3:],np.cross(r,fonly[:3]))
        return dict(power_error=error)
    check('wrench reference/sign/order/power',frame)
    def orientation():
        x=np.r_[[.1,.2,.3],[.2,-.4,.5]];dx=rng.normal(size=6);eps=1e-7
        r0=R(pose(x));r1=R(pose(x+eps*dx));w=Rotation.from_matrix(r1@r0.T).as_rotvec()/eps
        er=float(np.max(abs(w-(A(x)@dx)[3:])));assert er<2e-7
        gr=np.array([.22,0.,0.,1.,0.,0.,0.]);obj=pose(x);ee=np.r_[obj[:3]+R(obj)@gr[:3],obj[3:]]
        jo=point(R(obj)@gr[:3]);p2,x2,dx2,j2=reconstruct(ee,jo@A(x)@dx,gr)
        assert np.max(abs(x2-x))<1e-14 and np.max(abs(dx2-dx))<1e-13
        return dict(angular_velocity_error=er,rigid_reconstruction_error=float(np.max(abs(x2-x))))
    check('SO3/object/local 6D kinematics',orientation)
    def communication():
        bus=Bus();p=[dict(phat=np.ones(6)*i,vhat=np.ones(6)*i,force_ref=np.ones(6),reference_point=np.zeros(3)) for i in range(2)]
        bus.publish(16,.016,p);p[0]['phat'][:]=99;bus.receive(16);assert bus.peer(1) is None
        bus.receive(17);assert np.all(bus.peer(1)['phat']==0)
        assert bus.age(1,.017)==.0010000000000000009
        bus.publish(17,.017,p);assert len(bus.events)==2
        return dict(packet_bytes=bus.events[0]['payload_bytes'],latency_ms=1,period_ms=2)
    check('causal immutable messages distinct from events',communication)
    def estimator():
        p=CANDIDATES[0];n=Node(1,p,np.array([0.,0.,0.,1.,0.,0.,0.]));peer=dict(phat=np.ones(6)*.001,vhat=np.zeros(6))
        dp,dv,_,_=n.estimate(peer,None);assert (dp>0).all()
        before=dp.copy();peer2=copy.deepcopy(peer);peer2['phat']*=-1
        assert (n.estimate(peer2,None)[0]<0).all()
        for k in range(1000):
            dp,dv,_,_=n.estimate(peer,None);n.phat+=.002*dp;n.vhat+=.002*dv
        assert np.isfinite(n.phat).all()
        return dict(initial_direction=before.tolist(),constant_reference_final_error=float(np.max(abs(n.phat-peer['phat']))),
                    exact_discrete_fixed_time_claim=False)
    check('distributed reference direction and finite discrete state',estimator)
    def equations():
        p=CANDIDATES[0];n=Node(0,p,np.array([0.,0.,0.,1.,0.,0.,0.]));n.seeded=True
        dyn=dict(x=np.zeros(6),dx=np.zeros(6),pose=np.array([0.,0.,0.,1.,0.,0.,0.]),eef_point=np.zeros(3),wrench_map=np.eye(6),
            hbar=np.zeros(6),Mbar=np.eye(6),B=np.eye(6),J=np.eye(6),arm_bias=np.zeros(6),arm_curvature=np.zeros(6),payload_bias=np.zeros(6),
            drift=np.zeros(6),drift_dot=np.zeros(6),jdot=np.zeros((6,6)),sigma_min=1.,Mbar_sigma_min=1.)
        tau,e,_=n.calculate(0,0,dyn,np.zeros(6),None,(np.zeros(6),np.zeros(6)))
        assert np.max(abs(tau))==0
        n=Node(0,p,np.array([0.,0.,0.,1.,0.,0.,0.]));n.seeded=True;dyn['x'][0]=.001
        tau,e,_=n.calculate(0,0,dyn,np.zeros(6),None,(np.zeros(6),np.zeros(6)))
        assert tau[0]<0
        assert np.max(abs(e['tau_request']-e['tau_motion']-e['tau_internal']))<1e-13
        assert np.max(abs(e['tau_motion']-e['tau_equivalent']-e['tau_robust']-e['tau_disturbance']))<1e-13
        return dict(zero_error_equilibrium=True,positive_position_error_torque=float(tau[0]),filter_and_two_integrals_present=True)
    check('two-loop/filter/zero/sign/total torque algebra',equations)
    def internal():
        d=np.array([1.,-2.,3.,-4.,5.,-6.]);dot=sig(-d,.5)+sig(-d,1.2)
        assert np.all(dot*d<0)
        a=positive_adapt(np.ones(6)*1e-8,np.zeros(6),CANDIDATES[0],.002)
        assert (a>=0).all() and (a<=1e-8).all()
        return dict(integral_negative_feedback_all_six_axes=True,positive_leakage_min=float(a.min()))
    check('internal integral direction and adaptation positivity',internal)
    def events():
        p=CANDIDATES[0];n=Node(0,p,np.array([0.,0.,0.,1.,0.,0.,0.]));n.held=np.ones(6)
        # Rule itself: norm-error zero holds, >threshold triggers. Vector rule
        # is explicit, unlike source Table3 jointwise counts not specified by51.
        s=np.zeros(6);g=n.Gamma;threshold=p['delta1']*np.linalg.norm(s)+p['delta2']+g/p['gamma1']
        assert threshold==.6
        assert p['gamma1']*(p['delta2']-0)+g>0
        assert p['gamma1']*(p['delta2']-(threshold+1))+g<=0
        return dict(vector_threshold_Nm=threshold,check_dt_s=.002,no_continuous_Zeno_proof_claim=True)
    check('event trigger hold and threshold',events)
    # Existing C1 audited matrices are original-plant diagnostic data only.
    def actuation():
        old=ROOT/'results/p7_c1_published_baseline_physical_adaptation_v2';results={}
        for s in ['S1','S2']:
            a=dict(np.load(old/f'{s}_actuation_matrices.npz'))
            error=float(np.max(abs(a['Jc']@a['Nc'])));rank=int(np.linalg.matrix_rank(a['reduced_drive']))
            mineig=float(np.linalg.eigvalsh(a['M_effective']).min());assert error<1e-10 and rank==12 and mineig>0
            np.savez_compressed(OUT/f'{s}_read_only_drive_diagnostic.npz',**a)
            results[s]=dict(nv=a['M'].shape[0],arm_motors=a['Ba'].shape[1],reduced_drive_rank=rank,JcNc_error=error,
                effective_inertia_min_eigenvalue=mineig,object_motion_drive_rank=int(np.linalg.matrix_rank(a['object_task_drive'])),
                source_sha256=hashlib.sha256((old/f'{s}_actuation_matrices.npz').read_bytes()).hexdigest(),
                online_used=False,stability_or_full_actuation_implied=False)
        return results
    check('real passive-base constrained actuation diagnostic',actuation)
    dob=dob_counterexample()
    output=dict(implementation_interface_tests_passed=len(checks),tests=checks,
                original_printed_DOB_consistency=dob,
                status='INTERFACE-READY / SOURCE-DOB-CLAIM-NOT-QUALIFIED',
                phase_C_automatic_permission=False,
                source_ambiguities=['38 actual-versus-desired velocity conflicts with39/43; adopted actual-filter-zeta explicitly',
                                    'Eq22 equivalent injection sign conflicts with next paragraph; printed21/23 retained',
                                    'Eq49 static algebra does not follow from48 without ideal force-channel mapping',
                                    'vector Eq51 versus jointwise Table3 triggering; vector expression retained'])
    write(OUT/'equation_tests.json',output);print(json.dumps(output,ensure_ascii=False))

if __name__=='__main__':main()
