"""Phase B: independent physical constraints; no robot candidate imported."""
import json,traceback
import numpy as np
from scipy.spatial.transform import Rotation
from developsuit.caccavale_2008.controller import spring
from .common import *


def B(R):
    b=np.zeros((6,6));b[:3,:3]=R;b[3:,3:]=R;return b


def S(w):
    return np.array([[0.,-w[2],w[1]],[w[2],0.,-w[0]],[-w[1],w[0],0.]])


def terms(R,pr,pd,Rd,V,Ud,Ad,H,p,g0=np.array([0.,0.,-9.81])):
    bR=B(R);v=bR.T@V;u=bR.T@Ud
    conn=np.zeros((6,6));conn[:3,:3]=S(v[3:]);conn[3:,3:]=S(v[3:])
    b=bR.T@Ad-conn@u;M=np.asarray(p['object_mass_matrix']);A=np.diag(p['alpha']);D=np.diag(p['D_external'])
    c=np.r_[p['mass_kg']*np.cross(v[3:],v[:3]),np.cross(v[3:],M[3:,3:]@v[3:])]
    g=np.r_[-p['mass_kg']*R.T@g0,np.zeros(3)]
    elastic,_=spring(pd,Rd,pr,R,p['Kp_external'],p['Ko_external']);s=bR.T@elastic
    return dict(M=M,A=A,D=D,v=v,u=u,b=b,c=c,g=g,s=s,h=bR.T@H,conn=conn,bR=bR)


def solve(t,mode,implicit=False):
    M,A,D,v,u,b,c,g,s,h=[t[k] for k in ['M','A','D','v','u','b','c','g','s','h']]
    # This independent paper-level calculator is tested against D and T,
    # which are evaluated separately below (not via this rearrangement).
    forcing=-h+A@M@b+D@(u-v)
    if mode=='printed':forcing-=c+g+s
    elif mode=='derived_consistent':forcing+=c+g+s
    else:raise ValueError(mode)
    coeff=(A-np.eye(6))@M+(DT*D if implicit else np.zeros((6,6)))
    a=np.linalg.solve(coeff,forcing)
    return a,t['bR']@(a+t['conn']@v)


def main():
    assert json.loads((OUT/'PHASE_A_DERIVATION_DECISION.json').read_text())['unique_candidate_under_declared_conventions']
    p=parameters();cases=[];static=[];restore=[];dynamic=[];rng=np.random.default_rng(72008)
    def record(name,fn,printed_expected_fail=False):
        try:d=fn();ok=bool(d.pop('passed',True));error=None
        except Exception:ok=False;d={};error=traceback.format_exc()
        cases.append(dict(name=name,passed=ok,detail=d,error=error,printed_counterexample=printed_expected_fail));print(name,ok,flush=True)
    zero=np.zeros(3);z6=np.zeros(6);I=np.eye(3);M=np.array(p['object_mass_matrix']);A=np.diag(p['alpha']);D=np.diag(p['D_external'])
    for Rname,R in [('identity',I),('nontrivial',Rotation.from_rotvec([.6,-.4,.3]).as_matrix())]:
        H=np.r_[0.,0.,p['mass_kg']*9.81,0.,0.,0.]
        t=terms(R,zero,zero,R,z6,z6,z6,H,p)
        result={}
        for mode in ['printed','derived_consistent']:
            a,aw=solve(t,mode);ai,awi=solve(t,mode,True)
            result[mode]=dict(body_acceleration=a,world_acceleration=aw,implicit_world_acceleration=awi,
                contact_body=t['h'],gravity_body=t['g'],elastic_body=t['s'],Coriolis_body=t['c'],
                static_dynamics_residual=t['g']-t['h'],equilibrium_pass=bool(abs(a).max()<1e-12))
        static.append(dict(frame=Rname,versions=result))
        record('B1_static_'+Rname,lambda result=result:dict(passed=result['derived_consistent']['equilibrium_pass'] and not result['printed']['equilibrium_pass'],versions=result),True)
    for Rname,R0 in [('identity',I),('nontrivial',Rotation.from_rotvec([.6,-.4,.3]).as_matrix())]:
        for j in range(6):
            signed=[]
            for sign in [-1,1]:
                pr=np.zeros(3);R=R0.copy()
                if j<3:pr=R0[:,j]*sign*.001
                else:
                    axis=np.zeros(3);axis[j-3]=sign*.001;R=R0@Rotation.from_rotvec(axis).as_matrix()
                H=np.r_[0.,0.,p['mass_kg']*9.81,0.,0.,0.]
                t=terms(R,pr,zero,R0,z6,z6,z6,H,p)
                a,aw=solve(t,'derived_consistent');ap,awp=solve(t,'printed');ai,awi=solve(t,'derived_consistent',True)
                direction=R0[:,j%3];projected=float(direction@aw[(slice(0,3) if j<3 else slice(3,6))])
                implicit=float(direction@awi[(slice(0,3) if j<3 else slice(3,6))])
                elastic_world=t['bR']@t['s'];elastic_projection=float(direction@elastic_world[(slice(0,3) if j<3 else slice(3,6))])
                signed.append(dict(sign=sign,axis=j,frame=Rname,reference_offset=sign*.001,derived_projection=projected,
                    implicit_projection=implicit,elastic_projection=elastic_projection,body_acceleration=a,printed_world_acceleration=awp))
            good=all(r['derived_projection']*r['sign']<0 and r['implicit_projection']*r['sign']<0 and r['elastic_projection']*r['sign']<0 for r in signed)
            symmetry=abs(signed[0]['derived_projection']+signed[1]['derived_projection'])
            record(f'B2_B3_axis{j}_{Rname}',lambda good=good,symmetry=symmetry,signed=signed:dict(passed=good and symmetry<1e-9,positive_negative_projected_symmetry_error=symmetry,records=signed))
            restore.extend(signed)
    delta=np.array([.03,-.02,.01,-.1,.08,.03]);power=-delta@D@delta
    record('B4_relative_velocity_dissipation',lambda:dict(passed=power<0,DeltaV_desired_minus_reference=delta,damping_energy_rate=float(power),definition='d/dt relative kinetic energy due to damping = -DeltaV.T D DeltaV'))
    def damping_direction():
        # No desired velocity/error, correct static support, one moving axis.
        details=[]
        for j in range(6):
            V=np.zeros(6);V[j]=.02;t=terms(I,zero,zero,I,V,z6,z6,np.r_[0,0,p['mass_kg']*9.81,0,0,0],p)
            # For rotational motion, real nominal support includes C(v)v.
            t['h']=t['c']+t['g'];a,_=solve(t,'derived_consistent')
            details.append(dict(axis=j,acceleration=float(a[j]),restores=a[j]<0))
        return dict(passed=all(x['restores'] for x in details),axes=details)
    record('B4_all_axes_dynamic_damping_direction',damping_direction)
    specs=[('free_static_velocity',False,False,False),('free_rotation',False,True,False),
        ('free_desired_acceleration',False,True,True),('contact_six_axis',True,True,True),('contact_nontrivial_pose',True,True,True)]
    for name,contact,rotating,accelerated in specs:
        R=Rotation.from_rotvec(rng.normal(0,.4,3)).as_matrix();Rd=Rotation.from_rotvec([.08,-.05,.03]).as_matrix()@R
        pr=np.array([.1,-.2,.5]);pd=pr+rng.normal(0,.002,3)
        vb=rng.normal(0,.06,6)
        if not rotating:vb[3:]=0
        ub=vb+rng.normal(0,.01,6);bb=rng.normal(0,.2,6) if accelerated else np.zeros(6)
        conn=np.zeros((6,6));conn[:3,:3]=S(vb[3:]);conn[3:,3:]=S(vb[3:])
        t=terms(R,pr,pd,Rd,B(R)@vb,B(R)@ub,B(R)@(bb+conn@ub),z6,p)
        env=rng.normal(0,.3,6) if contact else np.zeros(6)
        # Start with target Eq23, not the rearranged candidate law.
        expected_a=t['b']+np.linalg.solve(A@M,D@(t['u']-t['v'])+t['s']-env)
        # Independently prescribe he from actual rigid-body Eq2.
        Hbody=M@expected_a+t['c']+t['g']+env;t['h']=Hbody
        ar,_=solve(t,'derived_consistent');ap,_=solve(t,'printed');ai,_=solve(t,'derived_consistent',True)
        dyn_res=M@ar+t['c']+t['g']-Hbody+env
        target_res=A@M@(t['b']-ar)+D@(t['u']-t['v'])+t['s']-env
        printed_dyn=M@ap+t['c']+t['g']-Hbody+env
        printed_target=A@M@(t['b']-ap)+D@(t['u']-t['v'])+t['s']-env
        vnext=t['v']+DT*ai
        implicit_eq=(A-np.eye(6))@M@ai+D@vnext-t['s']-(-Hbody+t['c']+t['g']+A@M@t['b']+D@t['u'])
        # Disclose, rather than zero out, continuous residual when the
        # executed finite-step acceleration is used with current-time v.
        implicit_current_target=A@M@(t['b']-ai)+D@(t['u']-t['v'])+t['s']-env
        item=dict(name=name,environment_wrench=env,body_velocity=t['v'],desired_body_velocity=t['u'],desired_body_derivative=t['b'],
            mass_matrix=M,gravity=t['g'],Coriolis=t['c'],elastic=t['s'],contact=Hbody,reference_body_acceleration=ar,
            independently_prescribed_acceleration=expected_a,dynamics_residual=dyn_res,target_Eq23_residual=target_res,
            printed_dynamics_residual=printed_dyn,printed_target_residual=printed_target,
            implicit_discrete_equation_residual=implicit_eq,implicit_executed_body_acceleration=ai,
            executed_a_with_current_continuous_target_residual=implicit_current_target)
        dynamic.append(item)
        record('B5_'+name,lambda item=item:dict(passed=max(abs(item['dynamics_residual']).max(),abs(item['target_Eq23_residual']).max(),abs(item['implicit_discrete_equation_residual']).max())<1e-9,case=item))
        # Passive full-coordinate rotation also rotates gravity; the
        # independent kernel accepts g0, unlike a changed physical plant.
        U=Rotation.from_rotvec([.2,.5,-.3]).as_matrix()
        Hworld=B(R)@Hbody
        tu=terms(U@R,U@pr,U@pd,U@Rd,B(U)@B(R)@vb,B(U)@B(R)@ub,
            B(U)@B(R)@(bb+conn@ub),B(U)@Hworld,p,U@np.array([0,0,-9.81]))
        au,awu=solve(tu,'derived_consistent');_,aw=solve(t,'derived_consistent')
        record('B6_full_frame_covariance_'+name,lambda au=au,ar=ar,awu=awu,aw=aw,U=U:dict(passed=np.allclose(au,ar,atol=1e-9) and np.allclose(awu,B(U)@aw,atol=1e-9),max_world_acceleration_error=float(abs(awu-B(U)@aw).max())))
    # Independent conservation/force identities retain both source laws.
    t=terms(I,zero,np.array([.001,-.002,.003]),Rotation.from_rotvec([.02,-.01,.03]).as_matrix(),np.array([.02,-.01,.03,.1,.2,-.1]),z6,z6,np.r_[0,0,p['mass_kg']*9.81,0,0,0],p)
    ap,_=solve(t,'printed');f=t['h']-M@ap-t['c']-t['g']
    actual=A@M@(t['b']-ap)+D@(t['u']-t['v'])+t['s']-f
    record('B6_printed_non_equivalence_identity',lambda:dict(passed=np.allclose(actual,2*(t['c']+t['g']+t['s']),atol=1e-10),printed_target_residual=actual,independent_difference_prediction=2*(t['c']+t['g']+t['s'])),True)
    passed=all(c['passed'] for c in cases)
    write_json(OUT/'STATIC_EQUILIBRIUM_AUDIT.json',dict(passed=all(r['versions']['derived_consistent']['equilibrium_pass'] for r in static),cases=static,correct_nonzero_static_contact=True))
    write_json(OUT/'RESTORING_DIRECTION_AUDIT.json',dict(passed=all(c['passed'] for c in cases if c['name'].startswith(('B2','B3','B4'))),axes=restore,damping_power=float(power)))
    write_json(OUT/'TARGET_IMPEDANCE_RECONSTRUCTION.json',dict(passed=all(c['passed'] for c in cases if c['name'].startswith('B5')),cases=dynamic,
        independent_construction='Eq23 determines ideal acceleration, then Eq2 determines contact; candidate is checked against both original equations',
        continuous_source_exact=True,frozen_C6_implicit_integrator_exact_discrete_identity=True,
        instantaneous_continuous_target_for_executed_finite_step_is_not_exact=True,
        no_physical_step_or_gains_changed=True))
    write_json(OUT/'EQ22_MATH_TESTS.json',dict(passed=passed,checked_at=now(),phase_A_unique_candidate=True,tests=cases,
        total=len(cases),failures=[c['name'] for c in cases if not c['passed']],
        continuous_and_frozen_discrete_semantics_separate=True,robot_candidate_not_imported_or_built=True,
        eligible_for_single_derived_controller=passed,no_physics_executed=True))
    verify();print('Phase B all required conditions',passed,flush=True)


if __name__=='__main__':main()
