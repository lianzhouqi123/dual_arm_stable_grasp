"""Zero-integration failure reproduction, mapped mathematics and causality."""
import copy
import gzip
import pickle
from unittest.mock import patch
from scipy.spatial.transform import Rotation

from developsuit.g2b2_n3.transition import certify
from developsuit.controllers.local_admittance_primitives import quintic,bridge_extrema
from developsuit.g2b_n3.relative import CoordinatedReference
from developsuit.controllers.relative_admittance_reference import RelativeReferenceSettings
from developsuit.g2b_n3.primary import nominal_references
from developsuit.g2b_n3.network import Message
from .common import *
from .relative import GovernedReference


def failure_replay():
    path=B3/'T1_FULL_CONTROL';z=load(path/'FIRST_FAILURE_PROPOSAL.npz');p=hf_parameters()
    certificate=[]
    for arm in range(3):
        for channel,a,b in (('HF','hf_previous_reference_jet','hf_interface_reference_jet'),('REF1','previous_REF1_local_reference_jet','REF1_local_reference_jet')):
            c=quintic(*z[a][arm],*z[b][arm],DT);bp,bv=bridge_extrema(c,DT)
            certificate.append(dict(arm=arm+1,channel=channel,coefficients=c,position=bp,velocity=bv,
                passed=bool(np.all(bp<=p.displacement*(1+1e-10)) and np.all(bv<=p.velocity*(1+1e-10)))))
    coef=certificate[1]['coefficients'][:,1]
    v=np.array([k*coef[k]/DT for k in range(1,6)])
    roots=np.polynomial.polynomial.polyroots(np.polynomial.polynomial.polyder(v))
    s=np.array([0.,1.]+[float(r.real) for r in roots if abs(r.imag)<1e-10 and 0<r.real<1])
    velocity=np.polynomial.polynomial.polyval(s,v);peak=float(np.max(abs(velocity)));ratio=peak/p.velocity[1]
    summary=dict(passed=abs(ratio-1.084059252880672)<1e-12,tick=int(z['tick']),task_time=float(z['task_time_s']),
        physical_time=float(z['time_s']),speed_peak_m_s=peak,limit_m_s=float(p.velocity[1]),ratio=float(ratio),
        stationary_normalized_time=s,stationary_velocity=velocity,certificates=certificate,
        communication_epoch=int(z['tick'])%10==0,communication_deliveries=int(z['communication_count']),
        HF_all_pass=all(c['passed'] for c in certificate if c['channel']=='HF'),original_candidate_applied=False,
        checkpoint_exists=(path/'FIRST_FAILURE.pkl.gz').exists(),checkpoint_scope='post-compute/pre-apply; native data and control histories complete at rejection, not a pre-proposal state',
        physical_steps=0)
    np.savez_compressed(OUT/'ORIGINAL_FAILURE_REPLAY.npz',**{k:v for k,v in z.items()},
        original_coefficients=coef,speed_stationary_s=s,speed_stationary_values=velocity)
    write(OUT/'ORIGINAL_FAILURE_REPLAY.json',summary);gate(1,summary['passed'] and summary['HF_all_pass'],'ORIGINAL_FAILURE_REPLAY.json')
    return z,summary


def same_state_replay(z):
    from developsuit.g2b3_n3.physics import restore as b3restore
    rt=b3restore(B3/'T1_FULL_CONTROL/FIRST_FAILURE.pkl.gz','task');rows=load(B3/'T1_FULL_CONTROL/RAW.npz')
    previous_modal=rows['modal_reference'][-1];previous_local=z['previous_REF1_local_reference_jet'];tick=int(z['tick'])
    R=__import__('developsuit.runtime.local_fullband_plant',fromlist=['quat2mat']).quat2mat(z['desired_payload_pose'][3:])
    args=(tick,z['nominal_pose'],z['nominal_twist'],z['nominal_acceleration'],R,z['desired_payload_twist'][3:],z['desired_payload_acceleration'][3:])
    raw=rt.ref[0].sample(*args)
    references=[]
    for old in rt.ref:
        coord=GovernedReference(old.grasps,old.com,copy.deepcopy(old.settings),projection='legacy_eef')
        coord.round=copy.deepcopy(old.round);coord.governor.seed(previous_modal,previous_local,tick-1)
        references.append(coord.sample(*args))
    new=references[0];diag=new['governor'];p=hf_parameters()
    hf=[certify(z['hf_previous_reference_jet'][i],z['hf_interface_reference_jet'][i],p) for i in range(3)]
    checks=[certify(previous_local[i],diag['local'][i],p) for i in range(3)]
    agreement=max(float(np.max(abs(ref['relative_reference_jet']-new['relative_reference_jet']))) for ref in references)
    result=dict(passed=all(c['passed'] for c in checks+hf) and agreement<=1e-12,
        old_correction_difference=float(np.max(abs(raw['correction']-z['correction']))),
        progress=diag['progress'],raw_speed_ratio=float(np.max(diag['raw_velocity_extrema']/p.velocity)),
        governed_speed_ratio=float(np.max(diag['velocity_extrema']/p.velocity)),
        governed_position_ratio=float(np.max(diag['position_extrema']/p.displacement)),modal_agreement=agreement,
        reference_change_peak=float(np.max(abs(new['relative_reference_jet']-raw['relative_reference_jet']))),
        final_EEF_acceleration_change_peak=float(np.max(abs(new['correction']-raw['correction']))),
        exact_target_refresh_age_s=diag['exact_target_refresh_age_s'],actual_modal_state_unchanged=np.array_equal(raw['relative_actual_jet'],new['relative_actual_jet']),
        physical_steps=0,applied_torque_changed=False,torque_comparison='same frozen post-compute RBF history downstream diagnostic, not original pre-proposal replay')
    arrays={key:np.asarray(value) for key,value in diag.items() if isinstance(value,(np.ndarray,int,float,bool))}
    arrays.update(raw_modal=raw['relative_reference_jet'],governed_modal=new['relative_reference_jet'],actual_modal=new['relative_actual_jet'],
        raw_correction=raw['correction'],governed_correction=new['correction'],governed_command=new['relative_command'],
        governed_feedback=new['relative_feedback'],governed_feedforward=new['relative_feedforward'])
    arrays.update(downstream_comparison(rt,z,raw['correction'],new['correction']))
    result['requested_torque_change_peak_Nm']=float(np.max(abs(arrays['governed_requested_torque']-arrays['raw_requested_torque'])))
    np.savez_compressed(OUT/'GOVERNOR_SAME_STATE_REPLAY.npz',**arrays)
    np.savez_compressed(OUT/'GOVERNOR_CAUSAL_EXECUTION.npz',**arrays)
    write(OUT/'GOVERNOR_SAME_STATE_REPLAY.json',result)
    print('SAME STATE GOVERNOR',result,flush=True)
    return result


def downstream_comparison(rt,z,raw,governed):
    from developsuit.controllers.common_centered_eef_admittance_v1 import execute_incremental_arm_reference
    from developsuit.runtime import local_fullband_plant as f
    values={};newexec=[];oldexec=[]
    for name,correction in (('raw',raw),('governed',governed)):
        executions=[];rbf=[];qdot=[];weight=[]
        for i,r in enumerate(rt.entries):
            ev=rt.bias.arms[i].evaluate(np.r_[rt.data.xpos[r['root']],rt.data.xquat[r['root']]],f._body_twist_world(rt.model,rt.data,r['root']),
                rt.data.qpos[r['joint_qpos']],rt.data.qvel[r['joint_dof']])
            e=execute_incremental_arm_reference(z['nominal_pose'][i],z['nominal_twist'][i],z['nominal_acceleration'][i],
                z['nominal_pose'][i],z['nominal_twist'][i],z['nominal_acceleration'][i],z['primary_acceleration'][i]+correction[i],
                ev.mass_qq,ev.jacobian_q,ev.frame_bias_acceleration,natural_hz=0.,jacobian_damping=.03)
            executions.append(e);node=copy.deepcopy(rt.locals[i]);rotation=f.quat2mat(rt.data.xquat[r['root']]).T;bt=f._body_twist_world(rt.model,rt.data,r['root'])
            prop=node.propose(q=rt.data.qpos[r['joint_qpos']],dq=rt.data.qvel[r['joint_dof']],qddot_star=e['qdd_star'],
                base_twist=np.r_[rotation@bt[:3],rotation@bt[3:]],gravity=rotation@rt.model.opt.gravity)
            node.update(prop,prop['s_E'],True);rbf.append(prop['tau_E']);qdot.append(prop['qdot_r']);weight.append([np.linalg.norm(node.weights[k]) for k in ('M','C','B','G')])
        values.update({name+'_joint_acceleration':np.array([e['qdd_star'] for e in executions]),name+'_RBF_torque':np.array(rbf),
            name+'_RBF_reference_velocity':np.array(qdot),name+'_RBF_updated_weight_norm':np.array(weight)})
        if name=='raw':oldexec=executions
        else:newexec=executions
    for name,executions in (('raw',oldexec),('governed',newexec)):
        delta=np.concatenate([new['tau_self']-old['tau_self'] for new,old in zip(executions,oldexec)])
        values[name+'_requested_torque']=z['nominal_bias']+z['static_torque']+delta+z['tau_P']+z['tau_D']+values[name+'_RBF_torque'].ravel()
    return values


def software_math():
    rng=np.random.default_rng(27401);cases=[];timeline=[]
    settings=RelativeReferenceSettings(position_gain_multiplier=1.8,velocity_gain_multiplier=1.8)
    p=hf_parameters()
    for n in (2,3,4):
        angle=np.arange(n)*2*np.pi/n
        grasps=np.c_[.25*np.cos(angle),.2*np.sin(angle),rng.normal(size=n)*.03,np.tile([1.,0,0,0],(n,1))]
        coords=[GovernedReference(grasps,np.array([.02,-.01,.01]),settings,projection='legacy_eef') for _ in range(n)]
        H=helmert(n);R=Rotation.from_rotvec([.1,-.06,.09]).as_matrix();pose=np.r_[[0,0,.5],Rotation.from_matrix(R).as_quat()[[3,0,1,2]]]
        pp,vv,aa=nominal_references(pose,np.zeros(6),np.zeros(6),grasps)
        for tick in range(300):
            if tick%10==0:
                for receiver in coords:
                    for arm in range(n):
                        amp=(arm+1)/n*np.r_[[3e-6]*3,[2e-5]*3];phase=tick*DT*2*np.pi*2
                        jet=np.array([amp*np.sin(phase),amp*4*np.pi*np.cos(phase),-amp*(4*np.pi)**2*np.sin(phase)])
                        receiver.receive(Message(arm,tick//10,tick,tick*DT,2,np.r_[jet.ravel(),np.zeros(12)]).encode(),tick)
            outputs=[c.sample(tick,pp,vv,aa,R,np.zeros(3),np.zeros(3)) for c in coords]
            agreement=max(np.max(abs(o['relative_reference_jet']-outputs[0]['relative_reference_jet'])) for o in outputs)
            common=np.max(abs(np.array([outputs[i]['correction'][i] for i in range(n)]).mean(axis=0)))
            timeline.append(dict(n=n,tick=tick,age=outputs[0]['age_s'],agreement=agreement,Common=common,
                active=outputs[0]['governor']['active'],progress=outputs[0]['governor']['progress']))
        cases.append(dict(n=n,asymmetric_kinematics_only=True,physical_steps=0,rank=int(np.linalg.matrix_rank(H)),
            passed=all(r['agreement']==0 and r['Common']<1e-10 for r in timeline if r['n']==n)))
    np.savez_compressed(OUT/'THREE_RECEIVER_TIMELINE.npz',**{k:np.asarray([r[k] for r in timeline]) for k in timeline[0]})
    write(OUT/'N_DIMENSION_SOFTWARE_TESTS.json',dict(cases=cases,passed=all(c['passed'] for c in cases),physical_steps=0))
    return all(c['passed'] for c in cases)


def regression():
    from developsuit.g2b2_n3 import regression as old
    from .runtime import Runtime
    class SoftwareCommitted(Runtime):
        def __init__(self,*args,**kwargs):super().__init__(*args,governor_enabled=False,**kwargs)
        def compute(self,*args,**kwargs):
            row=super().compute(*args,**kwargs);self.commit_software(row);return row
    with patch.object(old,'OUT',OUT),patch.object(old,'Runtime',SoftwareCommitted):old.run()
    r=read('N2_REGRESSION_RESULTS.json');write(OUT/'N2_REGRESSION.json',r)
    gate(4,r['N2_LEGACY_EQUIVALENCE_PASS'],'N2_REGRESSION.json');return r['N2_LEGACY_EQUIVALENCE_PASS']


def main():
    prepare()
    def forbidden(*a,**k):raise AssertionError('Stage A/B must not integrate physics')
    with configured(),patch.object(mujoco,'mj_step',forbidden):
        z,original=failure_replay()
        if not original['passed']:return
        same=same_state_replay(z)
        math=software_math();gate(2,same['passed'] and math,'GOVERNOR_SAME_STATE_REPLAY.json + N_DIMENSION_SOFTWARE_TESTS.json')
        gate(3,same['final_EEF_acceleration_change_peak']>1e-8 and same['requested_torque_change_peak_Nm']>1e-8
            and same['actual_modal_state_unchanged'],'GOVERNOR_CAUSAL_EXECUTION.npz; changed modal jet enters original feedback/feedforward, EEF and joint/RBF path')
        if not regression():return
        gate(5,math and same['modal_agreement']<=1e-12,'THREE_RECEIVER_TIMELINE.npz; generic n=2/3/4 asymmetric kinematic fixtures')


if __name__=='__main__':main()
