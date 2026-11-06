"""Algebra, finite differences, S0–S3 and original144-field replay before physics."""
import gzip
import pickle
from unittest.mock import patch
from scipy.spatial.transform import Rotation
from developsuit.controllers.local_admittance_primitives import so3_jacobian_and_rate,compose_local
from .common import *
from .ports import generalized,InterfaceHFCore
from .geometry import to_world_com,from_world_com,actual_world_com
from .runtime import Runtime,n2_from_archive,n3_from_archive

def mathematics():
    rng=np.random.default_rng(27701);power=[];geo=[];structure=[]
    for k in range(64):
        x=rng.normal(size=6)*.1;x[:3]*=.01
        if k==0:x[3:]=0
        elif k==1:x[3:]=[.002,-.002,.001]
        elif k==2:x[3:]=[-.3,.2,-.1]
        v=rng.normal(size=6)*.1;residual=rng.normal(size=6);Q=generalized(residual,x)
        J=so3_jacobian_and_rate(x[3:],v[3:])[0];twist=np.r_[v[:3],J@v[3:]]
        # Frozen-primary spatial angular velocity from d/dt Exp(rho(t)) R0.
        R0=Rotation.random(random_state=rng).as_matrix();h=1e-5
        Rp=Rotation.from_rotvec(x[3:]+h*v[3:]).as_matrix()@R0;Rm=Rotation.from_rotvec(x[3:]-h*v[3:]).as_matrix()@R0
        rotation=Rotation.from_rotvec(x[3:]).as_matrix()@R0;skew_rate=(Rp-Rm)/(2*h)@rotation.T
        fd=np.array([skew_rate[2,1],skew_rate[0,2],skew_rate[1,0]])
        power.append(dict(x=x,v=v,residual=residual,generalized=Q,velocity_increment=twist,
            power_error=Q@v-residual@twist,virtual_angular_velocity_error=np.max(abs(fd-J@v[3:])),
            force_component_error=np.max(abs(Q[:3]-residual[:3])),negative_feedback_power=Q@(-Q)))
        jet=np.array([x,v,rng.normal(size=6)*.2]);rb=rng.normal(size=3)*.3;R=Rotation.random(random_state=rng).as_matrix();omega=rng.normal(size=3)*.2;alpha=rng.normal(size=3)*.1
        z=to_world_com(jet,R,omega,alpha,rb);back=from_world_com(z,R,omega,alpha,rb)
        def sample(t):
            Rt=Rotation.from_rotvec(t*omega+.5*t*t*alpha).as_matrix()@R;xx=jet[0]+t*jet[1]+.5*t*t*jet[2]
            return np.r_[xx[:3]+(np.eye(3)-Rotation.from_rotvec(xx[3:]).as_matrix())@(Rt@rb),xx[3:]]
        eps=.001;d1=(sample(-2*eps)-8*sample(-eps)+8*sample(eps)-sample(2*eps))/(12*eps)
        d2=(-sample(2*eps)+16*sample(eps)-30*sample(0)+16*sample(-eps)-sample(-2*eps))/(12*eps**2)
        # Compare old log chart and its complete derivative conversion.
        from developsuit.g2b6_reference_contract.mathematics import code_encode,code_to_world,log_to_displacement_jet
        converted=log_to_displacement_jet(code_to_world(code_encode(jet,R,omega,alpha,rb),R,omega,alpha))
        geo.append(dict(jet=jet,R=R,omega=omega,alpha=alpha,rbody=rb,world_com=z,inverse=back,
            velocity_error=np.max(abs(d1-z[1])),acceleration_error=np.max(abs(d2-z[2])),inverse_error=np.max(abs(back-jet)),
            log_conversion_error=np.max(abs(converted-z))))
    from .relative import InterfaceReference,owned_message
    from types import SimpleNamespace
    from developsuit.controllers.relative_admittance_reference import RelativeReferenceSettings
    for n in (2,3,4,6):
        H=helmert(n);grasps=np.c_[rng.normal(size=(n,3))*.2,np.tile([1.,0,0,0],(n,1))];com=np.array([.02,0,.008])
        nodes=[SimpleNamespace(x=rng.normal(size=6)*1e-4,v=rng.normal(size=6)*1e-3,acceleration=rng.normal(size=6)*.01,relative_coordinate_mode='PAPER_WORLD_COM') for _ in range(n)]
        nominal=np.tile([0,0,.5,1.,0,0,0],(n,1));tw=np.zeros((n,6));ac=tw.copy()
        settings=RelativeReferenceSettings(position_gain_multiplier=1.8,velocity_gain_multiplier=1.8)
        def result(perm):
            ref=InterfaceReference(grasps[perm],com,settings,coordinate='PAPER_WORLD_COM')
            for sender,i in enumerate(perm):ref.receive(owned_message(sender,0,0.,nodes[i],nominal[i],tw[i],nominal[i],tw[i],grasps[i],com,np.eye(3),np.zeros(3),np.zeros(3)).encode(),0)
            return ref.sample(0,nominal[perm],tw[perm],ac[perm],np.eye(3),np.zeros(3),np.zeros(3))
        perm=rng.permutation(n);a=result(np.arange(n));b=result(perm)
        structure.append(dict(n=n,modal_dimension=6*(n-1),H_error=np.max(abs(H.T@H-np.eye(n-1))),
            EEF_common=np.max(abs(a['correction'].mean(axis=0))),permutation_error=np.max(abs(b['correction'][np.argsort(perm)]-a['correction']))))
    np.savez_compressed(OUT/'POWER_DUAL_TESTS.npz',**{k:np.array([r[k] for r in power]) for k in power[0]})
    np.savez_compressed(OUT/'COM_DERIVATIVE_TESTS.npz',**{k:np.array([r[k] for r in geo]) for k in geo[0]})
    write(OUT/'N_ARM_STRUCTURE.json',dict(cases=structure,passed=all(max(r['H_error'],r['EEF_common'],r['permutation_error'])<1e-9 for r in structure),physical_steps=0))
    ppass=max(abs(r['power_error']) for r in power)<1e-12 and max(r['virtual_angular_velocity_error'] for r in power)<1e-8 and all(r['negative_feedback_power']<=0 for r in power)
    gpass=max(r['acceleration_error'] for r in geo)<1e-7 and max(r['inverse_error'] for r in geo)<1e-12 and max(r['log_conversion_error'] for r in geo)<1e-10
    write(OUT/'MATH_RESULTS.json',dict(power_pass=ppass,COM_pass=gpass,power_error=max(abs(r['power_error']) for r in power),
        virtual_angular_velocity_error=max(r['virtual_angular_velocity_error'] for r in power),COM_acceleration_error=max(r['acceleration_error'] for r in geo),log_conversion_error=max(r['log_conversion_error'] for r in geo)))
    gate(1,ppass,'POWER_DUAL_TESTS.npz: frozen Primary virtual port, no COM moment shift')
    gate(2,gpass,'COM_DERIVATIVE_TESTS.npz: position/velocity/acceleration and finite chart identity')
    gate(3,all(max(r['H_error'],r['EEF_common'],r['permutation_error'])<1e-9 for r in structure),'N_ARM_STRUCTURE.json: n2/3/4/6 software only')
    write(OUT/'POWER_DUAL_EFFECTIVE_SOURCE.json',InterfaceHFCore.source_record)

def same_state():
    from developsuit.g2br0.common import configured as n2_configured
    arrays={};results={}
    for label,n,path in [('n2_Circle',2,A9/'full36/C0_REPLAY_FULL36/active/checkpoints/18s.pkl.gz'),('n2_Disturbance',2,A9/'full36/C0_REPLAY_FULL36/active/checkpoints/28s.pkl.gz'),('n3_grasped',3,None)]:
        rows={};rawstates={}
        with n2_configured() if n==2 else configured():
            for group in GROUPS:
                if n==2:rt,schedule,_=n2_from_archive(path,group=group);index=8500+rt.tick;desired=[schedule[k][index] for k in ('desired_pose','desired_twist','desired_acceleration')]
                else:rt=n3_from_archive(group);schedule=load(B3/'TASK_SCHEDULE.npz');desired=[schedule[k][8500] for k in ('desired_pose','desired_twist','desired_acceleration')]
                before=pickle.dumps(rt.owned(),protocol=5);native=rt.data.__getstate__();rawstates[group]=dict(qpos=rt.data.qpos.copy(),qvel=rt.data.qvel.copy(),qacc=rt.data.qacc.copy(),warmstart=rt.data.qacc_warmstart.copy(),sensor=rt.data.sensordata.copy(),ctrl=rt.data.ctrl.copy(),primary=pickle.dumps(rt.controller,protocol=5),rbf=pickle.dumps(rt.locals,protocol=5))
                row=rt.compute(*desired,task_time=18. if 'Circle' in label else 28. if 'Disturbance' in label else 8.5)
                clean=before==pickle.dumps(rt.owned(),protocol=5) and native==rt.data.__getstate__()
                rows[group]=row
                for key in ('contacts','desired_contact','residual','hf_x','hf_v','hf_acceleration','hf_force','primary_acceleration','correction','joint_acceleration','torque_requested','REF1_local_reference_jet','reference_bounds_valid'):
                    arrays[label+'_'+group+'_'+key]=np.asarray(row[key])
                for key in ('relative_reference_jet','relative_actual_jet','relative_position_feedback','relative_velocity_feedback','relative_command','preprojection_correction'):
                    arrays[label+'_'+group+'_'+key]=np.asarray(row['REF1'][key])
                arrays[label+'_'+group+'_transaction_clean']=np.asarray(clean)
            base=rows['S0'];state=rawstates['S0'];checks={};differences={}
            for group,row in rows.items():
                state_equal=all(rawstates[group][k]==v if isinstance(v,bytes) else np.array_equal(rawstates[group][k],v,equal_nan=True) for k,v in state.items())
                # Exact final torque delta decomposes into unchanged Primary and
                # changed inertia/RBF terms already returned by each proposal.
                rbf=np.concatenate([p['tau_E'] for p in row['rbf_proposals']]);rbf0=np.concatenate([p['tau_E'] for p in base['rbf_proposals']])
                explained=row['static_torque']-base['static_torque']+rbf-rbf0
                residual=(row['torque_requested']-base['torque_requested'])-explained
                checks[group]=dict(same_native_arrays_primary_RBF=state_equal,proposal_rollback=bool(arrays[label+'_'+group+'_transaction_clean']),
                    primary_difference=float(np.max(abs(row['primary_acceleration']-base['primary_acceleration']))),
                    observer_difference=float(np.max(abs(row['contacts']-base['contacts']))),torque_delta_explanation_error=float(np.max(abs(residual))),
                    EEF_Common=float(np.max(abs(row['REF1']['correction'].mean(axis=0)))))
                differences[group]=dict(torque_component_delta_peak_Nm=float(np.max(abs(row['torque_requested']-base['torque_requested']))),
                    HF_acceleration_delta_peak=float(np.max(abs(row['hf_acceleration']-base['hf_acceleration']))),reference_delta_peak=float(np.max(abs(row['REF1_local_reference_jet']-base['REF1_local_reference_jet']))))
            results[label]=dict(checks=checks,differences=differences,source=str(path or B3/'T1_FULL_CONTROL/INITIAL.pkl.gz'))
    passed=all(x['same_native_arrays_primary_RBF'] and x['proposal_rollback'] and max(x['primary_difference'],x['observer_difference'],x['torque_delta_explanation_error'],x['EEF_Common'])<1e-9 for r in results.values() for x in r['checks'].values())
    np.savez_compressed(OUT/'S0_S3_SAME_STATE.npz',**arrays);write(OUT/'S0_S3_SAME_STATE_RESULTS.json',dict(passed=passed,results=results,new_physical_steps=0,
        initial_state_scope='exact copied physical arrays, Primary, RBF; mode flags differ by treatment; no bit-exact uninitialized MjData scratch-byte claim'))
    gate(5,passed,'S0_S3_SAME_STATE_RESULTS.json; no physics, no full-task safety claim')

def regression():
    from developsuit.g2b2_n3 import regression as old
    class Software(Runtime):
        def __init__(self,*a,**k):super().__init__(*a,group='S0',**k)
        def compute(self,*a,**k):
            row=super().compute(*a,**k);self.commit_software(row);return row
    with patch.object(old,'OUT',OUT),patch.object(old,'Runtime',Software):old.run()
    r=read('N2_REGRESSION_RESULTS.json');gate(4,r['N2_LEGACY_EQUIVALENCE_PASS'],'N2_REGRESSION_RESULTS.json:144 archive fields exact; generic raw/log same order')

def causal_replay():
    from developsuit.g2br0.common import configured as n2_configured
    records={}
    z=load(B5/'static/RAW.npz');inputs=z['residual'][:60]
    with n2_configured():
        for group in GROUPS:
            rt,_,_=n2_from_archive(N2_INITIAL,group=group);nodes=copy.deepcopy(rt.hf_nodes);history=[]
            for tick,r in enumerate(inputs):
                for i,node in enumerate(nodes):node.observe(tick,r[i],True)
                hf=np.array([[node.x,node.v,node.acceleration] for node in nodes])
                R=np.eye(3);from .geometry import to_world_com
                jets=np.array([to_world_com(j,R,np.zeros(3),np.zeros(3),np.array(g[:3])-rt.calibration['com']) for j,g in zip(hf,rt.calibration['grasps'])])
                history.append(dict(HF=hf,world_modal=np.einsum('ia,ijk->jak',helmert(2),jets)))
            for key in history[0]:records[group+'_'+key]=np.array([r[key] for r in history])
    np.savez_compressed(OUT/'FIXED_INPUT_CAUSAL_REPLAY.npz',**records,residual=inputs[:,:2],provenance=np.asarray('COUNTERFACTUAL: common archived B5 residual sequence, two-arm controller-only evolution, not n2 plant feedback or a closed-loop performance test'))

def run():
    def forbidden(*a,**k):raise AssertionError('B7 offline phase may not integrate')
    with patch.object(mujoco,'mj_step',forbidden):
        mathematics();regression();same_state();causal_replay()
    require(1,2,3,4,5)
    write(OUT/'EFFECTIVE_RUNTIME_SOURCE.json',Runtime.source_record)

if __name__=='__main__':run()
