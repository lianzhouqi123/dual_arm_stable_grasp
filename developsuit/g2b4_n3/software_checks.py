"""Causal progress, label equivariance, frozen-path firewall and rollback."""
import copy
import pickle
from unittest.mock import patch

from developsuit.g2b_n3.primary import nominal_references
from developsuit.g2b_n3.network import Message
from developsuit.controllers.relative_admittance_reference import RelativeReferenceSettings
from .common import *
from .relative import GovernedReference
from .runtime import fresh


def run():
    rng=np.random.default_rng(27402);timeline=[];cases=[]
    settings=RelativeReferenceSettings(position_gain_multiplier=1.8,velocity_gain_multiplier=1.8)
    for n in (2,3,4):
        g=np.c_[rng.normal(size=(n,3))*.15,np.tile([1.,0,0,0],(n,1))];c=np.array([.01,-.02,.015])
        coord=GovernedReference(g,c,settings,projection='legacy_eef')
        target=np.zeros((3,n-1,6));target[0]=rng.normal(size=(n-1,6))*np.array([3e-5]*3+[1e-4]*3)
        mapper=lambda jet:coord.map_local(jet,np.eye(3),np.zeros(3),np.zeros(3))
        for tick in range(100):
            output=coord.governor.sample(target,tick,mapper);d=coord.governor.last_diagnostic
            timeline.append(dict(n=n,tick=tick,raw=target.copy(),governed=output.copy(),progress=d['progress'],active=d['active'],age=d['exact_target_refresh_age_s']))
        convergence=next((r['tick'] for r in timeline if r['n']==n and np.array_equal(r['raw'],r['governed'])),None)
        # Permuting arm labels induces an orthogonal change in modal basis.
        # Transform both reference and history, then compare physical outputs.
        perm=np.roll(np.arange(n),1);H=helmert(n);Q=H.T@H[perm]
        other=GovernedReference(g[perm],c,settings,projection='legacy_eef')
        a=GovernedReference(g,c,settings,projection='legacy_eef')
        transformed=np.einsum('ab,jbk->jak',Q,target)
        out=a.governor.sample(target,0,lambda jet:a.map_local(jet,np.eye(3),np.zeros(3),np.zeros(3)))
        out2=other.governor.sample(transformed,0,lambda jet:other.map_local(jet,np.eye(3),np.zeros(3),np.zeros(3)))
        e=float(np.max(abs(other.governor.last_local[np.argsort(perm)]-a.governor.last_local)))
        cases.append(dict(n=n,convergence_tick=convergence,permutation=perm,physical_reference_permutation_error=e,
            passed=convergence is not None and convergence<=200 and e<1e-12))
    np.savez_compressed(OUT/'OFFLINE_REFERENCE_PROGRESS.npz',**{f'n{n}_{key}':np.array([r[key] for r in timeline if r['n']==n])
        for n in (2,3,4) for key in ('tick','raw','governed','progress','active','age')})
    def forbidden(*args,**kwargs):raise AssertionError('software qualification cannot integrate')
    with configured(),patch.object(mujoco,'mj_step',forbidden):
        rt=fresh();anchor=rt.data.qpos[rt.model.joint('transport_object_freejoint').qposadr[0]:][:7].copy()
        before=pickle.dumps(rt.owned(),protocol=5);native=rt.data.__getstate__()
        row=rt.compute(anchor,np.zeros(6),np.zeros(6),task_time=8.5)
        proposal_rollback=before==pickle.dumps(rt.owned(),protocol=5) and native==rt.data.__getstate__()
        row['reference_bounds_valid']=False
        try:rt.apply(row);rejected=False
        except RuntimeError:rejected=True
        rejection_rollback=before==pickle.dumps(rt.owned(),protocol=5) and native==rt.data.__getstate__()
        # Same cached packets, but a remote robot's current plant state is
        # changed between epochs; local0 must use its communicated cache.
        firewall=[]
        for mutated in (False,True):
            r=fresh();p=r.compute(anchor,np.zeros(6),np.zeros(6),task_time=8.5);r.commit_software(p)
            r.data.time=.001
            if mutated:
                r.data.qpos[r.entries[2]['joint_qpos']]+=.0002;r.data.qvel[r.entries[2]['joint_dof']]+=.01
                mujoco.mj_forward(r.model,r.data)
            # Initial completion packets stay at timestamp0, available0, just
            # as the frozen B2 firewall fixture, no future data is introduced.
            row=r.compute(anchor,np.zeros(6),np.zeros(6),task_time=8.501)
            firewall.append(dict(torque=row['torque_requested'][:6].copy(),modal=row['governed_modal_reference'].copy()))
        fire=float(np.max(abs(firewall[0]['torque']-firewall[1]['torque'])))
    result=dict(passed=all(c['passed'] for c in cases) and proposal_rollback and rejected and rejection_rollback and fire==0,
        cases=cases,proposal_owned_state_unchanged=proposal_rollback,rejection_owned_and_native_unchanged=rejection_rollback,
        rejected_candidate_not_applied=rejected,remote_truth_local0_torque_difference=fire,
        physical_steps=0,reference_progress_definition='last exactly accepted current raw target refresh age, bounded200ms; separately estimate phase delay from saved raw history; no invented pure-delay equivalence')
    write(OUT/'SOFTWARE_CAUSALITY_AND_PROGRESS.json',result)
    if not result['passed']:gate(3,False,'SOFTWARE_CAUSALITY_AND_PROGRESS.json')
    print('SOFTWARE CHECKS',result,flush=True)
    return result


if __name__=='__main__':run()
