"""Controller-only replay to resolve nominal self response into source terms.

Recorded local states and 100 Hz packets drive independent Primary clones.
No MjData is advanced, and no historical controller or Observer is updated.
"""
import copy
import json
from unittest.mock import patch
import mujoco
import numpy as np
from developsuit.controllers.rbf_v3 import rigid_grasp_acceleration
from developsuit.p4_s3b.runtime_tools import load_fixture
from developsuit.p8_a3.analyze import trajectory_decomposition
from .baseline import OUT,STATES,load,write,DT
from developsuit.p4_s3b.common import f


def replay(folder):
    rt,context=load_fixture(folder/'INITIAL.pkl.gz')
    z=load(folder/'RAW.npz');messages=load(folder/'COMMUNICATION.npz')
    controller=copy.deepcopy(rt.controller);smoothers=copy.deepcopy(rt.smoothers)
    packets={int(t):i for i,t in enumerate(messages['control_tick'])}
    rows=[];peakP=peakSelf=peakSum=0.
    for i in range(len(z['time'])):
        tick=int(z['feedback_control_tick'][i]);index=int(z['global_index'][i])
        for c in rt._arm_caches:c.begin_tick()
        evaluations=[]
        for arm,backend in enumerate(rt.bias.arms):
            evaluations.append(backend.evaluate(z['base_pose_cached'][i,arm],z['base_twist_cached'][i,arm],
                z['qpos'][i,rt.bias.qpos[arm]],z['qvel_full'][i,rt.bias.dofs[arm]]))
        poses=z['actual_eef_pose'][i];twists=np.asarray([e.eef_twist_world for e in evaluations])
        if tick%10==0:
            k=packets[tick];pair=[]
            for arm in range(2):
                pair.append(f.MinimalEEFPacket(int(messages['sequence'][k,arm]),int(messages['tick'][k,arm]),
                    float(messages['time'][k,arm]),int(messages['sender'][k,arm]),
                    messages['eef_pose'][k,arm],messages['eef_twist'][k,arm]))
            for arm in range(2):smoothers[arm].receive(pair[1-arm],tick)
        arms=[]
        for arm in range(2):
            view=smoothers[arm].sample(tick)
            pp=poses.copy();vv=twists.copy();pp[1-arm]=view.eef_pose_world;vv[1-arm]=view.eef_twist_world
            estimate=rt.estimator.estimate(pp,vv,float(z['time'][i]))
            result=controller.local(arm=arm,desired_object_pose=rt.schedule['desired_pose'][index],
                desired_object_twist=rt.schedule['desired_twist'][index],desired_object_acceleration=rt.schedule['desired_acceleration'][index],
                arm_evaluation=evaluations[arm],paired_eef_poses_world=pp,paired_eef_twists_world=vv,estimate=estimate,
                own_jacobian=z['audit_primary_J'][i,arm],own_bias_nominal=z['audit_nominal_bias'][i,arm])
            p=result['v3_probe'];T=p['T_C'];V=p['V_o']
            terms=[]
            for value in (p['a_C_desired'],p['a_C_eq']-p['a_C_desired'],p['delta_a_C_reach_filtered']):
                terms.append(rigid_grasp_acceleration(estimate,np.linalg.solve(T,value),np.zeros(6),arm))
            terms.append(rigid_grasp_acceleration(estimate,np.linalg.solve(T,-p['T_C_dot']@V),V,arm))
            terms=np.asarray(terms)
            P=z['audit_primary_J'][i,arm].T@(result['u_P']/f.SQRT2)
            peakP=max(peakP,float(np.max(abs(P-z['audit_primary_P'][i,arm]))))
            peakSelf=max(peakSelf,float(np.max(abs(p['tau_self']-z['audit_nominal_self'][i,arm]))))
            peakSum=max(peakSum,float(np.max(abs(terms.sum(axis=0)-p['a_eef_self']))))
            arms.append(dict(acceleration_components=terms,a_eef_self=p['a_eef_self'],
                reach=p['delta_a_C_reach_filtered'],T=T,object_estimate=estimate.object_pose_est,
                grasp_transforms=estimate.grasp_transforms))
        rows.append({k:np.asarray([a[k] for a in arms]) for k in arms[0]})
    if max(peakP,peakSelf,peakSum)>1e-10:raise RuntimeError(f'Primary offline replay not faithful: {peakP}, {peakSelf}, {peakSum}')
    return {k:np.asarray([r[k] for r in rows]) for k in rows[0]},dict(
        P_torque_replay_peak_error_Nm=peakP,nominal_self_replay_peak_error_Nm=peakSelf,
        command_decomposition_peak_error=peakSum,physical_steps=0,
        recorded_100Hz_peer_packets_only=True,production_state_updated=False)


def run(out=OUT):
    results={};raw={}
    def forbidden(*a,**kw):raise AssertionError('Primary shadow cannot integrate MuJoCo')
    with patch.object(mujoco,'mj_step',forbidden):
        for state in STATES:
            on,qa=replay(out/'branches'/state/'ON');off,qb=replay(out/'branches'/state/'OFF')
            z=load(out/'branches'/state/'ON/RAW.npz');zo=load(out/'branches'/state/'OFF/RAW.npz')
            J=z['audit_jacobian'];M=z['audit_mass_qq'];lam=z['audit_jacobian_damping'][...,None,None]
            inverse=np.linalg.solve(J@J.swapaxes(-1,-2)+lam**2*np.eye(6),J).swapaxes(-1,-2)
            delta=on['acceleration_components']-off['acceleration_components']
            torque=np.einsum('taij,taqj->taqi',M@inverse,delta)
            port=z['audit_delta_tau_total'];den=max(np.sum(port**2),1e-30)
            labels=('desired_feedforward','equivalent_Common_feedback','filtered_reaching','coordinate_connection')
            parts={label:dict(vector_RMS_Nm=float(np.sqrt(np.mean(np.sum(torque[:,:,k]**2,axis=(1,2))))),
                projection_along_current_port=float(np.sum(torque[:,:,k]*port)/den),
                opposite_fraction=float(np.mean(np.sum(torque[:,:,k]*port,axis=(1,2))<0))) for k,label in enumerate(labels)}
            actual=trajectory_decomposition(z,zo)['nominal_self_due_Primary_command']
            closure=float(np.max(abs(torque.sum(axis=2)-actual)))
            results[state]=dict(ON_replay=qa,OFF_replay=qb,components=parts,
                command_torque_subclosure_peak_Nm=closure,
                qualification='Algebraic subcomponents separable, but the observed state-feedback response has no separately labelled Internal-induced portion. Replacing equivalent feedback changes ordinary Common regulation; a counterfactual reference trajectory defines an additional Oracle policy rather than a uniquely identified reaction torque.',
                applied_C_run=False)
            for label,a in (('ON',on),('OFF',off)):
                raw.update({state+'_'+label+'_'+k:v for k,v in a.items()})
            raw[state+'_command_torque_components']=torque
            if closure>1e-10:raise RuntimeError('Primary subcomponent torque closure failed')
    np.savez_compressed(out/'C_PRIMARY_CONTROLLER_REPLAY.npz',**raw)
    write(out/'C_PRIMARY_SOURCE_COMPONENT_AUDIT.json',results)
    print('C controller-only replay complete; zero physical steps.',flush=True)


if __name__=='__main__':
    import argparse
    from pathlib import Path
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=OUT)
    run(parser.parse_args().out)
