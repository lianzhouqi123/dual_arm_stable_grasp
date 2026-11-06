"""Qualified OFFLINE ORACLE substitution of the self-execution reaching history.

Common wrench, instantaneous equivalent feedback, nominal dynamics, actual
local residual and all learning laws continue normally. No torque is appended.
The existing execution interface receives a different reaching-history term.
"""
from __future__ import annotations
import copy
import json
import shutil
from pathlib import Path
from unittest.mock import patch
import mujoco
import numpy as np
from developsuit.controllers import local_fullband_admittance_fast as fast
from developsuit.controllers.common_centered_eef_admittance_v1 import execute_incremental_arm_reference
from developsuit.controllers.rbf_v3 import rigid_grasp_acceleration
from developsuit.p4_s3b.runtime_tools import load_fixture
from developsuit.p8_a3 import run as a3
from . import run as runner
from .baseline import ROOT,OUT,A3,STATES,DT,load,write,sha

NAME='PRIMARY_REACH_HISTORY_ORACLE'
EXTRA_TORQUE_LIMIT_NM=.5
EXTRA_RATE_LIMIT_NM_S=200.
IdentityFeedback=runner.FeedbackPort


def replay_delta(reference,i,arm):
    reach=reference['OFF_reach'][i,arm]-reference['ON_reach'][i,arm]
    delta=np.linalg.solve(reference['ON_T'][i,arm],reach)
    pose=reference['ON_object_estimate'][i,arm]
    grasp=reference['ON_grasp_transforms'][i,arm,arm,:3]
    radius=a3.f.quat2mat(pose[3:])@grasp
    return np.r_[delta[:3]+np.cross(delta[3:],radius),delta[3:]]


def preflight(out,state,components):
    folder=out/'branches'/state/'ON';rt,context=load_fixture(folder/'INITIAL.pkl.gz')
    z=load(folder/'RAW.npz');locals=copy.deepcopy(rt.locals)
    ref={label+'_'+k:components[state+'_'+label+'_'+k] for label in ('ON','OFF')
         for k in ('reach','T','object_estimate','grasp_transforms','a_eef_self')}
    extras=[];normal_error=0.;purity=True
    for i in range(len(z['time'])):
        arms=[]
        for arm,node in enumerate(locals):
            da=replay_delta(ref,i,arm)
            args=[z['audit_nominal_pose'][i,arm],z['audit_nominal_velocity'][i,arm],z['audit_nominal_acceleration'][i,arm],
                  z['audit_compliant_pose'][i,arm],z['audit_compliant_velocity'][i,arm],z['audit_compliant_acceleration'][i,arm],
                  ref['ON_a_eef_self'][i,arm],z['audit_mass_qq'][i,arm],z['audit_jacobian'][i,arm],z['audit_frame_bias'][i,arm]]
            normal=execute_incremental_arm_reference(*args,natural_hz=2.5,jacobian_damping=.03)
            args[6]=args[6]+da
            altered=execute_incremental_arm_reference(*args,natural_hz=2.5,jacobian_damping=.03)
            rotation=a3.f.quat2mat(z['base_pose_cached'][i,arm,3:]).T
            base=z['base_twist_cached'][i,arm]
            inputs=dict(q=z['qpos'][i,rt.bias.qpos[arm]],dq=z['qvel_full'][i,rt.bias.dofs[arm]],
                base_twist=np.r_[rotation@base[:3],rotation@base[3:]],gravity=rotation@np.asarray(rt.model.opt.gravity))
            before=a3.digest(node)
            cf=copy.deepcopy(node)
            cp=type(cf).propose(cf,qddot_star=altered['qdd_star'],**inputs)
            purity &= a3.digest(node)==before
            actual=type(node).propose(node,qddot_star=normal['qdd_star'],**inputs)
            normal_error=max(normal_error,float(np.max(abs(actual['tau_E']-z['rbf_tau_E'][i,arm]))),
                             float(np.max(abs(normal['qdd_star']-z['audit_qdd_star_on'][i,arm]))))
            arms.append(altered['tau_self']-normal['tau_self']+cp['tau_E']-actual['tau_E'])
            node.update(actual,actual['s_E'],gate=True)
        extras.append(arms)
    extra=np.asarray(extras)
    rate=np.diff(np.concatenate((np.zeros((1,2,6)),extra),axis=0),axis=0)/DT
    summary=dict(normal_RBF_and_qdd_replay_peak_error=normal_error,shadow_purity=bool(purity),
        extra_torque_peak_Nm=float(np.max(abs(extra))),extra_rate_peak_Nm_s=float(np.max(abs(rate))),
        extra_torque_limit_Nm=EXTRA_TORQUE_LIMIT_NM,extra_rate_limit_Nm_s=EXTRA_RATE_LIMIT_NM_S,
        qualified=normal_error<1e-10 and purity and np.max(abs(extra))<=EXTRA_TORQUE_LIMIT_NM and np.max(abs(rate))<=EXTRA_RATE_LIMIT_NM_S,
        initial_extra_zero=bool(np.max(abs(extra[0]))<1e-12),physical_steps=0)
    np.savez_compressed(out/f'C_QUALIFICATION_SHADOW_{state}.npz',delta_tau=extra,delta_tau_rate=rate)
    return summary


class ReachHistoryPort:
    def __init__(self,rt,coordinator):
        self.rt,self.c=rt,coordinator
        self.feedback=IdentityFeedback(rt,'IDENTITY')
        self.patches=[];self.row={};self.primary=[None,None];self.normal_execution=[None,None]
        self.altered_execution=[None,None];self.extra=[None,None];self.execute_calls=0

    def __enter__(self):
        self.feedback.__enter__();rt=self.rt;c=self.c
        i=int(rt.offset)-c['initial_offset']
        if int(c['reference_index'][i])!=int(a3.f.TAKEOVER_INDEX+rt.offset):raise RuntimeError('Oracle reference index mismatch')
        original_primary=rt.controller.local
        def primary(**kwargs):
            result=original_primary(**kwargs);arm=kwargs['arm'];p=result['v3_probe']
            target=c['reference_reach'][i,arm]
            delta_obj=np.linalg.solve(p['T_C'],target-p['delta_a_C_reach_filtered'])
            delta=rigid_grasp_acceleration(kwargs['estimate'],delta_obj,np.zeros(6),arm)
            self.primary[arm]=dict(delta=delta,normal_reach=p['delta_a_C_reach_filtered'].copy(),
                                   used_reach=target.copy(),normal_acceleration=p['a_eef_self'].copy())
            return result
        original_execute=fast.execute_incremental_arm_reference
        def execute(*args,**kwargs):
            arm=self.execute_calls//2;on_call=self.execute_calls%2==0;self.execute_calls+=1
            normal=original_execute(*args,**kwargs)
            altered_args=list(args);altered_args[6]=np.asarray(args[6])+self.primary[arm]['delta']
            altered=original_execute(*altered_args,**kwargs)
            if on_call:self.normal_execution[arm]=normal;self.altered_execution[arm]=altered
            return altered
        self.patches.extend((patch.object(rt.controller,'local',primary),patch.object(fast,'execute_incremental_arm_reference',execute)))
        for arm,node in enumerate(rt.locals):
            original=node.propose
            def proposed(*,_arm=arm,_node=node,_original=original,**kwargs):
                before=a3.digest(_node)
                shadow=copy.deepcopy(_node);inputs={k:np.asarray(v).copy() for k,v in kwargs.items()}
                inputs['qddot_star']=self.normal_execution[_arm]['qdd_star']
                normal=type(shadow).propose(shadow,**inputs)
                if a3.digest(_node)!=before:raise RuntimeError('C shadow contaminated local state')
                actual=_original(**kwargs)
                self.extra[_arm]=dict(self_torque=self.altered_execution[_arm]['tau_self']-self.normal_execution[_arm]['tau_self'],
                                      RBF_torque=actual['tau_E']-normal['tau_E'])
                return actual
            self.patches.append(patch.object(node,'propose',proposed))
        original_protocol=a3.f._apply_frozen_plant_protocol
        def protocol(*args,**kwargs):
            extra_self=np.asarray([e['self_torque'] for e in self.extra]);extra_rbf=np.asarray([e['RBF_torque'] for e in self.extra])
            extra=extra_self+extra_rbf;rate=(extra-c['previous_extra'])/DT
            if np.max(abs(extra))>EXTRA_TORQUE_LIMIT_NM or np.max(abs(rate))>EXTRA_RATE_LIMIT_NM_S:
                c['events'].append(dict(time=float(rt.data.time),step=i,extra=extra,rate=rate,applied=False))
                raise RuntimeError('C frozen extra torque/rate qualification boundary exceeded')
            self.row.update(self.feedback.row,C_extra_tau_self=extra_self,C_extra_tau_RBF=extra_rbf,
                C_extra_tau_total=extra,C_extra_tau_rate=rate,C_reference_global_index=c['reference_index'][i],
                C_normal_reaching=np.asarray([p['normal_reach'] for p in self.primary]),
                C_used_reaching=np.asarray([p['used_reach'] for p in self.primary]),
                C_acceleration_correction=np.asarray([p['delta'] for p in self.primary]),
                C_normal_nominal_acceleration=np.asarray([p['normal_acceleration'] for p in self.primary]),
                C_normal_ON_self=np.asarray([e['tau_self'] for e in self.normal_execution]))
            c['previous_extra']=extra.copy()
            return original_protocol(*args,**kwargs)
        self.patches.append(patch.object(a3.f,'_apply_frozen_plant_protocol',protocol))
        for p in self.patches:p.start()
        return self

    def __exit__(self,*args):
        for p in reversed(self.patches):p.stop()
        self.feedback.__exit__(*args)


def main(out=OUT):
    if (out/'C_CAUSAL_RUN_START.json').exists():raise RuntimeError('Do not repeat C physical branches')
    policy=dict(name=NAME,status='OFFLINE_ORACLE',
        target='Only the filtered reaching history in nominal self execution; normal current equivalent feedback and Common wrench stay active',
        reference='Previously completed exact matched OFF filtered reaching at the same control index; never a later index',
        real_controller_reach_filter_update='normal per-arm 3Hz recurrence retained; only its self-execution output is replaced',
        unchanged=['Primary NTSMC gains and Common wrench','instantaneous equivalent feedback','Mqq/J/bias','RBF learning','Observer','local residual','H0 d/M/D/K','weld'],
        extra_torque_limit_Nm=EXTRA_TORQUE_LIMIT_NM,extra_rate_limit_Nm_s=EXTRA_RATE_LIMIT_NM_S,
        cap_rule='Fixed 0.5Nm per joint and 200Nm/s extra before shadow qualification; never increased after results',
        deployable=False,physical_transmission_inferred_from_shadow=False,
        scope='Identifies filtered reaching-history interaction only; not the whole abstract Primary reaction')
    write(out/'C_REACH_HISTORY_POLICY_PREREGISTRATION.json',policy)
    components=load(out/'C_PRIMARY_CONTROLLER_REPLAY.npz')
    qualification={s:preflight(out,s,components) for s in STATES}
    write(out/'C_REACH_HISTORY_SAFETY_QUALIFICATION.json',qualification)
    if not all(q['qualified'] for q in qualification.values()):
        write(out/'C_APPLIED_STATUS.json',dict(status='NOT_RUN',reason='Fixed C shadow safety bounds did not pass',qualification=qualification));return
    hashes={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'developsuit/p8_a4').glob('*.py')}
    for p in hashes:
        dest=out/'C_execution_source_snapshot'/p;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/p,dest)
    write(out/'C_CAUSAL_RUN_START.json',dict(policy=policy,qualification=qualification,source_hashes=hashes,
        additional_physics_budget_steps=1000,planned_branches=2))
    summaries=json.loads((out/'BRANCH_SUMMARIES.json').read_text());reg=json.loads((out/'PREREGISTRATION.json').read_text())
    if len(summaries)+2>reg['maximum_branches']:raise RuntimeError('No remaining budget for C')
    for state in STATES:
        base,context=load_fixture(A3/'causal'/state/'H0_ON/INITIAL.pkl.gz')
        off=load(out/'branches'/state/'OFF/RAW.npz')
        coordinator=dict(initial_offset=base.offset,reference_index=off['global_index'],reference_reach=off['reaching_filtered'],
            previous_extra=np.zeros((2,6)),events=[])
        with patch.object(runner,'FeedbackPort',lambda rt,mode:ReachHistoryPort(rt,coordinator)):
            arrays,summary=runner.branch(base,context,state,NAME,out,reg,hashes)
        summary.update(offline_oracle=True,mechanism='C filtered reaching history',C_extra_events=coordinator['events'])
        folder=out/'branches'/state/NAME
        write(folder/'SUMMARY.json',summary)
        parameters=json.loads((folder/'PARAMETERS.json').read_text())
        parameters.update(offline_oracle=True,oracle_policy=policy,
            feedback_mode='IDENTITY (unchanged local residual); Oracle is at self reaching-history execution only')
        write(folder/'PARAMETERS.json',parameters)
        write(folder/'C_SAFETY_EVENTS.json',coordinator['events'])
        summaries[f'{state}/{NAME}']=summary
    write(out/'BRANCH_SUMMARIES.json',summaries)
    write(out/'C_APPLIED_STATUS.json',dict(status='COMPLETED' if all(s['passed'] for k,s in summaries.items() if k.endswith(NAME)) else 'STOPPED_BY_SAFETY',
        offline_oracle=True,policy=policy,qualified_component='filtered reaching history',
        physical_steps=sum(s['physical_steps'] for k,s in summaries.items() if k.endswith(NAME)),
        full_abstract_Primary_reaction_independently_identified=False))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=OUT)
    main(parser.parse_args().out)
