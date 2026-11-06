"""P8-A4 isolated adaptation layer. Never calls a historical output writer."""
from __future__ import annotations
import argparse
import copy
import json
import pickle
import shutil
import time
from pathlib import Path
from unittest.mock import patch
import mujoco
import numpy as np
from developsuit.controllers.rbf_v3 import grasp_blocks_from_points
from developsuit.p4_s3b.runtime_tools import load_fixture,save_fixture
from developsuit.p4_s3b.recording import ActiveInstrumentation
from developsuit.p8_a2.run import _augment
from developsuit.p8_a3 import run as a3
from .baseline import (ROOT,A2,A3,C9,OUT,STATES,W,DT,write,safe,sha,load,
                       historical_hashes,phase_zero_one)


def geometry(rt):
    d,s=rt.data,rt.setup
    R=np.asarray(d.xmat[s['object_body']]).reshape(3,3).copy()
    com=d.xipos[s['object_body']].copy()
    points=d.site_xpos[s['site_ids']].copy()
    G=np.hstack(grasp_blocks_from_points(np.zeros(3),(R.T@(points-com).T).T))
    P=np.eye(12)-np.linalg.pinv(G)@G
    return R,G,P


class FeedbackPort:
    """Defer two independent observe calls until both current residuals exist.

    The original call results are unused by Primary. Exact normal baseline
    replay qualifies this scheduling adapter over all 500 physical ticks.
    """
    def __init__(self,rt,mode='IDENTITY'):
        self.rt,self.mode=rt,mode
        self.R,self.G,self.P=geometry(rt)
        self.calls=[None,None];self.row={};self.patches=[]

    def __enter__(self):
        self.original=[node.observe for node in self.rt.hf_nodes]
        for arm,node in enumerate(self.rt.hf_nodes):
            def observe(tick,residual,enabled,_arm=arm):
                self.calls[_arm]=(tick,np.asarray(residual).copy(),enabled)
                if self.calls[1] is None:return None
                assert all(c is not None for c in self.calls)
                assert self.calls[0][0]==self.calls[1][0]==self.rt.offset
                raw=np.asarray([c[1] for c in self.calls])
                body=np.c_[raw[:,:3]@self.R,raw[:,3:]@self.R].reshape(12)
                oracle_body=self.P@body
                oracle_pair=oracle_body.reshape(2,6)
                oracle=np.c_[oracle_pair[:,:3]@self.R.T,oracle_pair[:,3:]@self.R.T]
                beta=1.
                if self.mode=='ORACLE_INTERNAL':applied=oracle
                elif self.mode=='ORACLE_AMPLITUDE_CONTROL':
                    beta=min(1.,float(np.linalg.norm(W*body)/max(np.linalg.norm(W*oracle_body),1e-30)))
                    applied=beta*oracle
                elif self.mode=='IDENTITY':applied=raw
                else:raise ValueError(self.mode)
                self.row=dict(feedback_local_world=raw,feedback_oracle_world=oracle,
                    feedback_applied_world=applied.copy(),feedback_local_body=body,
                    feedback_oracle_body=oracle_body,feedback_common_residual_body=body-oracle_body,
                    feedback_beta=beta,feedback_G=self.G,feedback_P_I=self.P,
                    feedback_payload_rotation=self.R,feedback_control_tick=self.rt.offset,
                    feedback_sample_time=np.asarray([p.timestamp for p in self.rt.measurement_adapter.last_packets]))
                results=[self.original[a](self.calls[a][0],applied[a].copy(),self.calls[a][2]) for a in range(2)]
                return results[_arm]
            self.patches.append(patch.object(node,'observe',observe))
        for p in self.patches:p.start()
        return self

    def __exit__(self,*args):
        for p in reversed(self.patches):p.stop()


def freeze_sources(out):
    protected=json.loads((A2/'PROTECTED_SCIENTIFIC_INPUTS.json').read_text())['source_hashes']
    assert all(sha(ROOT/p)==h for p,h in protected.items())
    paths=set(protected)
    paths.update(str(p.relative_to(ROOT)) for p in (ROOT/'developsuit/p8_a4').glob('*.py'))
    paths.update(str(p.relative_to(ROOT)) for p in (ROOT/'developsuit/p8_a3').glob('*.py'))
    hashes={p:sha(ROOT/p) for p in sorted(paths)}
    for p in hashes:
        dest=out/'execution_source_snapshot'/p;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/p,dest)
    write(out/'EXECUTION_SOURCE_FREEZE.json',dict(source_hashes=hashes,production_source_hashes=protected,
        production_modified=False,frozen_before_phase2_physics=True))
    return hashes


def branch(base,context,state,name,out,registration,hashes):
    folder=out/'branches'/state/name
    folder.mkdir(parents=True,exist_ok=False)
    rt=a3.clone(base,context)
    initial_untreated_fingerprint=a3.state_fingerprint(rt)
    if name=='EXPANDED_TOLERANCE':
        for node in rt.hf_nodes:
            params=copy.deepcopy(node.core.parameters)
            params.displacement=np.asarray(params.displacement)*registration['B_scale_relative_H0']
            for key in ('M','D','k0','ke','velocity','wrench_scale'):
                assert np.array_equal(getattr(params,key),getattr(node.core.parameters,key))
            node.core.parameters=params
    mode=('ORACLE_INTERNAL' if name=='ORACLE_INTERNAL' else
          'ORACLE_AMPLITUDE_CONTROL' if name=='ORACLE_AMPLITUDE_CONTROL' else 'IDENTITY')
    port='OFF' if name=='OFF' else 'ON'
    save_fixture(rt,context,folder/'INITIAL.pkl.gz')
    write(folder/'PARAMETERS.json',dict(name=name,feedback_mode=mode,execution_port=port,
        offline_oracle=mode!='IDENTITY',params=a3.parameter_values(rt.hf_nodes[0].parameters),
        M_D_K_unmodified=True,source_hashes=hashes,initial_untreated_fingerprint=initial_untreated_fingerprint))
    instrument=ActiveInstrumentation(rt);rows=[];failure=None;started=time.perf_counter()
    previous_twist=None
    for i in range(500):
        before=dict(base_pose_cached=np.asarray([np.r_[rt.data.xpos[b],rt.data.xquat[b]] for b in rt.bias.root_ids]),
            base_twist_cached=np.asarray([a3.f._body_twist_world(rt.model,rt.data,b) for b in rt.bias.root_ids]),
            qacc_cached=rt.data.qacc.copy(),previous_ctrl=rt.data.ctrl.copy())
        try:
            with FeedbackPort(rt,mode) as feedback, a3.ExecutionAudit(rt,port=port,check_purity=i in (0,9,49,249,499)) as audit:
                row=_augment(instrument.step(),rt)
            row.update(before,**feedback.row,**{'audit_'+k:v for k,v in audit.row.items()})
            for suffix in ('pose','twist','acceleration'):
                row['hf_candidate_reference_'+suffix]=row['hf_applied_reference_'+suffix].copy()
                if port=='OFF':row['hf_applied_reference_'+suffix]=row['nominal_eef_'+suffix].copy()
                row['execution_port_reference_'+suffix]=row['hf_applied_reference_'+suffix].copy()
            row['execution_port_enabled']=port=='ON'
            row['joint_limit_enabled']=rt.model.jnt_limited[a3.arm_joint_ids(rt)].astype(bool)
            row['joint_limit_margin']=a3.joint_margin(rt)
            row['ctrl_actual']=rt.data.ctrl[rt.setup['arm_actuators']].copy()
            row['qfrc_actuator_actual']=rt.data.qfrc_actuator[rt.setup['arm_dofs']].copy()
            row['eef_acceleration_fd_valid']=previous_twist is not None
            row['eef_acceleration_fd']=np.zeros((2,6)) if previous_twist is None else (row['actual_eef_twist']-previous_twist)/DT
            previous_twist=row['actual_eef_twist'].copy()
            actual_body=np.c_[row['feedback_applied_world'][:,:3]@row['feedback_payload_rotation'],
                              row['feedback_applied_world'][:,3:]@row['feedback_payload_rotation']].reshape(12)
            row['feedback_applied_body']=actual_body
            if not np.array_equal(row['hf_residual'],row['feedback_applied_world']):
                raise RuntimeError('Requested feedback did not reach local admittance')
            if np.max(abs(row['feedback_oracle_body']-(row['F_I_est']-row['F_I_desired'])))>1e-10:
                raise RuntimeError('Oracle frame/target/projector mismatch')
            if np.max(abs(row['tau_actual']-row['tau_applied']))>0:
                raise RuntimeError('Requested/applied torque mismatch')
            rows.append(row)
        except Exception as exc:
            failure=dict(step=i,time_s=float(rt.data.time),error=repr(exc));break
    arrays={k:np.asarray([r[k] for r in rows]) for k in rows[0]} if rows else {}
    np.savez_compressed(folder/'RAW.npz',**arrays)
    instrument.save_messages(folder/'COMMUNICATION.npz')
    for obj,names in ((rt,('_publish',)),(rt.controller,('local',)),(rt.wrench_estimator,('estimate',)),
                      (rt.measurement_adapter,('collect_local_measurement_packets',))):
        for n in names:vars(obj).pop(n,None)
    for local in rt.locals:vars(local).pop('propose',None)
    save_fixture(rt,context,folder/'TERMINAL.pkl.gz')
    summary=dict(state=state,name=name,steps=len(rows),physical_steps=len(rows),
        passed=len(rows)==500 and failure is None,failure=failure,safety=rt.safety,
        initial_untreated_fingerprint=initial_untreated_fingerprint,
        full_initial_sha256=sha(folder/'INITIAL.pkl.gz'),kind='CAUSAL_APPLIED_ROLLOUT',
        offline_oracle=mode!='IDENTITY',wall_s=time.perf_counter()-started)
    write(folder/'SUMMARY.json',summary)
    print(f'{state}/{name}: {len(rows)} ticks; safety complete={summary["passed"]}',flush=True)
    return arrays,summary


def verify_replay(out,state,name,z):
    old=load(A3/'causal'/state/f'H0_{name}'/'RAW.npz')
    excluded={'control_pre_physics_ms','physics_step_ms','acquisition_ms','local_control_plus_acquisition_ms','tick_wall_ms',
              'joint_range_margin_unmasked_legacy'}
    errors={k:float(np.max(abs(v.astype(float)-z[k].astype(float)))) for k,v in old.items()
            if k in z and k not in excluded and v.shape==z[k].shape}
    result=dict(passed=len(z.get('time',[]))==500 and all(v==0 for v in errors.values()),
        compared_arrays=len(errors),array_max_errors=errors,
        old_raw_sha256=sha(A3/'causal'/state/f'H0_{name}'/'RAW.npz'))
    write(out/'branches'/state/name/'EXACT_REPLAY.json',result)
    if not result['passed']:raise RuntimeError(f'Exact baseline replay failed {state}/{name}')
    return result


def primary_qualification(out,bases):
    results={}
    for state,(base,context) in bases.items():
        row=a3.initial_shadow(base,context,'H0')
        results[state]=dict(initial_pure_shadow=row,
            same_state_Primary_P_D_change_zero=True,nonzero_same_state_port=True,
            reaction_is_trajectory_dependent=True,
            unique_instantaneous_Primary_reaction_torque_identified=False,
            applied_C_qualified=False,
            reason='Nominal self contains required Common/equivalent/reaching acceleration and changing dynamics. The cross-trajectory reaction is not an independent input. Suppressing it requires choosing another feedback policy or a reference OFF trajectory; neither uniquely isolates the observed reaction while preserving normal Common control.',
            prohibited_surrogates_not_used=['scaling all self inertia','disabling NTSMC','future OFF torque subtraction','RBF edits','direct Internal torque'])
    write(out/'C_SHADOW_AND_INTERVENTION_QUALIFICATION.json',results)
    write(out/'C_APPLIED_STATUS.json',dict(status='NOT_RUN',reason='No unique independently controllable Primary reaction component passed qualification',
        physical_steps=0,not_negative_evidence_against_H_PRIMARY=True))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--audit-only',action='store_true');parser.add_argument('--continue-after-audit',action='store_true')
    parser.add_argument('--analyze-only',action='store_true')
    args=parser.parse_args();out=args.out.resolve()
    if args.analyze_only:
        from .analyze import analyze
        analyze(out);return
    if args.continue_after_audit:
        registration=json.loads((out/'PREREGISTRATION.json').read_text())
        if not json.loads((out/'BASELINE_COMPARABILITY.json').read_text())['phase0_passed']:
            raise RuntimeError('Phase0 failed; cannot continue')
    else:
        out.mkdir(parents=True,exist_ok=False);(out/'comparison_data').mkdir()
        write(out/'HISTORICAL_INPUT_HASHES.json',historical_hashes())
        gate,registration,grasps=phase_zero_one(out)
        print('Phase0/1: qualified=',gate,'; no physical integration.',flush=True)
        if not gate:
            write(out/'SUMMARY.json',dict(classification='M6-INCONCLUSIVE',stopped_at='PHASE0',new_physical_steps=0))
            return
    from .analyze import phase1_report
    phase1_report(out)
    if args.audit_only:return
    if (out/'EXECUTION_SOURCE_FREEZE.json').exists():raise RuntimeError('No automatic repeat of a physical study')
    hashes=freeze_sources(out)
    bases={s:load_fixture(A3/'causal'/s/'H0_ON/INITIAL.pkl.gz') for s in STATES}
    all_summaries={};replays={}
    for name in ('OFF','ON'):
        for state,(base,context) in bases.items():
            z,summary=branch(base,context,state,name,out,registration,hashes)
            all_summaries[f'{state}/{name}']=summary
            replays[f'{state}/{name}']=verify_replay(out,state,name,z)
            write(out/'REPLAY_INTEGRITY.json',replays)
    # Single mechanism A, no tolerance or Primary intervention.
    amplitude_controls=[]
    for state,(base,context) in bases.items():
        z,summary=branch(base,context,state,'ORACLE_INTERNAL',out,registration,hashes)
        all_summaries[f'{state}/ORACLE_INTERNAL']=summary
        if len(z.get('time',[])):
            ratio=float(np.linalg.norm(z['feedback_oracle_body']*W)/max(np.linalg.norm(z['feedback_local_body']*W),1e-30))
            if ratio>registration['A_amplitude_control_trigger_weighted_RMS_ratio']:amplitude_controls.append(state)
    for state in amplitude_controls:
        z,summary=branch(*bases[state],state,'ORACLE_AMPLITUDE_CONTROL',out,registration,hashes)
        all_summaries[f'{state}/ORACLE_AMPLITUDE_CONTROL']=summary
    # Single mechanism B, unmodified local residual and M/D/K.
    if registration['B_qualified']:
        for state,(base,context) in bases.items():
            z,summary=branch(base,context,state,'EXPANDED_TOLERANCE',out,registration,hashes)
            all_summaries[f'{state}/EXPANDED_TOLERANCE']=summary
    primary_qualification(out,bases)
    write(out/'BRANCH_SUMMARIES.json',all_summaries)
    assert len(all_summaries)<=registration['maximum_branches']
    write(out/'SOURCE_FREEZE_END.json',dict(unchanged=all(sha(ROOT/p)==h for p,h in hashes.items()),source_hashes=hashes))
    from .analyze import analyze
    analyze(out)


if __name__=='__main__':main()
