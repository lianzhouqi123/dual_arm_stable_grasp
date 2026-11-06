"""P8-A6: necessary numerical checks, eight matched physical branches."""
from __future__ import annotations
import argparse
import copy
import json
import shutil
import time
from pathlib import Path
from unittest.mock import patch
import mujoco
import numpy as np
from developsuit.p4_s3b.common import f,demo,write
from developsuit.p4_s3b.recording import cached_physics
from developsuit.p8_a3 import run as a3
from developsuit.p8_a5.run import snapshot,capture_row,failure_frame,sha,load_snapshot
from .control import ReferenceAdapter
from .mapping import mapping_tests

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/p8_a6_object_eef_reference_interface_reconstruction_v1'
A5=ROOT/'results/p8_a5_primary_admittance_architecture_experiment_v1'
STATES=('circle_18s','disturbance_28s')
CONFIGS={
    'H0':dict(geometry=False,unified=False,change='P8-A5 H0 unchanged'),
    'G1':dict(geometry=True,unified=False,change='confirmed COM->EEF radius correction only'),
    'REF1':dict(geometry=False,unified=True,change='finite relative log-reference feedback and 100Hz causal reconstruction; no old incremental port'),
    'G1+REF1':dict(geometry=True,unified=True,change='the two independently switchable changes combined'),
}


class CapturedBeforePlant(RuntimeError):pass


def same_state(base,context,name):
    """One controller proposal only; abort before protocol, forward or step."""
    rt=a3.clone(base,context);adapter=ReferenceAdapter(rt,name);adapter.reset()
    def stop(*args,**kwargs):raise CapturedBeforePlant()
    def forbidden(*args,**kwargs):raise AssertionError('same-state evaluation must not invoke MuJoCo forward/step')
    with adapter,patch.object(f,'_apply_frozen_plant_protocol',stop),patch.object(mujoco,'mj_step',forbidden),patch.object(mujoco,'mj_forward',forbidden):
        try:rt.step()
        except CapturedBeforePlant:pass
        else:raise RuntimeError('same-state boundary not reached')
    # The inherited protocol wrapper is bypassed by the stop patch. Rebuild
    # the complete proposed request from the captured actual components.
    p=adapter.primary;e=adapter.executions;r=adapter.proposals
    request=np.concatenate([q['bias']+q['static_combined']-q['nominal_self']+x['tau_self']+q['P']+q['D']+b['tau_E'] for q,x,b in zip(p,e,r)])
    adapter.accepted_request=request;rt.offset+=1
    data=adapter.arrays();data['time']=float(rt.data.time);data['ctrl_unchanged']=np.array_equal(rt.data.ctrl,base.data.ctrl)
    return data,rt


def preflight(bases,out):
    from scipy.spatial.transform import Rotation
    from developsuit.controllers.common_centered_eef_admittance_v1 import execute_incremental_arm_reference
    from developsuit.controllers.rbf_v3 import RBFV3LocalArm
    records={}
    for state,(base,context) in bases.items():
        data={};clones={}
        for name in CONFIGS:
            data[name],clones[name]=same_state(base,context,name)
            np.savez_compressed(out/'same_state'/f'{state}_{name.replace("+","_")}.npz',**data[name])
        h=data['H0'];comparisons={}
        for name,d in data.items():
            comparisons[name]={k:dict(delta=d[k]-h[k],vector_RMS=float(np.sqrt(np.mean((d[k]-h[k])**2))),peak=float(np.max(abs(d[k]-h[k]))))
                for k in ('a_eef_self','qdd_star','tau_self','rbf_tau_E','requested','P','e_C','reaching_filtered')}
        # An exact anchored rewrite and the ordinary absolute SO3 PD rewrite
        # are distinguished; a Euclidean identity is not asserted on SO(3).
        equivalence=[]
        rt=clones['H0']
        for arm in range(2):
            kp=(2*np.pi*2.5)**2;kd=2*2*np.pi*2.5
            # Linear blocks of the complete unified law cancel exactly.
            anchored=h['nominal_a_eef_self'][arm]+h['delta_acceleration'][arm]+kd*h['delta_velocity'][arm]+kp*h['delta_pose'][arm]
            # The anchored expression is exactly the original target, up to
            # the last summation order; no physical run is warranted.
            original=h['a_eef_self'][arm]
            shadow=copy.deepcopy(base.locals[arm])
            reference=rt.schedule['desired_pose'][f.TAKEOVER_INDEX+base.offset]
            from developsuit.runtime.local_fullband_runtime import _nominal_eef_references
            idx=f.TAKEOVER_INDEX+base.offset
            np0,nv,na=_nominal_eef_references(reference,rt.schedule['desired_twist'][idx],rt.schedule['desired_acceleration'][idx],np.asarray(rt.calibration['grasps']))
            from developsuit.controllers.local_admittance_primitives import compose_local
            node=rt.hf_nodes[arm];cp,cv,ca=compose_local(np0[arm],nv[arm],na[arm],node.x,node.v,node.acceleration)
            actual=h['actual_pose'][arm]
            def error(target):
                return np.r_[target[:3]-actual[:3],(Rotation.from_quat(target[[4,5,6,3]])*Rotation.from_quat(actual[[4,5,6,3]]).inv()).as_rotvec()]
            bch=kp*(error(cp)-error(np0[arm])-h['delta_pose'][arm])
            J=h['J'][arm];M=h['mass'][arm];bias=h['a_bias'][arm]
            qddA=J.T@np.linalg.solve(J@J.T+.03**2*np.eye(6),anchored-bias)
            qddL=J.T@np.linalg.solve(J@J.T+.03**2*np.eye(6),original+bch-bias)
            root=base.bias.root_ids[arm];R=f.quat2mat(base.data.xquat[root]).T
            bt=f._body_twist_world(base.model,base.data,root)
            kwargs=dict(q=base.data.qpos[base.bias.qpos[arm]],dq=base.data.qvel[base.bias.dofs[arm]],base_twist=np.r_[R@bt[:3],R@bt[3:]],gravity=R@np.asarray(base.model.opt.gravity))
            proposalA=RBFV3LocalArm.propose(shadow,qddot_star=qddA,**kwargs)
            proposalL=RBFV3LocalArm.propose(copy.deepcopy(base.locals[arm]),qddot_star=qddL,**kwargs)
            equivalence.append(dict(arm=arm,anchored_acceleration_delta=anchored-original,
                anchored_qdd_delta=qddA-h['qdd_star'][arm],anchored_self_delta=M@qddA-h['tau_self'][arm],
                anchored_RBF_delta=proposalA['tau_E']-h['rbf_tau_E'][arm],
                anchored_total_delta=M@qddA-h['tau_self'][arm]+proposalA['tau_E']-h['rbf_tau_E'][arm],
                literal_absolute_SO3_PD_acceleration_delta=bch,literal_absolute_SO3_PD_qdd_delta=qddL-h['qdd_star'][arm],
                literal_absolute_SO3_PD_total_delta=M@qddL-h['tau_self'][arm]+proposalL['tau_E']-h['rbf_tau_E'][arm]))
        records[state]=dict(comparisons=comparisons,equivalence=equivalence,physical_steps=0,
            label='REFERENCE_REFACTOR_ALGEBRAICALLY_EQUIVALENT (anchored original law); absolute SO3 PD differs by BCH terms',
            REF1_non_equivalent=bool(comparisons['REF1']['requested']['peak']>1e-10))
    write(out/'SAME_STATE_COMPARISON.json',records)
    if not all(r['REF1_non_equivalent'] for r in records.values()):raise RuntimeError('REF1 is equivalent: do not run it as an independent candidate')
    return records


def run_branch(base,context,state,name,out,hashes,steps=2000):
    folder=out/'branches'/state/name;folder.mkdir(parents=True,exist_ok=False)
    rt=a3.clone(base,context);untreated=a3.state_fingerprint(rt)
    adapter=ReferenceAdapter(rt,name)
    snapshot(rt,context,folder/'INITIAL.pkl.gz',name,adapter)
    write(folder/'PARAMETERS.json',dict(config=name,spec=CONFIGS[name],
        parameters=[a3.parameter_values(n.parameters) for n in rt.hf_nodes],
        execution_hz=rt._natural_hz,reaching_hz=rt.controller.v3.reach_cutoff_hz,
        reaching_alpha=rt.controller.reach_filter_alpha,kappa=[n.reference.kappa for n in rt.locals],
        R1=False,C2=False,source_hashes=hashes,relative_initialization='first current 100Hz packet, no future or pre-roll'))
    rows=[];failure=None;physical_steps=0;started=time.perf_counter();rt._p8a5_previous_actual=rt.previous.copy()
    advance=mujoco.mj_step
    def step(model,data,*args,**kwargs):
        nonlocal physical_steps
        assert model is rt.model and data is rt.data and not args and kwargs.get('nstep',1)==1
        result=advance(model,data,*args,**kwargs);physical_steps+=1;return result
    with adapter,patch.object(mujoco,'mj_step',step):
        for i in range(steps):
            adapter.reset();now=float(rt.data.time)
            qpos,qvel=rt.data.qpos.copy(),rt.data.qvel.copy();ctrl_before=rt.data.ctrl.copy()
            packets=rt.measurement_adapter.last_packets;before=cached_physics(rt);count=physical_steps
            try:
                native=rt.step();row=capture_row(native,before,rt,adapter,qpos,qvel,packets,now);rows.append(row)
                if physical_steps!=count+1 or abs(float(rt.data.time)-now-.001)>1e-8:raise RuntimeError('one-step cadence changed')
                if not row['post_state_finite'] or not row['weld_active'].all() or row['warning_count']:raise RuntimeError('post-step physical safety failed')
                if not np.array_equal(row['tau_requested'],row['tau_actual']):raise RuntimeError('request/applied differs')
                if i%500==499:print(f'{state}/{name}: {i+1}/{steps} physical steps',flush=True)
            except Exception as exc:
                captured=failure_frame(exc);captured.pop('_native_row',None)
                failure=dict(step=i,time_s=float(rt.data.time),error=repr(exc),physical_step_taken=physical_steps>count,
                    ctrl_unchanged_since_tick_start=bool(np.array_equal(rt.data.ctrl,ctrl_before)),**captured)
                write(folder/'FAILURE.json',failure)
                np.savez_compressed(folder/'FAILURE_PHYSICAL_STATE.npz',qpos=rt.data.qpos,qvel=rt.data.qvel,ctrl=rt.data.ctrl,
                    qacc=rt.data.qacc,qacc_warmstart=rt.data.qacc_warmstart,time=float(rt.data.time),eq_active=rt.data.eq_active)
                break
    arrays={k:np.asarray([r[k] for r in rows]) for k in rows[0]} if rows else {}
    np.savez_compressed(folder/'RAW.npz',**arrays)
    snapshot(rt,context,folder/'TERMINAL.pkl.gz',name,adapter)
    for label,records in (('COORDINATION',adapter.network),('COMMUNICATION',adapter.motion_messages)):
        if records:np.savez_compressed(folder/f'{label}.npz',**{k:np.asarray([r[k] for r in records]) for k in records[0]})
    if name=='H0' and rows:
        with np.load(A5/'branches'/state/'H0/RAW.npz') as old:
            errors={k:float(np.max(abs(arrays[k]-old[k][:len(rows)]))) for k in
                ('qpos','qvel_full','object_error','F_I_est','F_I_weld','tau_actual','torque_rate_actual','hf_x','hf_v','hf_acceleration','exec_reaching_filtered')}
        write(folder/'H0_EXACT_REPLAY.json',dict(passed=all(v==0 for v in errors.values()),errors=errors,samples=len(rows)))
    summary=dict(state=state,config=name,requested_steps=steps,recorded_control_rows=len(rows),physical_steps=physical_steps,
        completed=physical_steps==steps and failure is None,failure=failure,original_safety=rt.safety,
        initial_untreated_fingerprint=untreated,initial_sha256=sha(folder/'INITIAL.pkl.gz'),wall_s=time.perf_counter()-started)
    write(folder/'SUMMARY.json',summary)
    print(f'{state}/{name}: complete={summary["completed"]}, physics={physical_steps}, failure={failure and failure["error"]}',flush=True)
    return summary


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=OUT);p.add_argument('--analyze-only',action='store_true')
    args=p.parse_args();out=args.out.resolve()
    if args.analyze_only:
        from .analyze import analyze
        analyze(out);return
    from .tests import run_tests
    tests=run_tests()
    if not tests['passed']:raise RuntimeError(tests)
    mapping=mapping_tests()
    if not mapping['passed']:raise RuntimeError('mapping numerical verification failed')
    out.mkdir(parents=True,exist_ok=False);(out/'same_state').mkdir()
    write(out/'CODE_TESTS.json',tests);write(out/'MAPPING_NUMERICAL_TESTS.json',mapping)
    demo._configure()
    protected=json.loads((A5/'SOURCE_HASHES.json').read_text())['production_hashes']
    if not all(sha(ROOT/k)==v for k,v in protected.items()):raise RuntimeError('production source changed since H0')
    paths=set(protected)
    for package in ('p8_a6','p8_a5'):
        paths.update(str(q.relative_to(ROOT)) for q in (ROOT/'developsuit'/package).glob('*.py'))
    hashes={k:sha(ROOT/k) for k in sorted(paths)}
    for path in hashes:
        dest=out/'source_snapshot'/path;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/path,dest)
    write(out/'SOURCE_AND_PARAMETER_RECORD.json',dict(hashes=hashes,production_hashes=protected,
        environment='mujoco_warp_rl',configs=CONFIGS,dt=.001,reaching_hz=3.,execution_hz=2.5,kappa=2.,R1=False,C2=False,
        headline_internal='formal physical contact-wrench Observer full 12D PI projection',weld='offline cross-check only'))
    write(out/'EXPERIMENT_CONFIGS.json',dict(configs=CONFIGS,states=STATES,steps=2000,dt=.001,
        no_result_based_tuning=True,no_research_small_torque_gate=True,performance_only='3mm/2deg',
        REF1_name='REF1_UNIFIED_EEF_COMMON_RELATIVE_EXECUTION',
        REF1='100Hz relative reference Taylor2 / actual relative Taylor1; finite 2.5Hz feedback, exact H_C acceleration-null projection; not a call-order refactor'))
    bases={}
    for state in STATES:
        rt,context,_=load_snapshot(A5/'branches'/state/'H0/INITIAL.pkl.gz');bases[state]=(rt,context)
    write(out/'MATCHED_STATES.json',{s:dict(source=str(A5/'branches'/s/'H0/INITIAL.pkl.gz'),time=float(rt.data.time),offset=rt.offset,
        fingerprint=a3.state_fingerprint(rt),source_sha256=sha(A5/'branches'/s/'H0/INITIAL.pkl.gz')) for s,(rt,_) in bases.items()})
    preflight(bases,out)
    summaries={}
    for name in CONFIGS:
        for state,(base,context) in bases.items():
            summaries[f'{state}/{name}']=run_branch(base,context,state,name,out,hashes)
            write(out/'RUN_SUMMARIES.json',summaries)
    write(out/'PRODUCTION_UNCHANGED.json',dict(unchanged=all(sha(ROOT/k)==v for k,v in protected.items())))
    from .analyze import analyze
    analyze(out)

if __name__=='__main__':main()
