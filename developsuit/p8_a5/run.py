"""Fourteen matched 2-second real MuJoCo runs; no shadow/Oracle rollouts."""
from __future__ import annotations
import argparse
import copy
import gzip
import json
import pickle
import shutil
import time
import traceback
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import mujoco
import numpy as np
from developsuit.p4_s3b.common import f,demo,write,safe
from developsuit.p4_s3b.runtime_tools import load_fixture
from developsuit.p4_s3b.recording import cached_physics
from developsuit.p8_a3 import run as a3
from .control import ArchitectureAdapter

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/p8_a5_primary_admittance_architecture_experiment_v1'
A3=ROOT/'results/p8_a3_local_admittance_execution_authority_v1'
STATES=('circle_18s','disturbance_28s')
CONFIGS={
    'H0':dict(change='none; d10/M0/D0/K0, original execution/reaching'),
    'A1':dict(change='incremental execution frequency only',execution_hz=1.),
    'A2':dict(change='incremental acceleration only',execution_hz=0.),
    'B1':dict(change='linear k0 only; absolute ke fixed',k0_scale=.5),
    'D1':dict(change='relative reference with 100Hz shared nominal-COM SE3 jets and causal C2 reconstruction'),
    'E1':dict(change='100Hz filtered-reaching-history coordination at shared nominal payload COM',eta=0.),
    'E2':dict(change='independent reaching frequency only',reach_hz=10.),
}


def sha(path):
    import hashlib
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def apply_config(rt,name):
    spec=CONFIGS[name]
    if 'execution_hz' in spec:rt._natural_hz=spec['execution_hz']
    if name=='B1':
        for node in rt.hf_nodes:
            original=node.core.parameters
            p=copy.deepcopy(original);p.k0=np.asarray(p.k0)*.5
            assert np.array_equal(p.ke,original.ke)
            node.core.parameters=p
    if name=='E2':
        rt.controller.v3=replace(rt.controller.v3,reach_cutoff_hz=10.)
        rt.controller.reach_filter_alpha=1-np.exp(-2*np.pi*10*.001)
    assert not rt.r1_settings.enabled and not rt.r1_settings.c2_checks_enabled


def snapshot(rt,context,path,config,adapter=None):
    fields=('controller','smoothers','packets','locals','hf_nodes','shared_rotation',
            '_last_plot_coordinate','safety','previous','offset')
    state={k:getattr(rt,k) for k in fields}
    with gzip.open(path,'wb',compresslevel=3) as stream:
        pickle.dump(dict(data=rt.data,state=state,context=context,schedule=rt.schedule,
            measurements=rt.measurement_adapter.last_packets,causal=rt.measurement_adapter._causal,
            runtime_attributes=dict(_natural_hz=rt._natural_hz),
            observer_counter=rt.wrench_estimator.estimate_count,
            acquisition_counter=rt.measurement_adapter.estimate_count,
            adapter_state=adapter.state() if adapter else dict(config=config,D_epoch=None,E_epoch=None),
            config=config),stream,protocol=5)


def load_snapshot(path):
    rt,context=load_fixture(path)
    with gzip.open(path,'rb') as stream:saved=pickle.load(stream)
    for k,v in saved.get('runtime_attributes',{}).items():setattr(rt,k,v)
    rt.wrench_estimator.estimate_count=saved.get('observer_counter',0)
    rt.measurement_adapter.estimate_count=saved.get('acquisition_counter',0)
    return rt,context,saved.get('adapter_state')


def failure_frame(exc):
    result={};tb=exc.__traceback__
    while tb is not None:
        frame=tb.tb_frame;values=frame.f_locals
        if frame.f_code.co_name=='step' and 'outputs' in values and 'applied' in values:
            result['requested_or_partial_tau']=np.asarray(values['applied']).copy()
            result['complete_final_request']=('joint torque bound reached' in str(exc) or 'actuator control range reached' in str(exc))
            if 'row' in values:result['_native_row']=values['row']
        if 'correction' in values and np.asarray(values['correction']).shape==(6,):
            result['local_rejected_correction']=np.asarray(values['correction']).copy()
        tb=tb.tb_next
    return result


def capture_row(native,before,rt,adapter,qpos,qvel,packets,now):
    row=dict(native,**before,qpos=qpos,qvel_full=qvel)
    execution=adapter.arrays()
    row.update({'exec_'+k:v for k,v in execution.items()})
    contacts=adapter.data['contact'];R=before['payload_rotation']
    body=np.c_[contacts[:,:3]@R,contacts[:,3:]@R].reshape(12)
    desired=execution['desired_contact'];desired_body=np.c_[desired[:,:3]@R,desired[:,3:]@R].reshape(12)
    actual=rt.data.actuator_force[rt.setup['arm_actuators']].copy()
    row.update(F_contact_est_world=contacts,F_contact_est_body=body,F_I_est=before['P_I']@body,
        F_I_desired=before['P_I']@desired_body,Common_est=before['G']@body,Common_desired=before['G']@desired_body,
        tau_requested=execution['requested'],tau_actual=actual,
        torque_rate_actual=(actual-rt._p8a5_previous_actual)/.001,
        ctrl_actual=rt.data.ctrl[rt.setup['arm_actuators']].copy(),
        qfrc_actuator_actual=rt.data.qfrc_actuator[rt.setup['arm_dofs']].copy(),
        observer_sample_time=np.asarray([p.timestamp for p in packets]),
        measurement_available_time=np.asarray([p.sample_available_time for p in packets]),
        observer_use_time=np.full(2,now),
        raw_FT=np.asarray([p.sensor_wrench for p in packets]),
        peer_tick=np.asarray([s._target_packet.tick for s in rt.smoothers]),
        weld_active=rt.data.eq_active[rt.setup['equality_ids']].copy(),warning_count=f._warning_count(rt.data),
        solver_niter=rt.data.solver_niter.copy(),post_state_finite=bool(np.isfinite(np.r_[rt.data.qpos,rt.data.qvel,rt.data.qacc,actual]).all()))
    rt._p8a5_previous_actual=actual.copy()
    params=[node.parameters for node in rt.hf_nodes]
    row['hf_linear_spring']=np.asarray([p.k0*x for p,x in zip(params,row['hf_x'])])
    row['hf_nonlinear_restore']=np.asarray([n.last['restoring']-p.k0*n.last['x'] for n,p in zip(rt.hf_nodes,params)])
    for key in ('potential','position_hit','velocity_hit','projected'):
        row['hf_'+key]=np.asarray([n.last[key] for n in rt.hf_nodes])
    row['hf_nonlinear_edge_active']=np.asarray([abs(n.x)>.6*n.parameters.displacement for n in rt.hf_nodes])
    return row


def run_branch(base,context,state,name,out,hashes):
    folder=out/'branches'/state/name;folder.mkdir(parents=True,exist_ok=False)
    rt=a3.clone(base,context);untreated=a3.state_fingerprint(rt)
    apply_config(rt,name)
    adapter=ArchitectureAdapter(rt,name)
    snapshot(rt,context,folder/'INITIAL.pkl.gz',name,adapter)
    write(folder/'PARAMETERS.json',dict(config=name,spec=CONFIGS[name],
        parameters=[a3.parameter_values(n.parameters) for n in rt.hf_nodes],
        execution_hz=rt._natural_hz,reaching_hz=rt.controller.v3.reach_cutoff_hz,
        reaching_alpha=rt.controller.reach_filter_alpha,kappa=[n.reference.kappa for n in rt.locals],
        R1=False,C2=False,source_hashes=hashes))
    rows=[];failure=None;physical_steps=0;started=time.perf_counter()
    rt._p8a5_previous_actual=rt.previous.copy()
    advance=mujoco.mj_step
    def step(model,data,*args,**kwargs):
        nonlocal physical_steps
        assert data is rt.data and model is rt.model and not args and kwargs.get('nstep',1)==1
        result=advance(model,data,*args,**kwargs);physical_steps+=1;return result
    with adapter,patch.object(mujoco,'mj_step',step):
        for i in range(2000):
            adapter.reset();now=float(rt.data.time)
            qpos,qvel=rt.data.qpos.copy(),rt.data.qvel.copy();ctrl_before=rt.data.ctrl.copy()
            packets=rt.measurement_adapter.last_packets
            before=cached_physics(rt);count_before=physical_steps
            try:
                native=rt.step()
                row=capture_row(native,before,rt,adapter,qpos,qvel,packets,now);rows.append(row)
                if physical_steps!=count_before+1 or abs(float(rt.data.time)-now-.001)>1e-8:
                    raise RuntimeError('original one-step cadence failed')
                if not row['post_state_finite'] or not row['weld_active'].all() or row['warning_count']:
                    raise RuntimeError('original post-step finite/weld/solver safety failure')
                if not np.array_equal(row['tau_requested'],row['tau_actual']) or not np.array_equal(row['tau_requested'],row['ctrl_actual']):
                    raise RuntimeError('actual actuator output differs from accepted request')
                if i%500==499:print(f'{state}/{name}: {i+1}/2000 physical steps',flush=True)
            except Exception as exc:
                captured=failure_frame(exc);captured.pop('_native_row',None)
                failure=dict(step=i,time_s=float(rt.data.time),error=repr(exc),
                    physical_step_taken=physical_steps>count_before,
                    ctrl_unchanged_since_tick_start=bool(np.array_equal(rt.data.ctrl,ctrl_before)),
                    **captured)
                write(folder/'FAILURE.json',failure)
                np.savez_compressed(folder/'FAILURE_PHYSICAL_STATE.npz',qpos=rt.data.qpos,qvel=rt.data.qvel,
                    ctrl=rt.data.ctrl,qacc=rt.data.qacc,qacc_warmstart=rt.data.qacc_warmstart,
                    time=float(rt.data.time),eq_active=rt.data.eq_active)
                break
    arrays={k:np.asarray([r[k] for r in rows]) for k in rows[0]} if rows else {}
    np.savez_compressed(folder/'RAW.npz',**arrays)
    snapshot(rt,context,folder/'TERMINAL.pkl.gz',name,adapter)
    if adapter.network:
        np.savez_compressed(folder/'COORDINATION.npz',**{k:np.asarray([r[k] for r in adapter.network]) for k in adapter.network[0]})
    if adapter.motion_messages:
        np.savez_compressed(folder/'COMMUNICATION.npz',**{k:np.asarray([r[k] for r in adapter.motion_messages]) for k in adapter.motion_messages[0]})
    if name=='H0' and len(rows)>=500:
        old=np.load(A3/'causal'/state/'H0_ON/RAW.npz')
        keys=('qpos','qvel_full','object_error','F_I_weld','F_I_est','tau_actual','torque_rate_actual','hf_x','hf_v','hf_acceleration','reaching_filtered')
        errors={k:float(np.max(abs(arrays['exec_reaching_filtered' if k=='reaching_filtered' else k][:500]-old[k]))) for k in keys}
        write(folder/'H0_PREFIX_REPLAY.json',dict(passed=all(v==0 for v in errors.values()),array_errors=errors,compared_steps=500))
    summary=dict(state=state,config=name,requested_steps=2000,recorded_control_rows=len(rows),physical_steps=physical_steps,
        completed=physical_steps==2000 and failure is None,failure=failure,original_safety=rt.safety,
        initial_untreated_fingerprint=untreated,initial_sha256=sha(folder/'INITIAL.pkl.gz'),wall_s=time.perf_counter()-started)
    write(folder/'SUMMARY.json',summary)
    print(f'{state}/{name}: completed={summary["completed"]}, physics={physical_steps}, failure={failure and failure["error"]}',flush=True)
    return summary


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=OUT);p.add_argument('--analyze-only',action='store_true')
    args=p.parse_args();out=args.out.resolve()
    if args.analyze_only:
        from .analyze import analyze
        analyze(out);return
    from .tests import run_tests
    tests=run_tests()
    if not tests['passed']:raise RuntimeError('basic code/kinematics tests failed')
    out.mkdir(parents=True,exist_ok=False);write(out/'CODE_TESTS.json',tests)
    demo._configure()
    protected=json.loads((ROOT/'results/p8_a2_fullband_admittance_dynamic_compliance_v1/PROTECTED_SCIENTIFIC_INPUTS.json').read_text())['source_hashes']
    if not all(sha(ROOT/k)==v for k,v in protected.items()):raise RuntimeError('frozen production source changed')
    paths=set(protected);paths.update(str(q.relative_to(ROOT)) for q in (ROOT/'developsuit/p8_a5').glob('*.py'))
    hashes={k:sha(ROOT/k) for k in sorted(paths)}
    for name in paths:
        dest=out/'source_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dest)
    write(out/'SOURCE_HASHES.json',dict(executed_source_hashes=hashes,production_hashes=protected))
    write(out/'EXPERIMENT_CONFIGS.json',dict(configs=CONFIGS,steps=2000,dt=.001,states=list(STATES),
        no_Oracle=True,no_shadow_rollouts=True,no_combined_candidates=True,
        D1_frame='shared nominal payload COM; exact SE3 log jets, 100Hz C2 prediction, current local state between packets',
        E1_frame='actual filtered reaching EEF contribution transported to shared nominal payload COM; co-moving cached body components',
        safety='original 80Nm/actuator/RBF/finite/weld/solver guards; no research extra-torque or task-error termination',
        B1_ke='fixed absolute ke; only linear k0 changes',
        initial_history='H0 d10 state from archived 18/28s intervention snapshots; not a from-zero run'))
    bases={s:load_fixture(A3/'causal'/s/'H0_ON/INITIAL.pkl.gz') for s in STATES}
    write(out/'MATCHED_STATES.json',{s:dict(source=str(A3/'causal'/s/'H0_ON/INITIAL.pkl.gz'),
        source_sha256=sha(A3/'causal'/s/'H0_ON/INITIAL.pkl.gz'),time=float(rt.data.time),
        full_state_fingerprint=a3.state_fingerprint(rt),offset=rt.offset,
        observer_sample_times=[q.timestamp for q in rt.measurement_adapter.last_packets]) for s,(rt,_) in bases.items()})
    summaries={}
    for name in CONFIGS:
        for state,(base,context) in bases.items():
            summaries[f'{state}/{name}']=run_branch(base,context,state,name,out,hashes)
            write(out/'RUN_SUMMARIES.json',summaries)
    write(out/'PRODUCTION_FREEZE_END.json',dict(unchanged=all(sha(ROOT/k)==v for k,v in protected.items())))
    from .analyze import analyze
    analyze(out)


if __name__=='__main__':main()
