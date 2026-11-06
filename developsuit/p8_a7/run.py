"""G1 default-entry smoke, from-zero V0 baseline, and ten matched port runs."""
import argparse
import copy
import gzip
import json
import pickle
import random
import shutil
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import mujoco
import numpy as np
from developsuit.p4_s3b.common import f,demo,write,safe
from developsuit.p4_s3b.runtime_tools import create_runtime
from developsuit.p4_s3b.observer import GraspRotationMeasurementAdapter
from developsuit.p4_s3b.recording import cached_physics,ArrayRecorder
from developsuit.p8_a3 import run as a3
from developsuit.p8_a5.run import load_snapshot,snapshot,capture_row,failure_frame,sha
from .control import AblationAdapter,CONFIGS

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/p8_a7_g1_production_fix_ref1_mechanism_ablation_v1'
A6=ROOT/'results/p8_a6_object_eef_reference_interface_reconstruction_v1'
STATES={'circle_18s':18,'disturbance_28s':28}


def source_record(out):
    old=json.loads((A6/'SOURCE_AND_PARAMETER_RECORD.json').read_text())['production_hashes']
    changed=[p for p,h in old.items() if sha(ROOT/p)!=h]
    assert changed==['developsuit/controllers/rbf_v3.py'],changed
    paths=set(old)
    paths.update(str(p.relative_to(ROOT)) for p in (ROOT/'developsuit/p8_a7').glob('*.py'))
    paths.update(('developsuit/p8_a6/reference.py','developsuit/p8_a5/kinematics.py','developsuit/p8_a5/control.py'))
    hashes={p:sha(ROOT/p) for p in sorted(paths)}
    for p in hashes:
        dest=out/'source_snapshot'/p;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/p,dest)
    write(out/'SOURCE_RECORD.json',dict(hashes=hashes,prior_production_hashes=old,production_changed=changed,
        python_environment='mujoco_warp_rl',mujoco_version=mujoco.__version__,numpy_version=np.__version__,
        mapping_default='G1; no runtime switch or mapping patch',formal_B0_displacement='unchanged d0'))


def migration_check(out):
    from developsuit.controllers.rbf_v3 import rigid_grasp_acceleration
    from developsuit.controllers.fixed_shape_numerics import _grasp_acceleration
    from developsuit.p8_a6.mapping import corrected_grasp_acceleration
    with np.load(A6/'full36/RAW.npz') as source:
        fields={k:source[k] for k in ('exec_object_pose_est','exec_payload_COM_est','exec_a_o_self','exec_V_o','exec_nominal_a_eef_self')}
    rt,context,_=load_snapshot(A6/'full36/INITIAL_ACTIVE.pkl.gz');grasps=np.asarray(rt.calibration['grasps'])
    errors=np.zeros(3);n=len(fields['exec_a_o_self'])
    # All archived control states, no controller updates or physical rollout.
    for tick in range(n):
        for arm in range(2):
            est=SimpleNamespace(object_pose_est=fields['exec_object_pose_est'][tick,arm],
                payload_COM_est=fields['exec_payload_COM_est'][tick,arm],grasp_transforms=grasps)
            args=(est,fields['exec_a_o_self'][tick,arm],fields['exec_V_o'][tick,arm],arm)
            a,b,c=rigid_grasp_acceleration(*args),_grasp_acceleration(*args),corrected_grasp_acceleration(*args)
            errors=np.maximum(errors,[np.max(abs(a-c)),np.max(abs(b-c)),np.max(abs(a-fields['exec_nominal_a_eef_self'][tick,arm]))])
    result=dict(passed=bool(np.max(errors)==0),archived_control_states=n,arm_evaluations=2*n,
        ordinary_vs_A6_peak=float(errors[0]),optimized_vs_A6_peak=float(errors[1]),production_vs_archived_actual_peak=float(errors[2]),
        new_mapping_monkeypatch=False,physical_steps=0,mujoco_current_version=mujoco.__version__,
        archive_version_evidence='Native MjData pickle deserializes successfully in3.11.0; A6 did not separately stamp __version__. Matched compiled model/native states and scientific numerical equivalence are verified, not an invented old version stamp.',
        reused_REF1_full36=str(A6/'full36'))
    write(out/'G1_MIGRATION_EQUIVALENCE.json',result)
    if not result['passed']:raise RuntimeError('G1 migration differs from archived A6 actual command')
    return result


def save_clean(rt,context,path,name,adapter,active=False):
    if active:adapter.suspend()
    try:snapshot(rt,context,path,name,adapter)
    finally:
        if active:adapter.resume()


def segment(rt,context,name,folder,steps,*,checkpoints=()):
    folder.mkdir(parents=True,exist_ok=False);adapter=AblationAdapter(rt,name)
    untreated=a3.state_fingerprint(rt);save_clean(rt,context,folder/'INITIAL.pkl.gz',name,adapter)
    write(folder/'PARAMETERS.json',dict(config=name,spec=CONFIGS[name],production_G1_default=True,
        parameters=[a3.parameter_values(n.parameters) for n in rt.hf_nodes],execution_hz=rt._natural_hz,
        reaching_hz=rt.controller.v3.reach_cutoff_hz,kappa=[n.reference.kappa for n in rt.locals],R1=False,C2=False,
        history='PORT_INTERVENTION' if steps==2000 else 'NATIVE_HISTORY' if steps==27500 else 'DEFAULT_ENTRY_SMOKE'))
    rows=ArrayRecorder(steps);failure=None;count=0;started=time.perf_counter()
    rt._p8a5_previous_actual=rt.previous.copy();advance=mujoco.mj_step
    def step(model,data,*args,**kwargs):
        nonlocal count
        assert model is rt.model and data is rt.data and not args and kwargs.get('nstep',1)==1
        result=advance(model,data,*args,**kwargs);count+=1;return result
    with adapter,patch.object(mujoco,'mj_step',step):
        for i in range(steps):
            adapter.reset();now=float(rt.data.time);previous_count=count
            qpos,qvel=rt.data.qpos.copy(),rt.data.qvel.copy();ctrl=rt.data.ctrl.copy()
            packets=rt.measurement_adapter.last_packets;before=cached_physics(rt)
            try:
                native=rt.step();row=capture_row(native,before,rt,adapter,qpos,qvel,packets,now);rows.append(row)
                if count!=previous_count+1 or abs(float(rt.data.time)-now-.001)>1e-8:raise RuntimeError('one-step cadence failed')
                if not row['post_state_finite'] or not row['weld_active'].all() or row['warning_count']:raise RuntimeError('post-step physical safety failed')
                if not np.array_equal(row['tau_requested'],row['tau_actual']):raise RuntimeError('request/applied torque differs')
                index=f.TAKEOVER_INDEX+rt.offset
                if index in checkpoints:
                    target=folder/'checkpoints'/f'{index//1000}s.pkl.gz';target.parent.mkdir(exist_ok=True)
                    save_clean(rt,context,target,name,adapter,True)
                if i%500==499:
                    print(f'{folder.name}/{name}: {i+1}/{steps}, time={rt.data.time:.3f}',flush=True)
                    write(folder/'PROGRESS.json',dict(steps=count,time=float(rt.data.time)))
            except Exception as exc:
                cap=failure_frame(exc);cap.pop('_native_row',None)
                failure=dict(step=i,time_s=float(rt.data.time),error=repr(exc),physical_step_taken=count>previous_count,
                    ctrl_unchanged=bool(np.array_equal(ctrl,rt.data.ctrl)),**cap)
                write(folder/'FAILURE.json',failure);break
    rows.save(folder/'RAW.npz');save_clean(rt,context,folder/'TERMINAL.pkl.gz',name,adapter)
    for label,records in (('COORDINATION',adapter.network),('COMMUNICATION',adapter.motion_messages)):
        if records:np.savez_compressed(folder/f'{label}.npz',**{k:np.asarray([r[k] for r in records]) for k in records[0]})
    summary=dict(config=name,requested_steps=steps,physical_steps=count,rows=rows.used,completed=count==steps and failure is None,
        terminal_time_s=float(rt.data.time),failure=failure,safety=rt.safety,wall_s=time.perf_counter()-started,initial_fingerprint=untreated,
        new_G1_mapping_patch=False)
    write(folder/'SUMMARY.json',summary);print(summary,flush=True);return summary


def smoke(out):
    from developsuit.controllers import local_fullband_admittance_fast as fast
    loaded,context,_=load_snapshot(A6/'full36/INITIAL_ACTIVE.pkl.gz')
    parameters,calibration,rbf,well=demo._configure();results={}
    for numeric_mode,label in ((False,'ordinary'),(True,'optimized_default')):
        setup=f._setup(demo.XML_PATH);mujoco.mj_copyData(setup['data'],setup['model'],loaded.data)
        with patch.object(fast,'NUMERIC_CORE_ENABLED',numeric_mode):
            rt=create_runtime(setup,loaded.schedule,calibration,rbf,loaded.previous,parameters,well)
            rt.measurement_adapter.last_packets=copy.deepcopy(loaded.measurement_adapter.last_packets)
            rt.measurement_adapter._causal=copy.deepcopy(loaded.measurement_adapter._causal)
            new_context=dict(context,params=parameters)
            results[label]=segment(rt,new_context,'V0',out/'smoke'/label,100)
    write(out/'DEFAULT_ENTRY_SMOKE.json',results)
    assert all(r['completed'] for r in results.values())


def full36(out=OUT,name='V0',label='G1_ONLY_FULL36'):
    folder=out/'full36'/label;folder.mkdir(parents=True,exist_ok=False)
    np.random.seed(demo.RANDOM_SEED);random.seed(demo.RANDOM_SEED)
    _,calibration,rbf,well=demo._configure()
    source,_,_=load_snapshot(A6/'full36/INITIAL_ACTIVE.pkl.gz');parameters=copy.deepcopy(source.hf_nodes[0].parameters);del source
    count=0;ledger=[];native={};original_init=f._StandalonePregraspEnv.__init__;original_step=mujoco.mj_step
    def initialize(env,*args,**kwargs):
        original_init(env,*args,**kwargs);native['model']=env.model;native['data']=env.data
        with gzip.open(folder/'INITIAL_ZERO_NATIVE.pkl.gz','wb',compresslevel=3) as stream:
            pickle.dump(dict(data=env.data,action=env.action,xml=str(demo.XML_PATH),seed=demo.RANDOM_SEED),stream,protocol=5)
    def advance(model,data,*args,**kwargs):
        nonlocal count
        assert model is native['model'] and data is native['data'] and not args and kwargs.get('nstep',1)==1
        start=float(data.time);result=original_step(model,data,*args,**kwargs);count+=1;ledger.append((count,start,float(data.time)));return result
    env=None;failure=None;result=None
    try:
        with patch.object(f._StandalonePregraspEnv,'__init__',initialize),patch.object(mujoco,'mj_step',advance):
            pre,initial,audit,env=f._run_precontroller_from_zero(demo.XML_PATH,enable_viewer=False,mismatch=None,measurement_adapter_type=GraspRotationMeasurementAdapter)
            np.savez_compressed(folder/'PREGRASP.npz',**pre);write(folder/'PREGRASP_AUDIT.json',audit)
            schedule,burst=demo._build_schedule(initial['anchor_pose']);np.savez_compressed(folder/'TASK_SCHEDULE.npz',**schedule)
            if burst is not None:np.savez_compressed(folder/'PHYSICAL_BURST.npz',**burst)
            context=dict(pre=pre,initial=initial,audit=audit,params=parameters,calibration=calibration,rbf=rbf,well=well)
            rt=create_runtime(f._setup(demo.XML_PATH,existing_env=env),schedule,calibration,rbf,initial['previous_tau'],parameters,well)
            result=segment(rt,context,name,folder/'active',27500,checkpoints=(18000,28000) if name=='V0' else ())
    except Exception as exc:failure=dict(error=repr(exc),physical_steps=count,phase='pregrasp_or_setup')
    finally:
        if env is not None:env.close()
        np.savez_compressed(folder/'STEP_LEDGER.npz',physical_step=np.array([r[0] for r in ledger]),start_time_s=np.array([r[1] for r in ledger]),end_time_s=np.array([r[2] for r in ledger]))
        summary=dict(config=name,completed=bool(result and result['completed'] and count==36000 and failure is None),
            physical_steps=count,pregrasp_steps=min(count,8500),active=result,failure=failure or (result and result['failure']),
            history='NATIVE_HISTORY',same_native_MjData_from_zero=True,no_retry=True)
        write(folder/'SUMMARY.json',summary);print('FULL36',label,summary,flush=True)
    return summary


def matched(out=OUT):
    initial={};summaries={}
    for state,seconds in STATES.items():
        path=out/'full36/G1_ONLY_FULL36/active/checkpoints'/f'{seconds}s.pkl.gz'
        rt,context,_=load_snapshot(path);initial[state]=(rt,context)
    write(out/'MATCHED_STATES.json',{state:dict(source=str(out/'full36/G1_ONLY_FULL36/active/checkpoints'/f'{seconds}s.pkl.gz'),
        fingerprint=a3.state_fingerprint(initial[state][0]),time=float(initial[state][0].data.time),history='G1-only NATIVE_HISTORY') for state,seconds in STATES.items()})
    for name in CONFIGS:
        for state,(base,context) in initial.items():
            rt=a3.clone(base,context)
            summaries[state+'/'+name]=segment(rt,context,name,out/'branches'/state/name,2000)
            write(out/'RUN_SUMMARIES.json',summaries)
    return summaries


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('baseline','matched','native-zero','analyze'))
    p.add_argument('--out',type=Path,default=OUT);args=p.parse_args();out=args.out.resolve()
    demo._configure()
    if args.phase=='baseline':
        from .tests import run_tests
        r=run_tests();write(out/'CODE_TESTS.json',r)
        if not r['passed']:raise RuntimeError(r)
        source_record(out);write(out/'EXPERIMENT_CONFIGS.json',dict(configs=CONFIGS,dt=.001,communication_hz=100,local_hz=1000,
            reaching_hz=3.,execution_hz=2.5,kappa=2.,d='d10 experiment only; production d0 unchanged',no_tuning=True,
            safety='original80Nm/actuator/RBF/finite/weld/solver; no research small torque or task performance stop'))
        migration_check(out);smoke(out);full36(out)
    elif args.phase=='matched':matched(out)
    elif args.phase=='native-zero':full36(out,'V2','ZERO_REFERENCE_NATIVE_FULL36')
    else:
        from .analyze import analyze
        analyze(out)

if __name__=='__main__':main()
