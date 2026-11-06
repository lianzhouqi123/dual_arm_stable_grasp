"""One frozen candidate, one continuous physical run from native zero to 36s."""
import copy
import gzip
import pickle
import random
import shutil
import time
from unittest.mock import patch
import mujoco
import numpy as np
from developsuit.p4_s3b.common import f,demo,write
from developsuit.p4_s3b.runtime_tools import create_runtime
from developsuit.p4_s3b.observer import GraspRotationMeasurementAdapter
from developsuit.p4_s3b.recording import ArrayRecorder,cached_physics
from developsuit.p8_a5.run import load_snapshot,snapshot,capture_row,failure_frame,sha
from .run import ROOT,OUT,A5,CONFIGS
from .control import ReferenceAdapter


def run(out=OUT):
    folder=out/'full36';folder.mkdir(parents=True,exist_ok=False)
    write(folder/'FROZEN_SELECTION.json',dict(candidate='G1+REF1',
        reason='Confirmed COM fix retained for physical consistency. Non-equivalent REF1 produces consistent JI decrease in both matched windows; Circle gain4.72% with rate decrease20.94%; Disturbance gain1.14% with rate increase30.98% (4.758->6.232Nm/s), all samples within3mm/2deg. This justifies a single long-run test, not promotion.',
        spec=CONFIGS['G1+REF1'],from_zero=True,no_snapshot_splicing=True,no_parameter_rescue=True,no_retry=True))
    files={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'developsuit/p8_a6').glob('*.py')}
    for name in files:
        dest=folder/'source_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dest)
    write(folder/'SOURCE_HASHES.json',files)
    np.random.seed(demo.RANDOM_SEED);random.seed(demo.RANDOM_SEED)
    _,calibration,rbf,well=demo._configure()
    archived,_,_=load_snapshot(A5/'branches/circle_18s/H0/INITIAL.pkl.gz')
    parameters=copy.deepcopy(archived.hf_nodes[0].parameters)
    # Only immutable preregistered H0 parameters are read. No archived dynamic
    # controller, observer, physical or communication state enters this run.
    del archived
    physical_steps=0;ledger=[];started=time.perf_counter();original_step=mujoco.mj_step
    zero_setup={};original_init=f._StandalonePregraspEnv.__init__
    def initialize(env,*args,**kwargs):
        original_init(env,*args,**kwargs)
        with gzip.open(folder/'INITIAL_ZERO_NATIVE.pkl.gz','wb',compresslevel=3) as stream:
            pickle.dump(dict(data=env.data,action=env.action,xml=str(demo.XML_PATH),seed=demo.RANDOM_SEED),stream,protocol=5)
        zero_setup['data']=env.data;zero_setup['model']=env.model
    def advance(model,data,*args,**kwargs):
        nonlocal physical_steps
        assert data is zero_setup['data'] and model is zero_setup['model'] and not args and kwargs.get('nstep',1)==1
        before=float(data.time);result=original_step(model,data,*args,**kwargs);physical_steps+=1
        ledger.append((physical_steps,before,float(data.time)))
        return result
    failure=None;env=None;rt=None;adapter=None;recorder=ArrayRecorder(27500)
    try:
        with patch.object(f._StandalonePregraspEnv,'__init__',initialize),patch.object(mujoco,'mj_step',advance):
            pre,initial,audit,env=f._run_precontroller_from_zero(demo.XML_PATH,enable_viewer=False,mismatch=None,
                                                               measurement_adapter_type=GraspRotationMeasurementAdapter)
            np.savez_compressed(folder/'PREGRASP.npz',**pre)
            write(folder/'PREGRASP_AUDIT.json',audit)
            schedule,burst=demo._build_schedule(initial['anchor_pose'])
            np.savez_compressed(folder/'TASK_SCHEDULE.npz',**schedule)
            if burst is not None:np.savez_compressed(folder/'PHYSICAL_BURST.npz',**burst)
            context=dict(pre=pre,initial=initial,audit=audit,params=parameters,calibration=calibration,rbf=rbf,well=well)
            rt=create_runtime(f._setup(demo.XML_PATH,existing_env=env),schedule,calibration,rbf,initial['previous_tau'],parameters,well)
            adapter=ReferenceAdapter(rt,'G1+REF1')
            snapshot(rt,context,folder/'INITIAL_ACTIVE.pkl.gz','G1+REF1',adapter)
            rt._p8a5_previous_actual=rt.previous.copy()
            with adapter:
                for i in range(27500):
                    adapter.reset();now=float(rt.data.time);count=physical_steps
                    qpos,qvel=rt.data.qpos.copy(),rt.data.qvel.copy();ctrl=rt.data.ctrl.copy()
                    packets=rt.measurement_adapter.last_packets;before=cached_physics(rt)
                    try:
                        native=rt.step();row=capture_row(native,before,rt,adapter,qpos,qvel,packets,now);recorder.append(row)
                        if physical_steps!=count+1 or abs(float(rt.data.time)-now-.001)>1e-8:raise RuntimeError('one-step cadence failed')
                        if not row['post_state_finite'] or not row['weld_active'].all() or row['warning_count']:raise RuntimeError('post-step physical safety failed')
                        if not np.array_equal(row['tau_requested'],row['tau_actual']):raise RuntimeError('request/applied differs')
                        if i%500==499:
                            print(f'full36/G1+REF1: time={float(rt.data.time):.3f}s, physical_steps={physical_steps}',flush=True)
                            write(folder/'PROGRESS.json',dict(time=float(rt.data.time),physical_steps=physical_steps,active_rows=recorder.used))
                    except Exception as exc:
                        cap=failure_frame(exc);cap.pop('_native_row',None)
                        failure=dict(active_step=i,time_s=float(rt.data.time),error=repr(exc),physical_step_taken=physical_steps>count,
                            ctrl_unchanged_since_tick_start=bool(np.array_equal(rt.data.ctrl,ctrl)),**cap)
                        break
    except Exception as exc:
        failure=dict(error=repr(exc),phase='pregrasp_or_setup',physical_steps=physical_steps)
    finally:
        recorder.save(folder/'RAW.npz')
        np.savez_compressed(folder/'STEP_LEDGER.npz',physical_step=np.asarray([r[0] for r in ledger]),
                            start_time_s=np.asarray([r[1] for r in ledger]),end_time_s=np.asarray([r[2] for r in ledger]))
        if rt is not None:
            snapshot(rt,context,folder/'TERMINAL.pkl.gz','G1+REF1',adapter)
            for label,records in (('COORDINATION',adapter.network),('COMMUNICATION',adapter.motion_messages)):
                if records:np.savez_compressed(folder/f'{label}.npz',**{k:np.asarray([r[k] for r in records]) for k in records[0]})
        if failure:write(folder/'FAILURE.json',failure)
        summary=dict(candidate='G1+REF1',completed=failure is None and physical_steps==36000,physical_steps=physical_steps,
            pregrasp_steps=min(8500,physical_steps),active_rows=recorder.used,terminal_time_s=float(rt.data.time) if rt else None,
            failure=failure,safety=rt.safety if rt else None,wall_s=time.perf_counter()-started,no_retry=True,no_tuning=True,
            original_native_instance_continuous=True,archived_state_used=False)
        write(folder/'SUMMARY.json',summary);print(summary,flush=True)
        if env is not None:env.close()
    return summary

if __name__=='__main__':run()
