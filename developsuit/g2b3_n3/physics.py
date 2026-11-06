"""Unchanged controller compute/apply arithmetic, with G2-B3 gate routing.

All oracle and contact data are diagnostics after the solve. They never enter
compute() or the measurement packet used by the formal controller.
"""
import copy
import gzip
import inspect
import pickle
import time
from unittest.mock import patch

from developsuit.g2b2_n3.runtime import Runtime as FrozenRuntime
from developsuit.g2b2_n3.physical import (capture as original_capture, body_pose,
    small_motion, task_schedule, FIELDS)
from developsuit.g2b_n3.structures import calibration_n3
from developsuit.g2a_n3.measurement import NArmWrenchEstimator
from developsuit.g2a_n3.oracles import weld_oracle
from developsuit.p4_s3b.recording import ArrayRecorder
from developsuit.utils.eef_contact_wrench_observer import distal_subtree_dynamics_wrench_from_measurement
from .common import *
from .model import contact_scope, CATEGORIES


def adapted_apply():
    import ast
    import textwrap
    from developsuit.g2b2_n3 import runtime as frozen
    source=textwrap.dedent(inspect.getsource(FrozenRuntime.apply))
    tree=ast.parse(source);body=tree.body[0].body
    assert isinstance(body[0],ast.Assign) and body[0].targets[0].id=='gate'
    assert isinstance(body[1],ast.If) and 'prephysical gates' in ast.unparse(body[1])
    tree.body[0].body=ast.parse('self.authorize()').body+body[2:]
    ast.fix_missing_locations(tree)
    namespace=dict(frozen.Runtime.apply.__globals__)
    exec(compile(tree,__file__+':apply','exec'),namespace)
    return namespace['apply'],dict(original=source,effective=ast.unparse(tree),
        change='only original archive gate lookup replaced with G2B3 phase authorization; full torque, gripper PD, mount force, forward, step and acquisition arithmetic unchanged')


class Runtime(FrozenRuntime):
    apply,apply_source=adapted_apply()
    phase='qualification'

    def authorize(self):
        if self.phase=='qualification':
            require(1,2)
        elif self.phase=='static':require(1,2,3,4,5)
        elif self.phase=='short':require(1,2,3,4,5,6)
        elif self.phase=='task':require(1,2,3,4,5,6,7,8)
        else:raise RuntimeError('undeclared physical phase')


def fresh(phase='qualification',secondary=True):
    m,d=make_state()
    rt=Runtime(m,d,XML,calibration_n3(m),transition_enabled=True,secondary_enabled=secondary)
    rt.phase=phase;rt.acquisition.collect(m,d)
    return rt


def snapshot(rt,path,metadata=None):
    with gzip.open(path,'wb',compresslevel=1) as stream:
        pickle.dump(dict(data=rt.data,calibration=rt.calibration,
            state={k:getattr(rt,k) for k in FIELDS},acquisition=rt.acquisition,
            observer_count=rt.observer.estimate_count,metadata=metadata,
            secondary=rt.secondary_enabled),stream,protocol=5)


def restore(path,phase,secondary=True):
    with gzip.open(path,'rb') as stream:saved=pickle.load(stream)
    m=saved['data'].model;d=mujoco.MjData(m);mujoco.mj_copyData(d,m,saved['data'])
    rt=Runtime(m,d,XML,saved['calibration'],secondary_enabled=secondary,transition_enabled=True,
        tick=saved['state']['tick'],previous=saved['state']['previous'])
    for key,value in saved['state'].items():setattr(rt,key,copy.deepcopy(value))
    rt.acquisition=copy.deepcopy(saved['acquisition']);rt.observer.estimate_count=saved['observer_count']
    rt.phase=phase
    return rt


class NativeRecorder:
    """Lossless XOR compression of full MuJoCo serialized model/data state.

    The common compiled model comprises most bytes. XOR against a fixed native
    baseline compresses repeated model bytes without dropping any native field.
    Each record also saves the complete original controller history/packets.
    """
    def __init__(self,folder,rt):
        self.base=rt.data.__getstate__()
        with gzip.open(folder/'NATIVE_BASE.bin.gz','wb',compresslevel=1) as stream:stream.write(self.base)
        self.stream=gzip.open(folder/'NATIVE_TICKS.pkl.gz','wb',compresslevel=1)
        self.count=0

    def append(self,rt,diagnostic):
        blob=rt.data.__getstate__()
        xor=len(blob)==len(self.base)
        data=np.bitwise_xor(np.frombuffer(blob,np.uint8),np.frombuffer(self.base,np.uint8)).tobytes() if xor else blob
        pickle.dump(dict(index=self.count,encoding='xor' if xor else 'raw',native=data,
            state={k:getattr(rt,k) for k in FIELDS},acquisition=rt.acquisition,
            observer_count=rt.observer.estimate_count,diagnostic=diagnostic),self.stream,protocol=5)
        self.count+=1

    def close(self):self.stream.close()


def capture(rt,row,q,v,observer):
    result=original_capture(rt,row,q,v,observer)
    scope=contact_scope(rt.model,rt.data)
    truth=weld_oracle(rt.model,rt.data,rt.entries)
    parts=__import__('developsuit.g2b_n3.primary',fromlist=['decompose_contacts']).decompose_contacts(truth['at_eef'],result['G'])
    eef_twists=[];eef_accelerations=[]
    for r in rt.entries:
        jp,jr=np.zeros((3,rt.model.nv)),np.zeros((3,rt.model.nv))
        mujoco.mj_jacSite(rt.model,rt.data,jp,jr,r['eef'])
        eef_twists.append(np.vstack((jp,jr))@v)
        acc=np.zeros(6)
        mujoco.mj_objectAcceleration(rt.model,rt.data,mujoco.mjtObj.mjOBJ_SITE,r['eef'],acc,0)
        eef_accelerations.append(np.r_[acc[3:],acc[:3]])
    result.update(native_qacc=rt.data.qacc.copy(),native_qacc_warmstart=rt.data.qacc_warmstart.copy(),
        native_sensordata=rt.data.sensordata.copy(),native_qfrc_constraint=rt.data.qfrc_constraint.copy(),
        native_ctrl=rt.data.ctrl.copy(),native_qfrc_applied=rt.data.qfrc_applied.copy(),
        native_xfrc_applied=rt.data.xfrc_applied.copy(),
        constraint_rows=truth['rows'],constraint_J=truth['J'],constraint_multipliers=truth['multipliers'],
        weld_virtual_basis=truth['virtual_basis'],weld_generalized_reaction=truth['generalized_reaction'],
        weld_native_J_error=truth['map_J_error'],
        native_quaternion=np.array([p.native_relative_quaternion for p in rt.acquisition.last_packets]),
        distal_compensation=np.array([distal_subtree_dynamics_wrench_from_measurement(observer.local_models[p.arm],p) for p in rt.acquisition.last_packets]),
        Physical_Common_truth=parts['Common'],Physical_Internal_truth18=parts['Internal'],
        Physical_Common_truth_error=parts['Common']-result['Common_desired_primary_canonical'],
        contact_category_count=scope['counts'],contact_category_force=scope['force_norm_sum'],
        contact_scope_pass=scope['passed'],native_ncon=rt.data.ncon,native_nefc=rt.data.nefc,
        EEF_twist=np.asarray(eef_twists),EEF_native_spatial_acceleration=np.asarray(eef_accelerations),
        weld_site_gap=np.array([rt.data.site_xpos[r['payload_site']]-rt.data.site_xpos[r['robot_site']] for r in rt.entries]))
    return result,scope


def segment(rt,label,desired,*,task_start=8.5,mount=None,native_ticks=0):
    folder=OUT/label;folder.mkdir(exist_ok=False)
    snapshot(rt,folder/'INITIAL.pkl.gz',dict(label=label))
    native=NativeRecorder(folder,rt) if native_ticks else None
    arrays=ArrayRecorder(len(desired));contacts=[];failure=None;steps=0;near=0;ledger=[]
    observer=NArmWrenchEstimator(rt.model,rt.entries);limits=read('PREREGISTERED_GATES.json')
    started=time.perf_counter();proposal=None
    source=mujoco.mj_step
    def advance(m,d,*args,**kwargs):
        nonlocal steps
        assert m is rt.model and d is rt.data and not args and not kwargs
        before=float(d.time);source(m,d);steps+=1;ledger.append((before,float(d.time)))
    with patch.object(mujoco,'mj_step',advance):
        for k,(pose,twist,acceleration) in enumerate(desired):
            wall=time.perf_counter();before=steps;q,v=rt.data.qpos.copy(),rt.data.qvel.copy()
            try:
                proposal=rt.compute(pose,twist,acceleration,task_time=task_start+k*DT)
                proposal.update(desired_payload_pose=np.asarray(pose).copy(),desired_payload_twist=np.asarray(twist).copy(),desired_payload_acceleration=np.asarray(acceleration).copy())
                rt.apply(proposal,None if mount is None else mount[k])
                row,scope=capture(rt,proposal,q,v,observer);row['python_full_tick_s']=time.perf_counter()-wall
                arrays.append(row);contacts.append(dict(tick=int(proposal['tick']),time=float(row['time']),**scope))
                if native is not None and k<native_ticks:native.append(rt,dict(time=row['time'],formal=row['formal_contact_completed'],truth=row['ground_contact_crosscheck'],contacts=scope))
                if steps!=before+1 or abs(ledger[-1][1]-ledger[-1][0]-DT)>1e-9:raise RuntimeError('physical cadence failure')
                if not row['contact_scope_pass']:raise RuntimeError('CONTACT_SCOPE_UNDECLARED_CONTACT')
                if not row['post_finite'] or row['warning_count'] or not row['weld_active'].all():raise RuntimeError('finite/weld/solver failure')
                if not np.array_equal(row['applied_torque'],row['requested_torque']):raise RuntimeError('applied actuator index/torque mismatch')
                if row['support_contact_count'] or np.any(row['payload_qfrc_applied']) or np.any(row['payload_xfrc_applied']):raise RuntimeError('ideal payload support present')
                error=row['observer_weld_error']
                if np.max(abs(error[:,:3]))>limits['force_peak_N'] or np.max(np.linalg.norm(error[:,3:],axis=1))>limits['moment_peak_Nm']:
                    raise RuntimeError('OBSERVER_WELD_ONLY_ERROR')
                fi=row['Physical_Internal_truth18']
                if np.max(abs(fi[:,:3]))>limits['internal_force_component_N'] or np.max(abs(fi[:,3:]))>limits['internal_moment_component_Nm']:
                    raise RuntimeError('physical Internal hard diagnostic threshold')
                near=near+1 if np.max(abs(row['applied_torque']))>=limits['near_saturation_Nm'] else 0
                if near>=limits['near_saturation_ticks']:raise RuntimeError('persistent near saturation')
                if np.linalg.norm(row['object_error'][:3])>.003 or np.linalg.norm(row['object_error'][3:])>np.deg2rad(2):
                    raise RuntimeError('payload3mm/2deg tracking failure')
                if k%250==249:
                    print(label,k+1,'/',len(desired),'task',row['task_time'],flush=True)
                    write(folder/'PROGRESS.json',dict(rows=arrays.used,steps=steps,task_time=row['task_time']))
            except Exception as exc:
                failure=dict(index=k,time=float(rt.data.time),task_time=task_start+k*DT,error=repr(exc),physical_step_taken=steps>before)
                snapshot(rt,folder/'FIRST_FAILURE.pkl.gz',failure)
                if proposal is not None:
                    np.savez_compressed(folder/'FIRST_FAILURE_PROPOSAL.npz',**{key:value for key,value in proposal.items() if isinstance(value,(np.ndarray,int,float,bool))})
                write(folder/'FAILURE.json',failure)
                break
    if native:native.close()
    arrays.save(folder/'RAW.npz')
    np.savez_compressed(folder/'STEP_LEDGER.npz',times=np.asarray(ledger))
    # Variable-length contact lists are retained separately with complete force,
    # frame, point, geom/body ownership and constraint-address information.
    with gzip.open(folder/'CONTACT_PAIRS.pkl.gz','wb',compresslevel=1) as stream:pickle.dump(contacts,stream,protocol=5)
    snapshot(rt,folder/'TERMINAL.pkl.gz',dict(label=label,failure=failure))
    if rt.network:
        np.savez_compressed(folder/'COMMUNICATION.npz',**{key:np.array([v[key] for v in rt.network]) for key in rt.network[0]})
    summary=dict(label=label,completed=failure is None and steps==len(desired),physical_steps=steps,
        samples=arrays.used,requested_steps=len(desired),failure=failure,wall_s=time.perf_counter()-started,
        secondary_enabled=rt.secondary_enabled,phase=rt.phase,native_full_ticks=min(arrays.used,native_ticks),
        no_parameter_rescue=True)
    write(folder/'SUMMARY.json',summary);print(summary,flush=True)
    return summary
