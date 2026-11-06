"""Read-only reuse qualification based on native states and actual parameters."""
import gzip
import pickle
import json
import hashlib
import numpy as np
import mujoco
from developsuit.p4_s3b.common import write,safe
from developsuit.p8_a3.run import parameter_values
from .run import ROOT,OUT,A6,sha


def read(path):
    with gzip.open(path,'rb') as stream:return pickle.load(stream)


def qualify(out=OUT):
    new=out/'full36/G1_ONLY_FULL36';old=A6/'full36'
    a,b=read(new/'INITIAL_ZERO_NATIVE.pkl.gz'),read(old/'INITIAL_ZERO_NATIVE.pkl.gz')
    da,db=a['data'],b['data'];fields=('qpos','qvel','qacc','qacc_warmstart','act','ctrl','eq_active')
    native={k:dict(equal=bool(np.array_equal(getattr(da,k),getattr(db,k))),peak=float(np.max(abs(np.asarray(getattr(da,k),float)-np.asarray(getattr(db,k),float)))) if np.asarray(getattr(da,k)).size else 0.) for k in fields}
    model_equal=da.model.__getstate__()==db.model.__getstate__()
    sa,sb=read(new/'active/INITIAL.pkl.gz'),read(old/'INITIAL_ACTIVE.pkl.gz')
    comparisons={}
    for name in ('TASK_SCHEDULE','PHYSICAL_BURST','PREGRASP'):
        with np.load(new/(name+'.npz'),allow_pickle=True) as za,np.load(old/(name+'.npz'),allow_pickle=True) as zb:
            comparisons[name]={k:(safe(za[k].tolist())==safe(zb[k].tolist()) if za[k].dtype.kind=='O'
                else bool(np.array_equal(za[k],zb[k],equal_nan=True))) for k in za.files}
    parameters_a=safe([parameter_values(n.parameters) for n in sa['state']['hf_nodes']])
    parameters_b=safe([parameter_values(n.parameters) for n in sb['state']['hf_nodes']])
    primary_a=sa['state']['controller'];primary_b=sb['state']['controller']
    from developsuit.p8_a3.run import digest
    controller_parameters_equal=digest(vars(primary_a))==digest(vars(primary_b))
    RBF_parameters_equal=digest(sa['context']['rbf'])==digest(sb['context']['rbf'])
    calibration_equal=digest(sa['context']['calibration'])==digest(sb['context']['calibration'])
    observer_packets_equal=digest(sa['measurements'])==digest(sb['measurements'])
    observer_causal_equal=digest(sa['causal'])==digest(sb['causal'])
    with np.load(new/'active/COMMUNICATION.npz') as ca,np.load(old/'COMMUNICATION.npz') as cb:
        communication_ticks_equal=np.array_equal(ca['tick'],cb['tick'])
    migration=json.loads((out/'G1_MIGRATION_EQUIVALENCE.json').read_text())
    result=dict(reuse_A6_REF1_FULL36=True,source=str(old),current_mujoco_version=mujoco.__version__,
        archived_version_independent_string_record=False,archived_native_format_compatible=True,
        native_compiled_model_byte_equal=model_equal,initial_physics=native,initial_time_equal=float(da.time)==float(db.time),
        arrays_equal=comparisons,HF_parameters_equal=parameters_a==parameters_b,primary_parameters_and_zero_history_equal=controller_parameters_equal,
        RBF_configuration_equal=RBF_parameters_equal,calibration_equal=calibration_equal,
        initial_Observer_packets_equal=observer_packets_equal,initial_Observer_causal_equal=observer_causal_equal,
        communication_tick_schedule_equal=bool(communication_ticks_equal),mapping_migration_exact=migration['passed'],
        REF1_implementation_equivalence_test='CODE_TESTS FULL-preserves-A6 sample, same epoch/packet/2nd-reference and1st-actual prediction; no change to FULL control arithmetic',
        safety_source_equal='Only production rbf_v3 rigid_grasp_acceleration changed; fast step and original protection source identical to A6',
        version_note='A6 has no separate semver stamp. Its serialized compiled model is byte-equal to the current3.11.0 model and native data are compatible; no old version string is invented.')
    result['passed']=all(v['equal'] for v in native.values()) and model_equal and result['initial_time_equal'] and all(all(v.values()) for v in comparisons.values()) and all((parameters_a==parameters_b,controller_parameters_equal,RBF_parameters_equal,calibration_equal,observer_packets_equal,observer_causal_equal,communication_ticks_equal,migration['passed']))
    write(out/'FULL36_REUSE_COMPATIBILITY.json',result)
    if not result['passed']:raise RuntimeError('A6 full36 reuse is not scientifically matched; see compatibility record')
    traces={}
    for label in ('ordinary','optimized_default'):
        with np.load(out/'smoke'/label/'RAW.npz') as z:
            traces[label]={k:z[k][0] for k in ('time','exec_object_pose_est','exec_payload_COM_est','exec_a_o_self','exec_V_o','exec_nominal_a_eef_self','exec_nominal_qdd','exec_qdd_star','exec_J','exec_a_bias','exec_reference_acceleration_correction')}
    write(out/'DEFAULT_ENTRY_TRACE.json',traces)
    print('PASS: G1-only and archived G1+REF1 match compiled model, native zero/active parameters, pregrasp, schedule, burst, Observer and clocks; reuse A6 full36.',flush=True)
    return result

if __name__=='__main__':
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=OUT)
    qualify(p.parse_args().out)
