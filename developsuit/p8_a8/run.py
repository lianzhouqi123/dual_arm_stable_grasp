"""Reuse the A7 real-physics runner with explicit joint configurations."""
import argparse
import copy
import json
import shutil
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
import numpy as np
import mujoco
from developsuit.p4_s3b.common import write,demo,f
from developsuit.p8_a7 import run as prior
from developsuit.p8_a7.control import AblationAdapter
from developsuit.p8_a5.run import load_snapshot,sha
from developsuit.p8_a3 import run as a3
from .control import JointParameters,JointAdapter,GainCore,JointReference

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/p8_a8_admittance_relative_joint_optimization_v1'
A7=ROOT/'results/p8_a7_g1_production_fix_ref1_mechanism_ablation_v1'
A6=ROOT/'results/p8_a6_object_eef_reference_interface_reconstruction_v1'
STATES={'circle_18s':18,'disturbance_28s':28}
ROUND1={'C0':(1.,1.,1.),'C1':(.7,.6,.6),'C2':(.7,.6,1.5),'C3':(.7,1.5,.6),'C4':(.7,1.5,1.5),
        'C5':(1.4,.6,.6),'C6':(1.4,.6,1.5),'C7':(1.4,1.5,.6),'C8':(1.4,1.5,1.5)}
HELDOUT=dict(name='sine_amplitude_125_percent',sinusoidal_mount_amplitude_multiplier=1.25,
    noise_burst='unchanged original seed/amplitude',object_reference='unchanged',used_for_tuning=False)


def bootstrap(out):
    from .tests import run_tests
    tests=run_tests()
    if not tests['passed']:raise RuntimeError(tests)
    out.mkdir(parents=True,exist_ok=False);write(out/'CODE_TESTS.json',tests)
    source=json.loads((A7/'SOURCE_RECORD.json').read_text())['hashes']
    source.update(json.loads((A7/'FINAL_ANALYSIS_SOURCE_HASHES.json').read_text()))
    assert all(sha(ROOT/p)==h for p,h in source.items()),'prior production/research source changed'
    source.update({str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'developsuit/p8_a8').glob('*.py')})
    for p in source:
        dest=out/'source_snapshot'/p;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/p,dest)
    write(out/'SOURCE_AND_PARAMETER_RECORD.json',dict(hashes=source,python_environment='mujoco_warp_rl',mujoco_version=mujoco.__version__,
        configs=ROUND1,heldout=HELDOUT,source_changes='A8 only; production G1 and A5/A6/A7 untouched',
        objective='L=0.5*(JI_C/center_C+JI_D/center_D)',selection='hard safety +3mm/2deg; minimize L; within5e-4 of minimum prefer both-scenes gain and stable Common tracking; torque-rate not used'))
    write(out/'EFFECTIVE_KERNELS.json',dict(force=GainCore.source_record,reference=JointReference.source_record))
    write(out/'PREREGISTRATION.json',dict(round1=ROUND1,round2_max_new_configs=6,only_one_refinement_round=True,
        heldout=HELDOUT,max_workers=3,no_extra_torque_or_rate_gate=True,uniform_six_axes=True))


def wrapped_segment(rt,context,theta,treatment,folder,steps,reference_state=None,checkpoints=(),method='REF1'):
    parameters=JointParameters(*theta);untreated=a3.state_fingerprint(rt)
    base_segment=ORIGINAL_SEGMENT;base_write=prior.write
    def factory(local_runtime,_name):
        return (AblationAdapter(local_runtime,'V0') if method=='G1_ONLY' else
                JointAdapter(local_runtime,parameters,reference_state,treatment))
    def tagged(path,value):
        if isinstance(value,dict):value=dict(value,treatment=treatment,joint_parameters=asdict(parameters),
            method=method,untreated_fingerprint=untreated,reference_history_fingerprint=a3.digest(reference_state),
            parameter_switch='before first current 1kHz node integration; x/v/a,last_input and prior REF epoch retained')
        return base_write(path,value)
    with patch.object(prior,'AblationAdapter',factory),patch.object(prior,'write',tagged):
        result=base_segment(rt,context,'V0' if method=='G1_ONLY' else 'V1',folder,steps,checkpoints=checkpoints)
    return dict(result,treatment=treatment,theta=list(theta),method=method,untreated_fingerprint=untreated,
                reference_history_fingerprint=a3.digest(reference_state))


def native(out,label,theta,*,heldout=False,method='REF1',replay=False):
    demo._configure();base_segment=prior.segment;original_schedule=demo._build_schedule
    def segment_proxy(rt,context,name,folder,steps,**kwargs):
        checkpoints=(18000,20000,28000,30000) if replay else ()
        return wrapped_segment(rt,context,theta,label,folder,steps,checkpoints=checkpoints,method=method)
    def schedule(anchor):
        result,burst=original_schedule(anchor)
        if heldout:
            base=f._build_task_schedule(anchor,demo.TRAJECTORY_TYPE)
            result['mount_reference']=(result['mount_reference']+.25*base['mount_reference'])
        return result,burst
    with patch.object(prior,'segment',segment_proxy),patch.object(demo,'_build_schedule',schedule):
        # full36 invokes the original saved segment through the proxy above.
        # Prevent recursive lookup inside wrapped_segment.
        global ORIGINAL_SEGMENT
        ORIGINAL_SEGMENT=base_segment
        result=prior.full36(out,'V0' if method=='G1_ONLY' else 'V1',label)
    write(out/'full36'/label/'JOINT_CONFIG.json',dict(theta=theta,method=method,heldout=HELDOUT if heldout else None,
        history='NATIVE_HISTORY',completed=result['completed']))
    return result


# The saved callable is also used by native's proxy while prior.segment is
# temporarily redirected. No production controller function is patched.
ORIGINAL_SEGMENT=prior.segment


def intervention(job):
    out_s,round_name,state,name,theta=job;out=Path(out_s);demo._configure()
    path=out/'full36/C0_REPLAY_FULL36/active/checkpoints'/f'{STATES[state]}s.pkl.gz'
    base,context,adapter_state=load_snapshot(path);rt=a3.clone(base,context)
    result=wrapped_segment(rt,context,theta,name,out/round_name/'branches'/state/name,2000,adapter_state['relative'])
    return state+'/'+name,result


def run_round(out,round_name,configs,workers=3):
    write(out/round_name/'CONFIGS.json',configs)
    jobs=[(str(out),round_name,s,n,theta) for n,theta in configs.items() for s in STATES]
    summaries={}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(intervention,job) for job in jobs]
        for future in as_completed(futures):
            key,result=future.result();summaries[key]=result;write(out/round_name/'RUN_SUMMARIES.json',summaries)
    return summaries


def replay_check(out):
    with np.load(out/'full36/C0_REPLAY_FULL36/active/RAW.npz') as z,np.load(A6/'full36/RAW.npz') as old:
        keys=('qpos','qvel_full','tau_actual','F_I_est','object_error','hf_x','hf_v','hf_acceleration','exec_reaching_filtered','exec_qdd_star')
        errors={k:float(np.max(abs(z[k]-old[k]))) for k in keys}
    result=dict(passed=all(v==0 for v in errors.values()),steps=27500,errors=errors,
        archived_reference='A7 reused A6 G1+REF1 FULL36',new_physical_steps=36000,
        checkpoints_include_REF1_state=True)
    write(out/'C0_REPLAY_EQUIVALENCE.json',result)
    if not result['passed']:raise RuntimeError('C0 arithmetic/history differs from prior REF1; inspect replay')


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('replay','round1','round2','selected','heldout','analyze'))
    p.add_argument('--out',type=Path,default=OUT);p.add_argument('--workers',type=int,default=3)
    args=p.parse_args();out=args.out.resolve()
    if args.phase=='replay':
        bootstrap(out);native(out,'C0_REPLAY_FULL36',(1.,1.,1.),replay=True);replay_check(out)
    elif args.phase=='round1':run_round(out,'round1',ROUND1,args.workers)
    elif args.phase=='round2':run_round(out,'round2',json.loads((out/'ROUND2_SELECTION.json').read_text())['configs'],args.workers)
    elif args.phase=='selected':
        selection=json.loads((out/'FROZEN_SELECTION.json').read_text());native(out,'OPTIMIZED_FULL36',selection['theta'])
    elif args.phase=='heldout':
        selection=json.loads((out/'FROZEN_SELECTION.json').read_text())
        jobs=[('HELDOUT_G1_ONLY',(1.,1.,1.),'G1_ONLY'),('HELDOUT_C0',(1.,1.,1.),'REF1'),('HELDOUT_OPTIMIZED',selection['theta'],'REF1')]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(native,out,label,theta,heldout=True,method=method) for label,theta,method in jobs]
            for future in as_completed(futures):future.result()
    else:
        from .analyze import analyze
        analyze(out)

if __name__=='__main__':main()
