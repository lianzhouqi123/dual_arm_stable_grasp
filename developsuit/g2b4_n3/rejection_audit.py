"""Read-only analysis of the first real rejection; never rescue or reapply."""
import gzip
import pickle
import numpy as np
from developsuit.g2b2_n3.transition import certify
from .common import *


def run():
    path=OUT/'transition17/FIRST_FAILURE.pkl.gz'
    if not path.exists():return
    with gzip.open(path,'rb') as stream:saved=pickle.load(stream)
    rejected=saved['last_rejection'];candidate=rejected['candidate'];coord=candidate['ref'][0]
    diag=coord.governor.last_diagnostic;p=hf_parameters();z=load(OUT/'transition17/RAW.npz')
    previous=diag['previous'];raw=diag['raw'];brake=diag['brake']
    from developsuit.runtime import local_fullband_plant as f
    schedule=load(B3/'TASK_SCHEDULE.npz');failure=read('transition17/FAILURE.json');index=8500+failure['index']
    R=f.quat2mat(schedule['desired_pose'][index,3:]);omega=schedule['desired_twist'][index,3:];alpha=schedule['desired_acceleration'][index,3:]
    previous_local=saved['state']['last_reference_jet']
    options={'raw':raw,'frozen_brake':brake,
        'hold_position_zero_velocity':np.array([previous[0],np.zeros_like(previous[1]),np.zeros_like(previous[2])]),
        'continue_acceleration':np.array([previous[0]+DT*previous[1]+.5*DT**2*previous[2],previous[1]+DT*previous[2],previous[2]])}
    records={};arrays={}
    for name,jet in options.items():
        local=coord.map_local(jet,R,omega,alpha)
        checks=[certify(previous_local[i],local[i],p) for i in range(coord.n)]
        vp=np.array([c['velocity'] for c in checks]);pp=np.array([c['position'] for c in checks]);rat=vp/p.velocity
        idx=tuple(map(int,np.unravel_index(np.argmax(rat),rat.shape)))
        position_idx=tuple(map(int,np.unravel_index(np.argmax(pp/p.displacement),pp.shape)))
        records[name]=dict(passed=all(c['passed'] for c in checks),velocity_ratio=float(rat.max()),position_ratio=float(np.max(pp/p.displacement)),
            worst_arm=idx[0]+1,worst_axis=idx[1],axis_velocity_peak=float(vp[idx]),axis_limit=float(p.velocity[idx[1]]),
            position_worst_arm=position_idx[0]+1,position_worst_axis=position_idx[1],
            axis_position_peak_m=float(pp[position_idx]),axis_position_limit_m=float(p.displacement[position_idx[1]]),
            previous_position_m=float(previous_local[position_idx[0],0,position_idx[1]]),
            previous_velocity=float(previous_local[position_idx[0],1,position_idx[1]]),previous_acceleration=float(previous_local[position_idx[0],2,position_idx[1]]))
        arrays[name+'_modal']=jet;arrays[name+'_local']=local
        arrays[name+'_coefficients']=np.array([c['coefficients'] for c in checks])
        arrays[name+'_position_extrema']=pp;arrays[name+'_velocity_extrema']=vp
    # Recover the LAST applied native bytes, then compare directly with the
    # rejected/rolled-back checkpoint. No kinematic solve, forward or step.
    with gzip.open(OUT/'transition17/NATIVE_BASE.bin.gz','rb') as stream:base=stream.read()
    last=None
    with gzip.open(OUT/'transition17/NATIVE_TICKS.pkl.gz','rb') as stream:
        while True:
            try:last=pickle.load(stream)
            except EOFError:break
    native=last['native']
    if last['encoding']=='xor':native=np.bitwise_xor(np.frombuffer(native,np.uint8),np.frombuffer(base,np.uint8)).tobytes()
    owned={k:pickle.dumps(last['state'][k],protocol=5)==pickle.dumps(saved['state'][k],protocol=5) for k in saved['state']}
    # Pickle identity sharing can differ after deepcopy. Values of dynamic
    # controller buffers are additionally compared with a structural digest.
    import hashlib
    def digest(value):
        if isinstance(value,np.ndarray):return ('array',value.dtype.str,value.shape,hashlib.sha256(value.tobytes()).hexdigest())
        if isinstance(value,dict):return ('dict',tuple((str(k),digest(v)) for k,v in sorted(value.items(),key=lambda x:str(x[0]))))
        if isinstance(value,(list,tuple)):return (type(value).__name__,tuple(digest(v) for v in value))
        if isinstance(value,(str,int,float,bool,type(None),np.generic)):return (type(value).__name__,str(value))
        if hasattr(value,'__dict__'):return (type(value).__name__,digest(vars(value)))
        return (type(value).__name__,str(value))
    equal={k:digest(last['state'][k])==digest(saved['state'][k]) for k in saved['state']}
    t=z['task_time'];cross=(t>=17.08-1e-9)&(t<17.081-1e-9)
    result=dict(failure=failure,last_applied_task_time=float(t[-1]),original17_080_physically_applied=bool(cross.any()),
        four_fixed_diagnostic_options=records,physical_steps=0,no_new_parameters_or_physical_trials=True,
        native_bytes_unchanged_since_last_applied=bool(native==saved['data'].__getstate__()),
        owned_pickle_equal=owned,owned_dynamic_values_unchanged=equal,all_owned_values_unchanged=all(equal.values()),
        limitation='failure of frozen constructive braking baseline is not a proof that the entire unrestricted C2 feasible set is empty. The governor lacks a certified recursive-feasibility invariant; no alternative rule is implemented or physically tested in this experiment.')
    arrays.update(previous_local=previous_local,previous_modal=previous)
    np.savez_compressed(OUT/'REFERENCE_REJECTION_OPTIONS.npz',**arrays)
    write(OUT/'REAL_REJECTION_CAUSAL_AUDIT.json',result)
    print('REAL REJECTION',result,flush=True)
    return result


if __name__=='__main__':run()
