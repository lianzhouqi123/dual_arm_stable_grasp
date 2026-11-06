"""Frozen six-axis Observer probes and live takeover, then controller regressions."""
import gzip
import pickle
import shutil
from unittest.mock import patch

from developsuit.g2a_n3.measurement import NArmWrenchEstimator
from .common import *


def observer_score(z):
    truth=z['ground_contact_crosscheck'];est=z['formal_contact_completed'];error=est-truth
    limits=read('PREREGISTERED_GATES.json');scores=[]
    for arm in range(3):
        e=error[:,arm];t=truth[:,arm]
        rms=np.sqrt(np.mean(e**2,axis=0));peak=np.max(abs(e),axis=0)
        denom=np.maximum(np.sqrt(np.mean(t**2,axis=0)),limits['nRMSE_denominator_floor'])
        value=dict(arm=arm+1,axis_RMS=rms,axis_peak=peak,axis_nRMSE=rms/denom,
            force_norm_RMS_N=float(np.sqrt(np.mean(np.sum(e[:,:3]**2,axis=1)))),
            force_norm_peak_N=float(np.max(np.linalg.norm(e[:,:3],axis=1))),
            moment_norm_RMS_Nm=float(np.sqrt(np.mean(np.sum(e[:,3:]**2,axis=1)))),
            moment_norm_peak_Nm=float(np.max(np.linalg.norm(e[:,3:],axis=1))))
        phase=[]
        scale=np.array([.1]*3+[.01]*3)
        for lag in range(-2,3):
            x=est[max(lag,0):len(est)+min(lag,0),arm]
            y=truth[max(-lag,0):len(est)+min(-lag,0),arm]
            phase.append(float(np.sqrt(np.mean(((x-y)/scale)**2))))
        value.update(lag_ticks_tested=list(range(-2,3)),lag_scaled_RMSE=phase,best_lag_ticks=int(np.argmin(phase)-2))
        value['passed']=bool(value['force_norm_peak_N']<=limits['force_peak_N'] and value['moment_norm_peak_Nm']<=limits['moment_peak_Nm']
            and np.all(rms[:3]/denom[:3]<=limits['force_axis_nRMSE']) and np.all(rms[3:]/denom[3:]<=limits['moment_axis_nRMSE']) and value['best_lag_ticks']==0)
        scores.append(value)
    timing=float(np.max(abs(z['measurement_available_time']-z['measurement_completed_time']-DT)))
    return dict(per_arm=scores,phase_error_s=timing,passed=all(s['passed'] for s in scores) and timing<=1e-9,
        force_component_peak_N=float(np.max(abs(error[:,:,:3]))),moment_component_peak_Nm=float(np.max(abs(error[:,:,3:]))))


def observer_probes():
    from developsuit.g2a_n3 import experiments as original
    folder=OUT/'observer_probes';folder.mkdir(exist_ok=False)
    results=[];data={};names=('Fx','Fy','Fz','Mx','My','Mz');limits=read('PREREGISTERED_GATES.json')
    # These are isolated metrology probes with the ORIGINAL declared support,
    # never interpreted as autonomous load-bearing or sent to a controller.
    with patch.object(original,'OUT',folder),patch.object(original,'make_state',make_state):
        zero=original.run_case('zero',count=200);results.append(zero)
        if not zero['completed']:return dict(passed=False,reason='supported zero probe failed',cases=results)
        noise_data=load(folder/'cases/zero/RAW.npz')
        noise=np.maximum(np.std(noise_data['candidate'],axis=0),np.std(noise_data['oracle_at_eef'],axis=0))
        noise=np.maximum(noise,1e-13)
        for yaw in limits['probe_yaws_deg']:
            for axis in range(6):
                for sign in (1,-1):
                    name=f'yaw{yaw}_{names[axis]}_{sign:+d}'
                    s=original.run_case(name,yaw=yaw,axis=axis,sign=sign,count=150,amplitude=.1 if axis<3 else .01)
                    results.append(s)
                    if not s['completed']:return dict(passed=False,reason=name+' failed',cases=results)
                    data[yaw,axis,sign]=load(folder/'cases'/name/'RAW.npz')
    scores=[];scale=np.array([.1]*3+[.01]*3);replay=True
    m,d=make_state();observer=NArmWrenchEstimator(m,registry(m))
    for s in results:
        path=folder/'cases'/s['name'];a=load(path/'RAW.npz')
        with gzip.open(path/'PACKETS.pkl.gz','rb') as stream:packets=pickle.load(stream)
        estimates=np.array([observer.estimate(batch) for batch in packets])
        replay &= np.array_equal(estimates,a['candidate'])
    for yaw in limits['probe_yaws_deg']:
        for arm in range(3):
            xs=[];ys=[];snr=[]
            for axis in range(6):
                pos,neg=data[yaw,axis,1],data[yaw,axis,-1]
                x=.5*(pos['oracle_at_eef'][:,arm]-neg['oracle_at_eef'][:,arm])
                y=.5*(pos['candidate'][:,arm]-neg['candidate'][:,arm])
                xs.append(x/scale);ys.append(y/scale)
                snr.append(float(np.sqrt(np.mean(x[:,axis]**2))/noise[arm,axis]))
            X,Y=np.concatenate(xs),np.concatenate(ys)
            singular=np.linalg.svd(X,compute_uv=False);rank=int(np.sum(singular>singular[0]*1e-7))
            transfer=np.linalg.lstsq(X,Y,rcond=1e-7)[0].T;gain=np.diag(transfer);leak=float(np.max(abs(transfer-np.diag(gain))))
            all_truth=np.concatenate([data[yaw,axis,sign]['oracle_at_eef'][:,arm] for axis in range(6) for sign in (1,-1)])
            all_est=np.concatenate([data[yaw,axis,sign]['candidate'][:,arm] for axis in range(6) for sign in (1,-1)])
            nrmse=np.sqrt(np.mean((all_est-all_truth)**2,axis=0))/np.sqrt(np.mean(all_truth**2,axis=0))
            peak=np.max(abs(all_est-all_truth),axis=0)
            passed=rank==6 and min(snr)>=20 and np.all((gain>=.97)&(gain<=1.03)) and leak<=.05
            passed &= np.all(nrmse[:3]<=.02) and np.all(nrmse[3:]<=.03) and max(peak[:3])<=1e-8 and max(peak[3:])<=1e-4
            scores.append(dict(yaw_deg=yaw,arm=arm+1,rank=rank,singular_values=singular,
                signed_gain=gain,cross_axis_leak=leak,transfer=transfer,axis_nRMSE=nrmse,axis_error_peak=peak,SNR=snr,passed=bool(passed)))
    summary=dict(passed=all(s['passed'] for s in scores) and replay,packet_replay_bit_exact=bool(replay),
        scores=scores,cases=results,physical_steps=sum(s['physical_steps'] for s in results),
        fixture_scope='supported isolated six-axis metrology only, not autonomous hold',noise_floor=noise)
    write(OUT/'OBSERVER_SIX_AXIS_QUALIFICATION.json',summary)
    return summary


def observer_qualification():
    from .physics import fresh,body_pose,segment
    require(1,2)
    probes=observer_probes()
    if not probes['passed']:
        write(OUT/'G5_QUALIFICATION.json',dict(passed=False,probes=probes));gate(3,False,'G5_QUALIFICATION.json');return False
    rt=fresh();anchor=body_pose(rt)
    summary=segment(rt,'observer_takeover',[(anchor,np.zeros(6),np.zeros(6))]*100,native_ticks=100)
    z=load(OUT/'observer_takeover/RAW.npz');score=observer_score(z) if z else dict(passed=False)
    passed=summary['completed'] and score['passed']
    result=dict(passed=passed,qualification='G5-WELD-ONLY-OBSERVER-PASS' if passed else 'G5-WELD-ONLY-OBSERVER-FAIL',
        takeover=summary,takeover_error=score,six_axis=probes,
        unchanged_formal_source_sha256=sha(ROOT/'developsuit/g2a_n3/measurement.py'),
        mixed_contact_qualified=False,ground_truth_in_feedback=False,measurement_phase_s=.001,
        native_capture='lossless MjData serialized bytes and complete controller history per takeover tick, XOR against initial native baseline; no forward reconstruction')
    write(OUT/'G5_QUALIFICATION.json',result);gate(3,passed,'G5_QUALIFICATION.json')
    for filename,keys in {
        'OBSERVER_NATIVE_TRANSIENT.npz':('time','qpos','qvel','post_qpos','post_qvel','native_qacc','native_qacc_warmstart','native_sensordata','native_qfrc_constraint','native_ctrl','native_qfrc_applied','native_xfrc_applied','constraint_rows','constraint_J','constraint_multipliers','distal_compensation','native_quaternion','applied_torque','raw_FT','actual_eef_pose','measurement_completed_time','measurement_available_time'),
        'OBSERVER_WELD_TRUTH_COMPARISON.npz':('time','formal_contact_completed','ground_contact_crosscheck','observer_weld_error','weld_generalized_reaction','weld_virtual_basis','weld_native_J_error','Physical_Common','Physical_Common_truth')}.items():
        if z:np.savez_compressed(OUT/filename,**{k:z[k] for k in keys})
    return passed


def controller_regression():
    from developsuit.g2b2_n3 import regression,structure
    from developsuit.g2b_n3 import structures as old
    from developsuit.g2b2_n3.runtime import Runtime
    from developsuit.g2b_n3.structures import calibration_n3
    require(1,2,3)
    with patch.object(regression,'OUT',OUT):regression.run()
    n2=read('N2_REGRESSION_RESULTS.json');write(OUT/'N2_REGRESSION.json',n2)
    gate(4,n2['N2_LEGACY_EQUIVALENCE_PASS'],'N2_REGRESSION.json')
    if not n2['N2_LEGACY_EQUIVALENCE_PASS']:return False
    def forbidden(*args,**kwargs):raise AssertionError('no physics during structural regression')
    with configured(),patch.object(mujoco,'mj_step',forbidden),\
        patch.multiple(structure,OUT=OUT,XML=XML,make_state=make_state),\
        patch.multiple(old,OUT=OUT,XML=XML,make_state=make_state,Runtime=Runtime):
        m,d=make_state();cal=calibration_n3(m)
        primary=old.primary_tests(cal);execution=old.execution_tests(cal,m,d)
        relative=structure.relative(cal);comm=structure.communication(cal);transition=structure.transitions(cal)
    result=dict(primary=primary,execution=execution,relative=relative,communication=comm,reference_preflight=transition,
        unchanged_compute_source=Runtime.source_record,projection='LEGACY_EEF',new_gain_or_preload=False,
        passed=all(v['passed'] for v in (primary,execution,relative,comm,transition)))
    write(OUT/'N3_CONTROL_STRUCTURE.json',result);gate(5,result['passed'],'N3_CONTROL_STRUCTURE.json')
    write(OUT/'REFERENCE_PREFLIGHT.json',transition)
    return result['passed']


def negative_control():
    for name in ('STATIC_TOTAL_CONTACT_AUDIT.npz','STATIC_TOTAL_CONTACT_AUDIT.json','PAYLOAD_CONTACT_GEOMETRY_TIMELINE.npz','PAYLOAD_CONTACT_GEOMETRY_TIMELINE.json'):
        shutil.copy2(OLD/name,OUT/('NEGATIVE_CONTROL_'+name))
    write(OUT/'NEGATIVE_CONTROL.json',dict(source=str(OLD),
        archived_moment_peak_Nm=json.loads((OLD/'STATIC_TOTAL_CONTACT_AUDIT.json').read_text())['formal_total_moment_error_peak'],
        new_physical_steps=0,limitation='old archived sample is a frozen-state forward reconstruction; not claimed bit-exact old native trajectory',
        source_hashes={name:sha(OLD/name) for name in ('STATIC_TOTAL_CONTACT_AUDIT.npz','PAYLOAD_CONTACT_GEOMETRY_TIMELINE.npz')}))
