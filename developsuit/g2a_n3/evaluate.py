"""Recompute formal outputs from saved causal packets and score every probe."""
import gzip
import pickle
from .common import *
from .measurement import NArmWrenchEstimator
from .oracles import payload_balance


def main():
    gates=json.loads((OUT/'NUMERICAL_QUALIFICATION_GATES.json').read_text())
    m,d=make_state();entries=registry(m);case_arrays=[];summaries=[]
    for case,folder in enumerate(sorted((OUT/'cases').iterdir())):
        s=json.loads((folder/'SUMMARY.json').read_text());a=load(folder/'RAW.npz')
        assert s['completed'] and len(a['time'])==s['count']
        observer=NArmWrenchEstimator(m,entries)
        with gzip.open(folder/'PACKETS.pkl.gz','rb') as f:packets=pickle.load(f)
        formal=np.array([observer.estimate(batch) for batch in packets])
        assert np.array_equal(formal,a['candidate']), 'saved-packet replay diverged'
        assert all(abs(p.timestamp-a['time'][k])<1e-12 and abs(p.sample_available_time-a['available_time'][k])<1e-12
            for k,batch in enumerate(packets) for p in batch)
        independent=[];effectiveacc=[]
        # Actual Euler update uses a local acceleration solved from qfrc, while
        # public qacc remains the Newton solver's primal iterate. Joint damping
        # anywhere selects this implicit branch. Payload damping is exactly0;
        # its integrated delta-v/dt is therefore the acceleration corresponding
        # to the actual physical force used over the completed interval.
        for k in range(len(a['time'])):
            d.qpos[:]=a['qpos'][k];d.qvel[:]=a['qvel'][k]
            mujoco.mj_kinematics(m,d);mujoco.mj_comPos(m,d) # no forward solve / integration
            d.qacc[:]=(a['qvel_after'][k]-a['qvel'][k])/DT
            independent.append(payload_balance(m,d,a['qvel'][k],a['support_qfrc'][k],a['external_COM'][k])['required_contact_COM'])
            effectiveacc.append(d.qacc.copy())
        a.update(formal_replay=formal,required_contact_COM_integrated=np.array(independent),effective_qacc_integrated=np.array(effectiveacc),
            case_id=np.full(len(formal),case,dtype=int),yaw_deg=np.full(len(formal),s['yaw_deg']),
            excitation_axis=np.full(len(formal),-1 if s['axis'] is None else s['axis']),excitation_sign=np.full(len(formal),s['sign']))
        a['common_balance_error']=a['common_truth']-a['required_contact_COM_integrated']
        a['primal_qacc_balance_error']=a['common_truth']-a['required_contact_COM']
        np.savez_compressed(folder/'EVALUATED.npz',**a)
        delta=formal-a['oracle_at_eef']
        summary=dict(case_id=case,**s,force_error_peak_N=float(abs(delta[:,:,:3]).max()),moment_error_peak_Nm=float(abs(delta[:,:,3:]).max()),
            formal_vs_exact_peak=float(abs(formal-a['exact']).max()),formal_replay_bit_exact=True,
            physical_balance_F_peak_N=float(abs(a['common_balance_error'][:,:3]).max()),
            physical_balance_M_peak_Nm=float(abs(a['common_balance_error'][:,3:]).max()),
            primal_qacc_balance_peak=float(abs(a['primal_qacc_balance_error']).max()),
            inferred_soft_weld_moment_residual_peak=float(abs(delta[:,:,3:]+np.cross(a['gap'],a['oracle_at_eef'][:,:,:3])).max()),
            sample_age_s=float(np.max(a['available_time']-a['time'])))
        summaries.append(summary);case_arrays.append(a)
    all_={k:np.concatenate([a[k] for a in case_arrays]) for k in case_arrays[0]}
    all_.update(arm_id=np.arange(3),axes=np.asarray(AXES),frame=np.asarray('world'),reference=np.asarray('EEF'),direction=np.asarray('robot_on_payload'))
    write(OUT/'CASE_RESULTS.json',summaries)
    metadata=('case_id','time','available_time','yaw_deg','excitation_axis','excitation_sign','arm_id','axes','frame','reference','direction')
    subsets={
        'RAW_SENSOR_AND_STATE.npz':('qpos','qvel','qacc','qpos_after','qvel_after','sensordata','raw_FT','native_q','calibration','external_COM','support_qfrc','applied_qfrc','ctrl','eq_active','warning_count','contact_count','unexpected_contact','payload_contact_count'),
        'SIX_AXIS_PROBES.npz':('external_COM','oracle_at_eef','formal_replay','legacy'),
        'PHYSICAL_WELD_ORACLE.npz':('oracle_at_payload_site','oracle_at_eef','oracle_multipliers','oracle_rows','oracle_J','oracle_generalized_reaction','oracle_virtual_basis','oracle_map_J_error','common_truth','required_contact_COM_integrated','common_balance_error','primal_qacc_balance_error','effective_qacc_integrated'),
        'EXACT_DISTAL_DIAGNOSTIC.npz':('exact','exact_distal','oracle_at_eef','gap','legacy'),
        'FORMAL_OBSERVER_REPLAY.npz':('formal_replay','candidate','exact','oracle_at_eef','raw_FT'),
        'COMMON_INTERNAL_RECONSTRUCTION.npz':('G','PI','common','common_truth','required_contact_COM_integrated','internal','internal_truth','GP','G_internal','projection_symmetry','projection_idempotence')}
    for filename,keys in subsets.items():np.savez_compressed(OUT/filename,**{k:all_[k] for k in (*metadata,*keys)})
    # Odd positive/negative responses remove zero offset; real cross-axis load
    # redistribution is present in the oracle and is not counted as leakage.
    score=[];odd_raw=[];scale=np.array([.1]*3+[.01]*3);noise=np.asarray(gates['effective_noise'])
    for yaw in gates['dynamic_yaw_deg']:
        data={}
        for axis in range(6):
            ap=load(OUT/'cases'/f'yaw{yaw}_{AXES[axis]}_pos'/'EVALUATED.npz')
            an=load(OUT/'cases'/f'yaw{yaw}_{AXES[axis]}_neg'/'EVALUATED.npz')
            x=.5*(ap['oracle_at_eef']-an['oracle_at_eef']);y=.5*(ap['formal_replay']-an['formal_replay'])
            data[axis]=(x,y)
            odd_raw.append(dict(yaw_deg=yaw,axis=axis,truth=x,estimated=y))
        for arm in range(3):
            X=np.concatenate([data[axis][0][:,arm]/scale for axis in range(6)])
            Y=np.concatenate([data[axis][1][:,arm]/scale for axis in range(6)])
            U,s,V=np.linalg.svd(X,full_matrices=False)
            rank=int(np.sum(s>s[0]*gates['rank_relative_tolerance']))
            T=np.linalg.lstsq(X,Y,rcond=gates['rank_relative_tolerance'])[0].T
            gains=np.diag(T);leak=float(np.max(abs(T-np.diag(gains))))
            snr=np.array([np.sqrt(np.mean(data[axis][0][:,arm,axis]**2))/noise[arm,axis] for axis in range(6)])
            # All dynamic physical samples, no filtering or selected subwindows.
            est=np.concatenate([a['formal_replay'][:,arm] for a in case_arrays if int(a['yaw_deg'][0])==yaw and a['excitation_axis'][0]>=0])
            truth=np.concatenate([a['oracle_at_eef'][:,arm] for a in case_arrays if int(a['yaw_deg'][0])==yaw and a['excitation_axis'][0]>=0])
            axis_error=np.sqrt(np.mean((est-truth)**2,axis=0))/np.sqrt(np.mean(truth**2,axis=0))
            passed=bool(rank==6 and np.all(snr>=20) and np.all(gains>=.97) and np.all(gains<=1.03) and leak<=.05
                and np.all(axis_error[:3]<=.02) and np.all(axis_error[3:]<=.03))
            score.append(dict(yaw_deg=yaw,arm=arm,rank=rank,scaled_singular_values=s,signed_gains=gains,
                normalized_transfer_matrix=T,cross_axis_leak=leak,target_axis_response_SNR=snr,axis_nRMSE=axis_error,passed=passed))
    np.savez_compressed(OUT/'ODD_RESPONSES.npz',yaw_deg=[x['yaw_deg'] for x in odd_raw],excitation_axis=[x['axis'] for x in odd_raw],
        truth=np.array([x['truth'] for x in odd_raw]),estimated=np.array([x['estimated'] for x in odd_raw]),arm_id=np.arange(3),axes=AXES)
    finite=json.loads((OUT/'FRAME_INVARIANCE.json').read_text());math_=json.loads((OUT/'QUATERNION_AND_TRANSPORT.json').read_text())
    results=dict(scores=score,six_axis_pass=all(x['passed'] for x in score),
        formal_vs_exact_peak=max(x['formal_vs_exact_peak'] for x in summaries),
        formal_replay_bit_exact=all(x['formal_replay_bit_exact'] for x in summaries),
        independent_balance_F_peak_N=max(x['physical_balance_F_peak_N'] for x in summaries),
        independent_balance_M_peak_Nm=max(x['physical_balance_M_peak_Nm'] for x in summaries),
        independent_balance_pass=all(x['physical_balance_F_peak_N']<=gates['oracle_balance_abs_F_N'] and x['physical_balance_M_peak_Nm']<=gates['oracle_balance_abs_M_Nm'] for x in summaries),
        physical_versus_measurement=dict(force_peak_N=max(x['force_error_peak_N'] for x in summaries),moment_peak_Nm=max(x['moment_error_peak_Nm'] for x in summaries)),
        common_error_peak_by_axis=np.max(abs(all_['common']-all_['required_contact_COM_integrated']),axis=0),
        internal_error_peak_by_arm_axis=np.max(abs(all_['internal']-all_['internal_truth']),axis=0),
        algebra=dict(GP=float(abs(all_['GP']).max()),G_internal=float(abs(all_['G_internal']).max()),
            symmetry=float(abs(all_['projection_symmetry']).max()),idempotence=float(abs(all_['projection_idempotence']).max())),
        finite_pose_pass=finite['finite_pose_pass'],quaternion_transport_pass=math_['passed'],
        physics_cases=len(summaries),qualification_physical_steps=sum(x['physical_steps'] for x in summaries),
        phase_diagnostic_extra_steps=6,setup_attempt_steps=2,
        common_reference='world axes at actual payloadCOM; each contact moment at actual EEF; physical truth transports actual payload-side weldP to EEF',
        phase_note='formal uses completed t packet at available t+1ms; independent interval balance uses actual saved velocity increment, audit only, no change to raw qacc/weld oracle or thresholds')
    write(OUT/'QUALIFICATION_NUMERICS.json',results)
    print('Six-axis pass',results['six_axis_pass'],'balance pass',results['independent_balance_pass'],
        'formal-exact',results['formal_vs_exact_peak'],'physical peak',results['physical_versus_measurement'],flush=True)
    for r in score:print(r['yaw_deg'],r['arm'],'SNRmin',np.min(r['target_axis_response_SNR']),'nRMSEmax',np.max(r['axis_nRMSE']),'cross',r['cross_axis_leak'],'pass',r['passed'],flush=True)


if __name__=='__main__':main()
