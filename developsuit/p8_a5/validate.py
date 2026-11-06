"""Independent results/safety checks, without rerunning a physical branch."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import mujoco
import numpy as np
from .run import ROOT,OUT,STATES,CONFIGS,sha,write
from .analyze import load,W,FORCE,MOMENT


def validate(out=OUT):
    out=Path(out);read=lambda p:json.loads((out/p).read_text())
    summaries=read('RUN_SUMMARIES.json');physical=read('PHYSICAL_INTERNAL_METRICS.json');checks={};branches={}
    checks['14_config_state_pairs']=set(summaries)=={s+'/'+n for s in STATES for n in CONFIGS}
    checks['all_14_full_2s']=all(v['completed'] and v['physical_steps']==2000 and v['recorded_control_rows']==2000 for v in summaries.values())
    checks['28000_physical_steps']=sum(v['physical_steps'] for v in summaries.values())==28000
    for state in STATES:
        checks[state+'_full_initial_state_matched']=len({summaries[state+'/'+n]['initial_untreated_fingerprint'] for n in CONFIGS})==1
    with patch.object(mujoco,'mj_step',side_effect=AssertionError('validation cannot integrate physics')):
        for state in STATES:
            h=load(out/'branches'/state/'H0/RAW.npz')
            hp=read('branches/'+state+'/H0/PARAMETERS.json')
            for name in CONFIGS:
                key=state+'/'+name;z=load(out/'branches'/state/name/'RAW.npz');p=read('branches/'+key+'/PARAMETERS.json')
                v={};v['control_clock']=np.array_equal(z['global_index'],np.arange(18000 if state=='circle_18s' else 28000,20000 if state=='circle_18s' else 30000))
                v['physics_clock_1ms']=bool(np.max(abs(np.diff(z['time'])-.001))<1e-9)
                v['original_hard_safety']=bool(np.max(abs(z['tau_actual']))<80 and z['post_state_finite'].all() and z['weld_active'].all() and not z['warning_count'].any())
                v['requested_applied_closed']=np.array_equal(z['tau_requested'],z['tau_actual']) and np.array_equal(z['ctrl_actual'],z['tau_actual']) and np.array_equal(z['qfrc_actuator_actual'],z['tau_actual'])
                v['full_torque_components_closed']=bool(np.max(abs(z['exec_torque_closure']))<1e-11)
                v['true_physical_Internal']=bool(np.max(abs(z['F_I_weld']-np.einsum('tij,tj->ti',z['P_I'],z['F_contact_weld_body'])))<1e-10)
                JI=.0005*np.sum((z['F_I_weld']*W)**2)
                v['JI_independently_recomputed']=abs(JI-physical['branches'][key]['JI'])<1e-10
                v['observer_and_peer_not_future']=bool(np.all(z['measurement_available_time']<=z['observer_use_time']+1e-9) and np.all(z['observer_sample_time']<=z['measurement_available_time']+1e-9) and np.all(z['peer_tick']<=z['global_index'][:,None]-8500))
                messages=load(out/'branches'/state/name/'COMMUNICATION.npz')
                v['100Hz_motion_comm']=len(messages['tick'])==200 and np.array_equal(np.diff(messages['tick']),np.full(199,10))
                v['single_parameter_factor']=p['kappa']==[2.,2.] and p['R1']==False and p['C2']==False
                for arm in range(2):
                    a,b=p['parameters'][arm],hp['parameters'][arm]
                    for k in ('M','D','ke','displacement','velocity','wrench_scale','input_sign','dt'):
                        v['single_parameter_factor'] &= np.array_equal(a[k],b[k])
                    v['single_parameter_factor'] &= np.array_equal(a['k0'],np.asarray(b['k0'])*(.5 if name=='B1' else 1.))
                v['execution_and_reaching_frequency']=p['execution_hz']==({'A1':1.,'A2':0.}.get(name,2.5)) and p['reaching_hz']==(10. if name=='E2' else 3.)
                omega=2*np.pi*p['execution_hz']
                correction=z['exec_delta_acceleration']+2*omega*z['exec_delta_velocity']+omega**2*z['exec_delta_pose']
                v['actual_execution_equation']=bool(np.max(abs(correction-z['exec_reference_acceleration_correction']))<1e-12)
                if name in ('D1','E1'):
                    network=load(out/'branches'/state/name/'COORDINATION.npz')
                    v['new_comm_only100Hz']=len(network['tick'])==200 and np.array_equal(np.diff(network['tick']),np.full(199,10))
                    v['causal_shared_packet_age']=bool(z['exec_coord_age_s'].min()>=0 and z['exec_coord_age_s'].max()<=.009000000001 and np.all(z['exec_coord_epoch']<=z['global_index']-8500))
                if name=='E1':
                    sync=(z['global_index']-8500)%10==0
                    v['E1_eta0_at_sync']=bool(np.max(abs(z['exec_reaching_disagreement_after'][sync]))<1e-12)
                if name=='D1':
                    v['D_common_relative_closed']=bool(np.max(abs(z['exec_D_raw_jet']-z['exec_D_relative_jet']-z['exec_D_common_jet'][:,None]))<1e-12)
                if name=='H0':v['500ms_exact_replay']=read('branches/'+state+'/H0/H0_PREFIX_REPLAY.json')['passed']
                branches[key]={k:bool(value) for k,value in v.items()}
    checks['all_branch_checks']=all(all(v.values()) for v in branches.values())
    protected=read('SOURCE_HASHES.json')['production_hashes'];checks['production_source_unchanged']=all(sha(ROOT/p)==h for p,h in protected.items())
    checks['basic_tests_passed']=read('CODE_TESTS.json')['passed']
    artifacts=read('RAW_ARTIFACT_HASHES.json');checks['raw_artifact_hashes']=all(sha(out/p)==h for p,h in artifacts.items())
    result=dict(passed=all(checks.values()),checks=checks,branches=branches,validation_physical_steps=0)
    write(out/'VALIDATION.json',result)
    if not result['passed']:raise AssertionError(result)
    print('PASS: 14 matched full 2s branches, 28000 real steps; physical JI, torque/safety, causal 100Hz coordination, H0 exact replay and source freeze; no new simulation.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=OUT);validate(p.parse_args().out)
