"""Independent raw recomputation, causal-port checks and history immutability."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import mujoco
import numpy as np
from .baseline import ROOT,OUT,A2,A3,C9,STATES,W,DT,FORCE,MOMENT,load,sha,write


def validate(out):
    out=Path(out);checks={};per_branch={}
    read=lambda name:json.loads((out/name).read_text())
    checks['phase0_qualified']=read('BASELINE_COMPARABILITY.json')['phase0_passed']
    checks['historical_A3_recomputed_without_writing_history']=read('P8_A3_READONLY_RECOMPUTATION.json')['passed']
    checks['exact_normal_ON_OFF_replay']=all(v['passed'] for v in read('REPLAY_INTEGRITY.json').values())
    reg=read('PREREGISTRATION.json');summaries=read('BRANCH_SUMMARIES.json');allmetrics=read('CAUSAL_METRICS.json')
    checks['budget']=len(summaries)<=reg['maximum_branches'] and all(v['physical_steps']<=500 for v in summaries.values()) and sum(v['physical_steps'] for v in summaries.values())<=reg['maximum_branches']*500
    for state in STATES:
        keys=[k for k in summaries if k.startswith(state+'/')]
        checks[state+'_complete_matched_untreated_state']=len({summaries[k]['initial_untreated_fingerprint'] for k in keys})==1
    def forbidden(*args,**kwargs):raise AssertionError('validation cannot advance or forward any MuJoCo state')
    with patch.object(mujoco,'mj_step',forbidden),patch.object(mujoco,'mj_forward',forbidden):
        for key,summary in summaries.items():
            state,name=key.split('/');folder=out/'branches'/state/name;z=load(folder/'RAW.npz')
            c={}
            stopped_C=name=='PRIMARY_REACH_HISTORY_ORACLE' and summary['failure'] is not None
            c['valid_completion_or_guard_stop']=(summary['passed'] and len(z['time'])==500) or (stopped_C and summary['failure']['step']==len(z['time']) and 'C frozen extra' in summary['failure']['error'])
            c['actual_torque_matches_request']=np.array_equal(z['tau_actual'],z['tau_applied']) and np.array_equal(z['ctrl_actual'],z['tau_applied']) and np.array_equal(z['qfrc_actuator_actual'],z['tau_applied'])
            label='off' if name=='OFF' else 'on'
            c['requested_torque_reconstructed']=np.max(abs(z['audit_tau_requested']-z['audit_tau_total_'+label]))<1e-12
            c['shadow_torque_closed']=np.max(abs(z['audit_delta_tau_total']-z['audit_delta_tau_self']-z['audit_delta_tau_RBF']))<1e-12
            c['shadow_purity']=bool(z['audit_purity_verified'].all())
            c['physical_internal_projected']=np.allclose(z['F_I_weld'],np.einsum('tij,tj->ti',z['P_I'],z['F_contact_weld_body']),atol=1e-11,rtol=0)
            c['oracle_projector_correct']=np.max(abs(z['feedback_oracle_body']-np.einsum('tij,tj->ti',z['feedback_P_I'],z['feedback_local_body'])))<1e-12
            c['oracle_target_and_frames']=np.max(abs(z['feedback_oracle_body']-z['F_I_est']+z['F_I_desired']))<1e-10
            c['actual_feedback_consumed']=np.array_equal(z['hf_residual'],z['feedback_applied_world'])
            c['treatment_port_exact']=np.array_equal(z['feedback_applied_world'],z['feedback_oracle_world']*z['feedback_beta'][:,None,None]) if name.startswith('ORACLE') else np.array_equal(z['feedback_applied_world'],z['feedback_local_world'])
            c['no_future_observer_or_peer']=bool(np.all(z['feedback_sample_time']<=z['time'][:,None]+1e-9) and np.all(z['measurement_available_time']<=z['observer_use_time']+1e-9) and np.all(z['audit_peer_tick']<=z['feedback_control_tick'][:,None]))
            c['dt1ms']=np.max(abs(np.diff(z['time'])-DT))<1e-9
            c['weld_solver_torque']=bool(z['weld_active'].all() and not z['warning_count'].any() and np.max(abs(z['tau_actual']))<80)
            c['weight_and_subwindows']=True
            for ms in (10,50,250,500):
                fi=z['F_I_weld'][:ms];m=allmetrics['branches'][key][str(ms)]
                if len(z['time'])<ms:
                    c['weight_and_subwindows'] &= m['status']=='NOT_OBSERVED' and 'JI' not in m
                    continue
                ji=.5*DT*np.sum((fi*W)**2)
                c['weight_and_subwindows'] &= abs(ji-m['JI'])<1e-11 and abs(np.sqrt(np.mean(fi[:,FORCE]**2))-m['internal_force_RMS_N'])<1e-11 and abs(np.sqrt(np.mean(fi[:,MOMENT]**2))-m['internal_moment_RMS_Nm'])<1e-11
            normal=json.loads((out/'branches'/state/'ON/PARAMETERS.json').read_text())['params']
            params=json.loads((folder/'PARAMETERS.json').read_text())['params']
            c['unchanged_M_D_K_and_execution_gains']=all(np.array_equal(params[k],normal[k]) for k in ('M','D','k0','ke','velocity','wrench_scale','input_sign','dt'))
            if name=='EXPANDED_TOLERANCE':c['single_B_configuration']=np.array_equal(np.asarray(params['displacement']),np.asarray(normal['displacement'])*reg['B_scale_relative_H0'])
            else:c['normal_tolerance_retained']=np.array_equal(params['displacement'],normal['displacement'])
            messages=load(folder/'COMMUNICATION.npz')
            c['communication100Hz']=np.array_equal(np.diff(messages['control_tick']),np.full(len(messages['control_tick'])-1,10))
            if name=='PRIMARY_REACH_HISTORY_ORACLE':
                n=len(z['time']);off=load(out/'branches'/state/'OFF/RAW.npz')
                c['C_reference_index_not_future']=np.array_equal(z['C_reference_global_index'],z['global_index'])
                c['C_only_reaching_history_substituted']=np.array_equal(z['C_used_reaching'],off['reaching_filtered'][:n]) and np.array_equal(z['C_normal_reaching'],z['reaching_filtered'])
                c['C_frozen_extra_bounds']=bool(np.max(abs(z['C_extra_tau_total']))<=.5 and np.max(abs(z['C_extra_tau_rate']))<=200)
                static=z['audit_nominal_static_combined']-z['audit_nominal_self']+z['C_normal_ON_self']
                normal=(z['audit_nominal_bias']+static+z['audit_primary_P']+z['audit_primary_D']+np.zeros((2,6)))+(z['audit_rbf_tau_E_on']-z['C_extra_tau_RBF'])
                c['C_full_same_state_extra_closure']=np.max(abs(z['audit_tau_requested']-normal-z['C_extra_tau_total']))<1e-11
                if stopped_C:
                    events=read('branches/'+state+'/'+name+'/C_SAFETY_EVENTS.json')
                    c['C_rejected_extra_not_applied']=len(events)==1 and not events[0]['applied'] and np.max(abs(np.asarray(events[0]['extra'])))>.5
            per_branch[key]={k:bool(v) for k,v in c.items()}
    checks['all_branch_invariants']=all(all(v.values()) for v in per_branch.values())
    if any(k.endswith('PRIMARY_REACH_HISTORY_ORACLE') for k in summaries):
        checks['C_qualified_before_applied']=all(v['qualified'] for v in read('C_REACH_HISTORY_SAFETY_QUALIFICATION.json').values())
        checks['C_Oracle_and_stop_transparent']=read('C_APPLIED_STATUS.json')['offline_oracle'] and read('C_APPLIED_STATUS.json')['status']=='STOPPED_BY_SAFETY'
        checks['C_controller_replay_source_terms_closed']=all(v['ON_replay']['P_torque_replay_peak_error_Nm']==0 and v['ON_replay']['nominal_self_replay_peak_error_Nm']==0 and v['command_torque_subclosure_peak_Nm']<1e-10 for v in read('C_PRIMARY_SOURCE_COMPONENT_AUDIT.json').values())
        checks['C_rejected_request_replayed_without_application']=all(v['passed'] and v['physical_steps']==0 and v['ctrl_unchanged'] for v in read('C_REJECTION_REPLAY.json').values())
    else:checks['C_unrun_not_faked']=read('C_APPLIED_STATUS.json')['status']=='NOT_RUN'
    protected=read('EXECUTION_SOURCE_FREEZE.json')['production_source_hashes']
    checks['production_unchanged']=all(sha(ROOT/p)==h for p,h in protected.items())
    history=read('HISTORICAL_INPUT_HASHES.json')
    mismatches=[p for p,h in history.items() if not (ROOT/p).is_file() or sha(ROOT/p)!=h]
    checks['all_historical_archives_unchanged']=not mismatches
    write(out/'HISTORICAL_IMMUTABILITY.json',dict(passed=not mismatches,files_checked=len(history),mismatches=mismatches))
    artifacts=read('RAW_ARTIFACT_HASHES.json')
    checks['raw_artifact_hashes']=all(sha(out/p)==h for p,h in artifacts.items())
    required=('REPORT_zh.md SUMMARY.json BASELINE_COMPARABILITY.json CAUSAL_METRICS.json CHANNEL_AUDIT.csv SAFETY_AUDIT.json RAW_ARTIFACT_HASHES.json').split()
    checks['required_outputs_present']=all((out/n).is_file() for n in required)
    result=dict(passed=all(checks.values()),checks=checks,branches=per_branch,physical_steps_during_validation=0)
    write(out/'INDEPENDENT_VALIDATION.json',result)
    if not result['passed']:raise AssertionError(result)
    print(f'P8-A4 independent validation PASS: {len(summaries)} branches, exact replay, feedback semantics, full12D subwindows, unchanged control and {len(history)} historical files; zero new physical steps.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=OUT);validate(p.parse_args().out)
