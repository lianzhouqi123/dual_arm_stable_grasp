"""Independent, read-only verification of the archived P8-A3 invariants."""
import argparse
import json
import hashlib
from pathlib import Path
from unittest.mock import patch
import mujoco
import numpy as np
from .run import OUT, ROOT, ARCHIVE, STATES, CONFIGS, W, DT, write


def validate(out):
    out=Path(out)
    checks={}
    initial=json.loads((out/'GATE_1_2.json').read_text())
    checks['shadow_before_physics']=initial['passed'] and initial['physical_steps_so_far']==0
    starts=json.loads((out/'INITIAL_SHADOW_RESULTS.json').read_text())
    checks['independent_initial_full_clones']=all(x['independent_ON_OFF_chain_equal'] for x in starts)
    checks['initial_full_state_matched']=json.loads((out/'MATCHED_STATE_VERIFICATION.json').read_text())['passed']
    hashes=json.loads((ARCHIVE/'PROTECTED_SCIENTIFIC_INPUTS.json').read_text())['source_hashes']
    checks['production_and_a2_unchanged']=all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==v for p,v in hashes.items())
    checks['exact_ON_replay']=all(v['passed'] for v in json.loads((out/'REPLAY_INTEGRITY.json').read_text()).values())
    summaries=json.loads((out/'BRANCH_SUMMARIES.json').read_text())
    checks['exactly_eight_500tick_branches']=len(summaries)==8 and all(v['steps']==500 and v['passed'] for v in summaries.values())
    metrics=json.loads((out/'ALL_BRANCH_METRICS.json').read_text())
    per_branch={}
    with patch.object(mujoco,'mj_step',side_effect=AssertionError('validation cannot step physics')), \
         patch.object(mujoco,'mj_forward',side_effect=AssertionError('validation cannot forward physics')):
        for state in STATES:
            for config in CONFIGS:
                for port in ('ON','OFF'):
                    key=f'{state}/{config}_{port}'
                    z=dict(np.load(out/'causal'/state/f'{config}_{port}'/'RAW.npz'))
                    label=port.lower()
                    v={}
                    v['torque_request_reconstructed']=np.max(abs(z['audit_tau_requested']-z['audit_tau_total_'+label]))<1e-12
                    v['delta_torque_closed']=np.max(abs(z['audit_delta_tau_total']-z['audit_delta_tau_self']-z['audit_delta_tau_RBF']))<1e-12
                    v['actual_applied_matches_request']=np.array_equal(z['tau_actual'],z['tau_applied']) and np.array_equal(z['ctrl_actual'],z['tau_applied']) and np.array_equal(z['qfrc_actuator_actual'],z['tau_applied'])
                    v['port_reference_semantics']=all(np.array_equal(z['execution_port_reference_'+suffix],z['hf_applied_reference_'+suffix]) and
                        (port=='ON' or np.array_equal(z['execution_port_reference_'+suffix],z['nominal_eef_'+suffix])) for suffix in ('pose','twist','acceleration'))
                    v['physical_internal_projection']=np.allclose(z['F_I_weld'],np.einsum('tij,tj->ti',z['P_I'],z['F_contact_weld_body']),atol=1e-12,rtol=1e-12)
                    ji=.5*DT*np.sum((z['F_I_weld']*W)**2)
                    v['independent_JI_recomputed']=abs(ji-metrics[key]['internal_JI'])<1e-12
                    J=z['audit_jacobian'];deltaq=z['audit_qdd_star_on']-z['audit_qdd_star_off']
                    v['jacobian_delta_reconstructed']=np.allclose(np.einsum('taij,taj->tai',J,deltaq),z['audit_acceleration_reconstructed'],atol=1e-12,rtol=1e-12)
                    v['self_translation_rotation_closed']=np.max(abs(z['audit_delta_tau_self']-z['audit_delta_tau_self_translation']-z['audit_delta_tau_self_rotation']))<1e-11
                    v['all_shadow_purity_verified']=bool(z['audit_purity_verified'].all())
                    v['causal_time']=bool(np.all(z['observer_sample_time']<=z['measurement_available_time']+1e-9) and
                        np.all(z['measurement_available_time']<=z['observer_use_time']+1e-9) and np.all(z['audit_peer_tick']<=z['global_index'][:,None]-8500))
                    v['original_torque_weld_solver_safety']=bool(np.max(abs(z['tau_actual']))<80 and np.all(z['weld_active']) and not np.any(z['warning_count']))
                    v['disabled_joint_ranges_not_used']=not np.any(z['joint_limit_enabled']) and metrics[key]['joint_limit_min_margin_rad'] is None
                    v['OFF_zero_execution_increment_or_ON']=port=='ON' or np.array_equal(z['audit_reference_acceleration_correction_off'],np.zeros_like(z['audit_reference_acceleration_correction_off']))
                    v['parseval']=all(sp['parseval_absolute_error']<=1e-9*max(1.,sp['variance']) and
                        abs(sum(b['energy'] for b in sp['bands'].values())+sp['DC_energy']-sp['fullband_including_DC_energy'])<=1e-8*max(1.,sp['fullband_including_DC_energy']) for sp in metrics[key]['spectra'].values())
                    per_branch[key]={k:bool(x) for k,x in v.items()}
        for state in STATES:
            a=dict(np.load(out/'causal'/state/'B0_OFF'/'RAW.npz'))
            b=dict(np.load(out/'causal'/state/'H0_OFF'/'RAW.npz'))
            checks[state+'_OFF_B0_H0_mechanics_identical']=all(np.array_equal(a[k],b[k]) for k in ('qpos','qvel_full','tau_actual','F_I_weld','Common_weld','F_contact_est_world'))
    checks['all_branch_invariants']=all(all(v.values()) for v in per_branch.values())
    checks['all_safety_complete']=json.loads((out/'SAFETY_AUDIT.json').read_text())['all_completed']
    causal=json.loads((out/'CAUSAL_COMPARISONS.json').read_text())
    checks['causal_torque_response_full_closure']=all(v['trajectory_torque_components']['closure']['vector_RMS_Nm']<1e-11 for v in causal.values())
    checks['nominal_self_command_geometry_mass_subclosure']=all(v['trajectory_torque_components']['nominal_self_subclosure']['vector_RMS_Nm']<1e-11 for v in causal.values())
    required=('REPORT_zh.md SOURCE_AND_CONTROL_FREEZE.md EXECUTION_INTERFACE_AND_TIMING_AUDIT.md '
        'SAME_STATE_SHADOW_PROTOCOL.md SAME_STATE_TORQUE_DECOMPOSITION.csv SAME_STATE_TORQUE_CLOSURE.json '
        'RBF_EXECUTION_COUPLING_AUDIT.md JACOBIAN_AND_REFERENCE_ACCELERATION_AUDIT.md MATCHED_CAUSAL_PROTOCOL.md '
        'CAUSAL_INTERNAL_TRANSMISSION_METRICS.csv COMMON_INTERNAL_PHYSICAL_RESPONSE.md PRIMARY_DYNAMIC_COUNTERACTION_AUDIT.md '
        'OBSERVER_WELD_CROSSCHECK.json SAFETY_AUDIT.json REPLAY_INTEGRITY.json PROTECTED_SCIENTIFIC_INPUTS.json REPRODUCE.md').split()
    checks['all_requested_deliverables_exist']=all((out/p).is_file() for p in required)
    result=dict(passed=all(checks.values()),checks=checks,per_branch=per_branch,physical_steps=0)
    write(out/'INDEPENDENT_VALIDATION.json',result)
    if not result['passed']:raise AssertionError(result)
    print('Independent validation PASS: 8 branches, exact replay, state purity, torque/physical closures, safety and Parseval; zero physics advances.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=OUT)
    validate(p.parse_args().out)
