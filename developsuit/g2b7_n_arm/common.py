import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import mujoco
from developsuit.g2a_n3.common import ROOT,sha,write,load,registry
from developsuit.g2b3_n3.common import configured,XML as N3_XML
from developsuit.g2b_n3.common import hf_parameters,helmert

OUT=Path(os.environ.get('G2B7_OUT',ROOT/'results/g2b7_theory_aligned_n_arm_control_and_n3_task_validation_v1')).resolve()
B3=ROOT/'results/g2b3_n3_weld_only_contact_and_task_validation_v1'
B5=ROOT/'results/g2b5_n3_ref1_recursive_feasibility_and_task_recovery_v1'
B6=ROOT/'results/g2b6_n_arm_reference_constraint_semantics_v1'
BR=ROOT/'results/g2br0_n2_ref1_common_projection_qualification_v1'
A8=ROOT/'results/p8_a8_admittance_relative_joint_optimization_v1'
A9=ROOT/'results/p8_a9_residual_common_removal_causal_v1'
N2_XML=BR/'frozen_p8a8_model.xml'
N2_INITIAL=A8/'full36/OPTIMIZED_FULL36/active/INITIAL.pkl.gz'
DT=.001
GROUPS=dict(S0=('RAW_RESIDUAL','SE3_LOG'),S1=('RAW_RESIDUAL','PAPER_WORLD_COM'),S2=('POWER_DUAL','SE3_LOG'),S3=('POWER_DUAL','PAPER_WORLD_COM'))
GATES=('POWER-PORT-VALID','COM-COORDINATE-VALID','N-ARM-STRUCTURE-VALID','S0-REGRESSION-PASS',
       'S3-SAME-STATE-PASS','N2-PHYSICAL-PASS','REF1-BOUND-CONTRACT-PASS','N3-SHORT-PHYSICAL-PASS',
       'N3-17S-TRANSITION-PASS','N3-TASK-PASS','SECONDARY-EFFECT-ASSESSED','SOURCE-PROTECTION-PASS')
def read(name):return json.loads((OUT/name).read_text())
def gate(i,passed,evidence,status=None):
    d=read('GATE_RESULTS.json');d['gates'][f'G{i}']=dict(name=GATES[i-1],passed=bool(passed),status=status or ('PASS' if passed else 'FAIL'),evidence=evidence);write(OUT/'GATE_RESULTS.json',d)
def require(*ids):
    d=read('GATE_RESULTS.json')['gates']
    if not all(d[f'G{i}']['passed'] for i in ids):raise RuntimeError('B7 prerequisite gates incomplete')
def output_bounds(bound='B0'):
    p=hf_parameters();position=p.displacement.copy()
    if bound=='B1':position[:3]=.0008
    elif bound!='B0':raise ValueError('only B0/B1 permitted')
    return SimpleNamespace(displacement=position,velocity=p.velocity.copy(),dt=DT)
def prepare():
    import sys
    assert not (OUT/'GATE_RESULTS.json').exists(),'never overwrite experiment setup'
    cfg=json.loads((B5/'FROZEN_CONFIG.json').read_text());cfg.pop('governor');cfg.pop('B5_audit_contract')
    cfg.update(admittance_force_port='POWER_DUAL',relative_coordinate_mode='PAPER_WORLD_COM',legacy_default=dict(admittance_force_port='RAW_RESIDUAL',relative_coordinate_mode='SE3_LOG'),
        groups=GROUPS,governor_enabled=False,ref1_output_bounds={k:dict(position=output_bounds(k).displacement,velocity=output_bounds(k).velocity) for k in ('B0','B1')},
        HF_state_clip_retained=True,local_HF_reference_certificate_retained=True,REF1_continuous_certificate_retained=True,
        transition_n2=False,transition_n3=True,old_200ms_exact_refresh_rule_used=False,new_multihorizon_governor=False)
    write(OUT/'FROZEN_CONFIG.json',cfg)
    old=json.loads((BR/'PREREGISTERED_GATES.json').read_text())
    pre=dict(frozen_before_any_physical_step=True,position_m=.003,orientation_rad=float(np.deg2rad(2)),torque_Nm=80.,
        near_saturation_Nm=78.4,near_saturation_ticks=20,reference_roundoff=1e-10,continuous_reference_enforced=True,
        n2_static_steps=500,n2_short_steps=2000,n2_full_seconds=36.,n3_static_steps=500,n3_short_steps=2000,
        internal_force_component_N=50.,internal_moment_component_Nm=5.,solver_warnings_allowed=0,
        n2_short_JI_ratio_max=old['short_JI_ratio_max'],n2_short_Common_ratio_max=old['short_common_error_ratio_max'],
        full_tracking_RMSE_ratio_max=old['tracking_rmse_ratio_max'],full_Common_ratio_max=old['common_error_ratio_max'],
        torque_RMS_ratio_max=old['torque_rms_ratio_max'],torque_rate_RMS_ratio_max=old['rate_rms_ratio_max'],
        cost_floors=dict(position_RMSE_m=5e-6,orientation_RMSE_rad=float(np.deg2rad(.01)),JI_full=1e-6,
            Common_stitched_force_error_RMS_N=.001,Common_stitched_moment_error_RMS_Nm=.0001,torque_RMS_Nm=.001,torque_rate_RMS_Nm_s=.001),
        cost_rationale='reuse existing G2BR0 preregistered n2 thresholds, fixed before B7 physics; no result-dependent threshold choice',
        current_partial_window_cost_comparison='only identical task/input and model prefixes; no full-task benefit from partial data',
        math_abs=1e-9,strict_archive144_abs=0.,same_state_torque_explanation_abs=1e-9,
        no_gain_scan=True,only_ref1_position_candidates_m=[.0004,.0008],no_B1_rescue=True,
        n2_first_reference='zero at legal8.5s initial; inherited reference reconstructed when nonzero',
        required_sequence='offlineG1–5 -> n2 S3 static/short/full -> B1 offlineG7 -> n3 matched B0/B1 short ->17s ->T1 ->T0',
        note='new S3 continuous virtual-reference certificate is active; original P8A8 core R1/C2 stay OFF, historical S0 task success is not a full-reference safety certificate')
    write(OUT/'PREREGISTERED_GATES.json',pre)
    write(OUT/'GATE_RESULTS.json',dict(gates={f'G{i+1}':dict(name=n,passed=False,status='NOT_RUN') for i,n in enumerate(GATES)},classification='G2B7-INCONCLUSIVE',new_physical_steps=0))
    write(OUT/'EXPERIMENT_MANIFEST.json',dict(name='G2B7_THEORY_ALIGNED_N_ARM_CONTROL_AND_N3_TASK_VALIDATION_V1',environment='mujoco_warp_rl',
        executable=sys.executable,mujoco=mujoco.__version__,requested_PDF_available=False,theory_source='complete core mathematical definitions in B7 request and B6 audit; requested PDF still missing',
        old_PDF_not_substituted=True,production_modified=False,original_model_hashes=dict(n2=sha(N2_XML),n3=sha(N3_XML))))
