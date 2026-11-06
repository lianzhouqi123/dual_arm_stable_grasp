import copy
import gzip
import hashlib
import json
import os
import pickle
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch

import mujoco
import numpy as np
from developsuit.g2b_n3 import common as prior
from developsuit.g2a_n3.common import ROOT,XML,make_state,registry
from developsuit.g1_n3.scene import names,ARM_LIMITS
from developsuit.p4_s3b.common import demo,f,write,safe
from developsuit.g2b_n3.common import helmert,hf_parameters
from developsuit.g2b_n3.structures import calibration_n3

OUT=Path(os.environ.get('G2B2_OUT',str(ROOT/'results/g2b2_n3_legacy_eef_control_and_task_validation_v1'))).resolve()
BR=ROOT/'results/g2br0_n2_ref1_common_projection_qualification_v1'
A8=ROOT/'results/p8_a8_admittance_relative_joint_optimization_v1'
A9=ROOT/'results/p8_a9_residual_common_removal_causal_v1'
DT=.001
EVENTS=(8.5,9.5,14.5,17.,25.,26.,32.)
TRANSITION_DURATION=.2
WEIGHT=4.523821833545546


def sha(p):
    with Path(p).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def load(p):
    with np.load(p,allow_pickle=False) as a:return {k:a[k] for k in a.files}


def prepare():
    OUT.mkdir(parents=True,exist_ok=False)
    before={}
    for p in sorted(ROOT.rglob('*')):
        if not p.is_file() or '.git' in p.relative_to(ROOT).parts or p.is_relative_to(OUT) or p.is_relative_to(ROOT/'developsuit/g2b2_n3'):continue
        before[str(p.relative_to(ROOT))]=sha(p)
    write(OUT/'PROTECTED_FILES_HASHES.json',dict(before=before,count=len(before)))
    prerequisites()
    br=json.loads((BR/'GATE_RESULTS.json').read_text())
    assert br['classification']=='G2BR0-COM-NOT-RECOMMENDED' and br['LEGACY_EEF_N2_REGRESSION_PASS']
    cfg=prior.frozen_config();cfg.update(ref1_common_projection_mode='LEGACY_EEF',projection_policy='LEGACY_EEF',legacy_policy='LEGACY_EEF_SELECTED_N2_QUALIFIED',
        prior_COM_policy_not_selected=True,transition_adapter=dict(available=True,duration_s=TRANSITION_DURATION,
            events_global_s=EVENTS,scope='only HF reference output interface in event windows; raw HF ODE/force/gains unchanged',
            duration_source='frozen original R1 ramp_duration_s=.2, reused as an independent transition duration; R1 is not re-enabled'),
        primary_only='identical Primary/unified inertia/RBF with Secondary execution correction zero; not legacy independent-EEF admittance baseline')
    write(OUT/'FROZEN_CONTROLLER_CONFIG.json',cfg)
    write(OUT/'PREREGISTERED_GATES.json',dict(n2_boundary_abs=1e-9,math_abs=1e-10,
        actual_EEF_Common_linear_component_abs_m_s2=1e-10,actual_EEF_Common_angular_component_abs_rad_s2=1e-10,
        payload_position_m=.003,payload_orientation_rad=float(np.deg2rad(2)),torque_limit_Nm=80.,
        sustained_near_saturation_ratio=.98,sustained_near_saturation_ticks=20,solver_warnings_allowed=0,
        reference_position=cfg['HF']['displacement'],reference_velocity=cfg['HF']['velocity'],reference_relative_roundoff=1e-10,
        transition_duration_s=TRANSITION_DURATION,transition_events_global_s=EVENTS,
        mandatory_before_physics=['N2_LEGACY_EQUIVALENCE','N3_STRUCTURE','REFERENCE_TRANSITION_CAPABILITY'],
        static_steps=500,short_steps=2000,task_steps=27500,task_scope='GRASP_PHASE_TASK_VALIDATION',
        hold_balance_last_samples=100,hold_vertical_force_error_N=.25,payload_external_force_required_zero=True,
        physical_Internal_component_abort_N=50.,physical_Internal_moment_component_abort_Nm=5.,
        tracking_failure='stop short windows; in task preserve bounded trajectory for diagnosis; hard safety/reference failures always stop before/after their first affected step',
        no_tuning=True,no_model_change=True,no_limits_expansion=True,no_N3_pregrasp_claim=True))
    write(OUT/'EXPERIMENT_MANIFEST.json',dict(name='G2B2_N3_LEGACY_EEF_CONTROL_AND_TASK_VALIDATION_V1',
        environment='mujoco_warp_rl',mujoco=mujoco.__version__,date='2026-10-26',frozen_xml=str(XML),xml_sha256=sha(XML),
        prior_G2BR0=br['classification'],prior_G2B_failure='COM candidate mismatch superseded by explicit LEGACY selection, NOT a ban on this authorized migration',
        robot_count=3,dimensions=dict(nq=70,nv=69,nu=30),
        task_timing='actual frozen P8A8: weld hold8.5–9.5, lift9.5–14.5, finalhold14.5–17, Circle17–25, transition25–26, Disturbance26–32, Recovery32–36',
        attachment_timing_correction='8.5–17 Circle and17–25 Disturbance in attachment conflict with actual P8A8 archive; preserve archive unchanged',
        preparation_scope='G1 certified grasp state, no certified0–8.5s three-arm pregrasp; no fabricated from-zero grasp task',
        disturbance='original per-base mount-joint sine + fixed burst20261012, applied equally to3 local mount ports, no factor3 and no new white noise',
        observer='unchanged G2A local acceleration and relative-rotation proxies; completed1ms packets, no constraint-wrench feedback',
        current_demo=dict(nonlinear=demo.HF_NONLINEAR_STIFFNESS_ENABLED,D=demo.HF_D,disturbance=demo.DISTURBANCE_MODE),
        gains='P8A8 nonlinearC13 only; no tuning',production_modified=False))
    print('Protected',len(before),'existing files; frozen LEGACY_EEF/C13, pregrasp not claimed.',flush=True)


def prerequisites():
    previous=ROOT/'results/g2a_n3_physical_observer_qualification_v1'
    source=json.loads((previous/'SOURCE_HASHES.json').read_text())
    protected=json.loads((previous/'PROTECTED_FILES_HASHES.json').read_text())['before']
    integrity={str(XML.relative_to(ROOT)):sha(XML)==protected[str(XML.relative_to(ROOT))]}
    for name in ('developsuit/g2a_n3/measurement.py','developsuit/p4_s3b/observer.py','developsuit/utils/eef_contact_wrench_observer.py'):
        integrity[name]=sha(ROOT/name)==source[name]
    write(OUT/'PREREQUISITE_INTEGRITY.json',integrity)
    assert all(integrity.values()),'frozen G1/G2A prerequisite changed'
    return integrity


@contextmanager
def configured():
    p=prior.frozen_config()['HF']
    with patch.multiple(demo,HF_NONLINEAR_STIFFNESS_ENABLED=True,HF_M=tuple(p['M']),HF_D=tuple(p['D']),
        HF_K0=tuple(p['k0']),HF_KE=tuple(p['ke']),HF_DISPLACEMENT_M_RAD=tuple(p['displacement']),
        HF_VELOCITY_M_S_RAD_S=tuple(p['velocity']),R1_ENABLED=False,R1_C2_CHECKS_ENABLED=False):
        yield demo._configure()


if __name__=='__main__':prepare()
