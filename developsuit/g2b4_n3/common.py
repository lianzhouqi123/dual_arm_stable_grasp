import json
import os
from pathlib import Path

import mujoco
import numpy as np

from developsuit.g2a_n3.common import ROOT,write,load,sha,registry
from developsuit.g2b3_n3.common import configured,make_state,XML,DT,WEIGHT
from developsuit.g2b_n3.common import helmert,hf_parameters

OUT=Path(os.environ.get('G2B4_OUT',str(ROOT/'results/g2b4_n3_ref1_causal_reference_governor_v1'))).resolve()
B3=ROOT/'results/g2b3_n3_weld_only_contact_and_task_validation_v1'
NAMES=('FAILURE-REPRODUCED','GOVERNOR-MATH','EXECUTION-CAUSALITY','N2-LEGACY-REGRESSION',
       'N3-COORDINATION','REFERENCE-SAFETY','SHORT-PHYSICAL','TASK-TRACKING','SECONDARY-EFFECT-ASSESSED','SOURCE-PROTECTION')


def read(name):return json.loads((OUT/name).read_text())


def gate(i,passed,evidence,status=None):
    d=read('GATE_RESULTS.json');d['gates'][f'G{i}']=dict(name=NAMES[i-1],passed=bool(passed),
        status=status or ('PASS' if passed else 'FAIL'),evidence=evidence)
    write(OUT/'GATE_RESULTS.json',d)


def require(*ids):
    d=read('GATE_RESULTS.json')['gates']
    if not all(d[f'G{i}']['passed'] for i in ids):raise RuntimeError('G2B4 prerequisite gates incomplete')


def prepare():
    import sys
    if not OUT.exists():OUT.mkdir(parents=True)
    if not (OUT/'PROTECTED_FILES_HASHES.json').exists():
        before={str(p.relative_to(ROOT)):sha(p) for p in ROOT.rglob('*') if p.is_file() and '.git' not in p.relative_to(ROOT).parts
            and not p.is_relative_to(OUT) and not p.is_relative_to(ROOT/'developsuit/g2b4_n3')}
        write(OUT/'PROTECTED_FILES_HASHES.json',dict(before=before,count=len(before)))
    assert not (OUT/'GATE_RESULTS.json').exists(),'do not overwrite an experiment'
    g=json.loads((B3/'GATE_RESULTS.json').read_text());assert g['classification']=='G2B3-REFERENCE-SAFETY-FAIL'
    cfg=json.loads((B3/'FROZEN_CONFIG.json').read_text())
    cfg['governor']=dict(method='one scalar progress for entire modal jet, anchored at certified emitted jet; C2 quartic braking baseline; original mapped-EEF quintic certificate',
        search_iterations=22,maximum_exact_target_refresh_age_s=.2,
        maximum_consecutive_governed_ticks=200,progress_floor=1e-8,
        non_suppression_minimum_modal_position_RMS_ratio=.5,
        braking_displacement='x+.5*dt*v+dt^2*a/12, v_next=a_next=0; exact quartic stopping trajectory',
        no_gain_tuning=True,no_axis_specific_logic=True)
    write(OUT/'FROZEN_CONFIG.json',cfg)
    write(OUT/'PREREGISTERED_GATES.json',dict(frozen_before_new_physics=True,
        position_m=.003,orientation_rad=float(np.deg2rad(2)),reference_position=cfg['HF']['displacement'],reference_velocity=cfg['HF']['velocity'],
        reference_roundoff=1e-10,torque_Nm=80.,near_saturation_Nm=78.4,near_saturation_ticks=20,
        observer_force_norm_peak_N=1e-8,observer_moment_norm_peak_Nm=1e-4,
        internal_force_component_N=50.,internal_moment_component_Nm=5.,
        modal_agreement_abs=1e-12,EEF_Common_abs=1e-10,
        static_steps=500,short_steps=2000,transition_task_end_s=17.501,task_steps=27500,
        governor=cfg['governor'],no_new_acceleration_hard_limit=True))
    write(OUT/'GATE_RESULTS.json',dict(classification='G2B4-INCONCLUSIVE',
        gates={f'G{i+1}':dict(name=n,passed=False,status='NOT_RUN') for i,n in enumerate(NAMES)},
        scope='GRASPED_COOPERATIVE_TASK',physical_steps=0,hard_realtime_1kHz_claim=False))
    write(OUT/'EXPERIMENT_MANIFEST.json',dict(name='G2B4_N3_REF1_CAUSAL_REFERENCE_GOVERNOR_V1',
        environment='mujoco_warp_rl',executable=sys.executable,mujoco=mujoco.__version__,client_date='2026-10-27',timezone='Asia/Shanghai',
        model=str(XML),model_sha256=sha(XML),reference_archive=str(B3),
        limits_source='unchanged G2B2 transition.certify and G2B3 frozen HF boundaries',
        checkpoint_scope='B3 FIRST_FAILURE is post-compute/pre-apply, not a legal pre-compute controller checkpoint; task INITIAL is complete and legal',
        task_scope='8.5–36s already-grasped cooperative task; no from-zero friction grasp claim',
        task_and_disturbance='same B3 TASK_SCHEDULE.npz and seed20261012, unchanged three mount ports',
        controller_changes='only modal reference generator and proposal/commit transaction; no Primary/Observer/HF/RBF/control gain change'))
