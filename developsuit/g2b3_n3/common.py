import json
import os
from pathlib import Path

import mujoco
import numpy as np

from developsuit.g2a_n3.common import ROOT, XML as ORIGINAL_XML, write, load, sha, registry
from developsuit.g2b2_n3.common import configured, hf_parameters, EVENTS, TRANSITION_DURATION, WEIGHT

OUT = Path(os.environ.get('G2B3_OUT',str(ROOT / 'results/g2b3_n3_weld_only_contact_and_task_validation_v1'))).resolve()
XML = OUT / 'scene_n3_triangle_weld_only.xml'
OLD = ROOT / 'results/g2b2_n3_legacy_eef_control_and_task_validation_v1'
DT = .001
GATE_NAMES = ('MODEL-WELD-ONLY', 'CONTACT-SCOPE', 'OBSERVER-WELD-ONLY',
              'N2-REGRESSION', 'N3-CONTROL-STRUCTURE', 'STATIC-HOLD',
              'SHORT-MOTION', 'REFERENCE-SAFETY', 'TASK-TRACKING',
              'SECONDARY-EFFECT-ASSESSED', 'SOURCE-PROTECTION')


def read(name):
    return json.loads((OUT / name).read_text())


def gate(number, passed, evidence, status=None):
    data = read('GATE_RESULTS.json')
    data['gates'][f'G{number}'] = dict(name=GATE_NAMES[number-1], passed=bool(passed),
        status=status or ('PASS' if passed else 'FAIL'), evidence=evidence)
    write(OUT / 'GATE_RESULTS.json', data)


def require(*numbers):
    gates = read('GATE_RESULTS.json')['gates']
    if not all(gates[f'G{i}']['passed'] for i in numbers):
        raise RuntimeError(f'prerequisite gates not passed: {numbers}')


def make_state(yaw_deg=0):
    from developsuit.g2a_n3.common import make_state as original
    return original(yaw_deg=yaw_deg, xml=XML)


def prepare():
    import sys
    from developsuit.g2b_n3.common import frozen_config
    from developsuit.g2b2_n3.common import prerequisites
    from unittest.mock import patch
    from developsuit.g2b2_n3 import common as b2
    if not (OUT / 'PROTECTED_FILES_HASHES.json').exists():
        OUT.mkdir(parents=True,exist_ok=False)
        before={}
        for path in sorted(ROOT.rglob('*')):
            if not path.is_file() or '.git' in path.relative_to(ROOT).parts or path.is_relative_to(OUT) or path.is_relative_to(ROOT/'developsuit/g2b3_n3'):continue
            before[str(path.relative_to(ROOT))]=sha(path)
        write(OUT/'PROTECTED_FILES_HASHES.json',dict(before=before,count=len(before)))
    assert not (OUT / 'GATE_RESULTS.json').exists(), 'never overwrite an experiment'
    with patch.object(b2, 'OUT', OUT):
        prerequisites()
    cfg = json.loads((OLD / 'FROZEN_CONTROLLER_CONFIG.json').read_text())
    cfg['model_assumption'] = 'ideal rigid grasp: three welds carry six-dimensional loads; gripper collision disabled'
    cfg['R1'] = cfg['C2'] = False
    write(OUT / 'FROZEN_CONFIG.json', cfg)
    # Freeze before the first native integration, using G2-A 2%/3% and gain/leak
    # criteria, plus absolute limits well above historical numerical errors.
    limits = dict(frozen_before_physics=True, force_peak_N=1e-8, moment_peak_Nm=1e-4,
        force_axis_nRMSE=.02, moment_axis_nRMSE=.03, signed_gain=[.97, 1.03],
        cross_axis_leak=.05, rank_relative_tolerance=1e-7,
        nRMSE_denominator_floor=[.001]*3+[.0001]*3,
        phase_s=.001, phase_tolerance_s=1e-9, force_probe_N=.1, moment_probe_Nm=.01,
        signed_probe_steps=150, probe_yaws_deg=[0,37], takeover_steps=100,
        position_m=.003, orientation_rad=float(np.deg2rad(2)), torque_Nm=80.,
        near_saturation_Nm=78.4, near_saturation_ticks=20,
        internal_force_component_N=50., internal_moment_component_Nm=5.,
        static_balance_N=.25, solver_warnings_allowed=0,
        rationale='G2A force peak3.58e-14N, moment5.93e-9Nm; B2 no-contact motion moment1.51e-6Nm. Absolute and per-axis normalized limits, gain, leakage and phase are all mandatory; no tuning.')
    write(OUT / 'PREREGISTERED_GATES.json', limits)
    write(OUT / 'GATE_RESULTS.json', dict(classification='G2B3-INCONCLUSIVE',
        gates={f'G{i+1}':dict(name=name, passed=False, status='NOT_RUN') for i,name in enumerate(GATE_NAMES)},
        task_scope='GRASPED_COOPERATIVE_TASK', from_zero_pregrasp_certified=False,
        mixed_contact_observer_qualified=False, hard_realtime_1kHz_claim=False))
    write(OUT / 'EXPERIMENT_MANIFEST.json', dict(
        name='G2B3_N3_WELD_ONLY_CONTACT_AND_TASK_VALIDATION_V1',
        environment='mujoco_warp_rl', python=sys.version, executable=sys.executable,
        mujoco=mujoco.__version__, client_date='2026-10-26', timezone='Asia/Shanghai',
        original_xml=str(ORIGINAL_XML), original_xml_sha256=sha(ORIGINAL_XML),
        derived_xml=str(XML), task_scope='GRASPED_COOPERATIVE_TASK',
        task_timing='8.5–9.5 hold;9.5–14.5 lift;14.5–17 hold;17–25 Circle;25–26 transition;26–32 Disturbance;32–36 Recovery',
        disturbance='unchanged P8A8 mount sine and burst seed20261012, per robot; no new white noise',
        controller='unchanged G2B2 compute, LEGACY_EEF, frozen C13, TransitionHF .2s',
        qualification_fixture='supported signed six-axis Observer probes only; takeover, static, short and task use zero ideal payload support',
        no_parameter_scans=True, production_source_modified=False))
