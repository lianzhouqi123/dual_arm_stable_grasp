"""G2-G5 B factorial orchestration; every group executes its own real FULL."""
from __future__ import annotations

import argparse
import copy
import platform
import sys
from pathlib import Path
from types import SimpleNamespace
import mujoco
import numpy as np

from demo._ablation_b import experiment as legacy
from developsuit.controllers.a4_local_admittance import (
    FACTORS, LOCAL_KP, LOCAL_KD, PowerDualAdmittance, execute_local, virtual_jacobian,
)

base, cp = legacy.base, legacy.checkpoint
ROOT = legacy.ROOT
CONFIGS = FACTORS
NAMES = legacy.ABLATION_NAMES
SEED = legacy.SEED
RESULTS_ROOT = legacy.RESULTS_ROOT
EXPERIMENT = 'ABLATION_B0_B3_G2G5_POWER_DUAL_LOCAL_EEF_PD_V2'
THEORY_NOTE = ('G2-G5 power-dual linear local admittance and exact SO(3) EEF execution. '
               'No Secondary Common projection; Primary retains 100 Hz communication. '
               'Continuous-time stability analysis remains conditional and incomplete.')
ORIGINS = {}  # Old A4/A1 FULL data are never reused by the new implementation.


def write(path, value):
    legacy._write_json(path, value)


def read(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def arithmetic(out):
    """Nonzero rotations/rates, off-communication ticks, exact F/R gates."""
    from scipy.spatial.transform import Rotation
    params, *_ = legacy._configure_for_run('B0')
    node = PowerDualAdmittance(params)
    node.x = np.array([.0008, -.0002, .0003, .03, -.02, .04])
    node.v = np.array([.002, -.003, .001, .02, .01, -.03])
    residual = np.array([2., -3., 1., .2, -.1, .3])
    pose = np.r_[.1, .2, .3, Rotation.from_rotvec([.1, -.2, .3]).as_quat()[[3, 0, 1, 2]]]
    actual = pose.copy()
    actual[:3] += [.001, -.002, .0004]
    actual[3:] = (Rotation.from_rotvec([.02, .01, -.01]) *
        Rotation.from_quat(pose[[4, 5, 6, 3]])).as_quat()[[3, 0, 1, 2]]
    twist = np.array([.03, -.02, .01, .1, -.2, .3])
    acc = np.array([.2, .1, -.3, .02, -.04, .03])
    checks = {}
    for tick in (0, 1, 5, 9, 10):
        trial = copy.deepcopy(node)
        trial.last_tick = tick-1
        trial.observe(tick, residual)
        executions = {g: execute_local(trial, pose, twist, acc, actual, twist+.01,
            force_reference=f, feedback=r) for g, (f, r) in FACTORS.items()}
        checks[f'{tick}_ODE'] = bool(np.max(abs(trial.last['ODE_residual'])) < 1e-12)
        checks[f'{tick}_no_state_clip'] = bool(abs(trial.x[0]) > params.displacement[0])
        for g, (f, r) in FACTORS.items():
            e = executions[g]
            checks[f'{tick}_{g}_F'] = bool(np.any(e['effective_reference_jet'])) if f else bool(np.all(e['effective_reference_jet'] == 0))
            checks[f'{tick}_{g}_R'] = bool(np.any(e['position_feedback']) and np.any(e['velocity_feedback'])) if r else bool(np.all(e['position_feedback'] == 0) and np.all(e['velocity_feedback'] == 0))
        checks[f'{tick}_B1_zero_increment'] = bool(np.max(abs(executions['B1']['correction'])) < 1e-14)
        checks[f'{tick}_B3_zero_feedforward'] = bool(np.max(abs(executions['B3']['physical_feedforward'])) < 1e-14)
        J = virtual_jacobian(trial.x)
        checks[f'{tick}_power_duality'] = bool(abs(trial.v@(J.T@residual)-(J@trial.v)@residual) < 1e-14)
    perfect = SimpleNamespace(x=np.zeros(6), v=np.zeros(6), acceleration=np.zeros(6))
    e = execute_local(perfect, pose, twist, acc, pose, twist)
    checks['moving_nominal_no_duplicate_feedforward'] = bool(np.max(abs(e['correction'])) < 1e-12)
    result = dict(passed=all(checks.values()), checks=checks, physical_steps=0)
    write(out/'FACTORIAL_ARITHMETIC_CHECKS.json', result)
    if not result['passed']:
        raise RuntimeError(f'A4 arithmetic failed: {checks}')


def verify_phase(out, group, phase):
    lo, hi = legacy._phase_window(phase)
    full = read(out/f'full/{group}_full36.npz')
    replay = read(out/f'phase/{phase}/{group}_{phase}_replay.npz')
    mask = (full['global_index'] >= lo) & (full['global_index'] < hi)
    checks = {}
    for key, value in full.items():
        old, new = value[mask], replay.get(key)
        same_shape = new is not None and old.shape == new.shape
        if same_shape and old.dtype.kind in 'biufc':
            equal = np.array_equal(old, new, equal_nan=True)
            diff = 0. if equal else float('inf')
        else:
            equal = same_shape and np.array_equal(old, new)
            diff = 0.
        checks[key] = dict(passed=bool(equal), max_abs=diff)
    result = dict(passed=all(c['passed'] for c in checks.values()) and len(replay['time']) == hi-lo,
        samples=len(replay['time']), fields=checks,
        largest_numerical_difference=max(c['max_abs'] for c in checks.values()))
    write(out/f'audit/{group}_{phase}_REPLAY_CHECKS.json', result)
    if not result['passed']:
        raise RuntimeError(f'{group}/{phase} replay differs from FULL')


def metadata(out):
    legacy._configure_for_run('B0')
    write(out/'configs/FROZEN_PARAMETERS.json', dict(
        control_version=legacy.CONTROL_VERSION, HF_M=base.HF_M, HF_D=base.HF_D,
        HF_LINEAR_K=base.HF_LINEAR_K, local_KP=LOCAL_KP, local_KD=LOCAL_KD,
        force_feedback_gain_multiplier=1., input='-J_xi.T @ residual',
        integrator='RK4_ZOH_STAGE_POWER_DUAL', reference_constraint_policy='MONITOR_ONLY',
        reaching_filter_hz=base.SELF_REACH_CUTOFF_HZ, jacobian_damping=base.SELF_JACOBIAN_DAMPING))
    write(out/'audit/ENVIRONMENT.json', dict(python=platform.python_version(), executable=sys.executable,
        mujoco=mujoco.__version__, numpy=np.__version__, seed=SEED, dt_s=.001,
        primary_communication_hz=100, local_hz=1000))
    write(out/'metadata.json', dict(experiment=EXPERIMENT, schema_version=legacy.SCHEMA_VERSION,
        evaluation_schema=legacy.EVALUATION_SCHEMA, control_version=legacy.CONTROL_VERSION,
        seed=SEED, model_hash=legacy._sha(base.XML_PATH), dt_s=.001,
        phase_windows={p: legacy._phase_window(p) for p in legacy.VALID_PHASES},
        ablations=list(FACTORS), factorial_factors=FACTORS, theory_interface_note=THEORY_NOTE,
        baseline_reuse=False, white_noise_cutoff_hz=legacy.WHITE_NOISE_CUTOFF_HZ))
    for group, (f, r) in FACTORS.items():
        write(out/f'configs/{group}.json', dict(id=group, name=NAMES[group],
            enable_force_driven_reference=f, enable_local_eef_feedback=r,
            local_KP=LOCAL_KP if r else np.zeros(6), local_KD=LOCAL_KD if r else np.zeros(6),
            input='-J_xi.T @ residual', gF=1., nonlinear=False,
            secondary_relative=False, REF1=False, common_projection=False,
            governor=False, accepted_age_gate=False, state_clipping=False,
            reference_constraint_policy='MONITOR_ONLY', primary_communication_hz=100,
            local_control_hz=1000, kinematic_snapshot_fix=True, seed=SEED))
    write(out/'BASELINE_REUSE_AUDIT.json', dict(passed=True, reused=False,
        note='All four groups run fresh physics; historical A4/A1 data are incompatible.'))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=RESULTS_ROOT)
    p.add_argument('--history', type=Path)  # Read-only historical context, never reused.
    p.add_argument('--run-mode', choices=('full', 'phase'), default='full')
    p.add_argument('--phase', choices=legacy.VALID_PHASES, default='circle')
    p.add_argument('--ablations', nargs='+', choices=tuple(FACTORS), default=list(FACTORS))
    p.add_argument('--task', choices=('run', 'qualify', 'arithmetic', 'smoke'), default='run')
    p.add_argument('--seed', type=int, choices=(SEED,), default=SEED)
    p.add_argument('--max-steps', type=int)
    p.add_argument('--no-auto-replay', action='store_true')
    p.add_argument('--headless', action='store_true', default=True)
    args = p.parse_args(argv)
    out = args.out.resolve()
    metadata(out)
    arithmetic(out)
    if args.task in ('arithmetic', 'qualify'):
        return
    limit = args.max_steps or (100 if args.task == 'smoke' else None)
    summaries = []
    for group in args.ablations:
        print(f'{EXPERIMENT} {group} {args.run_mode}', flush=True)
        _, rows = legacy._run_one(group, args.run_mode, args.phase, out,
                                 max_steps=limit, headless=args.headless)
        summaries += rows
        if args.run_mode == 'phase' and limit is None:
            verify_phase(out, group, args.phase)
        if args.run_mode == 'full' and limit is None and not args.no_auto_replay:
            for phase in legacy.VALID_PHASES:
                legacy._run_one(group, 'phase', phase, out, max_steps=None, headless=args.headless)
                verify_phase(out, group, phase)
    legacy._write_summary(out, summaries)
