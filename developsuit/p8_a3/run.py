"""Frozen P8-A3: same-state shadow first, at most eight 500 ms causal branches.

No production source is patched on disk. Runtime hooks return the original
result, except the explicitly labelled OFF execution-reference intervention.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import inspect
import json
import os
import pickle
import shutil
import time
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from developsuit.controllers import local_fullband_admittance_fast as fast
from developsuit.p4_s3b.common import f, safe, write
from developsuit.p4_s3b.recording import ActiveInstrumentation
from developsuit.p4_s3b.runtime_tools import clone_runtime, load_fixture, save_fixture
from developsuit.p8_a2 import run as a2

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / 'results/p8_a2_fullband_admittance_dynamic_compliance_v1'
OUT = ROOT / 'results/p8_a3_local_admittance_execution_authority_v1'
STATES = ('circle_18s', 'disturbance_28s')
CONFIGS = ('B0', 'H0')
DT = .001
W = np.tile([1., 1., 1., a2.MOMENT_WEIGHT, a2.MOMENT_WEIGHT, a2.MOMENT_WEIGHT], 2)
FORCE = [0, 1, 2, 6, 7, 8]
MOMENT = [3, 4, 5, 9, 10, 11]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    """Value fingerprint (not pickle alias/layout dependent)."""
    h = hashlib.sha256()
    def visit(x):
        if isinstance(x, np.ndarray):
            h.update(str((x.dtype.str, x.shape)).encode()); h.update(x.tobytes())
        elif isinstance(x, dict):
            for k in sorted(x, key=str):
                h.update(str(k).encode()); visit(x[k])
        elif isinstance(x, (list, tuple)):
            for v in x: visit(v)
        elif hasattr(x, '__dict__'):
            visit({k: v for k, v in vars(x).items() if not callable(v)})
        else:
            h.update(repr(x).encode())
    visit(value)
    return h.hexdigest()


def state_fingerprint(rt):
    """Include complete MjData, controller state, observer/caches and timestamps."""
    values = {k: getattr(rt, k) for k in (
        'controller', 'locals', 'hf_nodes', 'smoothers', 'packets', 'previous',
        'offset', 'shared_rotation', '_last_plot_coordinate', 'safety')}
    values.update(observer=vars(rt.wrench_estimator),
                  observer_causal=rt.measurement_adapter._causal,
                  observer_packets=rt.measurement_adapter.last_packets,
                  acquisition_count=rt.measurement_adapter.estimate_count,
                  dynamics=[dict(values=c.values, hits=c.hits, misses=c.misses)
                            for c in rt._arm_caches],
                  mjdata=hashlib.sha256(pickle.dumps(rt.data, protocol=5)).hexdigest())
    return digest(values)


def clone(base, context):
    rt = clone_runtime(base, context, 'A3_new')
    # These counters do not affect calculations, but must not be silently reset.
    rt.wrench_estimator.estimate_count = base.wrench_estimator.estimate_count
    rt.measurement_adapter.estimate_count = base.measurement_adapter.estimate_count
    # Read-only packet contents are copied too, removing mutable alias concerns.
    rt.measurement_adapter.last_packets = copy.deepcopy(base.measurement_adapter.last_packets)
    return rt


class ShadowComplete(Exception):
    pass


class ExecutionAudit:
    """Capture the production call chain and pure, independently cloned proposals."""
    def __init__(self, rt, port='ON', shadow_only=False, check_purity=False):
        self.rt, self.port = rt, port
        self.shadow_only, self.check_purity = shadow_only, check_purity
        self.row = {}
        self.primary = [None, None]
        self.execution = [None, None]
        self.proposals = [None, None]
        self.stack = []

    def __enter__(self):
        rt = self.rt
        original_bias = rt.bias.evaluate
        def bias(*args, **kwargs):
            result = original_bias(*args, **kwargs)
            self.row['nominal_bias'] = result.copy().reshape(2, 6)
            return result
        original_primary = rt.controller.local
        def primary(**kwargs):
            result = original_primary(**kwargs)
            arm = kwargs['arm']
            self.primary[arm] = copy.deepcopy(result)
            self.row.setdefault('primary_J', [None, None])[arm] = kwargs['own_jacobian'].copy()
            self.row.setdefault('peer_tick', [None, None])[arm] = rt.smoothers[arm]._target_packet.tick
            return result
        original_execute = fast.execute_incremental_arm_reference
        def execute(*args, **kwargs):
            arm = 0 if self.execution[0] is None else 1
            # OFF changes only the three compliant references at this port.
            on = original_execute(*args, **kwargs)
            off_args = list(args)
            off_args[3:6] = [np.asarray(a).copy() for a in args[:3]]
            off = original_execute(*off_args, **kwargs)
            self.execution[arm] = (on, off)
            for name, value in zip(('mass_qq', 'jacobian', 'frame_bias'), args[7:10]):
                self.row.setdefault(name, [None, None])[arm] = np.asarray(value).copy()
            for name, value in zip(('nominal_pose', 'nominal_velocity', 'nominal_acceleration',
                                    'compliant_pose', 'compliant_velocity', 'compliant_acceleration'), args[:6]):
                self.row.setdefault(name, [None, None])[arm] = np.asarray(value).copy()
            self.row.setdefault('jacobian_damping', [None, None])[arm] = kwargs['jacobian_damping']
            return on if self.port == 'ON' else off
        self.stack.extend([patch.object(rt.bias, 'evaluate', bias),
                           patch.object(rt.controller, 'local', primary),
                           patch.object(fast, 'execute_incremental_arm_reference', execute)])
        for arm, local in enumerate(rt.locals):
            original = local.propose
            def proposed(*, _arm=arm, _local=local, _original=original, **kwargs):
                before = state_fingerprint(rt) if self.check_purity else digest(_local)
                # Both proposal calls start from the SAME pre-propose state.
                results = []
                for ix in (0, 1):
                    independent = copy.deepcopy(_local)
                    inputs = {k: np.asarray(v).copy() for k, v in kwargs.items()}
                    inputs['qddot_star'] = self.execution[_arm][ix]['qdd_star'].copy()
                    results.append(type(independent).propose(independent, **inputs))
                after = state_fingerprint(rt) if self.check_purity else digest(_local)
                if before != after: raise RuntimeError('shadow contaminated live state')
                actual = _original(**kwargs)
                target = results[0 if self.port == 'ON' else 1]
                for key in ('tau_E', 's_E', 'qdot_r', 'delta_hat', 'tau_Ks', 'tau_B'):
                    if not np.array_equal(actual[key], target[key]):
                        raise RuntimeError(f'clone proposal mismatch: {key}')
                self.proposals[_arm] = results
                self.row.setdefault('purity_verified', [False, False])[_arm] = before == after
                return actual
            self.stack.append(patch.object(local, 'propose', proposed))
        original_protocol = f._apply_frozen_plant_protocol
        def protocol(*args, **kwargs):
            # Read the ACTUAL final request in the unmodified production frame.
            frame = inspect.currentframe().f_back
            self.row['tau_requested'] = frame.f_locals['applied'].copy().reshape(2, 6)
            del frame
            self.finish()
            if self.shadow_only: raise ShadowComplete()
            return original_protocol(*args, **kwargs)
        self.stack.append(patch.object(f, '_apply_frozen_plant_protocol', protocol))
        for p in self.stack: p.start()
        return self

    def __exit__(self, *args):
        for p in reversed(self.stack): p.stop()

    def finish(self):
        r = self.row
        r['peer_tick'] = np.asarray(r['peer_tick'])
        for key in ('mass_qq', 'jacobian', 'frame_bias', 'primary_J', 'jacobian_damping',
                    'nominal_pose', 'nominal_velocity', 'nominal_acceleration',
                    'compliant_pose', 'compliant_velocity', 'compliant_acceleration'):
            r[key] = np.asarray(r[key])
        r['primary_P'] = np.asarray([r['primary_J'][a].T @ (p['u_P'] / f.SQRT2)
                                    for a, p in enumerate(self.primary)])
        r['primary_D'] = np.asarray([r['primary_J'][a].T @ (p['u_D'] / f.SQRT2)
                                    for a, p in enumerate(self.primary)])
        r['nominal_static_combined'] = np.asarray([p['tau_static'] for p in self.primary])
        r['nominal_self'] = np.asarray([p['v3_probe']['tau_self'] for p in self.primary])
        r['static_payload'] = np.asarray([p['tau_static_payload'] for p in self.primary])
        r['desired_W_operation_world'] = np.asarray([p['v3_probe']['W_o_desired'] for p in self.primary])
        r['desired_static_contact_world'] = np.asarray([p['static_contact'] for p in self.primary])
        for ix, label in enumerate(('on', 'off')):
            for key in ('delta_pose', 'delta_velocity', 'delta_acceleration',
                        'reference_acceleration_correction', 'qdd_star', 'tau_self',
                        'task_accel_reconstruction_residual'):
                r[f'{key}_{label}'] = np.asarray([e[ix][key] for e in self.execution])
            for key in ('tau_E', 'tau_Ks', 'tau_B', 'delta_hat', 's_E', 'qdot_r'):
                r[f'rbf_{key}_{label}'] = np.asarray([p[ix][key] for p in self.proposals])
            static = r['nominal_static_combined'] - r['nominal_self'] + r[f'tau_self_{label}']
            # Keep production addition order, including the explicit zero term.
            r[f'tau_total_{label}'] = (r['nominal_bias'] + static + r['primary_P'] +
                                     r['primary_D'] + np.zeros((2, 6))) + r[f'rbf_tau_E_{label}']
        for key, source in (('self', 'tau_self'), ('RBF', 'rbf_tau_E'), ('total', 'tau_total')):
            r[f'delta_tau_{key}'] = r[f'{source}_on'] - r[f'{source}_off']
        r['delta_closure'] = r['delta_tau_total'] - r['delta_tau_self'] - r['delta_tau_RBF']
        r['torque_closure'] = r['tau_requested'] - r[f'tau_total_{self.port.lower()}']
        omega = 2 * np.pi * self.rt._natural_hz
        r['acceleration_position_term'] = omega**2 * r['delta_pose_on']
        r['acceleration_velocity_term'] = 2 * omega * r['delta_velocity_on']
        r['acceleration_direct_term'] = r['delta_acceleration_on']
        r['acceleration_reconstructed'] = np.einsum('aij,aj->ai', r['jacobian'],
                                                  r['qdd_star_on'] - r['qdd_star_off'])
        r['acceleration_delta_residual'] = (r['acceleration_reconstructed'] -
                                             r['reference_acceleration_correction_on'])
        # Split contributions only after all terms have acceleration units.
        for label, axes in (('translation', slice(0, 3)), ('rotation', slice(3, 6))):
            contributions = []
            for arm in range(2):
                J = r['jacobian'][arm]
                rhs = np.zeros(6); rhs[axes] = r['reference_acceleration_correction_on'][arm, axes]
                dq = J.T @ np.linalg.solve(J @ J.T + r['jacobian_damping'][arm]**2*np.eye(6), rhs)
                contributions.append(r['mass_qq'][arm] @ dq)
            r[f'delta_tau_self_{label}'] = np.asarray(contributions)
        r['jacobian_singular_values'] = np.linalg.svd(r['jacobian'], compute_uv=False)
        r['jacobian_condition'] = r['jacobian_singular_values'][:, 0] / r['jacobian_singular_values'][:, -1]
        r['purity_verified'] = np.asarray(r['purity_verified'])
        if np.max(np.abs(r['torque_closure'])) > 1e-11 or np.max(np.abs(r['delta_closure'])) > 1e-11:
            raise RuntimeError('torque closure gate failed')


def initial_shadow(base, context, config):
    before = state_fingerprint(base)
    def forbidden(*args, **kwargs):
        raise RuntimeError('MuJoCo physics/forward forbidden during initial shadow')
    outputs, starts = [], []
    for port in ('ON', 'OFF'):
        rt = clone(base, context)
        a2._apply_parameters(rt, context, config)
        starts.append(state_fingerprint(rt))
        start_time = float(rt.data.time)
        with ExecutionAudit(rt, port=port, shadow_only=True, check_purity=True) as audit:
            with patch.object(mujoco, 'mj_step', forbidden), patch.object(mujoco, 'mj_forward', forbidden):
                try: rt.step()
                except ShadowComplete: pass
                else: raise RuntimeError('shadow did not stop at request boundary')
        assert float(rt.data.time) == start_time
        outputs.append(audit.row)
    assert starts[0] == starts[1]
    for key in ('primary_P', 'primary_D', 'nominal_bias', 'static_payload',
                'tau_total_on', 'tau_total_off', 'mass_qq', 'jacobian', 'peer_tick'):
        assert np.array_equal(outputs[0][key], outputs[1][key]), key
    assert state_fingerprint(base) == before
    outputs[0].update(time=start_time, full_clone_start_fingerprint=starts[0],
                      independent_ON_OFF_chain_equal=True)
    return outputs[0]


def preregister(out):
    rules = {}
    for state in STATES:
        rules[state] = {}
        for config in CONFIGS:
            z = dict(np.load(ARCHIVE / 'short_windows' / state / config / 'RAW.npz'))
            params = json.loads((ARCHIVE / 'short_windows' / state / config / 'PARAMETERS.json').read_text())
            d = np.asarray(params['displacement'])
            x = np.asarray(z['hf_x'])
            edge = np.maximum(abs(x) / d - .6, 0.)
            # Dimensionless component scores; deterministic first argmax ties.
            rules[state][config] = dict(
                initial=0, ordinary=250,
                nonlinear_edge=int(np.argmax(np.max(edge, axis=(1, 2)))),
                contact_residual=int(np.argmax(np.max(abs(z['hf_residual']) /
                    np.asarray(a2.demo._configure()[0].wrench_scale), axis=(1, 2)))),
                admittance_acceleration=int(np.argmax(np.max(abs(z['hf_acceleration']) /
                    np.asarray(params['velocity'])[None, None, :] * DT, axis=(1, 2)))),
                edge_present=bool(np.any(edge > 0)))
    write(out / 'TICK_PREREGISTRATION.json', dict(selection=rules,
        selected_before_shadow=True, data_source=str(ARCHIVE),
        initial_stage='Four first-tick shadows; no mj_step/mj_forward allowed.',
        later_ticks='Captured during the budgeted ON rollouts, then independently shadowed without additional integration.'))
    return rules


def freeze(out):
    previous = json.loads((ARCHIVE / 'PROTECTED_SCIENTIFIC_INPUTS.json').read_text())
    mismatch = {k: dict(archived=v, current=sha(ROOT/k)) for k, v in previous['source_hashes'].items()
                if sha(ROOT/k) != v}
    if mismatch: raise RuntimeError(f'P8-A2 source mismatch: {mismatch}')
    paths = set(previous['source_hashes'])
    paths.update(str(p.relative_to(ROOT)) for prefix in ('developsuit/controllers', 'developsuit/runtime',
                      'developsuit/observers', 'developsuit/utils', 'developsuit/estimators', 'configs',
                      'developsuit/communication', 'developsuit/p8_a3') for p in (ROOT/prefix).rglob('*')
                 if p.suffix in ('.py', '.json', '.xml'))
    hashes = {p: sha(ROOT/p) for p in sorted(paths)}
    for path in hashes:
        dest = out/'source_snapshot'/path; dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/path, dest)
    write(out/'PROTECTED_SCIENTIFIC_INPUTS.json', dict(**{k: v for k, v in previous.items() if k != 'source_hashes'},
        source_hashes=hashes, p8_a2_source_exact_match=True, allowed_parameter_sets=list(CONFIGS),
        execution_natural_hz=2.5, jacobian_damping=.03, torque_limit_Nm=80,
        no_new_parameter_scan=True, no_full_task_run=True))
    return hashes


def rollout(base, context, state, config, port, out, selected, hashes):
    folder = out/'causal'/state/f'{config}_{port}'
    folder.mkdir(parents=True, exist_ok=False)
    rt = clone(base, context)
    params = a2._apply_parameters(rt, context, config)
    save_fixture(rt, context, folder/'INITIAL.pkl.gz')
    initial = state_fingerprint(rt)
    instrument = ActiveInstrumentation(rt)
    rows, failure, selected_shadows = [], None, []
    tick_ids = sorted({v for v in selected.values() if isinstance(v, int) and not isinstance(v, bool)})
    started = time.perf_counter()
    for index in range(500):
        try:
            # Diagnostic clones are made from the exact CURRENT real branch.
            # They are never advanced and do not supply feedback to this branch.
            with ExecutionAudit(rt, port=port, check_purity=index in tick_ids) as audit:
                row = a2._augment(instrument.step(), rt)
            row.update({f'audit_{k}': v for k, v in audit.row.items()})
            row['joint_limit_margin'] = joint_margin(rt)
            row['joint_limit_enabled'] = rt.model.jnt_limited[arm_joint_ids(rt)].astype(bool)
            for suffix in ('pose', 'twist', 'acceleration'):
                row['hf_candidate_reference_'+suffix] = row['hf_applied_reference_'+suffix].copy()
                if port == 'OFF':
                    row['hf_applied_reference_'+suffix] = row['nominal_eef_'+suffix].copy()
                row['execution_port_reference_'+suffix] = row['hf_applied_reference_'+suffix].copy()
            row['execution_port_enabled'] = port == 'ON'
            row['ctrl_actual'] = rt.data.ctrl[rt.setup['arm_actuators']].copy()
            row['qfrc_actuator_actual'] = rt.data.qfrc_actuator[rt.setup['arm_dofs']].copy() if 'arm_dofs' in rt.setup else rt.data.qfrc_actuator[np.concatenate(rt.bias.dofs)].copy()
            rows.append(row)
            if index in tick_ids and port == 'ON':
                selected_shadows.append(dict(tick=index, **audit.row))
        except Exception as exc:
            failure = dict(step=index, error=repr(exc), time=float(rt.data.time))
            np.savez_compressed(folder/'FAILURE_STATE.npz', qpos=rt.data.qpos, qvel=rt.data.qvel,
                                ctrl=rt.data.ctrl, qacc=rt.data.qacc, time=rt.data.time)
            break
    arrays = {k: np.asarray([row[k] for row in rows]) for k in rows[0]} if rows else {}
    np.savez_compressed(folder/'RAW.npz', **arrays)
    # Remove only instrumentation instance methods before full controller save.
    for obj, names in ((rt, ('_publish',)), (rt.controller, ('local',)),
                       (rt.wrench_estimator, ('estimate',)),
                       (rt.measurement_adapter, ('collect_local_measurement_packets',))):
        for name in names: vars(obj).pop(name, None)
    for local in rt.locals: vars(local).pop('propose', None)
    save_fixture(rt, context, folder/'TERMINAL.pkl.gz')
    instrument.save_messages(folder/'COMMUNICATION.npz')
    write(folder/'PARAMETERS.json', dict(config=config, port=port, params=parameter_values(params), source_hashes=hashes))
    summary = dict(state=state, config=config, port=port, kind='CAUSAL_APPLIED_ROLLOUT',
        steps=len(rows), passed=failure is None and len(rows) == 500, failure=failure,
        safety=rt.safety, initial_fingerprint=initial, wall_s=time.perf_counter()-started,
        physical_step_count=len(rows), initial_fixture_sha256=sha(folder/'INITIAL.pkl.gz'))
    write(folder/'SUMMARY.json', summary)
    return arrays, summary, selected_shadows


def parameter_values(params):
    return {k: vars(v) if k == 'r1_settings' else v for k, v in vars(params).items()}


def recover_completed(base, context, state, config, port, out, selected, hashes):
    """Recover already archived complete data; NEVER repeat physical steps."""
    folder=out/'causal'/state/f'{config}_{port}'
    arrays=dict(np.load(folder/'RAW.npz'))
    if len(arrays.get('time',[])) != 500:
        raise RuntimeError('Partial branch cannot be silently rerun or treated as complete')
    if (folder/'SUMMARY.json').exists():
        summary=json.loads((folder/'SUMMARY.json').read_text())
    else:
        # This recovery applies only to the first run's post-rollout JSON error.
        initial,_=load_fixture(folder/'INITIAL.pkl.gz')
        terminal,_=load_fixture(folder/'TERMINAL.pkl.gz')
        params=a2._apply_parameters(clone(base,context),context,config)
        write(folder/'PARAMETERS.json',dict(config=config,port=port,params=parameter_values(params),source_hashes=hashes))
        summary=dict(state=state,config=config,port=port,kind='CAUSAL_APPLIED_ROLLOUT',
            steps=500,passed=True,failure=None,safety=terminal.safety,
            initial_fingerprint=state_fingerprint(initial),wall_s=None,physical_step_count=500,
            initial_fixture_sha256=sha(folder/'INITIAL.pkl.gz'),
            archival_recovery='Complete RAW/INITIAL/TERMINAL/COMMUNICATION recovered after R1Settings JSON serialization error; no extra physical steps')
        write(folder/'SUMMARY.json',summary)
    ticks=sorted({v for v in selected.values() if isinstance(v,int) and not isinstance(v,bool)})
    selections=[dict(tick=i,**{k[6:]:v[i] for k,v in arrays.items() if k.startswith('audit_')})
                for i in ticks] if port=='ON' else []
    return arrays,summary,selections


def arm_joint_ids(rt):
    ids=np.concatenate(rt.bias.qpos)
    return [int(np.flatnonzero(rt.model.jnt_qposadr == q)[0]) for q in ids]


def joint_margin(rt):
    ids = np.concatenate(rt.bias.qpos)
    # All 12 arm joints are scalar hinge joints, verified from model addresses.
    joint_ids = arm_joint_ids(rt)
    q = rt.data.qpos[ids]
    bounds = rt.model.jnt_range[joint_ids]
    return np.where(rt.model.jnt_limited[joint_ids], np.minimum(q - bounds[:, 0], bounds[:, 1] - q), 0.)


def csv_write(path, rows):
    if not rows: return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys); writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(safe(v), ensure_ascii=False) if isinstance(v, (list, dict, np.ndarray)) else v
                             for k, v in row.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--analyze-only', action='store_true')
    parser.add_argument('--shadow-only', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Continue unrun branches, reusing completed RAW without integration')
    args = parser.parse_args(); out = args.out.resolve()
    if args.analyze_only:
        from .analyze import analyze
        analyze(out); return
    if args.resume:
        protected=json.loads((out/'PROTECTED_SCIENTIFIC_INPUTS.json').read_text())
        hashes=protected['source_hashes']
        assert all(sha(ROOT/p)==v for p,v in hashes.items() if not p.startswith('developsuit/p8_a3/'))
        revisions={p:dict(original=v,current=sha(ROOT/p)) for p,v in hashes.items()
                   if p.startswith('developsuit/p8_a3/') and sha(ROOT/p)!=v}
        write(out/'DIAGNOSTIC_CODE_REVISIONS.json',dict(changes=revisions,
            reason='Archival JSON serialization/recovery only; first complete B0 ON retained; no physical branch repeated'))
        for p in revisions:
            dest=out/'resume_source_snapshot'/p;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/p,dest)
        rules=json.loads((out/'TICK_PREREGISTRATION.json').read_text())['selection']
    else:
        out.mkdir(parents=True, exist_ok=False)
        hashes = freeze(out)
        rules = preregister(out)
    bases = {s: load_fixture(ARCHIVE/'initial_states'/f'{s}.pkl.gz') for s in STATES}
    model_base=next(iter(bases.values()))[0]
    joint_ids=arm_joint_ids(model_base)
    write(out/'MODEL_JOINT_METADATA.json',dict(names=[model_base.model.joint(j).name for j in joint_ids],
        limited=model_base.model.jnt_limited[joint_ids].astype(bool),ranges=model_base.model.jnt_range[joint_ids],
        interpretation='For disabled limits the [0,0] MuJoCo range is unused, not a physical bound.'))
    initial_rows = json.loads((out/'INITIAL_SHADOW_RESULTS.json').read_text()) if args.resume else []
    if not args.resume:
        for state, (base, context) in bases.items():
            for config in CONFIGS:
                row = initial_shadow(base, context, config)
                initial_rows.append(dict(state=state, config=config, tick=0, stage='BEFORE_ANY_NEW_PHYSICS', **row))
    # Freeze gates to disk BEFORE any causal branch can run.
    write(out/'INITIAL_SHADOW_RESULTS.json', initial_rows)
    write(out/'GATE_1_2.json', dict(passed=True, shadows=4, physical_steps_so_far=0,
        source_exact_match=True, full_live_state_purity=True, complete_RBF_coupling=True,
        torque_closure_peak=max(float(np.max(abs(np.asarray(r['torque_closure'])))) for r in initial_rows),
        delta_closure_peak=max(float(np.max(abs(np.asarray(r['delta_closure'])))) for r in initial_rows)))
    print('Gate 1/2: four pure shadows passed; zero physics steps.', flush=True)
    if args.shadow_only: return
    summaries, replay, all_selected = {}, {}, []
    for state, (base, context) in bases.items():
        for config in CONFIGS:
            for port in ('ON', 'OFF'):
                folder=out/'causal'/state/f'{config}_{port}'
                if folder.exists():
                    if not args.resume: raise RuntimeError('Existing branch requires explicit resume')
                    arrays,summary,selection=recover_completed(base,context,state,config,port,out,rules[state][config],hashes)
                else:
                    branch_hashes=dict(hashes,**{str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'developsuit/p8_a3').glob('*.py')})
                    arrays, summary, selection = rollout(base, context, state, config, port, out, rules[state][config], branch_hashes)
                key = f'{state}/{config}_{port}'; summaries[key] = summary
                all_selected.extend(dict(state=state, config=config, stage='BUDGETED_CAUSAL_TICK', **r) for r in selection)
                print(f'{key}: {summary["steps"]} ticks, passed={summary["passed"]}', flush=True)
                if port == 'ON':
                    old = dict(np.load(ARCHIVE/'short_windows'/state/config/'RAW.npz'))
                    comparison = {k: float(np.max(np.abs(np.asarray(v, dtype=float) - np.asarray(old[k], dtype=float))))
                                  for k, v in arrays.items() if k in old and v.shape == old[k].shape and
                                  k not in ('control_pre_physics_ms', 'physics_step_ms', 'acquisition_ms',
                                            'local_control_plus_acquisition_ms', 'tick_wall_ms')}
                    replay[key] = dict(passed=all(v == 0 for v in comparison.values()),
                                       all_shared_scientific_arrays_max_abs_error=comparison,
                                       reason_for_ON_rerun='P8-A2 lacks per-tick complete torque decomposition and pure same-state proposals')
                    write(out/'REPLAY_INTEGRITY.json', replay)
                    if not replay[key]['passed']: raise RuntimeError('ON replay failed; do not continue OFF')
                if not summary['passed']: print('Branch stopped by original safety; failure archived.', flush=True)
    write(out/'SELECTED_SHADOW_RESULTS.json', all_selected)
    write(out/'BRANCH_SUMMARIES.json', summaries)
    unchanged = all(sha(ROOT/p) == v for p, v in hashes.items() if not p.startswith('developsuit/p8_a3/'))
    write(out/'SOURCE_FREEZE_END.json', dict(production_unchanged=unchanged, source_hashes=hashes,
        diagnostic_revisions_recorded=(out/'DIAGNOSTIC_CODE_REVISIONS.json').exists()))
    assert unchanged
    from .analyze import analyze
    analyze(out)


if __name__ == '__main__':
    main()
