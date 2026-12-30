"""Comparison-only threshold instrumentation; production files stay unchanged.

Only explicitly listed RuntimeError guards become recorded events. Their
predicates and all numerical equations are retained. Nonfinite states, failed
linear solves and MuJoCo invalid-state/reset warnings remain fatal. Transformed
function sources are saved alongside every run for review and reproduction.
"""
from __future__ import annotations

import ast
import csv
import inspect
import textwrap
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from .common import write_json

THRESHOLD_MESSAGES = {
    'joint torque bound reached', 'actuator control range reached',
    'weld lost', 'JOINT_RANGE_PROTECTION', 'MuJoCo solver warning',
    'CLIK reference Jacobian rank/singularity gate',
    'arm geometric Jacobian singular', 'SO3 chart boundary',
    'local residual correction exceeded abort torque budget',
}
CALLBACK = '_comparison_record_threshold'


def instrument(function, callback):
    """Keep live globals (notably Caccavale DT) and replace listed raises only."""
    if function.__closure__:
        raise TypeError('Threshold instrumentation requires a closure-free function')
    source, first = inspect.getsourcelines(function)
    tree = ast.parse(textwrap.dedent(''.join(source)))
    replacements = []

    class Guards(ast.NodeTransformer):
        def visit_Raise(self, node):
            call = node.exc
            if (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                    and call.func.id in ('RuntimeError','AdaptiveAbortError') and len(call.args) == 1
                    and isinstance(call.args[0], ast.Constant)
                    and call.args[0].value in THRESHOLD_MESSAGES):
                reason = call.args[0].value
                replacements.append(reason)
                return ast.copy_location(ast.Expr(ast.Call(
                    func=ast.Name(id=CALLBACK, ctx=ast.Load()),
                    args=[ast.Constant(reason), ast.Call(
                        func=ast.Name(id='locals', ctx=ast.Load()), args=[], keywords=[])],
                    keywords=[])), node)
            return node

    tree = Guards().visit(tree)
    if not replacements:
        raise ValueError(f'No approved threshold guard in {function.__qualname__}')
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            node.decorator_list = []
    ast.fix_missing_locations(tree)
    transformed = ast.unparse(tree) + '\n'
    ast.increment_lineno(tree, first - 1)
    namespace = {}
    exec(compile(tree, inspect.getsourcefile(function), 'exec'), function.__globals__, namespace)
    result = namespace[function.__name__]
    result.__defaults__, result.__kwdefaults__ = function.__defaults__, function.__kwdefaults__
    result.__qualname__ = function.__qualname__
    return result, transformed, replacements


class ComparisonLimits:
    def __init__(self, out, method, run, configuration):
        self.out, self.method, self.run, self.configuration = Path(out), method, run, configuration
        self.setup = None
        self.events, self.event_keys, self.rows = [], set(), []
        self.attempted_steps, self.numerical_failure = 0, None
        self.replacements = []
        self.stack = ExitStack()

    def attach_setup(self, setup):
        self.setup = setup
        return setup

    def record(self, reason, local=None):
        d = self.setup['data'] if self.setup else None
        stamp = float(d.time) if d is not None else None
        tick = round(stamp / .001) if stamp is not None else None
        key = (tick, reason)
        if key in self.event_keys:
            return
        self.event_keys.add(key)
        item = dict(global_index=tick, time_s=stamp, event=reason, action='record_and_continue')
        local = local or {}
        if 'singular' in local:
            item['minimum_singular_value'] = float(np.min(local['singular']))
        if 'phi' in local:
            item['rotation_vector_norm_rad'] = float(np.linalg.norm(local['phi']))
        self.events.append(item)

    def _check_numerics(self, model, data, before_time=None):
        if not np.isfinite(np.r_[data.qpos, data.qvel, data.qacc, data.ctrl]).all():
            raise FloatingPointError('NONFINITE_MUJOCO_STATE_OR_CONTROL')
        if before_time is not None and abs(float(data.time) - before_time - model.opt.timestep) > 1e-8:
            raise FloatingPointError('MUJOCO_TIME_RESET_OR_STEP_FAILURE')
        for kind in ('mjWARN_BADQPOS', 'mjWARN_BADQVEL', 'mjWARN_BADQACC', 'mjWARN_BADCTRL'):
            code = getattr(mujoco.mjtWarning, kind, None)
            if code is not None and data.warning[int(code)].number:
                raise FloatingPointError('MUJOCO_NUMERICAL_FAILURE: ' + kind)

    def sample(self, model, data, before_time):
        if self.setup is None or data is not self.setup['data']:
            return
        s = self.setup
        actuator = s['arm_actuators']
        request = np.asarray(data.ctrl[actuator])
        actual = np.asarray(data.actuator_force[actuator])
        qids = model.dof_jntid[s['arm_dofs']]
        q = data.qpos[model.jnt_qposadr[qids]]
        limits = model.jnt_range[qids]
        limited = model.jnt_limited[qids].astype(bool)
        joint_excess = np.where(limited, np.maximum(limits[:, 0]-q, q-limits[:, 1]), 0.)
        peak = float(np.max(abs(request)))
        tolerance = self.configuration['torque_reference_Nm']
        torque_exceeded = peak >= tolerance
        joint_exceeded = bool(np.any(joint_excess > 0))
        weld = bool(np.all(data.eq_active[s['equality_ids']]))
        warnings = int(sum(w.number for w in data.warning))
        if torque_exceeded:
            self.record('joint torque reference exceeded')
        if joint_exceeded:
            self.record('joint position range exceeded')
        if not weld:
            self.record('weld inactive')
        if warnings:
            self.record('MuJoCo nonfatal warning')
        self.rows.append(dict(global_index=int(round(before_time/.001)),
            time_s=before_time, post_time_s=float(data.time),
            requested_torque_peak_Nm=peak, actual_actuator_force_peak_Nm=float(np.max(abs(actual))),
            request_actual_peak_difference_Nm=float(np.max(abs(request-actual))),
            torque_reference_exceeded=int(torque_exceeded), joint_range_exceeded=int(joint_exceeded),
            joint_range_excess_peak_rad=float(max(0., np.max(joint_excess))),
            joint_velocity_peak_rad_s=float(np.max(abs(data.qvel[s['arm_dofs']]))),
            weld_active=int(weld), solver_warning_count=warnings,
            finite=1))

    def __enter__(self):
        from developsuit.controllers.local_fullband_admittance_fast import FastFullBandAdmittanceController
        from developsuit.controllers.rbf_v3 import RBFV3LocalArm
        from developsuit.published_baselines_v2 import common
        from developsuit.published_baselines_v4.carriero_2025 import controller as carriero
        targets = [(FastFullBandAdmittanceController, 'step'), (common, 'hard_safety'),
                   (carriero.Chart, 'encode'),
                   (carriero, 'velocity_kinematics'), (RBFV3LocalArm, 'propose')]
        if self.configuration['mode'] == 'MONITOR_ONLY':
            for owner, name in targets:
                original = getattr(owner, name)
                globals_ = original.__globals__
                self.stack.enter_context(patch.dict(globals_, {CALLBACK: self.record}))
                modified, source, guards = instrument(original, self.record)
                self.stack.enter_context(patch.object(owner, name, modified))
                filename = original.__module__ + '.' + original.__qualname__ + '.py'
                target = self.out/'policy_source'/self.method/filename
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(source)
                self.replacements.append(dict(function=original.__module__+'.'+original.__qualname__,
                    original_file=inspect.getsourcefile(original), guards=guards,
                    instrumented_source=str(target.relative_to(self.out))))
        original_setup = self.run.base.frozen._setup
        def setup(*args, **kwargs):
            return self.attach_setup(original_setup(*args, **kwargs))
        self.stack.enter_context(patch.object(self.run.base.frozen, '_setup', setup))
        native_step = mujoco.mj_step
        def advance(model, data, *args, **kwargs):
            self._check_numerics(model, data)
            before = float(data.time)
            self.attempted_steps += 1
            native_step(model, data, *args, **kwargs)
            try:
                self._check_numerics(model, data, before)
            except Exception as error:
                self.numerical_failure = dict(time_before_s=before, native_time_after_s=float(data.time),
                    attempted_physics_steps=self.attempted_steps, reason=repr(error),
                    warning_counts={kind:int(data.warning[int(getattr(mujoco.mjtWarning,kind))].number)
                        for kind in ('mjWARN_BADQPOS','mjWARN_BADQVEL','mjWARN_BADQACC','mjWARN_BADCTRL')
                        if hasattr(mujoco.mjtWarning,kind)})
                raise
            self.sample(model, data, before)
        self.stack.enter_context(patch.object(mujoco, 'mj_step', advance))
        return self

    def save(self):
        folder = self.out/f'full/{self.method}_full36'
        folder.mkdir(parents=True, exist_ok=True)
        if self.rows:
            with (folder/'limit_trace.csv').open('w', newline='') as f:
                writer = csv.DictWriter(f, list(self.rows[0])); writer.writeheader(); writer.writerows(self.rows)
        write_json(folder/'limit_events.json', self.events)
        counts = {code:sum(x['event']==code for x in self.events) for code in sorted({x['event'] for x in self.events})}
        summary = dict(mode=self.configuration['mode'], torque_reference_Nm=self.configuration['torque_reference_Nm'],
            threshold_events=counts, unique_event_count=len(self.events),
            first_event=self.events[0] if self.events else None, sampled_closed_loop_steps=len(self.rows),
            peak_requested_torque_Nm=max((r['requested_torque_peak_Nm'] for r in self.rows), default=None),
            peak_actual_actuator_force_Nm=max((r['actual_actuator_force_peak_Nm'] for r in self.rows), default=None),
            steps_above_torque_reference=sum(r['torque_reference_exceeded'] for r in self.rows),
            joint_range_exceeded_steps=sum(r['joint_range_exceeded'] for r in self.rows),
            numerical_failure=self.numerical_failure, attempted_physics_steps=self.attempted_steps,
            guard_instrumentation=self.replacements,
            physical_model_limits='Unmodified XML joint/actuator constraints retained; requested and actual values logged separately.')
        write_json(folder/'limit_summary.json', summary)
        return summary

    def __exit__(self, *exception):
        try:
            self.save()
        finally:
            self.stack.__exit__(*exception)
