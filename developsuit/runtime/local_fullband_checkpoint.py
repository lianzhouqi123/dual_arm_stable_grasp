"""Demo stage checkpoints: native state and history, with fresh run parameters.

No forward is performed after copying MjData: completed-sample F/T and
acceleration caches retain exactly the phase used by the live Observer.
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import os
import pickle
import random
from pathlib import Path

import mujoco
import numpy as np

FORMAT_VERSION = 1


def _features(local):
    config = local.config
    return dict(normalizers={k: (v.center, v.scale) for k, v in config.normalizers.items()},
                blocks={k: (v.centers, v.widths) for k, v in config.blocks.items()})


def _same_tree(first, second):
    if isinstance(first, dict):
        return first.keys() == second.keys() and all(_same_tree(first[k], second[k]) for k in first)
    if isinstance(first, (tuple, list)):
        return len(first) == len(second) and all(_same_tree(a, b) for a, b in zip(first, second))
    return np.array_equal(first, second)


def _acquisition(adapter):
    return copy.deepcopy(dict(causal=adapter._causal, packets=adapter.last_packets,
                              count=adapter.estimate_count))


def _restore_acquisition(adapter, state):
    adapter._causal = copy.deepcopy(state['causal'])
    adapter.last_packets = copy.deepcopy(state['packets'])
    adapter.estimate_count = state['count']


def capture(runtime, *, phase, anchor_pose, parameters, provenance):
    index = runtime.offset + 8500
    if abs(float(runtime.data.time)-index*.001) > 1e-8:
        raise ValueError('阶段快照的物理时间与控制tick不一致')
    native = mujoco.MjData(runtime.model)
    mujoco.mj_copyData(native, runtime.model, runtime.data)
    relative = runtime.relative_reference
    return dict(format_version=FORMAT_VERSION, mujoco_version=mujoco.__version__,
        a4_group=getattr(runtime, 'ablation_id', None) if getattr(runtime, 'a4_enabled', False) else None,
        phase=phase, global_index=index, native=native, anchor_pose=np.asarray(anchor_pose).copy(),
        parameters=copy.deepcopy(parameters), provenance=copy.deepcopy(provenance),
        calibration=copy.deepcopy(runtime.calibration),
        controller_history=copy.deepcopy(dict(reach=runtime.controller.reach_filter_state_by_arm,
                                               tick=runtime.controller.tick)),
        locals=[copy.deepcopy(dict(weights=local.weights, projection_count=local.projection_count,
            update_count=local.update_count, qdot_r=local.reference.qdot_r, features=_features(local)))
            for local in runtime.locals],
        hf_nodes=copy.deepcopy(runtime.hf_nodes),
        common_history=copy.deepcopy({k: getattr(runtime, k) for k in
            ('smoothers', 'packets', 'shared_rotation', '_last_plot_coordinate',
             'safety', 'previous', 'offset')}),
        relative_history=None if relative is None else copy.deepcopy({k: getattr(relative, k)
            for k in ('epoch', 'ref', 'actual', 'packet')}),
        acquisition=_acquisition(runtime.measurement_adapter),
        observer_count=runtime.wrench_estimator.estimate_count,
        plot_acquisition=_acquisition(runtime._plot_adapter),
        plot_observer_count=runtime._plot_observer.estimate_count,
        dynamics_cache_counts=[(c.hits, c.misses) for c in runtime._arm_caches],
        numpy_random_state=np.random.get_state(), python_random_state=random.getstate())


def save(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f'阶段快照已存在，拒绝覆盖：{path}')
    temporary = path.with_name(path.name+'.tmp')
    try:
        with gzip.open(temporary, 'wb', compresslevel=3) as stream:
            pickle.dump(state, stream, protocol=5)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path, *, expected_sha256=None):
    path = Path(path)
    if expected_sha256 is not None:
        with path.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != expected_sha256:
            raise ValueError(f'阶段快照校验失败：{path}')
    with gzip.open(path, 'rb') as stream:
        state = pickle.load(stream)
    if state['format_version'] != FORMAT_VERSION or state['mujoco_version'] != mujoco.__version__:
        raise ValueError('阶段快照格式或MuJoCo版本不匹配，请使用当前环境重新record')
    return state


def restore(runtime, state, *, smoothing_ticks):
    """Keep freshly constructed configs; restore only compatible histories."""
    a4 = getattr(runtime, 'a4_enabled', False)
    if a4 and state.get('a4_group') != runtime.ablation_id:
        raise ValueError('A4控制版本或消融组与快照不匹配，请重新record')
    if runtime.model.__getstate__() != state['native'].model.__getstate__():
        raise ValueError('当前MuJoCo模型与快照不匹配，请重新record')
    if not _same_tree(runtime.calibration, state['calibration']):
        raise ValueError('当前质量/COM/抓取标定与快照不匹配，请重新record')
    for local, history in zip(runtime.locals, state['locals']):
        if not _same_tree(_features(local), history['features']):
            raise ValueError('RBF特征中心/宽度/归一化已变，旧权重无法保持原含义，请重新record')
        for key, weights in history['weights'].items():
            if local.weights[key].shape != weights.shape or not np.isfinite(weights).all():
                raise ValueError('RBF权重形状或数值不兼容')
            if np.linalg.norm(weights) > local.config.projection_radius[key]*(1+1e-12):
                raise ValueError('当前RBF权重边界小于保存权重，请调整边界或重新record')
    for fresh, old in zip(runtime.hf_nodes, state['hf_nodes']):
        if type(fresh) is not type(old) or type(fresh.core) is not type(old.core):
            raise ValueError('导纳执行核心与保存状态不兼容，请重新record')
        if not a4 and (np.any(abs(old.x) > fresh.parameters.displacement*(1+1e-12)) or
                np.any(abs(old.v) > fresh.parameters.velocity*(1+1e-12))):
            raise ValueError('当前导纳位移/速度上限小于保存状态，请增大上限或重新record')
    # No mj_forward, mj_resetData or synthetic measurement is inserted here.
    mujoco.mj_copyData(runtime.data, runtime.model, state['native'])
    runtime.controller.reach_filter_state_by_arm = copy.deepcopy(state['controller_history']['reach'])
    runtime.controller.tick = state['controller_history']['tick']
    for local, history in zip(runtime.locals, state['locals']):
        local.weights = copy.deepcopy(history['weights'])
        local.projection_count = copy.deepcopy(history['projection_count'])
        local.update_count = history['update_count']
        local.reference._qdot_r = copy.deepcopy(history['qdot_r'])
    for arm, old in enumerate(state['hf_nodes']):
        fresh = runtime.hf_nodes[arm]
        node = copy.deepcopy(old)
        node.core.parameters = fresh.parameters
        node.core.force_feedback_gain_multiplier = fresh.core.force_feedback_gain_multiplier
        runtime.hf_nodes[arm] = node
    for name, history in state['common_history'].items():
        setattr(runtime, name, copy.deepcopy(history))
    for smoother in runtime.smoothers:
        smoother.smoothing_ticks = smoothing_ticks
    if runtime.relative_reference is not None and state['relative_history'] is not None:
        for name, history in state['relative_history'].items():
            setattr(runtime.relative_reference, name, copy.deepcopy(history))
    _restore_acquisition(runtime.measurement_adapter, state['acquisition'])
    runtime.wrench_estimator.estimate_count = state['observer_count']
    _restore_acquisition(runtime._plot_adapter, state['plot_acquisition'])
    runtime._plot_observer.estimate_count = state['plot_observer_count']
    for cache, counts in zip(runtime._arm_caches, state['dynamics_cache_counts']):
        cache.hits, cache.misses = counts
        cache.values.clear() # always cleared by the original begin_tick before use
    np.random.set_state(state['numpy_random_state'])
    random.setstate(state['python_random_state'])
    if runtime.offset+8500 != state['global_index']:
        raise ValueError('恢复后的全局tick不匹配')
