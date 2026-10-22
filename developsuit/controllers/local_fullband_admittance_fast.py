"""Primary + 全频带本地六维导纳 + R1 的快速执行路径。

默认配置下，控制方程、Observer 缓存相位、COMM100、R1 资格/恢复和有效边界保持不变。
仅复用冻结控制原语，不经过实验 runtime 的审计包装链；不深拷贝任何对象。
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from developsuit.controllers.local_admittance_primitives import (
    LocalHF1, compose_local, quintic, bridge_extrema,
)
from developsuit.controllers.local_admittance_primitives import gamma_schedule, COMM
from developsuit.controllers.local_admittance_r1_reference import (
    LifecycleRecovery, QualificationPacketV2, STATES,
)
from developsuit.runtime.local_fullband_runtime import (
    frozen, _nominal_eef_references, compose_eef_references,
    execute_incremental_arm_reference,
)
from developsuit.controllers.rbf_v3 import grasp_blocks_from_points
from developsuit.controllers.c2_interval_bounds import certifies_position_velocity
from developsuit.controllers.tick_dynamics_cache import TickArmDynamicsCache
from developsuit.controllers import fixed_shape_numerics as numeric
from developsuit.controllers.local_admittance_r1_settings import (
    DEFAULT_R1_SETTINGS, settings_for, validate_with_phase_tolerance,
)

# 仅选择数值执行方式；不改变任何控制增益、时钟、资格或安全边界。
C2_CERTIFICATE_ENABLED = True
TICK_CACHE_ENABLED = True
NUMERIC_CORE_ENABLED = True


def _check_bridge(bridge, duration, parameters, error='HF_BOUND_C2_BRIDGE_UNAVAILABLE'):
    """保留会拒绝控制输出的完整区间 p/v 判断；不计算审计用 a/jerk 极值。"""
    settings = settings_for(parameters)
    if not settings.c2_checks_enabled:
        # 显式C2消融仍保留数值有限性；HF端点位移/速度限位也保持执行。
        if not np.isfinite(bridge).all():
            raise RuntimeError(error)
        return
    tolerance = settings.c2_relative_tolerance
    if C2_CERTIFICATE_ENABLED and certifies_position_velocity(
            bridge, duration, parameters.displacement*(1+tolerance),
            parameters.velocity*(1+tolerance)):
        return
    pm, vm = bridge_extrema(bridge, duration)
    if (not np.isfinite(bridge).all() or not np.isfinite(pm).all() or not np.isfinite(vm).all()
            or np.any(pm > parameters.displacement * (1 + tolerance))
            or np.any(vm > parameters.velocity * (1 + tolerance))):
        raise RuntimeError(error)


@dataclass
class FastFullBandCore(LocalHF1):
    """原 FULL/RK4/限位方程；在局部数组中计算，通过边界判断后一次提交。"""
    gamma: float = 0.
    filter_mode: str = 'FULL'

    def __post_init__(self):
        self._rk_stages = np.empty((4, 12))
        self._rk_state = np.empty(12)

    def observe(self, tick, residual, enabled):
        p = self.parameters
        r = np.asarray(residual, float)
        if r.shape != (6,) or not np.isfinite(r).all():
            raise RuntimeError('HF_LOCAL_INPUT_INVALID')
        if self.last_tick is not None and tick != self.last_tick + 1:
            raise RuntimeError('HF_FRESH_1KHZ_CADENCE')
        # 该影子状态仅保持冻结节点的分段/采样语义；绝不参与 FULL 驱动力。
        low = (r.copy() if self.low is None else
               self.low + (1 - np.exp(-2*np.pi*4*p.dt)) * (r-self.low))
        force = self.gamma * p.input_sign * r
        x, v, a = self.x, self.v, self.acceleration
        if enabled:
            def rhs(t, state, buffer=None):
                xx, vv = state[:6], state[6:]
                _, gradient = self.potential(xx)
                s = t / p.dt
                f = self.last_input + (3*s*s - 2*s*s*s) * (force-self.last_input)
                acceleration = (f-p.D*vv-gradient)/p.M
                if buffer is None:
                    return np.r_[vv, acceleration]
                buffer[:6], buffer[6:] = vv, acceleration
                return buffer
            if NUMERIC_CORE_ENABLED:
                state = self._rk_state
                state[:6], state[6:] = x, v
                buffers = self._rk_stages
            else:
                state = np.r_[x, v]
                buffers = [None]*4
            h = p.dt
            k1 = rhs(0, state, buffers[0])
            k2 = rhs(h/2, state+h*k1/2, buffers[1])
            k3 = rhs(h/2, state+h*k2/2, buffers[2])
            k4 = rhs(h, state+h*k3, buffers[3])
            raw = state + h*(k1+2*k2+2*k3+k4)/6
            v = np.clip(raw[6:], -p.velocity, p.velocity)
            x = np.clip(raw[:6], -p.displacement, p.displacement)
            v[(abs(x) >= p.displacement) & (x*v > 0)] = 0
            _, gradient = self.potential(x)
            a = (force-p.D*v-gradient)/p.M
            a[(abs(x) >= p.displacement) & (x*a > 0)] = 0
            a[(abs(v) >= p.velocity) & (v*a > 0)] = 0
            bridge = quintic(self.x, self.v, self.acceleration, x, v, a, h)
            # 原 R1 对每条桥接均有此硬判断；与候选审计中重复的同一计算合并。
            _check_bridge(bridge, h, p)
        self.x, self.v, self.acceleration = x, v, a
        self.low, self.last_input, self.last_tick = low, force.copy(), tick
        self.last = dict(tick=tick, residual=r.copy(), force=force,
                         x=x.copy(), v=v.copy(), acceleration=a.copy())
        return self.last


@dataclass(frozen=True)
class FastRecoveryBridge:
    coefficients: np.ndarray
    duration: float
    steps: int
    start_tick: int

    @classmethod
    def plan(cls, core, tick):
        settings = settings_for(core.parameters)
        duration = settings.recovery_duration_s
        steps = round(duration/core.parameters.dt)
        if steps <= 0 or not np.isclose(steps*core.parameters.dt, duration, rtol=0, atol=settings.recovery_clock_tolerance_s):
            raise RuntimeError('HF_RECOVERY_DURATION_CLOCK_INVALID')
        bridge = quintic(core.x, core.v, core.acceleration,
                         np.zeros(6), np.zeros(6), np.zeros(6), duration)
        _check_bridge(bridge, duration, core.parameters, 'HF_RECOVERY_C2_BRIDGE_UNAVAILABLE')
        return cls(bridge, duration, steps, tick)

    def evaluate(self, step):
        if not 0 <= step <= self.steps:
            raise RuntimeError('HF_RECOVERY_PHASE_INVALID')
        if step == self.steps:
            return np.zeros(6), np.zeros(6), np.zeros(6)
        s = step/self.steps
        return tuple(np.polynomial.polynomial.polyval(
            s, np.polynomial.polynomial.polyder(self.coefficients, d, axis=0))
            / self.duration**d for d in range(3))


class FastLifecycleRecovery(LifecycleRecovery):
    """复用原 R1 的 packet/receive/_validate 控制规则，替换含审计的执行方法。

    无候选对象复制、回滚副本、monitor、preflight 或逐步审计历史。
    低频状态转换事件保留，供 R1 图与异常解释使用。
    """
    def _validate(self, tick, residual):
        tolerance = settings_for(self.parameters).observer_phase_tolerance_s
        if tolerance == DEFAULT_R1_SETTINGS.observer_phase_tolerance_s:
            return super()._validate(tick, residual)
        return validate_with_phase_tolerance(self, tick, residual, tolerance)

    def receive(self, own, peer, tick):
        if not settings_for(self.parameters).enabled:
            return  # 只绕过R1资格包；Primary的100Hz EEF通信照常执行。
        return super().receive(own, peer, tick)

    def _observe_without_r1(self, tick, residual):
        # 运行前配置为旁路时直接gamma=1；不调用资格/接管/恢复判断。
        # C2检查由独立开关决定，core仍检查输入有限性与1kHz节拍。
        segment_start = self.core.low is None
        self.core.gamma = 1.
        record = self.core.observe(tick, residual, True)
        self.state, self.gamma, self.input_legal = 'ACTIVE', 1., True
        self.execution_tick = self.last_valid_tick = tick
        self._has_run = True
        if segment_start:
            self.generation += 1
        if self.activation_tick is None:
            self.activation_tick = self.active_tick = tick
            self.events.append(dict(event='R1_BYPASSED', tick=tick))
        return self._annotate(record, lpf_ingested=True)

    def _annotate(self, record, lpf_ingested=False):
        record['lpf_ingested'] = lpf_ingested
        self.last = self.core.last = record
        return record

    def _record(self, tick, residual, *args, **kwargs):
        return dict(tick=tick, residual=np.asarray(residual).copy(), force=np.zeros(6),
                    x=self.x.copy(), v=self.v.copy(), acceleration=self.acceleration.copy())

    def _enter_recovery(self, tick, reason):
        if self.state == 'RECOVERY':
            return
        recovery = FastRecoveryBridge.plan(self.core, tick)
        self.recovery, self.recovery_step = recovery, 0
        self.state = 'RECOVERY'
        self.gamma = self.core.gamma = 0.
        self.ready, self.valid_count, self.epoch = False, 0, None
        self.activation_tick = self.active_tick = None
        self.recovery_generation += 1
        self.events.append(dict(event='RECOVERY_BEGIN', tick=tick, reason=reason,
                                recovery_generation=self.recovery_generation))

    def _recover(self, tick, residual):
        self.recovery_step += 1
        x, v, a = self.recovery.evaluate(self.recovery_step)
        bridge = quintic(self.x, self.v, self.acceleration, x, v, a, self.parameters.dt)
        _check_bridge(bridge, self.parameters.dt, self.parameters,
                      'HF_RECOVERY_C2_BRIDGE_UNAVAILABLE')
        self.core.x, self.core.v, self.core.acceleration = x, v, a
        record = self._record(tick, residual)
        if self.recovery_step == self.recovery.steps:
            self.state = 'QUALIFY'
            self.core.low, self.core.last_input, self.core.last_tick = None, np.zeros(6), None
            self.last_valid_tick = self.first_valid_tick = None
            self.previous_residual = self.previous_desired = None
            self.events.append(dict(event='RECOVERY_ZERO_ENDPOINT', tick=tick,
                                    recovery_generation=self.recovery_generation))
        return self._annotate(record)

    def observe(self, tick, residual, enabled=True):
        if self.execution_tick is not None and tick != self.execution_tick+1:
            raise RuntimeError('HF_LIFECYCLE_EXECUTION_CADENCE_INVALID')
        if not enabled:
            if self.state in ('RAMP', 'ACTIVE', 'RECOVERY') or np.any(np.r_[self.x, self.v, self.acceleration]):
                raise RuntimeError('HF_LIFECYCLE_LIVE_DISABLE_REQUIRES_RECOVERY')
            self.core.gamma = 1.
            record = self.core.observe(tick, residual, False)
            self.execution_tick, self.last = tick, record
            return record
        settings = settings_for(self.parameters)
        if not settings.enabled:
            return self._observe_without_r1(tick, residual)
        r, welded = self._validate(tick, residual)
        if tick % COMM == 0 and self.last_comm_tick != tick:
            self._comm_fault(tick, 'COMM100_PACKET_NOT_DELIVERED')
        self.execution_tick = tick
        self.input_legal = bool(self.context.get('measurement_valid', False)) and welded
        if not welded:
            self.state, self.ready = 'INACTIVE', False
            return self._annotate(self._record(tick, r))
        if self.state == 'INACTIVE':
            self.state = 'QUALIFY'
            self.events.append(dict(event='ENTER_QUALIFY', tick=tick))
        if not self.input_legal:
            self._enter_recovery(tick, 'OWN_MEASUREMENT_QUALIFICATION_LOST')
        if self.state == 'RECOVERY':
            return self._recover(tick, r)
        if tick == 0:
            self.events.append(dict(event='FRESH_WELDED_PRE_PRIMARY_SAMPLE_NOT_LPF_INITIALIZER', tick=tick))
            return self._annotate(self._record(tick, r))
        if self.state == 'QUALIFY' and np.any(np.r_[self.x, self.v, self.acceleration]):
            raise RuntimeError('HF_LIFECYCLE_QUALIFY_AUTHORITY_LEAK')
        planned = (0. if self.epoch is None or tick < self.epoch else
                   gamma_schedule((tick-self.epoch)*self.parameters.dt, settings.ramp_duration_s)[0])
        ramp = self.epoch is not None and tick >= self.epoch
        segment_start = self.core.low is None
        old_gamma = self.core.gamma
        self.core.gamma = planned
        try:
            record = self.core.observe(tick, r, ramp)
        except BaseException:
            self.core.gamma = old_gamma
            raise
        if segment_start:
            self.generation += 1
        self._has_run, self.gamma = True, planned
        self._last_filtered_tick = self.last_valid_tick = tick
        if self.first_valid_tick is None:
            self.first_valid_tick = tick
        self.valid_count += 1
        self.ready = self.valid_count >= settings.qualify_samples
        if ramp:
            if self.activation_tick is None:
                self.activation_tick = tick
                self.events.append(dict(event='RAMP_BEGIN', tick=tick))
            self.state = 'ACTIVE' if planned == 1. else 'RAMP'
            if planned == 1. and self.active_tick is None:
                self.active_tick = tick
                self.events.append(dict(event='ACTIVE', tick=tick))
        else:
            self.state = 'QUALIFY'
        return self._annotate(record, lpf_ingested=True)


class FastFullBandAdmittanceController:
    """直接执行原 Primary/Observer/RBF 与快速 R1 节点；不经过实验类继承链。"""
    fast_mode = True

    @classmethod
    def attach(cls, runtime, parameters, *, r1_settings=DEFAULT_R1_SETTINGS):
        if runtime.offset != 0:
            raise ValueError('快速控制器必须从本次预抓取结束的初态创建')
        r1_settings.validate(parameters.dt)
        runtime.__class__ = cls
        runtime.branch = 'C_eef_admittance'
        runtime.lf_enabled, runtime.hf_enabled = False, True
        runtime.r1_settings = r1_settings
        runtime.hf_nodes = []
        for arm in range(2):
            # 六轴静态参数分别复制一次，两臂状态和参数均不共享可写内存。
            p = SimpleNamespace(**{k: v.copy() if isinstance(v, np.ndarray) else v
                                   for k, v in vars(parameters).items()})
            p.r1_settings = r1_settings  # 仅共享不可变配置，两臂可写虚拟状态仍独立。
            runtime.hf_nodes.append(FastLifecycleRecovery(FastFullBandCore(p), arm))
        # LF 始终关闭，保留原零参考合成的浮点运算顺序，无需创建 LF 控制器。
        runtime._zero = np.zeros(6)
        runtime._natural_hz = 2.5
        runtime._plot_data = mujoco.MjData(runtime.model)
        runtime._plot_observer = frozen.NominalWrenchEstimator(
            frozen.ROOT / frozen.RELATIVE_ESTIMATOR_MODEL_SOURCE)
        if NUMERIC_CORE_ENABLED:
            runtime.controller.__class__ = numeric.FixedShapePrimary
            runtime.wrench_estimator.__class__ = numeric.FixedShapeWrenchEstimator
            runtime._plot_observer.__class__ = numeric.FixedShapeWrenchEstimator
        runtime._last_plot_coordinate = None
        runtime._arm_caches = []
        if TICK_CACHE_ENABLED:
            for backend in runtime.bias.arms:
                cache = TickArmDynamicsCache(backend)
                backend.evaluate = cache.evaluate
                runtime._arm_caches.append(cache)
        for name in ('admittances', 'layers', 'wrench_smoothers', 'wrench_packets',
                     'force_disagreement_max', 'xi_disagreement_max', 'preload_closure_max',
                     'common_offset_max', 'last_force_coordinate', 'velocity_allow'):
            runtime.__dict__.pop(name, None)
        return runtime

    def _publish(self, poses, twists):
        tick = self.offset
        for arm in range(2):
            self.packets[arm] = frozen.MinimalEEFPacket(
                tick//frozen.COMM_PERIOD_TICKS, tick, float(self.data.time), arm,
                poses[arm], twists[arm])
        for arm in range(2):
            self.smoothers[arm].receive(self.packets[1-arm], tick)
        shared = self.estimator.estimate(poses, twists, float(self.data.time))
        self.shared_rotation = frozen.quat2mat(shared.object_pose_est[3:])
        packets = [QualificationPacketV2.decode(n.packet(tick).encode()) for n in self.hf_nodes]
        for arm, node in enumerate(self.hf_nodes):
            node.receive(packets[arm], packets[1-arm], tick)

    def step(self):
        tick = self.offset
        index = frozen.TAKEOVER_INDEX+tick
        if index >= len(self.schedule['time']):
            raise RuntimeError('task exceeded 36 s')
        setup, model, data = self.setup, self.model, self.data
        for cache in self._arm_caches:
            cache.begin_tick()
        poses, twists, jacobians, _ = frozen._local_measurements(setup, self.bias)
        nominal_bias = self.bias.evaluate(data)
        evaluations = []
        for arm, backend in enumerate(self.bias.arms):
            root = self.bias.root_ids[arm]
            evaluations.append(backend.evaluate(
                np.r_[data.xpos[root], data.xquat[root]],
                frozen._body_twist_world(model, data, root),
                data.qpos[self.bias.qpos[arm]], data.qvel[self.bias.dofs[arm]]))
        desired_pose = np.asarray(self.schedule['desired_pose'][index])
        desired_twist = np.asarray(self.schedule['desired_twist'][index])
        desired_acc = np.asarray(self.schedule['desired_acceleration'][index])
        phase = frozen.PHASE_NAMES[int(self.schedule['phase_id'][index])]
        contacts = self.wrench_estimator.estimate(model, data)
        if tick % frozen.COMM_PERIOD_TICKS == 0:
            self._publish(poses, twists)
        outputs, tau_p, tau_d = [], [], []
        for arm in range(2):
            peer = 1-arm
            view = self.smoothers[arm].sample(tick)
            paired_poses, paired_twists = np.empty((2, 7)), np.empty((2, 6))
            paired_poses[arm], paired_twists[arm] = poses[arm], twists[arm]
            paired_poses[peer], paired_twists[peer] = view.eef_pose_world, view.eef_twist_world
            estimate = self.estimator.estimate(paired_poses, paired_twists, float(data.time))
            output = self.controller.local(
                arm=arm, desired_object_pose=desired_pose, desired_object_twist=desired_twist,
                desired_object_acceleration=desired_acc, arm_evaluation=evaluations[arm],
                paired_eef_poses_world=paired_poses, paired_eef_twists_world=paired_twists,
                estimate=estimate, own_jacobian=jacobians[arm],
                own_bias_nominal=nominal_bias[6*arm:6*(arm+1)])
            desired = output['static_contact']+output['u_P']/np.sqrt(2)
            raw = contacts[arm]
            legal = bool(np.isfinite(raw).all()
                         and np.linalg.norm(raw[:3]) >= self.r1_settings.contact_min_force_n
                         and np.all(abs(raw) <= self.r1_settings.contact_max_wrench)
                         and phase in self.r1_settings.qualified_phases)
            now = float(data.time)
            node = self.hf_nodes[arm]
            node.context = dict(tick=tick,
                weld_valid=bool(data.eq_active[setup['equality_ids'][arm]]),
                measurement_valid=legal, numerical_valid=bool(np.isfinite(raw).all()),
                phase_qualified=abs(now-(8.5+tick*.001)) < self.r1_settings.observer_phase_tolerance_s,
                raw_sensor_time=now if tick == 0 else now-.001,
                nominal_compensation_time=now, desired=desired, contact=raw)
            node.observe(tick, raw-desired, True)
            outputs.append(output)
            tau_p.append(jacobians[arm].T @ (output['u_P']/frozen.SQRT2))
            tau_d.append(jacobians[arm].T @ (output['u_D']/frozen.SQRT2))

        if tick % frozen.COMM_PERIOD_TICKS == 0:
            # 仅为原预载图保留一次坐标运算，去掉双臂重复重建与闭合性审计。
            measured = np.asarray([np.r_[self.shared_rotation.T@w[:3],
                                          self.shared_rotation.T@w[3:]] for w in contacts])
            static = np.asarray([np.r_[self.shared_rotation.T@o['static_contact'][:3],
                                       self.shared_rotation.T@o['static_contact'][3:]] for o in outputs])
            coord = self.basis.wrench_transform_inverse@measured.reshape(12)
            target_coord = self.basis.wrench_transform_inverse@static.reshape(12)
            self._last_plot_coordinate = dict(
                e_internal=coord[6:]-target_coord[6:],
                desired_preload_body=(self.basis.internal@target_coord[6:]).reshape(2, 6))

        nominal_function = numeric.nominal_reference if NUMERIC_CORE_ENABLED else _nominal_eef_references
        zero_function = numeric.zero_reference if NUMERIC_CORE_ENABLED else compose_eef_references
        local_function = numeric.local_reference if NUMERIC_CORE_ENABLED else compose_local
        nominal_pose, nominal_twist, nominal_acc = nominal_function(
            desired_pose, desired_twist, desired_acc, np.asarray(self.calibration['grasps']))
        refs = zero_function(
            nominal_pose, nominal_twist, nominal_acc, frozen.quat2mat(desired_pose[3:]),
            desired_twist, desired_acc, self.basis.relative_motion,
            self._zero, self._zero, self._zero)
        for arm, node in enumerate(self.hf_nodes):
            if np.any(np.r_[node.x, node.v, node.acceleration]):
                refs['pose'][arm], refs['twist'][arm], refs['acceleration'][arm] = local_function(
                    refs['pose'][arm], refs['twist'][arm], refs['acceleration'][arm],
                    node.x, node.v, node.acceleration)
            output = outputs[arm]
            probe = output['v3_probe']
            execution = execute_incremental_arm_reference(
                nominal_pose[arm], nominal_twist[arm], nominal_acc[arm],
                refs['pose'][arm], refs['twist'][arm], refs['acceleration'][arm], probe['a_eef_self'],
                evaluations[arm].mass_qq, evaluations[arm].jacobian_q,
                evaluations[arm].frame_bias_acceleration,
                natural_hz=self._natural_hz, jacobian_damping=self.controller.v3.jacobian_damping)
            output['tau_static'] = output['tau_static']-probe['tau_self']+execution['tau_self']
            probe['qdd_star'] = execution['qdd_star']
        static_tau = np.concatenate([o['tau_static'] for o in outputs])
        applied = nominal_bias+static_tau+np.concatenate(tau_p)+np.concatenate(tau_d)+np.zeros(12)
        proposals = []
        for arm, local in enumerate(self.locals):
            root = self.bias.root_ids[arm]
            rotation = frozen.quat2mat(data.xquat[root]).T
            base = frozen._body_twist_world(model, data, root)
            proposals.append(local.propose(
                q=data.qpos[self.bias.qpos[arm]], dq=data.qvel[self.bias.dofs[arm]],
                qddot_star=outputs[arm]['v3_probe']['qdd_star'],
                base_twist=np.r_[rotation@base[:3], rotation@base[3:]],
                gravity=rotation@np.asarray(model.opt.gravity)))
        applied = applied+np.concatenate([p['tau_E'] for p in proposals])
        if np.max(abs(applied)) >= frozen.JOINT_TORQUE_LIMIT_NM:
            self.safety['torque_saturation'] = True
            raise RuntimeError('joint torque bound reached')
        limited = np.asarray(model.actuator_ctrllimited)[setup['arm_actuators']].astype(bool)
        limits = np.asarray(model.actuator_ctrlrange)[setup['arm_actuators']]
        if np.any(((applied < limits[:, 0]) | (applied > limits[:, 1])) & limited):
            self.safety['actuator_saturation'] = True
            raise RuntimeError('actuator control range reached')
        frozen._apply_frozen_plant_protocol(setup, index, np.asarray(self.schedule['mount_reference']))
        data.ctrl[setup['arm_actuators']] = applied
        # 这是原控制路径必要的 forward，保留其对普通下一步传感器缓存的影响。
        mujoco.mj_forward(model, data)
        # 原有限性保护包含物理约束 wrench；仍用原函数，不把它用作导纳反馈。
        physics = frozen._physics_sample(setup)
        if not data.eq_active[setup['equality_ids']].all():
            self.safety['weld'] = False
            raise RuntimeError('weld lost')
        if frozen._warning_count(data):
            self.safety['solver_warning'] = True
            raise RuntimeError('MuJoCo solver warning')
        if not np.isfinite(np.r_[data.qpos, data.qvel, data.qacc, applied,
                                physics['arm_wrenches'].reshape(-1)]).all():
            self.safety['finite'] = False
            raise RuntimeError('nonfinite state/control')
        for local, proposal in zip(self.locals, proposals):
            # 原 gate 的 finite/weld/torque 条件已在上面检查；原 power_saturated 恒为 False。
            local.update(proposal, proposal['s_E'], gate=True)
        object_pose = data.qpos[setup['object_qpos']:setup['object_qpos']+7].copy()
        row = dict(time=float(data.time), global_index=index,
            object_pose=object_pose, desired_pose=desired_pose.copy(),
            object_error=frozen._pose_error(desired_pose, object_pose),
            tau_applied=applied.copy(), applied_rate=(applied-self.previous)/frozen.CONTROL_DT,
            hf_applied_reference_pose=refs['pose'],
            lifecycle_state=np.array([STATES.index(n.state) for n in self.hf_nodes]),
            lifecycle_gamma=np.array([n.gamma for n in self.hf_nodes]),
            **self._last_plot_coordinate)
        for key in ('residual', 'force', 'x', 'v', 'acceleration'):
            row['hf_'+key] = np.asarray([n.last[key] for n in self.hf_nodes])
        mujoco.mj_step(model, data)
        self.previous, self.offset = applied.copy(), tick+1
        return row


class FastPlotRecorder:
    """复用固定 MjData/Observer 读取绘图量；不污染控制 Observer，不做物理积分。"""
    @staticmethod
    def sample(runtime):
        model, setup = runtime.model, runtime.setup
        scratch = runtime._plot_data
        mujoco.mj_copyData(scratch, model, runtime.data)
        mujoco.mj_forward(model, scratch)
        observer = runtime._plot_observer
        mujoco.mj_copyData(observer.data, observer.model, runtime.wrench_estimator.data)
        world = observer.estimate(model, scratch)
        body = setup['object_body']
        rotation = np.asarray(scratch.xmat[body]).reshape(3, 3)
        com = np.asarray(scratch.xipos[body])
        points = (rotation.T@(scratch.site_xpos[setup['site_ids']]-com).T).T
        grasp = np.hstack(grasp_blocks_from_points(np.zeros(3), points))
        raw_null = np.vstack((np.eye(6), -np.linalg.solve(grasp[:, 6:], grasp[:, :6])))
        factor = np.linalg.cholesky(raw_null.T@raw_null)
        null = np.linalg.solve(factor, raw_null.T).T
        projector = null@null.T
        contact = np.concatenate([np.r_[rotation.T@w[:3], rotation.T@w[3:]] for w in world])
        internal = projector@contact
        internal_world = np.concatenate([np.r_[rotation@w[:3], rotation@w[3:]]
                                         for w in internal.reshape(2, 6)])
        poses = []
        for site in setup['site_ids']:
            quat = Rotation.from_matrix(scratch.site_xmat[site].reshape(3, 3)).as_quat()
            poses.append(np.r_[scratch.site_xpos[site], quat[[3, 0, 1, 2]]])
        return dict(F_contact=contact, F_I_phys=internal, F_I_world=internal_world,
                    P_I=projector, actual_eef_pose_fresh=np.asarray(poses))

    @classmethod
    def step(cls, runtime):
        plot = cls.sample(runtime)
        row = runtime.step()
        row.update(plot)
        return row


def finish_plot_variables(arrays, well):
    """Common 势阱等纯绘图统计在本次仿真结束后批量计算。"""
    if not arrays:
        return arrays
    e = arrays['object_error']
    valid = np.isfinite(e).all(axis=1) & (np.abs(e) < well.h_C).all(axis=1)
    values = np.full(len(e), np.inf)
    values[valid] = np.sum((e[valid]/well.s_C)**2/(1-(e[valid]/well.h_C)**2), axis=1)
    arrays['V_C'] = values
    arrays['h_C_ratio'] = np.max(abs(e)/well.h_C, axis=1)
    return arrays
