"""本地 R1 资格、同步接管与有界 C2 恢复的参考实现。

The gamma-one dynamics are the frozen G1 InputAuthorityHF1.  This manager
adds qualification and reference recovery, never a plant or peer-1kHz input.
The execution clock advances during recovery; the core sample clock does not.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
import struct

import numpy as np

from developsuit.controllers.local_admittance_primitives import (
    InputAuthorityHF1, gamma_schedule, COMM,
)
from developsuit.controllers.local_admittance_primitives import (
    quintic, bridge_extrema,
)

VERSION = 'HF1_LIFECYCLE_RECONTACT_RECOVERY_V1'
STATES = ('INACTIVE', 'QUALIFY', 'RAMP', 'ACTIVE', 'RECOVERY')
RECOVERY_DURATION = .050
GUARD_EPS = 64 * np.finfo(float).eps


def derivative_extrema(coefficients, duration, derivative=0):
    """Analytic absolute component extrema, including all stationary points."""
    c = np.asarray(coefficients, float)
    result = []
    for j in range(c.shape[1]):
        d = np.polynomial.polynomial.polyder(c[:, j], derivative)
        stationary = np.polynomial.polynomial.polyder(d)
        roots = np.polynomial.polynomial.polyroots(stationary)
        points = np.r_[0., 1., [z.real for z in roots
                                if abs(z.imag) < 1e-10 and 0 < z.real < 1]]
        result.append(np.max(abs(np.polynomial.polynomial.polyval(points, d)))
                      / duration ** derivative)
    return np.asarray(result)


def bridge_audit(bridge, duration, parameters):
    pm, vm = bridge_extrema(bridge, duration)
    return dict(
        bridge=bridge.copy(), position_extrema=pm, velocity_extrema=vm,
        acceleration_extrema=derivative_extrema(bridge, duration, 2),
        jerk_extrema=derivative_extrema(bridge, duration, 3),
        position_margin=parameters.displacement - pm,
        velocity_margin=parameters.velocity - vm,
        full_interval_pv_feasible=bool(
            np.all(pm <= parameters.displacement * (1 + GUARD_EPS))
            and np.all(vm <= parameters.velocity * (1 + GUARD_EPS))),
    )


@dataclass(frozen=True)
class RecoveryBridge:
    """One fixed-duration polynomial, evaluated rather than replanned each ms."""
    coefficients: np.ndarray
    duration: float
    steps: int
    start_tick: int
    audit: dict

    @classmethod
    def plan(cls, core, tick, duration=RECOVERY_DURATION):
        p = core.parameters
        steps = round(duration / p.dt)
        if steps <= 0 or not np.isclose(steps * p.dt, duration, rtol=0, atol=1e-15):
            raise RuntimeError('HF_RECOVERY_DURATION_CLOCK_INVALID')
        c = quintic(core.x, core.v, core.acceleration,
                    np.zeros(6), np.zeros(6), np.zeros(6), duration)
        audit = bridge_audit(c, duration, p)
        if not np.all(np.isfinite(c)) or not audit['full_interval_pv_feasible']:
            raise RuntimeError('HF_RECOVERY_C2_BRIDGE_UNAVAILABLE')
        return cls(c, duration, steps, tick, audit)

    def evaluate(self, step):
        if not 0 <= step <= self.steps:
            raise RuntimeError('HF_RECOVERY_PHASE_INVALID')
        s = step / self.steps
        values = tuple(np.polynomial.polynomial.polyval(
            s, np.polynomial.polynomial.polyder(self.coefficients, d, axis=0))
            / self.duration ** d for d in range(4))
        if step == self.steps:
            # The polynomial's prescribed terminal conditions, evaluated exactly.
            return np.zeros(6), np.zeros(6), np.zeros(6), values[3]
        return values


@dataclass(frozen=True)
class QualificationPacketV2:
    version: int
    tick: int
    sender: int
    ready: bool
    sample_tick: int
    proposed_epoch: int
    state: int
    generation: int
    recovery_generation: int
    FORMAT = '!BIB?iiBII'

    def encode(self):
        return struct.pack(self.FORMAT, self.version, self.tick, self.sender,
                           self.ready, self.sample_tick, self.proposed_epoch,
                           self.state, self.generation, self.recovery_generation)

    @classmethod
    def decode(cls, value):
        return cls(*struct.unpack(cls.FORMAT, value))


@dataclass
class LifecycleRecovery:
    core: InputAuthorityHF1
    arm: int
    state: str = 'INACTIVE'
    gamma: float = 0.
    epoch: object = None
    active_tick: object = None
    activation_tick: object = None
    first_valid_tick: object = None
    last_valid_tick: object = None
    valid_count: int = 0
    ready: bool = False
    input_legal: bool = False
    execution_tick: object = None
    last_comm_tick: object = None
    comm_valid: bool = False
    generation: int = 0
    recovery_generation: int = 0
    recovery: object = None
    recovery_step: int = 0
    context: dict = field(default_factory=dict)
    events: list = field(default_factory=list)
    recovery_history: list = field(default_factory=list)
    segment_history: list = field(default_factory=list)
    epoch_history: list = field(default_factory=list)
    last: object = None
    failed_candidate: object = None
    last_preflight: object = None
    previous_residual: object = None
    previous_desired: object = None
    monitor: object = None
    _has_run: bool = False
    _last_filtered_tick: object = None
    _peer_recovery_generation: object = None
    _observer_time_origin: object = None

    @property
    def parameters(self): return self.core.parameters
    @property
    def x(self): return self.core.x
    @property
    def v(self): return self.core.v
    @property
    def acceleration(self): return self.core.acceleration
    @property
    def low(self): return self.core.low
    @property
    def last_tick(self): return self.core.last_tick
    @property
    def last_input(self): return self.core.last_input

    def packet(self, tick):
        if tick % COMM:
            raise RuntimeError('HF_LIFECYCLE_PACKET_OUTSIDE_COMM100')
        return QualificationPacketV2(
            2, tick, self.arm, self.ready,
            -1 if self.last_valid_tick is None else self.last_valid_tick,
            tick + COMM if self.ready and self.epoch is None else -1,
            STATES.index(self.state), self.generation, self.recovery_generation)

    def _comm_fault(self, tick, reason):
        self.comm_valid = False
        self.events.append(dict(event='COMM100_UNAVAILABLE', tick=tick, reason=reason))
        if self.state in ('RAMP', 'ACTIVE') or self.epoch is not None:
            self._enter_recovery(tick, reason)

    def receive(self, own, peer, tick):
        """Only this 100-Hz API consumes peer lifecycle information."""
        if tick % COMM:
            raise RuntimeError('HF_LIFECYCLE_PACKET_OUTSIDE_COMM100')
        if self.last_comm_tick is not None and tick <= self.last_comm_tick:
            raise RuntimeError('HF_LIFECYCLE_COMM100_CADENCE_INVALID')
        self.last_comm_tick = tick
        valid = (isinstance(own, QualificationPacketV2)
                 and isinstance(peer, QualificationPacketV2)
                 and own.tick == peer.tick == tick
                 and own.sender == self.arm and peer.sender == 1 - self.arm
                 and own.version == peer.version == 2
                 and 0 <= own.state < len(STATES)
                 and 0 <= peer.state < len(STATES))
        if not valid:
            self._comm_fault(tick, 'MISSING_STALE_OR_INVALID_PACKET')
            return
        fresh = ((not own.ready or own.sample_tick == tick - 1)
                 and (not peer.ready or peer.sample_tick == tick - 1))
        if not fresh:
            self._comm_fault(tick, 'STALE_QUALIFICATION_SAMPLE')
            return
        self.comm_valid = True
        peer_state = STATES[peer.state]
        changed = (self._peer_recovery_generation is not None
                   and peer.recovery_generation != self._peer_recovery_generation)
        self._peer_recovery_generation = peer.recovery_generation
        if self.state in ('RAMP', 'ACTIVE') or self.epoch is not None:
            if changed or not peer.ready or peer_state == 'RECOVERY':
                self._enter_recovery(tick, 'PEER_RECOVERY_OR_QUALIFICATION_LOST')
                return
        if self.state != 'QUALIFY' or self.epoch is not None:
            return
        if own.ready and peer.ready and self.ready:
            if (own.sample_tick != tick - 1 or peer.sample_tick != tick - 1
                    or own.proposed_epoch != peer.proposed_epoch
                    or own.proposed_epoch != tick + COMM):
                self._comm_fault(tick, 'EPOCH_MISMATCH')
                return
            self.epoch = tick + COMM
            self.epoch_history.append(self.epoch)
            self.events.append(dict(event='EPOCH_AGREED', tick=tick, epoch=self.epoch))

    def _enter_recovery(self, tick, reason):
        if self.state == 'RECOVERY':
            return
        # Validate the entire trajectory before changing any live state.
        recovery = RecoveryBridge.plan(self.core, tick)
        self.recovery = recovery
        self.recovery_step = 0
        self.state = 'RECOVERY'
        self.gamma = self.core.gamma = 0.
        self.ready = False
        self.valid_count = 0
        self.epoch = None
        self.activation_tick = self.active_tick = None
        self.recovery_generation += 1
        history = dict(tick=tick, reason=reason, generation=self.recovery_generation,
                       duration=recovery.duration, steps=recovery.steps,
                       start_x=self.x.copy(), start_v=self.v.copy(),
                       start_a=self.acceleration.copy(), **copy.deepcopy(recovery.audit))
        self.recovery_history.append(history)
        self.events.append(dict(event='RECOVERY_BEGIN', tick=tick, reason=reason,
                                recovery_generation=self.recovery_generation))

    def _record(self, tick, residual, bridge, legal, recovery=False):
        p = self.parameters
        U, restoring = self.core.potential(self.x)
        energy = float(.5 * np.sum(p.M * self.v ** 2) + U)
        low = np.full(6, np.nan) if self.low is None else self.low.copy()
        high = np.asarray(residual) - low if legal and not recovery else np.full(6, np.nan)
        r = dict(tick=tick, residual=np.asarray(residual).copy(), low=low, high=high,
                 force=np.zeros(6), x=self.x.copy(), v=self.v.copy(),
                 acceleration=self.acceleration.copy(), potential=U, energy=energy,
                 input_power=0., damping_power=float(np.sum(p.D * self.v ** 2)),
                 energy_balance_residual_J=np.nan, restoring=restoring,
                 position_hit=np.zeros(6, bool), velocity_hit=np.zeros(6, bool),
                 projected=False, bridge=bridge, enabled=False)
        return r

    def _annotate(self, record, lpf_ingested=False):
        record.update(lifecycle_state=self.state, gamma=self.gamma,
                      measurement_authority=self.gamma,
                      measurement_qualified=self.input_legal,
                      execution_tick=self.execution_tick, sample_tick=self.core.last_tick,
                      filter_generation=self.generation,
                      lpf_ingested=lpf_ingested,
                      recovery_generation=self.recovery_generation,
                      recovery_step=self.recovery_step,
                      recovery_reference_nonzero=bool(np.any(np.r_[self.x, self.v, self.acceleration])))
        self.last = self.core.last = record
        return record

    def _recover(self, tick, residual):
        oldx, oldv, olda = self.x.copy(), self.v.copy(), self.acceleration.copy()
        self.recovery_step += 1
        x, v, a, jerk = self.recovery.evaluate(self.recovery_step)
        bridge = quintic(oldx, oldv, olda, x, v, a, self.parameters.dt)
        audit = bridge_audit(bridge, self.parameters.dt, self.parameters)
        if not audit['full_interval_pv_feasible']:
            raise RuntimeError('HF_RECOVERY_C2_BRIDGE_UNAVAILABLE')
        self.core.x, self.core.v, self.core.acceleration = x, v, a
        self.last_preflight = audit
        record = self._record(tick, residual, bridge, False, recovery=True)
        record.update(recovery_jerk=jerk.copy(),
                      recovery_acceleration_extrema=self.recovery.audit['acceleration_extrema'].copy(),
                      recovery_jerk_extrema=self.recovery.audit['jerk_extrema'].copy(),
                      recovery_position_extrema=self.recovery.audit['position_extrema'].copy(),
                      recovery_velocity_extrema=self.recovery.audit['velocity_extrema'].copy())
        if self.recovery_step == self.recovery.steps:
            self.state = 'QUALIFY'
            # Only after the prescribed zero p/v/a endpoint, open a new causal
            # segment.  No recovery input has advanced the frozen filter.
            self.core.low = None
            self.core.last_input = np.zeros(6)
            self.core.last_tick = None
            self.last_valid_tick = self.first_valid_tick = None
            self.previous_residual = self.previous_desired = None
            self.events.append(dict(event='RECOVERY_ZERO_ENDPOINT', tick=tick,
                                    recovery_generation=self.recovery_generation))
        return self._annotate(record)

    def _validate(self, tick, residual):
        r = np.asarray(residual, float)
        if r.shape != (6,) or not np.all(np.isfinite(r)):
            raise RuntimeError('HF_LOCAL_INPUT_INVALID')
        if not self.context.get('numerical_valid', True):
            raise RuntimeError('HF_LIFECYCLE_NUMERICAL_INPUT_INVALID')
        for value in (self.x, self.v, self.acceleration, self.last_input, self.low):
            if value is not None and (np.asarray(value).shape != (6,)
                                      or not np.all(np.isfinite(value))):
                raise RuntimeError('HF_LIFECYCLE_CORE_NUMERICAL_INVALID')
        if 'contact' in self.context:
            contact = np.asarray(self.context['contact'], float)
            if contact.shape != (6,) or not np.isfinite(contact).all():
                raise RuntimeError('HF_LIFECYCLE_CONTACT_NUMERICAL_INVALID')
        if self.context.get('tick') != tick or not self.context.get('phase_qualified', False):
            raise RuntimeError('HF_LIFECYCLE_OBSERVER_PHASE_INVALID')
        # The formal observer uses a one-ms raw-sensor cache and current
        # nominal compensation.  Tick zero is its fresh-forward exception.
        raw_time = self.context.get('raw_sensor_time')
        nominal_time = self.context.get('nominal_compensation_time')
        origin = self._observer_time_origin
        if raw_time is not None or nominal_time is not None:
            times = [x for x in (raw_time, nominal_time) if x is not None]
            if any(np.asarray(x).shape != () or not np.isfinite(x) for x in times):
                raise RuntimeError('HF_LIFECYCLE_OBSERVER_PHASE_INVALID')
            if origin is None:
                origin = (float(nominal_time) - tick * self.parameters.dt
                          if nominal_time is not None else
                          float(raw_time) - max(0, tick - 1) * self.parameters.dt)
            expected_nominal = origin + tick * self.parameters.dt
            expected_raw = expected_nominal if tick == 0 else expected_nominal - self.parameters.dt
            if ((raw_time is not None and abs(raw_time - expected_raw) > 1e-9)
                    or (nominal_time is not None and abs(nominal_time - expected_nominal) > 1e-9)):
                raise RuntimeError('HF_LIFECYCLE_OBSERVER_PHASE_INVALID')
        if not self.context.get('weld_valid', False):
            if self._has_run or self.epoch is not None or np.any(np.r_[self.x, self.v, self.acceleration]):
                raise RuntimeError('HF_LIFECYCLE_ACTIVE_GRASP_VALIDITY_LOST')
            return r, False
        desired = np.asarray(self.context.get('desired'), float)
        if desired.shape != (6,) or not np.all(np.isfinite(desired)):
            raise RuntimeError('HF_LIFECYCLE_PRIMARY_WORKPOINT_INVALID')
        self._observer_time_origin = origin
        return r, True

    def observe(self, tick, residual, enabled):
        if self.execution_tick is not None and tick != self.execution_tick + 1:
            raise RuntimeError('HF_LIFECYCLE_EXECUTION_CADENCE_INVALID')
        if not enabled:
            if self.state in ('RAMP', 'ACTIVE', 'RECOVERY') or np.any(
                    np.r_[self.x, self.v, self.acceleration]):
                raise RuntimeError('HF_LIFECYCLE_LIVE_DISABLE_REQUIRES_RECOVERY')
            self.core.gamma = 1.
            record = self.core.observe(tick, residual, False)
            self.execution_tick = tick
            self.last = record
            return record
        r, welded = self._validate(tick, residual)
        # A missing receive call is detected only at the scheduled COMM tick.
        if tick % COMM == 0 and self.last_comm_tick != tick:
            self._comm_fault(tick, 'COMM100_PACKET_NOT_DELIVERED')
        self.execution_tick = tick
        self.input_legal = bool(self.context.get('measurement_valid', False)) and welded
        if not welded:
            self.state = 'INACTIVE'
            self.ready = False
            return self._annotate(self._record(tick, r, np.zeros((6, 6)), False))
        if self.state == 'INACTIVE':
            self.state = 'QUALIFY'
            self.events.append(dict(event='ENTER_QUALIFY', tick=tick))
        if not self.input_legal:
            self._enter_recovery(tick, 'OWN_MEASUREMENT_QUALIFICATION_LOST')
        if self.state == 'RECOVERY':
            return self._recover(tick, r)
        if tick == 0:
            self.events.append(dict(event='FRESH_WELDED_PRE_PRIMARY_SAMPLE_NOT_LPF_INITIALIZER', tick=tick))
            return self._annotate(self._record(tick, r, np.zeros((6, 6)), True))
        if self.state == 'QUALIFY' and np.any(np.r_[self.x, self.v, self.acceleration]):
            raise RuntimeError('HF_LIFECYCLE_QUALIFY_AUTHORITY_LEAK')
        desired = np.asarray(self.context['desired'], float)
        self.monitor = dict(
            delta_residual=np.zeros(6) if self.previous_residual is None else r - self.previous_residual,
            delta_desired=np.zeros(6) if self.previous_desired is None else desired - self.previous_desired)
        planned = 0. if self.epoch is None or tick < self.epoch else gamma_schedule(
            (tick - self.epoch) * self.parameters.dt)[0]
        ramp = self.epoch is not None and tick >= self.epoch
        trial = copy.deepcopy(self.core)
        trial.gamma = planned
        try:
            record = trial.observe(tick, r, ramp)
            if ramp:
                audit = bridge_audit(record['bridge'], self.parameters.dt, self.parameters)
                trial.candidate.update(audit)
                if not audit['full_interval_pv_feasible']:
                    raise RuntimeError('HF_BOUND_C2_BRIDGE_UNAVAILABLE')
        except RuntimeError:
            self.failed_candidate = copy.deepcopy(trial.candidate)
            if self.failed_candidate is not None:
                self.failed_candidate.update(tick=tick, planned_gamma=planned,
                                             desired=desired.copy(), residual=r.copy(),
                                             low=trial.low.copy())
            raise
        if self.core.low is None:
            self.generation += 1
            segment = dict(generation=self.generation, tick=tick,
                           previous_sample_tick=self._last_filtered_tick,
                           gap_ticks=None if self._last_filtered_tick is None
                           else tick - self._last_filtered_tick - 1)
            self.segment_history.append(segment)
            self.events.append(dict(event='CAUSAL_FILTER_SEGMENT_BEGIN', **segment))
        self.core = trial
        self._has_run = True
        self.gamma = planned
        self._last_filtered_tick = self.last_valid_tick = tick
        if self.first_valid_tick is None:
            self.first_valid_tick = tick
        self.valid_count += 1
        self.ready = self.valid_count >= COMM
        self.previous_residual, self.previous_desired = r.copy(), desired.copy()
        self.last_preflight = copy.deepcopy(trial.candidate) if ramp else None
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


# The integration harness may use the same constructor name as G1.
GradualTakeover = LifecycleRecovery
