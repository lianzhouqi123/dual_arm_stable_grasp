"""本地全频带导纳的逐运行R1配置；不修改冻结实验模块的全局参数。"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class R1Settings:
    # 总开关只控制资格/同步接管/恢复，C2连续区间检查独立控制。
    enabled: bool = True
    c2_checks_enabled: bool = True
    qualify_samples: int = 10
    ramp_duration_s: float = .200
    recovery_duration_s: float = .050
    contact_min_force_n: float = .05
    contact_max_wrench: tuple = (50.,50.,50.,5.,5.,5.)
    qualified_phases: tuple = ('weld_hold','lift','final_hold','circle',
                               'compliance_release','disturbance','recovery')
    observer_phase_tolerance_s: float = 1e-9
    c2_relative_tolerance: float = 64*np.finfo(float).eps
    recovery_clock_tolerance_s: float = 1e-15

    def validate(self, dt):
        if type(self.enabled) is not bool or type(self.c2_checks_enabled) is not bool:
            raise ValueError('R1开关必须是bool')
        if isinstance(self.qualify_samples, bool) or not isinstance(self.qualify_samples, int) or self.qualify_samples < 1:
            raise ValueError('R1资格样本数必须是正整数')
        positive=(dt,self.ramp_duration_s,self.recovery_duration_s,
                  self.observer_phase_tolerance_s,self.recovery_clock_tolerance_s)
        if any(not np.isfinite(x) or x<=0 for x in positive):
            raise ValueError('R1时长及时间容差必须为有限正数')
        if not np.isfinite(self.c2_relative_tolerance) or self.c2_relative_tolerance<0:
            raise ValueError('C2相对容差必须为有限非负数')
        if not np.isfinite(self.contact_min_force_n) or self.contact_min_force_n<0:
            raise ValueError('R1接触力下限必须为有限非负数')
        limits=np.asarray(self.contact_max_wrench,float)
        if limits.shape!=(6,) or not np.isfinite(limits).all() or np.any(limits<=0):
            raise ValueError('R1接触wrench上限必须是六维有限正数')
        if not isinstance(self.qualified_phases,tuple) or not self.qualified_phases or any(not isinstance(s,str) for s in self.qualified_phases):
            raise ValueError('R1允许阶段必须为非空字符串元组')
        steps=round(self.recovery_duration_s/dt)
        if steps<1 or not np.isclose(steps*dt,self.recovery_duration_s,rtol=0,atol=self.recovery_clock_tolerance_s):
            raise ValueError('R1恢复时长必须对应整数个控制步')
        return self


DEFAULT_R1_SETTINGS = R1Settings()


def settings_for(parameters):
    return getattr(parameters,'r1_settings',DEFAULT_R1_SETTINGS)


def validate_with_phase_tolerance(node,tick,residual,tolerance):
    """冻结_validate的同顺序检查，仅将原1e-9时间容差变为实例配置。

    默认容差仍直接使用原实现；此函数只服务显式修改容差的运行。
    """
    r=np.asarray(residual,float)
    if r.shape!=(6,) or not np.all(np.isfinite(r)):
        raise RuntimeError('HF_LOCAL_INPUT_INVALID')
    if not node.context.get('numerical_valid',True):
        raise RuntimeError('HF_LIFECYCLE_NUMERICAL_INPUT_INVALID')
    for value in (node.x,node.v,node.acceleration,node.last_input,node.low):
        if value is not None and (np.asarray(value).shape!=(6,) or not np.all(np.isfinite(value))):
            raise RuntimeError('HF_LIFECYCLE_CORE_NUMERICAL_INVALID')
    if 'contact' in node.context:
        contact=np.asarray(node.context['contact'],float)
        if contact.shape!=(6,) or not np.isfinite(contact).all():
            raise RuntimeError('HF_LIFECYCLE_CONTACT_NUMERICAL_INVALID')
    if node.context.get('tick')!=tick or not node.context.get('phase_qualified',False):
        raise RuntimeError('HF_LIFECYCLE_OBSERVER_PHASE_INVALID')
    raw_time=node.context.get('raw_sensor_time')
    nominal_time=node.context.get('nominal_compensation_time')
    origin=node._observer_time_origin
    if raw_time is not None or nominal_time is not None:
        times=[x for x in (raw_time,nominal_time) if x is not None]
        if any(np.asarray(x).shape!=() or not np.isfinite(x) for x in times):
            raise RuntimeError('HF_LIFECYCLE_OBSERVER_PHASE_INVALID')
        if origin is None:
            origin=(float(nominal_time)-tick*node.parameters.dt if nominal_time is not None
                    else float(raw_time)-max(0,tick-1)*node.parameters.dt)
        expected_nominal=origin+tick*node.parameters.dt
        expected_raw=expected_nominal if tick==0 else expected_nominal-node.parameters.dt
        if ((raw_time is not None and abs(raw_time-expected_raw)>tolerance)
                or (nominal_time is not None and abs(nominal_time-expected_nominal)>tolerance)):
            raise RuntimeError('HF_LIFECYCLE_OBSERVER_PHASE_INVALID')
    if not node.context.get('weld_valid',False):
        if node._has_run or node.epoch is not None or np.any(np.r_[node.x,node.v,node.acceleration]):
            raise RuntimeError('HF_LIFECYCLE_ACTIVE_GRASP_VALIDITY_LOST')
        return r,False
    desired=np.asarray(node.context.get('desired'),float)
    if desired.shape!=(6,) or not np.all(np.isfinite(desired)):
        raise RuntimeError('HF_LIFECYCLE_PRIMARY_WORKPOINT_INVALID')
    node._observer_time_origin=origin
    return r,True
