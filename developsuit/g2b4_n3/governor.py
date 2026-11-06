"""Causal, one-progress C2 reference feasibility governor for arbitrary n.

The safety predicate is evaluated AFTER the original nonlinear EEF mapping.
Every candidate is a modal Hermite quintic from the last emitted jet. A single
scalar blends its endpoint with a consistent quartic braking endpoint; neither
individual axes nor x/v/a are independently clipped. Feasible raw jets pass
through exactly. Search maximizes admissible progress, never a performance cost.
"""
import numpy as np
from developsuit.g2b2_n3.transition import certify
from developsuit.controllers.local_admittance_primitives import quintic


class ReferenceInfeasible(RuntimeError):pass


class CausalRelativeReferenceGovernor:
    def __init__(self,n,parameters,*,iterations=22,max_age_ticks=200):
        if n<2:raise ValueError('at least two arms')
        self.n=n;self.parameters=parameters;self.iterations=iterations;self.max_age_ticks=max_age_ticks
        self.last=np.zeros((3,n-1,6));self.last_local=np.zeros((n,3,6))
        self.tick=None;self.refresh_age_ticks=0;self.last_diagnostic=None

    def seed(self,modal,local,tick):
        self.last=np.asarray(modal).copy();self.last_local=np.asarray(local).copy();self.tick=int(tick)

    def sample(self,raw,tick,mapper):
        raw=np.asarray(raw);dt=self.parameters.dt
        if raw.shape!=(3,self.n-1,6) or not np.isfinite(raw).all():raise ValueError('invalid modal jet')
        if self.tick is not None and tick!=self.tick+1:raise RuntimeError('non-consecutive governor tick')
        previous=self.last.copy();previous_local=self.last_local.copy()
        def check(candidate):
            local=mapper(candidate)
            checks=[certify(previous_local[i],local[i],self.parameters) for i in range(self.n)]
            return all(c['passed'] for c in checks),local,checks
        raw_ok,raw_local,raw_checks=check(raw)
        # Quartic stopping position, obtained by solving v(T)=a(T)=0.
        # All modes and axes share the same normalized time and scalar lambda.
        brake=np.array([previous[0]+.5*dt*previous[1]+dt*dt*previous[2]/12,
            np.zeros_like(previous[1]),np.zeros_like(previous[2])])
        if raw_ok:
            output=raw.copy();local=raw_local;checks=raw_checks;progress=1.
        else:
            baseline_ok,baseline_local,baseline_checks=check(brake)
            if not baseline_ok:
                self.last_diagnostic=dict(raw=raw.copy(),previous=previous,brake=brake,
                    raw_checks=raw_checks,brake_checks=baseline_checks,reason='no certified quartic braking option')
                raise ReferenceInfeasible('no feasible braking baseline under unchanged EEF bounds')
            lo,hi=0.,1.;output=brake;local=baseline_local;checks=baseline_checks
            for _ in range(self.iterations):
                mid=.5*(lo+hi);candidate=brake+mid*(raw-brake)
                ok,loc,cert=check(candidate)
                if ok:lo=mid;output=candidate;local=loc;checks=cert
                else:hi=mid
            progress=lo
        age=0 if progress==1 else self.refresh_age_ticks+1
        diagnostic=dict(raw=raw.copy(),governed=output.copy(),previous=previous,previous_local=previous_local,
            local=local.copy(),raw_local=raw_local.copy(),progress=progress,active=progress<1.,
            exact_target_refresh_age_s=age*dt,raw_pass=raw_ok,
            raw_position_extrema=np.array([c['position'] for c in raw_checks]),
            raw_velocity_extrema=np.array([c['velocity'] for c in raw_checks]),
            position_extrema=np.array([c['position'] for c in checks]),
            velocity_extrema=np.array([c['velocity'] for c in checks]),
            modal_quintic=np.stack([quintic(*previous[:,mode],*output[:,mode],dt) for mode in range(self.n-1)],axis=1),
            reference_error=output-raw)
        self.last_diagnostic=diagnostic
        if age>self.max_age_ticks:raise ReferenceInfeasible('maximum exact-target refresh age exceeded; no indefinite reference freezing')
        if progress<1e-8:raise ReferenceInfeasible('no positive admissible reference progress')
        self.last=output.copy();self.last_local=local.copy();self.tick=int(tick);self.refresh_age_ticks=age
        return output
