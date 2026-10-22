"""Only the input selector differs from frozen InputAuthorityHF1.observe."""
from dataclasses import dataclass
import numpy as np
from developsuit.controllers.local_admittance_primitives import InputAuthorityHF1, candidate_audit
from developsuit.controllers.local_admittance_primitives import quintic, bridge_extrema

@dataclass
class FilteredInputHF1(InputAuthorityHF1):
    filter_mode:str='FULL'
    def selected_input(self,r,high):
        if self.filter_mode=='FULL':return r
        if self.filter_mode=='LOW':return self.low
        if self.filter_mode=='HIGH':return high
        raise RuntimeError('F0_INVALID_FROZEN_FILTER_MODE')

    def observe(self,tick,residual,enabled):
        """Only a six-component own-arm residual crosses this API."""
        p=self.parameters;r=np.asarray(residual,float)
        if r.shape!=(6,) or not np.all(np.isfinite(r)):raise RuntimeError('HF_LOCAL_INPUT_INVALID')
        if self.last_tick is not None and tick!=self.last_tick+1:raise RuntimeError('HF_FRESH_1KHZ_CADENCE')
        self.last_tick=tick
        if self.low is None:self.low=r.copy()
        else:self.low+=(1-np.exp(-2*np.pi*4*p.dt))*(r-self.low)
        high=r-self.low;force=self.gamma*p.input_sign*self.selected_input(r,high);oldx=self.x.copy();oldv=self.v.copy();olda=self.acceleration.copy()
        oldU,_=self.potential(oldx);oldE=.5*np.sum(p.M*oldv**2)+oldU
        position_hit=np.zeros(6,bool);velocity_hit=np.zeros(6,bool);projected=False
        if enabled:
            # Causal smooth input transition from last to current measured
            # sample over this virtual1ms update. No future sensor used.
            def rhs(t,state):
                x=state[:6];v=state[6:];_,g=self.potential(x);s=t/p.dt
                f=self.last_input+(3*s*s-2*s*s*s)*(force-self.last_input)
                return np.r_[v,(f-p.D*v-g)/p.M]
            state=np.r_[oldx,oldv];h=p.dt
            k1=rhs(0,state);k2=rhs(h/2,state+h*k1/2);k3=rhs(h/2,state+h*k2/2);k4=rhs(h,state+h*k3)
            raw=state+h*(k1+2*k2+2*k3+k4)/6
            x=raw[:6];v=raw[6:];velocity_hit=abs(v)>p.velocity;v=np.clip(v,-p.velocity,p.velocity)
            position_hit=abs(x)>p.displacement;x=np.clip(x,-p.displacement,p.displacement)
            outward=(abs(x)>=p.displacement)&(x*v>0);v[outward]=0
            _,grad=self.potential(x);a=(force-p.D*v-grad)/p.M
            a[(abs(x)>=p.displacement)&(x*a>0)]=0
            a[(abs(v)>=p.velocity)&(v*a>0)]=0
            projected=bool(np.any(position_hit|velocity_hit|outward))
            bridge=quintic(oldx,oldv,olda,x,v,a,h)
            self.candidate=candidate_audit(self,oldx,oldv,olda,raw,x,v,a,bridge,projected)
            # Only needed at projection; unprojected smooth ODE is RK4 and
            # derivative-consistent. At a boundary require a C2 bridge that
            # respects p/v throughout; otherwise terminate instead of jump.
            if projected:
                pm,vm=bridge_extrema(bridge,h)
                if np.any(pm>p.displacement*(1+64*np.finfo(float).eps)) or np.any(vm>p.velocity*(1+64*np.finfo(float).eps)):
                    raise RuntimeError('HF_BOUND_C2_BRIDGE_UNAVAILABLE')
            self.x=x;self.v=v;self.acceleration=a
        else:bridge=quintic(oldx,oldv,olda,self.x,self.v,self.acceleration,p.dt)
        self.last_input=force.copy();U,grad=self.potential(self.x);energy=.5*np.sum(p.M*self.v**2)+U
        power_in=float(force@self.v);power_damping=float(np.sum(p.D*self.v**2))
        self.last=dict(tick=tick,residual=r.copy(),low=self.low.copy(),high=high.copy(),force=force,
            x=self.x.copy(),v=self.v.copy(),acceleration=self.acceleration.copy(),potential=U,
            energy=float(energy),input_power=power_in,damping_power=power_damping,
            energy_balance_residual_J=float(energy-oldE-p.dt*(power_in-power_damping)),
            restoring=grad,position_hit=position_hit,velocity_hit=velocity_hit,projected=projected,
            bridge=bridge,enabled=enabled)
        return self.last
