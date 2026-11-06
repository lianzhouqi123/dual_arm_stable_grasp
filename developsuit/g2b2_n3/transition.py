"""C2 reference-interface homotopy confined to declared transition windows.

This is NOT R1, a force-input ramp, or a new admittance ODE. Raw HF dynamics
continue unchanged. Normal-interval output is bit-identical to the raw jet.
Every realized HF and REF1 reference bridge is independently checked.
"""
import numpy as np
from developsuit.controllers.local_admittance_primitives import quintic,bridge_extrema
from developsuit.controllers.c2_interval_bounds import _POSITION,_VELOCITY
from .common import DT,EVENTS,TRANSITION_DURATION


def fast_bounds(c,dt):
    dp=np.arange(1,6)[:,None]*c[1:]/dt
    return np.max(abs(_POSITION@c),axis=0),np.max(abs(_VELOCITY@dp),axis=0)


def certify(first,second,parameters):
    c=quintic(*first,*second,DT);p,v=fast_bounds(c,DT)
    if np.any(p>parameters.displacement*(1+1e-10)) or np.any(v>parameters.velocity*(1+1e-10)):
        p,v=bridge_extrema(c,DT)
    return dict(position=p,velocity=v,passed=bool(np.all(p<=parameters.displacement*(1+1e-10)) and np.all(v<=parameters.velocity*(1+1e-10))),coefficients=c)


def evaluate_poly(c,t,duration):
    s=t/duration;d=np.arange(6);dd=d*np.maximum(d-1,0)
    return np.array([np.array([s**k for k in range(6)])@c,
        np.array([0.]+[k*s**(k-1) for k in range(1,6)])@c/duration,
        np.array([0.,0.]+[k*(k-1)*s**(k-2) for k in range(2,6)])@c/duration**2])


class ReferenceTransition:
    def __init__(self,duration=TRANSITION_DURATION):
        self.duration=duration;self.last=None;self.event=None;self.anchor=None;self.previous_time=None

    def sample(self,time_s,raw):
        raw=np.asarray(raw);event=next((e for e in reversed(EVENTS) if e-1e-10<=time_s<e+self.duration-1e-10),None)
        if event is None:
            self.last=raw.copy();self.event=None;self.previous_time=time_s
            return raw.copy(),False
        if self.event!=event:
            previous=np.zeros((3,6)) if self.last is None else self.last.copy()
            # Anchor starts from the preceding actual interface endpoint.
            # Its polynomial comes to rest at that same position; all of its
            # x/v/a are included in the blend derivatives and bounds audit.
            self.anchor=quintic(*previous,previous[0],np.zeros(6),np.zeros(6),self.duration)
            self.event=event
        elapsed=max(0.,time_s-event);s=np.clip(elapsed/self.duration,0,1)
        w=s**3*(10-15*s+6*s*s)
        wd=30*s*s*(1-s)**2/self.duration
        wdd=60*s*(1-s)*(1-2*s)/self.duration**2
        anchor=evaluate_poly(self.anchor,elapsed,self.duration)
        out=np.array([(1-w)*anchor[0]+w*raw[0],
            (1-w)*anchor[1]+w*raw[1]+wd*(raw[0]-anchor[0]),
            (1-w)*anchor[2]+w*raw[2]+2*wd*(raw[1]-anchor[1])+wdd*(raw[0]-anchor[0])])
        self.last=out.copy();self.previous_time=time_s
        return out,True


class TransitionHF:
    def __init__(self,node):
        self.node=node;self.transition=ReferenceTransition();self.jet=np.array([node.x.copy(),node.v.copy(),node.acceleration.copy()])
        self.transition.last=self.jet.copy();self.time_s=8.5;self.active=False

    def __getattr__(self,name):
        node=self.__dict__.get('node')
        if node is None:raise AttributeError(name)
        return getattr(node,name)

    @property
    def x(self):return self.jet[0]
    @property
    def v(self):return self.jet[1]
    @property
    def acceleration(self):return self.jet[2]
    @property
    def context(self):return self.node.context
    @context.setter
    def context(self,value):self.node.context=value

    def observe(self,*args,**kwargs):
        value=self.node.observe(*args,**kwargs)
        self.jet,self.active=self.transition.sample(self.time_s,np.array([self.node.x,self.node.v,self.node.acceleration]))
        return value
