"""本地六维导纳数值原语：SO(3)合成、C2桥、冻结参数及非线性势能。

由已验证研究实现提取；不导入任何 demo、analysis 或 LF 实验代码。
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from scipy.spatial.transform import Rotation

RHO = .6
TA = .200
COMM = 10

def skew(v):
    x,y,z=v;return np.array([[0,-z,y],[z,0,-x],[-y,x,0]])


def so3_jacobian_and_rate(theta,rate):
    t=np.asarray(theta);d=np.asarray(rate);t2=t@t;dot=t@d;K=skew(t);Kd=skew(d)
    if t2<1e-6:
        A=.5-t2/24+t2*t2/720;B=1/6-t2/120+t2*t2/5040
        Ad=(-1/12+t2/180-t2*t2/6720)*dot;Bd=(-1/60+t2/1260-t2*t2/60480)*dot
    else:
        n=np.sqrt(t2);nd=dot/n
        A=(1-np.cos(n))/t2;B=(n-np.sin(n))/(n*t2)
        Ad=(n*np.sin(n)-2*(1-np.cos(n)))/n**3*nd
        Bd=(n*(1-np.cos(n))-3*(n-np.sin(n)))/n**4*nd
    return np.eye(3)+A*K+B*K@K,Ad*K+A*Kd+Bd*K@K+B*(Kd@K+K@Kd)


def compose_local(pose,twist,acceleration,x,v,a):
    """Fixed-world translation + exact left SO3 composition at same virtual phase."""
    p=np.asarray(pose).copy();w=np.asarray(twist).copy();ac=np.asarray(acceleration).copy()
    T=Rotation.from_rotvec(x[3:]);R=Rotation.from_quat(p[3:][[1,2,3,0]])
    J,Jd=so3_jacobian_and_rate(x[3:],v[3:]);omega=J@v[3:];carried=T.apply(w[3:])
    p[:3]+=x[:3];q=(T*R).as_quat();p[3:]=q[[3,0,1,2]]
    ac[:3]+=a[:3];ac[3:]=J@a[3:]+Jd@v[3:]+np.cross(omega,carried)+T.apply(ac[3:])
    w[:3]+=v[:3];w[3:]=omega+carried
    return p,w,ac


def quintic(x0,v0,a0,x1,v1,a1,dt=.001):
    """C2 endpoint bridge, coefficients in normalized interval time s∈[0,1]."""
    c=np.zeros((6,6));c[0]=x0;c[1]=dt*v0;c[2]=.5*dt*dt*a0
    rhs=np.array([x1-c[:3].sum(axis=0),dt*v1-c[1]-2*c[2],dt*dt*a1-2*c[2]])
    c[3:]=np.linalg.solve(np.array([[1,1,1],[3,4,5],[6,12,20]],float),rhs)
    return c


def bridge_extrema(c,dt=.001):
    pmax=[];vmax=[]
    for j in range(6):
        dc=np.polynomial.polynomial.polyder(c[:,j]);ddc=np.polynomial.polynomial.polyder(dc)
        def points(coeff):
            roots=np.polynomial.polynomial.polyroots(coeff)
            return np.r_[0.,1.,[r.real for r in roots if abs(r.imag)<1e-10 and 0<r.real<1]]
        pmax.append(np.max(abs(np.polynomial.polynomial.polyval(points(dc),c[:,j]))))
        vmax.append(np.max(abs(np.polynomial.polynomial.polyval(points(ddc),dc)))/dt)
    return np.asarray(pmax),np.asarray(vmax)


@dataclass
class HFParameters:
    wrench_scale: np.ndarray
    displacement: np.ndarray=field(default_factory=lambda:np.r_[np.full(3,40e-6),np.full(3,.2e-3)])
    input_sign: float=-1.
    dt: float=.001
    def __post_init__(self):
        s=np.asarray(self.wrench_scale,float)
        if s.shape!=(6,) or np.any(s<=0) or not np.all(np.isfinite(s)):raise ValueError('FROZEN_WRENCH_SCALE_INVALID')
        self.wrench_scale=s.copy();self.M=20*s/(self.displacement*(2*np.pi*20)**2)
        self.D=2*(2*np.pi*20)*self.M;self.k0=(2*np.pi*5)**2*self.M;self.ke=9*self.k0
        self.velocity=2*np.pi*20*self.displacement


@dataclass
class LocalHF1:
    parameters: HFParameters
    x: np.ndarray=field(default_factory=lambda:np.zeros(6))
    v: np.ndarray=field(default_factory=lambda:np.zeros(6))
    acceleration: np.ndarray=field(default_factory=lambda:np.zeros(6))
    low: object=None
    last_input: np.ndarray=field(default_factory=lambda:np.zeros(6))
    last_tick: object=None
    last: object=None

    def potential(self,x):
        p=self.parameters;over=np.maximum(0,abs(x)/p.displacement-RHO)/(1-RHO)
        U=.5*np.sum(p.k0*x*x)+np.sum(p.ke*p.displacement**2/4*over**4)
        grad=p.k0*x+p.ke*p.displacement/(1-RHO)*over**3*np.sign(x)
        return float(U),grad



def gamma_schedule(elapsed,duration=TA):
    s=float(np.clip(elapsed/duration,0,1))
    g=s**3*(10-15*s+6*s*s)
    gd=30*s*s*(1-s)**2/duration if 0<s<1 else 0.
    gdd=60*s*(1-s)*(1-2*s)/duration**2 if 0<s<1 else 0.
    return g,gd,gdd


def candidate_audit(node,oldx,oldv,olda,raw,x,v,a,bridge,projected):
    p=node.parameters;pm,vm=bridge_extrema(bridge,p.dt)
    eps=64*np.finfo(float).eps
    return dict(gamma=node.gamma,old_x=oldx.copy(),old_v=oldv.copy(),old_a=olda.copy(),raw_x=raw[:6].copy(),raw_v=raw[6:].copy(),
        endpoint_x=x.copy(),endpoint_v=v.copy(),endpoint_a=a.copy(),bridge=bridge.copy(),position_extrema=pm,velocity_extrema=vm,
        raw_position_outside=abs(raw[:6])>p.displacement,raw_velocity_outside=abs(raw[6:])>p.velocity,
        position_margin=p.displacement-pm,velocity_margin=p.velocity-vm,projected=projected,
        position_violation=pm>p.displacement*(1+eps),velocity_violation=vm>p.velocity*(1+eps),
        original_guard_feasible=bool(not projected or (np.all(pm<=p.displacement*(1+eps)) and np.all(vm<=p.velocity*(1+eps)))),
        full_interval_pv_feasible=bool(np.all(pm<=p.displacement*(1+eps)) and np.all(vm<=p.velocity*(1+eps))),
        start_position_error=bridge[0]-oldx,start_velocity_error=bridge[1]/p.dt-oldv,start_acceleration_error=2*bridge[2]/p.dt**2-olda,
        end_position_error=np.sum(bridge,axis=0)-x,
        end_velocity_error=np.arange(6)@bridge/p.dt-v,
        end_acceleration_error=(np.arange(6)*np.maximum(0,np.arange(6)-1))@bridge/p.dt**2-a)

@dataclass
class InputAuthorityHF1(LocalHF1):
    """FULL参考核心所需的输入权限状态；无高通控制路径。"""
    gamma: float = 1.
    candidate: object = None
