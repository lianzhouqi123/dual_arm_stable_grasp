"""Consistent SE(3) reference jets and causal 100 Hz common reconstruction."""
import math
import numpy as np
from developsuit.controllers.local_admittance_primitives import quintic

DT=.001
PERIOD=10


def skew(v):
    x,y,z=np.asarray(v)
    return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])


def jacobian_jet(theta,velocity,acceleration):
    """SO3 left J, dJ/dt and d2J/dt2 from a convergent matrix power jet.

    Virtual rotations are milliradians. Ten terms avoid small-angle trig
    cancellation; derivatives are analytic, with no future-state differences.
    """
    K,Kd,Kdd=map(skew,(theta,velocity,acceleration))
    P=np.eye(3);Pd=np.zeros((3,3));Pdd=Pd.copy()
    J=P.copy();Jd=Pd.copy();Jdd=Pd.copy()
    for n in range(1,11):
        P,Pd,Pdd=P@K,Pd@K+P@Kd,Pdd@K+2*Pd@Kd+P@Kdd
        den=math.factorial(n+1)
        J+=P/den;Jd+=Pd/den;Jdd+=Pdd/den
    return J,Jd,Jdd


def motion_jets(R,omega,alpha,r_body):
    """Adjoint jets: EEF log at moving nominal point -> nominal payload COM."""
    O,A=skew(omega),skew(alpha)
    Rt=R.T;Rtd=-Rt@O;Rtdd=Rt@(O@O-A)
    L=np.eye(6);L[:3,3:]=skew(r_body)
    Li=np.eye(6);Li[:3,3:]=-skew(r_body)
    def diag(a):
        b=np.zeros((6,6));b[:3,:3]=a;b[3:,3:]=a;return b
    transform=(L@diag(Rt),L@diag(Rtd),L@diag(Rtdd))
    Rdot=O@R;Rdd=(A+O@O)@R
    inverse=(diag(R)@Li,diag(Rdot)@Li,diag(Rdd)@Li)
    return transform,inverse


def to_common(x,v,a,transform):
    """Exact local spatial SE3 log plus consistent first/second derivatives."""
    J,Jd,Jdd=jacobian_jet(x[3:],v[3:],a[3:])
    rho=np.linalg.solve(J,x[:3])
    rhod=np.linalg.solve(J,v[:3]-Jd@rho)
    rhodd=np.linalg.solve(J,a[:3]-2*Jd@rhod-Jdd@rho)
    u=np.r_[rho,x[3:]];ud=np.r_[rhod,v[3:]];udd=np.r_[rhodd,a[3:]]
    T,Td,Tdd=transform
    return T@u,T@ud+Td@u,T@udd+2*Td@ud+Tdd@u


def from_common(z,zd,zdd,inverse):
    T,Td,Tdd=inverse
    u=T@z;ud=T@zd+Td@z;udd=T@zdd+2*Td@zd+Tdd@z
    J,Jd,Jdd=jacobian_jet(u[3:],ud[3:],udd[3:])
    return (np.r_[J@u[:3],u[3:]],
            np.r_[Jd@u[:3]+J@ud[:3],ud[3:]],
            np.r_[Jdd@u[:3]+2*Jd@ud[:3]+J@udd[:3],udd[3:]])


class CommonPredictor:
    """Identical causal C2 reconstruction at both arms, updated only at 100Hz.

    Each packet gives z/z'/z'' in the co-moving nominal payload frame. New
    packets bridge from the current jet to a 10ms extrapolation of that packet.
    No plant or peer values after the packet timestamp are used.
    """
    def __init__(self):self.epoch=None;self.coefficients=None

    def sample(self,tick):
        if self.epoch is None:raise RuntimeError('missing shared reference epoch')
        s=(tick-self.epoch)/PERIOD;T=PERIOD*DT
        if not (-1e-12<=s<=1+1e-12):raise RuntimeError('stale/future common packet')
        c=self.coefficients
        x=sum(c[n]*s**n for n in range(6))
        v=sum(n*c[n]*s**(n-1) for n in range(1,6))/T
        a=sum(n*(n-1)*c[n]*s**(n-2) for n in range(2,6))/T**2
        return x,v,a

    def receive(self,tick,z,v,a):
        if tick%PERIOD:raise RuntimeError('D communication must be 100Hz')
        T=PERIOD*DT
        if self.epoch is None:
            c=np.zeros((6,6));c[0]=z;c[1]=T*v;c[2]=.5*T*T*a
        else:
            if tick-self.epoch!=PERIOD:raise RuntimeError('D shared epochs not contiguous')
            x0,v0,a0=self.sample(tick)
            c=quintic(x0,v0,a0,z+T*v+.5*T*T*a,v+T*a,a,T)
        self.epoch=tick;self.coefficients=c


def acceleration_to_shared(a_eef,p_eef,R_shared,p_shared):
    """Transport an acceleration CONTRIBUTION, holding actual velocity fixed.

    Centripetal/connection terms belong to the unchanged full nominal motion;
    they cancel in this linear acceleration contribution difference.
    """
    d=p_shared-p_eef
    return np.r_[R_shared.T@(a_eef[:3]+np.cross(a_eef[3:],d)),R_shared.T@a_eef[3:]]


def acceleration_from_shared(a_body,p_eef,R_shared,p_shared):
    alpha=R_shared@a_body[3:];linear=R_shared@a_body[:3]
    return np.r_[linear+np.cross(alpha,p_eef-p_shared),alpha]
