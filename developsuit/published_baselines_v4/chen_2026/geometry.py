"""SO(3), rigid local object reconstruction and wrench duality; world [v,w]/[F,T]."""
import numpy as np
from scipy.spatial.transform import Rotation

def skew(x):
    a,b,c=np.asarray(x);return np.array([[0.,-c,b],[c,0.,-a],[-b,a,0.]])
def R(p):return Rotation.from_quat(np.asarray(p)[[4,5,6,3]]).as_matrix()
def quat(r):return Rotation.from_matrix(r).as_quat()[[3,0,1,2]]
def point(r):
    x=np.eye(6);x[:3,3:]=-skew(r);return x

def move(f,source,target):return point(np.asarray(source)-target).T@f

def left(phi):
    t=np.linalg.norm(phi);h=skew(phi)
    if t<1e-6:return np.eye(3)+h/2+h@h/6
    return np.eye(3)+(1-np.cos(t))/t**2*h+(t-np.sin(t))/t**3*h@h

def chart(p):
    phi=Rotation.from_matrix(R(p)).as_rotvec()
    if np.linalg.norm(phi)>np.pi-.02:raise RuntimeError('SO3 object chart branch boundary')
    return np.r_[p[:3],phi]

def pose(x):return np.r_[x[:3],quat(Rotation.from_rotvec(x[3:]).as_matrix())]

def A(x):
    a=np.eye(6);a[3:,3:]=left(x[3:]);return a

def Adot(x,dx):
    ep=1e-6;return (A(x+ep*dx)-A(x-ep*dx))/(2*ep)

def reconstruct(eef,twist,grasp):
    rotation=R(eef)@R(grasp).T
    radius=rotation@np.asarray(grasp)[:3]
    p=np.r_[eef[:3]-radius,quat(rotation)]
    jo=point(radius)
    vo=np.linalg.solve(jo,twist)
    x=chart(p);dx=np.linalg.solve(A(x),vo)
    return p,x,dx,jo

def object_dynamics(x,dx,nominal):
    rotation=R(pose(x));c=rotation@np.asarray(nominal['com_from_reference_object_m'])
    mass=float(nominal['mass_kg']);ic=rotation@np.asarray(nominal['inertia_com_object_kg_m2'])@rotation.T
    w=A(x)@dx;omega=w[3:];s=skew(c)
    m=np.block([[mass*np.eye(3),-mass*s],[mass*s,ic-mass*s@s]])
    f=mass*(np.cross(omega,np.cross(omega,c))-np.array([0.,0.,-9.81]))
    h=np.r_[f,np.cross(omega,ic@omega)+np.cross(c,f)]
    return m,h

def coupled_dynamics(i,local,grasp,nominal,old,dt):
    p,x,dx,jo=reconstruct(local['poses'][i],local['twists'][i],grasp)
    a=A(x);ad=Adot(x,dx);j=local['jacobians'][i]
    singular=np.linalg.svd(j,compute_uv=False)
    if singular[-1]<1e-5:raise RuntimeError('arm 6D Jacobian rank/conditioning rejected')
    drift=local['twists'][i]-j@local['dq'][i]
    jdot=np.zeros((6,6)) if old is None else (j-old['j'])/dt
    drift_dot=np.zeros(6) if old is None else (drift-old['drift'])/dt
    r=local['poses'][i,:3]-p[:3];rdot=np.cross((a@dx)[3:],r)
    jodot=np.zeros((6,6));jodot[:3,3:]=-skew(rdot)
    b=np.linalg.solve(j,jo@a)
    curvature=np.linalg.solve(j,jo@ad@dx+jodot@a@dx-jdot@local['dq'][i]-drift_dot)
    mass,hobj=object_dynamics(x,dx,nominal)
    wrench_map=j.T@np.linalg.inv(jo).T
    mbar=local['mass'][i]@b+.5*wrench_map@mass@a
    arm_curvature=local['mass'][i]@curvature
    # Object acceleration is A*xdd + Adot*dx. Arm curvature above accounts
    # for arm inertia only, so object chart curvature must appear here too.
    payload_bias=.5*wrench_map@(hobj+mass@ad@dx)
    hbar=local['bias'][i]+arm_curvature+payload_bias
    if np.linalg.svd(mbar,compute_uv=False)[-1]<1e-6:raise RuntimeError('coupled Mbar rank/conditioning rejected')
    saved=dict(j=j.copy(),drift=drift.copy())
    return dict(pose=p,x=x,dx=dx,jo=jo,A=a,J=j,B=b,Mbar=mbar,hbar=hbar,
                arm_bias=local['bias'][i].copy(),arm_curvature=arm_curvature,payload_bias=payload_bias,
                drift=drift,jdot=jdot,drift_dot=drift_dot,sigma_min=singular[-1],
                Mbar_sigma_min=np.linalg.svd(mbar,compute_uv=False)[-1],wrench_map=wrench_map),saved
