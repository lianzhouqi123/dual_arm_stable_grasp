"""World COM displacement/log jets and exact inverse; local state remains EEF."""
import numpy as np
from scipy.spatial.transform import Rotation
from developsuit.controllers.local_admittance_primitives import skew,so3_jacobian_and_rate
from developsuit.controllers.relative_admittance_reference import jacobian_jet

def radius_jet(R,omega,alpha,rbody):
    r=R@rbody;rd=np.cross(omega,r);return np.array([r,rd,np.cross(alpha,r)+np.cross(omega,rd)])
def to_world_com(jet,R,omega,alpha,rbody):
    x,v,a=np.asarray(jet);Q=Rotation.from_rotvec(x[3:]).as_matrix();J,Jd=so3_jacobian_and_rate(x[3:],v[3:])
    w=J@v[3:];angular=J@a[3:]+Jd@v[3:];Qd=skew(w)@Q;Qdd=(skew(angular)+skew(w)@skew(w))@Q
    r,rd,rdd=radius_jet(R,omega,alpha,rbody);I=np.eye(3)
    return np.array([np.r_[x[:3]+(I-Q)@r,x[3:]],np.r_[v[:3]+(I-Q)@rd-Qd@r,v[3:]],
        np.r_[a[:3]+(I-Q)@rdd-2*Qd@rd-Qdd@r,a[3:]]])
def from_world_com(jet,R,omega,alpha,rbody):
    jet=np.asarray(jet);zero=jet.copy();zero[:,:3]=0;offset=to_world_com(zero,R,omega,alpha,rbody)
    local=jet.copy();local[:,:3]-=offset[:,:3];return local
def actual_world_com(pose,twist,nominal_pose,nominal_twist,R,omega,alpha,rbody):
    Q=Rotation.from_quat(pose[[4,5,6,3]])*Rotation.from_quat(nominal_pose[[4,5,6,3]]).inv();rho=Q.as_rotvec()
    rhod=np.linalg.solve(so3_jacobian_and_rate(rho,np.zeros(3))[0],twist[3:]-Q.apply(nominal_twist[3:]))
    jet=np.array([np.r_[pose[:3]-nominal_pose[:3],rho],np.r_[twist[:3]-nominal_twist[:3],rhod],np.zeros(6)])
    return to_world_com(jet,R,omega,alpha,rbody)[:2]
