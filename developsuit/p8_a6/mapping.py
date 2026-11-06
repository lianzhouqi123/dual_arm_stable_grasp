"""Independent rigid-body verification; no production module is edited."""
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from developsuit.controllers.rbf_v3 import rigid_grasp_acceleration


def rotation(pose):
    return Rotation.from_quat(np.asarray(pose)[[4,5,6,3]]).as_matrix()


def corrected_grasp_acceleration(estimate, com_acceleration, com_twist, arm):
    """World classical COM acceleration -> EEF, with both rigid transport terms."""
    pose=np.asarray(estimate.object_pose_est)
    radius=pose[:3]+rotation(pose)@estimate.grasp_transforms[arm,:3]-estimate.payload_COM_est
    alpha=np.asarray(com_acceleration)[3:];omega=np.asarray(com_twist)[3:]
    return np.r_[np.asarray(com_acceleration)[:3]+np.cross(alpha,radius)
                 +np.cross(omega,np.cross(omega,radius)),alpha]


def mapping_tests():
    cases=[]
    R0=Rotation.from_euler('xyz',[.31,-.27,.43]).as_matrix()
    p0=np.array([.4,-.3,.7]);v0=np.array([.2,-.1,.05]);a0=np.array([.3,.12,-.2])
    com=np.array([.02,-.011,.008]);grasps=np.array([[.21,.08,.04],[-.19,-.1,-.02]])
    quaternion=Rotation.from_matrix(R0).as_quat()[[3,0,1,2]]
    estimate=SimpleNamespace(object_pose_est=np.r_[p0,quaternion],payload_COM_est=p0+R0@com,
                             grasp_transforms=np.c_[grasps,np.tile([1.,0,0,0],(2,1))])
    for label,omega,alpha in (
        ('zero_angular',np.zeros(3),np.zeros(3)),
        ('pure_angular_velocity',np.array([.7,-.4,.3]),np.zeros(3)),
        ('pure_angular_acceleration',np.zeros(3),np.array([.5,.8,-.6])),
        ('combined',np.array([.7,-.4,.3]),np.array([.5,.8,-.6]))):
        rc=R0@com
        vcom=v0+np.cross(omega,rc)
        acom=a0+np.cross(alpha,rc)+np.cross(omega,np.cross(omega,rc))
        for arm,g in enumerate(grasps):
            r=R0@g;rcom=R0@(g-com)
            ve=v0+np.cross(omega,r)
            ae=a0+np.cross(alpha,r)+np.cross(omega,np.cross(omega,r))
            ae_from_com=acom+np.cross(alpha,rcom)+np.cross(omega,np.cross(omega,rcom))
            old=rigid_grasp_acceleration(estimate,np.r_[acom,alpha],np.r_[vcom,omega],arm)
            old_if_origin=rigid_grasp_acceleration(estimate,np.r_[a0,alpha],np.r_[v0,omega],arm)
            new=corrected_grasp_acceleration(estimate,np.r_[acom,alpha],np.r_[vcom,omega],arm)
            finite=[]
            def position(t):
                return p0+t*v0+.5*t*t*a0+Rotation.from_rotvec(t*omega+.5*t*t*alpha).as_matrix()@R0@g
            for h in (1e-3,3e-4,1e-4):
                fdv=(position(h)-position(-h))/(2*h)
                fda=(position(h)-2*position(0)+position(-h))/h**2
                finite.append(dict(h_s=h,velocity_axis_error=fdv-ve,acceleration_axis_error=fda-ae))
            cases.append(dict(case=label,arm=arm,world_EEF_velocity=ve,world_EEF_acceleration=ae,
                COM_analytic_axis_error=ae_from_com-ae,current_COM_input_axis_error=old[:3]-ae,
                current_origin_input_axis_error=old_if_origin[:3]-ae,corrected_axis_error=new[:3]-ae,
                predicted_bug_axis_error=np.cross(alpha,rc)+np.cross(omega,np.cross(omega,rc)),finite_difference=finite))
    passed=all(np.max(abs(c['corrected_axis_error']))<1e-12 and
               np.max(abs(c['COM_analytic_axis_error']))<1e-12 and
               np.max(abs(c['current_origin_input_axis_error']))<1e-12 and
               np.max(abs(c['current_COM_input_axis_error']-c['predicted_bug_axis_error']))<1e-12 and
               np.max(abs(c['finite_difference'][1]['acceleration_axis_error']))<2e-7 and
               np.max(abs(c['finite_difference'][1]['velocity_axis_error']))<2e-7 for c in cases)
    return dict(classification='COM_MAPPING_BUG_CONFIRMED',passed=passed,cases=cases,
        semantics='T_C is H_C B_COM and Newton-Euler translational mass is COM mass; both a_o_star and a_o_self are COM classical accelerations. Desired trajectory is at O and its original EEF forward mapping is consistent.',
        change_scope='Only final rigid_grasp_acceleration radius: p_O+R*r_i-p_COM. No extra COM transport in desired_common_acceleration or nominal references.')
