"""Finite relative feedback in nominal COM log coordinates, 100 Hz packets."""
import numpy as np
from scipy.spatial.transform import Rotation
from developsuit.controllers.local_admittance_primitives import compose_local
from developsuit.p8_a5.kinematics import motion_jets,to_common,from_common,jacobian_jet

SQRT2=np.sqrt(2.)


def actual_departure(pose,twist,nominal_pose,nominal_twist,transform):
    """Log/derivative of actual EEF departure, transported to nominal COM.

    A rigid motion shared by both grasp points gives exactly the same log at
    both arms, even during a large common orientation tracking error.
    """
    Q=Rotation.from_quat(pose[[4,5,6,3]])*Rotation.from_quat(nominal_pose[[4,5,6,3]]).inv()
    theta=Q.as_rotvec()
    theta_dot=np.linalg.solve(jacobian_jet(theta,np.zeros(3),np.zeros(3))[0],
                             twist[3:]-Q.apply(nominal_twist[3:]))
    x=np.r_[pose[:3]-nominal_pose[:3],theta]
    xd=np.r_[twist[:3]-nominal_twist[:3],theta_dot]
    z,zd,_=to_common(x,xd,np.zeros(6),transform)
    return np.asarray([z,zd])


class RelativeReference:
    """One predeclared candidate; no gains fitted to rollout results.

    Every 10 ms both arms exchange own reference log jet and own measured
    departure log/velocity. Shared relative quantities are causally predicted
    inside the interval. Each 1 kHz execution recomputes current nominal frame
    transports and a finite acceleration feedback. No current peer is read.
    """
    def __init__(self,grasps,com,hz=2.5):
        self.grasps=np.asarray(grasps);self.com=np.asarray(com);self.omega=2*np.pi*hz
        self.epoch=None;self.ref=None;self.actual=None;self.packet=None

    def receive(self,tick,nominal_poses,nominal_twists,nodes,poses,twists,R,omega,alpha):
        if tick%10:raise RuntimeError('relative exchange outside 100Hz epoch')
        refs=[];actual=[]
        for arm in range(2):
            T,_=motion_jets(R,omega,alpha,self.grasps[arm,:3]-self.com)
            n=nodes[arm]
            refs.append(to_common(n.x,n.v,n.acceleration,T))
            actual.append(actual_departure(poses[arm],twists[arm],nominal_poses[arm],nominal_twists[arm],T))
        self.packet=dict(tick=tick,ref=np.asarray(refs),actual=np.asarray(actual))
        self.epoch=tick
        self.ref=(self.packet['ref'][0]-self.packet['ref'][1])/SQRT2
        self.actual=(self.packet['actual'][0]-self.packet['actual'][1])/SQRT2

    def sample(self,tick,nominal_poses,nominal_twists,nominal_acc,R,omega,alpha):
        if self.epoch is None or not 0<=tick-self.epoch<10:raise RuntimeError('missing/future/stale relative packet')
        age=(tick-self.epoch)*.001
        z,v,a=self.ref
        ref=np.asarray([z+age*v+.5*age**2*a,v+age*a,a])
        actual=np.asarray([self.actual[0]+age*self.actual[1],self.actual[1]])
        error=ref[:2]-actual
        feedback=2*self.omega*error[1]+self.omega**2*error[0]
        references=[];raw=[]
        for arm,sign in enumerate((1.,-1.)):
            _,Ti=motion_jets(R,omega,alpha,self.grasps[arm,:3]-self.com)
            xva=from_common(*(sign*ref/SQRT2),Ti)
            references.append(compose_local(nominal_poses[arm],nominal_twists[arm],nominal_acc[arm],*xva))
            controlled=ref.copy();controlled[2]+=feedback
            cxva=from_common(*(sign*controlled/SQRT2),Ti)
            controlled_reference=compose_local(nominal_poses[arm],nominal_twists[arm],nominal_acc[arm],*cxva)
            raw.append(controlled_reference[2]-nominal_acc[arm])
        raw=np.asarray(raw)
        # H_C is the frozen Primary definition. Give all Common acceleration
        # responsibility to Primary, including geometric nonlinear remainders.
        correction=raw-raw.mean(axis=0)
        return dict(pose=np.asarray([r[0] for r in references]),twist=np.asarray([r[1] for r in references]),
            acceleration=np.asarray([r[2] for r in references]),correction=correction,
            relative_reference_jet=ref,relative_actual_jet=actual,relative_error_jet=error,
            relative_feedback=feedback,preprojection_correction=raw,age_s=age)

    def state(self):
        return dict(epoch=self.epoch,ref=self.ref,actual=self.actual,packet=self.packet)
