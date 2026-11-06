"""Strict linear M/D/K, power-dual ZOH input and exact local SO(3) jets."""
import numpy as np
from scipy.spatial.transform import Rotation
from developsuit.controllers.local_admittance_primitives import so3_jacobian_and_rate,compose_local
from .common import DT

def jacobian(x):
 J=np.eye(6);J[3:,3:]=so3_jacobian_and_rate(x[3:],np.zeros(3))[0];return J

class LinearAdmittance:
 def __init__(self,cfg):
  self.M=np.array(cfg['A4']['M']);self.D=np.array(cfg['A4']['D']);self.K=np.array(cfg['A4']['K'])
  self.x=np.zeros(6);self.v=np.zeros(6);self.acceleration=np.zeros(6);self.last_tick=None;self.last=None
 def rhs(self,state,residual):
  x,v=state[:6],state[6:];drive=-jacobian(x).T@residual
  return np.r_[v,(drive-self.D*v-self.K*x)/self.M]
 def observe(self,tick,residual):
  if self.last_tick is not None and tick!=self.last_tick+1:raise RuntimeError('A4_LOCAL_1KHZ_CADENCE')
  state=np.r_[self.x,self.v];h=DT;r=np.asarray(residual)
  if not np.isfinite(r).all():raise RuntimeError('NONFINITE_OBSERVER_RESIDUAL')
  k1=self.rhs(state,r);k2=self.rhs(state+h*k1/2,r);k3=self.rhs(state+h*k2/2,r);k4=self.rhs(state+h*k3,r)
  new=state+h*(k1+2*k2+2*k3+k4)/6
  if not np.isfinite(new).all():raise RuntimeError('NONFINITE_A4_STATE')
  self.x=new[:6].copy();self.v=new[6:].copy();self.acceleration=self.rhs(new,r)[6:];self.last_tick=tick
  drive=-jacobian(self.x).T@r
  self.last=dict(residual=r.copy(),force=drive,ODE_residual=self.M*self.acceleration+self.D*self.v+self.K*self.x-drive)
  return self.last

def execute_local(node,nominal_pose,nominal_twist,nominal_acc,actual_pose,actual_twist,KP,KD):
 Q=Rotation.from_quat(actual_pose[[4,5,6,3]])*Rotation.from_quat(nominal_pose[[4,5,6,3]]).inv()
 theta=Q.as_rotvec();Jactual=so3_jacobian_and_rate(theta,np.zeros(3))[0]
 actual=np.r_[actual_pose[:3]-nominal_pose[:3],theta]
 actual_v=np.r_[actual_twist[:3]-nominal_twist[:3],np.linalg.solve(Jactual,actual_twist[3:]-Q.apply(nominal_twist[3:]))]
 position_feedback=KP*(node.x-actual);velocity_feedback=KD*(node.v-actual_v)
 control_acc=node.acceleration+position_feedback+velocity_feedback
 reference=compose_local(nominal_pose,nominal_twist,nominal_acc,node.x,node.v,node.acceleration)
 controlled=compose_local(nominal_pose,nominal_twist,nominal_acc,node.x,node.v,control_acc)
 delta=controlled[2]-nominal_acc
 return dict(pose=reference[0],twist=reference[1],acceleration=reference[2],control_acceleration=controlled[2],
  local_actual=actual,local_actual_velocity=actual_v,position_feedback=position_feedback,velocity_feedback=velocity_feedback,
  correction=delta,local_feedback=position_feedback+velocity_feedback,
  physical_feedback=controlled[2]-reference[2],physical_feedforward=reference[2]-nominal_acc)
