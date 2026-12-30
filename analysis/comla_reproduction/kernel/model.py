"""Arm-local information interface. Only nominal one-arm objects survive construction."""
from dataclasses import dataclass
import numpy as np,mujoco as mj
from developsuit.runtime.local_observer_kinematics import LocalCausalReconstruction
from developsuit.runtime import local_fullband_plant as f
@dataclass(frozen=True,slots=True)
class Packet:
    timestamp:float
    sample_available_time:float
    pose:np.ndarray
    twist:np.ndarray
    q:np.ndarray
    dq:np.ndarray
    sensor_wrench:np.ndarray

def state(m,d,p):
    d.qpos[:7]=p.pose;d.qpos[7:]=p.q
    r=np.empty(9);mj.mju_quat2Mat(r,p.pose[3:]);r=r.reshape(3,3)
    d.qvel[:3]=p.twist[:3];d.qvel[3:6]=r.T@p.twist[3:];d.qvel[6:]=p.dq
    mj.mj_kinematics(m,d);mj.mj_comPos(m,d);mj.mj_comVel(m,d)
    return r
class Arm:
 def __init__(self,a,i):
    n=a.model;root=a.root_ids[i];ids=a.subtree_ids[i]
    local=LocalCausalReconstruction(n,root,ids)
    self.m=local.model;self.d=local.data;self.ids=np.asarray(local.distal_ids)
    self.mass=n.body_mass[ids,None].copy();self.I=n.body_inertia[ids].copy()
    e=a.eef_sites[i];s=a.wrench_sites[i];eq=a.equality_ids[i]
    assert n.eq_obj1id[eq]==e and n.site_bodyid[e]==n.site_bodyid[s]==ids[0]
    assert np.all(n.site_quat[[s,e]]==[1,0,0,0]) and not n.site_pos[s].any()
    self.offset=n.site_pos[e].copy();self.scale=n.eq_data[eq,10]
    self.grasp=n.site_quat[n.eq_obj2id[eq]].copy()
    self.d0=self.ids[0];self.jac=np.empty((6,self.m.nv))
    assert self.m.nv==18 and np.allclose(self.mass.ravel(),self.m.body_mass[self.ids])
 def fk(self,p):
    m,d=self.m,self.d;state(m,d,p);j=self.d0;R=d.xmat[j].reshape(3,3)
    point=d.xpos[j]+R@self.offset
    mj.mj_jac(m,d,self.jac[:3],self.jac[3:],point,j)
    return np.concatenate((point,f.mat2quat(R))),self.jac[:,6:12].copy()
 def observe(self,p,now):
    # The completed interval p has both endpoints available when now is sampled.
    assert abs(now.timestamp-p.timestamp-.001)<1e-8 and p.sample_available_time<=now.timestamp+1e-8
    m,d=self.m,self.d;R=state(m,d,p)
    d.qacc[:3]=(now.twist[:3]-p.twist[:3])*1000
    d.qacc[3:6]=R.T@(now.twist[3:]-p.twist[3:])*1000
    d.qacc[6:]=(now.dq-p.dq)*1000
    mj.mj_rnePostConstraint(m,d)
    acc=np.empty((len(self.ids),6))
    for k,b in enumerate(self.ids):mj.mj_objectAcceleration(m,d,mj.mjtObj.mjOBJ_BODY,b,acc[k],0)
    idx=self.ids;w=d.cvel[idx,:3];rot=d.ximat[idx].reshape(-1,3,3)
    sensor=d.xpos[self.d0];G=d.xmat[self.d0].reshape(3,3);offset=G@self.offset;point=sensor+offset
    F=self.mass*acc[:,3:]
    inertia=(rot*self.I[:,None,:])@rot.transpose(0,2,1)
    mu=(inertia@acc[:,:3,None])[...,0]+np.cross(w,(inertia@w[...,None])[...,0])+np.cross(d.xipos[idx]-point,F)
    force=G@p.sensor_wrench[:3]
    raw=G@p.sensor_wrench[3:]-np.cross(offset,force)-mu.sum(0)
    # Nominal site lifts on the design grasp branch are opposite for both arms.
    result=np.concatenate((force-F.sum(0),-.5*self.scale*(G@raw)))
    return result,acc
