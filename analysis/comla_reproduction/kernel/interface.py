import numpy as np,mujoco as mj
from model import Arm,Packet
from developsuit.runtime import local_fullband_plant as f
def capture(a,m,d,i,t,q,v,ft):
    root=a.root_ids[i];ids=a.local_joint_ids[i]
    jac=np.empty((6,m.nv))
    mj.mj_jac(m,d,jac[:3],jac[3:],d.xpos[root],root)
    return Packet(float(t),float(d.time),np.concatenate((d.xpos[root],d.xquat[root])),jac@v,q[a.model.jnt_qposadr[ids]],v[a.model.jnt_dofadr[ids]],ft)
def collect(a,m,d,**kw):
    packets=[]
    for i in range(2):
        ft=np.concatenate([f._sensor_data(m,d,s) for s in (a.force_ids[i],a.torque_ids[i])])
        packets.append(capture(a,m,d,i,kw['sample_time'],kw['sample_qpos'],kw['sample_qvel'],ft))
    a.last_packets=tuple(packets)
    return a.last_packets
class Local:
 def __init__(self,r):
    self.adapter=r.measurement_adapter;self.models=[Arm(self.adapter,i) for i in range(2)]
 def current(self,setup,bias):
    m,d=setup['model'],setup['data'];poses=[];twists=[];jac=[];self.now=[]
    for i,local in enumerate(self.models):
        p=capture(self.adapter,m,d,i,d.time,d.qpos,d.qvel,None);self.now.append(p)
        x,J=local.fk(p);poses.append(x);jac.append(J)
        twists.append(bias.arms[i].evaluate(p.pose,p.twist,p.q[:6],p.dq[:6]).eef_twist_world)
    return np.array(poses),np.array(twists),np.array(jac),np.hstack([p.dq[:6] for p in self.now])
 def estimate(self,packets):
    values=[k.observe(p,n) for k,p,n in zip(self.models,packets,self.now)]
    self.acc=np.array([v[1] for v in values])
    return np.array([v[0] for v in values])
