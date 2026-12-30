from core6 import *
from model import Arm,Packet
from interface import capture
from developsuit.runtime import local_fullband_plant as f
from developsuit.controllers.a4_local_admittance import execute_local
from developsuit.g2g2_a4_n_arm.runtime import Runtime
from dataclasses import replace
alph=np.array([12,8,8,3,3,3])
class Local6:
 def __init__(self,r):
    m=r.model
    def ids(k):return [e[k] for e in r.entries]
    self.root_ids=ids('root');self.model=m;self.subtree_ids=ids('distal');self.eef_sites=ids('eef');self.wrench_sites=ids('sensor');self.equality_ids=ids('equality')
    self.local_joint_ids=[m.dof_jntid[i] for i in ids('local_dof')];self.sensors=list(zip(ids('force'),ids('torque')))
    self.models=[Arm(self,i) for i in range(r.n)]
    # Nominal initial lift, fixed design payload orientation is identity.
    self.sign=[]
    for i,e in enumerate(self.eef_sites):
        assert np.allclose(m.site_quat[e],[1,0,0,0])
        prod=r.data.xquat[m.site_bodyid[e]]@m.site_quat[ids('payload_site')[i]]
        assert abs(prod)>.9999
        self.sign.append(int(np.sign(prod)))
    self.collect(m,r.data,sample_time=8.5,sample_qpos=r.data.qpos,sample_qvel=r.data.qvel)
 def collect(self,m,d,*,sample_time,sample_qpos,sample_qvel):
    self.last_packets=[capture(self,m,d,i,sample_time,sample_qpos,sample_qvel,np.concatenate([f._sensor_data(m,d,s) for s in sensors])) for i,sensors in enumerate(self.sensors)]
 def sense(self,r,data):
    poses=[];twists=[];jac=[];evals=[];self.now=[]
    for i,a in enumerate(self.models):
        p=capture(self,r.model,data,i,data.time,data.qpos,data.qvel,None);self.now.append(p)
        pose,j=a.fk(p);e=r.bias.arms[i].evaluate(p.pose,p.twist,p.q[:6],p.dq[:6])
        poses.append(pose);jac.append(j);twists.append(e.eef_twist_world);evals.append(e)
    return np.array(poses),np.array(twists),np.array(jac),evals
 def estimate(self,packets):
    x=[]
    for a,p,n,s in zip(self.models,packets,self.now,self.sign):
        if p.timestamp==n.timestamp:
            assert p.timestamp==8.5
            p=replace(p,timestamp=p.timestamp-.001)
        w,_=a.observe(p,n);w[3:]*=-s;x.append(w)
    return np.array(x)
def secondary(r,res,fd,poses,jac):
 a=r.fb.tick(res,fd,poses,jac)
 j=a['after'].copy()
 if r.mode=='OPEN':j[:,:3]=j[:,:3].mean(0)
 if r.mode=='B3':j*=0
 u=mv(a['inverse'],j);add=mv(tr(jac),u).ravel()
 return dict(rawj=a['after'],j=j,add=add,trans=a['trans'],u=u,virt=a['end'],vAcc=a['acc'],mu=a['preInput'])
def configure(c,g):
 r,_,angles=load_runtime(scene,c)
 conf=js(H/'primary.json')
 for o,k in [(r.controller.v3,'NTSMC'),(r.controller.config,'primary_config')]:
    setattr(r.controller,'v3' if k=='NTSMC' else 'config',replace(o,**{a:np.array(b) if isinstance(b,list) else b for a,b in conf[k].items()}))
 assert r.controller.reach_filter_alpha==1-np.exp(-2*np.pi*3*.001)
 r.mode=g;r.fb=Feedback('V23',r.calibration['grasps']);r.fb.alpha=alph.copy()
 r.observer=r.acquisition=Local6(r)
 r.local_kinematics=lambda data:r.observer.sense(r,data)
 code=textwrap.dedent(inspect.getsource(Runtime.compute))
 code=code.replace('outputs=[]','views=[];outputs=[]').replace('outputs.append(out)','views.append(np.c_[pp,vv]);outputs.append(out)')
 code=code.replace('self.KP,self.KD','force_reference=False,feedback=True')
 code=code.replace('root_pose=np.array',"""secondary6=secondary(self,np.array([node.last['residual'] for node in self.hf_nodes]),np.array([o['desired_contact'] for o in outputs]),poses,jac)
 torque=torque+secondary6['add']
 root_pose=np.array""")
 code=code[:code.index(' for key in local[0]')]+''' row.update(secondary6,views=np.array(views),staticF=np.array([x['static_contact'] for x in outputs]),mass=np.array([e.mass_qq for e in evals]))
 for key in ['T_C','a_C_eq','V_o','a_C_self','T_C_dot','task_accel_reconstruction_residual']:
    row[key]=np.array([o['v3_probe'][key] for o in outputs])
 '''+code[code.index('self.last_candidate=row'):]
 space=Runtime.compute.__globals__.copy();space.update(execute_local=execute_local,secondary=secondary)
 exec(code,space);r.compute=space['compute'].__get__(r);r.code=code
 return r
if __name__=='__main__':
 for c in order:
    r=configure(c,'OPEN');print(c,r.observer.sign);s=schedule(c)
    for t in [8500,8501]:
        a=r.compute(*(s[k][t] for k in ['desired_pose','desired_twist','desired_acceleration']),t*.001)
        r.apply(a,s['mount_reference'][t]);print(mx(a['torque_requested']))
