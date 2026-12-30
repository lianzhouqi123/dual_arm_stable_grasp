import port as p, numpy as np,mujoco as mj,copy,sys,scipy.linalg as la,os,traceback
from dataclasses import replace
from pathlib import Path
from common7 import q7
r=p.rt;d=r.data;m=r.model;n=len(r.locals);g=n==4;fb=p.ctl;tag=p.tag;RR=p.RR;ac=r.acquisition if g else r.measurement_adapter
nv=m.nv;N=6*n
Q=np.kron(np.vstack([np.ones(n)/np.sqrt(n),q7('G4' if g else '11').T]),np.eye(6))
assert np.max(abs(Q@Q.T-np.eye(N)))<1e-12
def restore(j):
 a=copy.deepcopy(p.snap[j]);mj.mj_setState(m,d,a['state'],mj.mjtState.mjSTATE_INTEGRATION)
 r.__dict__.update(a['other']);ac.last_packets=a['packets'];r.smoothers=a['smooth'];r.hf_nodes=a['hf']
 r.controller.tick=j;r.controller.reach_filter_state_by_arm=a['reach']
 for l,o in zip(r.locals,a['locals']):l.__dict__.update(o)
 if j:fb.__dict__.update(a['ctrl'])
 else:
    for k in ['prev','x1','w1','w2','state']:setattr(fb,k,np.zeros_like(getattr(fb,k)))
 fb.start=fb.index=j;fb.pert=None;fb.closed=False
 if g:r.network=[];r.last_motion_epoch=((j-1)//10)*10 if j else None;r.last_applied_tick=j-1
 else:r.packets=[None,None]
def step(idx):
 if g:
    t,ref=p.aux
    a=r.compute(*(t[k][idx] for k in ['desired_pose','desired_twist','desired_acceleration']),idx*.001)
    r.apply(a,ref[idx])
 else:r.step()
def test(j):
 restore(j);print('restored',j,m.nv,m.na,[(k,x.shape) for k,x in r.controller.reach_filter_state_by_arm.items()],r.locals[0].config.gamma,flush=True)
 for k in range(10):
    step(8500+j+k)
    print(k,np.max(abs(fb.mu-p.mu[j+k])),d.nefc,d.ncon,max(d.solver_niter),np.min(d.efc_pos,initial=0))
def targets(i):
 return [r.smoothers[k,i]._target_packet for k in range(n) if k!=i] if g else [r.smoothers[1-i]._target_packet]
def vec(a):
 return np.r_[a.pose,a.twist,a.q,a.dq,a.sensor_wrench]
def tv(a):
 return a.values if g else np.r_[a.eef_pose_world,a.eef_twist_world]
def pose(x,h):
 y=x.copy();y[:3]+=h[:3];mj.mju_quatIntegrate(y[3:7],h[3:6],1.);y[7:]+=h[6:];return y
def diff(x,y):
 v=np.empty(3);mj.mju_subQuat(v,x[3:7],y[3:7]);return np.r_[x[:3]-y[:3],v,x[7:]-y[7:]]
def state():
 return (d.qpos.copy(),d.qvel.copy(),d.qacc_warmstart.copy(),np.array([vec(a) for a in ac.last_packets]),np.array([tv(targets(i)[0]) for i in range(n)]),np.array(list(r.controller.reach_filter_state_by_arm.values())),np.array([l.reference._qdot_r for l in r.locals]))
def delta(o):
 a,b,c,e,h,k,l=state();x=np.empty(nv);mj.mj_differentiatePos(m,x,1.,o[0],a)
 return np.concatenate([x,b-o[1],c-o[2],*[diff(w,t) for w,t in zip(e,o[3])],*[diff(w,t) for w,t in zip(h,o[4])],(k-o[5]).ravel(),(l-o[6]).ravel()])
def inject(x):
 mj.mj_integratePos(m,d.qpos,x[:nv].copy(),1.);d.qvel[:]+=x[nv:2*nv];d.qacc_warmstart[:]+=x[2*nv:3*nv]
 x=x[3*nv:];new=[]
 for a in ac.last_packets:
    y=pose(vec(a),x[:42]);x=x[42:]
    new.append(replace(a,pose=y[:7],twist=y[7:13],q=y[13:25],dq=y[25:37],sensor_wrench=y[37:]))
 ac.last_packets=tuple(new)
 for i in range(n):
    for a in targets(i):
        y=pose(tv(a),x[:12])
        if g:a.values[:]=y
        else:a.eef_pose_world[:]=y[:7];a.eef_twist_world[:]=y[7:]
    x=x[12:]
 for a in r.controller.reach_filter_state_by_arm.values():a+=x[:6];x=x[6:]
 for l in r.locals:l.reference._qdot_r+=x[:6];x=x[6:]
 assert len(x)==0
nx=3*nv+66*n
sc=np.r_[np.full(nv,.003),np.full(nv,.1),np.full(nv,10.),np.tile(np.repeat([.003,.1,.005,.005,.1,.1,1.],6),n),np.tile(np.repeat([.003,.1],6),n),np.ones(N),np.full(N,.1)]
def weights():return np.concatenate([w.ravel() for l in r.locals for w in l.weights.values()])
