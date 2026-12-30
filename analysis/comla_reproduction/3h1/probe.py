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
 if g:r.network=[];r.last_motion_epoch=j-10 if j else None;r.last_applied_tick=j-1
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
def simulate(j,u,x=None,closed=False,record=False):
 restore(j)
 if x is not None:inject(x)
 fb.closed=closed;fb.pert=(u.reshape(10,N)@Q).reshape(10,n,6)
 out=[];br=[];extra=[];trans=[];tau=[]
 for k in range(10):
    step(j+8500+k);out.extend(Q@fb.mu.ravel())
    br.append([d.ncon,d.nefc,*(int.from_bytes(__import__('hashlib').sha256(y.tobytes()).digest()[:4],'big') for y in [d.efc_type,d.efc_id,d.efc_state]),sum(sum(l.projection_count.values()) for l in r.locals),max(d.solver_niter)])
    if record:trans.append(fb.T);tau.append(r.previous.copy())
    extra.extend(Q@fb.prev.ravel())
 return np.array(out),np.array(br),np.array(trans),np.array(extra),np.array(tau)
def one(j,short=False):
 assert (RR/(tag+'.ok')).exists()
 filename=RR/'mat'/f'{tag}_{j}.npz'
 if filename.exists():return
 if not g:mj.mj_step=sys.modules['__main__'].native
 restore(j);ini=weights();zero=np.zeros(10*N)
 V=(p.v[j:j+10].reshape(10,N)@Q.T).ravel()
 psi=[[] for l in r.locals]
 for i,l in enumerate(r.locals):
    def wrapper(fn=l.propose,idx=i,**kw):
        a=fn(**kw);psi[idx].append(a['blocks']);return a
    l.propose=wrapper
 y0,b0,T,v0,tau=simulate(j,zero,record=True)
 for l in r.locals:l.propose=l.propose.__defaults__[0]
 fin=state();w0=weights()
 err=np.max(abs(y0-(p.mu[j:j+10].reshape(10,N)@Q.T).ravel()));print('base',tag,j,err,np.max(abs(v0-V)),flush=True)
 assert err<1e-8 and not b0[:,5].any()
 blocks=[np.array([e[key] for e in ph]) for ph in psi for key in r.locals[0].weights]
 leak=np.array([1-l.config.dt*l.config.sigma*l.config.gamma[k] for l in r.locals for k in l.weights])
 def calc(a,closed=False):
    y,b,_,vv,_=simulate(j,a[:len(V)],a[len(V):] if len(a)>len(V) else None,closed)
    return np.r_[y-y0,delta(fin),weights()-w0],np.any(b!=b0,axis=0),vv-v0
 h=np.r_[np.full(len(V),.0001),sc*2e-5 if j else []]
 cols=[];branch=[];asym=[]
 for i,v in enumerate(h):
    a=np.zeros_like(h);a[i]=v
    plus,b1,_=calc(a);minus,b2,_=calc(-a)
    cols.append((plus-minus)/(2*v));branch.append([b1,b2]);asym.append(la.norm(plus+minus)/max(la.norm(plus-minus),1e-15))
    if short and i==1:break
 if short:
    print('short',asym);return
 M=np.array(cols).T
 direct=M[:len(V),:len(V)]
 H=np.kron(np.eye(10,k=-1),np.diag(np.r_[np.zeros(6),np.ones(N-6)]))
 ci=np.arange(len(V))%N<6;cases=[]
 for sel in [ci,~ci]:
    A=(H-direct)[np.ix_(sel,sel)];u=zero.copy();u[sel]=la.eigh((A+A.T)/2)[1][:,-1];cases.append(u)
 for sel in [ci,~ci]:
    u=zero.copy();u[sel]=la.svd(direct[np.ix_(~sel,sel)],full_matrices=False)[2][0];cases.append(u)
 rng=np.random.default_rng(198);cases.append(rng.normal(size=len(V))*.1)
 tests=[]
 for i,u in enumerate(cases+[None,None] if j else cases):
    a=np.r_[u,np.zeros(len(h)-len(V))] if u is not None else np.r_[zero,rng.normal(size=nx)*sc*.02]
    for step0 in [1e-5,1e-4,1e-3]:
        for sig in [1,-1]:
            delta0=step0*sig;out,b,vv=calc(a*delta0,i==6)
            tests.append((i,delta0,a,out[:len(V)+nx]/delta0,b,vv/delta0))
 np.savez(filename,M=M,nx=nx,Q=Q,T=T,sc=sc,leak=leak,psi=np.concatenate(blocks,1),sizes=[x.shape[1] for x in blocks],y=y0,V=V,tau=tau,h=h,base=b0,branch=branch,asym=asym,state0=p.snap[j]['state'],w0=ini,**{'val'+str(i):x for i,x in enumerate(zip(*tests))})
 print('saved',tag,j,flush=True)
def refine(j):
 if not g:mj.mj_step=sys.modules['__main__'].native
 file=RR/'mat'/f'{tag}_{j}.npz'
 z=dict(np.load(file));a=z['asym'];b=z['branch'];h=z['h'];M=z['M'];v=10*N
 idx=np.where(b.any((1,2)) | ((a>.0002)&(np.linalg.norm(M[:v+nx],axis=0)*h>1e-8)))[0]
 z.update(oldasym=a.copy(),oldbr=b.copy(),oldh=h.copy())
 y0,b0,*_=simulate(j,np.zeros(v));fin=state();w=weights()
 hist=[]
 for i in idx:
    for f in [.1,.01,.001,.0001]:
        q=np.zeros_like(h);q[i]=f*z['oldh'][i];s=[]
        for t in [q,-q]:
            y,b1,*_=simulate(j,t[:v],t[v:] if j else None)
            s.append((np.r_[y-y0,delta(fin),weights()-w],np.any(b1!=b0,axis=0)))
        (u,br1),(o,br2)=s;val=la.norm(u+o)/max(la.norm(u-o),1e-14)
        hist.append([i,f,val,la.norm(u)/q[i],la.norm(o)/q[i],*br1,*br2])
        if (max(br1) or max(br2)):continue
        if b[i].any() or val<a[i]:M[:,i]=(u-o)/(2*q[i]);h[i]=q[i];a[i]=val;b[i]=[br1,br2]
        if val<.0002:break
 np.savez(RR/'snap'/file.name,**z,refine=hist)
 print('refined',j,len(idx),b.sum(),flush=True)
def witness(j):
 from core import sym,idx
 if not g:mj.mj_step=sys.modules['__main__'].native
 z=dict(np.load(RR/'snap'/f'{tag}_{j}.npz'));v=10*N;D=z['M'][:v,:v];c=np.arange(v)%N<6;e=c&(np.arange(v)//N%2==0)
 u=np.zeros(v);u[e]=la.eigh(-sym(idx(D,e,e)))[1][:,-1]
 def run(h):
    restore(j);fb.pert=((h*u).reshape(10,N)@Q).reshape(10,n,6)
    a=[];st=[]
    for k in range(10):
        step(j+8500+k)
        a.append(np.array([Q@y for y in fb.parts]));st.append(d.efc_state.copy())
    return np.array(a).transpose(1,0,2).reshape(3,-1),st
 fn=fb.tick
 def wrap(res,fd,poses,J):
    a=fn(res,fd,poses,J);fb.parts=[a['preInput'].ravel(),(a['trans']@(res+fd)[...,None]).ravel(),(a['trans']@fd[...,None]).ravel()];return a
 fb.tick=wrap
 try:
    a,b=run(0);R=[];hlist=[1e-5,1e-4,1e-3,.01,.1]
    for x in hlist:
        for h in [x,-x]:
            y,s=run(h);R.append([h,all(np.array_equal(f,t) for f,t in zip(s,b)),*((y-a)/h).ravel()])
    np.savez(RR/'mat'/('w'+str(j)),u=u,R=R)
 finally:del fb.tick
def modes(j):
 from core import assemble,joint,scale
 if not g:mj.mj_step=sys.modules['__main__'].native
 z=dict(np.load(RR/'snap'/f'{tag}_{j}.npz'));D,B,C,A,err,E=assemble(z);J,R=joint(A,B,C,D,N)
 ss=np.r_[sc,np.full(len(A)-nx,.01),np.ones(6*N)]
 vals,mat=la.eig(scale(J,ss));i=np.argmax(abs(vals));a=ss*mat[:,i].real
 pred=J@a;U=[];i0=0
 for s in z['sizes']:
    U.append(la.qr(z['psi'][:,i0:i0+s].T,mode='economic')[0]);i0+=s
 def digital():
    from gain import K,D
    return (Q@np.array([-K*fb.state[:,:6],fb.alpha*fb.k*D*fb.state[:,6:],fb.x1,fb.w1,fb.w2,fb.prev]).reshape(6,N).T).ravel()
 def calc(h):
    from gain import K,D
    restore(j);inject(h*a[:nx])
    for u,y,w in zip(U,a[nx:len(A)].reshape(-1,10,6),[w for l in r.locals for w in l.weights.values()]):w+=h*(u@y)
    y=(Q.T@a[len(A):].reshape(N,6)).T.reshape(6,n,6)*h
    fb.state[:,:6]-=y[0]/K;fb.state[:,6:]+=y[1]/(fb.alpha*fb.k*D)
    for k,t in zip(['x1','w1','w2','prev'],y[2:]):setattr(fb,k,getattr(fb,k)+t)
    fb.closed=True;seq=[];br=[]
    for k in range(10):
        step(j+8500+k);seq.extend(Q@fb.prev.ravel());br.append(d.efc_state.copy())
    return np.r_[*[ (u.T@w).ravel() for u,w in zip(U,[w for l in r.locals for w in l.weights.values()])],digital()],np.array(seq),br
 o,v0,b0=calc(0);s=state();trial=[]
 for h in [1e-6,-1e-6,1e-5,-1e-5,1e-4,-1e-4]:
    y,v1,b=calc(h)
    trial.append(np.r_[h,all(np.array_equal(k,l) for k,l in zip(b,b0)),np.r_[delta(s),y-o]/h,(v1-v0)/h])
 np.savez(RR/'mat'/f'eig{tag}_{j}',trial=trial,a=a,pred=pred,v=R@a,ss=ss)
