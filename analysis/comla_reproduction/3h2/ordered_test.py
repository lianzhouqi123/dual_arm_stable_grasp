from probe import *
from core import scale
def test30(j):
 if not g:mj.mj_step=sys.modules['__main__'].native
 name=f'{tag}_{j}.npz';z=dict(np.load(p.Path(os.environ['HH'])/'matrices'/name))
 J=np.load(RR/(('refined_' if j in (100,8500) else '')+name))['J'];l=len(J)-6*N
 ss=np.r_[sc,np.full(l-nx,.01),np.ones(6*N)]
 vals,mat=la.eig(scale(J,ss));i=np.argmax(abs(vals));a=ss*mat[:,i].real
 U=[];i0=0
 for s in z['sizes']:
    U.append(la.qr(z['psi'][:,i0:i0+s].T,mode='economic')[0]);i0+=s
 def digital():
    from gain import K,D
    return (Q@np.array([-K*fb.state[:,:6],fb.alpha*fb.k*D*fb.state[:,6:],fb.x1,fb.w1,fb.w2,fb.prev]).reshape(6,N).T).ravel()
 def calc(h,a):
    from gain import K,D
    restore(j);inject(h*a[:nx])
    for u,y,w in zip(U,a[nx:l].reshape(-1,10,6),[w for loc in r.locals for w in loc.weights.values()]):w+=h*(u@y)
    y=(Q.T@a[l:].reshape(N,6)).T.reshape(6,n,6)*h
    fb.state[:,:6]-=y[0]/K;fb.state[:,6:]+=y[1]/(fb.alpha*fb.k*D)
    for k,t in zip(['x1','w1','w2','prev'],y[2:]):setattr(fb,k,getattr(fb,k)+t)
    fb.closed=True;br=[];rows=[]
    for k in range(30):
        step(j+8500+k);br.append(d.efc_state.tobytes())
        if k%10==9:
            if not h:states.append(state())
            rows.append(np.r_[delta(states[k//10]),*[ (u.T@w).ravel() for u,w in zip(U,[w for loc in r.locals for w in loc.weights.values()])],digital()])
    return np.array(rows),br
 states=[];o,b0=calc(0,a);directions=[a]
 for index in [nx-N*2,nx-N,l+5]:
    x=np.zeros_like(a);x[index]=ss[index];directions.append(x)
 trials=[]
 for i,u in enumerate(directions):
    for h in [1e-6,1e-5,1e-4]:
        for sign in [1,-1]:
            y,b=calc(h*sign,u)
            for t in range(3):
                trials.append(np.r_[i,h*sign,t+1,b[:10*(t+1)]==b0[:10*(t+1)],(y[t]-o[t])/(h*sign)])
 cfg=r.locals[0].config
 np.savez(RR/('traj'+name),trial=trials,directions=directions,ss=ss,rad=list(cfg.projection_radius.values()),gamma=list(cfg.gamma.values()),sigma=cfg.sigma)
 print('checked',name,flush=True)
