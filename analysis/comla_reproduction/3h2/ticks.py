from probe import *
from pathlib import Path
HH=Path(os.environ['HH']);out=RR/'steps'
act=np.array(r.actuators if g else r.setup['arm_actuators']).ravel()
eq=[e['equality'] for e in r.entries] if g else r.setup['equality_ids']
width=nx+2*N
def smooth(i):return [r.smoothers[k,i] for k in range(n) if k!=i] if g else [r.smoothers[1-i]]
def old(a):return np.r_[a._old_pose,a._old_twist]
def olds():return [old(smooth(i)[0]) for i in range(n)]
def perturb(x):
 inject(x[:nx])
 for i,u in enumerate(x[nx:].reshape(n,12)):
    for a in smooth(i):
        z=pose(old(a),u);a._old_pose=z[:7];a._old_twist=z[7:]
def physical():
 y=[]
 for i in eq:
    w=np.empty(nv);mj.mj_mulJacTVec(m,d,w,np.where((d.efc_type==0)&(d.efc_id==i),d.efc_force,0.))
    force=w[:3];y.extend(np.r_[force,d.xmat[1].reshape(3,3)@w[3:6]+np.cross(d.xpos[1]-d.site_xpos[m.eq_obj1id[i]],force)])
 return np.array(y)
def do(j,quick=False):
 name=f'{tag}_{j}';file=out/(name+'.npz')
 if file.exists():return
 assert (RR/(tag+'.ok')).exists()
 if not g:mj.mj_step=sys.modules['__main__'].native
 original=mj.mj_forward;target=None
 def hold(model,data,*a,**kw):
    if data is d and target is not None:d.ctrl[act]=target
    return original(model,data,*a,**kw)
 mj.mj_forward=hold
 reports=[]
 local=r.controller.local
 def hook(**kw):
    a=local(**kw);reports.append(a['v3_probe']);return a
 r.controller.local=hook
 base=j-j%10
 if not (HH/"matrices"/f"{tag}_{base}.npz").exists():base-=10
 z=dict(np.load(HH/'matrices'/f'{tag}_{base}.npz'))
 bases=[];i=0
 for size in z['sizes']:
    bases.append(la.qr(z['psi'][:,i:i+size].T,mode='economic')[0]);i+=size
 def weight():return np.concatenate([(U.T@w).ravel() for U,w in zip(bases,[w for l in r.locals for w in l.weights.values()])])
 def run(x=None,u=None):
    reports.clear();restore(j)
    if x is not None:perturb(x)
    if u is not None:fb.pert=(Q.T@u).reshape(1,n,6)
    step(8500+j)
    return np.array([getattr(d,'ncon'),d.nefc,sum(sum(l.projection_count.values()) for l in r.locals),int.from_bytes(__import__('hashlib').sha256(d.efc_state.tobytes()).digest()[:4],'big'),max(d.solver_niter)])
 b0=run();s=state();o=olds();w=weight();tau=r.previous.copy();T=Q@la.block_diag(*fb.tr);res=(fb.obs-fb.fd).ravel();K=la.block_diag(*fb.T)@Q.T
 assert np.max(abs(fb.mu-p.mu[j]))<1e-9
 def primary(k):return np.array([a[k] for a in reports]).ravel()
 cfg=r.controller.v3;config={k:getattr(cfg,k) for k in ['lambda1','lambda2','kr','ks','phi','error_scale','epsilon','alpha']}
 e=primary('e_C');vel=primary('V_tilde_C');sl=primary('s_C')
 def get():
    return np.r_[delta(s),*[diff(old(a[0]),y) for a,y in zip([smooth(i) for i in range(n)],o)],weight()-w,r.previous,physical(),T@fb.obs.ravel(),-T@fb.fd.ravel(),Q@fb.mu.ravel(),T@primary('u_reach')/np.sqrt(n),primary('e_C'),primary('V_tilde_C'),primary('a_C_eq'),primary('delta_a_C_reach'),d.qacc]
 b=get();l=width+len(w);cfgref=r.locals[0].reference.kappa
 def fd(i,h):
    nonlocal target
    t=[];flags=[]
    for v0 in [h,-h]:
        target=tau.copy();x=None
        if i<width:x=np.zeros(width);x[i]=v0
        else:target[i-width]+=v0
        flags.append(run(x)!=b0);t.append(get()-b)
    return (t[0]-t[1])/(2*h),np.array(flags),la.norm(t[0]+t[1])/max(1e-16,la.norm(t[0]-t[1]))
 h=np.r_[sc,np.tile(np.repeat([.003,.1],6),n)]*1e-5;h=np.r_[h,np.full(N,1e-5)]
 cols=[];watch=[]
 for i,y in enumerate(h):
    a,t,err=fd(i,y);orig=t.any()
    for k in range(3):
        if not t.any():break
        y/=10;a,t,err=fd(i,y)
    cols.append(a);watch.append([y,orig,*t.any(0),err])
 D=np.array(cols).T
 # add the torque chain only after computing fixed-actuator mechanical partials
 U=D[:,width:];X=D[:,:width];Kt=X[l:l+N].copy();M=X+U@Kt;B=U@K
 assert la.norm(U[l:l+N])<1e-6
 target=None
 tests=[];directions=[np.r_[np.zeros(width),u] for u in np.eye(N)]
 rng=np.random.default_rng(240);directions+=[np.r_[np.zeros(width),z['val2'][0,:N]],np.r_[np.r_[sc,np.zeros(2*N)]*rng.normal(size=width)*.02,np.zeros(N)]]
 for i,u in enumerate(directions):
    for eps in ([1e-4] if i<N else [1e-5,1e-4,1e-3]):
        pair=[];flags=[]
        for sign in [1,-1]:
            v0=u*eps*sign;flags.append(run(v0[:width],v0[width:])!=b0);y=get()
            fb.pert=None;step(8501+j);pair.append(np.r_[y[:width],y[l+N:l+2*N],Q@fb.mu.ravel()])
        tests.append(np.r_[i,eps,np.array(flags).any(0),(pair[0]-pair[1])/(2*eps)])
 np.savez_compressed(file,M=M,B=B,U=U,K=K,T=T,e=e,vel=vel,sl=sl,watch=watch,tests=tests,directions=directions,nom=b,base=b0,kappa=cfgref,Q=Q,**config)
 print('done',name,flush=True)
