from probe import *
from gain import K,D
from scipy.spatial.transform import Rotation
import hashlib,json
from common7 import path7
eq=[e['equality'] for e in r.entries] if g else r.setup['equality_ids']
def physical():
 y=[]
 for i in eq:
    w=np.empty(nv);mj.mj_mulJacTVec(m,d,w,np.where((d.efc_type==0)&(d.efc_id==i),d.efc_force,0.))
    force=w[:3];y.extend(np.r_[force,d.xmat[1].reshape(3,3)@w[3:6]+np.cross(d.xpos[1]-d.site_xpos[m.eq_obj1id[i]],force)])
 return np.array(y)
def digital():
 return (Q@np.array([-K*fb.state[:,:6],fb.alpha*fb.k*D*fb.state[:,6:],fb.x1,fb.w1,fb.w2,fb.prev]).reshape(6,N).T).ravel()
def run(j,kind,h):
 assert (RR/'11.ok').exists()
 native=sys.modules['__main__'].native;mj.mj_step=native
 name=f'11_{j}.npz';z=dict(np.load(Path(os.environ['HH'])/'matrices'/name));o=np.load(Path(os.environ['R2H'])/('traj'+name))
 a=o['directions'][0];U=[];i=0
 for size in z['sizes']:
    U.append(la.qr(z['psi'][:,i:i+size].T,mode='economic')[0]);i+=size
 restore(j-1);fb.closed=True
 def pulse(m,d):
    d.qfrc_applied[9]+=50000*h*.003
    native(m,d)
 if kind=='base':mj.mj_step=pulse
 try:r.step()
 finally:mj.mj_step=native
 if kind=='mode':
    inject(h*a[:nx])
    for u,y,w in zip(U,a[nx:-6*N].reshape(-1,10,6),[w for loc in r.locals for w in loc.weights.values()]):w+=h*(u@y)
    y=(Q.T@a[-6*N:].reshape(N,6)).T.reshape(6,n,6)*h
    fb.state[:,:6]-=y[0]/K;fb.state[:,6:]+=y[1]/(fb.alpha*fb.k*D)
    for k,t in zip(['x1','w1','w2','prev'],y[2:]):setattr(fb,k,getattr(fb,k)+t)
 if kind=='ref':r.locals[0].reference._qdot_r[0]+=.1*h
 rows=[];states=[];cfg=r.locals[0].config
 for k in range(101):
    s=state();states.append(dict(zip(['q','v','warm','packet','target','filter','sq'],s),weights=weights(),digital=digital(),old=np.array([np.r_[u._old_pose,u._old_twist] for u in r.smoothers])))
    if k==100:break
    row=r.step();F=physical();R=d.xmat[1].reshape(3,3);com=d.xipos[1]
    sites=d.site_xpos[m.eq_obj1id[eq]]
    G=np.tile(np.eye(6),(1,n))
    for i,(x,y,b) in enumerate(sites-com):G[3:,6*i:6*i+3]=[[0,-b,y],[b,0,-x],[-y,x,0]]
    P=np.eye(N)-G.T@la.solve(G@G.T,G)
    J=np.empty((6,nv));mj.mj_jacBodyCom(m,d,J[:3],J[3:],1)
    des=row['desired_pose'];Rd=Rotation.from_quat(np.roll(des[3:7],-1)).as_matrix()
    off=Rd@m.body_ipos[1];vd=r.schedule['desired_twist'][8500+j+k].copy();vd[:3]+=np.cross(vd[3:],off)
    err=F-fb.fd.ravel()
    branch=hashlib.sha256(b''.join(t.tobytes() for t in (d.efc_type,d.efc_id,d.efc_state,d.contact.geom))).hexdigest()
    rows.append(dict(pos=(com-des[:3]-off)*1000,rot=Rotation.from_matrix(Rd.T@R).as_rotvec()*180/np.pi,V=J@s[1]-vd,eq=s[1][np.array(r.bias.dofs)].ravel()-np.concatenate([u.reference._qdot_r for u in r.locals]),F=F,I=P@F,E=P@err,W=G@err,tau=row['tau_applied'],rate=row['applied_rate'],obs=fb.obs.copy(),fd=fb.fd.copy(),mu=fb.mu.copy(),rbf=np.stack([sys.modules['__main__'].tmp['delta_hat'+str(i)] for i in range(2)]),branch=branch,watch=[d.ncon,d.nefc,max(d.solver_niter),sum(d.efc_type==3),sum(d.warning.number),sum(sum(l.projection_count.values()) for l in r.locals)],weld=[max(abs(d.efc_pos[(d.efc_type==0)&(d.efc_id==i)])) for i in eq]))
 out={key:np.stack([x[key] for x in group]) for group in [states,rows] for key in group[0]}
 print(j,kind,h,np.max(abs(out['mu']-p.mu[j:j+100])),out['watch'].max(0),flush=True)
 np.savez_compressed(RR/'local'/f'{j}_{kind}_{h}.npz',**out,h=h,j=j,kind=kind,kv=cfg.kv,kb=cfg.kb,phi=cfg.boundary_layer,abort=cfg.tau_abort)
