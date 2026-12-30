from probe import *
from cases import *
from gain import K,D
from scipy.spatial.transform import Rotation
import hashlib
eq=[e['equality'] for e in r.entries] if g else r.setup['equality_ids']
folder=RR/'local'/tag;folder.mkdir(exist_ok=True)
raw=RR/'raw'/tag/('G4_11' if g else 'F11/V23_'+cases[tag][0])
ref=p.aux[1] if g else r.schedule['mount_reference']
mu=np.load(raw/('mu.npy' if g else 'preInput.npy'),'r')
if not g:mj.mj_step=sys.modules['__main__'].native
original=p.Port.tick
def tick(self,res,fd,poses,J):
 a=original(self,res,fd,poses,J)
 if force is not None:
    if g:a['after']=a['after']+force.reshape(n,6)
    u=(a['inverse']@force.reshape(n,6,1))[...,0];a['additional']+=(J.transpose(0,2,1)@u[...,None]).ravel()
 return a
p.Port.tick=tick
def go(j,u=None,v=None):
 global force
 force=v
 if u is not None:
    tmp=ref[8500+j].copy();ref[8500+j]+=u.reshape(n,6)*scale4
 try:step(8500+j)
 finally:
    if u is not None:ref[8500+j]=tmp
def sig():
 return int.from_bytes(hashlib.sha256(b''.join(y.tobytes() for y in (d.efc_type,d.efc_id,d.efc_state,d.contact.geom))).digest()[:6],'big')
def digital():
 return np.stack([-K*fb.state[:,:6],fb.alpha*fb.k*D*fb.state[:,6:],fb.x1,fb.w1,fb.w2,fb.prev],2).reshape(N,6)
def savepoint(j):
 p.ticks.add(j);p.capture(r,j,fb,*p.aux)
def prepare(j,L):
 restore(j)
 for k in range(j,j+L+1):
    if k!=j:savepoint(k)
    go(k)
    assert abs(fb.mu-mu[k]).max()<1e-8,(tag,k,abs(fb.mu-mu[k]).max())
def direct(k):
 eps=1e-4 if not isinstance(k,tuple) else k[1]
 if isinstance(k,tuple):k=k[0]
 f=folder/(f'R{k}.npz' if eps==1e-4 else f'test{k}_{eps}.npz')
 if f.exists():return
 def calc(u):
    restore(k);go(k,v=u);b=sig();its=max(d.solver_niter)
    w=[]
    for i in eq:
        y=np.empty(nv);mj.mj_mulJacTVec(m,d,y,np.where((d.efc_type==0)&(d.efc_id==i),d.efc_force,0.))
        w.append(np.r_[y[:3],d.xmat[1].reshape(3,3)@y[3:6]+np.cross(d.xpos[1]-d.site_xpos[m.eq_obj1id[i]],y[:3])])
    go(k+1)
    return np.stack([fb.mu,(T@np.array(w)[...,None])[...,0],(T@fb.obs[...,None])[...,0],-(T@fb.fd[...,None])[...,0]]).reshape(4,-1),b,its
 restore(k);go(k);T=fb.tr.copy();b=sig();iv=max(d.solver_niter)
 cols=[];change=[];iterations=[]
 for a in np.eye(N)*eps:
    y,c,i=calc(a);x,e,h=calc(-a);cols.append((y-x)/(2*eps));change.append(int(c!=b or e!=b));iterations.append(int(i!=iv or h!=iv))
 R,phys,obs,des=np.stack(cols,2)
 np.savez(f,R=R,phys=phys,obs=obs-phys,des=des,frame=R-obs-des,change=change,solver=iterations)
from parallel import isolated as pool
def launch():
 jobs=[]
 for j,L in ([(12000,100),(3000,10),(100,10),(8500,10),(14420,10),(15510,1),(0,1),(8490,1)] if tag=='P1' else [(12000,10)]):
    prepare(j,L);jobs.extend(range(j,j+L))
 pool(direct,jobs,5 if tag=='P1' else 2)
 print('direct',tag,len(jobs),flush=True)
