"""Only public inputs. Quaternion order wxyz. Leading index = local sender view."""
import numpy as np
from scipy.spatial.transform import Rotation
from time import perf_counter_ns as ns
p1,p2=np.exp(-.002*np.pi*np.array([1.5,15.]))
def matrix(q):return Rotation.from_quat(q.reshape(-1,4)[:,[1,2,3,0]]).as_matrix().reshape(q.shape[:-1]+(3,3))
def quat(m):return Rotation.from_matrix(m.reshape(-1,3,3)).as_quat()[:,[3,0,1,2]].reshape(m.shape[:-2]+(4,))
def mv(M,v):return (M@v[...,None])[...,0]
def tr(M):return M.swapaxes(-2,-1)
def interp(a,b,u):
 u=u[:,None,None];x=(1-u)*a+u*b
 A=a[:,3:7];B=b[:,3:7];dot=(A*B).sum(1,keepdims=True);B=np.where(dot<0,-B,B)
 theta=np.arccos(abs(dot).clip(0,1));scale=np.sinc(theta/np.pi)
 x[:,:,3:7]=((1-u)*np.sinc((1-u)*theta/np.pi)*A+u*np.sinc(u*theta/np.pi)*B)/scale
 return x
def views(old,start,end):
 s=np.arange(10)/10;j=np.arange(len(start));u=np.minimum(2*s,1)
 V=np.repeat(interp(old,start,u*u*(3-2*u))[:,None],len(j),1)
 # Match the legacy smoother's near-coincident endpoint convention.
 for i in j:
    a=old[i,3:7];b=start[i,3:7];a=a/np.linalg.norm(a);b=b/np.linalg.norm(b)
    if abs(abs(np.dot(a,b))-1)<4*np.finfo(float).eps:V[:5,:,i,3:7]=a
 V[:,j,j]=interp(start,end,s)
 return V
class Reference:
 def __init__(self,cal):
    self.n=len(cal);self.cal=cal.copy();self.R=matrix(cal[:,3:]);self.rel=cal[:,:3].mean(0)-[.02,0,.008];self.last=None
 def evaluate(self,V,ref):
    n=self.n;j=np.arange(n);root=np.sqrt(n);d=matrix(ref[:,3:7]);w=ref[:,10:13]
    target=d[:,None]@self.R;A=matrix(V[...,3:7]);rel=A@tr(target[:,None])
    rv=Rotation.from_matrix(rel.reshape(-1,3,3)).as_rotvec().reshape(rel.shape[:-2]+(3,))
    pos=mv(d[:,None],self.cal[:,:3]);err=np.concatenate([V[...,:3]-ref[:,None,None,:3]-pos[:,None],rv],-1).sum(2)/root
    nom=np.concatenate([ref[:,None,7:10]+np.cross(w[:,None],pos),np.broadcast_to(w[:,None],pos.shape)],2)
    vel=(V[...,7:].sum(2)-nom.sum(1)[:,None])/root
    z=abs(err)/[.01]*np.array([1,1,1,.1,.1,.1]);psi=err/(z+.05)**.4
    sliding=vel+err*[1.4,60,60,1.7,1.7,1.7]+psi*[.07,3.1,3.1,.09,.09,.09]
    reach=-sliding*[5,30,30,2,2,2]-np.clip(sliding/[.02,.05,.05,.06,.06,.06],-1,1)*[.005,.15,.15,.0025,.0025,.0025]
    candidates=quat(A@tr(self.R));Q=np.where((candidates*candidates[:,:,:1]).sum(-1,keepdims=True)<0,-candidates,candidates).mean(2)
    lever=matrix(Q)@self.rel
    raw=n/.02*(reach[...,3:]+np.cross(lever,reach[...,:3]))
    filtered=np.empty_like(raw)
    for k,x in enumerate(raw):
        self.last=x.copy() if self.last is None else self.last+(1-np.exp(-.006*np.pi))*(x-self.last)
        filtered[k]=self.last
    J=(.05+.6*z)*(.05+z)**(-1.4)
    eq=root*ref[:,None,16:19]-(1.7+.09*J[...,3:])*vel[...,3:]
    primary=(eq+filtered)/root
    t=rv[:,j,j];v=V[:,j,j,10:]-mv(rel[:,j,j],w[:,None]);s=(t*t).sum(-1,keepdims=True);a=np.sqrt(np.maximum(s,1e-12))
    coef=np.where(s<1e-6,1/12+s/720,(1-.5*a/np.tan(.5*a))/a**2)
    local=-440*t-70*(v-.5*np.cross(t,v)+coef*np.cross(t,np.cross(t,v)))
    return np.stack([eq,raw,filtered,primary,local,primary+local],2)
class Receiver:
 def __init__(self,cal,on=True):
    self.ref=Reference(cal);self.on=on;self.n=len(cal);self.k=0;self.prev=None;self.old=None
    self.u,self.up,self.b1,self.b2,self.c,self.total=np.zeros((6,3));self.pending=[];self.rounds=[]
 def tick(self,packets,desired,record=True):
    begin=ns();k=self.k
    if not k%10:
        P=sorted(packets,key=lambda p:p.sender)
        if [p.sender for p in P]!=list(range(self.n)) or any(p.kind!=1 or p.tick!=k or p.sequence!=k//10 or abs(p.timestamp-8.5-k*.001)>1e-8 for p in P):raise ValueError('round')
        X=np.stack([p.values for p in P])
        if k:
            V=views(self.old,self.prev,X);H=self.ref.evaluate(V,np.array(self.pending))
            self.u=(X[:,10:]-self.prev[:,10:]).mean(0)/.01-(H[:,:,5].mean(1).sum(0)+self.total)/10
            if record:self.rounds.append(H)
        self.old,self.prev=self.prev if k else X,X;self.total=np.zeros(3);self.pending=[]
    elif packets:raise ValueError('off epoch')
    self.pending.append(desired.copy());mid=ns()
    b=(p1+p2)*self.b1-p1*p2*self.b2-.06*(self.u-self.up)
    self.c=.55*b+.45*self.c if self.on else np.zeros(3)
    self.b2,self.b1,self.up=self.b1,b,self.u;self.total+=self.c;self.k+=1
    self.cost=[mid-begin,ns()-mid]
    return self.c
