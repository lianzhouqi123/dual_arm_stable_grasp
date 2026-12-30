import os,numpy as np
from dynamic7 import Dynamic
from gain import apply
p1,p2=np.exp(-.002*np.pi*np.array([1.5,15.]))
def tr8(x):return x.swapaxes(-1,-2)
def geometry(offset,U,com,I,m):
 n=len(U);j=np.arange(n)
 r=U@(offset-com).T
 x,y,z=r.transpose(1,0,2)
 G=np.tile(np.eye(6),(n,n,1,1))
 G[:,:,3:,:3]=np.array([[0*x,-z,y],[z,0*x,-x],[-y,x,0*x]]).transpose(2,3,0,1)
 Gi=G[j,j];G=G.transpose(0,2,1,3).reshape(n,6,-1)
 Mo=np.tile(np.eye(6),(n,1,1));Mo[:,:3,:3]*=m;Mo[:,3:,3:]=U@I@tr8(U)
 D=tr8(Gi)@np.linalg.solve(G@tr8(G),Mo[:,:,3:])
 return Gi,Mo,D
def mapping(Gi,J,M,D,damping=.03):
 jt=tr8(J)
 Q=jt@np.linalg.solve(J@jt+damping**2*np.eye(6),tr8(Gi)[:,:,3:])
 return Q,M@Q,jt@D
def step8(e,ep,b1,b2,c):
 b=(p1+p2)*b1-p1*p2*b2-.06*(e-ep)
 return b,.55*b+.45*c
class Control(Dynamic):
 def __init__(self,g,cal):
    super().__init__(g,cal);assert self.beta==.018
    self.mode=os.environ['MODE8'];self.last=None
    self.e,self.b,self.bb,self.c=np.zeros((4,len(cal),3));self.f=np.zeros((len(cal),6))
 def tick(self,res,fd,poses,J):
    u=res-self.f if self.mode=='R' else res
    a=super().tick(u,fd,poses,J)
    self.U=a['localRotation'];self.origin=a['localOrigin']
    self.record.update(res08=res,res8=u,prevF8=self.f,start8=a['start'])
    return a
 def finish(self,tau,twists,A,ev,com,m,I):
    J=np.array([o.jacobian_q for o in ev]);M=np.array([o.mass_qq for o in ev])
    Gi,Mo,D=geometry(self.offset,self.U,com,I,m)
    Q,Ts,Tl=mapping(Gi,J,M,D)
    w=np.asarray(twists)[:,3:];a=A[:,3:]
    first=self.last is None
    if first:self.wp=w;self.ap=a;self.last=tau
    dw=(w-self.wp)/.001;r=dw-self.ap if not first else dw
    e=r-self.c
    b,c=step8(e,self.e,self.b,self.bb,self.c) if self.mode=='R' else (self.b,self.c)
    dq=apply(Q,c);ts=apply(M,dq).ravel();self.f=apply(D,c);tl=apply(tr8(J),self.f).ravel()
    L=tau if first or self.mode=='P0_REF' else .55*tau+.45*self.last
    z=L+ts+tl if self.mode=='R' else L
    self.record.update(omega8=w,wp8=self.wp,a08=a,ap8=self.ap,dw8=dw,r8=r,e8=e,ep8=self.e,b8=b,b18=self.b,b28=self.bb,c8=c,cp8=self.c,
        J8=J,M8=M,U8=self.U,COM8=self.origin+self.U@com,Mo8=Mo,Gi8=Gi,D8=D,dq8=dq,ts8=ts,Fcor8=self.f,tl8=tl,tau08=tau,L8=L,filter8=L-tau,extra8=ts+tl,request8=z)
    self.wp,self.ap,self.e,self.bb,self.b,self.c,self.last=w,a,e,self.b,b,c,L
    return z
