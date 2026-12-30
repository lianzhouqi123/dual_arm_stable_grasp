from rotation8 import Control,geometry,mapping,apply,tr8,np,os
from public9 import Receiver,ns
class Shared(Control):
 def __init__(self,g,cal):
    super().__init__(g,cal)
    self.enabled=self.mode=='S';self.rx=[Receiver(cal,self.enabled) for _ in cal]
    self.logs=[];self.costs=[]
 def public(self,inbox,desired):
    if inbox[0]:self.logs.append(np.array([[list(p.encode()) for p in sorted(P,key=lambda x:x.sender)] for P in inbox],np.uint8))
    self.cmd=np.stack([r.tick(P,desired) for r,P in zip(self.rx,inbox)])
    assert np.array_equal(self.cmd,np.broadcast_to(self.cmd[0],self.cmd.shape))
 def tick(self,res,fd,poses,J):
    # Keep P0 history independent. Parent mode S/REF never subtracts a second time.
    a=super().tick(res-self.f if self.enabled else res,fd,poses,J)
    self.record['res08']=res
    return a
 def finish(self,tau,twists,A,ev,com,m,I):
    tic=ns();J=np.array([o.jacobian_q for o in ev]);M=np.array([o.mass_qq for o in ev])
    Gi,Mo,D=geometry(self.offset,self.U,com,I,m);Q,_,_=mapping(Gi,J,M,D)
    c=self.cmd;dq=apply(Q,c);ts=apply(M,dq).ravel();self.f=apply(D,c);tl=apply(tr8(J),self.f).ravel()
    z=tau+ts+tl if self.enabled else tau
    mid=ns();w=twists[:,3:];a=A[:,3:]
    if self.last is None:self.wp=w;self.ap=a
    dw=(w-self.wp)/.001;r=dw-self.ap if self.last is not None else dw
    self.record.update(omega8=w,a08=a,r8=r,c8=c,u9=np.stack([v.u for v in self.rx]),b9=np.stack([v.b1 for v in self.rx]),J8=J,M8=M,U8=self.U,COM8=self.origin+self.U@com,Mo8=Mo,Gi8=Gi,D8=D,dq8=dq,ts8=ts,Fcor8=self.f,tl8=tl,tau08=tau,extra8=ts+tl,request8=z)
    self.wp,self.ap,self.last=w,a,tau
    self.costs.append([*np.mean([v.cost for v in self.rx],axis=0),mid-tic,ns()-mid])
    return z
 def dump(self,p):
    np.save(p/'packets9.npy',np.array(self.logs));np.save(p/'cost9.npy',self.costs)
    np.save(p/'hat9.npy',np.stack([np.concatenate(v.rounds) for v in self.rx]))
