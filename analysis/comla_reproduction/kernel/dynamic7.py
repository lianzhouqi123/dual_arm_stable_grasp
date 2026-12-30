import os,numpy as np
from gain import Feedback
p7=.9722950887688491
beta7=.018
modes7={'P0':0.,'P05':.5,'P1':1.,'A0':0.}
class Dynamic(Feedback):
 def __init__(self,g,cal):
    super().__init__(g,cal)
    name=os.environ['SCHEME7'];self.memory=name!='A0';self.beta=0. if name=='OFF' else beta7
    self.scale7=np.array([1.]*3+[modes7.get(name,0.)]*3)
    self.prev,self.x1,self.w1,self.w2=np.zeros((4,len(cal),6))
 def tick(self,res,fd,poses,J):
    a=super().tick(res,fd,poses,J)
    mu=a['preInput'];x=mu-self.prev if self.memory else mu.copy()
    w=2*p7*self.w1-p7**2*self.w2+self.beta*(x-self.x1)
    dv=-self.scale7*w;v=a['after']+dv
    u=(a['inverse']@v[...,None])[...,0]
    torque=(J.transpose(0,2,1)@u[...,None]).ravel()
    self.record=dict(prev7=self.prev,x7=x,w7=w,w17=self.w1,w27=self.w2,h07=a['after'],dv7=dv,tau07=a['additional'],tauB7=torque-a['additional'])
    self.prev,self.x1,self.w1,self.w2=v.copy(),x,w,self.w1
    a.update(self.record,after=v,direct=u,additional=torque)
    return a
