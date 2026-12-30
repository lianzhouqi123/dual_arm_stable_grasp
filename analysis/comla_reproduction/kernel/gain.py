from parameters import gains
import numpy as np
from scipy.spatial.transform import Rotation
M,D,K=np.array([[27,7,2.2,.27,.65,.42],[900,230,75,9,21,14],[21000,5500,1800,210,510,340]])
scale=dict(V1=.23325097720253718,V3=.23312739825277730)
def rotation(p):
    return Rotation.from_quat(p[:,[4,5,6,3]]).as_matrix()
def apply(A,x):
    return (A@x[...,None])[...,0]
class Feedback:
    """Arm dimension is batch only. No cross-arm operation."""
    def __init__(self,g,cal):
        self.g=g
        self.k=scale["V3"]
        self.alpha=gains(g)
        self.rel=rotation(cal).transpose(0,2,1)
        self.offset=cal[:,:3]
        self.state=np.zeros((len(cal),12))
    def tick(self,res,fd,poses,J):
        U=rotation(poses)@self.rel
        r=apply(U,self.offset)
        T=np.zeros((len(U),6,6))
        T[:,:3,:3]=T[:,3:,3:]=U.transpose(0,2,1)
        x,y,z=r.T
        T[:,3:,:3]=T[:,3:,3:]@np.array([[0*x,-z,y],[z,0*x,-x],[-y,x,0*x]]).transpose(2,0,1)
        md=apply(T,fd)[:,3]
        inv=np.linalg.inv(T)
        w=apply(T,res)
        inp=w.copy()
        def f(s):
            v=s[:,6:]
            return np.concatenate((v,(-inp-D*v-K*s[:,:6])/M),1)
        s=self.state
        a=f(s); b=f(s+.0005*a); c=f(s+.0005*b); d=f(s+.001*c)
        self.state=t=s+.001*(a+2*b+2*c+d)/6
        before=self.k*D*t[:,6:]
        after=before*self.alpha
        u=apply(inv,after)
        return dict(damping=D*t[:,6:],localRotation=U,localOrigin=poses[:,:3]-r,trans=T,inverse=inv,md=md,preInput=w,modified=inp,start=s,end=t,acc=f(t)[:,6:],before=before,after=after,direct=u,additional=apply(J.transpose(0,2,1),u).ravel())
