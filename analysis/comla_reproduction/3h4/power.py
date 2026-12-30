from core import *
from direct import params,weight,normalize
from fractions import Fraction
from digital import axis
from functools import lru_cache
eta=.0001
@lru_cache(None)
def constants(n):
 r=json.load(open('storage_matrices.json'))*n
 def exact(k):
    return np.array([[[float(Fraction(u)) for u in row.strip().split(', ')] for row in x[k][2:-2].split('], [')] for x in r])
 return np.array([x['A'] for x in r]),np.array([x['b'] for x in r]),exact('P'),exact('W')
def dot(x,y):return (x*y).sum(-1)
def digital(z,mu):
 n=z.shape[1];w=weight(n);Z=z.reshape(len(z),-1,6)*w[None,:,None];m=mu.reshape(len(z),-1)*w
 A,B,P,W=constants(n);a,d,l=params(n*6);v=Z[:,:,5];dv=np.diff(v,axis=0);H=np.array([1,0,1,0,0,0]);b=Z[:-1]-m[1:,:,None]*H
 quad=lambda q,X:dot((X@q[...,None])[...,0],q)
 S=quad(Z,P)+d*v*v;T=S-a*v*v;Pz=3e-5*quad(b,P);Uz=quad(b,W)
 error=np.diff(S,axis=0)+v[1:]*m[1:]+d*v[:-1]**2+l*dv**2+Pz+Uz
 diag=dict(identity=abs(error).max(),recurrence=abs(Z[1:]-(A@Z[:-1,...,None])[...,0]-m[1:,:,None]*B).max(),Tmin=T.min(),eig=min(la.eigvalsh(u)[0] for u in P))
 return diag,dict(v=v,m=m,S=S.sum(1),T=T.sum(1),Pz=Pz.sum(1),Uz=Uz.sum(1),error=error.sum(1))
def budget(y,U,Rs):
 v,m,T=y['v'],y['m'],y['T'];a,d,l=params(v.shape[1]);dv=np.diff(v,axis=0);V=v[1:];q=v[:-1];G=(Rs@q[...,None])[...,0];r=m[1:]-G
 direct=dot(d*q,q)+dot(l*dv,dv)+dot(V,G)-a*dot(q,q)
 X=dot(V,r);B=dot(V,V);e1=.002*dot(q,q);e2=.002*dot(dv,dv)
 return dict(U=U,T=T,V=U+T,dU=np.diff(U),dT=np.diff(T),dV=np.diff(U+T),cross=X,B=B,spent=a*B,epsV=e1,epsD=e2,Pz=y['Pz'],Uz=y['Uz'],excess=direct-e1-e2,close=np.diff(T)+a*B+X+direct+y['Pz']+y['Uz'],force=dot(V,m[1:]),returned=dot(V,G))
def window(u,j,h,a):
 y={k:float(v[j:j+h].sum()) for k,v in u.items() if k not in ['U','T','V']}
 y.update(start=u['U'][j],T0=u['T'][j],initial=u['V'][j]);b=y['B'];A=y['dU']-y['cross']+eta*y['start']
 return dict(**y,A=A,bObs=max(0,A/b) if b>1e-10 else None,need=max(0,A-.9*a*b),smallFail=b<=1e-10 and A>1e-10)
if __name__=='__main__':
 for i,z in enumerate(json.load(open('storage_matrices.json'))):assert axis(i,z['X'])==z
 print(constants(2)[2].shape)
