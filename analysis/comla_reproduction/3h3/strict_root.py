"""Signs of real characteristic polynomials of stored binary64 matrices."""
import numpy as np, scipy.linalg as la
def certificate(x,s,r):
 # similarity by powers of two. All endpoints are exact dyadic rationals.
 n=len(x);assert n<=1024
 e=np.rint(np.log2(s)).astype(int);m=np.ldexp(x,e[None,:]-e[:,None])
 assert np.array_equal(np.ldexp(m,e[:,None]-e[None,:]),x)
 A=-m.copy();A.flat[::n+1]+=r
 lu,p=la.lu_factor(A);L=np.tril(lu,-1)+np.eye(n);U=np.triu(lu);R=la.inv(A)
 B=A.copy()
 for i,j in enumerate(p):B[[i,j]]=B[[j,i]]
 def size(a):
    assert np.isfinite(a).all()
    return 2*abs(a).sum(1).max()+1e-200
 def residual(X,Y,Z):
    # explicit separate IEEE binary64 multiply and add, no BLAS error assumption
    V=-Z.copy()
    for i in range(n):V+=X[:,i,None]*Y[None,i,:]
    return size(V)+1e-12*(size(X)*size(Y)+size(Z))+1e-200
 a=size(A);t=size(R);u=residual(R,A,np.eye(n));v=residual(L,U,B);d=1e-14*(a+2)
 ratio=2*(u+t*max(v,d))
 assert ratio<1 and min(abs(U.diagonal()))>0
 sign=(-1)**int((p!=np.arange(n)).sum()+(U.diagonal()<0).sum())
 return dict(endpoint=r,sign=sign,inverseResidual=u,LUresidual=v,rounding=d,Rnorm=t,test=ratio)
def test():
 z=np.load('key/11_100.npz');s=z['ss'];out=[]
 for k in ['J','A']:
    for r in [1+3/64,1+25/512]:
        out.append(dict(route=k,**certificate(z[k],s if k=='J' else np.r_[s[:276],s[-72:]],r)))
    assert out[-1]['sign']*out[-2]['sign']==-1
 return out
if __name__=='__main__':
 from core import write
 write('verified_root',test())
