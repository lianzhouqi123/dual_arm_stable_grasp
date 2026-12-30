import json,csv,os,numpy as np,scipy.linalg as la
from pathlib import Path
from functools import lru_cache
def save(k,r):Path(k+'.json').write_text(json.dumps(r,indent=1,ensure_ascii=False,default=lambda x:x.tolist(),allow_nan=False))
def write(k,r):
 with open(k+'.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(y for x in r for y in x)));w.writeheader();w.writerows(r)
def read(k):return list(csv.DictReader(open(k+'.csv')))
def rho(A):return max(abs(la.eigvals(A)))
def op(A):return la.svdvals(A)[0]
sym=lambda A:(A+A.T)/2
def high(A):return la.eigvalsh(sym(A))[-1]
def diag(v):return np.diag(v)
def idx(A,x,y):return A[np.ix_(x,y)]
def gains(A,c):
 return np.array([[max(0,high(-idx(A,x,y))) if i==j else op(idx(A,x,y)) for j,y in enumerate([c,~c])] for i,x in enumerate([c,~c])])
@lru_cache(None)
def digital(N):
 a=json.load(open('storage_matrices.json'))*(N//6)
 A=la.block_diag(*[np.array(z['A']) for z in a]);b=la.block_diag(*[np.array(z['b'])[:,None] for z in a])
 X=np.eye(6*N);Y=np.zeros((6*N,10*N));U=[];V=[]
 for i in range(10):
    X=A@X;Y=A@Y;Y[:,i*N:(i+1)*N]+=b;U.extend(X[5::6]);V.extend(Y[5::6])
 return X,Y,np.array(U),np.array(V)
def assemble(z):
 Q=z['Q'];N=len(Q);v=10*N;l=int(z['nx']);M=z['M'];T=z['T'];L=z['leak']
 D=M[:v,:v];B=M[v:v+l,:v];C=M[:v,v:];A=M[v:v+l,v:]
 if not C.size:return D,B,C,A,0,0
 W=[];E=np.zeros((v,len(L)*60));i=0;w=M[v+l:];err=0
 for b,s in enumerate(z['sizes']):
    psi=z['psi'][:,i:i+s];U=la.qr(psi.T,mode='economic')[0]
    err=max(err,op(psi-psi@U@U.T))
    W.append(np.einsum('ij,ikl->jkl',U,w[6*i:6*(i+s)].reshape(s,6,-1)).reshape(60,-1))
    for k,t in enumerate(psi@U):
        E[k*N+6*(b//4):k*N+6*(b//4+1),60*b:60*(b+1)]=np.kron(t,np.eye(6))*L[b]**k
    i+=s
 for k in range(10):
    sl=slice(N*k,N*(k+1));E[sl]=Q@la.solve(la.block_diag(*T[k]),E[sl])
 F=np.vstack([B,np.vstack(W)[:,:v]]);R=np.vstack([A,np.vstack(W)[:,v:]])
 G=F@E;G[l:]+=diag(np.repeat(L**10,60))
 return D,F,np.hstack([C,D@E]),np.hstack([R,G]),err,E
def joint(A,B,C,D,N):
 X,Y,U,V=digital(N)
 R=la.solve(np.eye(len(D))-V@D,np.c_[V@C,U])
 return np.vstack([np.c_[A,np.zeros((len(A),len(X)))]+B@R,np.c_[Y@C,X]+Y@D@R]),R
def obstacle(D,N,T):
 v=len(D);c=np.arange(v)%N<6
 Tc=la.block_diag(T,np.eye(N-6));shift=np.eye(10,k=-1)
 H=D-np.kron(shift,Tc);F=gains(H,c);a=np.where(c,.15,1.15);ax=a+1.25*(np.arange(v)%6>=3);b=4+16*(np.arange(v)%6>=3)-np.where(c,.25,.5)
 E=np.kron(np.eye(10)-shift,np.eye(N));S=diag(ax)+E.T@diag(b)@E
 def val(P):
    L=la.cholesky(P,lower=True);U=la.solve_triangular(L,np.eye(v),lower=True);M=U@H@U.T
    return rho(gains(M,c)),high(-M)
 R=diag([1/.15,1/1.15])@F
 ca,ia=val(diag(ax));cd,id0=val(S)
 return H,Tc,dict(hcc=F[0,0],hci=F[0,1],hic=F[1,0],hii=F[1,1],ccRatio=R[0,0],iiRatio=R[1,1],product=F[0,1]*F[1,0],allow=(.15-F[0,0])*(1.15-F[1,1]),uniform=op(H)/.15,rhoH=rho(R),signed=val(diag(a))[1],axis=ca,axisSigned=ia,diff=cd,diffSigned=id0,cancel=op(idx(H,c,~c)+idx(H,~c,c).T)/(F[0,1]+F[1,0]))
def scale(A,s):return A*s[None,:]/s[:,None]
def metric(A,B,C,H,Tc,s,mode):
 N=len(Tc);v=len(H);c=np.arange(v)%N<6
 A=la.block_diag(A,np.zeros_like(Tc));B=np.vstack([B,np.eye(v)[-N:]]);C=np.c_[C,-np.vstack([Tc,np.zeros((v-N,N))])]
 s=np.r_[s,np.ones(N)];A=scale(A,s);B=B/s[:,None];C=C*s
 if mode=='balanced':
    _,(k,_)=la.matrix_balance(A,permute=False,separate=True);A=scale(A,k);B=B/k[:,None];C=C*k
 if mode=='stein':
    P=la.solve_discrete_lyapunov(A.T,np.eye(len(A)))
    L=la.cholesky(sym(P));I=la.inv(L);A=L@A@I;B=L@B;C=C@I
 a=op(A);b=np.array([op(B[:,x]) for x in [c,~c]]);t=np.array([op(C[x]) for x in [c,~c]]);F=gains(H,c)
 K=np.vstack([np.r_[a,b],diag([1/.15,1/1.15])@np.c_[t,F]])
 r=dict(metric=mode,alpha=a,bc=b[0],bi=b[1],cc=t[0],ci=t[1],rhoK=rho(K),**dict(zip(['hcc','hci','hic','hii'],F.ravel())))
 if a<1:
    Z=np.outer(t,b)/(1-a);G=F+Z;u,w=[.15,1.15]-G.diagonal()
    r.update(zip(['gcc','gci','gic','gii'],G.ravel()));r.update(zip(['viaCC','viaCI','viaIC','viaII'],Z.ravel()));r.update(mc=u,mi=w,prod=G[0,1]*G[1,0],allowed=u*w,gccRatio=G[0,0]/.15,giiRatio=G[1,1]/1.15,crossRatio=G[0,1]*G[1,0]/(u*w))
 else:r['G']='undefined alpha>=1'
 return r
def compressed(z):
 M=z['compact'];v=len(z['Q'])*10;l=int(z['nx']);D=M[:v,:v];A=M[v:,v:];B=M[v:,:v];C=M[:v,v:];L=z['leak'];N=v//10
 if not C.size:return D,B,C,A
 E=np.zeros((v,60*len(L)));i=0
 for b,s in enumerate(z['sizes']):
    psi=z['psi'][:,i:i+s];U=la.qr(psi.T,mode='economic')[0];i+=s
    for k,t in enumerate(psi@U):E[k*N+6*(b//4):k*N+6*(b//4+1),60*b:60*(b+1)]=np.kron(t,np.eye(6))*L[b]**k
 for k in range(10):
    sl=slice(N*k,N*(k+1));E[sl]=z['Q']@la.solve(la.block_diag(*z['T'][k]),E[sl])
 G=B@E;G[l:]+=diag(np.repeat(L**10,60))
 return D,B,np.c_[C,D@E],np.c_[A,G]
