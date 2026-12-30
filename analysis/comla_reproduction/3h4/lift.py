from direct import h41
from power import *
from cases import live
from results4 import rot
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation
root=Path(os.environ['RR'])/'local'
returns=np.load('key/returns.npz')
rows=[];fits=[];checks=[];pieces=[];force=[];tests=[]
groups=['position','velocity','warm','packet','comm','reach','sq','learning']
def tangent(p,q,n):
 nv=6+21*n
 def pose(x,y):
    return np.concatenate([x[...,:3]-y[...,:3],rot(x[...,3:7],y[...,3:7]),x[...,7:]-y[...,7:]],-1)
 def split(x):
    return [u.reshape(12,-1,k) for u,k in zip(np.split(x,np.cumsum([nv+1,nv,nv,43*n,13*n,6*n]),1),[nv+1,nv,nv,43,13,6,6])]
 a,b=split(p['x']),split(q['x'])
 return [((pose(x,y) if i in [0,3,4] else x-y)/s).reshape(12,-1) for i,(x,y,s) in enumerate(zip(a,b,[.003,.1,10,np.repeat([.003,.1,.005,.005,.1,.1,1.],6),np.repeat([.003,.1],6),1,.1]))]+[(p['w']-q['w'])/.01]
def calc(tag,j):
 def file(k):return root/tag/f'X{j}_{k}.npz'
 def get(k):
    path=file(k);physical=path.parent/'physical'/path.name
    return dict(np.load(physical if physical.exists() else path))
 x=get('zero');m=x['z'].shape[1];n=m//6;a,d,l=params(m);w=weight(n)
 names=['h'+str(i) for i in range(12 if tag=='P1' and j==12000 else 6 if tag=='P1' else 4)]
 s=len(names)
 if s==12:names+=['u'+str(i) for i in range(s)]+['d']
 data=[]
 for key in names+['finite0','finite1','worst','tiny','math']:
    if not file(key+'_1').exists():continue
    p,q=[get(key+'_'+str(sign)) for sign in [1,-1]];e=float(p['h'])
    sign=lambda f:(f(p)-f(q))/(2*e)
    def tr(k):return lambda t:(t['T']@t[k][...,None])[...,0].reshape(-1,m)*w
    X=[t/(2*e) for t in tangent(p,q,n)]
    checks.append(dict(case=tag,j=j,key=key,h=e,switch=sum((p['sig']!=x['sig'])|(q['sig']!=x['sig'])),iterations=sum((p['watch'][:,2]!=x['watch'][:,2])|(q['watch'][:,2]!=x['watch'][:,2])),peakP=abs(p['pos']-x['pos']).max(),peakR=abs((Rotation.from_matrix(p['rot'].reshape(-1,3,3))*Rotation.from_matrix(x['rot'].reshape(-1,3,3)).inv()).as_rotvec()).max(),peakI=abs(p['I'][:,:,:3]-x['I'][:,:,:3]).max() if 'site' in p else None,peakTau=abs(p['tau']-x['tau']).max(),even=la.norm(p['mu']+q['mu']-2*x['mu'])/la.norm(p['mu']-q['mu']),**dict(zip(groups,[la.norm(t[1]) for t in X]))))
    if key in names:data.append(X+[sign(lambda t:t['z']*w[None,:,None]),sign(lambda t:t['mu'].reshape(-1,m)*w),sign(tr('obs')),sign(tr('fd'))])
 *X,Z,M,O,F=[np.stack(t,-1) for t in zip(*data)]
 v=Z[:,:,5];R=np.stack([normalize(returns[tag+'_'+str(j+i)]) for i in range(10,110)])
 saved=dict(Z=Z,M=M,O=O,F=F,R=R,names=names)
 for L in [10,30,50,100]:
    sl=slice(11,11+L);Y=v[sl];r=R[:L]@v[10:10+L]
    gram=lambda y:y.T@y
    dot=lambda y:sym(np.einsum('tmi,tmj->ij',Y,y))
    G=np.stack([gram(t[1]) for t in X]);E=np.stack([gram(t[1+L//10]) for t in X]);C=dot(M[sl]-r);B=dot(Y)
    A=(E-(1-eta)*G).sum(0)-C;H=A-.9*a*B
    for key,u in dict(G=G,E=E,C=C,B=B,A=A,H=H).items():saved[key+str(L)]=u
    small=lambda x:x[:s,:s]
    w1,U=la.eigh(small(A),small(B));b=w1[-1];q=U[:,-1];q/=abs(q).max();q0=q;q=np.pad(q,(0,len(names)-s));val=lambda y:q@y@q
    cap=min(h41(t)['cap'] for t in R[:L]);h=val(H)
    g=val(G);u=val(E)-g
    meta=dict(case=tag,j=j+10,N=L)
    rows.append(dict(**meta,dim=s,b=max(0,b),raw=b,cap=cap,a=a,margin=a-max(0,b),minB=la.eigvalsh(small(B))[0],cond=np.linalg.cond(small(B)),res=la.norm((A-b*B)@q if len(names)==s else ((A-b*B)@q)[:s]),H=h,**dict(zip(groups,u))))
    zz=(Z@q).reshape(111,n,6,6);_,y=digital(zz/weight(n).reshape(n,6,1),(M@q/weight(n)).reshape(111,n,6))
    yy=budget(y,np.zeros(111),np.concatenate([np.zeros((10,m,m)),R]));d0=window(yy,10,L,a)
    pieces.append(dict(**meta,deltaU=u.sum(),deltaV=u.sum()+d0['dT'],initialU=g.sum(),observer=val(dot(O[sl])),allocation=-val(dot(F[sl])),**{k:d0[k] for k in ['cross','returned','B','spent','dT','epsV','epsD','Pz','Uz','close']}))
    saved['q'+str(L)]=q
    if L==100:
        fits.append(((E-G)[:,:s,:s],small(C+a*B-eta*G.sum(0)),tag,j,q0))
        if s==12:np.save('key/worst',q0)
    if s==12:
        Hf=H[s:,s:];tau=abs(Hf).sum(1);saved['tau'+str(L)]=tau
        force.append(dict(**meta,Du=9*sum(tau[:-1]),DuRate=.16*sum(tau[:-1]),Dtheta=tau[-1],slack=-high(Hf-diag(tau)),fullH=high(small(H))))
 np.savez_compressed(f'key/lift_{tag}_{j}',**saved)
def fit():
 cuts=[]
 for D,K,t,j,q in fits:
    c=q@D@q;k=q@K@q
    cuts.append(np.r_[c,k]);tests.append(dict(case=t,j=j+10,minResidual=np.minimum(.1*c,10*c).sum()-k))
 C=np.stack(cuts);z=linprog(np.zeros(8),C[:,:8],C[:,8],bounds=(.1,10))
 write('metric',tests);save('fit',dict(status=z.status,message=z.message,cuts=C))
if __name__=='__main__':
 for t in live:
    for j in ([100,3000,8490,12000,14420,15510] if t=='P1' else [12000]):calc(t,j)
 fit()
 for k,u in zip(['local','compatible','signed','forced'],[rows,checks,pieces,force]):write(k,u)
