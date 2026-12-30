from settings import phi,kb
from core import *
from collections import defaultdict
from multiprocessing import Pool
from common7 import path7
H=Path(os.environ['H2H']);D=Path(os.environ['R2H']);home=Path(os.environ['RR'])
jobs=json.load(open(H/'configuration.json'))['jobs']
inf=lambda M:la.norm(M,np.inf)
def calc(name):
 z=dict(np.load(D/(('refined_' if name in ('11_100','11_8500') else '')+name+'.npz')))
 tag,j=name.rsplit('_',1);j=int(j);tr=np.load(D/('traj'+name+'.npz'));ss=tr['ss'];d=len(z['bz'])//6;n=d//6;nv=6+21*n;nx=3*nv+66*n;w=nx+2*d;l=w+40*d
 idx=np.r_[z['keep'],l:l+6*d]
 E=np.eye(6*d)[5::6];b=z['bz'];az=z['Az'];joint=(15+21*np.arange(n)[:,None]+np.arange(6)).ravel()
 s=np.insert(ss,nx,np.tile(np.repeat([.003,.1],6),n))
 rows=defaultdict(list)
 def add(key,**kw):rows[key].append(dict(window=name,**kw))
 def reg(X,dim):
    i=np.arange(nx-d,nx);v=nv+joint
    Y=X.copy();Y[i]=X[v]-X[i];Y[:,v]+=Y[:,i];Y[:,i]*=-1
    return Y
 def step(k):
    a=f'{tag}_{j+k}.npz';return dict(np.load(D/('fine' if (D/'fine'/a).exists() else 'steps')/a))
 sub=np.r_[0:w,l:l+6*d];u=s[sub];ii=np.r_[0:nx,w:w+6*d]
 S=np.eye(len(s))[:,idx];Y=np.eye(len(sub))[:,ii];Z=Y.copy();Hhist=[];T=[];dd=[]
 if n==2:
    p=path7('P0',tag);dq=np.hstack([np.load(p/f'dq{i}.npy','r')[j:j+10] for i in range(n)])
    damp=np.load(H/'mechanics'/(name+'.npz'))['damping'][joint]
    cfg=np.load(home/'local/100_zero_0.npz')
 for k,(A,B,C,L,R) in enumerate(zip(*[z[x] for x in ['A','B','C','L','R']])):
    f=step(k);g=step(k+1)
    cp=np.c_[g['M'][l+4*d:l+5*d],np.zeros((d,40*d))]
    M=np.block([[A+B@E@b@C,B@E@az],[b@C,az]])
    add('matrix_reconstruction',ms=k+1,A=inf(A),B=inf(B),L=inf(L),R=inf(R),Ablock=inf(A[:,:w]-f['M'][:l]),Berr=inf(B-f['U'][:l]@f['K']),Lerr=inf(L-cp@A),Rerr=inf(R-cp@B),parts=inf(sum(z['parts'][k])-R),timing=inf(b@(cp@A-L))+inf(b@(cp@B-R)),switch=f['watch'][:,2:6].any(1).sum())
    S=M@S;F=M[np.ix_(sub,sub)];Y=F@Y;F0=F.copy()
    if n==2:
        G=np.vstack([f['U'][:w],np.zeros((6*d,d))]);eq=-A[nx-d:nx,:w].copy();eq[:,nv+joint]+=np.eye(d)
        e=np.hstack([np.load(p/f's_E{i}.npy','r')[j+k] for i in range(n)])
        slope=kb/phi/np.cosh(e/phi)**2
        F0[:,:w]+=G@(slope[:,None]*eq)
        Hhist=[F@x for x in Hhist]+[G@(-damp*dq[k])]
        T=[F@x for x in T]+[G]
    Z=F0@Z
    for typ,X,sc,ic in [('C',S,s,idx),('A',Y,u,ii)]:
        A1=reg(X,None)*sc[ic][None,:]/sc[:,None];q=inf(A1);m=(10 if k<9 else 1)-q
        t=free=budget=None
        if typ=='A' and n==2:
            def trans(V):
                V=V.copy();V[nx-d:nx]=V[nv+joint]-V[nx-d:nx];return V/u[:,None]
            V=trans(np.stack(Hhist,1));t=max(abs(V.sum(1)));free=inf(V);budget=inf(trans(np.hstack(T)))
        add('ordered_propagation',ms=k+1,route=typ,Q=q,worst=abs(A1).sum(1).argmax(),physical=inf(A1[:2*nv]),onlyPV=inf(A1[:2*nv,:2*nv]),cache=inf(A1[:,3*nv:nx-2*d]),warm=inf(A1[:,2*nv:3*nv]),ref=inf(A1[:,nx-d:nx]),digital=inf(A1[:,-6*d:]),fixed=t,independent=free,perNm=budget,withoutTanh=inf(reg(Z,None)*u[ii]/u[:,None]) if typ=='A' and n==2 else None)
        add('radius_feasibility',route=typ,ms=k+1,Q=q,Lambda=m+q,P=0,C=0,T=t,rho=0,marginR1=m,disc=m*m,lower=0 if m>0 else None,upper=1 if m>0 else None,rhoCeiling=m/t if t else None,feasible=m>0,scope='optimistic linear box; signed ceiling before clipping')
        if k==9:
            b0=.1*q;d0=max(0,q-.99)
            add('puub_certificate',route=typ,N=10,R=1,gamma=.99,b=b0,d=d0,r_inf_trial=max(b0,d0/.01),gap=1-max(b0,d0/.01),intersection='empty',strict=None,reason='nominal box support',level=4)
 J=z['J'];e,v=la.eig(scale(J,ss));i=np.argmax(abs(e));a=v[:,i];r=abs(e[i])
 def share(i,k):return float(la.norm(a[i:k])**2)
 add('spectral_diagnostics',H1=rho(z['J1']),pre=r,A=rho(Y[ii]),noTanh=rho(Z[ii]) if n==2 else None,regC=rho(reg(scale(J,ss),None)),eigRes=la.norm(scale(J,ss)@a-e[i]*a),product=inf(S[idx]-J)/inf(J),post=inf(z['Pj']@z['V0']-z['Ve']@J)/inf(z['Ve']@J),phys=share(0,2*nv),warm=share(2*nv,3*nv),packet=share(3*nv,nx-2*d),reach=share(nx-2*d,nx-d),sq=share(nx-d,nx),weights=share(nx,-6*d),digital=share(-6*d,None),condScale=ss.max()/ss.min(),condReg=10/.003)
 for y in tr['trial'][:18]:add('legacy_probe',ms=10*y[2],h=y[1],gain=la.norm(y[4:]/ss)/la.norm(tr['directions'][0]/ss))
 np.savez_compressed('key/'+name,J=J,ss=ss,A=Y[ii],direction=tr['directions'][0],trials=tr['trial'][:18],nx=nx,nv=nv)
 return rows
if __name__=='__main__':
 Path('key').mkdir(exist_ok=True);rows=defaultdict(list)
 with Pool(4) as pool:
    for ds in pool.map(calc,jobs):
        for k,x in ds.items():rows[k]+=x
 for k,x in rows.items():write(k,x)
