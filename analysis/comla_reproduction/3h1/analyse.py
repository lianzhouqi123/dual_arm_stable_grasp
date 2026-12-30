from core import *
from collections import defaultdict
import multiprocessing as mp
from scipy.linalg import eig
RR=Path(os.environ['RR']);out=defaultdict(list)
def analyze(file):
 z=dict(np.load(file));tag,j=file.stem.rsplit('_',1);j=int(j);N=len(z['Q']);v=10*N;l=int(z['nx']);c=np.arange(v)%N<6
 M=z['M'];D,B,C,A,err,E=assemble(z);o=defaultdict(list)
 def push(k,**kw):o[k].append(dict(tag=tag,j=j,time=8.5+j*.001,**kw))
 assert np.max(abs(D[np.arange(v)[:,None]//N<=np.arange(v)[None,:]//N]))<1e-10
 y=np.array([D[i*N:i*N+6,(i-1)*N:(i-1)*N+6] for i in range(1,10)]);eig0,U=la.eigh(sym(y.mean(0)));T=(U*eig0.clip(0,1))@U.T
 ii=np.array([D[i*N+6:(i+1)*N,(i-1)*N+6:i*N] for i in range(1,10)])
 tail=D*(np.arange(v)[:,None]//N>1+np.arange(v)[None,:]//N)
 z['center']=T
 push('cycle_return',full=op(D),internal1=max(map(op,ii-np.eye(N-6))),common1=max(map(op,y)),center1=max(map(op,y-T)),tail=op(tail),projectionError=err,originalBranchCols=z['oldbr'].any((1,2)).sum(),finalBranchCols=z['branch'].any((1,2)).sum(),active=z['branch'][:,:,:6].any((1,2)).sum(),maxAsymV=z['asym'][:v].max(),nconMin=min(z['base'][:,0]),nconMax=max(z['base'][:,0]))
 if j:
    s=np.r_[z['sc'],np.full(len(A)-l,.01)]
    J,R=joint(A,B,C,D,N);nz=6*N;I=np.r_[0:l,len(A):len(J)];J0=J[np.ix_(I,I)]
    ss=np.r_[s,np.ones(nz)];JS=scale(J,ss)
    values,V=la.eig(JS);i=np.argmax(abs(values));w=V[:,i];rj=abs(values[i]);ra=rho(A)
    nv=(l-11*N)//3
    def share(k):return float(la.norm(w[k])**2)
    eigres=la.norm(JS@w-values[i]*w)
    push('stability_margin',rhoA=ra,rhoCL=rj,gap=1-rj,rhoReset=rho(J0),rhoHidden=max(z['leak']**10),rhoZ=rho(J[-nz:,-nz:]),phase=np.angle(values[i]),residual=eigres,plant=share(slice(0,2*nv)),warm=share(slice(2*nv,3*nv)),observer=share(slice(3*nv,l-4*N)),network=share(slice(l-4*N,l-2*N)),primary=share(slice(l-2*N,l)),weights=share(slice(l,len(A))),digital=share(slice(len(A),None)),rankWeight=len(A)-l)
    for name,X in [('joint',JS),('zOnly',J[-nz:,-nz:])]:
        radius=rj if name=='joint' else rho(X)
        if radius>=1:push('lyapunov_certificate',model=name,rho=radius,status='NO_FIXED_STRICT_P',rayleigh=1-radius**2)
        else:
            P=sym(la.solve_discrete_lyapunov(X.T,np.eye(len(X))));res=sym(P-X.T@P@X);lo=la.eigvalsh(res)[0];ev=la.eigvalsh(P)
            push('lyapunov_certificate',model=name,rho=radius,status='NUMERIC' if min(lo,ev[0])>0 else 'UNCERTAIN',minP=ev[0],maxP=ev[-1],minStein=lo,deltaNorm=np.sqrt(1+lo/ev[-1])-1)
    push('primary_contribution',nextMu=op(C@B),reach=op(C[:,l-2*N:l-N]@B[l-2*N:l-N]),reference=op(C[:,l-N:l]@B[l-N:l]),network=op(C[:,l-4*N:l-2*N]@B[l-4*N:l-2*N]),weights=op(C[:,l:]@B[l:]),direct=op(D),tail=op(tail),nextOverDirect=op(C@B)/op(D),A=op(A[:l,:l]),B=op(B[:l]),C=op(C[:,:l]),D=op(D))
    z['compact']=np.vstack([M[:v+l],np.c_[B[l:],A[l:,:l]]])
 for name,T0 in [('zero',np.zeros_like(T)),('PSD',T)]:
    H,Tc,info=obstacle(D,N,T0);push('direct_obstruction',center=name,**info)
    if j:
        for mode in ['scaled','balanced']+(['stein'] if ra<1 else []):push('comparison_gain',center=name,**metric(A,B,C,H,Tc,s,mode))
    for a,x in enumerate([c,~c]):
        for b,y1 in enumerate([c,~c]):
            L=idx(H,x,y1);f=op(L)
            push('directional_coupling',center=name,path='ci'[b]+'->'+'ci'[a],norm=f,signed=high(-L) if a==b else '',forceForce=op(idx(H,x&(np.arange(v)%6<3),y1&(np.arange(v)%6<3))),momentForce=op(idx(H,x&(np.arange(v)%6<3),y1&(np.arange(v)%6>=3))))
 for case,h,u,y2,br,dv in zip(*(z[f'val{i}'] for i in range(6))):
    pred=M[:v+l]@u
    if case==6:
        dv0=R[:,:l]@u[v:];pred+=M[:v+l,:v]@dv0
    rel=lambda x,y:la.norm(x-y)/max(la.norm(x),1e-12)
    push('jacobian_validation',test=case,h=h,muRel=rel(pred[:v],y2[:v]),xRel=rel(pred[v:]/z['sc'],y2[v:]/z['sc']),muAbs=la.norm(pred[:v]-y2[:v])*abs(h),branch=int(br[:6].any()),solver=int(br[-1]),vRel=rel(dv0,dv) if case==6 else '',work=-u[:v]@y2[:v])
 if j==0:z['compact']=M[:v+l]
 z.pop('M');np.savez_compressed(Path('matrices')/file.name,**z)
 print(file.stem,'ok',flush=True);return o
if __name__=='__main__':
 Path('matrices').mkdir(exist_ok=True)
 with mp.Pool(5) as pool:
    for d in pool.map(analyze,sorted((RR/'snap').glob('*.npz'))):
        for k,a in d.items():out[k]+=a
 for k,a in out.items():write(k,a)
