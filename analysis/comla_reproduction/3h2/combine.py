from core import *
from collections import defaultdict
from multiprocessing import Pool
HH=Path(os.environ['HH']);RR=Path(os.environ['RR'])
jobs=['11_100','11_8500','11_12000','11_14420','D111_12000','D211_12000','G4_11_12000']
def norm(A):return la.norm(A)
def err(x,y):
 a=norm(x-y);b=norm(y)
 return dict(absolute=a,relative=a/b if b>1e-8 else '',cosine=float(np.vdot(x,y)/(norm(x)*b)) if min(norm(x),b)>1e-8 else '')
def run(name):
 tag,j=name.rsplit('_',1);j=int(j)
 z=dict(np.load(HH/'matrices'/(name+'.npz')));N=len(z['Q']);n=N//6;nx=int(z['nx']);w=nx+2*N;l=w+40*N;nv=6+21*n
 old=z['compact'];h1D=old[:10*N,:10*N]
 rows=defaultdict(list);head=dict(tag=tag,j=j)
 def put(key,**x):rows[key].append(dict(**head,**x))
 def load(k):return dict(np.load(RR/'steps'/f'{tag}_{j+k}.npz'))
 def cut(a,i):return a[l+i*N:l+(i+1)*N]
 def lift(a):return np.c_[a,np.zeros((len(a),40*N))]
 def c(a,i):return lift(cut(a['M'],i))
 def blocks(a,k):
    psi=a0['psi'][k];i=0;phi=[]
    for b,size in enumerate(a0['sizes']):
        U=la.qr(a0['psi'][:,i:i+size].T,mode='economic')[0];phi.append(psi[i:i+size]@U);i+=size
    W=la.block_diag(*[np.kron(t,np.eye(6)) for t in np.array(phi).reshape(n,40)])
    G=a['U'][:l]@W;G[w:]+=np.diag(np.repeat(z['leak'],60))
    return np.c_[a['M'][:l],G],a['B'][:l],W
 a0=z
 azs=json.load(open('storage_matrices.json'))*n;Az=la.block_diag(*[s['A'] for s in azs]);bz=la.block_diag(*[np.array(s['b'])[:,None] for s in azs]);E=np.eye(6*N)[5::6]
 mech=dict(np.load('mechanics/'+name+'.npz'))
 # rigid comparison model: tangent subspace, frozen mass and geometry, passive damping and stiffness
 P=mech['P'];CC=mech['C'];M=mech['M'];K=mech['K'];Y=la.null_space(CC);Z=P@Y;d=Z.shape[1];inv=la.inv(Y.T@M@Y);F0=la.solve(CC@la.solve(M,CC.T),CC@la.inv(M))
 damp=P.T@diag(mech['damping'])@Z;stiff=P.T@diag(mech['stiff'])@Z
 ticket=K@la.inv(load(0)['K']);plant=np.block([[np.zeros((d,d)),np.eye(d)],[-inv@Y.T@stiff,-inv@Y.T@damp]])
 mat=la.expm(.001*np.block([[plant,np.vstack([np.zeros((d,N)),inv@Y.T@ticket])],[np.zeros((N,2*d+N))]]))
 mem=np.r_[nx-4*N:l];mm=len(mem);li=2*d+mm
 liftI=np.zeros((l,li));liftI[:2*nv,:2*d]=la.block_diag(Z,Z);liftI[mem,2*d:]=np.eye(mm)
 S=np.eye(l);AA=[];BB=[];Cs=[];Ls=[];Rs=[];comps=[];ideal=[];Btot=np.zeros((l,10*N));Ct=[];Dt=[];idealB=[];a=load(0)
 for k in range(10):
    b=load(k+1);A,B,W=blocks(a,k);C=c(a,4);Cp=c(b,4)
    L=Cp@A;R=Cp@B
    obs=c(b,2);des=c(b,3);coord=Cp-obs-des
    Fphys=b['T']@cut(a['B'],1)
    parts=[Fphys,obs@B-Fphys,coord@B,des@B]
    reach=-c(b,5)@B
    pack=dict(physical=parts[0],observer=parts[1],transform=parts[2],desired=parts[3],reachWithinDesired=reach,otherDesired=parts[3]-reach)
    for key,V in pack.items():
        mask=np.arange(N)%6>=3
        put('feedback_decomposition',phase=k,term=key,spectral=op(V),signed=np.vdot(R,V)/norm(R)**2,cross=op(V[6:,3:6]),crossSigned=np.vdot(R[6:,3:6],V[6:,3:6])/max(norm(R[6:,3:6])**2,1e-20))
    put('observer_derivatives',phase=k,Yx=norm(obs@A),Yv=op(obs@B),direct=op(Fphys),obsGap=op(parts[1]),KT=op(parts[2]),alloc=op(parts[3]),newPacket=op(des[:,nx-4*N:nx-2*N]@B[nx-4*N:nx-2*N]),cacheGain=op(des[:,nx-4*N:nx-2*N]),oldGain=op(des[:,nx:w]),sumError=op(R-sum(parts)),rigidGap=op(R-mech['R']) if not k else '')
    e=a['e'];eps=a['epsilon'];alpha=a['alpha'];rep=lambda key:np.tile(a[key],n)
    t=abs(e)/rep('error_scale');p1=(eps+alpha*t)*(eps+t)**(alpha-2);p2=-(1-alpha)*(2*eps+alpha*t)*(eps+t)**(alpha-3)*np.sign(e)/rep('error_scale')
    H=rep('lambda1')+rep('lambda2')*p1;Dr=rep('kr')+rep('ks')*(abs(a['sl'])<rep('phi'))/rep('phi')
    de=c(a,6);du=c(a,7);reach0=-a['T']@diag(Dr)@(du+diag(H)@de)/np.sqrt(n)
    ae=-diag(H)@du-diag(rep('lambda2')*a['vel']*p2)@de
    beta=1-np.exp(-.006*np.pi)
    put('primary_derivatives',phase=k,reachRel=norm(c(a,5)-reach0)/norm(reach0),aeRel=norm(ae-c(a,8))/norm(ae),filterError=norm(A[nx-2*N:nx-N]-(1-beta)*np.eye(l)[nx-2*N:nx-N]-beta*c(a,9)),sat=int(sum(abs(a['sl'])>=rep('phi'))),Kt=op(cut(a['M'],0)),Kd=op(des),Kf=op(A[nx-2*N:nx-N]),kappa=a['kappa'],directRef=op(B[nx-2*N:nx]),directWeights=op(B[w:]))
    truth=a['tests'];R3=truth[:N,7+w+N:].T
    for row in truth:
        i=int(row[0]);x=a['directions'][i];tx=x[:w];u=x[w:]
        for key,pred,true in [('AB',A[:w,:w]@tx+B[:w]@u,row[7:7+w]),('LR',L[:,:w]@tx+R@u,row[7+w+N:])]:
            put('matrix_validation',phase=k,block=key,direction=i,h=row[1],switch=int(row[2:6].any()),solver=int(row[6]),**err(pred,true))
    put('sampled_matrices',phase=k,A=norm(A),B=op(B),L=norm(L),R=op(R),RR3op=op(R-R3),RR3fro=norm(R-R3)/norm(R3),Rci=op(R[:6,6:]),Ric=op(R[6:,:6]),H1lag=op(R-h1D[(k+1)*N:(k+2)*N,k*N:(k+1)*N]) if k<9 else '',originalSwitch=a['watch'][:,1].sum(),finalSwitch=a['watch'][:,2:6].any(1).sum(),solver=a['watch'][:,6].sum())
    Ct.append(C@S);Dt.append(C@Btot);S=A@S;Btot=A@Btot;Btot[:,k*N:(k+1)*N]+=B
    AA.append(A);BB.append(B);Cs.append(C);Ls.append(L);Rs.append(R);comps.append(parts)
    # rigid C1: use physical force instead of sampled observer packet
    tau=np.c_[cut(a['M'],0),W]@liftI
    Ai=np.vstack([np.c_[mat[:2*d,:2*d],np.zeros((2*d,mm))]+mat[:2*d,2*d:]@tau,A[mem]@liftI])
    Bi=np.vstack([mat[:2*d,2*d:]@a['K'],np.zeros((mm,N))])
    forceMap=b['T']@F0;Xi=forceMap@(ticket@tau-np.c_[stiff,damp,np.zeros((nv,mm))])
    Li=Xi+(des+coord)@liftI@Ai;Ri=forceMap@ticket@a['K']+(des+coord)@liftI@Bi
    ideal.append(np.block([[Ai,Bi@E],[bz@Li,Az+bz@Ri@E]]))
    a=b
 Ct=np.vstack(Ct);Dt=np.vstack(Dt);keep=np.r_[0:nx,w:l]
 MA=S[np.ix_(keep,keep)];MB=Btot[keep];MC=Ct[:,keep]
 D1,B1,C1,A1=compressed(z);J,_=joint(MA,MB,MC,Dt,N);J1,_=joint(A1,B1,C1,D1,N)
 for key,pred,true in [('A',MA,A1),('B',MB,B1),('C',MC,C1),('D',Dt,D1),('joint',J,J1)]:
    put('cycle_composition',block=key,spectral=op(pred-true),**err(pred,true))
 # post-update product telescopes only after converting the final digital boundary
 Pj=np.eye(l+6*N);Pi=np.eye(li+6*N)
 for A,B,L,R,Mj in zip(AA,BB,Ls,Rs,ideal):
    Pj=np.block([[A,B@E],[bz@L,Az+bz@R@E]])@Pj;Pi=Mj@Pi
 q=np.r_[keep,l:len(Pj)];Pj=Pj[np.ix_(q,q)]
 V0=np.block([[np.eye(len(MA)),np.zeros((len(MA),6*N))],[bz@MC[:N],Az]])
 Ve=V0.copy();Ve[len(MA):,:len(MA)]=bz@Cp[:,keep]
 # old cache at phase 0 inactive
 residual=norm(Pj@V0-Ve@J)/norm(Ve@J)
 for key,T0 in [('C0',np.linalg.matrix_power(Az,10)),('C1_hybrid',Pi),('C2_pre',J),('H1_pre',J1)]:
    ev,V=la.eig(T0);i=np.argmax(abs(ev));r0=abs(ev[i]);v=V[:,i]
    put('stability_conditions',model=key,rho=r0,eigResidual=norm(T0@v-ev[i]*v),gap=1-r0,periodic='fails_point_estimate' if r0>=1 else 'Schur_numeric',timing=residual)
 np.savez_compressed(RR/(name+'.npz'),A=AA,B=BB,C=Cs,L=Ls,R=Rs,parts=comps,J=J,J1=J1,cycleI=Pi,ideal=ideal,Pj=Pj,V0=V0,Ve=Ve,keep=keep,Dt=Dt,h1D=h1D,Az=Az,bz=bz)
 print(name,residual,flush=True);return rows
if __name__=='__main__':
 rows=defaultdict(list)
 with Pool(5) as pool:
    for d in pool.map(run,jobs):
        for k,v in d.items():rows[k]+=v
 for k,v in rows.items():write(k,v)
