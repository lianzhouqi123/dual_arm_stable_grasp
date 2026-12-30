from common7 import path7,js
from core import *
import mujoco as mj
HH=Path(os.environ['HH'])
def run(file):
 tag,j=file.stem.rsplit('_',1);j=int(j);z=dict(np.load(file));p=path7('P0',tag);g=tag.startswith('G')
 m=mj.MjModel.from_binary_path(str(p/('model.mjb' if g else 'plant.mjb')));d=mj.MjData(m);state=mj.mjtState.mjSTATE_INTEGRATION
 def hist(k):return np.load(p/(k+'.npy'),'r')[j].copy()
 Q=z['Q'];N=len(Q);n=N//6
 if g:
    meta=js(p/'meta.json');eq=[x['equality'] for x in meta['arms']];act=np.ravel(meta['act']);ap=hist('applied')
 else:
    meta=js(p/'setup.json');eq=meta['equality_ids'];act=meta['arm_actuators'];ap=np.zeros(m.nv)
    ap[np.array(meta['mount_dofs'])]=np.array(meta['mount_stiffness'])*np.load(p/'disturbance/matched_disturbance.npz')['mount_reference'][8500+j]
 ctrl=hist('ctrl');K=la.block_diag(*z['T'][0])@Q.T;T=Q@la.block_diag(*hist('trans'))
 def sim(u):
    mj.mj_setState(m,d,z['state0'],state);d.ctrl[:]=ctrl;d.ctrl[act]+=K@u;d.qfrc_applied[:]=ap
    mj.mj_forward(m,d);mj.mj_step(m,d);force=[]
    for i in eq:
        w=np.empty(m.nv);mj.mj_mulJacTVec(m,d,w,np.where((d.efc_type==0)&(d.efc_id==i),d.efc_force,0.))
        force.extend(np.r_[w[:3],d.xmat[1].reshape(3,3)@w[3:6]+np.cross(d.xpos[1]-d.site_xpos[m.eq_obj1id[i]],w[:3])])
    return np.r_[T@force,d.qacc],(d.ncon,d.nefc,d.efc_state.tobytes(),max(d.solver_niter))
 y0,b0=sim(np.zeros(N));ref=max(abs(y0[N:]-hist('acc' if g else 'qacc')))
 def jac(s):
    y=np.empty((6,m.nv));mj.mj_jacSite(m,d,y[:3],y[3:],s);return y
 mass=np.empty((m.nv,m.nv));mj.mj_fullM(m,d,mass)
 # acceleration coordinates at payload COM
 P=np.eye(m.nv);mj.mj_jacBodyCom(m,d,P[:3],P[3:6],1);IP=la.inv(P)
 joint=(15+21*np.arange(n)[:,None]+np.arange(6)).ravel()
 base=np.setdiff1d(np.arange(6,m.nv),joint)
 ids=np.r_[base,joint,np.arange(6)];perm=IP[:,ids]
 M=perm.T@mass@perm;C0=np.vstack([jac(m.eq_obj1id[i])-jac(m.eq_obj2id[i]) for i in eq])@perm
 b=len(base);Jb=C0[:,:b];J=C0[:,b:-6];G=-C0[:,-6:].T
 Mb=M[:b,:b];C=M[b:-6,:b];Mr=M[b:-6,b:-6];Mo=M[-6:,-6:]
 U=la.solve(J,G.T);V=-la.solve(J,Jb);Y=la.solve(J.T,Mr@U);Z0=la.solve(J.T,C);Z1=la.solve(J.T,Mr@V);Z=Z0+Z1
 H=Mo+G@Y;D=G@Z;Kb=Mb+C.T@V+V.T@C+V.T@Mr@V
 S=Kb-D.T@la.solve(H,D);Pi=np.eye(N)-Y@la.solve(H,G)
 E=la.solve(J.T,K);bv=-la.solve(S,(Jb.T+D.T@la.solve(H,G))@E);av=la.solve(H,G@E-D@bv);F=Pi@(E-Z@bv)
 R=T@F
 drive=np.zeros((m.nv,N));drive[b:-6]=K
 kkt=la.solve(np.block([[M,C0.T],[C0,np.zeros((N,N))]]),np.vstack([drive,np.zeros((N,N))]))
 W=kkt[:-N];RK=T@kkt[-N:]
 # true aligned internal directions
 Ty=Q@la.block_diag(*[G[:,i:i+6] for i in range(0,N,6)])
 Di=la.inv(Ty)[:,6:];bi=-la.solve(S,Jb.T@Di);ai=-la.solve(H,D@bi);fi=Ty@Pi@(Di-Z@bi)
 align=kkt@la.solve(E,Di)
 ds=[];flags=[]
 for h in [1e-5,1e-4,.001]:
    cols=[];bad=0
    for u in h*np.eye(N):
        a,ba=sim(u);c,bc=sim(-u);cols.append((a-c)/(2*h));bad+=int(ba!=b0 or bc!=b0)
    ds.append(np.array(cols).T);flags.append(bad)
 Rm=ds[1][:N];Bm=ds[1][N:][base];Am=P[:6]@ds[1][N:]
 head=dict(tag=tag,j=j)
 rows['mechanical_elimination'].append(dict(**head,minH=la.eigvalsh(H)[0],condH=np.linalg.cond(H),minS=la.eigvalsh(S)[0],condS=np.linalg.cond(S),Jcond=np.linalg.cond(J),forceErr=op(R-RK),accErr=op(np.vstack([bv,U@av+V@bv,av])-W),alignErr=op(np.vstack([bi,ai,fi])-np.vstack([align[:b],align[m.nv-6:m.nv],Ty@align[m.nv:]])),GD=op(G@Di),actualGD=op(G@E[:,6:]),execMismatch=op(E-la.inv(T)),rawReplay=ref))
 rows['base_reaction'].append(dict(**head,Z=op(Z),inertia=op(Z0),kinematic=op(Z1),ratio=op(Z)/(op(Z0)+op(Z1)),GZ=op(D),PiZ=op(Pi@Z),alignedBase=op(bi),alignedLinear=op(ai[:3]),alignedAngular=op(ai[3:]),alignedError=op(fi-np.eye(N)[:,6:]),fixedLeak=op(la.solve(H,G@Di))))
 for name,force,bb,aa in [('rigid',R,bv,av),('KKT',RK,W[:b],W[-6:]),('MJ',Rm,Bm,Am)]:
    rows['direction_coupling'].append(dict(**head,model=name,cc=op(force[:6,:6]),ci=op(force[:6,6:]),ic=op(force[6:,:6]),ii=op(force[6:,6:]),iiError=op(force[6:,6:]-np.eye(N-6)),base=op(bb[:,6:]),linear=op(aa[:3,6:]),angular=op(aa[3:,6:]),chassis=op(bb.reshape(n,15,N)[:,:3,6:].reshape(-1,N-6)),mount=op(bb.reshape(n,15,N)[:,3:9,6:].reshape(-1,N-6))))
 rows['mechanical_return'].append(dict(**head,err=op(R-Rm),fro=la.norm(R-Rm)/la.norm(Rm),small=op(ds[0][:N]-Rm),large=op(ds[2][:N]-Rm),branch=flags,baseGap=op(bv-Bm),linGap=op(av[:3]-Am[:3]),angGap=op(av[3:]-Am[3:])))
 np.savez_compressed('mechanics/'+file.name,M=M,C=C0,K=drive,T=T,H=H,S=S,Z=Z,R=R,Rm=Rm,P=perm,base=base,joint=joint,ds=ds,damping=m.dof_damping,stiff=m.jnt_stiffness[m.dof_jntid],aligned=Di)
if __name__=='__main__':
 from collections import defaultdict
 rows=defaultdict(list);Path('mechanics').mkdir(exist_ok=True)
 for file in sorted((HH/'matrices').glob('*.npz')):run(file)
 for k,x in rows.items():write(k,x)
