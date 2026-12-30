from common7 import path7
from branches import *
import branches as b
from direct import normalize,Nmat
def flag(j):
 x=np.load(folder/f'R{j}.npz');R=normalize(x['R'])
 return x['change'].sum()+x['solver'].sum()>0 or la.eigvalsh(Nmat(R))[0]<(.182 if not g else .072)
def mass(t):
 y=mj.MjModel.from_binary_path(str(path7('P0',f'D{t}11')/'plant.mjb'))
 for k in ['body_mass','body_inertia','dof_damping','dof_frictionloss']:getattr(m,k)[:]=getattr(y,k)
 mj.mj_setConst(m,mj.MjData(m))
 sub=folder/('M'+str(t));sub.mkdir(exist_ok=True);b.folder=sub
 for j in [3000,12000]:
    direct(j);restore(j);go(j);np.savez(sub/f'bias{j}',bias=d.qfrc_bias,passive=d.qfrc_passive,obs=fb.obs,fd=fb.fd,tau=r.previous)
def launch():
 jobs=[]
 for f in folder.glob('R*.npz'):
    j=int(f.stem[1:])
    if flag(j):jobs.extend([(j,u) for u in (1e-5,1e-6)])
 pool(direct,jobs,5 if tag=='P1' else 3)
 if tag=='P1':
    pool(mass,[1,2,5,6,7],5)
    for j in [3000,12000]:
        restore(j);go(j);np.savez(folder/f'bias{j}',bias=d.qfrc_bias,passive=d.qfrc_passive,obs=fb.obs,fd=fb.fd,tau=r.previous)
 print('refined',len(jobs),flush=True)
