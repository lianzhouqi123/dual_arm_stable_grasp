from branches import *
from branches import go
from common7 import system
from pathlib import Path
def run(arg):
 j,key,u,v,h,damp=arg
 path=folder/f'X{j}_{key}.npz'
 if path.exists():return
 restore(j);out=[];xs=[];ws=[]
 if damp:m.dof_damping[(15+21*np.arange(n)[:,None]+np.arange(6)).ravel()]*=1+h
 for i in range(111):
    k=j+i
    if i%10==0:
        xs.append(np.concatenate([b.ravel() for b in state()]));ws.append(weights())
    drive=u[i]*h
    go(k,drive,v*h if i==10 else None)
    if not h:assert abs(fb.mu-mu[k]).max()<1e-8
    w=[]
    for a in eq:
        y=np.empty(nv);mj.mj_mulJacTVec(m,d,y,np.where((d.efc_type==0)&(d.efc_id==a),d.efc_force,0.));w.append(np.r_[y[:3],d.xmat[1].reshape(3,3)@y[3:6]+np.cross(d.xpos[1]-d.site_xpos[m.eq_obj1id[a]],y[:3])])
    site=d.site_xpos[m.eq_obj1id[eq]]
    I=system(np.array(w)[None],(site-d.xipos[1])[None])[0][0]
    out.append(dict(z=digital(),mu=fb.mu.copy(),obs=fb.obs.copy(),fd=fb.fd.copy(),T=fb.tr.copy(),tau=r.previous.copy(),I=I,pos=d.xipos[1].copy(),rot=d.xmat[1].copy(),sig=sig(),watch=[d.ncon,d.nefc,max(d.solver_niter),sum(d.warning.number),sum(sum(a.projection_count.values()) for a in r.locals)]))
 np.savez_compressed(path,x=xs,w=ws,h=h,u=u,v=v,**{k:np.stack([x[k] for x in out]) for k in out[0]})
def build(j,basis):
 z=np.zeros((111,N));q=np.zeros(N);a=[(j,'zero',z,q,0,False)]
 for sign in [1,-1]:
    for i,vec in enumerate(basis):
        b=z.copy();b[:10]=vec
        a.append((j,'h%d_%d'%(i,sign),b,q,sign*.001,False))
        if len(basis)==12 and j==12000:
            b=z.copy();b[10:20]=vec
            a.append((j,'u%d_%d'%(i,sign),b,q,sign*.001,False))
    for i,vec in enumerate([np.tile([1,0,0,0,0,0],n),np.tile([0,0,1,0,0,0],n)*np.repeat((-1.)**np.arange(n),6)]):
        b=z.copy();b[:10]=vec
        a.append((j,'finite%d_%d'%(i,sign),b,q,sign*.15,False))
    if tag=='P1' and j==12000:a.append((j,'d_%d'%sign,z,q,sign*.001,True))
 if tag=='P1' and j==14420:
    profile=np.minimum(1.,np.maximum(0,(3-abs(ref[8500+j:8510+j,:,0]/scale4[0]).max(1))/.15))
    for _,key,u,*_ in a:
        if key.split('_')[0] in ['finite0','h0','h3']:u[:10]*=profile[:,None]
 return a
def launch():
 if tag=='P1':
    prepare(12000,110);pool(direct,range(12100,12110),4)
    jobs=build(12000,np.eye(N))
    for j in [100,3000,8490,14420,15510]:jobs.extend(build(j,np.eye(N)[[0,2,4,6,8,10]]))
 else:jobs=build(12000,np.eye(N)[[0,2,6,8]])
 pool(run,jobs,6 if tag=='P1' else 2)
 print('jvp',len(jobs),flush=True)
