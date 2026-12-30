from cases import live
from collect import *
from power import digital,budget,window,weight,params,normalize
from scipy.signal import periodogram
from scipy.spatial.transform import Rotation
def rot(x,y):
 a=lambda w:Rotation.from_quat(np.roll(w.reshape(-1,4),-1,1))
 return (a(y).inv()*a(x)).as_rotvec().reshape(*x.shape[:-1],3)
def parts(x,y):
 n=x['z'].shape[1];d={k:x[k]-y[k] for k in ['q','vel','warm','packet','tw','reach','sq','pose']}
 def pose(k):return np.concatenate([d[k][...,:3],rot(x[k][...,3:7],y[k][...,3:7]),d[k][...,7:]],-1)
 def sq(x):return (x.reshape(len(x),-1)**2).sum(1)
 k=np.arange(16500);i=np.maximum(0,(k-1)//10*10);o=np.maximum(0,i-10)
 p=np.concatenate([pose('pose')/.003,d['tw']/.1],-1)
 return dict(position=sq(pose('q')/.003),velocity=sq(d['vel']/.1),warm=sq(d['warm']/10),packet=sq(pose('packet')/np.repeat([.003,.1,.005,.005,.1,.1,1.],6)),comm=sq(p[i])+sq(p[o])*(k%10!=0),reach=sq(delay(d['reach'])),sq=sq(delay(d['sq'])/.1))
def process(key):
 x=dict(np.load(root/(key+'.npz')));y=dict(np.load(root/(baseline(key)+'zero.npz')));n=x['I'].shape[1];t,l=jobs4[key];a=params(6*n)[0];u=x['u'][sl];s=old4 if l<0 else scale4*l
 rows=defaultdict(list)
 def put(table,**kw):rows[table].append(dict(case=key,**kw))
 power0=lambda x:rms(x[sl])
 d={k:x[k]-y[k] for k in ['I','E','W','tau','rate','pos','root','obs','fc','rbf','V','eq','mount']}
 nrm=np.sqrt(n);m=x['mount']/[.03]*1;m[:,:,3:]/=5
 def f(y):return power0(y[:,:,:3])/nrm
 def b(y):return power0(y[:,:,3:])/nrm
 check=js(root/(key+'.json'));q=x['q'];i=6+21*np.arange(n)[:,None]+np.arange(3);a0=x['root'][sl,:,13:];ad=d['root'][sl,:,13:]
 put('performance',lam=l,JF=f(d['I']),JM=b(d['I']),allocation=f(x['E']),allocationM=b(x['E']),dE=f(d['E']),dEM=b(d['E']),force=power0(x['W'][:,:3]),moment=power0(x['W'][:,3:]),dforce=power0(d['W'][:,:3]),dmoment=power0(d['W'][:,3:]),P=power0(x['pos']),R=power0(x['theta']),dP=power0(d['pos']),dR=power0(log(x['R']@tr(y['R']))),V=power0(x['V'][:,:3]),omega=power0(x['V'][:,3:]),eq=rms1(x['eq'][sl]),tau=rms1(x['tau'][sl]),rate=rms1(x['rate'][sl]),drate=rms1(d['rate'][sl]),HF=hf(d['rate']/np.sqrt(6*n)),totalHF=hf(x['rate']/np.sqrt(6*n)),rbf=rms1(x['rbf'][sl]),weights=mx(x['wt']),peakTau=mx(x['tau']),exceed=(abs(m)>1).any((1,2)).sum(),travel=mx(m),Zroot=rms1(a0[:,:,2]),dZroot=rms1(ad[:,:,2]),old0=f(y['I']),chassis=mx(q[:,i+1]-y['q'][:,i+1]),dFperLambda=f(d['I'])/l if l>0 else None,preMatch=mx(d['I'][:8500]),**check)
 for arm in range(n):
    for j in range(6):
        h=u[:,arm,j];z=ad[:,arm,j];w=np.r_[0,np.diff(h)]
        put('disturbance',arm=arm,axis=j,std=s[j],sample=h.std(),peak=mx(h),ratio=mx(h)/s[j],clipped=np.mean(abs(h)>=3*s[j]*(1-1e-12)),forcePeak=mx(h)*stiff4[j],du=mx(w)/s[j],root=rms1(a0[:,arm,j]),increment=rms1(z),mount=rms1(d['mount'][sl,arm,j]),velocity=rms1(d['root'][sl,arm,7+j]))
 F,px=periodogram(u,1000,axis=0);_,pz=periodogram(ad,1000,axis=0)
 np.savez_compressed('waves/'+key+'_psd',freq=F,input=px,acc=pz)
 if key in ['P1','Stress']:np.savez_compressed('waves/'+key+'_motion',u=u,acc=ad,mount=x['mount'],P=x['pos'],I=d['I'],E=d['E'])
 if key.startswith('B'):return rows
 for mode,z,mu in [('absolute',x['z'],x['mu']),('zero',y['z'],y['mu']),('pair',x['z']-y['z'],x['mu']-y['mu'])]:
    e,w=digital(z,mu);put('digital_identity',mode=mode,**e)
 U=parts(x,y);src=key if key in live else 'P1'
 R=np.load('key/returns.npz');M=np.broadcast_to(normalize(R[src+'_12000']),(16499,n*6,n*6)).copy();mask=np.zeros(16499,bool)
 if key in live:
    for k in R.files:
        if k.startswith(key+'_'):
            j=int(k.split('_')[1]);M[j]=normalize(R[k]);mask[j]=True
 h=budget(w,sum(U.values()),M)
 vv=w['v'][1:].reshape(-1,n,6);W=weight(n).reshape(n,6)
 mult=lambda k:((x['T']@x[k][...,None]-y['T']@y[k][...,None])[...,0]*W)[1:]
 pro=lambda b:(vv*b).sum((1,2))
 phys=(x['T'][:-1]@d['fc'][:-1,...,None])[...,0]*W
 h.update(physical=pro(phys)-h['returned'],observer=pro(mult('obs')-phys),allocation=-pro(mult('fd')))
 put('energy_closure',maxError=mx(h['close']),split=mx(h['cross']-h['physical']-h['observer']-h['allocation']),maxU=max(h['U']),maxT=max(h['T']),directTicks=sum(mask))
 for j in [0,100,3000,8490,8500,12000,14420,15510,0,8500]:
    if j in [0,8500] and any(r['j']==j for r in rows['trajectory_budget']):lengths=[16499-j]
    else:lengths=[10,30,50,100]
    for L in lengths:put('trajectory_budget',j=j,N=L,measured=int(mask[j:j+L].sum()),**window(h,j,L,a))
 np.savez_compressed('waves/'+key,**h,**U,mask=mask)
 if key=='P1':np.savez_compressed('key/main',z=x['z'],mu=x['mu'],z0=y['z'],mu0=y['mu'])
 return rows
if __name__=='__main__':
 r=defaultdict(list)
 for a in batch(process,list(jobs4),4):
    for k,v in a.items():r[k]+=v
 for k,v in r.items():co.write(k,v)
