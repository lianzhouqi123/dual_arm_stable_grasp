from core import *
from cases import *
from flint import arb,arb_mat,ctx
ctx.prec=160
def weight(n):return np.tile([1.,1.,1.,2.,2.,2.],n)
def normalize(R):
 w=weight(len(R)//6);return w[:,None]*R/w
def params(m):
 return (.18 if m==12 else .07),np.tile([.15]*3+[1.4]*3,m//6),np.tile([4.]*3+[20.]*3,m//6)
def Nmat(R):
 a,d,l=params(len(R));return np.block([[diag(d)+sym(R),R.T/2],[R/2,diag(l)]])
def mat(A):return arb_mat(np.asarray(A,float).tolist())
def eye(n):return mat(np.eye(n))
def pd(Y,V):
 # Y is a ball enclosure of an exactly symmetric target. V is only a preconditioner source.
 L=mat(la.inv(la.cholesky(sym(V))))
 a=(L.transpose()*Y*L).tolist()
 low=min(row[i]-sum(abs(x) for j,x in enumerate(row) if j!=i) for i,row in enumerate(a))
 assert low>0
 return float(low.lower())
def h41(R):
 m=len(R);a,d,l=params(m);F=Nmat(R);A=F-diag(np.r_[np.full(m,a),np.zeros(m)])
 w,Y=la.eigh(A);g=la.eigvalsh(diag(d)+sym(R)-R.T@diag(1/l)@R/4)[0]
 cap=la.eigvalsh(diag(d-.002)+sym(R)-R.T@diag(1/(l-.002))@R/4)[0]
 # strict verification uses exactly represented R and decimal constants enclosed by arb
 t=min(a,np.floor((cap-1e-6)*1e6)/1e6)
 def ballN():
    X=mat(R);Z=arb_mat(2*m,2*m)
    for i in range(m):
        for j in range(m):
            Z[i,j]=(X[i,j]+X[j,i])/2
            Z[i+m,j]=Z[j,i+m]=X[i,j]/2
        Z[i,i]+=arb(str(d[i]))-arb(str(t))-arb('.002');Z[m+i,m+i]=int(l[i])-arb('.002')
    return Z
 U=mat(R);s=op(R);bound=arb('2.1')
 return dict(schur=g,a=a,eps=.002,eig=w[0],margin=w[0]-.002,cap=cap,norm=s,verifiedA=t if t>0 else None,witness=pd(ballN(),F-diag(np.r_[np.ones(m)*t,np.zeros(m)])-.002*np.eye(2*m)) if t>0 else None,normTest=pd(eye(m)*bound**2-U.transpose()*U,4.41*np.eye(m)-R.T@R) if s<2.1 else None,asym=op(R-R.T),worst=Y[:,0])
def hist(selected=live):
 H=Path(os.environ['R2H']);d={}
 for name in (json.load(open(Path(os.environ["H2H"])/"configuration.json"))["jobs"] if os.environ["FULL"]=="1" else []):
    t,j=name.rsplit('_',1);j=int(j);p=H/(('refined_' if j in [100,8500] else '')+name+'.npz')
    for i,R in enumerate(np.load(p)['R']):
        f=f'{t}_{j+i}.npz';a=np.load((H/'fine'/f) if (H/'fine'/f).exists() else H/'steps'/f);m=len(R)
        R3=a['tests'][:m,7+a['M'].shape[1]+m:].T
        d['old_'+name+'_'+str(i)]=R;d['ind_'+name+'_'+str(i)]=R3
 for tag in selected:
    for f in sorted((Path(os.environ['RR'])/'local'/tag).glob('R*.npz')):
        d[tag+'_'+f.stem[1:]]=np.load(f)['R']
 np.savez_compressed('key/returns',**d)
def calculate():
 d=np.load('key/returns.npz');rows=[];vs={}
 for key in d.files:
    R=normalize(d[key]);a=h41(R);vs[key]=a.pop('worst')
    m=len(R);n=m//6
    if key.startswith(('old','ind')):Z=R
    else:
        U=la.null_space(np.ones((1,n)));Q=np.kron(np.vstack([np.ones(n)/np.sqrt(n),U.T]),np.eye(6));Z=Q@R@Q.T
    rows.append(dict(key=key,**a,ci=op(Z[:6,6:]),ic=op(Z[6:,:6])))
 write('direct_margin',rows);np.savez('key/direct_vectors',**vs)
if __name__=='__main__':hist();calculate()
