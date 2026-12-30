from power import *
from scipy.sparse.linalg import eigsh,LinearOperator
def run(name):
 z=dict(np.load(Path(os.environ['R2H'])/(('refined_' if name in ['11_100','11_8500'] else '')+name+'.npz')))
 s=np.load(Path(os.environ['H3H'])/'key'/(name+'.npz'))['ss'];l=len(s);k=z['keep'];nx=len(k);X=np.zeros((len(z['A'][0]),l));X[k]=diag(s)[:nx];m=len(z['R'][0]);w=weight(m//6)
 P=z['V0'][nx:]*s;Y=[];H=[]
 for A,B,L,R in zip(z['A'],z['B'],z['L'],z['R']):
    v=P[5::6];r=L@X;P=z['Az']@P+z['bz']@(r+R@v)
    Y.extend(w[:,None]*P[5::6]);H.extend(w[:,None]*r);X=A@X+B@v
 err=la.norm(np.vstack([X[k],P])-z['Ve']@z['J']*s)
 X=X[k]/s[:nx,None];Y=np.stack(Y);H=np.stack(H);Q=la.qr(Y.T,mode='economic')[0];proj=lambda u:u-Q@(Q.T@u)
 def run0(u):
    v=proj(u);return proj(X.T@(X@v)-(1-eta)*np.r_[v[:nx],np.zeros(l-nx)])
 e,V=eigsh(LinearOperator((l,l),matvec=run0),1,which='LA',v0=np.ones(l));v=V[:,0];a=params(m)[0]
 M=X.T@X-diag(np.r_[np.ones(nx)*(1-eta),np.zeros(l-nx)])-sym(Y.T@H)-a*Y.T@Y
 np.savez_compressed(Path(os.environ['RR'])/(name+'_full'),X=X,Y=Y,H=H,s=s,v=v)
 np.savez('key/'+name+'_proof',x=v[:nx],end=X@v,y=Y@v,r=H@v,v=v)
 return dict(case=name,dim=l,a=a,lambdaMax=high(M),kernel=e[0],res=la.norm(run0(v)-e[0]*v),B=la.norm(Y@v)**2,cross=(Y@v)@(H@v),normEnd=la.norm(X@v),timing=err,largest=np.argmax(abs(v)),condition=np.linalg.cond(Y))
if __name__=='__main__':write('full',[run(t) for t in json.load(open(Path(os.environ['H2H'])/'configuration.json'))['jobs']])
