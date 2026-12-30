from core import *
root=Path(os.environ['RR'])
Z=[dict(np.load(root/'snap'/f'11_{j}.npz')) for j in (8490,8500,8510)]
l=int(Z[0]['nx']);v=120
# Propagate full weight increments, then restrict to an invariant quotient
W=np.vstack([z['psi'] for z in Z]);Us=[];i=0
for s in Z[0]['sizes']:
 Us.append(la.qr(W[:,i:i+s].T,mode='economic')[0]);i+=s
outputs=[]
for j,z in enumerate(Z):
 M=z['M'];D=M[:v,:v];L=z['leak'];i=0;blocks=[];E=np.zeros((v,180*len(L)))
 for b,(U,s) in enumerate(zip(Us,z['sizes'])):
    blocks.append(np.einsum('ij,ikl->jkl',U,M[v+l+6*i:v+l+6*(i+s)].reshape(s,6,-1)).reshape(180,-1))
    for k,t in enumerate(z['psi'][:,i:i+s]@U):E[k*12+6*(b//4):k*12+6*(b//4+1),180*b:180*(b+1)]=np.kron(t,np.eye(6))*L[b]**k
    i+=s
 for k in range(10):
    sl=slice(12*k,12*(k+1));E[sl]=z['Q']@la.solve(la.block_diag(*z['T'][k]),E[sl])
 Y=np.vstack([M[v:v+l],*blocks]);B=Y[:,:v];G=B@E;G[l:]+=diag(np.repeat(L**10,180))
 A=np.c_[Y[:,v:],G];C=np.c_[M[:v,v:],D@E];J,_=joint(A,B,C,D,12)
 if not j:P=A;R=J;C0=C;B0=B
 else:
    if j==1:save('adjacent',dict(mu=op(C@B0),reach=op(C[:,l-24:l-12]@B0[l-24:l-12]),weights=op(C[:,l:]@B0[l:])))
    P=A@P;R=J@R
s=np.r_[Z[0]['sc'],np.full(len(P)-l,.01),np.ones(72)]
np.savez_compressed(root/'ordered',P=P,R=R,s=s)
save('ordered',dict(start=8490,periods=3,rhoA=rho(P),rhoJ=rho(R),propagation=op(scale(R,s))))
