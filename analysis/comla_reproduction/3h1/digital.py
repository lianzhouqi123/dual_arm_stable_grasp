import sympy as s,numpy as np,json,scipy.linalg as la,sys,math
R=lambda x:s.Rational(str(x))
f=lambda x:np.array(x,float)
def axis(i,X=None):
 m,d,k,al=[R(row[i]) for row in [[27,7,2.2,.27,.65,.42],[900,230,75,9,21,14],[21000,5500,1800,210,510,340],[12,8,8,3,3,3]]]
 g=al*d*R('.2331273982527773');p=R('.9722950887688491')
 G=s.Matrix([[0,-k/g,0],[g/m,-d/m,-g/m],[0,0,0]])/1000
 B=sum([G**j/math.factorial(j) for j in range(5)],s.zeros(3))
 I=s.eye(6);h=I[:,0]+I[:,2];e=I[:,5]
 Z=s.eye(7);x=Z[6,:]-Z[5,:];w=2*p*Z[3,:]-p*p*Z[4,:]+R('.018')*(x-Z[2,:])
 y=B[:2,:]*Z[[0,1,6],:]
 M=s.Matrix.vstack(y,x,w,Z[3,:],y[1,:]-int(i<3)*w)
 A=M[:,:6];b=M[:,6];C=A[5,:];J=C-e.T
 u=R('.99997');dd,l=(R('.15'),4) if i<3 else (R('1.40'),20)
 L0=(I-A.T).inv()*C.T/2;P0=L0*L0.T/(L0.T*h)[0]
 U=I[:,1:].row_join(h);L=U.inv()[:5,:]
 def W(P):return u*P-A.T*P*A-dd*C.T*C-l*J.T*J
 if X is None:
    H=f(U.T*(W(P0)-I/100000)*U);F=f(L*A*U)/np.sqrt(float(u))
    Y=la.solve_discrete_are(F[:,:5],F[:,5:],H[:5,:5],H[5:,5:],s=H[:5,5:])
    X=[[str(v) for v in row] for row in -Y/float(u)]
 P=P0+L.T*s.Matrix(X).applyfunc(R)*L;V=W(P)
 assert P==P.T and A*h+b==h and 2*h.T*P*(I-A)==C and (h.T*P*h)[0]<72
 pairs=[P-e*e.T/2,V];mins=[[T[:j,:j].det() for j in range(1,7)] for T in pairs]
 assert min(sum(mins,[]))>0
 return dict(X=X,A=f(A).tolist(),b=f(b).ravel().tolist(),P=str(P.tolist()),W=str(V.tolist()),minors=[[str(x) for x in a] for a in mins],hp=float((h.T*P*h)[0]),eig=[la.eigvalsh(f(T))[0] for T in pairs])
if __name__=='__main__':
 a=[axis(i) for i in range(6)]
 json.dump(a,open('storage_matrices.json','w'),indent=1)
 r=dict(positive=72,exact=True,hPh=[x['hp'] for x in a],float_eig=[x['eig'] for x in a]);print(r);json.dump(r,open('digital_certificate.json','w'),indent=2)
