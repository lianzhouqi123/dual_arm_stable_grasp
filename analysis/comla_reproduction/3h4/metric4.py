from direct import *
from direct import mat,pd,eye
from flint import arb
Ls=[10,30,50,100]
def verify(name):
 z=dict(np.load(name));K=z['K'];t=int(z['t']);r=[]
 def dot(x):return x.transpose()*x
 I=eye(12)
 # certify Gram model with explicit binary64 rows
 X=mat(z['X']);G=dot(X);V=mat(K).transpose();T=dot(V*X)
 norm=la.eigvalsh(K.T@K)[-1]
 pd(2*I-dot(mat(K)),2*np.eye(12)-K.T@K)
 A0=z['X'];G0=A0.T@A0;Z=K.T@A0
 for l in Ls:
    x=z['x'+str(l)];Y=z['Y'+str(l)];R=z['H'+str(l)]
    u=K.T@x;C=sym(Y.T@R);B=Y.T@Y;A=x.T@x-.9999*G0-C
    F=A+t*(u.T@u-Z.T@Z);b=la.eigvalsh(F,B)[-1]
    p=mat(x);y=mat(Y);c=y.transpose()*mat(R)
    W=G*arb('.9999')-dot(p)+(c+c.transpose())/2+dot(y)*arb('.09')+t*(T-dot(V*p))
    gap=-high(F-.09*B)
    q=mat(la.eigh(A,B)[1][:,-1,None])
    bad=(q.transpose()*(dot(p)-G*arb('.9999')-(c+c.transpose())/2-dot(y)*arb('.18'))*q)[0,0]
    assert bad>0
    r.append(dict(N=l,identityLower=float(bad.lower()),t=t,mx=1,Mx=1+t*norm,condition=1+t*norm,upper=1+2*t,b=max(0,b),raw=b,gap=gap,res=op(u),strict=pd(W,.09*B-F) if gap>0 else None))
 return r
def run():
 from lift import root,tangent
 f=root/'P1';get=lambda k:dict(np.load(f/f'X12000_{k}.npz'))
 x=get('zero');X=np.stack([np.hstack(tangent(get(f'fine{i}_1'),get(f'fine{i}_-1'),2))/2e-5 for i in range(12)],-1)
 start=X[1];end=np.hstack([X[1+l//10] for l in Ls]);Q=la.orth(end)
 K=la.qr(start-Q@(Q.T@start),mode='economic')[0]
 gram=lambda t:t.T@t
 t=[];data=dict(X=start,K=K)
 for l in Ls:
    z=np.load(f'key/stable_P1_12000_fine_{l}.npz');y=z['Y'];h=z['H'];u=X[1+l//10]
    A=gram(u)-.9999*gram(start)-sym(y.T@h)-.09*gram(y);B=gram(K.T@start)-gram(K.T@u)
    t.append(la.eigvalsh(A,B)[-1])
    for k,v in zip('xYH',[u,y,h]):data[k+str(l)]=v
 t=int(np.ceil(max(t)*1.2));name='key/metric.npz';np.savez_compressed(name,**data,t=t);write('metric_cross',verify(name))
 rows=[]
 for key in ['worst','tiny','finite0','finite1']:
    for s in [1,-1]:
        b=get(key+'_'+str(s));v=np.hstack(tangent(b,x,2));w=t*((v@K)**2).sum(1)
        for r in read('finite'):
            if r['case']!='P1' or r['j']!='12000' or r['key']!=key or float(r['h'])!=b['h']:continue
            l=int(r['L']);a=float(r['A'])+w[1+l//10]-w[1]
            rows.append(dict(key=key,h=b['h'],N=l,boost=w[1],end=w[1+l//10],bObs=max(0,a/float(r['B'])),deltaV=float(r['dV'])+w[1+l//10]-w[1]))
 write('cross_check',rows)
if __name__=='__main__':run()
