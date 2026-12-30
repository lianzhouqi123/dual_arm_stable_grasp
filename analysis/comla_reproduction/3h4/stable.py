from lift import *
from cases import scale4,cases
from direct import pd,mat,eye,Nmat
from flint import arb
def run():
 st=[];ft=[];rr=[];joint=[]
 for tag in live:
    f=root/tag
    for j in ([100,3000,8490,12000,14420,15510] if tag=='P1' else [12000]):
        def get(k):return dict(np.load(f/f'X{j}_{k}.npz'))
        x=get('zero');m=x['z'].shape[1];n=m//6;w=weight(n);a=params(m)[0];y=np.load(root.parent/(tag+'.npz'));lam=cases[tag][1]
        def direct(i):
            p=f/f'test{i}_1e-06.npz'
            return normalize(np.load(p)['R'] if p.exists() else returns[tag+'_'+str(i)])
        R=np.stack([direct(i) for i in range(j,j+110)])
        caps=[h41(t)['cap'] for t in R]
        rr.append(dict(case=tag,j=j,count=sum(u<a for u in caps),noPositive=sum(u<=0 for u in caps),minCap=min(caps),worst=j+np.argmin(caps),verified=min(h41(t)['verifiedA'] or 0 for t in R) or None))
        for key in ['finite0','finite1']+(['tiny','worst','math'] if j==12000 and tag=='P1' else []):
            for s in [1,-1]:
                b=get(key+'_'+str(s))
                Z=(b['z']-x['z']).reshape(111,n,6,6);mu=b['mu']-x['mu']
                _,h=digital(Z,mu)
                U=sum((u*u).sum(1) for u in tangent(b,x,n))
                t=budget(h,np.interp(np.arange(111),np.arange(0,111,10),U),R)
                u=y['u'][j:j+111].reshape(111,m)/np.tile(scale4,n)/lam+b['h']*b['u']/lam
                for L in [10,30,50,100]:
                    k=window(t,10,L,a)
                    ft.append(dict(case=tag,j=j,key=key,h=b['h'],L=L,peak=abs(u).max(),rate=abs(np.diff(u,axis=0)).max(),switch=sum(x['sig'][:11+L]!=b['sig'][:11+L]),**k))
        for mode in (['h','fine'] if tag=='P1' and j in [3000,12000] else ['h']):
            cols=[];labels=[];switch=[]
            for i in range(m):
                if not (f/f'X{j}_{mode}{i}_1.npz').exists():continue
                p,q=[get(f'{mode}{i}_{s}') for s in [1,-1]];e=float(p['h'])
                def pred(t):return (t['sig']!=x['sig'])|(t['watch'][:,2]!=x['watch'][:,2])
                switch.append(pred(p)|pred(q));labels.append(i)
                cols.append([t/(2*e) for t in tangent(p,q,n)]+[(p['z'][:,:,5]-q['z'][:,:,5])*w/(2*e),(p['mu']-q['mu']).reshape(111,m)*w/(2*e)])
            *X,v,M=[np.stack(t,-1) for t in zip(*cols)]
            for L in [10,30,50,100]:
                ok=np.where(~np.any(np.stack(switch)[:,:11+L],axis=1))[0];r=dict(case=tag,j=j,mode=mode,N=L,n=len(ok),ids=str(np.array(labels)[ok]),cap=min(caps[10:L+10]));st.append(r)
                if not len(ok):continue
                Y=v[11:11+L,:,ok].reshape(-1,len(ok));H=(M[11:11+L]-R[10:10+L]@v[10:10+L])[:,:,ok].reshape(-1,len(ok))
                gram=lambda t:t.T@t
                G,E=[sum(gram(t[k][:,ok]) for t in X) for k in [1,1+L//10]]
                C=sym(Y.T@H);B=gram(Y);A=E-(1-eta)*G-C
                b,U=la.eigh(A,B);q=U[:,-1];q/=abs(q).max()
                r.update(b=max(0,b[-1]),minB=la.eigvalsh(B)[0],cond=np.linalg.cond(B),margin=a-max(0,b[-1]),gap=q@(A-a*B)@q)
                np.savez_compressed(f'key/stable_{tag}_{j}_{mode}_{L}',Y=Y,H=H,G=G,E=E,q=q,a=a)
 for name in ['digit','full']:
    load=lambda e:np.load(root/f'P1/joint_{name}_{e}.npz')
    x=load(0.)
    for e in [.001,-.001]:
        y=load(e);t=abs(y['obs']-x['obs'])
        joint.append(dict(key=name,h=e,switch=sum(y['sig']!=x['sig']),pos=t[:,:3].max(),rotation=t[:,3:12].max(),mu=t[:,12:24].max(),v=t[:,24:36].max(),tau=t[:,36:].max()))
 for k,z in zip(['stable','finite','refined','joint_test'],[st,ft,rr,joint]):write(k,z)
if __name__=='__main__':run()
