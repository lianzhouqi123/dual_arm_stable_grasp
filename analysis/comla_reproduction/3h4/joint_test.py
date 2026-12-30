from branches import *
import jvp
def full(arg):
 key,e=arg
 restore(100)
 if key=='full':
    v=np.load('key/11_100_proof.npz')['v'];inject(sc*v[:nx]*e)
 else:
    # inject only the request component via virtual admittance velocity plus chi and filter histories unchanged
    from direct import weight
    vec=np.load('key/direct_vectors.npz')['P1_100'][:N]/weight(n)
    # adjust virtual velocity at entry through exact local RK4 gain
    from power import constants
    fb.state[:,6:]+=((vec/constants(n)[0][:,1,1]).reshape(n,6)/(fb.alpha*fb.k*D))*e
 out=[];sig0=[]
 for i in range(111):
    go(100+i);sig0.append(sig())
    out.append(np.r_[d.xipos[1],d.xmat[1],fb.mu.ravel(),fb.prev.ravel(),r.previous.ravel()])
 np.savez(folder/f'joint_{key}_{e}',obs=out,sig=sig0)
def launch():
 pool(full,[(key,e) for key in ['full','digit'] for e in [.001,-.001,0.]],3)
