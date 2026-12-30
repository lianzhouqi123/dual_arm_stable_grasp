import jvp,numpy as np
from direct import weight
def launch():
 q=np.load('key/worst.npy');a=np.load('key/direct_vectors.npz')['P1_12010'][:12]/weight(2)
 jobs=[]
 for k,h in [('worst',.1),('tiny',.01),('math',.1)]:
    u=np.zeros((111,12));v=np.zeros(12)
    if k=='math':v=a
    else:u[:10]=q
    for s in (1,-1):jobs.append((12000,k+'_'+str(s),u,v,h*s,False))
 jvp.pool(jvp.run,jobs,3)
