import jvp
def launch():
 jobs=[]
 for j in [12000,3000]:
    for i,v in enumerate(jvp.np.eye(12)):
        u=jvp.np.zeros((111,12));u[:10]=v
        for s in [1,-1]:jobs.append((j,f'fine{i}_{s}',u,0*v,s*1e-5,False))
 jvp.pool(jvp.run,jobs,6)
