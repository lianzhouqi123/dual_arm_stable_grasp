from branches import *
def launch():
 a=[]
 for j in ([3000,8490,14420,15510,100] if tag=='P1' else [12000]):
    prepare(j,110);a+=list(range(j,j+110))
 if tag=='P1':a+=[(j,h) for j in [3000,3003,3006,3007,8490,15510,12000] for h in (1e-3,1e-5,1e-6)]
 pool(direct,a,7 if tag=='P1' else 3)
 print('extra completed',tag,flush=True)
