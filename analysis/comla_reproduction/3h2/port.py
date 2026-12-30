from dynamic7 import Dynamic
import os,time,numpy as np,pickle,copy,traceback,mujoco as mj
from pathlib import Path
from common7 import windows,signals
RR=Path(os.environ["RR"]);tag=os.environ["TAGH"];v,mu=signals(tag);snap={}
ticks=set(windows[tag])
ticks={j+k for j in ticks for k in range(11) if j+k<16500}
class Port(Dynamic):
 index=0;pert=None;closed=False
 def tick(self,res,fd,poses,J):
    a=super().tick(res,fd,poses,J);self.mu=a['preInput'];self.T=J.transpose(0,2,1)@a['inverse']
    self.fd=fd.copy();self.obs=res+fd;self.tr=a['trans'];self.jac=J.copy()
    if not self.closed:
        y=v[self.index].copy()
        if self.pert is not None:y+=self.pert[self.index-self.start]
        u=(a['inverse']@y[...,None])[...,0];tau=(J.transpose(0,2,1)@u[...,None]).ravel()
        a.update(after=y,direct=u,additional=tau)
    self.index+=1
    return a
def capture(r,j,fb,*args):
 global rt,ctl,aux
 rt,ctl,aux=r,fb,args
 if j==1:
    with open(RR/'logs'/(tag+'.fields'),'w') as f:
        for o in [r,r.controller,r.locals[0],r.locals[0].reference,r.hf_nodes[0],r.smoothers[0,1] if args else r.smoothers[0],fb]:
            print(type(o),[(k,type(x).__name__) for k,x in vars(o).items()],file=f)
        print(vars(r.smoothers[0,1] if args else r.smoothers[0]),{k:x.shape for k,x in r.locals[0].weights.items()},file=f)
 if j in ticks:
    try:
        d=r.data;m=r.model;state=np.empty(mj.mj_stateSize(m,mj.mjtState.mjSTATE_INTEGRATION));mj.mj_getState(m,d,state,mj.mjtState.mjSTATE_INTEGRATION)
        data=dict(state=state,packets=(r.acquisition if args else r.measurement_adapter).last_packets,smooth=r.smoothers,ctrl=vars(fb) if fb else {},reach=r.controller.reach_filter_state_by_arm,locals=[{k:x for k,x in vars(l).items() if k in ('weights','reference','update_count','projection_count')} for l in r.locals],other={k:x for k,x in vars(r).items() if isinstance(x,(int,float,np.ndarray))},hf=r.hf_nodes)
        snap[j]=copy.deepcopy(data)
    except Exception:traceback.print_exc()
