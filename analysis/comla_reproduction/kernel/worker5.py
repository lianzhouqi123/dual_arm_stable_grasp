import os,sys,time,json
from pathlib import Path
import numpy as np,mujoco,pinocchio
assert (mujoco.__version__,pinocchio.__version__)==('3.11.0','4.1.0')
h=Path(os.environ['H3']);root5=Path(os.environ['R5'])
label5,case5=sys.argv[1:];orig5=('B3' if label5=='B3' else 'V23')+'_'+case5
sys.argv=[sys.argv[0],orig5];dst5=root5/label5;dst5.mkdir(exist_ok=True)
gain5={'F00':[8,6,6,3,3,3],'F01':[8,8,8,3,3,3],'F10':[12,6,6,3,3,3],'F11':[12,8,8,3,3,3],'B3':None}[label5]
code5=(Path(os.environ['R3'])/'C'/(orig5+'.py')).read_text().replace("Path(os.environ['R3'])/'C'","dst5")
assert code5.count('controller=Feedback(')==1
code5=code5.replace('np.array(grasps))\n','np.array(grasps))\n        controller.alpha=np.array(gain5,float)\n')
assert code5.count('controller.alpha=')==1
code5=code5.replace('    native(m, d, *a, **kw)',"""    native(m, d, *a, **kw)
    stats5.append([d.time,d.ncon,d.nefc,d.solver_niter.max(),d.warning.number.sum(),np.max(abs(d.qvel)),np.max(abs(d.actuator_force))])
    if d.time>8.5005:
        tmp['monitor5']=np.array([*stats5[-1],int(d.eq_active[eq].all())])
        tmp['sites5']=d.site_xmat[rSites5].copy()""").replace('    global eq','    global eq,rSites5').replace('    eq = r.setup["equality_ids"]','    eq = r.setup["equality_ids"]\n    rSites5=r.setup["site_ids"]')
code5=code5.replace("('WM','Mnom','qfrc','rbf')","('WM','Mnom','qfrc')").replace('    monitor.append(v)',"    tmp['weightNorm5']=np.array([[np.linalg.norm(x) for x in l.weights.values()] for l in r.locals])\n    monitor.append(v)")
stats5=[];start5=time.time()
exec(compile(code5,'finite_worker','exec'))
np.save(out/'history5.npy',np.array(stats5))
(out/'entry5.json').write_text(json.dumps(dict(gain=gain5,seconds=time.time()-start5,epoch=start5,py=sys.executable,mj=mj.__file__,pin=pinocchio.__file__,source=digest(np.frombuffer(code5.encode(),dtype=np.uint8)))))
