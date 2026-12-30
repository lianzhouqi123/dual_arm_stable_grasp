import os,sys
from pathlib import Path
scheme,tag=sys.argv[1:]
os.environ.update(MODE8=scheme,SCHEME7='P0')
R8=Path(os.environ['R8']);H8=Path(os.environ['H8'])
assert scheme in ['P0_REF','L','R'] and tag in ['G4_11','G4_00','D211','D200']
if scheme!='P0_REF':assert Path('qualified.json').exists()
if scheme=='R':assert Path('conditional.json').exists()
if tag.startswith('G'):
 import adapter
 from rotation8 import Control
 adapter.Feedback=Control
 orig=adapter.configure
 def build8(c,g):
    r=orig(c,g)
    assert adapter.sha(adapter.H6/'adapted_compute.py')==adapter.hashlib.sha256(r.code.encode()).hexdigest()
    r.code=r.code.replace(' root_pose=np.array',' torque=self.fb.finish(torque,twists,Aexec,evals,self.estimator.com,self.estimator.mass,self.controller.v3.body_inertia)\n root_pose=np.array')
    env=r.compute.__globals__.copy();exec(r.code,env);r.compute=env['compute'].__get__(r)
    (H8/('compute8_'+tag+'_'+scheme+'.txt')).write_text(r.code)
    return r
 code=(Path(os.environ['H6'])/'worker6.py').read_text().split("if __name__")[0]
 code=code.replace("p=path6(c,g,b)","p=R8/g/(c+'_'+b)").replace("row.update(q=q","row.update(r.fb.record)\n    row.update(q=q").replace("sha(H6/'worker6.py')","sha(H8/'worker8.py')").replace('r=configure(c,g)','r=build8(c,g)').replace(";assert sha(H6/'adapted_compute.py')==hashlib.sha256(r.code.encode()).hexdigest()","")
 (R8/scheme).mkdir(exist_ok=True)
 exec(code)
 run(tag[:2],scheme,tag[3:])
else:
 os.environ['R5']=str(R8);sys.argv=['worker5.py','F11',tag]
 def patch8(s):
    s=s.replace('from gain import Feedback','from rotation8 import Control as Feedback').replace('poses,J,grasps):','poses,J,grasps,twists,evaluations,local_executions,self):').replace("jacobians,self.calibration['grasps'])","jacobians,self.calibration['grasps'],twists,evaluations,local_executions,self)")
    s=s.replace("return base+tmp['additional']",'''A=np.array([o['v3_probe']['a_eef_self']+l['correction'] for o,l in zip(outputs,local_executions)])
    z=controller.finish(base+tmp['additional'],twists,A,evaluations,self.estimator.com_prior,self.estimator.payload_mass,self.controller.v3.body_inertia)
    tmp.update(controller.record)
    return z''')
    if scheme!='P0_REF':s=s.replace('reconstructed+tmp["additional"]','reconstructed+tmp["additional"]+tmp["filter8"]+tmp["extra8"]')
    return s
 code=(Path(os.environ['H5'])/'worker5.py').read_text().replace('dst5=root5/label5','dst5=root5/scheme').replace('stats5=[];', 'code5=patch8(code5)\nstats5=[];')
 exec(code)
