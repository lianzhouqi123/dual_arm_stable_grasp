from branch import *
H6=C
H9=Path(os.environ["H9"])
R9=Path(os.environ["R9"])
G=["G4_11","G4_00"]
import adapter,mujoco,pinocchio
from controller9 import Shared
assert (mujoco.__version__,pinocchio.__version__)==('3.11.0','4.1.0')
scheme,tag=sys.argv[1:];assert scheme in ('REF','S') and tag in G
if scheme=='S':
 assert js(Path('qualified.json'))['pass']
os.environ.update(MODE8=scheme,SCHEME7='P0')
adapter.Feedback=Shared
def build9(c,g):
 r=adapter.configure(c,g)
 assert sha(H6/'adapted_compute.py')==hashlib.sha256(r.code.encode()).hexdigest()
 s=r.code.replace(' if comm:', ' inbox=[[] for _ in range(n)]\n if comm:',1).replace('for sender in range(n):','inbox[receiver].append(motion[receiver])\n   for sender in range(n):').replace('self.smoothers[receiver,sender].receive(decoded,tick)','self.smoothers[receiver,sender].receive(decoded,tick);inbox[receiver].append(decoded)').replace(' views=[];', ' self.fb.public(inbox,np.r_[desired_pose,desired_twist,desired_acc])\n views=[];').replace(' root_pose=np.array',' torque=self.fb.finish(torque,twists,Aexec,evals,self.estimator.com,self.estimator.mass,self.controller.v3.body_inertia)\n root_pose=np.array')
 env=r.compute.__globals__.copy();exec(s,env);r.compute=env['compute'].__get__(r)
 (R9/g/(c+'_'+tag[-2:])/'compute9.py').write_text(s)
 return r
code=(H6/'worker6.py').read_text().split("if __name__")[0]
code=code.replace("p=path6(c,g,b)","p=R9/g/(c+'_'+b)").replace("row.update(q=q","row.update(r.fb.record)\n    row.update(q=q").replace("sha(H6/'worker6.py')","sha(H9/'worker9.py')").replace('r=configure(c,g)','r=build9(c,g)').replace(' for x in v.values():',' r.fb.dump(p)\n for x in v.values():')
(R9/scheme).mkdir(exist_ok=True)
exec(code)
run(tag[:2],scheme,tag[3:])
