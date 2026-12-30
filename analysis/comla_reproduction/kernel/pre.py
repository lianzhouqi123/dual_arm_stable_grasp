"""Unloaded chassis, mount and one arm. Reuse nominal XML subtree builder."""
from model import *
import inspect
import developsuit.runtime.local_observer_kinematics as lk
source=inspect.getsource(LocalCausalReconstruction).split('    def reconstruct')[0].replace('root = body_id == arm_root','root = False')
ns=vars(lk).copy();exec(source,ns)
class NominalPre:
 def __init__(self,n,i):
    first=6+21*i
    self.used=np.r_[0:3,9:16]
    self.m=m=ns['LocalCausalReconstruction'](n,2+17*i,[]).model
    assert m.nv==21
    m.dof_armature[:]=n.dof_armature[first:first+21]
    mj.mj_setConst(m,mj.MjData(m))
    self.d=mj.MjData(m);self.mass=np.empty((21,21));self.h=np.empty(21);self.first=True
 def dynamics(self,q,v):
    m,d=self.m,self.d
    d.qpos[:]=q;d.qvel[:]=v
    mj.mj_kinematics(m,d);mj.mj_comPos(m,d);mj.mj_comVel(m,d)
    mj.mj_crb(m,d);mj.mj_fullM(m,d,self.mass);mj.mj_rne(m,d,0,self.h)
 def compute(self,q,v,acc):
    if self.first:self.dynamics(q,v);self.first=False
    # Preserve the original one-step derived-array cache for M and h.
    answer=self.mass[np.ix_(self.used,self.used)]@acc+self.h[self.used]
    self.dynamics(q,v)
    return answer
def step(self,target):
    if not hasattr(self,'nominal'):
        n=mj.MjModel.from_xml_path(str(f.XML_DEFAULT));self.nominal=[NominalPre(n,i) for i in range(2)]
    error=target-self.data.qpos[self.qpos_adrs];self.integral+=error*.001
    acc=self.kp*error-self.kd*self.data.qvel[self.dof_adrs]
    for i,arm in enumerate(self.nominal):
        # Ideal chassis planar pose and relative mounting frame XYZ + intrinsic XYZ,
        # rates, arm and finger encoders. Scalar joints have nq=nv=1.
        start=6+21*i;s=slice(i*10,i*10+10)
        self.data.ctrl[self.actuator_ids[s]]=arm.compute(self.data.qpos[start+1:start+22].copy(),self.data.qvel[start:start+21].copy(),acc[s])
    self.action=target.copy();self.data.qfrc_applied[:]=0;self.data.xfrc_applied[:]=0
    mj.mj_step(self.model,self.data);self.step_count+=1
def install(frozen,anchor):
    from developsuit.p4_s3b.observer import GraspRotationMeasurementAdapter
    from interface import collect
    GraspRotationMeasurementAdapter.collect_local_measurement_packets=collect
    frozen._StandalonePregraspEnv.step=step
    old=frozen._run_precontroller_from_zero
    code=inspect.getsource(old)
    nominal=mj.MjModel.from_xml_path(str(f.XML_DEFAULT))
    targets=[]
    for site in frozen.GRASP_SITE_NAMES:
        idx=nominal.site(site).id
        targets.append(np.r_[nominal.site_pos[idx]+[0,0,.42],nominal.site_quat[idx]])
    scope=old.__globals__.copy();scope.update(fixed_target=np.array(targets),fixed_anchor=np.array(anchor))
    code=code.replace('align_target = np.vstack([env.site_pose(name) for name in GRASP_SITE_NAMES])','align_target = fixed_target.copy()').replace('"anchor_pose": object_pose()', '"anchor_pose": fixed_anchor.copy()')
    assert 'fixed_target' in code and 'fixed_anchor' in code
    exec(compile(code,'pre_nominal','exec'),scope);frozen._run_precontroller_from_zero=scope[old.__name__]
