"""Reuse G2-B compute; explicit LEGACY, optional transition, real apply port."""
import ast
import inspect
import textwrap
import time
from developsuit.g2b_n3 import runtime as original
from developsuit.g2b_n3.primary import nominal_references
from developsuit.controllers.relative_admittance_reference import motion_jets,from_common
from .common import *
from .transition import TransitionHF,fast_bounds,certify


def specialized_compute():
    source=textwrap.dedent(inspect.getsource(original.Runtime.compute));tree=ast.parse(source);count=0
    class Change(ast.NodeTransformer):
        def visit_Assign(self,node):
            nonlocal count
            if len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='corrections':
                count+=1;node.value=ast.IfExp(test=ast.Attribute(value=ast.Name(id='self',ctx=ast.Load()),attr='secondary_enabled',ctx=ast.Load()),
                    body=node.value,orelse=ast.parse('np.zeros((n,6))',mode='eval').body)
            return self.generic_visit(node)
    tree=ast.fix_missing_locations(Change().visit(tree));assert count==1
    namespace=dict(original.Runtime.compute.__globals__);namespace['bridge_extrema']=fast_bounds
    exec(compile(tree,__file__+':compute','exec'),namespace)
    return namespace['compute'],dict(base_source=source,effective_source=ast.unparse(tree),
        changes='one optional Secondary execution bypass; bounds logging uses conservative Bernstein envelope, exact root check at apply; all original Primary/HF/REF1/RBF arithmetic retained')


class Runtime(original.Runtime):
    _original_compute,source_record=specialized_compute()

    def __init__(self,*args,secondary_enabled=True,transition_enabled=False,**kwargs):
        if kwargs.pop('projection','legacy_eef')!='legacy_eef':raise ValueError('G2-B2 permits LEGACY_EEF only')
        super().__init__(*args,projection='legacy_eef',**kwargs)
        self.secondary_enabled=secondary_enabled;self.transition_enabled=transition_enabled
        if transition_enabled:self.hf_nodes=[TransitionHF(n) for n in self.hf_nodes]
        self.last_reference_jet=None;self.last_applied_tick=None;self.last_row=None

    def compute(self,desired_pose,desired_twist,desired_acc,*,packets=None,task_time=None):
        start=time.perf_counter();task_time=8.5+self.tick*DT if task_time is None else task_time
        previous=np.array([[n.x.copy(),n.v.copy(),n.acceleration.copy()] for n in self.hf_nodes])
        raw_previous=np.array([[n.core.x.copy(),n.core.v.copy(),n.core.acceleration.copy()] for n in self.hf_nodes])
        if self.transition_enabled:
            for n in self.hf_nodes:n.time_s=task_time
        row=self._original_compute(desired_pose,desired_twist,desired_acc,packets=packets)
        nominal=nominal_references(np.asarray(desired_pose),np.asarray(desired_twist),np.asarray(desired_acc),np.asarray(self.calibration['grasps']))
        R=f.quat2mat(desired_pose[3:]);owned=row['REF1']['COM_reference_owned'];local=[]
        for i,jet in enumerate(owned):
            _,inverse=motion_jets(R,desired_twist[3:],desired_acc[3:],self.calibration['grasps'][i,:3]-self.calibration['com'])
            local.append(from_common(*jet,inverse))
        local=np.array(local) if self.secondary_enabled else np.zeros((self.n,3,6))
        hf_current=np.array([[n.x.copy(),n.v.copy(),n.acceleration.copy()] for n in self.hf_nodes])
        checks=[]
        if self.secondary_enabled:
            for i,node in enumerate(self.hf_nodes):
                checks.append(certify(previous[i],hf_current[i],node.parameters))
                ref_previous=np.zeros((3,6)) if self.last_reference_jet is None else self.last_reference_jet[i]
                checks.append(certify(ref_previous,local[i],node.parameters))
        row.update(task_time_s=task_time,nominal_pose=nominal[0],nominal_twist=nominal[1],nominal_acceleration=nominal[2],
            hf_previous_reference_jet=previous,hf_raw_previous_jet=raw_previous,hf_interface_reference_jet=hf_current,
            hf_raw_jet=np.array([[n.core.x.copy(),n.core.v.copy(),n.core.acceleration.copy()] for n in self.hf_nodes]),
            REF1_local_reference_jet=local,previous_REF1_local_reference_jet=np.zeros_like(local) if self.last_reference_jet is None else self.last_reference_jet.copy(),
            reference_bounds_valid=all(c['passed'] for c in checks),
            reference_interval_position=np.array([c['position'] for c in checks]),reference_interval_velocity=np.array([c['velocity'] for c in checks]),
            transition_active=np.array([n.active if self.transition_enabled else False for n in self.hf_nodes]),
            actual_stitched_EEF_Common=row['correction'].mean(axis=0),
            full_coordinated_EEF_Common=row['REF1']['correction'].mean(axis=0),
            RBF_weight_norm=np.array([[np.linalg.norm(n.weights[b]) for b in ('M','C','B','G')] for n in self.locals]),
            local_RBF_update_counts=np.array([n.update_count for n in self.locals]),
            dispatch_compute_total_s=time.perf_counter()-start)
        self.last_reference_jet=local.copy();self.last_row=row
        return row

    def apply(self,row,mount_reference=None):
        gate=json.loads((OUT/'GATE_RESULTS.json').read_text())
        if not all(gate['gates'][f'G{k}']['passed'] for k in range(1,8)):raise RuntimeError('prephysical gates incomplete')
        if row['tick']!=self.tick-1 or self.last_applied_tick==row['tick'] or abs(row['time_s']-float(self.data.time))>1e-9:raise RuntimeError('stale/repeated application')
        if not row['reference_bounds_valid']:raise RuntimeError('REFERENCE_TRANSITION_OR_BOUNDS_REJECTED')
        if not row['joint_limits_ok']:raise RuntimeError('G1 offline RM65 range diagnostic exceeded')
        if np.max(abs(row['actual_stitched_EEF_Common']))>1e-10:raise RuntimeError('actual distributed EEF Common residual')
        m,d=self.model,self.data
        if not all(d.eq_active[r['equality']] for r in self.entries):raise RuntimeError('grasp weld lost')
        q,v,t=d.qpos.copy(),d.qvel.copy(),float(d.time)
        d.ctrl[:]=0.;d.qfrc_applied[:]=0.;d.xfrc_applied[:]=0.
        mount=np.zeros((self.n,6)) if mount_reference is None else np.asarray(mount_reference)
        for i in range(self.n):
            suffix='' if i==0 else f'_{i+1}'
            gripper=m.joint('Left_1_Joint_gripper_left'+suffix).id
            actuator=m.actuator('gripper_left'+suffix).id
            d.ctrl[actuator]=18.*(-.4-d.qpos[m.jnt_qposadr[gripper]])-.9*d.qvel[m.jnt_dofadr[gripper]]
            ids=[m.joint(name+suffix).id for name in f.MOUNT1_JOINTS]
            d.qfrc_applied[m.jnt_dofadr[ids]]=m.jnt_stiffness[ids]*mount[i]
        d.ctrl[self.actuators.ravel()]=row['torque_requested']
        mujoco.mj_forward(m,d)
        if sum(w.number for w in d.warning) or not np.isfinite(np.r_[d.qpos,d.qvel,d.qacc,row['torque_requested']]).all():raise RuntimeError('pre-step finite/solver failure')
        mujoco.mj_step(m,d)
        self.acquisition.collect(m,d,sample_qpos=q,sample_qvel=v,sample_time=t)
        self.last_applied_tick=row['tick']
