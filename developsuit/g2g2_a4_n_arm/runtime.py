"""Frozen Primary orchestration and new per-arm A4; no Secondary exchange."""
import copy,time
import mujoco
import numpy as np
from developsuit.g2b_n3.runtime import Runtime as OriginalRuntime
from developsuit.g2b_n3.network import Message
from developsuit.g2b_n3.primary import nominal_references
from developsuit.controllers.common_centered_eef_admittance_v1 import execute_incremental_arm_reference
from developsuit.runtime import local_fullband_plant as f
from developsuit.g1_n3.scene import ARM_LIMITS
from developsuit.controllers.local_admittance_primitives import quintic
from developsuit.g2b2_n3.transition import fast_bounds
from .local import LinearAdmittance,execute_local
from .common import DT,config

OWNED=('controller','locals','hf_nodes','smoothers','previous','tick','time_origin','last_motion_epoch','read_counts','last_applied_tick')
class Runtime(OriginalRuntime):
 def __init__(self,m,d,xml,cal,archived):
  super().__init__(m,d,xml,cal,tick=archived['state']['tick'],previous=archived['state']['previous'],primary_config=archived['state']['controller'],secondary_enabled=False)
  del self.ref
  for key in ('controller','locals','smoothers','previous','tick','time_origin','last_motion_epoch','read_counts'):
   setattr(self,key,copy.deepcopy(archived['state'][key]))
  self.network=copy.deepcopy(archived['state']['network']);self.acquisition=copy.deepcopy(archived['acquisition'])
  self.observer.estimate_count=archived['observer_count'];self.last_applied_tick=self.tick-1
  self.cfg=config();self.hf_nodes=[LinearAdmittance(self.cfg) for _ in range(self.n)]
  self.KP=np.array(self.cfg['A4']['local_KP']);self.KD=np.array(self.cfg['A4']['local_KD']);self.last_candidate=None
 def owned(self):return copy.deepcopy({k:getattr(self,k) for k in OWNED}),len(self.network),self.observer.estimate_count
 def install(self,s):
  state,count,observer_count=s
  for k,v in state.items():setattr(self,k,v)
  del self.network[count:];self.observer.estimate_count=observer_count
 def compute(self,desired_pose,desired_twist,desired_acc,task_time):
  started=time.perf_counter();m,d,n,tick=self.model,self.data,self.n,self.tick
  if abs(float(d.time)-(self.time_origin+tick*DT))>1e-9:raise RuntimeError('CONTROL_CLOCK_MISMATCH')
  packets=self.acquisition.last_packets
  if packets is None or len(packets)!=n:raise RuntimeError('MISSING_MEASUREMENT_PACKETS')
  ages=float(d.time)-np.array([p.timestamp for p in packets])
  if not (np.all(abs(ages-DT)<=1e-9) or (tick==0 and np.all(abs(ages)<=1e-9))):raise RuntimeError('STALE_MEASUREMENT_PHASE')
  if any(p.sample_available_time>float(d.time)+1e-9 for p in packets):raise RuntimeError('FUTURE_MEASUREMENT')
  kinematic_data=self.kinematic_snapshot()
  causal = getattr(self, 'comla_causal', False)
  if causal:
   poses,twists,jac,evals=self.observer.sense(self,kinematic_data)
  else:
   poses,twists,jac,evals=self.local_kinematics(kinematic_data)
  nominal_bias=self.bias.evaluate(kinematic_data)
  evals=[]
  for b,r in zip(self.bias.arms,self.entries):
   evals.append(b.evaluate(np.r_[kinematic_data.xpos[r['root']],kinematic_data.xquat[r['root']]],
    f._body_twist_world(m,kinematic_data,r['root']),kinematic_data.qpos[r['joint_qpos']],kinematic_data.qvel[r['joint_dof']]))
  contacts=self.observer.estimate(packets);comm=tick%10==0;network_start=len(self.network)
  if comm:
   if self.last_motion_epoch is not None and tick!=self.last_motion_epoch+10:raise RuntimeError('PRIMARY_MOTION_EPOCH')
   motion=[Message(i,tick//10,tick,float(d.time),1,np.r_[poses[i],twists[i]]) for i in range(n)]
   for receiver in range(n):
    for sender in range(n):
     if sender==receiver:continue
     wire=motion[sender].encode();decoded=Message.decode(wire)
     self.smoothers[receiver,sender].receive(decoded,tick)
     self.network.append(dict(tick=tick,receiver=receiver,sender=sender,kind=1,wire_bytes=len(wire),sequence=tick//10,time_s=float(d.time)))
   self.last_motion_epoch=tick
  outputs=[];estimates=[];motion_ages=[];previous_jets=[]
  for i in range(n):
   pp=np.empty((n,7));vv=np.empty((n,6));pp[i]=poses[i];vv[i]=twists[i]
   for j in range(n):
    if i==j:continue
    view=self.smoothers[i,j].sample(tick);pp[j]=view.eef_pose_world;vv[j]=view.eef_twist_world
    motion_ages.append((tick-view.target_packet_tick)*DT)
    if tick-view.target_packet_tick>=10:raise RuntimeError('STALE_PRIMARY_COMMUNICATION')
   estimate=self.estimator.estimate(pp,vv,float(d.time));estimates.append(estimate)
   out=self.controller.local(arm=i,desired_object_pose=desired_pose,desired_object_twist=desired_twist,
    desired_object_acceleration=desired_acc,paired_eef_poses_world=pp,paired_eef_twists_world=vv,
    estimate=estimate,own_jacobian=jac[i],own_bias_nominal=nominal_bias[6*i:6*(i+1)],arm_evaluation=evals[i])
   outputs.append(out);node=self.hf_nodes[i];previous_jets.append(np.array([node.x.copy(),node.v.copy(),node.acceleration.copy()]))
   node.observe(tick,contacts[i]-out['desired_contact']);self.read_counts[i]+=1
  np_,nv,na=nominal_references(np.asarray(desired_pose),np.asarray(desired_twist),np.asarray(desired_acc),np.asarray(self.calibration['grasps']))
  if causal:
   from developsuit.controllers.a4_local_admittance import execute_local as execute_causal
   local=[execute_causal(node,np_[i],nv[i],na[i],poses[i],twists[i],force_reference=False,feedback=True)
          for i,node in enumerate(self.hf_nodes)]
  else:
   local=[execute_local(node,np_[i],nv[i],na[i],poses[i],twists[i],self.KP,self.KD) for i,node in enumerate(self.hf_nodes)]
  corrections=np.array([r['correction'] for r in local]);primary=np.array([o['v3_probe']['a_eef_self'] for o in outputs]);Aexec=primary+corrections
  executions=[];proposals=[]
  for i,r in enumerate(self.entries):
   execution=execute_incremental_arm_reference(np_[i],nv[i],na[i],np_[i],nv[i],na[i],Aexec[i],evals[i].mass_qq,evals[i].jacobian_q,evals[i].frame_bias_acceleration,natural_hz=0.,jacobian_damping=.03)
   executions.append(execution);root=r['root'];rotation=f.quat2mat(kinematic_data.xquat[root]).T;bt=f._body_twist_world(m,kinematic_data,root)
   proposals.append(self.locals[i].propose(q=kinematic_data.qpos[r['joint_qpos']],dq=kinematic_data.qvel[r['joint_dof']],qddot_star=execution['qdd_star'],base_twist=np.r_[rotation@bt[:3],rotation@bt[3:]],gravity=rotation@np.asarray(m.opt.gravity)))
  static=np.concatenate([o['tau_static']-o['v3_probe']['tau_self']+e['tau_self'] for o,e in zip(outputs,executions)])
  tauP=np.concatenate([jac[i].T@(outputs[i]['u_P']/np.sqrt(n)) for i in range(n)])
  tauD=np.concatenate([jac[i].T@(outputs[i]['u_D']/np.sqrt(n)) for i in range(n)])
  RBF=np.concatenate([p['tau_E'] for p in proposals]);torque=nominal_bias+static+tauP+tauD+np.zeros(6*n)+RBF
  feedback = getattr(self, 'p0_feedback', None)
  if feedback is not None:
   p0=feedback.tick(np.array([node.last['residual'] for node in self.hf_nodes]),poses,jac)
   torque=torque+p0['p0_torque']
  root_pose=np.array([np.r_[kinematic_data.xpos[r['root']],kinematic_data.xquat[r['root']]] for r in self.entries])
  root_twist=np.array([f._body_twist_world(m,kinematic_data,r['root']) for r in self.entries])
  joint_q=np.array([kinematic_data.qpos[r['joint_qpos']] for r in self.entries])
  joint_dq=np.array([kinematic_data.qvel[r['joint_dof']] for r in self.entries])
  motion_epoch_time=self.time_origin+self.last_motion_epoch*DT if self.last_motion_epoch is not None else float('nan')
  row=dict(tick=tick,time=float(d.time),task_time=task_time,geometry_time=float(self._kinematic_snapshot_time),
   geometry_source='scratch_mjdata_mj_kinematics_comPos',observer_measurement_time=np.array([p.timestamp for p in packets]),
   root_pose_world=root_pose,root_twist_world=root_twist,eef_jacobian_world=jac,
   pinocchio_eef_jacobian=np.array([e.jacobian_q for e in evals]),joint_q=joint_q,joint_dq=joint_dq,
   primary_motion_packet_time=float(d.time) if comm else float(motion_epoch_time),
   primary_motion_packet_published=bool(comm),primary_motion_packet_eef_pose=poses.copy(),
   primary_motion_packet_eef_twist=twists.copy(),
   primary_acceleration=primary,A4_delta_acceleration=corrections,final_eef_acceleration=Aexec,
   primary_raw_reaching=np.array([o['v3_probe']['delta_a_C_reach'] for o in outputs]),
   nominal_pose=np_,nominal_twist=nv,nominal_acceleration=na,actual_eef_pose=poses,actual_eef_twist=twists,
   primary_com_to_eef_rigid_acceleration=na,
   desired_payload_pose=np.array(desired_pose),desired_payload_twist=np.array(desired_twist),desired_payload_acceleration=np.array(desired_acc),
   contacts_feedback=contacts,desired_contact=np.array([o['desired_contact'] for o in outputs]),residual=np.array([v.last['residual'] for v in self.hf_nodes]),
   hf_x=np.array([v.x for v in self.hf_nodes]),hf_v=np.array([v.v for v in self.hf_nodes]),hf_acceleration=np.array([v.acceleration for v in self.hf_nodes]),
   hf_force=np.array([v.last['force'] for v in self.hf_nodes]),ODE_residual=np.array([v.last['ODE_residual'] for v in self.hf_nodes]),
   nominal_bias=nominal_bias,static_torque=static,tau_P=tauP,tau_D=tauD,RBF_torque=RBF,
   tau_static_payload=np.concatenate([o['tau_static']-o['v3_probe']['tau_self'] for o in outputs]),
   tau_primary_self=np.concatenate([o['v3_probe']['tau_self'] for o in outputs]),
   tau_A4_self_delta=np.concatenate([e['tau_self']-o['v3_probe']['tau_self'] for o,e in zip(outputs,executions)]),
   torque_requested=torque,torque_rate=(torque-self.previous)/DT,joint_acceleration=np.array([e['qdd_star'] for e in executions]),
   primary_common_error=np.array([o['common_error'] for o in outputs]),primary_u_reach=np.array([o['v3_probe']['u_reach'] for o in outputs]),
   primary_W_o_desired=np.array([o['v3_probe']['W_o_desired'] for o in outputs]),estimated_COM=np.array([e.payload_COM_est for e in estimates]),
   primary_packet_age=np.array(motion_ages),measurement_feedback_age=ages,communication_deliveries=len(self.network)-network_start,
   primary_filtered_reaching=np.array([o['v3_probe']['delta_a_C_reach_filtered'] for o in outputs]),
   primary_arm_self_inertia_eef_acceleration=np.array([o['v3_probe']['a_eef_self'] for o in outputs]),
   old_REF1_delta=np.zeros((n,6)),old_Common_projection_delta=np.zeros((n,6)),internal_JTF_torque=np.zeros(6*n),LF_torque=np.zeros(6*n),
   command_reconstruction_error=Aexec-primary-corrections,local_RBF_update_counts=np.array([a.update_count+1 for a in self.locals]),
   RBF_weight_norm=np.array([[np.linalg.norm(a.weights[k]) for k in ('M','C','B','G')] for a in self.locals]))
  if feedback is not None:
   row.update(p0,internal_JTF_torque=p0['p0_torque'])
  for key in local[0]:row['A4_'+key]=np.array([v[key] for v in local])
  jets=np.array([[v.x,v.v,v.acceleration] for v in self.hf_nodes]);limits=self.cfg['monitor_limits'];pmax=[];vmax=[];amax=[];jmax=[]
  for before,after in zip(previous_jets,jets):
   c=quintic(*before,*after,DT);p,v=fast_bounds(c,DT);pmax.append(p);vmax.append(v)
   a=np.arange(6)*np.maximum(0,np.arange(6)-1);b=a*np.maximum(0,np.arange(6)-2)
   # Absolute-coefficient envelope is conservative over the normalized interval.
   amax.append(np.sum(abs(c*a[:,None]),axis=0)/DT**2);jmax.append(np.sum(abs(c*b[:,None]),axis=0)/DT**3)
  row.update(reference_position_peak=np.array(pmax),reference_velocity_peak=np.array(vmax),reference_acceleration_peak=np.array(amax),reference_jerk_peak=np.array(jmax),compute_wall_s=time.perf_counter()-started)
  self.last_candidate=row
  if not np.isfinite(torque).all():raise RuntimeError('NONFINITE_TORQUE_REQUEST')
  if np.max(abs(torque))>=80.:raise RuntimeError('PHYSICAL_EXECUTION_LIMIT_REACHED: 80Nm requested torque')
  limited=m.actuator_ctrllimited[self.actuators.ravel()].astype(bool);ranges=m.actuator_ctrlrange[self.actuators.ravel()]
  if np.any(limited&((torque<ranges[:,0])|(torque>ranges[:,1]))):raise RuntimeError('ACTUATOR_CONTROL_RANGE')
  for node,proposal in zip(self.locals,proposals):node.update(proposal,proposal['s_E'],gate=True)
  self.controller.finish_tick();self.previous=torque.copy();self.tick+=1;return row
 def apply(self,row,mount):
  m,d=self.model,self.data
  if row['tick']!=self.tick-1 or self.last_applied_tick==row['tick']:raise RuntimeError('STALE_REPEATED_APPLICATION')
  if not all(np.all((d.qpos[r['joint_qpos']]>=ARM_LIMITS[:,0])&(d.qpos[r['joint_qpos']]<=ARM_LIMITS[:,1])) for r in self.entries):raise RuntimeError('JOINT_RANGE_PROTECTION')
  if not all(d.eq_active[r['equality']] for r in self.entries):raise RuntimeError('WELD_INACTIVE')
  if np.max(abs(row['torque_requested']))>=80:raise RuntimeError('PHYSICAL_EXECUTION_LIMIT_REACHED')
  q,v,t=d.qpos.copy(),d.qvel.copy(),float(d.time);d.ctrl[:]=0.;d.qfrc_applied[:]=0.;d.xfrc_applied[:]=0.
  for i in range(self.n):
   suffix='' if i==0 else f'_{i+1}';gripper=m.joint('Left_1_Joint_gripper_left'+suffix).id;actuator=m.actuator('gripper_left'+suffix).id
   d.ctrl[actuator]=18.*(-.4-d.qpos[m.jnt_qposadr[gripper]])-.9*d.qvel[m.jnt_dofadr[gripper]]
   ids=[m.joint(name+suffix).id for name in f.MOUNT1_JOINTS];d.qfrc_applied[m.jnt_dofadr[ids]]=m.jnt_stiffness[ids]*mount[i]
  d.ctrl[self.actuators.ravel()]=row['torque_requested'];mujoco.mj_forward(m,d)
  if sum(w.number for w in d.warning) or not np.isfinite(np.r_[d.qpos,d.qvel,d.qacc]).all():raise RuntimeError('PRE_STEP_FINITE_SOLVER')
  mujoco.mj_step(m,d);self.acquisition.collect(m,d,sample_qpos=q,sample_qvel=v,sample_time=t);self.last_applied_tick=row['tick']
