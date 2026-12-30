def compute(self,desired_pose,desired_twist,desired_acc,task_time):
 started=time.perf_counter();m,d,n,tick=self.model,self.data,self.n,self.tick
 if abs(float(d.time)-(self.time_origin+tick*DT))>1e-9:raise RuntimeError('CONTROL_CLOCK_MISMATCH')
 packets=self.acquisition.last_packets
 if packets is None or len(packets)!=n:raise RuntimeError('MISSING_MEASUREMENT_PACKETS')
 ages=float(d.time)-np.array([p.timestamp for p in packets])
 if not (np.all(abs(ages-DT)<=1e-9) or (tick==0 and np.all(abs(ages)<=1e-9))):raise RuntimeError('STALE_MEASUREMENT_PHASE')
 if any(p.sample_available_time>float(d.time)+1e-9 for p in packets):raise RuntimeError('FUTURE_MEASUREMENT')
 kinematic_data=self.kinematic_snapshot()
 poses,twists,jac,evals=self.local_kinematics(kinematic_data);nominal_bias=self.bias.evaluate(kinematic_data)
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
 views=[];outputs=[];estimates=[];motion_ages=[];previous_jets=[]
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
  views.append(np.c_[pp,vv]);outputs.append(out);node=self.hf_nodes[i];previous_jets.append(np.array([node.x.copy(),node.v.copy(),node.acceleration.copy()]))
  node.observe(tick,contacts[i]-out['desired_contact']);self.read_counts[i]+=1
 np_,nv,na=nominal_references(np.asarray(desired_pose),np.asarray(desired_twist),np.asarray(desired_acc),np.asarray(self.calibration['grasps']))
 local=[execute_local(node,np_[i],nv[i],na[i],poses[i],twists[i],force_reference=False,feedback=True) for i,node in enumerate(self.hf_nodes)]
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
 secondary6=secondary(self,np.array([node.last['residual'] for node in self.hf_nodes]),np.array([o['desired_contact'] for o in outputs]),poses,jac)
 torque=torque+secondary6['add']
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
 row.update(secondary6,views=np.array(views),staticF=np.array([x['static_contact'] for x in outputs]),mass=np.array([e.mass_qq for e in evals]))
 for key in ['T_C','a_C_eq','V_o','a_C_self','T_C_dot','task_accel_reconstruction_residual']:
    row[key]=np.array([o['v3_probe'][key] for o in outputs])
 self.last_candidate=row
 if not np.isfinite(torque).all():raise RuntimeError('NONFINITE_TORQUE_REQUEST')
 if np.max(abs(torque))>=80.:raise RuntimeError('PHYSICAL_EXECUTION_LIMIT_REACHED: 80Nm requested torque')
 limited=m.actuator_ctrllimited[self.actuators.ravel()].astype(bool);ranges=m.actuator_ctrlrange[self.actuators.ravel()]
 if np.any(limited&((torque<ranges[:,0])|(torque>ranges[:,1]))):raise RuntimeError('ACTUATOR_CONTROL_RANGE')
 for node,proposal in zip(self.locals,proposals):node.update(proposal,proposal['s_E'],gate=True)
 self.controller.finish_tick();self.previous=torque.copy();self.tick+=1;return row
