"""N owned local controllers with explicit100Hz caches; compute/apply separated.

compute() never advances physics or installs arm torque. apply() is guarded
by the archived structural gates; it is unavailable while n2 regression fails.
"""
import copy
import time
from types import SimpleNamespace
from dataclasses import replace,fields
import mujoco
import numpy as np
from developsuit.runtime import local_fullband_plant as f
from developsuit.controllers.rbf_v3 import MovingBasePinocchioArm,RBFV3LocalArm
from developsuit.communication.comm100_interface import CausalEEFPacketSmoother
from developsuit.controllers.relative_admittance_reference import RelativeReferenceSettings
from developsuit.controllers.local_fullband_admittance_fast import FastFullBandCore,FastLifecycleRecovery
from developsuit.controllers.common_centered_eef_admittance_v1 import execute_incremental_arm_reference
from developsuit.controllers.local_admittance_primitives import quintic,bridge_extrema
from developsuit.g2a_n3.measurement import NArmAcquisition,NArmWrenchEstimator,RegisteredPacket
from developsuit.g1_n3.scene import names,ARM_LIMITS
from .common import *
from .primary import Primary,ObjectEstimator,nominal_references,decompose_contacts
from .relative import CoordinatedReference,owned_message
from .network import Message


class ArmBackends:
    def __init__(self,xml,model,entries):
        self.root_ids=tuple(r['root'] for r in entries)
        self.qpos=tuple(r['joint_qpos'] for r in entries);self.dofs=tuple(r['joint_dof'] for r in entries)
        self.arms=tuple(MovingBasePinocchioArm(xml,model.body(r['root']).name,
            [model.joint(int(model.dof_jntid[v])).name for v in r['joint_dof']],
            model.body(int(model.site_bodyid[r['sensor']])).name,np.array([0.,0.,.2])) for r in entries)

    def evaluate(self,data):
        values=[];self.last_wall=[]
        for backend,root,q,v in zip(self.arms,self.root_ids,self.qpos,self.dofs):
            clock=time.perf_counter()
            values.append(backend.evaluate(np.r_[data.xpos[root],data.xquat[root]],np.zeros(6),data.qpos[q],data.qvel[v]).nonlinear_q)
            self.last_wall.append(time.perf_counter()-clock)
        return np.concatenate(values)


class Runtime:
    def __init__(self,model,data,xml,calibration,*,projection='com',tick=0,previous=None,primary_config=None,entries=None,secondary_enabled=True):
        self.model,self.data,self.n=model,data,len(calibration['grasps'])
        self.entries=registry(model,count=self.n) if entries is None else copy.deepcopy(entries)
        self.calibration=calibration;self.tick=tick;self.projection=projection;self.bias=ArmBackends(xml,model,self.entries)
        self.time_origin=float(data.time)-tick*DT
        source=f._v3_controller() if primary_config is None else primary_config
        self.controller=Primary(copy.deepcopy(source.config),copy.deepcopy(source.v3),self.n)
        self.estimator=ObjectEstimator(calibration['mass'],calibration['com'],calibration['grasps'])
        self.acquisition=NArmAcquisition(model,self.entries);self.observer=NArmWrenchEstimator(model,self.entries)
        self.ref=[];self.hf_nodes=[]
        if secondary_enabled:
            cfg=frozen_config();settings=RelativeReferenceSettings(natural_hz=cfg['ref_hz'],position_gain_multiplier=cfg['kP'],velocity_gain_multiplier=cfg['kD'])
            self.ref=[CoordinatedReference(calibration['grasps'],calibration['com'],settings,projection) for _ in range(self.n)]
            self.hf_nodes=[FastLifecycleRecovery(FastFullBandCore(copy.deepcopy(hf_parameters()),force_feedback_gain_multiplier=cfg['gF']),i) for i in range(self.n)]
        rbf=json.loads(demo.RBF_CONFIG_PATH.read_text());rbf['virtual_reference_kappa']=2.
        prototypes=f._phase_b_controllers(rbf)
        # Third arm gets a new zero-state object with an unchanged static arm1
        # prior; no learned weights, integrator or caches are shared/reused.
        self.locals=[RBFV3LocalArm(copy.deepcopy(prototypes[r.get('rbf_template',i%len(prototypes))].config)) for i,r in enumerate(self.entries)]
        self.smoothers={(i,j):CausalEEFPacketSmoother(5) for i in range(self.n) for j in range(self.n) if i!=j}
        self.actuators=np.array([[int(np.flatnonzero(model.actuator_trnid[:,0]==model.dof_jntid[v])[0]) for v in r['joint_dof']] for r in self.entries])
        if len(np.unique(self.actuators))!=6*self.n:raise ValueError('arm actuator blocks overlap')
        self.previous=np.zeros(6*self.n) if previous is None else np.asarray(previous).copy()
        self.network=[];self.last_motion_epoch=None;self.read_counts=np.zeros(self.n,dtype=int)
        # The production MjData may contain derived arrays from the previous
        # Euler step.  Keep a private forward-kinematics view so all current
        # geometry and Pinocchio inputs share one qpos/qvel state.
        self._kinematic_scratch=mujoco.MjData(self.model)
        self._kinematic_data=None
        self._kinematic_snapshot_time=None

    def inherit_n2(self,old):
        if self.n!=2:raise ValueError('only corresponding same-arm historical n2 states may be inherited')
        self.controller.reach_filter_state_by_arm=copy.deepcopy(old.controller.reach_filter_state_by_arm)
        self.controller.tick=old.controller.tick
        self.locals=copy.deepcopy(old.locals);self.hf_nodes=copy.deepcopy(old.hf_nodes)
        for i in range(2):self.smoothers[i,1-i]=copy.deepcopy(old.smoothers[i])
        packets=[]
        for p in old.measurement_adapter.last_packets:
            values={field.name:getattr(p,field.name) for field in fields(RegisteredPacket) if hasattr(p,field.name)}
            values.update(rotation_gripper_from_payload=p.grasp_relative_rotation.rotation_gripper_from_payload,
                native_relative_quaternion=p.grasp_relative_rotation.quaternion_payload_from_gripper,robot_is_site1=True)
            packets.append(RegisteredPacket(**values))
        self.acquisition.last_packets=tuple(packets)
        self.previous=old.previous.copy()

    def kinematic_snapshot(self):
        """Refresh an isolated current-state MuJoCo kinematic view.

        Only position kinematics and inertial positions are refreshed.  This
        avoids evaluating scratch contacts, constraints, sensors, or dynamics;
        the completed Observer packet and production solver state stay intact.
        """
        mujoco.mj_copyData(self._kinematic_scratch,self.model,self.data)
        mujoco.mj_kinematics(self.model,self._kinematic_scratch)
        mujoco.mj_comPos(self.model,self._kinematic_scratch)
        scratch=self._kinematic_scratch
        if not (np.array_equal(scratch.qpos,self.data.qpos)
                and np.array_equal(scratch.qvel,self.data.qvel)
                and float(scratch.time)==float(self.data.time)):
            raise RuntimeError('kinematic scratch state diverged from production state')
        self._kinematic_data=scratch
        self._kinematic_snapshot_time=float(scratch.time)
        return scratch

    def local_kinematics(self,data=None):
        data=self.kinematic_snapshot() if data is None else data
        poses=[];twists=[];jac=[];evaluation=[];self._kinematic_wall=[]
        for r,backend in zip(self.entries,self.bias.arms):
            clock=time.perf_counter()
            i=r['arm'];root=r['root']
            poses.append(f._site_pose(self.model,data,r['eef']))
            jac.append(f._site_jacobian(self.model,data,r['eef'],r['joint_dof']))
            e=backend.evaluate(np.r_[data.xpos[root],data.xquat[root]],f._body_twist_world(self.model,data,root),
                data.qpos[r['joint_qpos']],data.qvel[r['joint_dof']])
            twists.append(e.eef_twist_world);evaluation.append(e)
            self._kinematic_wall.append(time.perf_counter()-clock)
        return np.asarray(poses),np.asarray(twists),np.asarray(jac),evaluation

    def compute(self,desired_pose,desired_twist,desired_acc,*,packets=None):
        started=time.perf_counter();m,d,n,tick=self.model,self.data,self.n,self.tick
        if abs(float(d.time)-(self.time_origin+tick*DT))>1e-9:raise RuntimeError('control clock mismatch')
        packets=self.acquisition.last_packets if packets is None else packets
        if packets is None or len(packets)!=n:raise RuntimeError('missing completed measurement packets')
        ages=float(d.time)-np.array([p.timestamp for p in packets])
        if any(p.sample_available_time>float(d.time)+1e-9 for p in packets):raise RuntimeError('future measurement availability')
        if not (np.all(abs(ages-DT)<=1e-9) or (tick==0 and np.all(abs(ages)<=1e-9))):raise RuntimeError('stale/misaligned measurement phase')
        kinematic_data=self.kinematic_snapshot()
        poses,twists,jac,evals=self.local_kinematics(kinematic_data)
        nominal_bias=self.bias.evaluate(kinematic_data)
        # Repeat same explicit local evaluation phase as the frozen fast path.
        initial_times=np.asarray(self._kinematic_wall)+np.asarray(self.bias.last_wall)
        evals=[]
        for i,(b,r) in enumerate(zip(self.bias.arms,self.entries)):
            clock=time.perf_counter()
            evals.append(b.evaluate(np.r_[kinematic_data.xpos[r['root']],kinematic_data.xquat[r['root']]],
                f._body_twist_world(m,kinematic_data,r['root']),kinematic_data.qpos[r['joint_qpos']],kinematic_data.qvel[r['joint_dof']]))
            initial_times[i]+=time.perf_counter()-clock
        contacts=self.observer.estimate(packets)
        comm=tick%10==0;network_start=len(self.network)
        if comm:
            if self.last_motion_epoch is not None and tick!=self.last_motion_epoch+10:raise RuntimeError('Primary motion epoch missing/repeated')
            motion=[Message(i,tick//10,tick,float(d.time),1,np.r_[poses[i],twists[i]]) for i in range(n)]
            for receiver in range(n):
                for sender in range(n):
                    if sender==receiver:continue
                    wire=motion[sender].encode();decoded=Message.decode(wire)
                    self.smoothers[receiver,sender].receive(decoded,tick)
                    self.network.append(dict(tick=tick,receiver=receiver,sender=sender,kind=1,wire_bytes=len(wire),sequence=tick//10,time_s=float(d.time)))
            self.last_motion_epoch=tick
        outputs=[];estimates=[];paired=[];owned_times=[];hf_previous=[]
        for i in range(n):
            clock=time.perf_counter();pp=np.empty((n,7));vv=np.empty((n,6));pp[i]=poses[i];vv[i]=twists[i]
            for j in range(n):
                if i==j:continue
                view=self.smoothers[i,j].sample(tick);pp[j]=view.eef_pose_world;vv[j]=view.eef_twist_world
                if tick-view.target_packet_tick>=10:raise RuntimeError('stale Primary communication')
            estimate=self.estimator.estimate(pp,vv,float(d.time));estimates.append(estimate);paired.append((pp,vv))
            out=self.controller.local(arm=i,desired_object_pose=desired_pose,desired_object_twist=desired_twist,
                desired_object_acceleration=desired_acc,paired_eef_poses_world=pp,paired_eef_twists_world=vv,
                estimate=estimate,own_jacobian=jac[i],own_bias_nominal=nominal_bias[6*i:6*(i+1)],arm_evaluation=evals[i])
            outputs.append(out);node=self.hf_nodes[i]
            hf_previous.append(np.array([node.x.copy(),node.v.copy(),node.acceleration.copy()]))
            node.context=dict(tick=tick,raw_sensor_time=packets[i].timestamp,nominal_compensation_time=packets[i].timestamp,
                desired=out['desired_contact'],contact=contacts[i])
            node.observe(tick,contacts[i]-out['desired_contact'],True)
            self.read_counts[i]+=1;owned_times.append(initial_times[i]+time.perf_counter()-clock)
        np_,nv,na=nominal_references(np.asarray(desired_pose),np.asarray(desired_twist),np.asarray(desired_acc),np.asarray(self.calibration['grasps']))
        R=f.quat2mat(desired_pose[3:])
        if comm:
            owned=[]
            for i in range(n):
                clock=time.perf_counter()
                owned.append(owned_message(i,tick,float(d.time),self.hf_nodes[i],poses[i],twists[i],np_[i],nv[i],
                    self.calibration['grasps'][i],self.calibration['com'],R,desired_twist[3:],desired_acc[3:]))
                owned_times[i]+=time.perf_counter()-clock
            for receiver in range(n):
                for sender in range(n):
                    wire=owned[sender].encode();self.ref[receiver].receive(wire,tick)
                    if receiver!=sender:self.network.append(dict(tick=tick,receiver=receiver,sender=sender,kind=2,wire_bytes=len(wire),sequence=tick//10,time_s=float(d.time)))
        references=[]
        for i,coord in enumerate(self.ref):
            clock=time.perf_counter();references.append(coord.sample(tick,np_,nv,na,R,desired_twist[3:],desired_acc[3:]));owned_times[i]+=time.perf_counter()-clock
        if not all(np.array_equal(references[0]['relative_command'],r['relative_command']) for r in references):raise RuntimeError('receiver modes disagree')
        corrections=np.asarray([references[i]['correction'][i] for i in range(n)])
        primary=np.asarray([o['v3_probe']['a_eef_self'] for o in outputs]);Aexec=primary+corrections
        executions=[];proposals=[]
        for i,r in enumerate(self.entries):
            clock=time.perf_counter()
            execution=execute_incremental_arm_reference(np_[i],nv[i],na[i],np_[i],nv[i],na[i],Aexec[i],
                evals[i].mass_qq,evals[i].jacobian_q,evals[i].frame_bias_acceleration,natural_hz=0.,jacobian_damping=.03)
            executions.append(execution);root=r['root'];rotation=f.quat2mat(kinematic_data.xquat[root]).T;bt=f._body_twist_world(m,kinematic_data,root)
            proposals.append(self.locals[i].propose(q=kinematic_data.qpos[r['joint_qpos']],dq=kinematic_data.qvel[r['joint_dof']],qddot_star=execution['qdd_star'],
                base_twist=np.r_[rotation@bt[:3],rotation@bt[3:]],gravity=rotation@np.asarray(m.opt.gravity)))
            owned_times[i]+=time.perf_counter()-clock
        # Keep the original subtraction/addition arithmetic, including its
        # rounding, so n2 boundary comparisons isolate actual policy changes.
        static=np.concatenate([o['tau_static']-o['v3_probe']['tau_self']+e['tau_self'] for o,e in zip(outputs,executions)])
        tauP=np.concatenate([jac[i].T@(outputs[i]['u_P']/np.sqrt(n)) for i in range(n)])
        tauD=np.concatenate([jac[i].T@(outputs[i]['u_D']/np.sqrt(n)) for i in range(n)])
        torque=nominal_bias+static+tauP+tauD+np.zeros(6*n)+np.concatenate([p['tau_E'] for p in proposals])
        if not np.isfinite(torque).all() or np.max(abs(torque))>=80:raise RuntimeError('original finite/80Nm limit reached')
        limited=m.actuator_ctrllimited[self.actuators.ravel()].astype(bool);ranges=m.actuator_ctrlrange[self.actuators.ravel()]
        if np.any(limited&((torque<ranges[:,0])|(torque>ranges[:,1]))):raise RuntimeError('actuator control range reached')
        for i,(node,proposal) in enumerate(zip(self.locals,proposals)):
            clock=time.perf_counter();node.update(proposal,proposal['s_E'],gate=True);owned_times[i]+=time.perf_counter()-clock
        self.controller.finish_tick()
        interval=[]
        for before,node in zip(hf_previous,self.hf_nodes):
            c=quintic(*before,node.x,node.v,node.acceleration,DT);pmax,vmax=bridge_extrema(c,DT)
            interval.append(np.array([pmax,vmax]))
        # Diagnostic only, with a canonical local estimate of G. Independent
        # physical geometry replay is kept separately; no Internal feeds back.
        measured_parts=decompose_contacts(contacts,estimates[0].G_est)
        result=dict(tick=tick,time_s=float(d.time),geometry_time=float(self._kinematic_snapshot_time),
            geometry_source='scratch_mjdata_mj_kinematics_comPos',observer_measurement_time=np.array([p.timestamp for p in packets]),
            measurement_time=np.array([p.timestamp for p in packets]),
            measurement_age=float(d.time)-np.array([p.timestamp for p in packets]),object_estimates=estimates,
            paired_measurements=paired,primary_outputs=outputs,contacts=contacts,
            desired_contact=np.asarray([o['desired_contact'] for o in outputs]),residual=np.asarray([node.last['residual'] for node in self.hf_nodes]),
            hf_x=np.asarray([node.x for node in self.hf_nodes]),hf_v=np.asarray([node.v for node in self.hf_nodes]),
            hf_acceleration=np.asarray([node.acceleration for node in self.hf_nodes]),hf_force=np.asarray([node.last['force'] for node in self.hf_nodes]),
            gamma=np.asarray([node.gamma for node in self.hf_nodes]),REF1=references[0],primary_acceleration=primary,
            correction=corrections,final_eef_acceleration=Aexec,joint_acceleration=np.asarray([e['qdd_star'] for e in executions]),
            nominal_bias=nominal_bias,static_torque=static,tau_P=tauP,tau_D=tauD,rbf_proposals=proposals,
            torque_requested=torque,torque_rate=(torque-self.previous)/DT,
            local_compute_s=np.asarray(owned_times),compute_total_s=time.perf_counter()-started,
            local_timing_scope='local kinematics/bias/primary/HF/REF1/execution/RBF; shared orchestration/serialization separately in total',
            communication_count=len(self.network)-network_start,actuator_blocks=self.actuators.copy(),offline_C2_extrema=np.asarray(interval),
            F_I_est18=measured_parts['Internal'],P_I_est18=measured_parts['projector'],Common_est=measured_parts['Common'],
            joint_limits_ok=all(np.all((d.qpos[r['joint_qpos']]>=ARM_LIMITS[:,0])&(d.qpos[r['joint_qpos']]<=ARM_LIMITS[:,1])) for r in self.entries))
        self.previous=torque.copy();self.tick+=1;return result

    def apply(self,result):
        gates=json.loads((OUT/'GATE_RESULTS.json').read_text())
        if not all(gates['gates'][f'B{k}']['passed'] for k in (*range(1,7),8)):
            raise RuntimeError('structural qualification incomplete/failed; physical actuation forbidden')
        if result['tick']!=self.tick-1 or abs(result['time_s']-float(self.data.time))>1e-12:raise RuntimeError('stale/repeated torque application')
        if not result['joint_limits_ok']:raise RuntimeError('G1 joint range exceeded')
        if not all(self.data.eq_active[r['equality']] for r in self.entries):raise RuntimeError('weld lost')
        beforeq,beforev,t=self.data.qpos.copy(),self.data.qvel.copy(),float(self.data.time)
        self.data.qfrc_applied[:]=0.;self.data.xfrc_applied[:]=0.
        self.data.ctrl[self.actuators.ravel()]=result['torque_requested']
        mujoco.mj_forward(self.model,self.data);mujoco.mj_step(self.model,self.data)
        self.acquisition.collect(self.model,self.data,sample_qpos=beforeq,sample_qvel=beforev,sample_time=t)
