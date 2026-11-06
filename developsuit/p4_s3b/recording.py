"""Read-only instrumentation and raw arrays for real applied experiments."""
import time
from types import MethodType
from unittest.mock import patch
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from developsuit.p4_s3b.common import f,rms,WEIGHT
from developsuit.controllers.rbf_v3 import grasp_blocks_from_points
from developsuit.controllers.local_admittance_r1_reference import QualificationPacketV2
from developsuit.utils.eef_contact_wrench_observer import transport_wrench_world


class ArrayRecorder:
    def __init__(self,capacity):self.capacity=capacity;self.arrays={};self.used=0
    def append(self,row):
        for k,v in row.items():
            v=np.asarray(v)
            if k not in self.arrays:
                fill=np.nan if v.dtype.kind=='f' else '' if v.dtype.kind in 'SU' else 0 if v.dtype.kind=='b' else -1
                self.arrays[k]=np.full((self.capacity,*v.shape),fill,dtype=v.dtype)
            self.arrays[k][self.used]=v
        self.used+=1
    def save(self,path):np.savez_compressed(path,**{k:v[:self.used] for k,v in self.arrays.items()})
    def values(self):return {k:v[:self.used] for k,v in self.arrays.items()}


def cached_physics(rt):
    m,d,setup=rt.model,rt.data,rt.setup
    physics=f._physics_sample(setup);rot=np.asarray(d.xmat[setup['object_body']]).reshape(3,3)
    points=np.asarray(d.site_xpos[setup['site_ids']]).copy()
    G=np.hstack(grasp_blocks_from_points(np.zeros(3),(rot.T@(points-physics['com_position']).T).T))
    # Same Euclidean full-12D projector; no reduced internal coordinate proxy.
    PI=np.eye(12)-np.linalg.pinv(G)@G
    world=np.array([transport_wrench_world(w,physics['com_position'],point) for w,point in zip(physics['arm_wrenches'],points)])
    gt=np.c_[world[:,:3]@rot,world[:,3:]@rot].reshape(12)
    poses=np.array([f._site_pose(m,d,s) for s in setup['site_ids']])
    twists=[]
    for site in setup['site_ids']:
        val=np.zeros(6);mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_SITE,int(site),val,0)
        twists.append(np.r_[val[3:],val[:3]])
    body=setup['object_body'];acc=np.zeros(6);vel=np.zeros(6)
    mujoco.mj_objectAcceleration(m,d,mujoco.mjtObj.mjOBJ_BODY,body,acc,0)
    mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_BODY,body,vel,0)
    ir=d.ximat[body].reshape(3,3);I=ir@np.diag(m.body_inertia[body])@ir.T
    payload_inertial=np.r_[m.body_mass[body]*acc[3:],I@acc[:3]+np.cross(vel[:3],I@vel[:3])]
    return dict(F_contact_weld_world=world,F_contact_weld_body=gt,
        F_I_weld=PI@gt,Common_weld=G@gt,G=G,P_I=PI,payload_rotation=rot.copy(),
        actual_eef_pose=poses,actual_eef_twist=np.asarray(twists),
        payload_newton_euler_world=payload_inertial,
        payload_common_balance_world=physics['arm_wrenches'].sum(0)-payload_inertial,
        support_contact_count=physics['support_contact_count'])


class ActiveInstrumentation:
    """Calls each frozen production method exactly once, returns it unchanged."""
    def __init__(self,rt):
        self.rt=rt;self.captured={};self.messages=[];self.step_start=None
        self.physics_ms=0.;self.pre_physics_ms=0.;self.physics_calls=0
        self.acquisition_ms=0.
        self.previous_actual=rt.previous.copy()
        observe=rt.wrench_estimator.estimate
        def observed(packets):
            result=observe(packets);self.captured['contact']=result.copy();return result
        rt.wrench_estimator.estimate=observed
        primary=rt.controller.local
        def local(**kwargs):
            result=primary(**kwargs);arm=kwargs['arm']
            self.captured['primary'][arm]={
                'desired_contact':(result['static_contact']+result['u_P']/np.sqrt(2)).copy(),
                **{k:np.asarray(result['v3_probe'][k]).copy() for k in
                    ('W_o_desired','s_C','e_C','delta_a_C_reach_filtered','qdd_star')}}
            return result
        rt.controller.local=local
        for arm,node in enumerate(rt.locals):
            propose=node.propose
            def proposed(*,_call=propose,_arm=arm,**kwargs):
                result=_call(**kwargs)
                self.captured['proposal'][_arm]={k:np.asarray(result[k]).copy() for k in ('s_E','tau_E','tau_Ks','tau_B','delta_hat')}
                return result
            node.propose=proposed
        publish=rt._publish
        def published(_rt,poses,twists):
            encoded=[];encode=QualificationPacketV2.encode
            def encoded_once(packet):
                value=encode(packet);encoded.append(value);return value
            with patch.object(QualificationPacketV2,'encode',encoded_once):
                result=publish(poses,twists)
            self.messages.append(dict(control_tick=int(_rt.offset),
                sequence=np.array([p.sequence_id for p in _rt.packets]),
                time=np.array([p.timestamp for p in _rt.packets]),
                tick=np.array([p.tick for p in _rt.packets]),sender=np.array([p.sender_arm for p in _rt.packets]),
                eef_pose=np.array([p.eef_pose_world for p in _rt.packets]),eef_twist=np.array([p.eef_twist_world for p in _rt.packets]),
                qualification_bytes=np.array([list(value) for value in encoded],dtype=np.uint8)))
            return result
        rt._publish=MethodType(published,rt)
        collect=rt.measurement_adapter.collect_local_measurement_packets
        def collected(*args,**kwargs):
            t=time.perf_counter();result=collect(*args,**kwargs)
            self.acquisition_ms=1000*(time.perf_counter()-t);return result
        rt.measurement_adapter.collect_local_measurement_packets=collected

    def step(self):
        rt=self.rt;d,m=rt.data,rt.model
        self.captured.update(primary=[None,None],proposal=[None,None])
        before=cached_physics(rt)
        packets=rt.measurement_adapter.last_packets
        qpos,qvel=d.qpos.copy(),d.qvel.copy()
        now=float(d.time)
        # This wrapper only counts/measures the one actual plant integration.
        advance=mujoco.mj_step
        self.physics_calls=0
        def physical(model,data,*args,**kwargs):
            assert data is d and model is m and not args and kwargs.get('nstep',1)==1
            self.pre_physics_ms=1000*(time.perf_counter()-self.step_start)
            t=time.perf_counter();result=advance(model,data,*args,**kwargs)
            self.physics_ms=1000*(time.perf_counter()-t);self.physics_calls+=1
            return result
        self.step_start=time.perf_counter()
        with patch.object(mujoco,'mj_step',physical):row=rt.step()
        tick_wall_ms=1000*(time.perf_counter()-self.step_start)
        assert self.physics_calls==1 and abs(float(d.time)-now-.001)<1e-8
        contacts=self.captured['contact'];rot=before['payload_rotation']
        body=np.c_[contacts[:,:3]@rot,contacts[:,3:]@rot].reshape(12)
        desired=np.asarray([v['desired_contact'] for v in self.captured['primary']])
        desired_body=np.c_[desired[:,:3]@rot,desired[:,3:]@rot].reshape(12)
        actual=d.actuator_force[rt.setup['arm_actuators']].copy()
        sample=np.array([p.timestamp for p in packets]);available=np.array([p.sample_available_time for p in packets])
        local_rotation=np.array([p.grasp_relative_rotation.rotation_gripper_from_payload for p in packets])
        relative_angles=np.array([Rotation.from_matrix(r).magnitude() for r in local_rotation])
        row.update(before,qpos=qpos,qvel_full=qvel,active=True,phase_id=int(rt.schedule['phase_id'][int(row['global_index'])]),
            observer_sample_time=sample,measurement_available_time=available,observer_use_time=np.full(2,now),sample_age=now-sample,
            F_contact_est_world=contacts,F_contact_est_body=body,F_I_est=before['P_I']@body,
            Common_est=before['G']@body,desired_contact_world=desired,
            F_I_desired=before['P_I']@desired_body,Common_desired=before['G']@desired_body,
            relative_grasp_rotation=local_rotation,relative_grasp_angle=relative_angles,
            relative_grasp_quaternion=np.array([p.grasp_relative_rotation.quaternion_payload_from_gripper for p in packets]),
            raw_FT=np.array([p.sensor_wrench for p in packets]),distal_acceleration=np.array([p.body_accelerations_world for p in packets]),
            tau_actual=actual,torque_rate_actual=(actual-self.previous_actual)/.001,
            s_E=np.array([p['s_E'] for p in self.captured['proposal']]),
            rbf_tau_E=np.array([p['tau_E'] for p in self.captured['proposal']]),
            reaching_filtered=np.array([p['delta_a_C_reach_filtered'] for p in self.captured['primary']]),
            weld_active=d.eq_active[rt.setup['equality_ids']].copy(),warning_count=f._warning_count(d),solver_niter=d.solver_niter.copy(),
            control_pre_physics_ms=self.pre_physics_ms,physics_step_ms=self.physics_ms,acquisition_ms=self.acquisition_ms,
            local_control_plus_acquisition_ms=self.pre_physics_ms+self.acquisition_ms,tick_wall_ms=tick_wall_ms)
        self.previous_actual=actual
        if not np.array_equal(actual,row['tau_applied']):raise RuntimeError('request and actual motor torque differ')
        if not row['weld_active'].all() or row['warning_count'] or not np.isfinite(np.r_[d.qpos,d.qvel,d.qacc,actual,contacts.ravel()]).all():
            raise RuntimeError('physical state/weld/solver safety failure')
        if np.linalg.norm(row['object_error'][:3])>.05 or np.linalg.norm(row['object_error'][3:])>.5:
            raise RuntimeError('original research severe payload divergence gate: 50mm/0.5rad')
        gt=before['F_contact_weld_world']
        if np.max(abs(gt[:,:3]))>500 or np.max(abs(gt[:,3:]))>100:raise RuntimeError('severe independent wrench gate 500N/100Nm')
        return row

    def save_messages(self,path):
        np.savez_compressed(path,**{k:np.array([r[k] for r in self.messages]) for k in self.messages[0]} if self.messages else {'control_tick':np.array([],int)})
