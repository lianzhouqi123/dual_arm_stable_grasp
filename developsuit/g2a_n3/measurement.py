"""Registered N-arm acquisition and packet-only extension of current P4-S3B.

No oracle/constraint-force import exists here. Acceleration and local grasp
rotation are explicitly additional sensor proxies, as in current production.
No controller, communication or production n=2 factory is changed.
"""
from dataclasses import dataclass
import numpy as np
import mujoco
from developsuit.runtime.local_fullband_plant import CausalAccelerationEstimator,LocalMeasurementAdapter
from developsuit.utils.eef_contact_wrench_observer import (
    LocalNominalInertia,distal_subtree_dynamics_wrench_from_measurement)
from developsuit.p4_s3b.observer import calibrated_contact_from_measurement
from .common import product,skew,body_vec,registry


@dataclass(frozen=True)
class RegisteredPacket:
    arm:int
    timestamp:float
    sample_available_time:float
    sensor_wrench:np.ndarray
    sensor_position_world:np.ndarray
    sensor_rotation_world:np.ndarray
    eef_position_world:np.ndarray
    eef_rotation_world:np.ndarray
    weld_robot_position_world:np.ndarray
    weld_robot_rotation_world:np.ndarray
    rotation_gripper_from_payload:np.ndarray
    native_relative_quaternion:np.ndarray
    weld_torque_scale:float
    robot_is_site1:bool
    body_ids:np.ndarray
    body_positions_world:np.ndarray
    body_rotations_world:np.ndarray
    body_velocities_world:np.ndarray
    body_accelerations_world:np.ndarray
    joint_position:np.ndarray
    joint_velocity:np.ndarray
    joint_acceleration_causal:np.ndarray
    base_pose_world:np.ndarray
    base_twist_world:np.ndarray
    base_acceleration_causal:np.ndarray
    local_joint_position:np.ndarray
    local_joint_velocity:np.ndarray
    acceleration_source:str='LOCAL_ACCELERATION_SENSOR_PROXY'
    rotation_source:str='LOCAL_GRASP_RELATIVE_ROTATION_SENSOR_PROXY'

    def __post_init__(self):
        if int(self.arm)!=self.arm or self.arm<0:raise ValueError('invalid registered owner')
        object.__setattr__(self,'arm',int(self.arm))
        if not np.isfinite([self.timestamp,self.sample_available_time,self.weld_torque_scale]).all() or self.sample_available_time+1e-9<self.timestamp:
            raise ValueError('invalid causal sample timing/scale')
        n=len(self.body_ids)
        shapes=dict(sensor_wrench=(6,),sensor_position_world=(3,),sensor_rotation_world=(3,3),
            eef_position_world=(3,),eef_rotation_world=(3,3),weld_robot_position_world=(3,),
            weld_robot_rotation_world=(3,3),rotation_gripper_from_payload=(3,3),native_relative_quaternion=(4,),
            body_ids=(n,),body_positions_world=(n,3),body_rotations_world=(n,3,3),body_velocities_world=(n,6),
            body_accelerations_world=(n,6),joint_position=(6,),joint_velocity=(6,),joint_acceleration_causal=(6,),
            base_pose_world=(7,),base_twist_world=(6,),base_acceleration_causal=(6,),
            local_joint_position=np.shape(self.local_joint_position),local_joint_velocity=np.shape(self.local_joint_position))
        for key,shape in shapes.items():
            a=np.asarray(getattr(self,key),dtype=int if key=='body_ids' else float)
            if a.shape!=shape or not np.isfinite(a).all():raise ValueError(f'invalid {key}')
            a=a.copy();a.setflags(write=False);object.__setattr__(self,key,a)
        for key in ('sensor_rotation_world','eef_rotation_world','weld_robot_rotation_world','rotation_gripper_from_payload'):
            R=getattr(self,key)
            if np.max(abs(R.T@R-np.eye(3)))>1e-8 or abs(np.linalg.det(R)-1)>1e-8:raise ValueError('invalid SO3')
        if abs(np.linalg.norm(self.native_relative_quaternion)-1)>1e-8:raise ValueError('invalid quaternion')
        R=np.zeros(9);mujoco.mju_quat2Mat(R,self.native_relative_quaternion)
        target=self.rotation_gripper_from_payload.T if self.robot_is_site1 else self.rotation_gripper_from_payload
        if np.max(abs(R.reshape(3,3)-target))>1e-8:raise ValueError('native lift and ordered site frames disagree')
        if self.acceleration_source!='LOCAL_ACCELERATION_SENSOR_PROXY' or self.rotation_source!='LOCAL_GRASP_RELATIVE_ROTATION_SENSOR_PROXY':
            raise ValueError('qualification requires declared current production sensor proxies')


def torque_map(packet):
    """Native quaternion Jacobian transpose, no arm-ID-dependent signs.

    Same map as current -sign(q.w)*legacy_map in the original site order.
    Both site orders use q=q_site2^-1*q_site1, R2=world-from-site2.
    """
    q=packet.native_relative_quaternion
    R2=(packet.weld_robot_rotation_world@packet.rotation_gripper_from_payload
        if packet.robot_is_site1 else packet.weld_robot_rotation_world)
    return (.5*packet.weld_torque_scale*(q[0]*np.eye(3)-skew(q[1:]))@R2.T).T


class NArmAcquisition:
    def __init__(self,model,entries=None):
        self.entries=registry(model) if entries is None else entries
        self._causal=[CausalAccelerationEstimator() for _ in self.entries]
        self.last_packets=None

    def collect(self,m,d,*,sample_qpos=None,sample_qvel=None,sample_time=None):
        q=d.qpos if sample_qpos is None else sample_qpos
        v=d.qvel if sample_qvel is None else sample_qvel
        t=float(d.time) if sample_time is None else float(sample_time)
        packets=[]
        for r,causal in zip(self.entries,self._causal):
            S,E,G,P=r['sensor'],r['eef'],r['robot_site'],r['payload_site'];eq=r['equality'];root=r['root'];ids=r['distal']
            if {int(m.eq_obj1id[eq]),int(m.eq_obj2id[eq])}!={G,P}:raise ValueError('registry/weld ownership mismatch')
            sensor=np.concatenate([d.sensordata[int(m.sensor_adr[s]):int(m.sensor_adr[s])+3] for s in (r['force'],r['torque'])])
            RG,RP=d.site_xmat[G].reshape(3,3),d.site_xmat[P].reshape(3,3)
            qG=product(d.xquat[int(m.site_bodyid[G])],m.site_quat[G]);qP=product(d.xquat[int(m.site_bodyid[P])],m.site_quat[P])
            first=int(m.eq_obj1id[eq])==G;q1,q2=(qG,qP) if first else (qP,qG)
            relative=product(q2*np.array([1,-1,-1,-1]),q1)
            twist=LocalMeasurementAdapter._body_twist_world(m,d,root)
            qdd,base_acc,_=causal.update(v[r['joint_dof']],twist)
            packets.append(RegisteredPacket(arm=r['arm'],timestamp=t,sample_available_time=float(d.time),
                sensor_wrench=sensor,sensor_position_world=d.site_xpos[S],sensor_rotation_world=d.site_xmat[S].reshape(3,3),
                eef_position_world=d.site_xpos[E],eef_rotation_world=d.site_xmat[E].reshape(3,3),
                weld_robot_position_world=d.site_xpos[G],weld_robot_rotation_world=RG,
                rotation_gripper_from_payload=RG.T@RP,native_relative_quaternion=relative,
                weld_torque_scale=float(m.eq_data[eq,10]),robot_is_site1=first,
                body_ids=ids,body_positions_world=d.xipos[ids],body_rotations_world=d.ximat[ids].reshape(-1,3,3),
                body_velocities_world=np.array([body_vec(m,d,int(b)) for b in ids]),
                body_accelerations_world=np.array([body_vec(m,d,int(b),True) for b in ids]),
                joint_position=q[r['joint_qpos']],joint_velocity=v[r['joint_dof']],joint_acceleration_causal=qdd,
                base_pose_world=np.r_[d.xpos[root],d.xquat[root]],base_twist_world=twist,base_acceleration_causal=base_acc,
                local_joint_position=q[r['local_qpos']],local_joint_velocity=v[r['local_dof']]))
        self.last_packets=tuple(packets);return self.last_packets


class NArmWrenchEstimator:
    def __init__(self,nominal_model,entries):
        if mujoco.__version__!='3.11.0':raise RuntimeError('site-weld sensor calibration qualified only for MuJoCo3.11.0')
        self.local_models=tuple(LocalNominalInertia(arm=r['arm'],body_ids=tuple(int(b) for b in r['distal']),
            mass=tuple(float(nominal_model.body_mass[b]) for b in r['distal']),
            principal_inertia=tuple(tuple(float(v) for v in nominal_model.body_inertia[b]) for b in r['distal'])) for r in entries)
        if tuple(x.arm for x in self.local_models)!=tuple(range(len(entries))):raise ValueError('registry IDs must be complete')
        self.estimate_count=0

    def estimate_arm(self,packet):
        if not isinstance(packet,RegisteredPacket) or packet.arm>=len(self.local_models):raise TypeError('unregistered packet')
        local=self.local_models[packet.arm]
        if not np.array_equal(packet.body_ids,local.body_ids):raise ValueError('foreign distal subtree')
        distal=distal_subtree_dynamics_wrench_from_measurement(local,packet)
        return calibrated_contact_from_measurement(packet,distal,torque_map(packet))

    def estimate(self,packets):
        if len(packets)!=len(self.local_models) or {p.arm for p in packets}!=set(range(len(self.local_models))):raise ValueError('one packet per registered arm required')
        if max(p.timestamp for p in packets)-min(p.timestamp for p in packets)>1e-9:raise ValueError('batch reconstruction needs simultaneous local samples')
        result=np.empty((len(packets),6))
        for p in packets:result[p.arm]=self.estimate_arm(p)
        self.estimate_count+=1;return result
