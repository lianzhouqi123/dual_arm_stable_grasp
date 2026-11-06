"""Local relative-rotation sensor proxy and MuJoCo 3.11 weld calibration.

Production code here never reads constraint forces or queries the plant from
an Observer. Only the explicit acquisition adapter sees model/data objects.
"""
from dataclasses import dataclass, fields
import mujoco
import numpy as np
from developsuit.runtime import local_fullband_plant as f
from developsuit.utils.eef_contact_wrench_observer import (
    LocalMeasurementPacket,distal_subtree_dynamics_wrench_from_measurement,
    site_weld_torque_multiplier_to_physical_map_world,
    rotate_wrench_to_world,transport_wrench_world)

ROTATION_SOURCE='LOCAL_GRASP_RELATIVE_ROTATION_SENSOR_PROXY'


def _rotation(value):
    a=np.asarray(value,dtype=float)
    if a.shape!=(3,3) or not np.isfinite(a).all() or np.max(abs(a.T@a-np.eye(3)))>1e-8 or abs(np.linalg.det(a)-1)>1e-8:
        raise ValueError('measurement must be a finite SO(3) rotation')
    a=a.copy();a.setflags(write=False);return a


@dataclass(frozen=True)
class LocalGraspRelativeRotationMeasurement:
    """R_GP=R_WG.T@R_WP, payload-side axes expressed in gripper weld axes.

    G is this arm's actual weld site1; P is its corresponding payload site2.
    This is one local contact-geometry measurement, not a payload world pose.
    """
    arm:int
    rotation_gripper_from_payload:np.ndarray
    quaternion_payload_from_gripper:np.ndarray
    sample_time:float
    available_time:float
    source:str=ROTATION_SOURCE

    def __post_init__(self):
        if self.arm not in (0,1) or self.source!=ROTATION_SOURCE:
            raise ValueError('invalid local relative-rotation owner/source')
        if not np.isfinite([self.sample_time,self.available_time]).all() or self.available_time+1e-9<self.sample_time:
            raise ValueError('invalid relative-rotation measurement timing')
        rotation=_rotation(self.rotation_gripper_from_payload)
        quat=np.asarray(self.quaternion_payload_from_gripper,dtype=float)
        if quat.shape!=(4,) or not np.isfinite(quat).all() or abs(np.linalg.norm(quat)-1)>1e-8:
            raise ValueError('invalid native local quaternion lift')
        mat=np.zeros(9);mujoco.mju_quat2Mat(mat,quat)
        if np.max(abs(mat.reshape(3,3)-rotation.T))>1e-8:
            raise ValueError('relative quaternion and matrix conventions disagree')
        quat=quat.copy();quat.setflags(write=False)
        object.__setattr__(self,'rotation_gripper_from_payload',rotation)
        object.__setattr__(self,'quaternion_payload_from_gripper',quat)


@dataclass(frozen=True,kw_only=True)
class GraspRotationMeasurementPacket(LocalMeasurementPacket):
    grasp_relative_rotation:LocalGraspRelativeRotationMeasurement
    weld_robot_rotation_world:np.ndarray
    weld_robot_position_world:np.ndarray

    def __post_init__(self):
        super().__post_init__()
        measurement=self.grasp_relative_rotation
        if measurement.arm!=self.arm or abs(measurement.sample_time-self.timestamp)>1e-9 or abs(measurement.available_time-self.sample_available_time)>1e-9:
            raise ValueError('F/T, acceleration and local rotation must share owner/timestamp')
        object.__setattr__(self,'weld_robot_rotation_world',_rotation(self.weld_robot_rotation_world))
        p=np.asarray(self.weld_robot_position_world,dtype=float)
        if p.shape!=(3,) or not np.isfinite(p).all():raise ValueError('invalid local weld reference point')
        p=p.copy();p.setflags(write=False)
        object.__setattr__(self,'weld_robot_position_world',p)


class GraspRotationMeasurementAdapter(f.LocalMeasurementAdapter):
    """Simulation measurement boundary: one arm's G/P site pair only.

    Raw world payload orientation is used transiently to form R_GP and is not
    stored or passed to the Observer. No remote robot state is sampled.
    """
    def __init__(self,xml):
        super().__init__(xml)
        self.gripper_weld_sites=tuple(int(self.model.eq_obj1id[i]) for i in self.equality_ids)
        self.payload_weld_sites=tuple(int(self.model.eq_obj2id[i]) for i in self.equality_ids)
        if any(int(self.model.eq_objtype[i])!=int(mujoco.mjtObj.mjOBJ_SITE) for i in self.equality_ids):
            raise ValueError('calibration is defined for site welds only')

    def collect_local_measurement_packets(self,plant_model,plant_data,**kwargs):
        basic=super().collect_local_measurement_packets(plant_model,plant_data,**kwargs)
        packets=[]
        for p in basic:
            g=self.gripper_weld_sites[p.arm];contact=self.payload_weld_sites[p.arm]
            rg=np.asarray(plant_data.site_xmat[g]).reshape(3,3)
            rp=np.asarray(plant_data.site_xmat[contact]).reshape(3,3)
            # Preserve MuJoCo's native quaternion lift: the artificial raw
            # multiplier coordinates depend on it, although SO(3) does not.
            qg=np.zeros(4);qp=np.zeros(4);qrel=np.zeros(4)
            mujoco.mju_mulQuat(qg,plant_data.xquat[int(plant_model.site_bodyid[g])],plant_model.site_quat[g])
            mujoco.mju_mulQuat(qp,plant_data.xquat[int(plant_model.site_bodyid[contact])],plant_model.site_quat[contact])
            mujoco.mju_mulQuat(qrel,qp*np.array([1.,-1.,-1.,-1.]),qg)
            measurement=LocalGraspRelativeRotationMeasurement(p.arm,rg.T@rp,qrel,p.timestamp,p.sample_available_time)
            packets.append(GraspRotationMeasurementPacket(
                **{item.name:getattr(p,item.name) for item in fields(LocalMeasurementPacket)},
                grasp_relative_rotation=measurement,weld_robot_rotation_world=rg,
                weld_robot_position_world=plant_data.site_xpos[g]))
        self.last_packets=tuple(packets)
        return self.last_packets


class LocalGraspCalibratedWrenchEstimator(f.NominalWrenchEstimator):
    """Packet + immutable local inertias only. No MuJoCo plant/model is kept."""
    def estimate_arm(self,packet):
        if not isinstance(packet,GraspRotationMeasurementPacket):
            raise TypeError('new Observer requires a local grasp relative-rotation measurement')
        if not np.array_equal(packet.body_ids,self._body_ids[packet.arm]):
            raise ValueError('foreign distal subtree')
        # Reconstruct only the orientation required by the local calibration.
        # Neither a payload position nor a world-state record is reconstructed.
        robot_rotation=packet.weld_robot_rotation_world
        object_rotation=robot_rotation@packet.grasp_relative_rotation.rotation_gripper_from_payload
        native=packet.grasp_relative_rotation.quaternion_payload_from_gripper
        lift_sign=1. if native[0]>=0 else -1.
        torque_map=(-lift_sign)*site_weld_torque_multiplier_to_physical_map_world(
            robot_rotation,object_rotation,packet.weld_torque_scale)
        distal_eef=distal_subtree_dynamics_wrench_from_measurement(self.local_models[packet.arm],packet)
        return calibrated_contact_from_measurement(packet,distal_eef,torque_map)


def calibrated_contact_from_measurement(packet,distal_eef,torque_map):
    """Subtract physical inertia first; transform only the weld pseudo-couple.

    Reference transport is done at the actual gripper weld point G. Therefore
    the multiplier map cannot incorrectly rotate a physical force lever-arm
    moment when G differs from the requested EEF reference point.
    """
    g=packet.weld_robot_position_world;e=packet.eef_position_world
    sensor_g=transport_wrench_world(rotate_wrench_to_world(packet.sensor_wrench,packet.sensor_rotation_world),
        packet.sensor_position_world,g)
    inertia_g=transport_wrench_world(distal_eef,e,g)
    contact_pseudo= sensor_g-inertia_g
    physical_g=np.r_[contact_pseudo[:3],torque_map@contact_pseudo[3:]]
    contact=transport_wrench_world(physical_g,g,e)
    if not np.isfinite(contact).all():raise FloatingPointError('non-finite local calibrated contact')
    return contact
