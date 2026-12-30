"""Arm-only causal rigid-body recursion; no contact/constraint dynamics solve."""
from dataclasses import replace
from xml.etree import ElementTree as ET
import mujoco
import numpy as np


def _vec(x):
    return ' '.join(format(float(v), '.17g') for v in np.asarray(x).ravel())


class LocalCausalReconstruction:
    """One free base plus every joint/body of one arm, including fingers.

    Fixed first-order backward differences, dt=1ms, initial acceleration zero.
    Both base velocity samples are world expressed at the root origin. MuJoCo
    freejoint translation is world expressed; rotation is body expressed.
    Only kinematics/comPos/comVel/rne are run. There are no welds or payload.
    """
    def __init__(self, nominal_model, arm_root, distal_ids, dt=.001, *, free_root=True):
        src = nominal_model
        xml = ET.Element('mujoco', model='local_observer_arm')
        ET.SubElement(xml, 'compiler', angle='radian', balanceinertia='true')
        ET.SubElement(xml, 'option', gravity=_vec(src.opt.gravity), timestep=str(dt))
        world = ET.SubElement(xml, 'worldbody')
        self.original_ids = []
        def add(parent, body_id):
            self.original_ids.append(body_id)
            root = free_root and body_id == arm_root
            body = ET.SubElement(parent, 'body', name=str(src.body(body_id).name),
                pos=_vec(np.zeros(3) if root else src.body_pos[body_id]),
                quat=_vec([1,0,0,0] if root else src.body_quat[body_id]))
            if src.body_mass[body_id] > 0:
                ET.SubElement(body, 'inertial', pos=_vec(src.body_ipos[body_id]),
                    quat=_vec(src.body_iquat[body_id]), mass=str(src.body_mass[body_id]),
                    diaginertia=_vec(src.body_inertia[body_id]))
            if root:
                ET.SubElement(body, 'freejoint', name='local_base')
            for j in range(src.njnt):
                if int(src.jnt_bodyid[j]) != body_id:
                    continue
                kind = int(src.jnt_type[j])
                if kind not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                    raise ValueError('only scalar local arm joints are supported')
                ET.SubElement(body, 'joint', name=str(src.joint(j).name),
                    type='hinge' if kind == int(mujoco.mjtJoint.mjJNT_HINGE) else 'slide',
                    pos=_vec(src.jnt_pos[j]), axis=_vec(src.jnt_axis[j]),
                    ref=str(src.qpos0[src.jnt_qposadr[j]]), limited='false')
            for child in range(1, src.nbody):
                if int(src.body_parentid[child]) == body_id:
                    add(body, child)
        add(world, int(arm_root))
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding='unicode'))
        self.data = mujoco.MjData(self.model)
        self.distal_ids = [self.model.body(str(src.body(int(i)).name)).id for i in distal_ids]
        self.dt = dt
        self.previous = None
        self.initialized = False

    def reconstruct(self, packet):
        m,d = self.model,self.data
        twist = packet.base_twist_world
        dq = packet.local_joint_velocity
        if self.previous is None:
            ddq = np.zeros_like(dq)
            base_acc = np.zeros(6)
        else:
            old_dq, old_twist, old_time = self.previous
            elapsed = packet.timestamp-old_time
            if elapsed <= 0 or abs(elapsed-self.dt)>1e-7:
                raise ValueError('causal reconstruction requires consecutive 1ms samples')
            ddq = (dq-old_dq)/elapsed
            base_acc = (twist-old_twist)/elapsed
        self.initialized = self.previous is not None
        self.previous = (dq.copy(),twist.copy(),packet.timestamp)
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, packet.base_pose_world[3:])
        rotation = rotation.reshape(3,3)
        d.qpos[:7] = packet.base_pose_world
        d.qpos[7:] = packet.local_joint_position
        d.qvel[:6] = np.r_[twist[:3], rotation.T@twist[3:]]
        d.qvel[6:] = dq
        d.qacc[:6] = np.r_[base_acc[:3], rotation.T@base_acc[3:]]
        d.qacc[6:] = ddq
        mujoco.mj_kinematics(m,d)
        mujoco.mj_comPos(m,d)
        mujoco.mj_comVel(m,d)
        # Explicit acceleration forward recursion. mj_rne uses temporary
        # accelerations and does not publish them to data.cacc.
        d.cacc[0] = np.r_[np.zeros(3), -np.asarray(m.opt.gravity)]
        for body in range(1,m.nbody):
            start=int(m.body_dofadr[body]);count=int(m.body_dofnum[body])
            span=slice(start,start+count)
            d.cacc[body] = (d.cacc[int(m.body_parentid[body])]
                + d.cdof_dot[span].T@d.qvel[span]
                + d.cdof[span].T@d.qacc[span])
        acc=[]
        for body in self.distal_ids:
            value=np.zeros(6)
            mujoco.mj_objectAcceleration(m,d,mujoco.mjtObj.mjOBJ_BODY,body,value,0)
            acc.append(value)
        return replace(packet,body_accelerations_world=np.asarray(acc),
            acceleration_source='LOCAL_CAUSAL_KINEMATICS')
