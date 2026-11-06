from pathlib import Path
import hashlib
import json
import numpy as np
import mujoco
from demo.demo_local_fullband_admittance_full_demo import _json_safe
from developsuit.g1_n3.scene import names,ROOT,OUTPUT as G1_CURRENT,PREVIOUS_OUTPUT as G1_OLD

OUT=ROOT/'results/g2a_n3_physical_observer_qualification_v1'
XML=G1_CURRENT/'scene_n3_triangle.xml'
DT=.001
AXES=('Fx','Fy','Fz','Tx','Ty','Tz')

def write(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(_json_safe(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def load(path):
    with np.load(path) as z:return {k:z[k] for k in z.files}

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def product(a,b):
    v=np.zeros(4);mujoco.mju_mulQuat(v,a,b);return v

def skew(v):
    x,y,z=v;return np.array([[0,-z,y],[z,0,-x],[-y,x,0.]])

def body_vec(model,data,body,acceleration=False):
    v=np.zeros(6)
    (mujoco.mj_objectAcceleration if acceleration else mujoco.mj_objectVelocity)(model,data,mujoco.mjtObj.mjOBJ_BODY,body,v,0)
    return v

def make_state(yaw_deg=0.,xml=XML,source=G1_CURRENT):
    from scipy.spatial.transform import Rotation
    m=mujoco.MjModel.from_xml_path(str(xml));d=mujoco.MjData(m)
    s=load(source/'INITIAL_STATE.npz');d.qpos[:]=s['qpos'];d.qvel[:]=s['qvel'];d.eq_active[:]=s['eq_active']
    if yaw_deg:
        angle=np.deg2rad(yaw_deg);R=Rotation.from_euler('z',angle).as_matrix()
        for arm in range(3):
            ids=[m.joint(n).qposadr[0] for n in names(arm)['base_joints']]
            d.qpos[ids[:2]]=R[:2,:2]@d.qpos[ids[:2]];d.qpos[ids[2]]+=angle
        adr=m.joint('transport_object_freejoint').qposadr[0]
        d.qpos[adr:adr+3]=R@d.qpos[adr:adr+3]
        d.qpos[adr+3:adr+7]=product(np.array([np.cos(angle/2),0,0,np.sin(angle/2)]),d.qpos[adr+3:adr+7])
    mujoco.mj_forward(m,d)
    d.qfrc_applied[:]=d.qfrc_bias-d.qfrc_passive
    # G1 INITIAL_STATE is deliberately saved before grasp-weld activation.
    # Reproduce its supported short-physics activation sequence explicitly.
    for arm in range(3):d.eq_active[m.equality(names(arm)['weld']).id]=1
    mujoco.mj_forward(m,d)
    return m,d

def registry(model,count=3,order=None):
    from developsuit.g1_n3.audit import descendants
    result=[]
    for arm in range(count):
        ns=names(arm);eq=model.equality(ns['weld']).id
        site=model.site(ns['wrist']).id;root=model.body(ns['root']).id
        joints=[model.joint(n).id for n in ns['joints']]
        local=[j for j in range(model.njnt) if int(model.jnt_bodyid[j]) in descendants(model,root)]
        result.append(dict(arm=arm,force=model.sensor(ns['force']).id,torque=model.sensor(ns['torque']).id,
            sensor=site,eef=model.site(ns['eef']).id,robot_site=model.site(ns['eef']).id,
            payload_site=model.site(ns['grasp']).id,equality=eq,root=root,
            distal=np.asarray(descendants(model,int(model.site_bodyid[site]))),
            joint_qpos=model.jnt_qposadr[joints].copy(),joint_dof=model.jnt_dofadr[joints].copy(),
            local_qpos=model.jnt_qposadr[local].copy(),local_dof=model.jnt_dofadr[local].copy()))
    if order is not None:
        # Registry identity is independent of physical arm index.
        result=[dict(result[i],arm=j) for j,i in enumerate(order)]
    return result
