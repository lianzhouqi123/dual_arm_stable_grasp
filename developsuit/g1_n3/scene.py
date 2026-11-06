"""Clone the baseline robot without editing its source or physical parameters."""
from __future__ import annotations

import copy
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "developsuit/assets/robots/mobile_robot.xml"
PREVIOUS_OUTPUT = ROOT / "results/g1_n3_triangle_grasp_model_qualification_v1"
OUTPUT = ROOT / "results/g1_n3_triangle_grasp_model_qualification_v2_elbow_up"
PHI = np.arange(3) * 2 * np.pi / 3
# Source XML comments and existing analytical-IK interface specify these limits;
# the compiled baseline arm joints themselves have no enabled range limits.
ARM_LIMITS = np.deg2rad([[-178, 178], [-130, 130], [-135, 135],
                        [-178, 178], [-128, 128], [-360, 360]])
ELBOW_UP_MIN_RISE_M = .02


def suffix(i):
    return "" if i == 0 else f"_{i + 1}"


def names(i):
    s = suffix(i)
    return dict(base=f"base_link{s}", root=f"arm_base_link_left{s}",
                distal=f"base_gripper_left{s}", eef=f"end_effector_left{s}",
                wrist=f"eef_left_wrench{s}", grasp=f"grasp_on_object_{i+1}",
                weld=f"grasp_weld_left{s}",
                joints=[f"joint{k}_left{s}" for k in range(1, 7)],
                base_joints=[f"base_x{s}", f"base_y{s}", f"base_yaw{s}"],
                force=f"F_eef_left{s}", torque=f"T_eef_left{s}")


def fmt(a):
    return " ".join(f"{float(v):.17g}" for v in np.ravel(a))


def quat_wxyz(r):
    q = Rotation.from_matrix(r).as_quat()
    return np.r_[q[3], q[:3]]


def tool_rotation(phi):
    # Tool +z approaches the rim radially inward; finger closing axis +x is up.
    x = np.array([0., 0., 1.])
    z = -np.array([np.cos(phi), np.sin(phi), 0.])
    return np.column_stack((x, np.cross(z, x), z))


def generate(path, radius=1., object_height=.5):
    tree = ET.parse(BASELINE)
    root = tree.getroot()
    root.set("model", "G1_N3_independent_triangle")
    root.find("compiler").set("meshdir", str(BASELINE.parent / "meshes"))
    # The official loader sets CONTROL_DT=0.001, overriding XML default 0.002.
    root.findall("option")[0].set("timestep", "0.001")
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="960")
    world = root.find("worldbody")
    first = world.find("body[@name='base_link']")
    # Preserve the complete first and second trees, add a renamed first tree.
    third = copy.deepcopy(first)
    original_names = {e.get("name") for e in first.iter() if e.get("name")}
    mapping = {n: n + "_3" for n in original_names}

    def rename(element):
        for e in element.iter():
            for key, val in list(e.attrib.items()):
                if val in mapping:
                    e.set(key, mapping[val])
                elif key == "name":
                    e.set(key, val + "_3")
        return element

    world.append(rename(third))
    for section in ("equality", "contact", "actuator", "sensor"):
        container = root.find(section)
        for e in list(container):
            # Only elements referring to the first robot (no second-arm refs).
            if any(v in original_names for v in e.attrib.values()):
                new = rename(copy.deepcopy(e))
                if new.tag == "weld":
                    new.set("name", "grasp_weld_left_3")
                    new.set("site2", "grasp_on_object_3")
                container.append(new)
    obj = world.find("body[@name='transport_object']")
    obj.set("pos", fmt([0, 0, object_height]))
    for old in list(obj.findall("site")):
        obj.remove(old)
    for i, phi in enumerate(PHI):
        ET.SubElement(obj, "site", name=names(i)["grasp"],
                      pos=fmt([.25*np.cos(phi), .25*np.sin(phi), 0]),
                      quat=fmt(quat_wxyz(tool_rotation(phi))), type="sphere",
                      size="0.006", rgba=(["1 0.2 0.2 1", "0.2 1 0.2 1", "0.2 0.3 1 1"][i]))
    # All grasp welds remain inactive until SE(3), collision and math gates pass.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree, space="  ")
    tree.write(path, encoding="utf-8", xml_declaration=True)
    return dict(base_radius_m=radius, object_height_m=object_height,
                grasp_radius_m=.25, grasp_z_object_m=0., phi_rad=PHI.tolist(),
                base_yaw_rad=(PHI+np.pi).tolist(), timestep_s=.001,
                original_xml_default_timestep_s=.002,
                timestep_source="local_fullband_plant.CONTROL_DT / official loader",
                payload_geometry_changed=False, payload_inertia_changed=False,
                ik_posture="elbow_up", elbow_up_min_rise_m=ELBOW_UP_MIN_RISE_M,
                tool_local_x="world up / finger closing", tool_local_z="radially inward")


def initialize(model, config, gripper=-.4):
    data = mujoco.MjData(model)
    for i, phi in enumerate(PHI):
        ns = names(i)
        values = [config["base_radius_m"]*np.cos(phi),
                  config["base_radius_m"]*np.sin(phi), phi+np.pi]
        for name, value in zip(ns["base_joints"], values):
            data.qpos[model.joint(name).qposadr[0]] = value
        set_gripper(model, data, i, gripper)
    for i in range(model.neq):
        if model.eq_type[i] == mujoco.mjtEq.mjEQ_WELD:
            data.eq_active[i] = False
    mujoco.mj_forward(model, data)
    return data


def set_gripper(model, data, i, q):
    s = suffix(i)
    # Satisfy the existing five linkage equality relations before activation.
    for stem, ratio in [("Left_1", 1), ("Left_Support", -1), ("Left_2", 1),
                        ("Right_2", -1), ("Right_1", -1), ("Right_Support", -1)]:
        data.qpos[model.joint(f"{stem}_Joint_gripper_left{s}").qposadr[0]] = q*ratio


def jacobian(model, data, site, dofs=None):
    p, r = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, p, r, site)
    j = np.vstack((p, r))
    return j if dofs is None else j[:, dofs]


def pose_error(data, actual, target):
    p = data.site_xpos[target] - data.site_xpos[actual]
    re = data.site_xmat[target].reshape(3, 3) @ data.site_xmat[actual].reshape(3, 3).T
    return np.r_[p, Rotation.from_matrix(re).as_rotvec()]


def elbow_geometry(model, data, i):
    """Evaluate elbow posture from actual joint anchors, not angle signs."""
    joints = [model.joint(n).id for n in names(i)['joints']]
    shoulder, elbow, wrist = [data.xanchor[joints[k]].copy() for k in [1, 2, 3]]
    rise = float(elbow[2] - max(shoulder[2], wrist[2]))
    return dict(joint2_world=shoulder, joint3_world=elbow, joint4_world=wrist,
                elbow_rise_m=rise, elbow_up=rise > ELBOW_UP_MIN_RISE_M)


def solve_ik(model, data, i, seed=None):
    """Refine RM65 branches, preferring the baseline's geometric elbow-up posture.

    Full SE(3) feasibility comes first, elbow-up second, then closeness to the
    existing pregrasp seed. Jacobian conditioning breaks remaining ties. The
    caller must reject a result whose posture/limits/pose gates do not pass.
    """
    from scipy.optimize import least_squares
    from developsuit.utils.rm65_analytical_ik import rm65_analytical_ik_quat
    ns = names(i)
    joints = [model.joint(n).id for n in ns["joints"]]
    adr = model.jnt_qposadr[joints]
    e, g, b = model.site(ns["eef"]).id, model.site(ns["grasp"]).id, model.body(ns["root"]).id
    rot = data.xmat[b].reshape(3, 3)
    target = data.site_xpos[g].copy()
    goalrot = data.site_xmat[g].reshape(3, 3).copy()
    q0 = np.deg2rad([0., -40., -120., 0., 70., 0.]) if seed is None else seed
    solutions = rm65_analytical_ik_quat(rot.T@(target-data.xpos[b]),
                                        quat_wxyz(rot.T@goalrot), d6_tcp_m=.3612, q_seed=q0)
    starts = [q0] if solutions is None else sorted(solutions, key=lambda q: np.linalg.norm(q-q0))
    candidates = []
    for start in starts:
        def fun(q):
            data.qpos[adr] = q
            mujoco.mj_forward(model, data)
            err = pose_error(data, e, g)
            return np.r_[err[:3]/.25, err[3:]]
        result = least_squares(fun, np.clip(start, ARM_LIMITS[:, 0]+1e-8, ARM_LIMITS[:, 1]-1e-8),
                               bounds=(ARM_LIMITS[:, 0], ARM_LIMITS[:, 1]),
                               xtol=1e-13, ftol=1e-13, gtol=1e-13, max_nfev=180)
        fun(result.x)
        error = pose_error(data, e, g)
        j = jacobian(model, data, e, model.jnt_dofadr[joints])
        sv = np.linalg.svd(np.diag([4, 4, 4, 1, 1, 1])@j, compute_uv=False)
        candidates.append(dict(q=result.x.copy(), error=error, singular=sv,
                               cost=float(np.linalg.norm(error)), nfev=result.nfev,
                               seed_distance=float(np.linalg.norm((result.x-q0+np.pi)%(2*np.pi)-np.pi)),
                               **elbow_geometry(model, data, i)))
    candidates.sort(key=lambda c: (c["cost"] > 1e-8, not c['elbow_up'],
                                    c['seed_distance'], -c["singular"][-1]))
    best = candidates[0]
    data.qpos[adr] = best["q"]
    mujoco.mj_forward(model, data)
    return best, candidates
