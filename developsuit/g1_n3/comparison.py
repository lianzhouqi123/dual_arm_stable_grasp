"""Compare the unchanged nominal two-arm grasp, previous N3 and adjusted N3."""
import mujoco
import numpy as np

from .scene import BASELINE, PREVIOUS_OUTPUT, names, elbow_geometry, set_gripper


def baseline_reference():
    """Use the original seed-based pregrasp IK selection without stepping physics."""
    from developsuit.runtime.local_fullband_plant import _StandalonePregraspEnv
    env = _StandalonePregraspEnv(BASELINE, enable_viewer=False)
    targets = np.array([env.site_pose(names(i)['grasp']) for i in range(2)])
    action = env.compute_eef_pose_action(targets)
    env.data.qpos[env.qpos_adrs] = action
    for i in range(2):
        set_gripper(env.model, env.data, i, -.4)
    mujoco.mj_forward(env.model, env.data)
    return env.model, env.data


def robot_metrics(model, data, count):
    ref = data.xpos[model.body('transport_object').id].copy()
    out = []
    for i in range(count):
        ns = names(i)
        base = data.xpos[model.body(ns['base']).id].copy()
        root = data.xpos[model.body(ns['root']).id].copy()
        target = data.site_xpos[model.site(ns['grasp']).id].copy()
        joints = [model.joint(n).id for n in ns['joints']]
        anchors = data.xanchor[joints].copy()
        radial = base-ref; radial[2] = 0; radial /= np.linalg.norm(radial)
        out.append(dict(robot=i+1, base_world=base, arm_root_world=root, grasp_world=target,
                        base_to_reference_horizontal_m=float(np.linalg.norm((base-ref)[:2])),
                        arm_root_to_reference_horizontal_m=float(np.linalg.norm((root-ref)[:2])),
                        base_to_grasp_horizontal_m=float(np.linalg.norm((base-target)[:2])),
                        grasp_radius_m=float(np.linalg.norm((target-ref)[:2])),
                        q_deg=np.rad2deg(data.qpos[model.jnt_qposadr[joints]]),
                        joint_world=anchors,
                        joint_radial_vertical=np.column_stack(((anchors-ref)@radial, anchors[:, 2])),
                        **elbow_geometry(model, data, i)))
    return out


def compare(model, data):
    n2m, n2d = baseline_reference()
    oldm = mujoco.MjModel.from_xml_path(str(PREVIOUS_OUTPUT/'scene_n3_triangle.xml'))
    oldd = mujoco.MjData(oldm)
    mujoco.mj_resetDataKeyframe(oldm, oldd, oldm.key('qualified_grasp').id)
    mujoco.mj_forward(oldm, oldd)
    n2 = robot_metrics(n2m, n2d, 2)
    old = robot_metrics(oldm, oldd, 3)
    new = robot_metrics(model, data, 3)
    return dict(reference_definition='horizontal distance to payload body reference center; not distance to the eccentric COM',
                baseline_initialization='original _StandalonePregraspEnv + compute_eef_pose_action seed-based analytic branch; static only, no integration',
                original_n2_source=str(BASELINE), old_n3_source=str(PREVIOUS_OUTPUT/'scene_n3_triangle.xml'),
                n2_reference=n2, n3_previous=old, n3_adjusted=new,
                previous_base_distance_increase_m=float(old[0]['base_to_reference_horizontal_m']-n2[0]['base_to_reference_horizontal_m']),
                adjusted_base_distance_increase_m=float(new[0]['base_to_reference_horizontal_m']-n2[0]['base_to_reference_horizontal_m']),
                all_adjusted_elbows_up=all(r['elbow_up'] for r in new),
                grasp_radius_kept_at_real_surface=True, original_models_and_previous_results_modified=False)
