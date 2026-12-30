"""Post-step diagnostics only. Never feed constraint multipliers to the controller."""
import mujoco
import numpy as np


def weld_measurement(model, data, equality_ids):
    """World wrenches at the actual gripper sites, for a free-joint payload.

    The Euler step leaves the geometry and solved forces at the interval start.
    Exclude support contacts, then remove the common wrench about the grasp centroid.
    """
    ids = np.asarray(equality_ids)
    sites = model.eq_obj1id[ids]
    payload = model.site_bodyid[model.eq_obj2id[ids[0]]]
    start = model.jnt_dofadr[model.body_jntadr[payload]]
    rotation = data.xmat[payload].reshape(3, 3)
    points = data.site_xpos[sites]
    wrench = np.empty((len(ids), 6))
    work = np.empty(model.nv)
    equality = data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY
    for i, eq in enumerate(ids):
        multipliers = np.where(equality & (data.efc_id == eq), data.efc_force, 0.)
        mujoco.mj_mulJacTVec(model, data, work, multipliers)
        wrench[i, :3] = work[start:start+3]
        wrench[i, 3:] = rotation @ work[start+3:start+6]
    force, moment = wrench[:, :3], wrench[:, 3:]
    moment += np.cross(data.xpos[payload] - points, force)
    r = points - points.mean(axis=0)
    skew = np.cross(np.eye(3), r[:, None, :])
    gram = len(ids)*np.eye(3) + (skew @ skew.transpose(0, 2, 1)).sum(axis=0)
    common = np.linalg.solve(gram, (moment + np.cross(r, force)).sum(axis=0))
    internal = np.c_[force - force.mean(axis=0) + np.cross(r, common), moment - common]
    return dict(weld_contact_world=wrench, weld_internal_world=internal)
