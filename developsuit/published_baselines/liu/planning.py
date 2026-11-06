"""Offline nominal planning adapter; never reads a future physical state.

This planner uses only the original desired object trajectory, static
calibration and the two measured root poses at the end of common pregrasp.
The chosen 25Hz IK knots match the paper's execution rate; cubic interpolation
produces a 1kHz servo reference. This is separate from Eq.(9).
"""
from __future__ import annotations
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation
from .controller import NominalMotionPlan
from ..spatial import AdaptationBlocked, point_twist_map, finite, rotation
from developsuit.utils.rm65_analytical_ik import rm65_analytical_ik_quat


def build_nominal_plan(schedule, calibration, root_poses, initial_q, start_index=8500):
    poses = finite(schedule['desired_pose'][start_index:])
    root_poses = finite(root_poses, (2, 7))
    initial_q = finite(initial_q, (2, 6))
    times = np.arange(start_index, start_index+len(poses))*.001
    knots = np.unique(np.r_[np.arange(0, len(poses), 40), len(poses)-1]).astype(int)
    qknots = np.empty((len(knots), 2, 6))
    seeds = initial_q.copy()
    roots_R = [rotation(p) for p in root_poses]
    grasps = np.asarray(calibration['grasps'])
    for k, index in enumerate(knots):
        obj = poses[index]
        Ro = rotation(obj)
        for arm in range(2):
            pe = obj[:3]+Ro@grasps[arm, :3]
            Re = Ro@rotation(grasps[arm])
            p_root = roots_R[arm].T@(pe-root_poses[arm, :3])
            q_root = Rotation.from_matrix(roots_R[arm].T@Re).as_quat()[[3, 0, 1, 2]]
            solutions = rm65_analytical_ik_quat(p_root, q_root, d6_tcp_m=.3612, q_seed=seeds[arm])
            if solutions is None or not len(solutions):
                raise AdaptationBlocked(f'Liu nominal IK failed at original task t={times[index]}, arm={arm+1}')
            diff = (solutions-seeds[arm]+np.pi)%(2*np.pi)-np.pi
            chosen = diff[np.argmin(np.linalg.norm(diff, axis=1))]
            seeds[arm] = seeds[arm]+chosen
            qknots[k, arm] = seeds[arm]
    spline = CubicSpline(times[knots], qknots, axis=0, bc_type=((1, np.zeros((2, 6))), (1, np.zeros((2, 6)))))
    q, dq = spline(times), spline(times, 1)
    href = np.empty_like(q)
    for idx, obj in enumerate(poses):
        Ro = rotation(obj)
        points = (Ro@(grasps[:, :3]-calibration['com']).T).T
        G = np.hstack([point_twist_map(r).T for r in points])
        acc = np.asarray(schedule['desired_acceleration'][start_index+idx])
        force = calibration['mass']*(acc[:3]+[0., 0., 9.81])
        inertia = Ro@np.diag([.02, .02, .02])@Ro.T
        moment = inertia@acc[3:]
        # Robot-on-object support plan -> object-on-robot source h_ref.
        href[idx] = -(np.linalg.pinv(G, rcond=1e-12)@np.r_[force, moment]).reshape(2, 6)
    plan = NominalMotionPlan(times, q, dq, href)
    return plan, dict(ik_knots=len(knots), knot_period_s=.04, interpolation='cubic joint spline',
                      measured_root_poses_at_planning=root_poses, future_actual_states_used=0,
                      uses_original_desired_acceleration_unchanged=True,
                      note='constant-root nominal plan; passive root motion and closed-chain execution still require qualification')
