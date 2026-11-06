"""Read-only model, collision, independent-dynamics and constraint inspections."""
from __future__ import annotations

import copy
import itertools
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .scene import BASELINE, names, jacobian, pose_error
from developsuit.utils.mujoco_compat import full_mass_matrix


def descendants(model, root):
    result = []
    for b in range(root, model.nbody):
        p = b
        while p > 0 and p != root:
            p = int(model.body_parentid[p])
        if p == root:
            result.append(b)
    return result


def dense_constraint_jacobian(model, data):
    if not mujoco.mj_isSparse(model):
        return data.efc_J.reshape(data.nefc, model.nv).copy()
    out = np.zeros((data.nefc, model.nv))
    for row in range(data.nefc):
        address, count = int(data.efc_J_rowadr[row]), int(data.efc_J_rownnz[row])
        out[row, data.efc_J_colind[address:address+count]] = data.efc_J[address:address+count]
    return out


def model_audit(model, data, scene_path):
    baseline = mujoco.MjModel.from_xml_path(str(BASELINE))
    robots = []
    comparison = []
    mass = full_mass_matrix(model, data)
    from developsuit.controllers.rbf_v3 import MovingBasePinocchioArm
    pin_results = []
    for i in range(3):
        ns = names(i)
        root = model.body(ns["base"]).id
        bodies = descendants(model, root)
        joints = [j for j in range(model.njnt) if model.jnt_bodyid[j] in bodies]
        qpos = [int(model.jnt_qposadr[j]) for j in joints]
        dofs = [int(model.jnt_dofadr[j]) for j in joints]
        actuators = [a for a in range(model.nu) if int(model.actuator_trnid[a, 0]) in joints]
        sites = [s for s in range(model.nsite) if int(model.site_bodyid[s]) in bodies]
        sensors = [s for s in range(model.nsensor) if int(model.sensor_objid[s]) in sites]
        record = dict(robot=i+1, names=ns, root_body_id=root, root_parent_id=int(model.body_parentid[root]),
                      body_ids=bodies, joint_ids=joints, qpos_addresses=qpos, dof_addresses=dofs,
                      actuator_ids=actuators, sensor_ids=sensors, site_ids=sites,
                      distal_subtree_ids=descendants(model, model.body(ns["distal"]).id),
                      mass_kg=float(model.body_mass[bodies].sum()),
                      bodies=[dict(id=b, name=model.body(b).name, mass_kg=float(model.body_mass[b]),
                                   com=model.body_ipos[b].copy(), principal_inertia=model.body_inertia[b].copy(),
                                   inertia_quat=model.body_iquat[b].copy()) for b in bodies],
                      joints=[dict(id=j, name=model.joint(j).name, damping=float(model.dof_damping[model.jnt_dofadr[j]]),
                                   frictionloss=float(model.dof_frictionloss[model.jnt_dofadr[j]]),
                                   armature=float(model.dof_armature[model.jnt_dofadr[j]]),
                                   stiffness=float(model.jnt_stiffness[j]), limited=bool(model.jnt_limited[j]),
                                   range=model.jnt_range[j].copy()) for j in joints],
                      actuators=[dict(id=a, name=model.actuator(a).name, joint=int(model.actuator_trnid[a, 0]),
                                      gear=model.actuator_gear[a].copy()) for a in actuators],
                      sensors=[dict(id=s, name=model.sensor(s).name, site_id=int(model.sensor_objid[s]),
                                    body_id=int(model.site_bodyid[model.sensor_objid[s]]),
                                    address=int(model.sensor_adr[s]), dimension=int(model.sensor_dim[s]),
                                    objtype=int(model.sensor_objtype[s]), type=int(model.sensor_type[s])) for s in sensors])
        robots.append(record)
        # Compare each cloned first robot to the unmodified first baseline tree.
        baseb = descendants(baseline, baseline.body('base_link').id)
        basej = [j for j in range(baseline.njnt) if baseline.jnt_bodyid[j] in baseb]
        basea = [a for a in range(baseline.nu) if int(baseline.actuator_trnid[a, 0]) in basej]
        for field in ('body_mass', 'body_inertia', 'body_ipos', 'body_iquat', 'body_pos', 'body_quat'):
            comparison.append(dict(robot=i+1, field=field,
                                   max_difference=float(np.max(np.abs(getattr(model, field)[bodies]-getattr(baseline, field)[baseb])))))
        for field, ids, original in [('dof_damping', dofs, baseline.jnt_dofadr[basej]),
                                    ('dof_frictionloss', dofs, baseline.jnt_dofadr[basej]),
                                    ('dof_armature', dofs, baseline.jnt_dofadr[basej]),
                                    ('jnt_stiffness', joints, basej), ('actuator_gear', actuators, basea)]:
            comparison.append(dict(robot=i+1, field=field,
                                   max_difference=float(np.max(np.abs(getattr(model, field)[ids]-getattr(baseline, field)[original])))))
        arm = MovingBasePinocchioArm(scene_path, ns['root'], ns['joints'], ns['distal'], (0, 0, .2))
        js = [model.joint(n).id for n in ns['joints']]
        # Identical chosen joint state is used for exact cross-instance comparison.
        common_q = data.qpos[[model.joint(n).qposadr[0] for n in names(0)['joints']]]
        b = model.body(ns['root']).id
        evaluation = arm.evaluate(np.r_[data.xpos[b], data.xquat[b]], np.zeros(6), common_q, np.zeros(6))
        pin_results.append(dict(robot=i+1, nq=arm.model.nq, nv=arm.model.nv,
                                total_mass_kg=float(sum(x.mass for x in arm.model.inertias)),
                                mass_qq=evaluation.mass_qq.copy(), gravity_q=evaluation.nonlinear_q.copy(),
                                mass_eigenvalues=np.linalg.eigvalsh(evaluation.mass_qq).tolist(),
                                payload_included=False,
                                fixed_gripper_approximation='existing nominal interface rigidly merges gripper at q=0'))
    cross_mass = []
    for a, b in itertools.combinations(robots, 2):
        cross_mass.append(dict(pair=[a['robot'], b['robot']],
                               max_abs=float(np.abs(mass[np.ix_(a['dof_addresses'], b['dof_addresses'])]).max())))
    # With welds disabled, perturb third distal body and verify sensor locality.
    probe = mujoco.MjData(model)
    probe.qpos[:] = data.qpos
    probe.eq_active[:] = data.eq_active
    mujoco.mj_forward(model, probe)
    before = probe.sensordata.copy()
    probe.xfrc_applied[model.body(names(2)['distal']).id, :3] = [.1, .2, .3]
    mujoco.mj_forward(model, probe)
    sensor_response = []
    for i in range(3):
        ns = names(i)
        ids = [model.sensor(ns[k]).id for k in ['force', 'torque']]
        adr = np.concatenate([np.arange(model.sensor_adr[s], model.sensor_adr[s]+3) for s in ids])
        sensor_response.append(float(np.linalg.norm(probe.sensordata[adr]-before[adr])))
    payload = model.body('transport_object').id
    p2 = baseline.body('transport_object').id
    return dict(n2=dict(nq=baseline.nq, nv=baseline.nv, nu=baseline.nu, nsensor=baseline.nsensor,
                        neq=baseline.neq, total_mass_kg=float(baseline.body_mass.sum())),
                n3=dict(nq=model.nq, nv=model.nv, nu=model.nu, nsensor=model.nsensor,
                        neq=model.neq, total_mass_kg=float(model.body_mass.sum())), robots=robots,
                payload=dict(body_id=payload, mass_kg=float(model.body_mass[payload]),
                             com_body=model.body_ipos[payload].copy(), principal_inertia=model.body_inertia[payload].copy(),
                             inertia_quat=model.body_iquat[payload].copy(),
                             baseline_mass=float(baseline.body_mass[p2]),
                             inertia_difference=float(np.max(np.abs(model.body_inertia[payload]-baseline.body_inertia[p2])))),
                baseline_parameter_comparisons=comparison, unconstrained_cross_inertia=cross_mass,
                independent_nominal_dynamics=pin_results,
                nominal_mass_cross_instance_error=max(float(np.linalg.norm(p['mass_qq']-pin_results[0]['mass_qq'])) for p in pin_results),
                nominal_gravity_cross_instance_error=max(float(np.linalg.norm(p['gravity_q']-pin_results[0]['gravity_q'])) for p in pin_results),
                third_sensor_force_probe_response=sensor_response,
                unconstrained_mass_eigenvalues=np.linalg.eigvalsh(mass).tolist(),
                n2_regression=dict(loads=True, arm1_and_arm2_baseline_equal=all(c['max_difference']==0 for c in comparison),
                                   xml_timestep_s=baseline.opt.timestep, effective_official_loader_timestep_s=.001))


def collision_audit(model, data, scene_path, tolerance):
    explicit = {frozenset((model.body(e.get('body1')).id, model.body(e.get('body2')).id))
                for e in ET.parse(scene_path).getroot().find('contact')}
    # Select one mesh instance per actual shape, preferring collision over visual duplicates.
    representative = {}
    for g in range(model.ngeom):
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        key = (int(model.geom_bodyid[g]), int(model.geom_type[g]), int(model.geom_dataid[g]))
        if key not in representative or model.geom_contype[g]:
            representative[key] = g
    robots = [set(descendants(model, model.body(names(i)['base']).id)) for i in range(3)]
    def owner(body):
        return next((i+1 for i, s in enumerate(robots) if body in s), 0)
    distances, excluded = [], []
    minima = {'inter_robot': 10., 'self_nonadjacent': 10., 'robot_payload': 10., 'robot_support': 10.}
    for a, b in itertools.combinations(representative.values(), 2):
        ba, bb = int(model.geom_bodyid[a]), int(model.geom_bodyid[b])
        if ba == bb:
            continue
        # Existing same-body/parent-child MuJoCo filters, explicit mechanical linkage exclusions.
        reason = ('baseline explicit linkage exclusion' if frozenset((ba, bb)) in explicit else
                  'adjacent parent-child rigid or joint attachment' if model.body_parentid[ba] == bb or model.body_parentid[bb] == ba else None)
        if reason:
            excluded.append(dict(body1=model.body(ba).name, body2=model.body(bb).name, reason=reason))
            continue
        oa, ob = owner(ba), owner(bb)
        category = ('inter_robot' if oa and ob and oa != ob else 'self_nonadjacent' if oa and ob else
                    'robot_payload' if (oa or ob) and 'transport_object' in (model.body(ba).name, model.body(bb).name) else
                    'robot_support' if oa or ob else 'environment')
        # Direct convex geom distance also checks originally disabled arm meshes.
        endpoints = np.zeros(6)
        value = float(mujoco.mj_geomDistance(model, data, a, b, 10., endpoints))
        method = 'signed convex distance'
        lower_bound = float(np.linalg.norm(data.geom_xpos[a]-data.geom_xpos[b])-model.geom_rbound[a]-model.geom_rbound[b])
        # 3.11 box-box queries can return zero for distant unequal-size boxes,
        # with witness endpoints inconsistent with that scalar. Do not label
        # this as touching. A disjoint enclosing-sphere bound proves clearance.
        witness_length = float(np.linalg.norm(endpoints[3:]-endpoints[:3]))
        if value >= 0 and abs(value-witness_length) > 1e-5:
            if lower_bound > 0:
                value, method = lower_bound, 'conservative enclosing-sphere clearance lower bound (inconsistent distance witness)'
            else:
                value = float(mujoco.mj_geomDistance(model, data, a, b, .01, endpoints))
                method = 'near-field signed convex query; positive values may be capped at 10mm'
        rec = dict(geom1=a, geom2=b, name1=model.geom(a).name or model.body(ba).name+'::visual',
                   name2=model.geom(b).name or model.body(bb).name+'::visual', distance_m=value,
                   category=category, body1=ba, body2=bb, distance_method=method,
                   enclosing_sphere_clearance_lower_bound_m=lower_bound)
        distances.append(rec)
        if category in minima:
            minima[category] = min(minima[category], value)
    contacts = []
    for k in range(data.ncon):
        c = data.contact[k]
        contacts.append(dict(geom1=int(c.geom1), geom2=int(c.geom2),
                             name1=model.geom(c.geom1).name, name2=model.geom(c.geom2).name,
                             distance_m=float(c.dist), position=c.pos.copy(), dim=int(c.dim)))
    illegal = [r for r in distances if r['distance_m'] < -tolerance]
    return dict(pass_no_illegal_penetration=not illegal, penetration_tolerance_m=tolerance,
                contacts=contacts, direct_convex_distances=distances, minimum_distances_m=minima,
                illegal_penetrations=illegal, inherited_filtered_pairs=excluded,
                added_xml_exclusions=[dict(e.attrib, reason='equivalent third-robot baseline linkage filter')
                                      for e in ET.parse(scene_path).getroot().find('contact') if '_3' in str(e.attrib)],
                method='MuJoCo runtime contacts plus direct convex distances for enabled and disabled robot mesh shapes',
                disabled_meshes_checked=True,
                limitation='convex MJCF mesh collision shapes; no continuous swept-volume certification')


def weld_snapshot(model, data):
    j = dense_constraint_jacobian(model, data)
    eqrows = (data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY)
    payload = model.body('transport_object').id
    object_joint = model.joint('transport_object_freejoint').id
    objdofs = np.arange(model.jnt_dofadr[object_joint], model.jnt_dofadr[object_joint]+6)
    entries, allrows = [], []
    for i in range(3):
        ns = names(i)
        eq = model.equality(ns['weld']).id
        rows = np.flatnonzero(eqrows & (data.efc_id == eq))
        allrows.extend(rows.tolist())
        e, g = model.site(ns['eef']).id, model.site(ns['grasp']).id
        error = pose_error(data, e, g)
        relative_twist = (jacobian(model, data, e)-jacobian(model, data, g))@data.qvel
        # Convert J^T*lambda on the object into physical contact wrench.
        # Raw rotational equality multipliers are not physical moment components.
        basis = np.zeros((model.nv, 6), order='F')
        for axis in range(6):
            unit = np.eye(6)[axis]
            mujoco.mj_applyFT(model, data, unit[:3], unit[3:], data.site_xpos[g], payload, basis[:, axis])
        generalized = j[rows].T@data.efc_force[rows]
        physical = np.linalg.solve(basis[objdofs], generalized[objdofs])
        entries.append(dict(time_s=float(data.time), robot=i+1, eq_id=eq,
                            active=bool(data.eq_active[eq]), rows=len(rows),
                            position_error_m=float(np.linalg.norm(error[:3])),
                            orientation_error_deg=float(np.rad2deg(np.linalg.norm(error[3:]))),
                            relative_speed=float(np.linalg.norm(relative_twist)),
                            efc_pos_max=float(np.abs(data.efc_pos[rows]).max()) if len(rows) else 0.,
                            constraint_force_n=float(np.linalg.norm(physical[:3])),
                            constraint_torque_nm=float(np.linalg.norm(physical[3:])),
                            physical_wrench=physical.copy(),
                            equality_multiplier=data.efc_force[rows].copy()))
    wj = j[allrows]
    sv = np.linalg.svd(wj, compute_uv=False)
    return entries, dict(rows=len(allrows), rank=int(np.linalg.matrix_rank(wj)),
                         singular_values=sv.tolist(), raw_mixed_unit_condition=float(np.linalg.cond(wj)),
                         jacobian=wj.copy(), row_indices=allrows)


def short_physics(model, initial, thresholds):
    """200 ms ideal supported bench test with a 0.1 N / 10 ms object pulse.

    The constant support vector cancels initial bias and passive spring forces
    once. It is an external ideal fixture, not a tracking/Primary controller.
    """
    data = mujoco.MjData(model)
    data.qpos[:] = initial.qpos
    data.eq_active[:] = initial.eq_active
    mujoco.mj_forward(model, data)
    support = data.qfrc_bias.copy()-data.qfrc_passive.copy()
    for i in range(3):
        data.eq_active[model.equality(names(i)['weld']).id] = True
    data.qfrc_applied[:] = support
    mujoco.mj_forward(model, data)
    rows, j0 = weld_snapshot(model, data)
    snapshots, qpos, qvel, sensors, contacts, solver = [rows], [data.qpos.copy()], [data.qvel.copy()], [data.sensordata.copy()], [data.ncon], []
    jacfinal = j0
    impulse = np.zeros((model.nv,))
    mujoco.mj_applyFT(model, data, np.array([.1, 0., 0.]), np.zeros(3),
                      data.xipos[model.body('transport_object').id], model.body('transport_object').id, impulse)
    steps = round(thresholds['short_window_s']/model.opt.timestep)
    for k in range(steps):
        data.qfrc_applied[:] = support+(impulse if k < 10 else 0.)
        mujoco.mj_step(model, data)
        # Synchronize derived quantities with the recorded post-integration qpos.
        mujoco.mj_forward(model, data)
        r, jacfinal = weld_snapshot(model, data)
        snapshots.append(r)
        qpos.append(data.qpos.copy()); qvel.append(data.qvel.copy()); sensors.append(data.sensordata.copy())
        contacts.append(data.ncon)
        solver.append(int(np.max(data.solver_niter)) if len(data.solver_niter) else 0)
    records = [r for group in snapshots for r in group]
    warnings = [dict(index=k, number=int(w.number), lastinfo=int(w.lastinfo)) for k, w in enumerate(data.warning) if w.number]
    finite = all(np.isfinite(a).all() for a in (qpos, qvel, sensors))
    summary = dict(duration_s=float(data.time), steps=steps, timestep_s=float(model.opt.timestep),
                   finite=bool(finite), warnings=warnings, weld_jacobian_initial=j0,
                   weld_jacobian_final=jacfinal,
                   max_position_error_m=max(r['position_error_m'] for r in records),
                   max_orientation_error_deg=max(r['orientation_error_deg'] for r in records),
                   max_efc_pos=max(r['efc_pos_max'] for r in records),
                   max_force_n=max(r['constraint_force_n'] for r in records),
                   max_torque_nm=max(r['constraint_torque_nm'] for r in records),
                   max_qvel=float(np.max(np.abs(qvel))),
                   support_description='constant ideal generalized external support = initial qfrc_bias - qfrc_passive; ctrl=0',
                   gravity_enabled=model.opt.gravity.copy(), payload_compensation_count=1,
                   pulse_description='world +X 0.1 N at object COM for first 10 ms; impulse=0.001 N s',
                   controller_executed=False, max_solver_iterations=max(solver),
                   initial_contact_count=contacts[0], final_contact_count=contacts[-1])
    raw = dict(qpos=np.array(qpos), qvel=np.array(qvel), sensordata=np.array(sensors),
               contact_counts=np.array(contacts), support_qfrc=support,
               time=np.arange(steps+1)*model.opt.timestep,
               physical_weld_wrenches=np.array([[r['physical_wrench'] for r in s] for s in snapshots]),
               equality_multipliers=np.array([[r['equality_multiplier'] for r in s] for s in snapshots]))
    return summary, records, raw, data


def offline_observer_audit(model, raw):
    """Compare existing single-arm observer kernels with offline weld truth.

    This is a read-only portability probe, never a control feedback path.
    Exact distal dynamics are used to isolate frame/sign calibration from
    the pre-existing nominal gripper approximation.
    """
    from developsuit.utils.eef_contact_wrench_observer import (
        distal_subtree_dynamics_wrench_at_eef_world,
        estimate_eef_contact_wrench_world,
        site_weld_torque_multiplier_to_physical_map_world,
    )
    records = []
    for k in [0, 1, 5, 10, 20, 100, 200]:
        data = mujoco.MjData(model)
        data.qpos[:] = raw['qpos'][k]
        data.qvel[:] = raw['qvel'][k]
        data.qfrc_applied[:] = raw['support_qfrc']
        data.time = float(raw['time'][k])
        for i in range(3):
            data.eq_active[model.equality(names(i)['weld']).id] = 1
        mujoco.mj_forward(model, data)
        obj = model.body('transport_object').id
        if 0 < k <= 10:
            mujoco.mj_applyFT(model, data, np.array([.1, 0, 0]), np.zeros(3),
                              data.xipos[obj], obj, data.qfrc_applied)
            mujoco.mj_forward(model, data)
        truth, _ = weld_snapshot(model, data)
        for i in range(3):
            ns = names(i)
            e, s, g = [model.site(ns[n]).id for n in ['eef','wrist','grasp']]
            sensor = []
            for key in ['force','torque']:
                se = model.sensor(ns[key]).id
                adr = int(model.sensor_adr[se])
                sensor.extend(data.sensordata[adr:adr+3])
            distal = distal_subtree_dynamics_wrench_at_eef_world(
                model, data, descendants(model, model.body(ns['distal']).id), data.site_xpos[e])
            observed = estimate_eef_contact_wrench_world(
                raw_sensor_wrench=sensor,
                sensor_rotation_world=data.site_xmat[s].reshape(3,3),
                sensor_position_world=data.site_xpos[s], eef_position_world=data.site_xpos[e],
                distal_dynamics_wrench_at_eef_world=distal,
                contact_torque_map_world=site_weld_torque_multiplier_to_physical_map_world(
                    data.site_xmat[s].reshape(3,3), data.site_xmat[g].reshape(3,3), 1.))
            physical = truth[i]['physical_wrench']
            records.append(dict(robot=i+1, time_s=data.time, existing_kernel_estimate=observed,
                                physical_weld_reference=physical, raw_sensor=np.array(sensor),
                                force_error_n=float(np.linalg.norm(observed[:3]-physical[:3])),
                                moment_error_nm=float(np.linalg.norm(observed[3:]-physical[3:])),
                                moment_error_if_sign_flipped_nm=float(np.linalg.norm(observed[3:]+physical[3:]))))
    force_errors = [max(r['force_error_n'] for r in records if r['robot']==i+1) for i in range(3)]
    moment_errors = [max(r['moment_error_nm'] for r in records if r['robot']==i+1) for i in range(3)]
    flipped_errors = [max(r['moment_error_if_sign_flipped_nm'] for r in records if r['robot']==i+1) for i in range(3)]
    reversed_arms = [i+1 for i in range(3) if moment_errors[i]>1e-9 and flipped_errors[i]<1e-9]
    finding = (f'Current pose reverses moments on arms {reversed_arms}; force axes/sign/reference agree. '
               'Root cause unverified; no formal source was edited.' if reversed_arms else
               'Current-pose force/moment calibration agrees at tested snapshots; this does not resolve the previous-pose portability defect or qualify the nominal multi-arm Observer.')
    return dict(records=records, force_max_errors_n=force_errors, moment_max_errors_nm=moment_errors,
                flipped_moment_max_errors_nm=flipped_errors,
                reversed_moment_arms=reversed_arms,
                existing_weld_torque_calibration_reusable=bool(max(moment_errors)<1e-9),
                classification='CONTROLLER-ADAPTATION-NEEDED',
                finding=finding,
                full_nominal_observer_qualified=False, feedback_used=False,
                probe='offline replayed mj_forward only; exact distal compensation isolates the existing weld torque calibration')
