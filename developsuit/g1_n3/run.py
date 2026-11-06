"""Run G1-N3 static qualification, gated 200-ms bench physics, and reports.

Run from the repository root: python -m developsuit.g1_n3.run
"""
from __future__ import annotations

import argparse
import importlib.metadata
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import sys
import tempfile
import xml.etree.ElementTree as ET

os.environ.setdefault('MUJOCO_GL', 'egl')
import mujoco
import numpy as np
from scipy.optimize import brentq

from . import scene
from .scene import (ROOT, OUTPUT, PREVIOUS_OUTPUT, BASELINE, PHI, names, generate, initialize,
                    set_gripper, solve_ik, pose_error, jacobian, ARM_LIMITS)
from .grasp_math import qualify, grasp_matrix
from .audit import model_audit, collision_audit, short_physics, offline_observer_audit


def safe(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def dump(name, value):
    (OUTPUT/name).write_text(json.dumps(value, default=safe, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')


def write_csv(name, rows):
    if not rows:
        (OUTPUT/name).write_text('status\nNOT_RUN\n')
        return
    keys = [k for k, v in rows[0].items() if np.isscalar(v) or v is None]
    with (OUTPUT/name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)


def verify_protected():
    p = OUTPUT/'PROTECTED_FILES_HASHES.json'
    if not p.exists():
        raise RuntimeError('Original pre-run protected-file hash record is required')
    h = json.loads(p.read_text())
    differences = []
    for rel, before in h['before'].items():
        fp = ROOT/rel
        after = hashlib.sha256(fp.read_bytes()).hexdigest() if fp.is_file() else None
        if after != before:
            differences.append(dict(file=rel, before=before, after=after))
    exception_file = OUTPUT/'PROTECTION_SCOPE_EXCEPTIONS.json'
    exceptions = json.loads(exception_file.read_text())['excluded_files'] if exception_file.exists() else []
    excluded = {r['file'] for r in exceptions}
    protected_differences = [r for r in differences if r['file'] not in excluded]
    h.update(checked_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
             files_checked=len(h['before']), active_protected_file_count=len(h['before'])-len(excluded),
             differences=differences, protected_differences=protected_differences,
             unrelated_concurrent_differences=[r for r in differences if r['file'] in excluded],
             all_snapshot_files_unchanged=not differences,
             scope_exceptions=exceptions, unchanged=not protected_differences)
    dump(p.name, h)
    return h


def controller_audit(observer=None):
    paths = ['developsuit/controllers/rbf_v3.py', 'developsuit/runtime/local_fullband_plant.py',
             'developsuit/runtime/local_fullband_runtime.py', 'developsuit/controllers/common_centered_eef_admittance_v1.py',
             'developsuit/controllers/local_admittance_r1_reference.py', 'developsuit/communication/comm100_interface.py',
             'developsuit/controllers/local_fullband_admittance_fast.py', 'demo/demo_local_fullband_admittance_full_demo.py']
    regex = re.compile(r'range\(2\)|reshape\([^)]*(?:2, ?6|12|2, ?7)|\(2, ?[367]|SQRT2|1 - self.arm|1 - arm|1-arm|in \(0, 1\)|\[None, None\]|arms.*!= 2|ARM[12]_|two |pair|peer', re.I)
    evidence = []
    for p in paths:
        for line, text in enumerate((ROOT/p).read_text().splitlines(), 1):
            if regex.search(text):
                evidence.append(dict(file=p, line=line, text=text.strip()))
    categories = [
        dict(component='模型与索引', classification='MODEL-ADAPTATION-NEEDED',
             finding='正式双臂加载器固定两套名称、20维执行量；独立N3场景和映射已新增，正式加载器保持原样。'),
        dict(component='单臂动力学、wrench旋转/搬运与distal求和内核', classification='MODEL-READY',
             finding='MovingBasePinocchioArm接受显式body/joint/gripper实例；旋转/参考点搬运与distal惯性求和可逐实例调用。weld转矩校准另列，不能据此认证整个Observer。'),
        dict(component='Primary及载荷估计', classification='CONTROLLER-ADAPTATION-NEEDED',
             finding='G_est=(6,12)、grasp=(2,7)、对象候选均值、SQRT2公共/差动坐标、两臂静载分配和执行扭矩均写死。原Primary为pinv静载分配，未找到任务所列冻结Q分配实现。'),
        dict(component='Observer工厂与执行接口', classification='CONTROLLER-ADAPTATION-NEEDED',
             finding='NominalWrenchEstimator固定两个F/T、两个EEF、两个weld和两棵distal；缓存为双臂模型维数，需N3实例注册及符号校验。'),
        dict(component='Observer的site-weld转矩校准', classification='CONTROLLER-ADAPTATION-NEEDED',
             finding='上一版N3姿态实测第1臂转矩反号；本版按新构型重新离线检查，详见OFFLINE_OBSERVER_PORTABILITY_AUDIT.json。原校准的跨姿态可移植性仍需后续验证，正式源码未改。'),
        dict(component='本地HF导纳数值核', classification='MODEL-READY',
             finding='单实例六维状态可独立实例化；不能据此认定完整残差、上游参考和执行管线已支持N3。M/D/K与C2算法保持不变。'),
        dict(component='导纳运行、参考组合与RBF配置', classification='CONTROLLER-ADAPTATION-NEEDED',
             finding='运行态两实例、两套冻结RBF配置、固定两臂参考/记录，以及部分common/internal基变换只适配2x6。'),
        dict(component='R1同步接管', classification='CONTROLLER-ADAPTATION-NEEDED',
             finding='receive(own,peer,tick)、peer.sender==1-self.arm、双方ready/epoch及单peer恢复代数；需三方一致性协议，不能直接复制。'),
        dict(component='COMM100', classification='CONTROLLER-ADAPTATION-NEEDED',
             finding='MinimalEEFPacket sender限0/1；每个EEF包13个float64=104B payload、136B wire，维持单机器人字段不必扩展到18维；需第三sender、每邻居缓存、拓扑和三方时间一致性。QualificationPacketV2为24B固定二进制结构，需重新资格审查。'),
        dict(component='日志与绘图', classification='MODEL-ADAPTATION-NEEDED',
             finding='2x6扭矩、12D内力和两幅臂图需改为N维容器；后续按臂报告Force/Moment RMS和扭矩/torque-rate RMS，再给每臂归一化。'),
        dict(component='三机器人闭环性能、故障接管与摩擦安全预载', classification='UNVERIFIED',
             finding='本轮未运行Primary、Observer反馈、导纳/R1闭环，未认证最低安全预载。')]
    return dict(categories=categories, source_evidence=evidence,
                formal_controller_files_modified=False, scope='read-only audit')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--static-only', action='store_true', help='skip physical integration explicitly')
    args = parser.parse_args()
    t = json.loads((OUTPUT/'PREREGISTERED_THRESHOLDS.json').read_text())
    tests = []
    def check(name, condition, evidence, gate):
        tests.append(dict(name=name, pass_=bool(condition), evidence=evidence, gate=gate))
    hashes = verify_protected()
    if not hashes['unchanged']:
        raise RuntimeError('Protected-file mismatch before run')
    scene_path = OUTPUT/'scene_n3_triangle.xml'
    # Preserve the failed geometry candidate as evidence; do not integrate it.
    survey = []
    with tempfile.TemporaryDirectory(prefix='g1_n3_static_') as temp:
        for radius in [.85, .95, 1., 1.05, 1.1]:
            candidate = Path(temp)/'candidate.xml'
            candidate_config = generate(candidate, radius=radius)
            candidate_model = mujoco.MjModel.from_xml_path(str(candidate))
            candidate_data = initialize(candidate_model, candidate_config)
            arms = [solve_ik(candidate_model, candidate_data, i)[0] for i in range(3)]
            survey.append(dict(base_radius_m=radius,
                               max_position_error_m=max(float(np.linalg.norm(a['error'][:3])) for a in arms),
                               max_orientation_error_deg=max(float(np.rad2deg(np.linalg.norm(a['error'][3:]))) for a in arms),
                               joint_margin_rad=min(float(np.min(np.minimum(a['q']-ARM_LIMITS[:,0],ARM_LIMITS[:,1]-a['q']))) for a in arms),
                               minimum_scaled_jacobian_singular=min(float(a['singular'][-1]) for a in arms),
                               all_elbows_up=all(a['elbow_up'] for a in arms),
                               arm_qpos=[a['q'] for a in arms], integration_steps=0))
    dump('STATIC_BASE_RADIUS_SURVEY.json', survey)
    config = generate(scene_path)
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = initialize(model, config)
    ik, all_ik = [], []
    for i in range(3):
        best, candidates = solve_ik(model, data, i)
        all_ik.append(dict(robot=i+1, candidates=candidates))
        q = best['q']
        error = best['error']
        margin = float(np.min(np.minimum(q-ARM_LIMITS[:, 0], ARM_LIMITS[:, 1]-q)))
        ik.append(dict(robot=i+1, position_error_m=float(np.linalg.norm(error[:3])),
                       orientation_error_deg=float(np.rad2deg(np.linalg.norm(error[3:]))),
                       joint_margin_rad=margin, jacobian_scaled_sigma_min=float(best['singular'][-1]),
                       joint_limits_pass=bool(np.all(q >= ARM_LIMITS[:, 0]) and np.all(q <= ARM_LIMITS[:, 1])),
                       jacobian_finite=bool(np.isfinite(best['singular']).all()),
                       elbow_up=best['elbow_up'], elbow_rise_m=best['elbow_rise_m'],
                       q_rad=q, jacobian_scaled_singular_values=best['singular']))
    # Solve the actual convex collision surface for first physical fingertip contact.
    def pad_gap(q):
        for i in range(3):
            set_gripper(model, data, i, q)
        mujoco.mj_forward(model, data)
        return mujoco.mj_geomDistance(model, data, model.geom('transport_object_geom').id,
                                      model.geom('Left_Support_Link_gripper_left_cnt').id, .1, None)
    grip = brentq(pad_gap, -.55, -.5, xtol=1e-14)
    pad_gap(grip)
    tree = ET.parse(scene_path)
    keyframe = ET.SubElement(tree.getroot(), 'keyframe')
    ET.SubElement(keyframe, 'key', name='qualified_grasp', qpos=scene.fmt(data.qpos),
                  qvel=scene.fmt(np.zeros(model.nv)), ctrl=scene.fmt(np.zeros(model.nu)))
    ET.indent(tree, space='  ')
    tree.write(scene_path, encoding='utf-8', xml_declaration=True)
    config.update(gripper_q_rad=grip, gripper_source='root of existing pad-vs-payload convex surface gap; first touch without preload',
                  robot_names=[names(i) for i in range(3)], thresholds=t,
                  base_radius_choice='matches original two-arm base-to-payload horizontal radius 1.00m; user-requested elbow-up branch, then seed proximity, then Jacobian tie-break',
                  initialization='offline full SE(3) IK; zero velocity; linkage constraints satisfied; no 8.5s pregrasp controller executed',
                  physical_support='constant initial generalized equilibrium fixture; not a transport controller',
                  physical_pulse=dict(force_world_n=[.1, 0, 0], duration_s=.01, application='payload COM'))
    dump('TRIANGLE_SCENE_CONFIG.json', config)
    from .comparison import compare
    comparison = compare(model, data)
    dump('DISTANCE_AND_POSTURE_COMPARISON.json', comparison)
    topology = model_audit(model, data, scene_path)
    dump('MODEL_BODY_SENSOR_ACTUATOR_MAP.json', topology)
    collision = collision_audit(model, data, scene_path, t['penetration_m'])
    dump('COLLISION_RESULTS.json', collision)
    dump('IK_DETAILS.json', dict(arms=ik, all_analytical_seed_candidates=all_ik,
                                 kinematic_limit_source='existing rm65_params and baseline XML commented limits',
                                 compiled_baseline_arm_limits_enabled=False))
    write_csv('IK_RESIDUALS.csv', ik)
    points = np.array([data.site_xpos[model.site(names(i)['grasp']).id] for i in range(3)])
    obj = model.body('transport_object').id
    reference = data.xpos[obj].copy()
    com = data.xipos[obj].copy()
    objrotation = data.xmat[obj].reshape(3, 3)
    local = (points-reference)@objrotation
    edges = [float(np.linalg.norm(points[i]-points[j])) for i, j in [(0, 1), (1, 2), (2, 0)]]
    angles = []
    for i in range(3):
        u, v = points[(i+1)%3]-points[i], points[(i+2)%3]-points[i]
        angles.append(float(np.rad2deg(np.arccos(np.clip(u@v/(np.linalg.norm(u)*np.linalg.norm(v)), -1, 1)))))
    baseposes, transforms = [], []
    pad_distances = []
    for i, phi in enumerate(PHI):
        ns = names(i)
        base = model.body(ns['base']).id
        armj = [model.joint(n).id for n in ns['joints']]
        e, g = model.site(ns['eef']).id, model.site(ns['grasp']).id
        baseposes.append(dict(robot=i+1, position_world=data.xpos[base].copy(), yaw_rad=float(phi+np.pi),
                              yaw_wrapped_deg=float((np.rad2deg(phi+np.pi)+180)%360-180),
                              arm_qpos_rad=data.qpos[model.jnt_qposadr[armj]].copy(),
                              base_qpos=data.qpos[[model.joint(n).qposadr[0] for n in ns['base_joints']]].copy()))
        transforms.append(dict(robot=i+1, point_object=local[i].copy(), point_world=points[i].copy(),
                               radius_from_reference_world=points[i]-reference, lever_from_com_world=points[i]-com,
                               outward_normal_world=[np.cos(phi), np.sin(phi), 0.],
                               approach_direction_world=[-np.cos(phi), -np.sin(phi), 0.],
                               rotation_world_grasp=data.site_xmat[g].reshape(3, 3).copy(),
                               rotation_object_grasp=objrotation.T@data.site_xmat[g].reshape(3, 3),
                               eef_position_world=data.site_xpos[e].copy(),
                               eef_rotation_world=data.site_xmat[e].reshape(3, 3).copy(),
                               wrist_position_world=data.site_xpos[model.site(ns['wrist']).id].copy()))
        for hand in ['Left', 'Right']:
            geom = model.geom(f'{hand}_Support_Link_gripper_left_cnt{scene.suffix(i)}').id
            gap = float(mujoco.mj_geomDistance(model, data, model.geom('transport_object_geom').id, geom, .1, None))
            pad_distances.append(dict(robot=i+1, finger=hand, gap_m=gap))
    geometry = dict(points_object=local, points_world=points, edges_m=edges, angles_deg=angles,
                    reference_world=reference, com_world=com, com_object=model.body_ipos[obj].copy(),
                    surface_radial_residual_m=np.abs(np.linalg.norm(local[:, :2], axis=1)-.25),
                    allowed_surface='original cylindrical lateral rim r=.25m,z=0; opposing pads meet top/bottom faces at rim',
                    fingertip_gaps=pad_distances, base_positions=baseposes,
                    original_grasp_radii_m=[.22, .22], original_grasp_points_inside_cylinder=True,
                    fixtures_added=False, payload_geometry_modified=False)
    dump('TRIANGLE_GEOMETRY_DATA.json', geometry)
    dump('INITIAL_ROBOT_POSES.json', baseposes)
    dump('GRASP_SITE_TRANSFORMS.json', transforms)
    np.savez_compressed(OUTPUT/'INITIAL_STATE.npz', qpos=data.qpos.copy(), qvel=data.qvel.copy(),
                         eq_active=data.eq_active.copy(), points=points)
    inertia_rot = data.ximat[obj].reshape(3, 3)
    inertia_world = inertia_rot@np.diag(model.body_inertia[obj])@inertia_rot.T
    mat, projection, preload, mathraw = qualify(points, reference, com, PHI, model.body_mass[obj], inertia_world, t)
    g_com = grasp_matrix(points, com)
    mat['COM_reference_kernel_invariance_error'] = float(np.linalg.norm(
        (np.eye(18)-g_com.T@np.linalg.solve(g_com@g_com.T, g_com))-mathraw['P']))
    dump('GRASP_MATRIX_TESTS.json', mat)
    dump('INTERNAL_PROJECTION_TESTS.json', projection)
    dump('PRELOAD_NULLSPACE_TESTS.json', preload)
    np.savez_compressed(OUTPUT/'GRASP_MATH_RAW.npz', **mathraw, G_about_com=g_com)
    # Additional static reachability probes: 30mm radial preapproach and +100mm lift.
    reachprobes = []
    initialq = data.qpos.copy()
    for label, height, offset in [('preapproach_30mm', 0., .03), ('lift_50mm', .05, 0.), ('lift_100mm', .1, 0.)]:
        probe = mujoco.MjData(model); probe.qpos[:] = initialq; probe.eq_active[:] = data.eq_active
        object_adr = model.joint('transport_object_freejoint').qposadr[0]
        probe.qpos[object_adr+2] += height
        saved = model.site_pos.copy()
        if offset:
            for i, phi in enumerate(PHI):
                model.site_pos[model.site(names(i)['grasp']).id] += offset*np.array([np.cos(phi), np.sin(phi), 0.])
        mujoco.mj_forward(model, probe)
        arms = [solve_ik(model, probe, i)[0] for i in range(3)]
        col = collision_audit(model, probe, scene_path, t['penetration_m'])
        reachprobes.append(dict(probe=label, target_is_grasp_surface=not bool(offset),
                                max_position_error_m=max(float(np.linalg.norm(a['error'][:3])) for a in arms),
                                max_orientation_error_deg=max(float(np.rad2deg(np.linalg.norm(a['error'][3:]))) for a in arms),
                                minimum_scaled_sigma=min(float(a['singular'][-1]) for a in arms),
                                all_elbows_up=all(a['elbow_up'] for a in arms),
                                minimum_elbow_rise_m=min(a['elbow_rise_m'] for a in arms),
                                joint_margin_rad=min(float(np.min(np.minimum(a['q']-ARM_LIMITS[:, 0], ARM_LIMITS[:, 1]-a['q']))) for a in arms),
                                no_illegal_penetration=col['pass_no_illegal_penetration']))
        model.site_pos[:] = saved
    mujoco.mj_forward(model, data)
    dump('STATIC_REACHABILITY_PROBES.json', reachprobes)
    # Gates are evaluated before any integration; frozen thresholds are never relaxed.
    check('triangle_surface_edges_angles', max(edges)-min(edges)<t['geometry_edge_abs_m'] and max(abs(a-60) for a in angles)<t['geometry_angle_abs_deg'] and
          np.max(geometry['surface_radial_residual_m'])<t['surface_abs_m'], geometry, 'G1')
    check('full_SE3_IK', all(r['position_error_m']<t['ik_position_m'] and r['orientation_error_deg']<t['ik_orientation_deg'] for r in ik), ik, 'G2')
    check('joint_limits_and_jacobian', all(r['joint_limits_pass'] and r['joint_margin_rad']>t['joint_margin_rad'] and r['jacobian_scaled_sigma_min']>t['jacobian_scaled_min_singular'] for r in ik), ik, 'G2')
    check('baseline_distance_and_elbow_up_posture', abs(comparison['adjusted_base_distance_increase_m'])<t['geometry_edge_abs_m'] and
          all(r['elbow_rise_m']>t['elbow_up_min_rise_m'] for r in ik), comparison, 'G2')
    check('preapproach_and_lift_static', all(p['max_position_error_m']<t['ik_position_m'] and p['max_orientation_error_deg']<t['ik_orientation_deg'] and p['no_illegal_penetration'] and p['joint_margin_rad']>t['joint_margin_rad'] and p['all_elbows_up'] for p in reachprobes), reachprobes, 'G2')
    robots = topology['robots']
    unique = all(not(set(a[k]) & set(b[k])) for a, b in __import__('itertools').combinations(robots, 2) for k in ['joint_ids','qpos_addresses','dof_addresses','actuator_ids','sensor_ids','distal_subtree_ids'])
    check('three_independent_robots_indices', unique and all(r['root_parent_id']==0 and len(r['dof_addresses'])==21 and len(r['actuator_ids'])==10 for r in robots), topology['n3'], 'G3')
    check('third_sensor_and_tool_mapping', all(len(r['sensor_ids'])==7 and all(s['body_id'] in r['body_ids'] for s in r['sensors']) for r in robots) and
          topology['third_sensor_force_probe_response'][2]>1e-6 and max(topology['third_sensor_force_probe_response'][:2])<1e-10, topology['third_sensor_force_probe_response'], 'G3')
    check('mass_inertia_nominal_dynamics', all(r['max_difference']==0 for r in topology['baseline_parameter_comparisons']) and
          max(r['max_abs'] for r in topology['unconstrained_cross_inertia'])<1e-12 and topology['payload']['inertia_difference']==0 and
          topology['nominal_mass_cross_instance_error']<1e-10 and topology['nominal_gravity_cross_instance_error']<1e-10,
          dict(mass=topology['n3']['total_mass_kg'], comparisons=topology['baseline_parameter_comparisons']), 'G3')
    check('grasp_matrix_6x18', mat['shape']==[6,18] and mat['rank']==6 and mat['finite'] and mat['direct_wrench_sum_error']<t['algebra_abs'] and mat['sensor_rotation_reference_shift_error']<t['algebra_abs'], mat, 'G4')
    check('kernel_dimension_12', projection['kernel_dimension']==12 and projection['nullspace_residual']<t['algebra_abs'], projection, 'G4')
    check('Euclidean_internal_projection', max(projection[k] for k in ['idempotence','symmetry','GP','random_internal_residual','orthogonal_parts'])<t['algebra_abs'], projection, 'G4')
    check('object_wrench_allocation_reconstruction', mat['allocation_shape']==[18,6] and mat['allocation_reconstruction_max_relative']<t['allocation_reconstruction_relative'], mat, 'G4')
    check('radial_preload_full_wrench_zero', preload['zero_wrench_norm']<t['algebra_abs'] and np.linalg.norm(preload['object_wrench_about_com'])<t['algebra_abs'], preload, 'G4')
    check('collisions_and_real_finger_contact', collision['pass_no_illegal_penetration'] and max(abs(g['gap_m']) for g in pad_distances)<t['surface_abs_m'], collision['minimum_distances_m'], 'G6')
    # Validate the three site-based welds and unchanged solver materials.
    original = mujoco.MjModel.from_xml_path(str(BASELINE)); eq0 = original.equality(names(0)['weld']).id
    welds = []
    for i in range(3):
        eq = model.equality(names(i)['weld']).id
        welds.append(dict(robot=i+1, id=eq, objtype=int(model.eq_objtype[eq]),
                          site1=int(model.eq_obj1id[eq]), expected_site1=model.site(names(i)['eef']).id,
                          site2=int(model.eq_obj2id[eq]), expected_site2=model.site(names(i)['grasp']).id,
                          solref=model.eq_solref[eq].copy(), solimp=model.eq_solimp[eq].copy(),
                          params_equal=bool(np.array_equal(model.eq_solref[eq], original.eq_solref[eq0]) and
                                            np.array_equal(model.eq_solimp[eq], original.eq_solimp[eq0]) and
                                            np.array_equal(model.eq_data[eq], original.eq_data[eq0]))))
    dump('WELD_CONFIGURATION.json', welds)
    check('three_weld_configuration_and_prealignment', all(w['site1']==w['expected_site1'] and w['site2']==w['expected_site2'] and w['params_equal'] for w in welds) and
          all(np.linalg.norm((jacobian(model,data,model.site(names(i)['eef']).id)-jacobian(model,data,model.site(names(i)['grasp']).id))@data.qvel)<t['initial_relative_speed'] for i in range(3)), welds, 'G5')
    prereq = all(r['pass_'] for r in tests)
    physical, raw, finaldata, records, observer = None, None, data, [], None
    if prereq and not args.static_only:
        print('Static gates passed. Starting frozen 0.200 s supported MuJoCo qualification.', flush=True)
        physical, records, raw, finaldata = short_physics(model, data, t)
        # Final collision audit includes the meshes disabled in the baseline.
        finalcol = collision_audit(model, finaldata, scene_path, t['penetration_m'])
        dump('COLLISION_FINAL.json', finalcol)
        dump('SHORT_PHYSICS_SUMMARY.json', physical)
        np.savez_compressed(OUTPUT/'SHORT_PHYSICS_RAW.npz', **raw,
                             initial_constraint_jacobian=physical['weld_jacobian_initial']['jacobian'],
                             final_constraint_jacobian=physical['weld_jacobian_final']['jacobian'])
        observer = offline_observer_audit(model, raw)
        dump('OFFLINE_OBSERVER_PORTABILITY_AUDIT.json', observer)
        check('weld_18_rows_and_actual_jacobian_rank', physical['weld_jacobian_initial']['rows']==18 and physical['weld_jacobian_initial']['rank']==18 and physical['weld_jacobian_final']['rank']==18 and all(r['rows']==6 and r['active'] for r in records),
              {k:physical['weld_jacobian_initial'][k] for k in ['rows','rank','raw_mixed_unit_condition']}, 'G5')
        check('weld_pose_residual_and_reaction', physical['max_position_error_m']<t['weld_position_m'] and physical['max_orientation_error_deg']<t['weld_orientation_deg'] and
              physical['max_efc_pos']<t['weld_efc_position'] and physical['max_force_n']<t['max_constraint_force_n'] and physical['max_torque_nm']<t['max_constraint_torque_nm'],
              {k:v for k,v in physical.items() if np.isscalar(v)}, 'G5')
        check('short_physical_finiteness_and_solver', physical['finite'] and not physical['warnings'] and abs(physical['duration_s']-t['short_window_s'])<1e-12, physical['warnings'], 'G5')
        check('post_pulse_collision', finalcol['pass_no_illegal_penetration'], finalcol['minimum_distances_m'], 'G6')
    else:
        check('physical_integration_not_permitted_or_skipped', False, 'Static gate failure or --static-only; no physical integration executed', 'G5')
    write_csv('WELD_CONSTRAINT_METRICS.csv', records)
    hashes = verify_protected()
    check('original_n2_regression_and_protection', hashes['unchanged'] and topology['n2_regression']['loads'] and topology['n2_regression']['arm1_and_arm2_baseline_equal'],
          dict(files_checked=hashes['files_checked'], differences=hashes['differences'], n2=topology['n2']), 'G7')
    adaptation = controller_audit(observer); dump('CONTROLLER_ADAPTATION_EVIDENCE.json', adaptation)
    gates = {g:all(r['pass_'] for r in tests if r['gate']==g) and any(r['gate']==g for r in tests) for g in ['G1','G2','G3','G4','G5','G6','G7']}
    failure = {'G1':'G1-GEOMETRY-FAIL','G2':'G1-IK-FAIL','G3':'G1-MODEL-INCOMPLETE','G4':'G1-GRASP-MAP-FAIL','G5':'G1-WELD-FAIL','G6':'G1-COLLISION-FAIL','G7':'G1-INCONCLUSIVE'}
    status = 'G1-N3-MODEL-QUALIFIED' if all(gates.values()) else next(failure[g] for g in gates if not gates[g])
    results = dict(status=status, gates=gates, tests=tests, thresholds=t)
    dump('QUALIFICATION_TESTS.json', results)
    manifest = dict(experiment='G1-N3', status=status, gates=gates,
                    date_time=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
                    python=sys.version, python_executable=sys.executable, environment='mujoco_warp_rl',
                    mujoco_version=mujoco.__version__, numpy_version=np.__version__, platform=platform.platform(),
                    scipy_version=importlib.metadata.version('scipy'),
                    pinocchio_version=__import__('pinocchio').__version__,
                    source_baseline=str(BASELINE.relative_to(ROOT)),
                    baseline_sha256=hashlib.sha256(BASELINE.read_bytes()).hexdigest(),
                    scene_sha256=hashlib.sha256(scene_path.read_bytes()).hexdigest(),
                    thresholds_sha256=hashlib.sha256((OUTPUT/'PREREGISTERED_THRESHOLDS.json').read_bytes()).hexdigest(),
                    xml_default_timestep_s=.002, effective_official_timestep_s=.001,
                    steps_integrated=0 if physical is None else physical['steps'],
                    physical_controller=False, full_36s_task_executed=False,
                    revision='v2_elbow_up', previous_results=str(PREVIOUS_OUTPUT.relative_to(ROOT)),
                    source_files_modified=[str(p.relative_to(ROOT)) for p in Path(__file__).parent.glob('*.py')
                                           if not (OUTPUT/'source_before_adjustment'/p.name).exists() or
                                           p.read_bytes()!=(OUTPUT/'source_before_adjustment'/p.name).read_bytes()],
                    formal_controller_files_modified=False, added_source_directory='developsuit/g1_n3',
                    source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')},
                    protected_files_unchanged=hashes['unchanged'], protected_file_count=hashes['active_protected_file_count'],
                    snapshot_files_checked=hashes['files_checked'],
                    unrelated_concurrent_differences=hashes['unrelated_concurrent_differences'])
    dump('EXPERIMENT_MANIFEST.json', manifest)
    from .reports import write_reports, make_figures
    bundle = dict(config=config, topology=topology, geometry=geometry, transforms=transforms,
                  ik=ik, math=mat, projection=projection, preload=preload, collision=collision,
                  physical=physical, adaptation=adaptation, results=results, manifest=manifest,
                  reachprobes=reachprobes, records=records, observer=observer, comparison=comparison)
    make_figures(model, data, bundle, raw)
    write_reports(bundle)
    if physical is not None:
        import io
        import unittest
        stream = io.StringIO()
        suite = unittest.defaultTestLoader.loadTestsFromName('developsuit.g1_n3.test_qualification')
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
        (OUTPUT/'UNITTEST_RESULTS.txt').write_text(stream.getvalue(), encoding='utf-8')
        unit_summary = dict(tests_run=result.testsRun, passed=result.wasSuccessful(),
                            failures=len(result.failures), errors=len(result.errors))
        dump('UNITTEST_SUMMARY.json', unit_summary)
        manifest['independent_unittest'] = unit_summary
        if not result.wasSuccessful():
            status = results['status'] = manifest['status'] = 'G1-INCONCLUSIVE'
            gates['G7'] = False
            dump('QUALIFICATION_TESTS.json', results)
            write_reports(bundle)
        dump('EXPERIMENT_MANIFEST.json', manifest)
    artifacts = {str(p.relative_to(OUTPUT)):dict(bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                 for p in OUTPUT.rglob('*') if p.is_file() and p.name!='ARTIFACT_INDEX.json'}
    dump('ARTIFACT_INDEX.json', artifacts)
    print(json.dumps(dict(status=status, gates=gates, tests=len(tests), passed=sum(r['pass_'] for r in tests)), ensure_ascii=False))
    if status != 'G1-N3-MODEL-QUALIFIED':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
