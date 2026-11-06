"""Independent invariants and regression checks against the generated model.

These checks consume the recorded experiment, recompile the actual XML, use
MuJoCo virtual work, and include negative cases. They never run a controller.
"""
import hashlib
import itertools
import json
import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .scene import OUTPUT, PREVIOUS_OUTPUT, ROOT, BASELINE, ARM_LIMITS, names, solve_ik, jacobian, pose_error, elbow_geometry
from .grasp_math import grasp_matrix, internal_projection, allocate, sensor_to_contact
from .audit import dense_constraint_jacobian
from developsuit.utils.mujoco_compat import full_mass_matrix
from developsuit.utils.eef_contact_wrench_observer import transport_wrench_world, rotate_wrench_to_world


class QualificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = mujoco.MjModel.from_xml_path(str(OUTPUT/'scene_n3_triangle.xml'))
        cls.data = mujoco.MjData(cls.model)
        mujoco.mj_resetDataKeyframe(cls.model, cls.data, cls.model.key('qualified_grasp').id)
        mujoco.mj_forward(cls.model, cls.data)
        cls.math = np.load(OUTPUT/'GRASP_MATH_RAW.npz')
        cls.state = np.load(OUTPUT/'INITIAL_STATE.npz')
        cls.raw = np.load(OUTPUT/'SHORT_PHYSICS_RAW.npz')
        cls.top = json.loads((OUTPUT/'MODEL_BODY_SENSOR_ACTUATOR_MAP.json').read_text())
        cls.threshold = json.loads((OUTPUT/'PREREGISTERED_THRESHOLDS.json').read_text())

    def test_01_real_surface_equilateral_geometry(self):
        m, d = self.model, self.data
        body = m.body('transport_object').id
        points = np.array([d.site_xpos[m.site(names(i)['grasp']).id] for i in range(3)])
        local = (points-d.xpos[body])@d.xmat[body].reshape(3,3)
        np.testing.assert_allclose(np.linalg.norm(local[:,:2],axis=1),m.geom('transport_object_geom').size[0],atol=1e-12)
        np.testing.assert_allclose(local[:,2],0,atol=1e-12)
        distances = [np.linalg.norm(a-b) for a,b in itertools.combinations(points,2)]
        self.assertLess(np.ptp(distances),self.threshold['geometry_edge_abs_m'])
        np.testing.assert_allclose(distances,np.sqrt(3)*.25,atol=1e-12)
        # The old internal radius would fail this actual surface test.
        self.assertGreater(abs(.22-m.geom('transport_object_geom').size[0]),.01)

    def test_02_independent_21dof_indices_and_actuators(self):
        robots=self.top['robots']
        for a,b in itertools.combinations(robots,2):
            for field in ['body_ids','joint_ids','qpos_addresses','dof_addresses','actuator_ids','sensor_ids']:
                self.assertFalse(set(a[field]) & set(b[field]),field)
        for r in robots:
            self.assertEqual(r['root_parent_id'],0)
            self.assertEqual(len(r['dof_addresses']),21)
            self.assertEqual(len(r['actuator_ids']),10)
            for a in r['actuator_ids']:
                self.assertIn(int(self.model.actuator_trnid[a,0]),r['joint_ids'])
        self.assertEqual(self.model.nv,3*21+6)

    def test_03_sensor_types_distal_tool_and_probe(self):
        m=self.model
        for i in range(3):
            ns=names(i)
            for key,typ in [('force',mujoco.mjtSensor.mjSENS_FORCE),('torque',mujoco.mjtSensor.mjSENS_TORQUE)]:
                s=m.sensor(ns[key]).id
                self.assertEqual(m.sensor_type[s],typ)
                self.assertEqual(m.sensor_objtype[s],mujoco.mjtObj.mjOBJ_SITE)
                self.assertEqual(m.sensor_objid[s],m.site(ns['wrist']).id)
                self.assertEqual(m.site_bodyid[m.sensor_objid[s]],m.body(ns['distal']).id)
        self.assertEqual(self.top['third_sensor_force_probe_response'][:2],[0.,0.])
        self.assertGreater(self.top['third_sensor_force_probe_response'][2],.01)

    def test_04_eef_full_SE3_and_normals(self):
        for i in range(3):
            m,d,ns=self.model,self.data,names(i)
            e,g=m.site(ns['eef']).id,m.site(ns['grasp']).id
            error=pose_error(d,e,g)
            self.assertLess(np.linalg.norm(error[:3]),self.threshold['ik_position_m'])
            self.assertLess(np.rad2deg(np.linalg.norm(error[3:])),self.threshold['ik_orientation_deg'])
            normal=d.site_xpos[g]-d.xpos[m.body('transport_object').id]
            normal/=np.linalg.norm(normal)
            rot=d.site_xmat[e].reshape(3,3)
            np.testing.assert_allclose(rot[:,2],-normal,atol=1e-10)
            np.testing.assert_allclose(rot[:,0],[0,0,1],atol=1e-10)

    def test_05_limits_jacobian_and_finite_difference(self):
        m=self.model; d=mujoco.MjData(m); d.qpos[:]=self.data.qpos; d.eq_active[:]=self.data.eq_active
        for i in range(3):
            ids=[m.joint(n).id for n in names(i)['joints']]
            qadr=m.jnt_qposadr[ids]; dofs=m.jnt_dofadr[ids]
            q=d.qpos[qadr].copy()
            self.assertGreater(np.min(np.minimum(q-ARM_LIMITS[:,0],ARM_LIMITS[:,1]-q)),self.threshold['joint_margin_rad'])
            mujoco.mj_forward(m,d); site=m.site(names(i)['eef']).id
            analytic=jacobian(m,d,site,dofs)
            scaled=np.diag([4,4,4,1,1,1])@analytic
            self.assertGreater(np.linalg.svd(scaled,compute_uv=False)[-1],self.threshold['jacobian_scaled_min_singular'])
            eps=1e-6
            for k,a in enumerate(qadr):
                d.qpos[a]+=eps; mujoco.mj_forward(m,d); plus=d.site_xpos[site].copy(); rp=d.site_xmat[site].reshape(3,3).copy()
                d.qpos[a]-=2*eps; mujoco.mj_forward(m,d); minus=d.site_xpos[site].copy(); rm=d.site_xmat[site].reshape(3,3).copy()
                d.qpos[a]+=eps
                numeric=np.r_[(plus-minus)/(2*eps),Rotation.from_matrix(rp@rm.T).as_rotvec()/(2*eps)]
                np.testing.assert_allclose(analytic[:,k],numeric,atol=2e-8,rtol=2e-7)

    def test_06_grasp_virtual_work_and_force_direction(self):
        g=self.math['G']; self.assertEqual(g.shape,(6,18)); self.assertEqual(np.linalg.matrix_rank(g),6)
        points=self.state['points']; reference=self.data.xpos[self.model.body('transport_object').id]
        rng=np.random.default_rng(42)
        for _ in range(20):
            twist=rng.normal(size=6); contacts=rng.normal(size=(3,6))
            velocities=np.array([np.r_[twist[:3]+np.cross(twist[3:],p-reference),twist[3:]] for p in points])
            self.assertAlmostEqual(float((g@contacts.ravel())@twist),float(np.sum(contacts*velocities)),places=12)
        # Positive world Y force at +X rim generates positive object Z moment.
        force=np.zeros(18); force[1]=1.
        np.testing.assert_allclose(g@force,[0,1,0,0,0,.25],atol=1e-14)

    def test_07_twelve_dimensional_nullspace(self):
        n=self.math['null_basis']; self.assertEqual(n.shape,(18,12))
        np.testing.assert_allclose(self.math['G']@n,0,atol=1e-12)
        np.testing.assert_allclose(n.T@n,np.eye(12),atol=1e-12)

    def test_08_Euclidean_projection_and_common_rejection(self):
        p,g=self.math['P'],self.math['G']
        np.testing.assert_allclose(p@p,p,atol=1e-12)
        np.testing.assert_allclose(p.T,p,atol=1e-12)
        np.testing.assert_allclose(p@g.T,0,atol=1e-12)
        np.testing.assert_allclose(p,self.math['null_basis']@self.math['null_basis'].T,atol=1e-12)
        np.testing.assert_allclose(p@(np.eye(18)-p),0,atol=1e-12)

    def test_09_weighted_allocation_bias_and_invalid_Q(self):
        g=self.math['G']; qs=np.array([np.diag(np.arange(1,7)+i) for i in range(3)],float)
        a,s=allocate(g,qs,epsilon=1e-6)
        self.assertEqual(a.shape,(18,6))
        np.testing.assert_allclose(g@a,np.eye(6)-1e-6*np.linalg.solve(s+1e-6*np.eye(6),np.eye(6)),atol=1e-12)
        self.assertGreater(np.linalg.norm(g@a-np.eye(6)),1e-8)
        bad=qs.copy(); bad[2,0,0]=-1
        with self.assertRaises(np.linalg.LinAlgError): allocate(g,bad)
        bad=qs.copy(); bad[2,0,1]=1
        with self.assertRaises(ValueError): allocate(g,bad)
        with self.assertRaises(ValueError): allocate(g,qs[:2])

    def test_10_preload_full_moment_and_negative_case(self):
        pre=json.loads((OUTPUT/'PRELOAD_NULLSPACE_TESTS.json').read_text())
        radial=np.array(pre['contact_wrenches']).ravel()
        np.testing.assert_allclose(self.math['G']@radial,0,atol=1e-12)
        np.testing.assert_allclose(self.math['G_about_com']@radial,0,atol=1e-12)
        # Zero summed force alone does not certify Internal: inject one moment.
        bad=radial.copy(); bad[3]=.1
        np.testing.assert_allclose(bad.reshape(3,6)[:,:3].sum(axis=0),0,atol=1e-12)
        self.assertGreater(np.linalg.norm(self.math['G']@bad),.09)

    def test_11_three_weld_sites_material_and_activation(self):
        m=self.model; baseline=mujoco.MjModel.from_xml_path(str(BASELINE))
        expected=baseline.equality(names(0)['weld']).id
        self.assertEqual(sum(m.eq_type==mujoco.mjtEq.mjEQ_WELD),3)
        for i in range(3):
            eq=m.equality(names(i)['weld']).id
            self.assertFalse(self.data.eq_active[eq])
            self.assertEqual(m.eq_obj1id[eq],m.site(names(i)['eef']).id)
            self.assertEqual(m.eq_obj2id[eq],m.site(names(i)['grasp']).id)
            np.testing.assert_array_equal(m.eq_solref[eq],baseline.eq_solref[expected])
            np.testing.assert_array_equal(m.eq_solimp[eq],baseline.eq_solimp[expected])
            np.testing.assert_array_equal(m.eq_data[eq],baseline.eq_data[expected])

    def test_12_constraint_jacobian_and_physical_virtual_work(self):
        j=self.raw['initial_constraint_jacobian']; self.assertEqual(j.shape,(18,self.model.nv)); self.assertEqual(np.linalg.matrix_rank(j),18)
        np.testing.assert_allclose(self.raw['final_constraint_jacobian'].shape,j.shape)
        m,d=self.model,self.data; obj=m.body('transport_object').id
        odof=m.joint('transport_object_freejoint').dofadr[0]
        generalized=j.T@self.raw['equality_multipliers'][0].ravel()
        physical=np.zeros(m.nv)
        for i in range(3):
            w=self.raw['physical_weld_wrenches'][0,i]
            mujoco.mj_applyFT(m,d,w[:3].copy(),w[3:].copy(),d.site_xpos[m.site(names(i)['grasp']).id],obj,physical)
        np.testing.assert_allclose(physical[odof:odof+6],generalized[odof:odof+6],atol=1e-12)
        summary=json.loads((OUTPUT/'SHORT_PHYSICS_SUMMARY.json').read_text())
        self.assertLess(summary['max_position_error_m'],self.threshold['weld_position_m'])
        self.assertLess(summary['max_orientation_error_deg'],self.threshold['weld_orientation_deg'])

    def test_13_collision_geometry_and_filter_scope(self):
        c=json.loads((OUTPUT/'COLLISION_RESULTS.json').read_text()); final=json.loads((OUTPUT/'COLLISION_FINAL.json').read_text())
        self.assertTrue(c['disabled_meshes_checked']); self.assertEqual(c['illegal_penetrations'],[]); self.assertEqual(final['illegal_penetrations'],[])
        self.assertGreater(c['minimum_distances_m']['inter_robot'],.1)
        self.assertEqual(len(c['added_xml_exclusions']),3)
        for e in c['added_xml_exclusions']:
            self.assertIn('_3',e['body1']); self.assertIn('_3',e['body2'])
        original=ET.parse(BASELINE).getroot(); current=ET.parse(OUTPUT/'scene_n3_triangle.xml').getroot()
        original_geoms={e.get('name'):e for e in original.iter('geom') if e.get('name')}
        current_geoms={e.get('name'):e for e in current.iter('geom') if e.get('name')}
        for name,geom in original_geoms.items():
            self.assertEqual(geom.get('contype'),current_geoms[name].get('contype'))
            self.assertEqual(geom.get('conaffinity'),current_geoms[name].get('conaffinity'))
        geometry=json.loads((OUTPUT/'TRIANGLE_GEOMETRY_DATA.json').read_text())
        self.assertTrue(all(abs(r['gap_m'])<self.threshold['surface_abs_m'] for r in geometry['fingertip_gaps']))

    def test_14_short_physics_real_steps_finite_warnings(self):
        self.assertEqual(len(self.raw['time']),201)
        self.assertAlmostEqual(self.raw['time'][-1],.2)
        for key in ['qpos','qvel','sensordata','physical_weld_wrenches','equality_multipliers']:
            self.assertTrue(np.isfinite(self.raw[key]).all(),key)
        self.assertGreater(np.max(np.abs(self.raw['qvel'])),1e-6)  # Actual pulse response, not copied static rows.
        self.assertEqual(json.loads((OUTPUT/'SHORT_PHYSICS_SUMMARY.json').read_text())['warnings'],[])
        self.assertFalse(json.loads((OUTPUT/'EXPERIMENT_MANIFEST.json').read_text())['full_36s_task_executed'])

    def test_15_original_n2_model_and_IK_regression(self):
        m=mujoco.MjModel.from_xml_path(str(BASELINE)); d=mujoco.MjData(m)
        self.assertEqual((m.nq,m.nv,m.nu,m.nsensor,m.neq),(49,48,20,14,12))
        for i,values in enumerate([[-1.,0.,0.],[1.,0.,np.pi]]):
            for joint,v in zip(names(i)['base_joints'],values): d.qpos[m.joint(joint).qposadr[0]]=v
        for eq in range(m.neq):
            if m.eq_type[eq]==mujoco.mjtEq.mjEQ_WELD: d.eq_active[eq]=False
        mujoco.mj_forward(m,d)
        for i in range(2):
            best,_=solve_ik(m,d,i)
            self.assertLess(np.linalg.norm(best['error'][:3]),self.threshold['ik_position_m'])
            self.assertLess(np.rad2deg(np.linalg.norm(best['error'][3:])),self.threshold['ik_orientation_deg'])
        original_hash=json.loads((OUTPUT/'PROTECTED_FILES_HASHES.json').read_text())['before']['developsuit/assets/robots/mobile_robot.xml']
        self.assertEqual(hashlib.sha256(BASELINE.read_bytes()).hexdigest(),original_hash)

    def test_16_sensor_transform_matches_existing_reference_and_power(self):
        rng=np.random.default_rng(43)
        for _ in range(20):
            w=rng.normal(size=6); rot=Rotation.random(random_state=rng).as_matrix(); sensor=rng.normal(size=3); contact=rng.normal(size=3)
            result=sensor_to_contact(w,rot,sensor,contact)
            expected=transport_wrench_world(rotate_wrench_to_world(w,rot),sensor,contact)
            np.testing.assert_allclose(result,expected,atol=1e-12)
            velocity=rng.normal(size=3); omega=rng.normal(size=3)
            velocity_sensor=velocity+np.cross(omega,sensor-contact)
            power=(rot@w[:3])@velocity_sensor+(rot@w[3:])@omega
            self.assertAlmostEqual(power,float(result@np.r_[velocity,omega]),places=12)

    def test_17_unconstrained_mass_blocks_and_payload_unique(self):
        mass=full_mass_matrix(self.model,self.data)
        self.assertGreater(np.linalg.eigvalsh(mass)[0],0)
        for a,b in itertools.combinations(self.top['robots'],2):
            np.testing.assert_array_equal(mass[np.ix_(a['dof_addresses'],b['dof_addresses'])],0)
        np.testing.assert_allclose(self.top['n3']['total_mass_kg'],3*self.top['robots'][0]['mass_kg']+.25,atol=1e-10)
        self.assertEqual(self.model.body('transport_object').mass[0],.25)
        self.assertTrue(all(not r['payload_included'] for r in self.top['independent_nominal_dynamics']))

    def test_18_scene_keyframe_reproducibility_and_protected_hashes(self):
        np.testing.assert_allclose(self.data.qpos,self.state['qpos'],atol=1e-15)
        np.testing.assert_array_equal(self.data.qvel,0)
        record=json.loads((OUTPUT/'PROTECTED_FILES_HASHES.json').read_text())
        excluded={r['file'] for r in record.get('scope_exceptions',[])}
        for p,h in record['before'].items():
            if p in excluded:
                self.assertTrue(p.startswith(('developsuit/caccavale_p7_c7/','results/p7_c7_caccavale_eq22_consistency_recovery_v1/')))
                continue
            self.assertEqual(hashlib.sha256((ROOT/p).read_bytes()).hexdigest(),h,p)

    def test_19_existing_observer_portability_defect_is_recorded(self):
        audit=json.loads((OUTPUT/'OFFLINE_OBSERVER_PORTABILITY_AUDIT.json').read_text())
        previous=json.loads((PREVIOUS_OUTPUT/'OFFLINE_OBSERVER_PORTABILITY_AUDIT.json').read_text())
        self.assertLess(max(audit['force_max_errors_n']),1e-10)
        self.assertFalse(audit['feedback_used'])
        self.assertGreater(previous['moment_max_errors_nm'][0],1e-4)
        self.assertLess(previous['flipped_moment_max_errors_nm'][0],1e-10)
        self.assertEqual(audit['existing_weld_torque_calibration_reusable'],max(audit['moment_max_errors_nm'])<1e-9)
        self.assertEqual(audit['classification'],'CONTROLLER-ADAPTATION-NEEDED')

    def test_20_baseline_distance_and_geometric_elbow_up(self):
        comparison=json.loads((OUTPUT/'DISTANCE_AND_POSTURE_COMPARISON.json').read_text())
        self.assertAlmostEqual(comparison['previous_base_distance_increase_m'],.05,places=12)
        self.assertAlmostEqual(comparison['adjusted_base_distance_increase_m'],0.,places=12)
        for i in range(3):
            base=self.data.xpos[self.model.body(names(i)['base']).id]
            obj=self.data.xpos[self.model.body('transport_object').id]
            self.assertAlmostEqual(np.linalg.norm((base-obj)[:2]),1.,places=12)
            posture=elbow_geometry(self.model,self.data,i)
            self.assertGreater(posture['elbow_rise_m'],self.threshold['elbow_up_min_rise_m'])
            self.assertTrue(posture['elbow_up'])
            self.assertLess(self.data.qpos[self.model.joint(names(i)['joints'][2]).qposadr[0]],0.)

    def test_21_elbow_up_branch_over_down_branch_conditioning(self):
        m=self.model; d=mujoco.MjData(m); d.qpos[:]=self.data.qpos; d.eq_active[:]=self.data.eq_active
        mujoco.mj_forward(m,d)
        best,candidates=solve_ik(m,d,0)
        down=[c for c in candidates if not c['elbow_up'] and c['cost']<1e-8]
        self.assertTrue(best['elbow_up'])
        self.assertTrue(down,'The exact same target has an alternate elbow-down branch')
        self.assertTrue(any(c['singular'][-1]>best['singular'][-1] for c in down))


if __name__=='__main__':
    unittest.main(verbosity=2)
