"""Independent numerical checks, including current equivalents of stale G1 tests."""
import unittest
from .common import *
from developsuit.g1_n3.grasp_math import grasp_matrix


class CurrentQualificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=load(OUT/'RAW_SENSOR_AND_STATE.npz')
        cls.phys=load(OUT/'PHYSICAL_WELD_ORACLE.npz')
        cls.common=load(OUT/'COMMON_INTERNAL_RECONSTRUCTION.npz')
        cls.formal=load(OUT/'FORMAL_OBSERVER_REPLAY.npz')
        cls.gates=json.loads((OUT/'NUMERICAL_QUALIFICATION_GATES.json').read_text())

    def test_actual_short_step_count_and_no_feedback(self):
        self.assertEqual(len(self.raw['time']),3800)
        self.assertFalse(self.raw['ctrl'].any())
        self.assertFalse(self.raw['warning_count'].any())
        self.assertFalse(self.raw['unexpected_contact'].any())
        self.assertFalse(self.raw['payload_contact_count'].any())
        for case in np.unique(self.raw['case_id']):
            a=self.raw['case_id']==case;self.assertTrue(np.allclose(np.diff(self.raw['time'][a]),DT,rtol=0,atol=1e-14))
            np.testing.assert_array_equal(self.raw['qpos_after'][a][:-1],self.raw['qpos'][a][1:])
            np.testing.assert_array_equal(self.raw['qvel_after'][a][:-1],self.raw['qvel'][a][1:])

    def test_formal_causal_cache_age_and_replay(self):
        np.testing.assert_allclose(self.raw['available_time']-self.raw['time'],DT,rtol=0,atol=1e-14)
        np.testing.assert_array_equal(self.formal['candidate'],self.formal['formal_replay'])
        np.testing.assert_array_equal(self.formal['exact'],self.formal['formal_replay'])

    def test_virtual_work_reaction_reconstructs_generalized_force(self):
        m,_=make_state();adr=m.joint('transport_object_freejoint').dofadr[0]
        B=self.phys['oracle_virtual_basis'];w=self.phys['oracle_at_payload_site']
        actual=np.einsum('naij,naj->nai',B,w)
        np.testing.assert_allclose(actual,self.phys['oracle_generalized_reaction'][:,:,adr:adr+6],rtol=0,atol=1e-12)

    def test_independent_payload_balance_all_samples(self):
        delta=self.phys['common_truth']-self.phys['required_contact_COM_integrated']
        self.assertLess(abs(delta[:,:3]).max(),self.gates['oracle_balance_abs_F_N'])
        self.assertLess(abs(delta[:,3:]).max(),self.gates['oracle_balance_abs_M_Nm'])

    def test_actual_physical_gains_and_identifiable_six_dimensions(self):
        odd=load(OUT/'ODD_RESPONSES.npz')
        for pose in (0,37):
            selected=odd['yaw_deg']==pose
            for arm in range(3):
                x=odd['truth'][selected,:,arm,:].reshape(-1,6)
                y=odd['estimated'][selected,:,arm,:].reshape(-1,6)
                direct_gain=np.sum(x*y,axis=0)/np.sum(x*x,axis=0)
                self.assertTrue(np.all((direct_gain>=.97)&(direct_gain<=1.03)))
                self.assertEqual(np.linalg.matrix_rank(x),6)
                rel=np.sqrt(np.mean((x-y)**2,axis=0))/np.sqrt(np.mean(x*x,axis=0))
                self.assertTrue(np.all(rel[:3]<=.02) and np.all(rel[3:]<=.03))

    def test_common_and_internal_include_all_three_contacts(self):
        c=self.common;w=self.formal['formal_replay'].reshape(-1,18)
        np.testing.assert_allclose(np.einsum('nij,nj->ni',c['G'],w),c['common'],rtol=0,atol=1e-13)
        self.assertEqual(c['PI'].shape[1:],(18,18))
        self.assertLess(np.max(abs(c['GP'])),1e-10)
        for k in np.linspace(0,len(w)-1,8,dtype=int):self.assertEqual(np.linalg.matrix_rank(c['PI'][k],tol=1e-10),12)
        self.assertGreater(np.max(abs(np.einsum('nij,nj->ni',c['G'][:,:,12:],w[:,12:]))),1e-3)

    def test_pose_gauge_site_order_and_reference_transport(self):
        self.assertTrue(json.loads((OUT/'FRAME_INVARIANCE.json').read_text())['finite_pose_pass'])
        self.assertTrue(json.loads((OUT/'QUATERNION_AND_TRANSPORT.json').read_text())['passed'])

    def test_n2_real_state_regression_and_measurement_firewall(self):
        v=json.loads((OUT/'N2_REGRESSION.json').read_text());self.assertTrue(v['passed'])
        self.assertEqual(len(v['records']),8)
        self.assertTrue(all(v['interface_tests'].values()))

    def test_current_equivalent_of_G1_collision_filter_snapshot(self):
        current=mujoco.MjModel.from_xml_path(str(ROOT/'developsuit/assets/robots/mobile_robot.xml'))
        frozen=mujoco.MjModel.from_xml_path(str(XML))
        checked=0
        for geom in range(current.ngeom):
            if current.geom_contype[geom]==current.geom_conaffinity[geom]==0:continue
            name=current.geom(geom).name
            if not name:continue
            other=mujoco.mj_name2id(frozen,mujoco.mjtObj.mjOBJ_GEOM,name)
            self.assertGreaterEqual(other,0,name)
            for field in ('geom_type','geom_size','geom_contype','geom_conaffinity','geom_friction','geom_solref','geom_solimp'):
                np.testing.assert_array_equal(getattr(current,field)[geom],getattr(frozen,field)[other],err_msg=name+field)
            checked+=1
        self.assertGreater(checked,2)

    def test_current_equivalent_of_G1_original_n2_physical_model(self):
        current=mujoco.MjModel.from_xml_path(str(ROOT/'developsuit/assets/robots/mobile_robot.xml'))
        frozen=mujoco.MjModel.from_xml_path(str(XML))
        self.assertEqual((current.nq,current.nv,current.nu,current.nsensor,current.neq),(49,48,20,14,12))
        for b in range(1,current.nbody):
            name=current.body(b).name;other=frozen.body(name).id
            for field in ('body_mass','body_inertia','body_ipos','body_iquat'):
                np.testing.assert_allclose(getattr(current,field)[b],getattr(frozen,field)[other],rtol=0,atol=1e-14,err_msg=name+field)

    def test_current_equivalent_of_G1_protection_epoch(self):
        before=json.loads((OUT/'PROTECTED_FILES_HASHES.json').read_text())['before']
        for p in ['developsuit/assets/robots/mobile_robot.xml','developsuit/observers/contact_wrench_observer.py',
                  'developsuit/p4_s3b/observer.py','developsuit/g1_n3/test_qualification.py',
                  'demo/demo_local_fullband_admittance_full_demo.py']:
            self.assertEqual(sha(ROOT/p),before[p])


if __name__=='__main__':unittest.main()
