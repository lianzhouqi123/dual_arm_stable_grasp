"""Independent raw-evidence checks; no new integration or gain changes."""
import unittest
from unittest.mock import patch

from developsuit.controllers.local_admittance_primitives import quintic,bridge_extrema
from .common import *
from .model import targets


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gates=read('GATE_RESULTS.json')
        cls.model=mujoco.MjModel.from_xml_path(str(XML))
        cls.original=mujoco.MjModel.from_xml_path(str(ORIGINAL_XML))
        cls.raw={name:load(OUT/name/'RAW.npz') for name in ('observer_takeover','static','short','T1_FULL_CONTROL','T0_PRIMARY_ONLY') if (OUT/name/'RAW.npz').exists()}

    def test_21_named_masks_and_all_inertias_layouts_preserved(self):
        ids=np.array([self.model.geom(n).id for n in targets()])
        self.assertEqual(len(set(ids)),21)
        self.assertFalse(self.model.geom_contype[ids].any());self.assertFalse(self.model.geom_conaffinity[ids].any())
        for name in ('body_mass','body_inertia','body_ipos','body_iquat','jnt_qposadr','jnt_dofadr','actuator_trnid','sensor_adr','site_pos','site_quat','eq_data','eq_obj1id','eq_obj2id','geom_rgba','mesh_vert','mesh_face'):
            np.testing.assert_array_equal(getattr(self.model,name),getattr(self.original,name))
        for name in ('geom_contype','geom_conaffinity'):
            np.testing.assert_array_equal(np.flatnonzero(getattr(self.model,name)!=getattr(self.original,name)),np.sort(ids))
        self.assertEqual(self.model.npair,0)
        self.assertFalse(self.model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_CONTACT)

    def test_observer_native_roundtrip_and_signed_six_axis_qualification(self):
        r=read('NATIVE_REPLAY_AUDIT.json');self.assertEqual(r['samples'],100)
        self.assertTrue(r['native_bytes_roundtrip_exact']);self.assertEqual(r['formal_saved_difference_peak'],0)
        self.assertEqual(r['oracle_saved_difference_peak'],0);self.assertLess(r['unexplained_moment_component_peak_Nm'],1e-12)
        q=read('G5_QUALIFICATION.json');self.assertTrue(q['passed']);self.assertFalse(q['mixed_contact_qualified'])
        for s in q['six_axis']['scores']:
            self.assertEqual(s['rank'],6);self.assertTrue(s['passed'])
            self.assertTrue(np.all(np.asarray(s['signed_gain'])>.97));self.assertTrue(np.all(np.asarray(s['signed_gain'])<1.03))
        for s in q['takeover_error']['per_arm']:self.assertEqual(s['best_lag_ticks'],0)

    def test_old_mixed_contact_negative_control_retained(self):
        a=load(OUT/'NEGATIVE_CONTROL_STATIC_TOTAL_CONTACT_AUDIT.npz')
        self.assertTrue(a['collision_count'].any());self.assertGreater(np.max(abs(a['formal_minus_total'][:,:,3:])),.3)
        self.assertLess(np.max(abs(a['formal_minus_total'][:,:,:3])),1e-10)

    def test_144_fields_and_generic_n2_replay(self):
        r=read('N2_REGRESSION.json');self.assertTrue(r['N2_LEGACY_EQUIVALENCE_PASS'])
        self.assertEqual(r['actual_original_archive_fields'],144);self.assertEqual(max(r['archive144_errors'].values()),0)
        self.assertLess(max(s['max_error'] for s in r['results'].values()),1e-9)
        self.assertTrue(read('N3_CONTROL_STRUCTURE.json')['passed'])

    def test_native_contacts_no_gripper_payload_and_real_support(self):
        for name,z in self.raw.items():
            self.assertTrue(z['contact_scope_pass'].all())
            self.assertFalse(z['contact_category_count'][:,2:6].any())
            self.assertTrue(np.all(z['contact_category_count'][:,0]>0))
            self.assertFalse(z['payload_qfrc_applied'].any());self.assertFalse(z['payload_xfrc_applied'].any())
            self.assertTrue(z['weld_active'].all())
            ledger=load(OUT/name/'STEP_LEDGER.npz')['times']
            self.assertEqual(len(ledger),len(z['time']))
            np.testing.assert_allclose(ledger[:,1]-ledger[:,0],DT,rtol=0,atol=1e-9)
        z=self.raw['static'];self.assertEqual(len(z['time']),500)
        self.assertLess(abs(np.mean(z['Physical_Common_truth'][-100:,2])-.25*9.81),.25)

    def test_truth_virtual_work_and_internal_kernel(self):
        for z in self.raw.values():
            for k in sorted(set((0,len(z['time'])//2,len(z['time'])-1))):
                G=z['G'][k];F=z['ground_contact_crosscheck'][k].ravel();I=z['Physical_Internal_truth18'][k].ravel()
                expected=F-G.T@np.linalg.solve(G@G.T,G@F)
                np.testing.assert_allclose(I,expected,rtol=0,atol=1e-12)
                np.testing.assert_allclose(G@I,0,rtol=0,atol=1e-12)
                self.assertEqual(np.linalg.matrix_rank(np.eye(18)-G.T@np.linalg.solve(G@G.T,G)),12)
                np.testing.assert_allclose(z['Physical_Common_truth'][k],G@F,rtol=0,atol=1e-12)

    def test_applied_torques_residual_and_measurement_phase(self):
        for z in self.raw.values():
            np.testing.assert_array_equal(z['requested_torque'],z['applied_torque'])
            np.testing.assert_allclose(z['formal_contact_feedback_used']-z['desired_contact'],z['residual'],rtol=0,atol=1e-14)
            np.testing.assert_allclose(z['final_eef_acceleration'],z['primary_acceleration']+z['correction'],rtol=0,atol=1e-14)
            np.testing.assert_allclose(z['actual_stitched_EEF_Common'],0,rtol=0,atol=1e-10)
            np.testing.assert_allclose(z['measurement_available_time']-z['measurement_completed_time'],DT,rtol=0,atol=1e-9)
            self.assertTrue(z['post_finite'].all());self.assertFalse(z['warning_count'].any())
            self.assertLess(np.max(abs(z['applied_torque'])),80)

    def test_independent_exact_root_reference_bounds_and_first_rejection(self):
        p=hf_parameters()
        for z in self.raw.values():
            if not z['secondary_enabled'].any():continue
            for k in sorted(set((0,len(z['time'])//2,len(z['time'])-1))):
                for arm in range(3):
                    for key0,key1 in (('hf_previous_reference_jet','hf_interface_reference_jet'),('previous_REF1_local_reference_jet','REF1_local_reference_jet')):
                        position,velocity=bridge_extrema(quintic(*z[key0][k,arm],*z[key1][k,arm],DT),DT)
                        self.assertTrue(np.all(position<=p.displacement*(1+1e-10)))
                        self.assertTrue(np.all(velocity<=p.velocity*(1+1e-10)))
        failure=self.gates.get('first_failure')
        if failure and 'REFERENCE_' in failure['error']:
            self.assertFalse(failure['physical_step_taken'])
            z=load(OUT/failure['segment']/'FIRST_FAILURE_PROPOSAL.npz');violations=[]
            for arm in range(3):
                for key0,key1 in (('hf_previous_reference_jet','hf_interface_reference_jet'),('previous_REF1_local_reference_jet','REF1_local_reference_jet')):
                    position,velocity=bridge_extrema(quintic(*z[key0][arm],*z[key1][arm],DT),DT)
                    violations.append(max(np.max(position/p.displacement),np.max(velocity/p.velocity)))
            self.assertGreater(max(violations),1+1e-10)

    def test_failed_gate_blocks_new_task_before_mutation(self):
        from .physics import fresh
        if all(self.gates['gates'][f'G{i}']['passed'] for i in range(1,9)):
            self.skipTest('all task prerequisites passed')
        with configured():
            rt=fresh('task');before=rt.data.__getstate__()
            with patch.object(mujoco,'mj_step',side_effect=AssertionError('no integration allowed')):
                with self.assertRaisesRegex(RuntimeError,'prerequisite gates'):rt.apply({})
            self.assertEqual(rt.data.__getstate__(),before)

    def test_existing_workspace_protected(self):
        p=read('PROTECTED_FILES_HASHES.json');self.assertTrue(p['unchanged']);self.assertEqual(p['differences'],[])
        for path,value in p['before'].items():self.assertEqual(sha(ROOT/path),value,path)


if __name__=='__main__':unittest.main()
