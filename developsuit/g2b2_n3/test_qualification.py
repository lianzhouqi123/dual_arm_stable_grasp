"""Raw-evidence tests including the detected G5 failure, no new physics."""
import unittest
from .common import *
from .runtime import Runtime
from .physical import task
from developsuit.controllers.local_admittance_primitives import quintic,bridge_extrema


class QualificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.static=load(OUT/'N3_STATIC_500MS.npz');cls.short=load(OUT/'N3_SHORT_2S.npz')
        cls.gates=json.loads((OUT/'GATE_RESULTS.json').read_text())

    def test_n2_real_history_equivalence_and144_archived_fields(self):
        z=json.loads((OUT/'N2_REGRESSION_RESULTS.json').read_text())
        self.assertTrue(z['N2_LEGACY_EQUIVALENCE_PASS']);self.assertEqual(z['actual_original_archive_fields'],144)
        self.assertEqual(max(z['archive144_errors'].values()),0)
        for r in z['results'].values():self.assertTrue(r['full_native_histories']);self.assertLess(r['max_error'],1e-9)

    def test_finite_geometry_and_legacy_EEF_projection(self):
        z=load(OUT/'N3_REF1_MODE_AND_PROJECTION.npz')
        np.testing.assert_allclose(z['projected'],z['raw']-z['raw'].mean(axis=1,keepdims=True),atol=1e-14,rtol=0)
        np.testing.assert_allclose(z['projected'].sum(axis=1),0,atol=1e-12,rtol=0)
        np.testing.assert_allclose(z['permutation_error'],0,atol=1e-12,rtol=0)
        np.testing.assert_allclose(z['world_rotation_error'],0,atol=1e-12,rtol=0)
        H=helmert(3);P=np.kron(np.eye(3)-np.ones((3,3))/3,np.eye(6))
        np.testing.assert_allclose(H.T@H,np.eye(2),atol=1e-15,rtol=0)
        np.testing.assert_allclose(P@P,P,atol=1e-15,rtol=0);self.assertEqual(np.linalg.matrix_rank(P),12)

    def test_wire_timing_stitching_and_fail_closed_negatives(self):
        z=load(OUT/'N3_COMMUNICATION_TIMELINE.npz');r=json.loads((OUT/'N3_COMMUNICATION_RESULTS.json').read_text())
        self.assertEqual(len(z['tick']),500);self.assertTrue(all(r['negative_tests'].values()))
        np.testing.assert_allclose(z['actual_owned_stitched_correction'].mean(axis=1),0,atol=1e-12,rtol=0)
        np.testing.assert_allclose(z['actual_owned_stitched_Common'],0,atol=1e-12,rtol=0)
        np.testing.assert_allclose(z['age_s'],np.repeat((np.arange(500)%10)[:,None]*.001,3,axis=1),atol=1e-15,rtol=0)

    def test_remote_truth_firewall_and_nonzero_history_permutation(self):
        z=load(OUT/'REMOTE_TRUTH_FIREWALL.npz')
        np.testing.assert_array_equal(z['baseline_local0_torque'],z['mutated_remote_local0_torque'])
        np.testing.assert_array_equal(z['baseline_mode'],z['mutated_mode'])
        p=load(OUT/'N3_EXECUTION_PERMUTATION.npz');perm=p['permutation']
        np.testing.assert_allclose(p['permuted_torque'][np.argsort(perm)],p['baseline_torque'],atol=1e-12,rtol=0)
        self.assertLess(float(p['RBF_update_error_peak']),1e-12)

    def test_g2a_original3800_samples_preserved(self):
        z=load(OUT/'N3_OBSERVER_REPLAY.npz')
        self.assertEqual(len(z['estimate']),3800);np.testing.assert_array_equal(z['estimate'],z['G2A_reference'])
        self.assertTrue(all(json.loads((OUT/'PREREQUISITE_INTEGRITY.json').read_text()).values()))

    def test_mixed_contact_cause_is_moment_mapping_not_force_sign(self):
        z=load(OUT/'STATIC_TOTAL_CONTACT_AUDIT.npz');mask=z['collision_count'].sum(axis=1)>0
        self.assertTrue(mask.any());self.assertGreater(np.max(abs(z['formal_minus_total'][mask,:,3:])),.3)
        np.testing.assert_allclose(z['formal_minus_total'][:,:,:3],0,atol=1e-11,rtol=0)
        prediction=np.einsum('taij,taj->tai',z['physical_torque_map']-np.eye(3)[None,None],z['contact_moment_at_weld_robot_point'])
        np.testing.assert_allclose(prediction,z['predicted_mixed_contact_moment_bias'],atol=1e-13,rtol=0)
        np.testing.assert_allclose(z['formal_minus_total'][:,:,3:]-prediction,z['unexplained_moment_residual'],atol=1e-13,rtol=0)
        self.assertLess(np.max(abs(z['unexplained_moment_residual'])),1e-4)

    def test_all_short_geometry_checked_and_no_extra_contacts(self):
        z=load(OUT/'PAYLOAD_CONTACT_GEOMETRY_TIMELINE.npz')
        self.assertEqual(len(z['STATIC_counts']),500);self.assertEqual(len(z['SHORT_counts']),2000)
        self.assertFalse(z['SHORT_counts'].any());self.assertTrue(z['STATIC_counts'].any())
        witness=load(OUT/'SHORT_TOTAL_CONTACT_AUDIT.npz')
        self.assertLess(np.max(abs(witness['formal_minus_total'][:,:,3:])),2e-6)

    def test_true_integrations_cadence_and_support_removed(self):
        for label,n in (('static',500),('short',2000)):
            ledger=load(OUT/label/'STEP_LEDGER.npz')['times']
            self.assertEqual(ledger.shape,(n,2));np.testing.assert_allclose(np.diff(ledger,axis=1),.001,atol=1e-12,rtol=0)
            np.testing.assert_array_equal(ledger[1:,0],ledger[:-1,1])
        z=self.static
        self.assertFalse(z['payload_qfrc_applied'].any());self.assertFalse(z['payload_xfrc_applied'].any());self.assertFalse(z['support_contact_count'].any())
        self.assertLess(abs(np.mean(z['Physical_Common'][-100:,2])-.25*9.81),.25)
        self.assertEqual(self.gates['physical_steps'],2500)

    def test_applied_actuators_phase_and_task_tolerances(self):
        for z in (self.static,self.short):
            np.testing.assert_array_equal(z['requested_torque'],z['applied_torque'])
            self.assertLess(np.max(abs(z['applied_torque'])),80)
            self.assertTrue(z['weld_active'].all());self.assertFalse(z['warning_count'].any());self.assertTrue(z['post_finite'].all())
            self.assertLess(np.max(np.linalg.norm(z['object_error'][:,:3],axis=1)),.003)
            self.assertLess(np.max(np.linalg.norm(z['object_error'][:,3:],axis=1)),np.deg2rad(2))
            np.testing.assert_allclose(z['measurement_available_time']-z['measurement_completed_time'],.001,atol=1e-9,rtol=0)
            np.testing.assert_allclose(z['actual_stitched_EEF_Common'],0,atol=1e-12,rtol=0)

    def test_HF_original_dynamics_replay_and_transition_scope(self):
        for label in ('STATIC','SHORT'):
            z=load(OUT/(label+'_REFERENCE_AUDIT.npz'));mask=~z['transition_active'].any(axis=1)
            np.testing.assert_array_equal(z['HF_raw_original_replay'],z['HF_raw_recorded'])
            np.testing.assert_array_equal(z['HF_interface'][mask],z['HF_raw_recorded'][mask])
            cert=json.loads((OUT/(label+'_REFERENCE_AUDIT.json')).read_text())
            self.assertTrue(cert['passed']);self.assertLess(cert['actual_position_ratio'],1);self.assertLess(cert['actual_velocity_ratio'],1)
        raw=json.loads((OUT/'STATIC_RAW_REF1_FROZEN_INPUT.json').read_text())
        self.assertGreater(raw['velocity_ratio'],1)

    def test_independent_continuous_bridge_bounds_on_actual_reference(self):
        parameters=hf_parameters()
        for z in (self.static,self.short):
            for index in (0,1,50,len(z['time'])-1):
                for arm in range(3):
                    for first,second in ((z['hf_previous_reference_jet'][index,arm],z['hf_interface_reference_jet'][index,arm]),
                        (z['previous_REF1_local_reference_jet'][index,arm],z['REF1_local_reference_jet'][index,arm])):
                        p,v=bridge_extrema(quintic(*first,*second,.001),.001)
                        self.assertTrue(np.all(p<=parameters.displacement*(1+1e-10)));self.assertTrue(np.all(v<=parameters.velocity*(1+1e-10)))

    def test_18D_physical_Internal_and_12D_motion_are_distinct(self):
        z=self.short;FI=z['Physical_Internal18'].reshape(-1,18)
        self.assertEqual(z['modal_error'].shape[2:],(2,6))
        np.testing.assert_allclose(np.einsum('tij,tj->ti',z['G'],FI),0,atol=1e-12,rtol=0)
        np.testing.assert_allclose(np.einsum('tij,tj->ti',z['P_I'],z['formal_contact_completed'].reshape(-1,18)),FI,atol=1e-12,rtol=0)
        np.testing.assert_allclose(z['formal_contact_feedback_used']-z['desired_contact'],z['residual'],atol=1e-14,rtol=0)

    def test_failed_G5_prevents_task_and_apply_without_state_mutation(self):
        self.assertFalse(self.gates['gates']['G5']['passed']);self.assertEqual(self.gates['classification'],'G2B2-N3-STRUCTURE-FAIL')
        with patch.object(mujoco,'mj_step',side_effect=AssertionError('forbidden physical step')):
            with self.assertRaises(AssertionError):task('T1_FULL_CONTROL')
            with configured():
                m,d=make_state();r=Runtime(m,d,XML,calibration_n3(m),transition_enabled=True);r.acquisition.collect(m,d)
                p=d.qpos[m.joint('transport_object_freejoint').qposadr[0]:][:7].copy();row=r.compute(p,np.zeros(6),np.zeros(6))
                q=d.qpos.copy();ctrl=d.ctrl.copy();force=d.qfrc_applied.copy()
                with self.assertRaisesRegex(RuntimeError,'prephysical gates'):r.apply(row)
                np.testing.assert_array_equal(q,d.qpos);np.testing.assert_array_equal(ctrl,d.ctrl);np.testing.assert_array_equal(force,d.qfrc_applied)
        self.assertFalse((OUT/'N3_FULL_CONTROL_TASK.npz').exists());self.assertFalse((OUT/'N3_PRIMARY_ONLY_TASK.npz').exists())

    def test_protection_and_no_unsupported_benefit_claim(self):
        p=json.loads((OUT/'PROTECTED_FILES_HASHES.json').read_text())
        self.assertTrue(p['unchanged']);self.assertEqual(p['differences'],[]);self.assertEqual(p['count'],7513)
        self.assertFalse(self.gates['full_task_executed']);self.assertFalse(self.gates['REF1_independent_benefit_assessed'])
        self.assertEqual(self.gates['gates']['G11']['status'],'NOT_TESTED')


if __name__=='__main__':unittest.main()
