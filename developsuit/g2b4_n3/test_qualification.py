"""Independent raw-evidence regression including the new rejected boundary."""
import unittest
from unittest.mock import patch
from developsuit.controllers.local_admittance_primitives import quintic,bridge_extrema
from .common import *


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw={name:load(OUT/name/'RAW.npz') for name in ('static','short','transition17','T1_FULL_CONTROL','T0_PRIMARY_ONLY') if (OUT/name/'RAW.npz').exists()}

    def test_original_failure_exactly_reproduced(self):
        r=read('ORIGINAL_FAILURE_REPLAY.json');self.assertTrue(r['passed']);self.assertTrue(r['HF_all_pass'])
        self.assertAlmostEqual(r['ratio'],1.084059252880672,places=12)
        self.assertAlmostEqual(r['speed_peak_m_s'],.005449076135849535,places=14)
        self.assertFalse(r['original_candidate_applied']);self.assertEqual(r['physical_steps'],0)

    def test_scalar_governance_and_original_mapped_certificate(self):
        z=load(OUT/'GOVERNOR_SAME_STATE_REPLAY.npz');previous=z['previous'];progress=float(z['progress'])
        brake=np.array([previous[0]+.5*DT*previous[1]+DT**2*previous[2]/12,np.zeros_like(previous[1]),np.zeros_like(previous[2])])
        np.testing.assert_allclose(z['governed'],brake+progress*(z['raw']-brake),rtol=0,atol=1e-18)
        p=hf_parameters()
        for arm in range(3):
            bp,bv=bridge_extrema(quintic(*z['previous_local'][arm],*z['local'][arm],DT),DT)
            self.assertTrue(np.all(bp<=p.displacement*(1+1e-10)));self.assertTrue(np.all(bv<=p.velocity*(1+1e-10)))
        self.assertGreater(np.max(abs(z['governed_requested_torque']-z['raw_requested_torque'])),1e-3)

    def test_all_real_jets_reconstruct_original_feedback_and_actuation(self):
        omega=2*np.pi*2.5
        for z in self.raw.values():
            ref=z['governed_modal_reference'];actual=z['modal_actual']
            expected=ref[:,2]+1.8*(2*omega)*(ref[:,1]-actual[:,1])+1.8*omega**2*(ref[:,0]-actual[:,0])
            np.testing.assert_allclose(z['modal_command'],expected,rtol=0,atol=1e-10)
            np.testing.assert_allclose(z['certified_used_EEF_reference_error'],0,rtol=0,atol=1e-12)
            np.testing.assert_array_equal(z['applied_torque'],z['requested_torque'])
            np.testing.assert_allclose(z['final_eef_acceleration'],z['primary_acceleration']+z['correction'],rtol=0,atol=1e-14)
            torque=z['nominal_bias']+z['static_torque']+z['tau_P']+z['tau_D']+z['RBF_torque'].reshape(-1,18)
            np.testing.assert_allclose(torque,z['requested_torque'].reshape(-1,18),rtol=0,atol=1e-12)

    def test_modal_quintics_are_consistent_x_v_a(self):
        for z in self.raw.values():
            coef=z['governor_modal_quintic'];gov=z['governed_modal_reference']
            x=coef.sum(axis=1);v=np.einsum('j,tjak->tak',np.arange(1,6),coef[:,1:])/DT
            a=np.einsum('j,tjak->tak',np.arange(2,6)*np.arange(1,5),coef[:,2:])/DT**2
            np.testing.assert_allclose(x,gov[:,0],rtol=0,atol=1e-15)
            np.testing.assert_allclose(v,gov[:,1],rtol=0,atol=1e-12)
            np.testing.assert_allclose(a,gov[:,2],rtol=0,atol=1e-9)

    def test_n2_144_fields_and_nontrivial_permutations(self):
        r=read('N2_REGRESSION.json');self.assertEqual(r['actual_original_archive_fields'],144)
        self.assertEqual(max(r['archive144_errors'].values()),0);self.assertTrue(r['N2_LEGACY_EQUIVALENCE_PASS'])
        s=read('SOFTWARE_CAUSALITY_AND_PROGRESS.json');self.assertTrue(s['passed'])
        for c in s['cases']:
            self.assertNotEqual(c['permutation'],list(range(c['n'])))
            self.assertLess(c['physical_reference_permutation_error'],1e-12);self.assertLessEqual(c['convergence_tick'],200)

    def test_published_references_safe_and_receiver_agreement(self):
        p=hf_parameters()
        for z in self.raw.values():
            self.assertTrue(z['reference_bounds_valid'].all());self.assertEqual(float(z['modal_receiver_disagreement'].max()),0)
            self.assertLessEqual(np.max(z['reference_interval_position']/p.displacement),1+1e-10)
            self.assertLessEqual(np.max(z['reference_interval_velocity']/p.velocity),1+1e-10)
            np.testing.assert_allclose(z['actual_stitched_EEF_Common'],0,rtol=0,atol=1e-10)
            self.assertLessEqual(z['packet_age_s'].max(),.009+1e-12)

    def test_unchanged_historical_prefix_and_original_failure_crossed(self):
        r=read('TASK_METRICS.json')['historical_matched_prefix'];self.assertEqual(r['samples'],8580)
        self.assertEqual(max(r['errors'].values()),0)
        z=self.raw['transition17'];where=np.flatnonzero(abs(z['task_time']-17.08)<1e-9);self.assertEqual(len(where),1)
        self.assertTrue(z['governor_active'][where[0],0]);self.assertLess(z['governor_progress'][where[0],0],1)
        self.assertGreater(z['task_time'][-1],17.08)

    def test_real_rejection_did_not_mutate_controller_or_plant(self):
        r=read('REAL_REJECTION_CAUSAL_AUDIT.json')
        self.assertFalse(r['failure']['physical_step_taken']);self.assertTrue(r['native_bytes_unchanged_since_last_applied'])
        self.assertTrue(r['all_owned_values_unchanged']);self.assertTrue(all(r['owned_pickle_equal'].values()))
        self.assertAlmostEqual(r['failure']['task_time'],17.187,places=9)
        self.assertFalse(r['four_fixed_diagnostic_options']['frozen_brake']['passed'])
        self.assertGreater(r['four_fixed_diagnostic_options']['frozen_brake']['position_ratio'],1+1e-10)

    def test_measurement_support_and_physical_internal_truth(self):
        for z in self.raw.values():
            self.assertTrue(z['weld_active'].all());self.assertFalse(z['warning_count'].any());self.assertTrue(z['post_finite'].all())
            self.assertTrue(z['contact_scope_pass'].all());self.assertFalse(z['payload_qfrc_applied'].any());self.assertFalse(z['payload_xfrc_applied'].any())
            np.testing.assert_allclose(z['measurement_available_time']-z['measurement_completed_time'],DT,rtol=0,atol=1e-9)
            np.testing.assert_allclose(np.einsum('tij,tj->ti',z['G'],z['Physical_Internal_truth18'].reshape(-1,18)),0,rtol=0,atol=1e-11)
            self.assertLess(np.max(np.linalg.norm(z['observer_weld_error'][:,:,3:],axis=2)),1e-4)

    def test_stop_prevents_full_task_and_no_unrun_arrays(self):
        from .physical import task
        self.assertFalse((OUT/'T1_FULL_CONTROL').exists());self.assertFalse((OUT/'T0_PRIMARY_ONLY').exists())
        self.assertFalse((OUT/'N3_T1_FULL_CONTROL.npz').exists());self.assertFalse((OUT/'N3_T0_PRIMARY_ONLY.npz').exists())
        with patch.object(mujoco,'mj_step',side_effect=AssertionError('new physical step forbidden')):
            with self.assertRaisesRegex(RuntimeError,'prerequisite'):task('T1_FULL_CONTROL')
        self.assertEqual(read('GATE_RESULTS.json')['physical_steps'],11187)

    def test_software_firewall_and_rejection_rollback(self):
        s=read('SOFTWARE_CAUSALITY_AND_PROGRESS.json');self.assertTrue(s['proposal_owned_state_unchanged'])
        self.assertTrue(s['rejection_owned_and_native_unchanged']);self.assertEqual(s['remote_truth_local0_torque_difference'],0)

    def test_all_historical_files_protected(self):
        p=read('PROTECTED_FILES_HASHES.json');self.assertTrue(p['unchanged']);self.assertEqual(p['differences'],[])
        for path,value in p['before'].items():self.assertEqual(sha(ROOT/path),value,path)
        self.assertTrue(read('FROZEN_GOVERNOR_PROTECTION.json')['unchanged'])


if __name__=='__main__':unittest.main()
