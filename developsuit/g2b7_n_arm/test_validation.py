"""Independent mathematical, actual-stage, rejection and baseline checks."""
import gzip
import pickle
import unittest
from unittest.mock import patch
from developsuit.g2b6_reference_contract.mathematics import jl
from .common import *

class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.z=load(OUT/'N2_S3_STATIC_CORRECTED/RAW.npz')

    def test_virtual_port_power_and_frozen_primary_velocity(self):
        z=load(OUT/'POWER_DUAL_TESTS.npz')
        self.assertEqual(len(z['x']),64);self.assertLess(np.max(abs(z['power_error'])),1e-12)
        self.assertLess(np.max(z['virtual_angular_velocity_error']),1e-8)
        self.assertTrue(np.all(z['negative_feedback_power']<=0));np.testing.assert_array_equal(z['force_component_error'],0)

    def test_full_world_COM_jet_and_inverse(self):
        z=load(OUT/'COM_DERIVATIVE_TESTS.npz')
        self.assertLess(np.max(z['velocity_error']),1e-8);self.assertLess(np.max(z['acceleration_error']),1e-7)
        np.testing.assert_allclose(z['inverse'],z['jet'],rtol=0,atol=1e-12)
        self.assertLess(np.max(z['log_conversion_error']),1e-10)

    def test_actual_RK4_stage_generalized_drive_not_only_start_map(self):
        z=self.z;stages=z['HF_power_port_stages'];self.assertEqual(stages.shape,(14,2,5,3,6))
        for tick in range(14):
            for arm in range(2):
                for state,drive,output in stages[tick,arm]:
                    expected=drive.copy();expected[3:]=jl(state[3:]).T@drive[3:]
                    np.testing.assert_allclose(output,expected,rtol=0,atol=1e-13)
        np.testing.assert_allclose(z['HF_raw_spatial_drive'],-1.65*z['residual'],rtol=0,atol=1e-14)
        np.testing.assert_allclose(stages[:,:,-1,2],z['HF_generalized_drive'],rtol=0,atol=1e-14)

    def test_legacy144_and_current_S0_unchanged(self):
        r=read('N2_REGRESSION_RESULTS.json');self.assertTrue(r['N2_LEGACY_EQUIVALENCE_PASS'])
        self.assertEqual(len(r['archive144_errors']),144);self.assertEqual(max(r['archive144_errors'].values()),0)
        self.assertLess(max(x['max_error'] for x in r['results'].values()),1e-10)

    def test_same_state_group_isolation_and_torque_causality(self):
        r=read('S0_S3_SAME_STATE_RESULTS.json');self.assertTrue(r['passed'])
        for case in r['results'].values():
            self.assertEqual(case['differences']['S1']['HF_acceleration_delta_peak'],0)
            for check in case['checks'].values():
                self.assertTrue(check['same_native_arrays_primary_RBF']);self.assertTrue(check['proposal_rollback'])
                self.assertEqual(check['primary_difference'],0);self.assertEqual(check['observer_difference'],0)
                self.assertLess(check['torque_delta_explanation_error'],1e-9)
        self.assertGreater(r['results']['n2_Circle']['differences']['S2']['HF_acceleration_delta_peak'],1e-5)

    def test_counterfactual_controller_evolution_is_not_physics(self):
        z=load(OUT/'FIXED_INPUT_CAUSAL_REPLAY.npz')
        self.assertIn('COUNTERFACTUAL',str(z['provenance']))
        np.testing.assert_array_equal(z['S0_HF'],z['S1_HF']);np.testing.assert_array_equal(z['S2_HF'],z['S3_HF'])
        self.assertGreater(np.max(abs(z['S0_HF']-z['S2_HF'])),1e-12)

    def test_n_arm_software_permutation_and_Common(self):
        r=read('N_ARM_STRUCTURE.json');self.assertTrue(r['passed'])
        self.assertEqual([x['n'] for x in r['cases']],[2,3,4,6])
        for c in r['cases']:
            self.assertEqual(c['modal_dimension'],6*(c['n']-1));self.assertLess(c['permutation_error'],1e-9);self.assertLess(c['EEF_common'],1e-12)

    def test_real14_step_prefix_and_separate_harness_attempt(self):
        z=self.z;summary=read('N2_S3_STATIC_CORRECTED/SUMMARY.json');ledger=load(OUT/'N2_S3_STATIC_CORRECTED/STEP_LEDGER.npz')['times']
        self.assertEqual(summary['physical_steps'],14);self.assertEqual(summary['requested_steps'],500);self.assertFalse(summary['completed'])
        self.assertEqual(ledger.shape,(14,2));np.testing.assert_allclose(ledger[:,1]-ledger[:,0],DT,atol=1e-12,rtol=0)
        self.assertEqual(read('N2_S3_STATIC/SUMMARY.json')['physical_steps'],1)
        self.assertTrue(z['weld_active'].all());self.assertTrue(z['post_finite'].all());self.assertEqual(np.max(z['warning_count']),0)
        np.testing.assert_array_equal(z['payload_qfrc_applied'],0);np.testing.assert_array_equal(z['payload_xfrc_applied'],0)
        self.assertGreater(np.max(z['support_contact_count']),0)

    def test_actual_reference_PD_and_applied_torque(self):
        z=self.z;w=2*np.pi*2.5;error=z['modal_reference'][:,:2]-z['modal_actual']
        expected=z['modal_reference'][:,2]+1.8*2*w*error[:,1]+1.8*w*w*error[:,0]
        np.testing.assert_allclose(z['modal_command'],expected,atol=1e-12,rtol=0)
        np.testing.assert_array_equal(z['applied_torque'],z['requested_torque'])
        self.assertLess(np.max(abs(z['actual_stitched_EEF_Common'])),1e-10)
        self.assertEqual(np.max(z['receiver_reference_agreement']),0)

    def test_fixed_endpoint_speed_necessity_and_old_S0_witness(self):
        r=read('REJECTION_AUDIT.json');cases=r['certificates']
        for index in (0,2):
            c=cases[index];self.assertEqual(c['channel'],'HF');self.assertGreater(c['velocity_ratio'],1)
            self.assertGreater(c['displacement_necessary_ratio'][2],1)
            self.assertTrue(c['all_C1_speed_bounded_connections_excluded_for_these_fixed_endpoints'])
            self.assertLessEqual(max(c['endpoint_velocity_ratios']),1+1e-12)
        self.assertAlmostEqual(cases[0]['velocity_peak'],.006094271974527044,places=12)
        self.assertTrue(all(x>1 for x in r['original_S0_archived_same_tick']['baseline_HF_velocity_ratios_same_tick']))
        for index in (1,3):self.assertLess(cases[index]['velocity_ratio'],1)
        self.assertFalse(r['physical_instability_proved'])

    def test_rejection_full_native_and_owned_rollback(self):
        r=read('REJECTION_AUDIT.json');self.assertTrue(r['failure']['owned_rollback_exact']);self.assertTrue(r['failure']['native_rollback_exact'])
        self.assertFalse(r['rejected_candidate_applied']);self.assertEqual(r['physical_steps_after_this_rejection'],0)
        with gzip.open(OUT/'N2_S3_STATIC_CORRECTED/FIRST_FAILURE.pkl.gz','rb') as stream:s=pickle.load(stream)
        for attr,key in [('qpos','post_qpos'),('qvel','post_qvel'),('qacc','native_qacc'),('qacc_warmstart','native_qacc_warmstart'),('sensordata','native_sensor'),('ctrl','native_ctrl')]:
            np.testing.assert_array_equal(getattr(s['data'],attr),self.z[key][-1])
        for arm,node in enumerate(s['state']['hf_nodes']):np.testing.assert_array_equal(np.array([node.x,node.v,node.acceleration]),self.z['hf_interface_reference_jet'][-1,arm])

    def test_MDK_local_limits_and_frozen_method_still_match(self):
        with gzip.open(OUT/'N2_S3_STATIC_CORRECTED/FIRST_FAILURE.pkl.gz','rb') as stream:s=pickle.load(stream)
        hf=read('FROZEN_CONFIG.json')['HF']
        for node in s['state']['hf_nodes']:
            for key in ('M','D','k0','ke','displacement','velocity'):np.testing.assert_array_equal(getattr(node.parameters,key),hf[key])
        b0=output_bounds('B0');b1=output_bounds('B1');np.testing.assert_array_equal(b0.velocity,b1.velocity)
        np.testing.assert_array_equal(b0.displacement[3:],b1.displacement[3:]);np.testing.assert_array_equal(b1.displacement[:3],.0008)
        f=read('FROZEN_METHOD_AUDIT.json')
        for key in ('algorithm_unchanged_since_first_physical_step','config_unchanged','preregistration_unchanged','corrected_physical_harness_unchanged'):self.assertTrue(f[key],key)

    def test_later_stages_blocked_before_mj_step(self):
        from .physical import n2_short,n2_full
        with patch.object(mujoco,'mj_step',side_effect=AssertionError('must not integrate')) as step:
            with self.assertRaises(AssertionError):n2_short()
            with self.assertRaises(AssertionError):n2_full()
            with self.assertRaises(RuntimeError):require(6,7)
            step.assert_not_called()
        status=read('STAGE_STATUS.json')
        for key in ('N2_S3_SHORT','N2_S3_FULL36','N3_B0_STATIC','N3_B1_STATIC','N3_TRANSITION17','N3_T1_FULL','N3_T0_PRIMARY'):self.assertEqual(status[key],'NOT_RUN')
        self.assertEqual(read('GATE_RESULTS.json')['new_physical_steps'],15)

    def test_all_preexisting_files_protected(self):
        r=read('PROTECTED_FILES_HASHES.json');self.assertTrue(r['unchanged']);self.assertEqual(r['differences'],[])
        for name,value in r['before'].items():self.assertEqual(sha(ROOT/name),value,name)
        pdf=read('PAPER_PROTECTION.json');self.assertEqual(sha(pdf['path']),pdf['before_sha256'])

if __name__=='__main__':unittest.main()
