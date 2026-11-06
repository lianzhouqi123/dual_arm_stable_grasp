"""Independent verification of observations; green tests do not override B1 FAIL."""
import unittest
from dataclasses import replace
from unittest.mock import patch
import mujoco
from .common import *
from .network import Message,AlignedRound
from .runtime import Runtime


class StructureEvidenceTests(unittest.TestCase):
    def test_fixed_helmert_and_both_independent_modes(self):
        expected=np.array([[1/np.sqrt(2),1/np.sqrt(6)],[-1/np.sqrt(2),1/np.sqrt(6)],[0,-2/np.sqrt(6)]])
        np.testing.assert_array_equal(helmert(3),expected)
        np.testing.assert_allclose(helmert(2),np.array([[1],[-1]])/np.sqrt(2),rtol=0,atol=0)
        for n in (2,3,4,7):
            H=helmert(n);np.testing.assert_allclose(H.T@H,np.eye(n-1),rtol=0,atol=1e-14)
            self.assertLess(abs(H.T@np.ones(n)).max(),1e-14)

    def test_primary_rigid_transport_and_load_count_from_raw_inputs(self):
        a=load(OUT/'N3_PRIMARY_MAPPING.npz')
        alpha=a['acceleration_COM'][:,None,3:];omega=a['twist_COM'][:,None,3:];r=a['radii']
        expected=a['acceleration_COM'][:,None,:3]+np.cross(alpha,r)+np.cross(omega,np.cross(omega,r))
        np.testing.assert_allclose(a['mapped'][:,:,:3],expected,rtol=0,atol=1e-10)
        np.testing.assert_allclose(np.einsum('nij,nj->ni',a['G'],a['desired_static'].reshape(-1,18)),a['gravity_expected'],rtol=0,atol=1e-10)
        np.testing.assert_allclose(np.einsum('nij,nj->ni',a['G'],a['desired_operation'].reshape(-1,18)),a['operation_expected'],rtol=0,atol=1e-10)
        self.assertLess(abs(a['preload_common']).max(),1e-10)

    def test_three_source_pose_fusion_uses_third_arm(self):
        a=load(OUT/'N3_OBJECT_STATE_FUSION_RAW.npz')
        np.testing.assert_allclose(a['pose_expected'][:,:3],a['pose_estimated'][:,:3],rtol=0,atol=1e-10)
        np.testing.assert_allclose(a['third_arm_position_effect'],np.tile([.001,0,0],(24,1)),rtol=0,atol=1e-12)
        self.assertLess(abs(a['orientation_error']).max(),1e-10)

    def test_common_recovered_after_real_geometric_mapping(self):
        a=load(OUT/'N3_RELATIVE_MODE_TESTS.npz')
        self.assertEqual(a['modal_command'].shape,(12,2,6))
        np.testing.assert_allclose(a['recovered_COM'],a['owned_command'],rtol=0,atol=1e-10)
        self.assertLess(abs(a['recovered_COM'].mean(axis=1)).max(),1e-10)
        self.assertLess(abs(a['permutation_error']).max(),1e-10)

    def test_original_n2_counterexample_is_not_roundoff(self):
        a=load(OUT/'N2_COMMON_COUNTEREXAMPLE.npz')
        self.assertLess(abs(a['legacy_EEF_final'].mean(axis=0)).max(),1e-14)
        self.assertGreater(abs(a['COM_mean']).max(),.02)
        matched=json.loads((OUT/'N2_MATCHED_REPLAY.json').read_text())
        self.assertTrue(matched['legacy_compatible_pass'])
        self.assertFalse(matched['required_COM_candidate_pass'])
        for stage,r in matched['results'].items():
            self.assertLess(max(r['legacy_eef']['errors'].values()),1e-9)
            self.assertGreater(r['com']['errors']['torque_requested'],.02)
            self.assertLess(r['com']['errors']['primary_effort'],1e-9)
            self.assertLess(r['com']['errors']['relative_reference'],1e-9)

    def test_actual_serialized_timeline_and_receiver_equality(self):
        a=load(OUT/'N3_COMMUNICATION_TIMELINE.npz');self.assertEqual(len(a['tick']),500)
        self.assertEqual(a['REF1_packet_bytes'].shape,(50,3,272));self.assertEqual(a['EEF_packet_bytes'].shape,(50,3,136))
        np.testing.assert_allclose(a['age_s'],np.tile((np.arange(500)%10*.001)[:,None],(1,3)),rtol=0,atol=1e-14)
        np.testing.assert_array_equal(a['modal_command'][:,0],a['modal_command'][:,1])
        for epoch in (0,19,49):
            for arm in range(3):
                wire=a['REF1_packet_bytes'][epoch,arm].tobytes();m=Message.decode(wire)
                self.assertEqual(m.tick,epoch*10);self.assertEqual(m.sender,arm);self.assertEqual(m.encode(),wire)

    def test_remote_mutation_cannot_change_local_cached_control(self):
        a=load(OUT/'REMOTE_TRUTH_FIREWALL.npz')
        np.testing.assert_array_equal(a['baseline_local0_torque'],a['mutated_remote_local0_torque'])
        np.testing.assert_array_equal(a['baseline_mode'],a['mutated_mode'])

    def test_execution_ownership_and_no_extra_torque(self):
        a=load(OUT/'N3_EXECUTION_RECONSTRUCTION.npz')
        self.assertEqual(np.unique(a['actuator_blocks']).size,18)
        np.testing.assert_allclose(a['final_eef_acceleration'],a['primary_acceleration']+a['correction'],rtol=0,atol=1e-12)
        recomputed=a['nominal_bias']+a['static_torque']+a['tau_P']+a['tau_D']+a['RBF_torque'].ravel()
        np.testing.assert_array_equal(a['torque_requested'],recomputed)
        self.assertLess(abs(a['torque_requested']).max(),80)

    def test_g2a_formal_outputs_and_causal_phase_unchanged(self):
        a=load(OUT/'N3_OBSERVER_OUTPUTS.npz')
        self.assertEqual(a['estimate'].shape,(3800,3,6))
        np.testing.assert_array_equal(a['estimate'],a['G2A_reference'])
        np.testing.assert_allclose(a['measurement_age_s'],.001,rtol=0,atol=1e-14)
        w=load(OUT/'N3_PHYSICAL_INTERNAL_REPLAY.npz')
        self.assertEqual(w['Internal18'].shape,(3800,3,6))
        np.testing.assert_allclose(w['Internal18'],w['G2A_Internal18'],rtol=0,atol=1e-10)
        np.testing.assert_allclose(w['Common6'],w['G2A_Common6'],rtol=0,atol=1e-10)
        self.assertLess(np.max(abs(np.einsum('nij,nj->ni',w['G'],w['Internal18'].reshape(-1,18)))),1e-10)

    def test_runtime_rejects_future_and_stale_measurements_before_control(self):
        from .structures import calibration_n3
        m,d=make_state();runtime=Runtime(m,d,XML,calibration_n3(m));packets=runtime.acquisition.collect(m,d)
        future=(replace(packets[0],timestamp=.001,sample_available_time=.001),*packets[1:])
        pose=np.array([0,0,.5,1.,0,0,0])
        with self.assertRaisesRegex(RuntimeError,'future'):
            runtime.compute(pose,np.zeros(6),np.zeros(6),packets=future)
        runtime.tick=2;d.time=.002
        with self.assertRaisesRegex(RuntimeError,'stale'):
            runtime.compute(pose,np.zeros(6),np.zeros(6),packets=packets)
        np.testing.assert_array_equal(runtime.read_counts,0)

    def test_no_physical_execution_after_failed_n2_gate(self):
        gates=json.loads((OUT/'GATE_RESULTS.json').read_text())
        self.assertEqual(gates['classification'],'G2B-N2-REGRESSION-FAIL')
        self.assertEqual(gates['gates']['B7']['status'],'NOT_RUN')
        self.assertEqual(gates['physical_steps_executed'],0)
        with patch.object(mujoco,'mj_step',side_effect=AssertionError('must never integrate')):
            with self.assertRaises(RuntimeError):Runtime.apply(None,{})
        self.assertFalse((OUT/'N3_SHORT_LOOP_TIMESERIES.npz').exists())

    def test_offline_reference_continuous_intervals_reported_without_online_C2_claim(self):
        a=load(OUT/'N3_OFFLINE_REFERENCE_BOUNDS.npz');r=json.loads((OUT/'N3_OFFLINE_REFERENCE_BOUNDS.json').read_text())
        self.assertEqual(a['interval_extrema'].shape,(499,3,2,6))
        self.assertEqual(r['physical_steps'],0);self.assertFalse(r['online_C2_enabled'])
        self.assertTrue(np.isfinite(a['interval_extrema']).all())
        self.assertEqual(float(a['position_ratio'].max()),r['position_ratio_peak'])
        self.assertEqual(float(a['velocity_ratio'].max()),r['velocity_ratio_peak'])


if __name__=='__main__':unittest.main()
