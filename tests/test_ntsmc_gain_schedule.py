import sys
import types
import unittest

import numpy as np

try:
    import mujoco  # noqa: F401
except ModuleNotFoundError:
    # Gain scheduling is pure NumPy; the MuJoCo runtime is not needed by this test.
    sys.modules["mujoco"] = types.ModuleType("mujoco")

from developsuit.controllers.ntsmc_rbf_arm_controller import SingleArmNTSMCRBFController
from developsuit.controllers.adaptive_softness_scheduler import AdaptiveSoftnessScheduler
from developsuit.envs.env import InternalForceImpedanceController, PiBotEnv
from developsuit.utils.transform_utils import quat2axisangle, quat_inverse, quat_multiply


class NTSMCGainScheduleTest(unittest.TestCase):
    def setUp(self):
        self.controller = SingleArmNTSMCRBFController.__new__(SingleArmNTSMCRBFController)
        self.controller.kv0 = np.array([10.0, 20.0, 30.0, 4.0, 5.0, 6.0])
        self.controller.kv_delta = np.array([2.0, 4.0, 6.0, 1.0, 2.0, 3.0])
        self.controller.ks0 = np.array([8.0, 10.0, 12.0, 4.0, 5.0, 6.0])
        self.controller.ks_min = np.array([4.0, 5.0, 6.0, 2.0, 2.5, 3.0])
        self.controller.internal_force_low = 10.0
        self.controller.internal_force_high = 30.0
        self.controller.gain_scheduling_enabled = True

    def test_schedule_saturates_at_thresholds_and_interpolates_between_them(self):
        cases = (
            (np.array([5.0, 0.0, 0.0, 0.0, 0.0, 0.0]), 0.0),
            (np.array([20.0, 0.0, 0.0, 0.0, 0.0, 0.0]), 0.5),
            (np.array([40.0, 0.0, 0.0, 0.0, 0.0, 0.0]), 1.0),
        )

        for internal_wrench, expected_alpha in cases:
            with self.subTest(expected_alpha=expected_alpha):
                alpha, alpha_raw, norm, kv, ks = self.controller._scheduled_gains(internal_wrench)
                self.assertAlmostEqual(alpha, expected_alpha)
                self.assertAlmostEqual(alpha_raw, expected_alpha)
                self.assertAlmostEqual(norm, np.linalg.norm(internal_wrench))
                np.testing.assert_allclose(
                    kv,
                    self.controller.kv0 + expected_alpha * self.controller.kv_delta,
                )
                np.testing.assert_allclose(
                    ks,
                    (1.0 - expected_alpha) * self.controller.ks0
                    + expected_alpha * self.controller.ks_min,
                )
                self.assertTrue(np.all(kv >= self.controller.kv0))
                self.assertTrue(np.all(ks >= self.controller.ks_min))

    def test_disabled_schedule_keeps_nominal_gains(self):
        self.controller.gain_scheduling_enabled = False

        alpha, alpha_raw, _, kv, ks = self.controller._scheduled_gains(
            np.array([40.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        )

        self.assertEqual(alpha, 0.0)
        self.assertEqual(alpha_raw, 1.0)
        np.testing.assert_allclose(kv, self.controller.kv0)
        np.testing.assert_allclose(ks, self.controller.ks0)

    def test_external_softness_alpha_uses_shared_alpha_and_log_ks(self):
        alpha, alpha_raw, norm, kv, ks = self.controller._scheduled_gains(
            np.zeros(6),
            softness_alpha=0.5,
        )

        self.assertAlmostEqual(alpha, 0.5)
        self.assertAlmostEqual(alpha_raw, 0.5)
        self.assertEqual(norm, 0.0)
        np.testing.assert_allclose(kv, self.controller.kv0 + 0.5 * self.controller.kv_delta)
        np.testing.assert_allclose(ks, np.sqrt(self.controller.ks0 * self.controller.ks_min))

    def test_dr0_rotational_inertia_floor_only_offsets_rotational_block(self):
        class DummyDynamics:
            def mass_matrix(self, qpos):
                return np.eye(6)

        class DummyData:
            qpos = np.zeros(6)

        class ControllerWithIdentityJacobian(SingleArmNTSMCRBFController):
            @property
            def eef_jacobian_in_world(self):
                return np.eye(6)

        controller = ControllerWithIdentityJacobian.__new__(ControllerWithIdentityJacobian)
        controller.arm_dynamics = DummyDynamics()
        controller.data = DummyData()
        controller.qpos_adrs = np.arange(6)
        controller.dr0_rotational_inertia_floor = np.array([0.5, 0.6, 0.7])

        dr0, jac = controller._dr0_world()

        np.testing.assert_allclose(jac, np.eye(6))
        np.testing.assert_allclose(np.diag(dr0)[:3], np.ones(3))
        np.testing.assert_allclose(np.diag(dr0)[3:], [1.5, 1.6, 1.7])
        np.testing.assert_allclose(dr0[:3, 3:], np.zeros((3, 3)))

    def test_rbf_keeps_learning_at_static_pose_error(self):
        controller = SingleArmNTSMCRBFController.__new__(SingleArmNTSMCRBFController)
        controller.rbf_weights = np.zeros((2, 6), dtype=np.float64)
        controller.rbf_output_limit = np.full(6, np.inf)
        controller.rbf_adaptation_gain = np.array([50.0, 40.0, 30.0, 2.0, 2.0, 2.0])
        controller.rbf_bias_adaptation_gain = controller.rbf_adaptation_gain.copy()
        controller.beta = np.ones(6)
        controller.p_over_q = 5.0 / 3.0
        controller.rbf_adaptation_deadzone = np.zeros(6, dtype=np.float64)
        controller.rbf_input_scale = np.ones(36, dtype=np.float64)
        controller.rbf_bias_adaptation_activity_threshold = 0.02
        controller.rbf_leak = 0.0
        controller.rbf_weight_limit = 100.0
        controller.timestep = 0.01
        controller.rbf_time = 0.0
        controller._rbf_input = lambda **kwargs: np.zeros(36)
        controller._rbf_features = lambda input_vec: np.array([1.0, 1.0])
        sliding_surface = np.array([-0.02, 0.01, 0.0, 0.0, 0.0, 0.0])

        info = controller._rbf_compensation(
            qvel=np.zeros(6),
            target_rel_twist=np.zeros(6),
            target_rel_acc=np.zeros(6),
            pose_error_paper=sliding_surface,
            twist_error_paper=np.zeros(6),
            sliding_surface=sliding_surface,
            update=True,
        )

        self.assertAlmostEqual(info["feature_energy"], 2.0)
        np.testing.assert_allclose(info["adaptive_signal"], sliding_surface)
        self.assertGreater(controller.rbf_weights[0, 0], 0.0)
        self.assertAlmostEqual(controller.rbf_weights[1, 0], 0.0)
        self.assertLess(controller.rbf_weights[0, 1], 0.0)
        self.assertAlmostEqual(controller.rbf_weights[0, 0], 0.01)
        self.assertAlmostEqual(controller.rbf_weights[0, 1], -0.004)
        self.assertEqual(controller.rbf_time, controller.timestep)

    def test_fractional_power_boundary_removes_infinite_small_signal_slope(self):
        values = np.array([-1e-9, 0.0, 1e-9, 1.0])
        exact = SingleArmNTSMCRBFController._sig_power(values, 0.5)
        smooth = SingleArmNTSMCRBFController._smooth_sig_power(values, 0.5, 0.01)

        self.assertTrue(np.all(np.isfinite(smooth)))
        self.assertLess(abs(smooth[0]), abs(exact[0]))
        self.assertLess(abs(smooth[2]), abs(exact[2]))
        self.assertAlmostEqual(smooth[-1], exact[-1], places=4)

    def test_zero_fractional_power_boundary_preserves_exact_ntsmc_term(self):
        values = np.array([-0.1, 0.0, 0.1])
        np.testing.assert_allclose(
            SingleArmNTSMCRBFController._smooth_sig_power(values, 0.6, 0.0),
            SingleArmNTSMCRBFController._sig_power(values, 0.6),
        )

    def test_rbf_bias_basis_does_not_absorb_trajectory_motion(self):
        controller = SingleArmNTSMCRBFController.__new__(SingleArmNTSMCRBFController)
        controller.rbf_weights = np.zeros((2, 6), dtype=np.float64)
        controller.rbf_output_limit = np.full(6, np.inf)
        controller.rbf_adaptation_gain = np.full(6, 10.0)
        controller.rbf_bias_adaptation_gain = np.full(6, 10.0)
        controller.beta = np.ones(6)
        controller.p_over_q = 5.0 / 3.0
        controller.rbf_adaptation_deadzone = np.zeros(6, dtype=np.float64)
        controller.rbf_input_scale = np.ones(36, dtype=np.float64)
        controller.rbf_bias_adaptation_activity_threshold = 0.02
        controller.rbf_leak = 0.0
        controller.rbf_weight_limit = 100.0
        controller.timestep = 0.01
        controller.rbf_time = 0.0
        controller._rbf_input = lambda **kwargs: np.zeros(36)
        controller._rbf_features = lambda input_vec: np.array([1.0, 0.5])

        info = controller._rbf_compensation(
            qvel=np.zeros(6),
            target_rel_twist=np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0]),
            target_rel_acc=np.zeros(6),
            pose_error_paper=np.zeros(6),
            twist_error_paper=np.zeros(6),
            sliding_surface=np.ones(6),
            update=True,
        )

        self.assertFalse(info["bias_adaptation_active"][0])
        self.assertTrue(np.all(info["bias_adaptation_active"][1:]))
        np.testing.assert_allclose(controller.rbf_weights[0, 0], 0.0)
        self.assertGreater(np.linalg.norm(controller.rbf_weights[:, 1:]), 0.0)

    def test_rbf_deadzone_stops_small_error_integration(self):
        controller = SingleArmNTSMCRBFController.__new__(SingleArmNTSMCRBFController)
        controller.rbf_weights = np.zeros((1, 6), dtype=np.float64)
        controller.rbf_output_limit = np.full(6, np.inf)
        controller.rbf_adaptation_gain = np.full(6, 1000.0)
        controller.rbf_bias_adaptation_gain = np.full(6, 1000.0)
        controller.beta = np.ones(6)
        controller.p_over_q = 5.0 / 3.0
        controller.rbf_adaptation_deadzone = np.full(6, 0.001)
        controller.rbf_input_scale = np.ones(36, dtype=np.float64)
        controller.rbf_bias_adaptation_activity_threshold = 0.02
        controller.rbf_leak = 0.0
        controller.rbf_weight_limit = 100.0
        controller.timestep = 0.01
        controller.rbf_time = 0.0
        controller._rbf_input = lambda **kwargs: np.zeros(36)
        controller._rbf_features = lambda input_vec: np.ones(1)

        info = controller._rbf_compensation(
            qvel=np.zeros(6),
            target_rel_twist=np.zeros(6),
            target_rel_acc=np.zeros(6),
            pose_error_paper=np.zeros(6),
            twist_error_paper=np.zeros(6),
            sliding_surface=np.full(6, 5e-4),
            update=True,
        )

        np.testing.assert_allclose(info["adaptive_signal"], np.zeros(6))
        np.testing.assert_allclose(controller.rbf_weights, np.zeros((1, 6)))

    def test_rbf_paper_term_is_active_during_motion_and_bias_term_is_gated(self):
        controller = SingleArmNTSMCRBFController.__new__(SingleArmNTSMCRBFController)
        controller.rbf_weights = np.zeros((2, 6), dtype=np.float64)
        controller.rbf_output_limit = np.full(6, np.inf)
        controller.rbf_adaptation_gain = np.full(6, 2.0)
        controller.rbf_bias_adaptation_gain = np.full(6, 100.0)
        controller.beta = np.full(6, 0.25)
        controller.p_over_q = 5.0 / 3.0
        controller.rbf_adaptation_deadzone = np.zeros(6)
        controller.rbf_input_scale = np.ones(36)
        controller.rbf_bias_adaptation_activity_threshold = 0.02
        controller.rbf_leak = 0.0
        controller.rbf_weight_limit = 100.0
        controller.timestep = 0.01
        controller.rbf_time = 0.0
        controller._rbf_input = lambda **kwargs: np.zeros(36)
        controller._rbf_features = lambda input_vec: np.array([1.0, 0.5])
        info = controller._rbf_compensation(
            qvel=np.zeros(6),
            target_rel_twist=np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0]),
            target_rel_acc=np.zeros(6),
            pose_error_paper=np.ones(6),
            twist_error_paper=np.full(6, 0.2),
            sliding_surface=np.ones(6),
            update=True,
        )
        self.assertTrue(np.linalg.norm(info["paper_weight_dot"]) > 0.0)
        self.assertTrue(np.linalg.norm(info["bias_weight_dot"][:, 0]) == 0.0)
        self.assertTrue(np.linalg.norm(info["bias_weight_dot"][:, 1:]) > 0.0)

    def test_rbf_first_feature_is_constant_bias_basis(self):
        controller = SingleArmNTSMCRBFController.__new__(SingleArmNTSMCRBFController)
        controller.rbf_centers = np.zeros((2, 36), dtype=np.float64)
        controller.rbf_centers[1] = 0.5
        controller.rbf_width = 1.5

        features_near = controller._rbf_features(np.zeros(36))
        features_far = controller._rbf_features(np.full(36, 10.0))

        self.assertEqual(features_near[0], 1.0)
        self.assertEqual(features_far[0], 1.0)
        self.assertGreater(features_near[1], features_far[1])

    def test_freeze_rbf_compensation_preserves_output_as_constant_bias(self):
        controller = SingleArmNTSMCRBFController.__new__(SingleArmNTSMCRBFController)
        controller.rbf_weights = np.ones((3, 6), dtype=np.float64)
        controller.rbf_weight_limit = 40.0
        controller.last_info = {
            "rbf_wrench_unclipped": np.arange(1.0, 7.0),
        }

        frozen = controller.freeze_rbf_compensation_as_bias()

        np.testing.assert_allclose(frozen, np.arange(1.0, 7.0))
        np.testing.assert_allclose(controller.rbf_weights[0], frozen)
        np.testing.assert_allclose(controller.rbf_weights[1:], np.zeros((2, 6)))


class FrequencyShapedImpedanceTest(unittest.TestCase):
    @staticmethod
    def _make_filter_controller(mode="frequency_shaped_impedance"):
        controller = SingleArmNTSMCRBFController.__new__(SingleArmNTSMCRBFController)
        controller.control_mode = mode
        controller.timestep = 0.002
        controller.tracking_filter_cutoff_hz = 15.0
        controller.reference_acc_filter_cutoff_hz = 15.0
        controller.rbf_high_frequency_cutoff_hz = 15.0
        controller.rbf_high_frequency_wrench_threshold = np.ones(6)
        controller._frequency_filters_initialized = False
        controller._pose_error_low = np.zeros(6)
        controller._twist_error_low = np.zeros(6)
        controller._target_acc_low = np.zeros(6)
        controller._internal_wrench_low = np.zeros(6)
        return controller

    def test_frequency_split_keeps_step_residual_out_of_low_frequency_error(self):
        controller = self._make_filter_controller()
        controller._update_frequency_filters(
            np.zeros(6), np.zeros(6), np.zeros(6), np.zeros(6)
        )
        state = controller._update_frequency_filters(
            np.ones(6), np.ones(6), np.ones(6), np.full(6, 10.0)
        )

        self.assertTrue(np.all(state["pose_error_low"] > 0.0))
        self.assertTrue(np.all(state["pose_error_low"] < 1.0))
        np.testing.assert_allclose(
            state["pose_error_low"] + state["pose_error_high"],
            np.ones(6),
        )
        np.testing.assert_allclose(state["frequency_shaping_alpha"], np.ones(6))
        self.assertFalse(np.any(state["rbf_dynamic_update_mask"]))

    def test_legacy_mode_does_not_gate_dynamic_rbf_updates(self):
        controller = self._make_filter_controller(mode="ntsmc_tracking")
        controller._update_frequency_filters(
            np.zeros(6), np.zeros(6), np.zeros(6), np.zeros(6)
        )
        state = controller._update_frequency_filters(
            np.ones(6), np.ones(6), np.ones(6), np.full(6, 10.0)
        )
        self.assertTrue(np.all(state["rbf_dynamic_update_mask"]))

    def test_inner_impedance_and_ntsmc_corrections_soften_logarithmically(self):
        controller = self._make_filter_controller()
        controller.inner_impedance_stiffness = np.full(6, 2000.0)
        controller.inner_impedance_damping = np.full(6, 60.0)
        controller.inner_impedance_soft_stiffness_scale = np.full(6, 0.25)
        controller.inner_impedance_soft_damping_scale = np.full(6, 0.5)
        controller.ntsmc_soft_scale = np.full(6, 0.16)

        stiffness, damping, ntsmc_scale = controller._scheduled_inner_impedance(0.5)

        np.testing.assert_allclose(stiffness, np.full(6, 1000.0))
        np.testing.assert_allclose(damping, np.full(6, 60.0 * np.sqrt(0.5)))
        np.testing.assert_allclose(ntsmc_scale, np.full(6, 0.4))

    def test_rbf_dynamic_gate_does_not_disable_quasi_static_bias_update(self):
        controller = SingleArmNTSMCRBFController.__new__(SingleArmNTSMCRBFController)
        controller.rbf_weights = np.zeros((1, 6), dtype=np.float64)
        controller.rbf_output_limit = np.full(6, np.inf)
        controller.rbf_adaptation_gain = np.full(6, 2.0)
        controller.rbf_bias_adaptation_gain = np.full(6, 100.0)
        controller.beta = np.full(6, 0.25)
        controller.p_over_q = 5.0 / 3.0
        controller.rbf_adaptation_deadzone = np.zeros(6)
        controller.rbf_input_scale = np.ones(36)
        controller.rbf_bias_adaptation_activity_threshold = 0.02
        controller.rbf_leak = 0.0
        controller.rbf_weight_limit = 100.0
        controller.timestep = 0.01
        controller.rbf_time = 0.0
        controller._rbf_input = lambda **kwargs: np.zeros(36)
        controller._rbf_features = lambda input_vec: np.ones(1)

        info = controller._rbf_compensation(
            qvel=np.zeros(6),
            target_rel_twist=np.zeros(6),
            target_rel_acc=np.zeros(6),
            pose_error_paper=np.ones(6),
            twist_error_paper=np.zeros(6),
            sliding_surface=np.ones(6),
            update=True,
            dynamic_update_mask=np.zeros(6, dtype=bool),
        )

        np.testing.assert_allclose(info["paper_weight_dot"], np.zeros((1, 6)))
        self.assertTrue(np.all(np.abs(info["bias_weight_dot"]) > 0.0))
        self.assertTrue(np.all(np.abs(controller.rbf_weights) > 0.0))


class AdaptiveSoftnessSchedulerTest(unittest.TestCase):
    def test_shared_alpha_rises_fast_and_recovers_after_dwell(self):
        scheduler = AdaptiveSoftnessScheduler(
            timestep=0.01,
            internal_wrench_scale=[100.0, 100.0, 100.0, 10.0, 10.0, 10.0],
            object_pose_scale=[0.05, 0.05, 0.05, 0.3, 0.3, 0.3],
            tau_soft=0.05,
            tau_hard=1.0,
            force_low_dwell=0.1,
            force_envelope_tau=0.02,
            initial_alpha=0.0,
            enabled=True,
        )

        alpha = scheduler.update(
            internal_wrench=np.array([[120.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0] * 6]),
            desired_internal_wrench=np.zeros((2, 6)),
            object_pose_error=np.zeros(6),
        )
        self.assertGreater(alpha, 0.0)
        self.assertGreater(scheduler.alpha_command, 0.9)

        for _ in range(5):
            previous_alpha = scheduler.alpha
            scheduler.update(np.zeros((2, 6)), np.zeros((2, 6)), np.zeros(6))
            self.assertGreaterEqual(scheduler.alpha + 1e-12, previous_alpha)

        for _ in range(30):
            scheduler.update(np.zeros((2, 6)), np.zeros((2, 6)), np.zeros(6))

        self.assertGreater(scheduler.force_low_time, scheduler.force_low_dwell)
        self.assertLess(scheduler.alpha, 0.95)


class InternalForceImpedanceControllerTest(unittest.TestCase):
    def test_pose_error_limit_clamps_rotational_reference_drift(self):
        controller = InternalForceImpedanceController(
            timestep=0.002,
            mass=[8.0] * 6,
            stiffness=[900.0] * 6,
            acceleration_limit=[3.0] * 3 + [8.0] * 3,
            velocity_limit=[0.2] * 3 + [0.8] * 3,
            pose_error_limit=[0.08] * 3 + [0.12] * 3,
            soft_stiffness_scale=[0.25] * 3 + [1.0] * 3,
            soft_damping_scale=[1.0] * 6,
        )
        controller.set_softness(1.0)
        target_pose = np.array([0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0])
        controller.reset(target_pose)

        for _ in range(5000):
            controller.update(target_pose, [0.0, 0.0, 0.0, 300.0, 0.0, 0.0])

        pose_error = np.concatenate([
            target_pose[:3] - controller.x_c_pose[:3],
            quat2axisangle(quat_multiply(target_pose[3:7], quat_inverse(controller.x_c_pose[3:7]))),
        ])

        self.assertTrue(controller.pose_error_was_limited)
        self.assertLessEqual(float(np.max(np.abs(pose_error[3:6]))), 0.1200001)


class InternalWrenchFilterTest(unittest.TestCase):
    @staticmethod
    def _make_filter(order):
        env = PiBotEnv.__new__(PiBotEnv)
        env.timestep_control = 0.002
        env.internal_wrench_lpf_cutoff_hz = 30.0
        env.internal_wrench_lpf_order = order
        env._internal_wrench_lpf_stage1 = np.zeros((2, 6), dtype=np.float64)
        env._internal_wrench_lpf = np.zeros((2, 6), dtype=np.float64)
        env._internal_wrench_lpf_initialized = False
        return env

    def test_second_order_filter_rejects_sample_alternation_more_than_first_order(self):
        first = self._make_filter(order=1)
        second = self._make_filter(order=2)
        first_samples = []
        second_samples = []
        for index in range(400):
            wrench = np.zeros((2, 6), dtype=np.float64)
            wrench[:, 0] = 30.0 if index % 2 == 0 else -30.0
            first_samples.append(first.filter_internal_wrench_for_impedance(wrench)[0, 0])
            second_samples.append(second.filter_internal_wrench_for_impedance(wrench)[0, 0])

        first_rms = np.sqrt(np.mean(np.square(first_samples[100:])))
        second_rms = np.sqrt(np.mean(np.square(second_samples[100:])))
        self.assertLess(second_rms, 0.2 * first_rms)


class MountPrescriptionTest(unittest.TestCase):
    def test_prescription_force_uses_current_mount_error(self):
        class Data:
            qpos = np.zeros(12, dtype=np.float64)
            qfrc_applied = np.zeros(12, dtype=np.float64)

        env = PiBotEnv.__new__(PiBotEnv)
        env.data = Data()
        env.mount_qpos_adrs = [np.arange(6), np.arange(6, 12)]
        env.mount_dof_adrs = [np.arange(6), np.arange(6, 12)]
        env.mount_prescription_stiffness = np.vstack([
            np.arange(1.0, 7.0),
            np.arange(7.0, 13.0),
        ])
        env.prescribed_mount_qpos = np.full((2, 6), 0.1)
        env.data.qpos[:] = 0.1

        env._apply_prescribed_mount_qpos()
        np.testing.assert_allclose(env.data.qfrc_applied, np.zeros(12))

        env.data.qpos[:] = 0.08
        env._apply_prescribed_mount_qpos()
        expected = (0.02 * env.mount_prescription_stiffness).reshape(-1)
        np.testing.assert_allclose(env.data.qfrc_applied, expected)

    def test_suspension_base_excitation_does_not_overwrite_mount_state(self):
        class Data:
            qpos = np.linspace(-0.06, 0.05, 12)
            qfrc_applied = np.zeros(12, dtype=np.float64)

        env = PiBotEnv.__new__(PiBotEnv)
        env.data = Data()
        env.mount_qpos_adrs = [np.arange(6), np.arange(6, 12)]
        env.mount_dof_adrs = [np.arange(6), np.arange(6, 12)]
        env.mount_qpos_ref = np.zeros((2, 6), dtype=np.float64)
        env.mount_prescription_stiffness = np.full((2, 6), 100.0)
        env.mount_prescription_damping = np.full((2, 6), 10.0)
        initial_qpos = env.data.qpos.copy()
        reference_qpos = np.full((2, 6), 0.02)
        reference_qvel = np.full((2, 6), -0.03)

        env.set_mount_suspension_reference(
            reference_qpos,
            qvel=reference_qvel,
            forward=False,
        )

        np.testing.assert_allclose(env.data.qpos, initial_qpos)
        env._apply_prescribed_mount_qpos()
        expected_force = (
            env.mount_prescription_stiffness * reference_qpos
            + env.mount_prescription_damping * reference_qvel
        )
        np.testing.assert_allclose(env.data.qfrc_applied, expected_force.reshape(-1))


if __name__ == "__main__":
    unittest.main()
