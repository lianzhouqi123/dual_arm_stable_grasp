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
from developsuit.envs.env import InternalForceImpedanceController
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


if __name__ == "__main__":
    unittest.main()
