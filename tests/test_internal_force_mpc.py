import unittest

import numpy as np

from developsuit.MPC import InternalForceMPC, InternalForceMPCConfig, NeighborPlan


class InternalForceMPCTest(unittest.TestCase):
    def setUp(self):
        self.config = InternalForceMPCConfig(horizon=3, dt=0.01, search_iterations=1)
        self.mpc = InternalForceMPC(self.config)
        self.pose = np.tile(np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]), (4, 1))
        self.twist = np.zeros((4, 6))

    def test_prediction_and_parameters_are_finite_and_positive(self):
        result = self.mpc.solve(self.pose, self.twist, np.zeros(6), np.zeros(6), np.array([10.0, 0, 0, 0, 0, 0]))
        self.assertEqual(result.pose.shape, (4, 7))
        self.assertTrue(np.all(np.isfinite(result.pose)))
        self.assertTrue(np.all(self.mpc.state()["stiffness"] > 0.0))
        self.assertTrue(np.all(self.mpc.state()["damping"] > 0.0))

    def test_neighbor_plan_timeout_is_local_only(self):
        plan = NeighborPlan(self.pose, self.twist, timestamp=0.0, dt=0.01)
        self.mpc.set_neighbor_plan(plan)
        result = self.mpc.solve(self.pose, self.twist, np.zeros(6), np.zeros(6), np.zeros(6), timestamp=1.0)
        self.assertEqual(self.mpc.last_status, "solved_local_only")
        self.assertTrue(np.all(np.isfinite(result.internal_wrench)))

    def test_object_motion_is_reconstructed_from_grasp_geometry(self):
        grasp = np.array([0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0])
        object_pose = np.array([0.4, -0.2, 0.7, 1.0, 0.0, 0.0, 0.0])
        eef_pose = self.mpc.pose_compose(object_pose, grasp)
        self.mpc.set_grasp_pose_object(grasp)
        plan = NeighborPlan(
            np.tile(eef_pose, (4, 1)), self.twist, timestamp=0.0, dt=0.01,
            grasp_pose_object=grasp,
        )
        result = self.mpc.predict(
            np.tile(eef_pose, (4, 1)), self.twist, np.zeros(6), np.zeros(6),
            np.zeros(6), self.mpc.previous_sequence, plan,
        )
        np.testing.assert_allclose(result.object_pose[:, :3], np.tile(object_pose[:3], (4, 1)), atol=1e-10)
        np.testing.assert_allclose(result.compatibility_error, 0.0, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
