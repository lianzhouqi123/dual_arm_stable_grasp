import unittest

import numpy as np

from developsuit.envs.env import PiBotEnv


class ToolWrenchCompensationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = PiBotEnv(show_mode="no_show", timestep_control=0.002)

    def test_sensor_cut_contains_gripper_but_not_link6(self):
        state = self.env.tool_wrench_compensation_state
        expected_roots = ("base_gripper_left", "base_gripper_left_2")

        for robot_id, body_names in enumerate(state["body_names"]):
            self.assertEqual(body_names[0], expected_roots[robot_id])
            self.assertTrue(any("Support_Link_gripper" in name for name in body_names))
            self.assertFalse(any(name.startswith("Link6_left") for name in body_names))

        np.testing.assert_allclose(
            state["mass"],
            np.array([0.9834659411756165, 0.9834659411756165]),
            rtol=0.0,
            atol=1e-12,
        )

    def test_no_contact_tool_load_is_removed(self):
        raw = self.env.eef_wrench_at_eef_world
        modeled_tool = self.env.tool_dynamics_wrench_at_eef_world
        contact = self.env.eef_contact_wrench_at_eef_world

        np.testing.assert_allclose(contact, raw - modeled_tool, rtol=0.0, atol=1e-12)
        self.assertLess(float(np.max(np.abs(contact))), 0.05)

    def test_grasp_weld_torque_scale_can_switch_for_identification(self):
        original = self.env.grasp_weld_torque_scale
        try:
            self.env.set_grasp_weld_torque_scale(0.01, forward=False)
            np.testing.assert_allclose(self.env.grasp_weld_torque_scale, 0.01)
        finally:
            self.env.set_grasp_weld_torque_scale(float(original[0]), forward=False)


if __name__ == "__main__":
    unittest.main()
