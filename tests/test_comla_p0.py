"""Regression checks for the production P0 path without archived runs."""
import numpy as np
import pytest
from developsuit.controllers.comla_p0 import P0Feedback, BASE_STD, ORIGINAL_STD


@pytest.mark.parametrize("n", [2, 4])
def test_p0_step_end_and_locality(n):
    poses = np.tile([0., 0., 0., 1., 0., 0., 0.], (n, 1))
    controller = P0Feedback(poses)
    jacobian = np.tile(np.eye(6), (n, 1, 1))
    residual = np.zeros((n, 6))
    residual[0] = np.arange(1., 7.)
    previous = np.zeros_like(residual)
    for _ in range(3):
        row = controller.tick(residual, poses, jacobian)
        np.testing.assert_array_equal(row["p0_chi"], residual - previous)
        expected = .2331273982527773 * np.array([900, 230, 75, 9, 21, 14]) * row["p0_virtual"][:, 6:]
        expected *= [12, 8, 8, 3, 3, 3]
        expected[:, :3] -= row["p0_w"][:, :3]
        np.testing.assert_array_equal(row["p0_request"], expected)
        np.testing.assert_array_equal(row["p0_torque"], expected.ravel())
        assert not expected[1:].any()
        previous = row["p0_request"]


def test_calibrated_reference_and_zero_do_not_modify_defaults():
    from demo import demo_local_fullband_admittance_full_demo as demo
    anchor = np.array([0., 0., .42, 1., 0., 0., 0.])
    def schedule(scale):
        return demo._build_schedule(anchor, demo.CIRCLE_WITH_NOISE_SCENARIO, scale=scale)[0]["mount_reference"]
    original = schedule(None)
    assert not schedule(0.).any()
    applied = schedule(1.3)
    np.testing.assert_array_equal(applied, original * (1.3 * BASE_STD / ORIGINAL_STD))
    assert not applied[:17000].any()
    assert np.all(np.max(abs(applied), axis=(0, 1)) <= 3.9 * BASE_STD + 1e-17)
    np.testing.assert_array_equal(schedule(None), original)
