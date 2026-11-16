"""Task timing, unchanged trajectory, deterministic noise and stop semantics."""
import numpy as np
import pytest

from demo._shared.experiment_scenarios import (
    LEGACY, CIRCLE_WITH_NOISE, scenario_plan, run_duration,
    noise_kwargs, mount_schedule, noisy_circle_schedule,
)


def test_noisy_circle_preserves_trajectory_and_removes_later_stages():
    from demo import demo_local_fullband_admittance_full_demo as base
    from demo._ch5_3.common import configuration
    anchor = np.array([0., 0., .5, 1., 0., 0., 0.])
    original, old_noise = base._build_schedule(anchor)
    cfg = configuration(CIRCLE_WITH_NOISE)
    schedule, noise = noisy_circle_schedule(base, anchor, cfg)
    for key in ("time", "phase_id", "desired_pose", "desired_twist", "desired_acceleration"):
        np.testing.assert_array_equal(schedule[key], original[key][:25000])
    assert len(schedule["time"]) == 25000
    assert (schedule["phase_id"][17000:] == base.PHASE_NAMES.index("circle")).all()
    assert not schedule["mount_reference"][:17000].any()
    np.testing.assert_array_equal(schedule["mount_reference"][17000:], noise["injected"])
    assert noise["injected"].shape == (8000, 2, 6)
    np.testing.assert_array_equal(noise["raw_white"][:6000], old_noise["raw_white"])
    assert not noise["injected"][[0, -1]].any()
    assert np.linalg.norm(schedule["desired_twist"][18000, :3]) > 0
    assert np.linalg.norm(schedule["mount_reference"][18000]) > 0


def test_legacy_disturbance_is_bitwise_unchanged():
    from demo import demo_local_fullband_admittance_full_demo as base
    from demo._ch5_3.common import configuration
    from developsuit.utils.base_disturbance import filtered_white_noise
    anchor = np.array([0., 0., .5, 1., 0., 0., 0.])
    cfg = configuration(LEGACY)
    schedule, original = base._build_schedule(anchor)
    generated = filtered_white_noise(**noise_kwargs(cfg))
    for key in generated:
        np.testing.assert_array_equal(generated[key], original[key])
    np.testing.assert_array_equal(mount_schedule(generated, scenario_plan(LEGACY)), schedule["mount_reference"])


def test_generalization_longer_noise_retains_independent_arm_streams():
    from developsuit.ch5_4_generalization.disturbance import generate
    a = generate(2, count=8000, start_s=17.)
    b = generate(4, count=8000, start_s=17.)
    np.testing.assert_array_equal(a["injected"], b["injected"][:, :2])
    np.testing.assert_array_equal(b["time"], 17+np.arange(8000)*.001)
    np.testing.assert_allclose(b["filtered"][:, :, :3].std(axis=0), .01, atol=1e-14)
    assert not b["injected"][[0, -1]].any()
    assert not np.array_equal(b["raw_white"][:, 0], b["raw_white"][:, 1])


def test_scenario_end_is_full_run_and_excess_duration_is_rejected():
    new = scenario_plan(CIRCLE_WITH_NOISE)
    assert run_duration(None, new) == 25.
    assert run_duration(17.6, new) == 17.6
    assert run_duration(None, scenario_plan(LEGACY)) == 36.
    for duration in (36., 8.5, 17.0001, float("nan")):
        with pytest.raises(ValueError):
            run_duration(duration, new)
