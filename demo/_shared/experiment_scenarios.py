"""Shared task timing for the three experiment entrypoints (no historical inputs)."""
from __future__ import annotations

DT = .001
ACTIVE_START_TICK = 8500
LEGACY = "legacy_36s"
CIRCLE_WITH_NOISE = "circle_with_noise"
SCENARIOS = (CIRCLE_WITH_NOISE, LEGACY)


def scenario_plan(scenario=LEGACY):
    if scenario == LEGACY:
        stop, noise, windows = 36000, [26000, 32000], {
            "Circle": [17000, 25000], "Disturbance": [26000, 32000]}
    elif scenario == CIRCLE_WITH_NOISE:
        stop, noise, windows = 25000, [17000, 25000], {
            "CircleWithNoise": [17000, 25000]}
    else:
        raise ValueError(f"Unknown experiment scenario: {scenario}")
    return dict(scenario=scenario, duration_s=stop*DT, stop_tick=stop,
                disturbance_window_ticks=noise, phase_windows=windows)


def plan_from_config(config):
    return scenario_plan(config.get("scenario", LEGACY))


def run_duration(duration, plan):
    """An explicit stop time is a partial rollout of the selected task."""
    import math
    duration = plan["duration_s"] if duration is None else duration
    if (not math.isfinite(duration) or not 8.5 < duration <= plan["duration_s"]
            or abs(duration/DT-round(duration/DT)) > 1e-8):
        raise ValueError(f"--duration must be a 1 ms tick in (8.5, {plan['duration_s']}]")
    return duration


def noise_kwargs(config):
    lo, hi = plan_from_config(config)["disturbance_window_ticks"]
    return dict(seed=config["white_noise_seed"], dt=DT, count=hi-lo,
                std_m_rad=[config["white_noise_translation_std_mm"]*.001]*3
                          + list(config["white_noise_rotation_std_rad"]),
                cutoff_hz=config["white_noise_cutoff_hz"],
                ramp_s=config["white_noise_ramp_s"], clip_sigma=config["white_noise_clip_sigma"])


def mount_schedule(noise, plan, n=2):
    import numpy as np
    lo, hi = plan["disturbance_window_ticks"]
    mount = np.zeros((plan["stop_tick"], n, 6))
    mount[lo:hi] = noise["injected"]
    return mount


def noisy_circle_schedule(base, anchor, config):
    """Retain the original pre-circle trajectory; truncate immediately after circle."""
    import numpy as np
    plan = plan_from_config(config)
    schedule = base.frozen._build_task_schedule(anchor, "circle")
    schedule = {key: value[:plan["stop_tick"]].copy() for key, value in schedule.items()}
    noise = base.filtered_white_noise(**noise_kwargs(config))
    schedule["mount_reference"] = mount_schedule(noise, plan)
    lo, hi = plan["disturbance_window_ticks"]
    noise.update(mode="white_noise", start_index=lo, end_index_exclusive=hi,
                 scenario=np.array(plan["scenario"]))
    return schedule, noise
