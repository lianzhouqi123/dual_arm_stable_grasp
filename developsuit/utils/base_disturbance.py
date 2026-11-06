"""Independent six-axis terrain-like base references from causal white noise."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt


def filtered_white_noise(*, seed, dt, count, std_m_rad, cutoff_hz,
                         ramp_s=.5, clip_sigma=3.):
    """Two independent base streams, six axes each, followed by a causal LPF.

    std_m_rad specifies the *unclipped stationary filter-output* standard
    deviation. Input scaling uses the filter's impulse-response energy,
    never the RMS of future realized samples. Warmup has separate streams,
    so changing duration/cutoff does not change the raw noise in the phase.
    """
    std = np.asarray(std_m_rad, dtype=float)
    if std.shape != (6,) or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError('白噪声六轴目标标准差必须为有限正数')
    if not np.isfinite(dt) or dt <= 0 or not np.isfinite(cutoff_hz) or not 0 < cutoff_hz < .5/dt:
        raise ValueError('白噪声采样周期/低通截止频率无效')
    if int(count) != count or count < 2:
        raise ValueError('白噪声阶段至少需要两个采样点')
    if not np.isfinite(ramp_s) or ramp_s < 0 or 2*ramp_s > count*dt:
        raise ValueError('白噪声首尾平滑时间不能超过阶段时长的一半')
    if not np.isfinite(clip_sigma) or clip_sigma <= 0:
        raise ValueError('白噪声峰值倍数必须为有限正数')
    count = int(count)
    sos = butter(2, cutoff_hz, fs=1/dt, output='sos')
    # At least ten cutoff periods suppress startup transients and impulse tails.
    warmup = int(np.ceil(max(2., 10/cutoff_hz)/dt))
    impulse = np.zeros(warmup)
    impulse[0] = 1.
    response = sosfilt(sos, impulse)
    rms_gain = float(np.sqrt(np.sum(response**2)))
    input_std = std/rms_gain
    raw = np.empty((count, 2, 6))
    filtered = np.empty_like(raw)
    initial_filter_state, spawn_keys = [], []
    for base, base_seed in enumerate(np.random.SeedSequence(seed).spawn(2)):
        past_seed, phase_seed = base_seed.spawn(2)
        past = np.random.default_rng(past_seed).standard_normal((warmup, 6))*input_std
        _, state = sosfilt(sos, past, axis=0, zi=np.zeros((len(sos), 2, 6)))
        raw[:, base] = np.random.default_rng(phase_seed).standard_normal((count, 6))
        filtered[:, base], _ = sosfilt(sos, raw[:, base]*input_std, axis=0, zi=state)
        initial_filter_state.append(state)
        spawn_keys.append(phase_seed.spawn_key)
    envelope = np.ones(count)
    if ramp_s > 0:
        index = np.arange(count)
        phase = np.minimum(np.clip(index*dt/ramp_s, 0, 1),
                           np.clip((count-1-index)*dt/ramp_s, 0, 1))
        envelope = phase**3*(10-15*phase+6*phase**2)
    bounded = np.clip(filtered, -clip_sigma*std, clip_sigma*std)
    injected = bounded*envelope[:, None, None]
    plateau = envelope == 1.
    return dict(raw_white=raw, raw_input=raw*input_std, filtered=filtered,
        envelope=envelope, injected=injected, filter_sos=sos,
        initial_filter_state=np.asarray(initial_filter_state),
        phase_stream_spawn_keys=np.asarray(spawn_keys), seed=int(seed),
        cutoff_Hz=float(cutoff_hz), filter_order=2, dt_s=float(dt),
        stationary_target_std_m_rad=std, raw_input_std_m_rad=input_std,
        filter_white_rms_gain=rms_gain, warmup_samples=warmup,
        ramp_s=float(ramp_s), clip_sigma=float(clip_sigma),
        filtered_realized_std_m_rad=np.std(filtered, axis=0),
        applied_plateau_std_m_rad=np.std(injected[plateau], axis=0) if plateau.any() else np.zeros((2, 6)),
        applied_peak_m_rad=np.max(abs(injected), axis=0),
        clipped_fraction=np.mean(abs(filtered) > clip_sigma*std, axis=0))
