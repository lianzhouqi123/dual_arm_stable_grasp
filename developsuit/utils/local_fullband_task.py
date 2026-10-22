"""当前任务的确定性扰动生成与离线评价势阱参数。"""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class FrozenPotential:
    s_C: np.ndarray
    h_C: np.ndarray
    s_I: np.ndarray
    h_I: np.ndarray

    def __post_init__(self) -> None:
        for s, h in ((self.s_C, self.h_C), (self.s_I, self.h_I)):
            if (s.shape != (6,) or h.shape != (6,) or
                    np.any(s <= 0) or np.any(s >= h) or
                    not np.all(np.isfinite(np.r_[s, h]))):
                raise ValueError("invalid frozen potential well")

def noise_burst(seed=20261012,fc=20.,fs=1000.,sigma=.00012,count=500,burst_steps=250,ramp_steps=20):
    rng=np.random.default_rng(seed);initial=rng.bit_generator.state
    a=1-np.exp(-2*np.pi*fc/fs);white=rng.standard_normal(1000+count)
    scale=sigma/np.sqrt(a/(2-a));state=0.;filtered=[]
    for u in white:
        state=(1-a)*state+a*u*scale;filtered.append(state)
    filtered=np.array(filtered[1000:]);envelope=np.zeros(count)
    n=np.arange(burst_steps);up=np.clip(n/ramp_steps,0,1);down=np.clip((burst_steps-1-n)/ramp_steps,0,1)
    smooth=lambda t:t**3*(10-15*t+6*t*t)
    envelope[:burst_steps]=smooth(up)*smooth(down)
    return dict(raw_white=white[1000:],filtered=filtered,envelope=envelope,injected=filtered*envelope,
        filter_alpha=a,seed=seed,fc_Hz=fc,fs_Hz=fs,stationary_target_RMS_m=sigma,
        warmup_samples=1000,initial_rng_state=initial,final_rng_state=rng.bit_generator.state,
        final_filter_state=state,burst_steps=burst_steps,ramp_steps=ramp_steps)
