"""Prespecified candidates, frozen before probes or closed-loop screening."""
import numpy as np
from .common import OUT, write_json

PAPER_K = np.array([5e5, 2e5, 2e5, 100., 100., 100.])
LIU = [dict(name='L1_paper_scale', Kv=PAPER_K.tolist(), source='Liu acrylic experiment stiffness NUMERICAL SCALE; virtual mapping only'),
       dict(name='L2_weight_scale', Kv=(PAPER_K*(.25*9.81/14)).tolist(), source='paper K scaled by nominal weight ratio 2.4525N/14N'),
       dict(name='L3_task_scale', Kv=[817.5]*3+[.25*9.81*.22/np.deg2rad(2)]*3,
            source='nominal payload weight/3mm; nominal weight*0.22m/2deg')]
ZENG = [dict(name='Z1_paper', k1=8., k2=.2, varrho0=[1., 10.], gamma_theta=.2, theta0=1.),
        dict(name='Z2_sampled_bandwidth', k1=.05, k2=.00125, varrho0=[1e5, 1e6], gamma_theta=.2, theta0=1.)]
SERVO = dict(kv=40., ki=400., source='independent computed-torque PI VELOCITY servo: nominal wn=20rad/s, critical damping')
PROBES = dict(states=['S1', 'S2'], cases=['zero', 'zero_repeat', 'Fx_minus', 'Fx_plus', 'Tz_minus', 'Tz_plus'],
    durations_s=[.01, .05, .25], velocity_increment=[.0005, .002], torque_wrench_increment=[.2, .01],
    ramp_s=.02, amplitude_selection='fixed before measurements; never increased based on response',
    background='snapshot actuator holding bias + independent local PI velocity continuation; Stage A only')


def freeze():
    p = OUT/'parameter_candidates_frozen.json'
    value = dict(liu=LIU, zeng=ZENG, servo=SERVO, probes=PROBES,
        communications=dict(local_Hz=1000, network_Hz=100, deterministic_latency_s=.001,
            receiver='causal packet delivery then zero-order hold', Liu_correction_Hz=25),
        selection='First legally executable candidate in prespecified order on pre-Circle screening; never rank Circle/Disturbance to select parameters',
        Z2_source='sampled numerical bandwidth adaptation: k1/160, k2/160, varrho0*1e5. Preserves exponential decay and scalar neural law; not a new torque controller.',
        Z3=None, max_candidates_per_method=3)
    if p.exists():
        import json
        if json.loads(p.read_text()) != value: raise RuntimeError('frozen candidate list changed')
    else: write_json(p, value)
    return value
