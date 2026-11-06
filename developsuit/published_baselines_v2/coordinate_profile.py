"""Final allowed profile: fixed power-dual arm coordinate scaling.

Registered after handover-only checks, before any Zeng Circle/Disturbance.
No gain selection uses those performance windows.
"""
from datetime import datetime
from zoneinfo import ZoneInfo
from .common import OUT, write_json

Z3 = dict(name='Z3_inertia_coordinates', k1=.05, k2=.00125,
          varrho0=[100.,100.], varrho_decay=.05, gamma_theta=.002, theta0=1.,
          inertia_coordinates=True)


def register():
    target=OUT/'parameter_freeze_amendment_Z3.json'
    if target.exists():
        import json
        assert json.loads(target.read_text())['parameters']==Z3
        return
    write_json(target,dict(parameters=Z3,registered_time=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        method_candidates_total=3,
        evidence_available_at_registration='Z1 stopped 8.504s; Z2 stopped 8.572s; no Zeng lift/Circle/Disturbance results',
        coordinate_rule='rho=S*q_a, S=chol(M_arm_nominal_at_8.5s / 1kgm2).T; S constant per robot; physical tau_a=S.T*tau_rho',
        scale_basis='Initial nominal arm inertia from local encoders and robot model only. Normalize neural feedback across light wrist and heavier proximal joints; no gravity or payload feedforward.',
        varrho_basis='100 gives initial mass-normalized neural rate approximately <=6*(2401+1)/100=144.12/s, well below 2/dt=2000/s. Exp decay time constant 20s stays integrable. gamma_theta=0.002 keeps initial scalar leakage gamma*varrho=0.2/s.',
        gains_basis='Retain the prespecified Z2 low sampled damping k1/k2. Homogeneous robots use the same neural smoothing scale.',
        forbidden_selection_sources_used=False))
