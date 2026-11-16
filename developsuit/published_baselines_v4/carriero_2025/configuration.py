from __future__ import annotations
import json,hashlib,datetime
from pathlib import Path
from developsuit.published_baselines_v2.common import ROOT,write_json,sha
OUT=ROOT/'results/p7_c4_carriero_chen_targeted_recovery_v1/carriero'
OLD=ROOT/'results/p7_c3_carriero_chen_qualification_v1/carriero'
# The exact original C1 upper parameters, including rotation/measurement choices.
# Source-level freeze: importing the controller never reads prior results.
C1=dict(name='C1', k0=200.,
    KD=[600.,700.,1000.,29.04,33.88,48.4],
    KP=[1700.,1500.,1500.,82.28,72.6,72.6],
    tracking_rad_s=20., mass_kg=.25, com_object_m=[.02,0.,.008],
    communication_period_s=.01, communication_delay_s=.001,
    local_period_s=.001, gravity_measurement_compensation=True)
SERVO=dict(kv_per_s=40.,ki_per_s2=400.,nominal_natural_rate_per_s=20.,
    damping_ratio=1.,dt_s=.001,integral_initial_torque_Nm=[0.]*6,
    velocity_clipping=False,torque_clipping=False,reference_acceleration_used=False,
    robot_nonlinear='own nominal M/h; measured root velocity; no measured root acceleration',
    basis='constant-M local velocity PI characteristic s^2+40s+400=(s+20)^2; same generic physical servo scale tested before, no Liu law imported')
def freeze():
    OUT.mkdir(parents=True,exist_ok=True);p=OUT/'PARAMETER_AND_SOURCE_FREEZE.json'
    record=dict(timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        upper=C1,servo=SERVO,maximum_servo_configurations=1,additional_C2_C3_used=False,
        new_lower='Jq^-1(Vref-Jbase*vbase), torque=hq+Mqq*40*velocity_error+integral_tau; integral_tau +=dt Mqq*400*velocity_error',
        source={str(f.relative_to(ROOT)):sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))
            if f.name in ('controller.py','configuration.py','run.py')})
    if p.exists():
        old=json.loads(p.read_text())
        if old['upper']!=C1 or old['servo']!=SERVO:raise RuntimeError('Frozen parameter changed')
        if old['source']!=record['source']:raise RuntimeError('Frozen control source changed; preserve old source before explicit software correction')
    else:write_json(p,record)
    return p
