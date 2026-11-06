from __future__ import annotations
import json,hashlib,datetime
from pathlib import Path
from developsuit.published_baselines_v2.common import ROOT,write_json,sha
OUT=ROOT/'results/p7_c4_carriero_chen_targeted_recovery_v1/carriero'
OLD=ROOT/'results/p7_c3_carriero_chen_qualification_v1/carriero'
# The exact original C1 upper parameters, including rotation/measurement choices.
C1=json.loads((OLD/'PARAMETERS_FROZEN_BEFORE_PHYSICS.json').read_text())['candidates'][0]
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
