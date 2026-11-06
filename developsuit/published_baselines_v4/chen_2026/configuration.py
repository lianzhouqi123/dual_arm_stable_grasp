"""One unchanged C3 parameter set. Diagnostic event switch is not a new baseline."""
import json,hashlib
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'results/p7_c4_carriero_chen_targeted_recovery_v1/chen'
HISTORICAL=ROOT/'results/p7_c3_carriero_chen_qualification_v1/chen'
SOURCE_FREEZE=HISTORICAL/'parameter_candidates_frozen.json'
PARAMETERS=json.loads(SOURCE_FREEZE.read_text())['candidates'][2]
assert PARAMETERS['name']=='C3'
MODES=['CHEN-NATIVE-EVENT','CHEN-EVENT-OPEN-DIAGNOSTIC','CHEN-MOTION-ONLY-DIAGNOSTIC']

def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/'PARAMETER_AND_SOURCE_FREEZE.json'
    payload=dict(created_utc=datetime.now(timezone.utc).isoformat(),parameters=PARAMETERS,
        parameter_source=str(SOURCE_FREEZE.relative_to(ROOT)),source_sha256=hashlib.sha256(SOURCE_FREEZE.read_bytes()).hexdigest(),
        modes=MODES,candidate_count=1,gains_changed=False,DOB_sign_changed=False,
        motion_only_event_gate='open; motion/DOB and Internal states calculated, only Internal summand omitted at final command',
        snapshots=['S1@16s','S2@19s'],first_window_s=.05,max_window_s=.25,
        continuation='same MjData/controller instance from50 to250ms only if original safety/finite/weld valid',
        no_1s_or_fromzero_if_source_unresolved=True,physics_dt_s=.001,control_dt_s=.002,
        peer_period_s=.002,peer_oneway_latency_s=.001,initialization='exact C3 independent initial states; no Ours control state or tau copied into controller',
        labels_not_formal_baselines=MODES[1:],diagnostic_not_eligible_for_ranking=True,
        source_files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))})
    if path.exists():
        old=json.loads(path.read_text());assert old['parameters']==PARAMETERS and old['modes']==MODES
    else:path.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
    return path
