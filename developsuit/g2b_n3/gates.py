"""Evidence-based qualification, including a mandatory failed n2 gate."""
import ast
import shutil
from .common import *


def run():
    matched=json.loads((OUT/'N2_MATCHED_REPLAY.json').read_text());s=json.loads((OUT/'STRUCTURAL_RESULTS.json').read_text())
    bounds=json.loads((OUT/'N3_OFFLINE_REFERENCE_BOUNDS.json').read_text())
    assert bounds['source_sha256']==sha(OUT/'N3_COMMUNICATION_TIMELINE.npz'),'reference audit is stale'
    previous=ROOT/'results/g2a_n3_physical_observer_qualification_v1'
    previous_protected=json.loads((previous/'PROTECTED_FILES_HASHES.json').read_text())['before']
    previous_sources=json.loads((previous/'SOURCE_HASHES.json').read_text())
    prior_integrity={str(XML.relative_to(ROOT)):sha(XML)==previous_protected[str(XML.relative_to(ROOT))]}
    for name in ('developsuit/g2a_n3/measurement.py','developsuit/p4_s3b/observer.py','developsuit/utils/eef_contact_wrench_observer.py'):
        prior_integrity[name]=sha(ROOT/name)==previous_sources[name]
    write(OUT/'PREREQUISITE_INTEGRITY.json',prior_integrity)
    protected=json.loads((OUT/'PROTECTED_FILES_HASHES.json').read_text());differences=[]
    for name,before in protected['before'].items():
        p=ROOT/name
        if not p.is_file() or sha(p)!=before:differences.append(name)
    protected.update(checked_after=True,unchanged=not differences,differences=differences);write(OUT/'PROTECTED_FILES_HASHES.json',protected)
    b1=matched['required_COM_candidate_pass']
    result={
        'B1':dict(passed=b1,status='PASS' if b1 else 'FAIL',evidence='N2_MATCHED_REPLAY.npz',
            cause='COM-before-EEF requirement changes existing P8A8 EEF-mean projection; compatibility control matches to floating precision',
            compatibility_control_passed=matched['legacy_compatible_pass']),
        'B2':dict(passed=s['primary']['passed'] and all(prior_integrity.values()),status='PASS' if s['primary']['passed'] and all(prior_integrity.values()) else 'FAIL',evidence='N3_PRIMARY_MAPPING.npz; N3_OBJECT_STATE_FUSION_TESTS.json; frozen model integrity'),
        'B3':dict(passed=s['observer']['passed'] and all(prior_integrity.values()),status='PASS' if s['observer']['passed'] and all(prior_integrity.values()) else 'FAIL',evidence='N3_OBSERVER_OUTPUTS.npz;3800 originalG2A physical samples replayed; unchanged observer sources'),
        'B4':dict(passed=s['relative']['passed'],status='PASS' if s['relative']['passed'] else 'FAIL',evidence='N3_RELATIVE_MODE_TESTS.npz; inverse geometric COM recovery'),
        'B5':dict(passed=s['communication']['passed'] and s['execution']['remote_truth_local0_torque_difference']<=1e-9,
            status='PASS' if s['communication']['passed'] and s['execution']['remote_truth_local0_torque_difference']<=1e-9 else 'FAIL',
            evidence='N3_COMMUNICATION_TIMELINE.npz; REMOTE_TRUTH_FIREWALL.npz; software logical1kHz only, no hardware realtime claim'),
        'B6':dict(passed=s['execution']['passed'] and bounds['tested_trace_within_original_caps'],status='PASS' if s['execution']['passed'] and bounds['tested_trace_within_original_caps'] else 'FAIL',evidence='N3_EXECUTION_RECONSTRUCTION.npz; N3_OFFLINE_REFERENCE_BOUNDS.npz; not a physicalG0 window'),
        'B7':dict(passed=False,status='NOT_RUN',evidence='no N3_SHORT_LOOP_TIMESERIES.npz generated',
            reason='A-F prerequisite B1 fails; G0/G1/G2 physical gates stay closed'),
        'B8':dict(passed=not differences,status='PASS' if not differences else 'FAIL',evidence='all current-session protected files; no production/controller/model changes')}
    classification=('G2B-N2-REGRESSION-FAIL' if not b1 else
        'G2B-PRIMARY-MAPPING-FAIL' if not result['B2']['passed'] else
        'G2B-OBSERVER-INTERFACE-FAIL' if not result['B3']['passed'] else
        'G2B-RELATIVE-MODE-FAIL' if not result['B4']['passed'] else
        'G2B-COMMUNICATION-FAIL' if not result['B5']['passed'] else
        'G2B-EXECUTION-FAIL' if not result['B6']['passed'] else 'G2B-STRUCTURE-QUALIFIED')
    write(OUT/'GATE_RESULTS.json',dict(classification=classification,overall_pass=False,gates=result,
        physical_steps_executed=0,physical_shadow_G0_run=False,static_hold_G1_run=False,smooth_motion_G2_run=False,
        full36s_run=False,physical_short_loop_authorized=False,
        continue_condition='reconcile original n2 Common projection and COM requirement in a separately qualified baseline; rerun strict same-policy n2 regression before G0/G1/G2',
        not_a_floating_point_regression=True,production_source_modified=False))
    metrics=['payload_position_RMS','payload_position_peak','payload_orientation_RMS','payload_orientation_peak',
        'per_arm_Physical_Internal_Force_RMS','per_arm_Physical_Internal_Moment_RMS','actual_contact_wrench',
        'actual_joint_torque_RMS','actual_joint_torque_peak','actual_torque_rate_RMS','physical_Common_error','weld_residual_timeseries']
    write(OUT/'PHYSICAL_METRICS_STATUS.json',dict(status='NOT_RUN',reason='B1 failed; no autonomous support withdrawal or physical motion performed',
        values={k:None for k in metrics},frozen_execution_diagnostic_not_substitute=True))
    paths=list(Path(__file__).parent.glob('*.py'))
    for p in paths:ast.parse(p.read_text())
    for p in paths:
        dest=OUT/'source_snapshot'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    write(OUT/'SOURCE_HASHES.json',{str(p.relative_to(ROOT)):sha(p) for p in paths})
    write(OUT/'PROTECTION_SUMMARY.json',dict(files_checked=protected['count'],unchanged=not differences,differences=differences,
        new_source_directory='developsuit/g2b_n3',new_results_directory=str(OUT),G2A_source_and_historical_archives_modified=False))
    print(classification,{name:v['status'] for name,v in result.items()},'physical steps0; protection',len(differences),flush=True)


if __name__=='__main__':run()
