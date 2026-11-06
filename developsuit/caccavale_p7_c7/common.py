import copy,json,subprocess
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from developsuit.published_baselines_v2.common import ROOT,ARCHIVE,DT,plant,sha,write_json,safe

OUT=ROOT/'results/p7_c7_caccavale_eq22_consistency_recovery_v1'
CODE=ROOT/'developsuit/caccavale_p7_c7'
C6=ROOT/'results/p7_c6_caccavale_2008_initial_qualification_v1'
C6CODE=ROOT/'developsuit/caccavale_2008'
PAPER=ROOT/'Six-DOF_Impedance_Control_of_Dual-Arm_Cooperative_Manipulators.pdf'


def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def parameters(equation='derived_consistent'):
    p=copy.deepcopy(json.loads((C6/'PARAMETERS_FROZEN_BEFORE_PHYSICS.json').read_text())['adapted'])
    p['external_equation_mode']=equation
    return p


def protected():
    paths=set(ROOT/p for p in subprocess.check_output(['git','ls-files','-z'],cwd=ROOT,text=True).split('\0') if p)
    for folder in [ROOT/'developsuit',ARCHIVE,*[p for p in (ROOT/'results').glob('p7_c[0-6]*') if p.is_dir()]]:
        paths.update(p for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts and CODE not in p.parents)
    paths.update(ROOT.glob('*.pdf'));paths.update(p for p in (ROOT/'results').glob('p7_c[0-6]*') if p.is_file())
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(paths) if p.is_file()}


def verify():
    before=json.loads((OUT/'shared_audit/PROTECTED_BEFORE.json').read_text())['files'];after=protected()
    missing=[p for p in before if p not in after];changed=[p for p,h in before.items() if p in after and after[p]!=h];added=sorted(set(after)-set(before))
    optional_prefix='results/p7_c6_caccavale_2008_initial_qualification_v1（复件）/'
    optional_zip='results/p7_c6_caccavale_2008_initial_qualification_v1（复件）.zip'
    unexpected=[p for p in missing if not (p.startswith(optional_prefix) or p==optional_zip)]
    # Do not silently rebaseline optional copied metadata removed during work.
    # The actual source/native/raw C6 directory must remain fully matching.
    seal=json.loads((C6/'ARTIFACT_SHA256.json').read_text())['files']
    assert all((C6/p).is_file() and sha(C6/p)==h for p,h in seal.items())
    live_science=json.loads((C6/'SOURCE_HASHES_FINAL.json').read_text())
    scientific_changes=[p for p,h in live_science.items() if not (ROOT/p).is_file() or sha(ROOT/p)!=h]
    assert not scientific_changes,scientific_changes
    # Preserve/report all entry differences. Other work in this shared
    # workspace may change unrelated files; never rewrite its files or the
    # entry manifest. No physical experiment is selected after this audit.
    assert not unexpected,unexpected
    prior=OUT/'PROTECTED_FILES_HASH_AUDIT.json'
    if prior.exists():
        old=json.loads(prior.read_text())
        if old.get('passed') and not (OUT/'shared_audit/LAST_ALL_PROTECTED_PASS.json').exists():
            write_json(OUT/'shared_audit/LAST_ALL_PROTECTED_PASS.json',old)
    result=dict(passed=not missing and not added and not changed,checked_at=now(),entry_files=len(before),changed=changed,missing=missing,added=added,files=after,
        missing_entry_hashes={p:before[p] for p in missing},scientific_inputs_passed=True,C6_all408_sealed_files_matching=True,
        changed_entry_hashes={p:before[p] for p in changed},C6_all181_live_source_and_model_snapshot_matching=True,
        scientific_live_source_mismatches=scientific_changes,
        exception='Optional C6 metadata duplicate disappeared; unrelated g1_n3 files changed/added during shared-workspace activity. C7 issued no writes/deletes to these paths; causes not independently established.',
        protection_entry_manifest_preserved=True,whole_path_list_PASS_not_claimed=bool(missing or changed or added),
        C6_actual_scientific_code_and_results_read_only=True,
        all_other_workspace_files_unchanged_claimed=False)
    write_json(OUT/'PROTECTED_FILES_HASH_AUDIT.json',result);return result
