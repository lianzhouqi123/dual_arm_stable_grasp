"""New output/provenance only. All previous controllers/results stay read-only."""
import json,subprocess
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from developsuit.published_baselines_v2.common import ROOT,ARCHIVE,DT,plant,sha,write_json,safe

OUT=ROOT/'results/p7_c6_caccavale_2008_initial_qualification_v1'
CODE=ROOT/'developsuit/caccavale_2008'
INPUT=ROOT/'results/p7_c1_published_baseline_physical_adaptation_v2'
PAPER=ROOT/'Six-DOF_Impedance_Control_of_Dual-Arm_Cooperative_Manipulators.pdf'


def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def protected():
    paths=set(ROOT/p for p in subprocess.check_output(['git','ls-files','-z'],cwd=ROOT,text=True).split('\0') if p)
    for folder in [ROOT/'developsuit',ARCHIVE,*[p for p in (ROOT/'results').glob('p7_c[0-5]*') if p.is_dir()]]:
        paths.update(p for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts and CODE not in p.parents)
    paths.update(ROOT.glob('*.pdf'))
    paths.update(p for p in (ROOT/'results').glob('p7_c[0-5]*') if p.is_file())
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(paths) if p.is_file()}


def verify():
    before=json.loads((OUT/'shared_audit/PROTECTED_BEFORE.json').read_text())['files'];after=protected()
    changed=[p for p,h in before.items() if after.get(p)!=h];added=sorted(set(after)-set(before))
    assert not changed,(changed,added)
    result=dict(passed=True,checked_at=now(),entry_files=len(before),changed=changed,added=added,files=after,
        scope='all existing prior baseline code/results/ZIPs, frozen Ours, tracked files and root PDFs; C6 own new files excluded',
        previous_C5_optional_ZIP_gap_not_recreated=True)
    write_json(OUT/'PROTECTED_FILES_HASH_AUDIT.json',result);return result
