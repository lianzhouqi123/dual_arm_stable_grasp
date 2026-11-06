"""P7-C4 frozen inputs, original sensor phase and source provenance."""
from __future__ import annotations
import json
import subprocess
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import mujoco
import numpy as np
from developsuit.published_baselines_v2.common import ROOT,DT,plant,sha,write_json,load_data,clone_setup,platform_support
from developsuit.published_baselines_v3.shared_audit import protected_files as before_C3

OUT=ROOT/'results/p7_c4_carriero_chen_targeted_recovery_v1'
OLD=ROOT/'results/p7_c3_carriero_chen_qualification_v1'
C1=ROOT/'results/p7_c1_published_baseline_physical_adaptation_v2'


def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def protected_files():
    found=before_C3()
    for folder in (ROOT/'developsuit/published_baselines_v3',OLD):
        for p in folder.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:found[str(p.relative_to(ROOT))]=sha(p)
    for p in (ROOT/'results').glob('p7_c[0-3]*.zip'):
        if p.is_file():found[str(p.relative_to(ROOT))]=sha(p)
    return dict(sorted(found.items()))


def freeze():
    path=OUT/'shared_audit/PROTECTED_FILES_BEFORE.json'
    if path.exists():return verify()
    previous=json.loads((OLD/'shared_audit/ARTIFACT_SHA256.json').read_text())
    absent=[rel for rel in previous['files'] if not (ROOT/rel).is_file()]
    changed=[rel for rel,h in previous['files'].items() if (ROOT/rel).is_file() and sha(ROOT/rel)!=h]
    assert not changed,changed
    # C3 full short-window directories were absent already when this task began.
    # Do not silently recreate historical raw data or overwrite the old seal.
    write_json(OUT/'shared_audit/C3_PREEXISTING_AVAILABILITY.json',dict(
        checked_at=now(),historical_manifest_entries=len(previous['files']),
        present_matching_count=len(previous['files'])-len(absent),preexisting_missing=absent,
        present_hash_mismatch=changed,zip_contains_full_short_windows=False,
        handling='preserve current history; use existing summaries/replay prefixes; new C4 native-event matched runs are new evidence, not restored C3 data'))
    assert before_C3()==json.loads((OLD/'shared_audit/PROTECTED_FILES_BEFORE.json').read_text())['files']
    write_json(path,dict(created_at=now(),git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                         files=protected_files(),includes='all previous protected inputs + V3 source/C3 result/native pickle/PDFs + C0-C3 zip archives'))
    return verify()


def verify():
    before=json.loads((OUT/'shared_audit/PROTECTED_FILES_BEFORE.json').read_text())
    after=protected_files();old=before['files']
    changed=[p for p in old if after.get(p)!=old[p]];added=sorted(set(after)-set(old))
    assert not changed and not added,(changed,added)
    return dict(passed=True,checked_at=now(),protected_file_count=len(old),changed=changed,added=added,files=after)


def main():
    protected=freeze();write_json(OUT/'PROTECTED_FILES_HASH_AUDIT.json',protected)
    prior=json.loads((OLD/'shared_audit/SUSPENDED_SNAPSHOT_AUDIT.json').read_text())
    states={}
    for name in ('S1','S2'):
        model=mujoco.MjModel.from_xml_path(str(plant.XML_DEFAULT));model.opt.timestep=DT
        data=load_data(C1/f'{name}_full_mjdata.pkl.gz',model);setup=clone_setup(model,data)
        saved=dict(np.load(C1/f'{name}_mechanical_state.npz'))
        exact={key:bool(np.array_equal(getattr(data,key),saved[key])) for key in ('qpos','qvel','ctrl','qacc_warmstart','eq_active','sensordata')}
        support=platform_support(setup)
        assert all(exact.values()) and support['support_normal_N']==0 and support['support_normal_impulse_Ns']==0
        assert data.eq_active[setup['equality_ids']].all()
        states[name]=dict(time_s=float(data.time),source_sha256=sha(C1/f'{name}_full_mjdata.pkl.gz'),
            exact_native_restore=exact,support=support,both_weld_active=True,physical_dt_s=float(model.opt.timestep),
            initial_sensor_phase='raw F/T and geometry cached t-1ms; no initial mj_forward; nominal compensation t',
            prior100ms=prior['states'][name],Ours_controller_state_used=False,source_is_diagnostic_only=True)
    write_json(OUT/'shared_audit/SUSPENDED_SNAPSHOT_AUDIT.json',dict(passed=True,states=states))
    paper_source=json.loads((OLD/'shared_audit/papers/SOURCE_INDEX.json').read_text())
    for item in paper_source.values():assert sha(item['original_path'])==item['sha256']
    write_json(OUT/'shared_audit/PAPER_SOURCE_INDEX.json',paper_source)
    write_json(OUT/'shared_audit/FROZEN_SHARED_INPUTS.json',dict(
        snapshot_schedule=dict(path=str((C1/'diagnostic_task_schedule.npz').relative_to(ROOT)),sha256=sha(C1/'diagnostic_task_schedule.npz')),
        model=dict(path=str(plant.XML_DEFAULT.relative_to(ROOT)),sha256=sha(plant.XML_DEFAULT)),
        calibration=dict(path='configs/rbf_v3_grasp_calibration.json',sha256=sha(ROOT/'configs/rbf_v3_grasp_calibration.json')),
        formal_metrics=dict(path='developsuit/published_baselines_v2/summarize.py',sha256=sha(ROOT/'developsuit/published_baselines_v2/summarize.py')),
        physical_dt_s=DT,strict_request_reject_Nm=80.,Ours_reexecuted=False,Liu_reexecuted=False))
    print(json.dumps(dict(passed=True,protected_files=protected['protected_file_count'],snapshot_names=list(states))))


if __name__=='__main__':main()
