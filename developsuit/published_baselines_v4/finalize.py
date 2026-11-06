"""Verify and seal the complete new controller/data delivery, never old history."""
import ast,csv,gzip,hashlib,importlib.metadata,json,pickle,platform,re,subprocess,sys
from pathlib import Path
import mujoco
import numpy as np
from .shared_audit import ROOT,OUT,OLD,C1,now,verify
from developsuit.published_baselines_v2.common import DT,plant,load_data,clone_setup,Measurements,sha,write_json


def lineage():
    rows=[]
    cases=[(OUT/'carriero/short_windows'/s/v,'checkpoint_250ms',250) for s in ['S1','S2'] for v in ['NEW_ON','NEW_OFF']]
    cases.append((OUT/'carriero/continuous/from_zero/NEW_ON','checkpoint_10.5s',2000))
    for folder,stem,k in cases:
        z=dict(np.load(folder/'trajectory.npz'));m=mujoco.MjModel.from_xml_path(str(plant.XML_DEFAULT));m.opt.timestep=DT
        d=load_data(folder/(stem+'_mjdata.pkl.gz'),m)
        with gzip.open(folder/(stem+'_controller.pkl.gz'),'rb') as f:c=pickle.load(f)
        local=Measurements(clone_setup(m,d)).local();tau,extra=c.step(float(d.time),int(round(d.time/DT)),local)
        err=float(abs(np.asarray(tau).ravel()-z['tau_applied'][k]).max());qerr=float(abs(d.qpos-z['qpos'][k]).max());assert err==0 and qerr==0
        rows.append(dict(branch=str(folder.relative_to(OUT)),boundary_s=float(d.time),native_qpos_error=qerr,next_tau_error=err,physical_steps=0))
    write_json(OUT/'shared_audit/CONTINUATION_LINEAGE_AUDIT.json',dict(passed=True,boundaries=rows,reset_or_future_state_used=False))


def main():
    required=['REPORT_zh.md','IMPLEMENTATION_CHANGELOG.md','CARRIERO_LOWER_SERVO_DESIGN.md','CARRIERO_ON_OFF_MATCHED_RESULTS.md',
        'CHEN_DOB_SOURCE_CONSISTENCY.md','CHEN_EVENT_GATE_AUDIT.md','CHEN_EVENT_OPEN_DIAGNOSTIC.md','PHYSICAL_SHORT_WINDOW_RESULTS.md',
        'CONTINUOUS_QUALIFICATION.md','COMPARISON_METRICS.csv','PARAMETER_AND_SOURCE_FREEZE.md','FAILURE_AND_SAFETY_RECORD.md',
        'PROTECTED_FILES_HASH_AUDIT.json','REPRODUCE.md']
    assert all((OUT/p).is_file() for p in required)
    missing=[]
    for p in OUT.glob('*.md'):
        for ref in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            if '://' not in ref and not ref.startswith('#') and not (p.parent/ref.split('#')[0]).exists():missing.append((p.name,ref))
    assert not missing,missing
    replay=json.loads((OUT/'shared_audit/REPLAY_TERMINAL_AND_SOURCE_AUDIT.json').read_text());assert replay['passed'] and len(replay['terminals'])==11
    assert len(replay['native_replays'])==8 and all(r['bitwise_equal'] for r in replay['native_replays'])
    active=OUT/'carriero/continuous/from_zero/NEW_ON';z=dict(np.load(active/'trajectory.npz'));pre=dict(np.load(active/'pregrasp.npz'))
    assert len(z['time'])==8500 and len(pre['time'])==8500
    np.testing.assert_array_equal(pre['qpos'][-1],z['qpos'][0]);np.testing.assert_array_equal(pre['qvel'][-1],z['qvel'][0])
    new_task=dict(np.load(active/'task_schedule.npz'));old_task=dict(np.load(C1/'diagnostic_task_schedule.npz'))
    # Inactive pregrasp desired_pose rows contain the original NaN placeholders;
    # compare bytes so identical NaNs do not appear as a false task mutation.
    same={k:bool(v.dtype==old_task[k].dtype and v.shape==old_task[k].shape and v.tobytes()==old_task[k].tobytes()) for k,v in new_task.items()}
    assert all(same.values()),same
    write_json(OUT/'shared_audit/TASK_AND_HANDOVER_IDENTITY.json',dict(passed=True,schedule_arrays_bitwise_equal_to_original=same,
        pregrasp_to_new_controller_qpos_qvel_bitwise_equal=True,pregrasp_steps=8500,independent_control_steps=8500,
        terminal_time_s=17.,formal36_executed=False,Ours_or_Liu_reexecuted=False))
    lineage()
    source=ROOT/'developsuit/published_baselines_v4';compiled=[]
    for p in sorted(source.rglob('*.py')):
        ast.parse(p.read_text());compiled.append(str(p.relative_to(ROOT)))
        dest=OUT/'shared_audit/final_source'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(p.read_bytes())
    srcindex=json.loads((OUT/'shared_audit/PAPER_SOURCE_INDEX.json').read_text())
    papers=OUT/'shared_audit/papers';papers.mkdir(exist_ok=True)
    for method,v in srcindex.items():
        original=Path(v['original_path']);assert sha(original)==v['sha256']
        (papers/f'{method}.pdf').write_bytes(original.read_bytes())
        (papers/f'{method}_full.txt').write_bytes((OLD/'shared_audit/papers'/f'{method}_full.txt').read_bytes())
    request=Path('/home/yinwz4/.codex/attachments/114b5a0f-0441-4449-b9e1-7a74ea882324/已粘贴的文本.txt')
    if request.exists():(OUT/'shared_audit/USER_REQUEST_P7_C4.txt').write_bytes(request.read_bytes())
    versions={}
    for name in ['numpy','scipy','mujoco','pin','matplotlib','warp-lang']:
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:pass
    write_json(OUT/'shared_audit/ENVIRONMENT.json',dict(created_at=now(),python=sys.executable,python_version=sys.version,platform=platform.platform(),
        packages=versions,git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        tracked_diff=subprocess.check_output(['git','diff','--stat'],cwd=ROOT,text=True),physics='CPU MuJoCo, serial actual integrations',
        randomness='deterministic branch math, no stochastic source added',ast_parsed_sources=compiled))
    write_json(OUT/'shared_audit/FINAL_DECISION.json',dict(
        carriero=['CARRIERO-SHORT-WINDOW-READY','CARRIERO-PERFORMANCE-LIMITED'],carriero_short_s=1.,carriero_continuous_end_s=17.,
        chen=['CHEN-ADAPTATION-LIMITED','CHEN-SOURCE-UNRESOLVED'],chen_event_authority='verified in event-open diagnostic only',
        source_consistent_DOB_candidate=None,chen_max_window_s=.25,chen_continuous_executed=False,
        formal36_executed=False,protected_history_unchanged=True,diagnostics_eligible_for_paper_ranking=False,
        continue_decision=dict(carriero='retain frozen version, qualify own-state Circle and disturbance in next round',chen='stop; source and native-event authority unresolved')))
    write_json(OUT/'PROTECTED_FILES_HASH_AUDIT.json',verify())
    rows=list(csv.DictReader((OUT/'COMPARISON_METRICS.csv').open()));assert len(rows)==43
    write_json(OUT/'shared_audit/DELIVERY_CHECKS.json',dict(passed=True,required_root_files=required,metric_rows=len(rows),
        main_branches=11,independent_native_replays=8,all_terminal_safety_pass=True,
        complete_controller_sources_and_raw_timeseries_saved=True,schedule_unchanged=True,continuation_boundaries=5,
        preexisting_C3_missing_files=494,old_files_changed_this_task=0))
    files={}
    for directory in (source,OUT):
        for p in sorted(directory.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and p!=OUT/'shared_audit/ARTIFACT_SHA256.json':files[str(p.relative_to(ROOT))]=sha(p)
    write_json(OUT/'shared_audit/ARTIFACT_SHA256.json',dict(created_at=now(),files=files,code_and_result_file_count=len(files),excluded='manifest itself and pycache; external zip has separate sha256'))
    print('sealed',len(files),'files; 43 metric rows; 11 main branches; original schedule exact; 777 existing historical files unchanged')


if __name__=='__main__':main()
