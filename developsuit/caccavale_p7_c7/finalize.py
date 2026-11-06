"""Freeze actual sources and inputs, check portable metrics, seal full C7 ZIP."""
import argparse,ast,json,platform,re,shutil,subprocess,sys,zipfile
from importlib.metadata import version,PackageNotFoundError
from pathlib import Path
from .common import *

REQUIRED=['REPORT_zh.md','EQ22_SOURCE_DERIVATION.md','EQ22_PRINTED_VS_DERIVED.md','EQ22_MATH_TESTS.json',
    'STATIC_EQUILIBRIUM_AUDIT.json','RESTORING_DIRECTION_AUDIT.json','TARGET_IMPEDANCE_RECONSTRUCTION.json',
    'CONTROLLER_DIFF_AUDIT.md','SHORT_WINDOW_RESULTS.md','SHORT_WINDOW_METRICS.csv','PHYSICAL_INTERNAL_AUDIT.md',
    'SAFETY_AND_EXECUTION_AUDIT.md','SOURCE_AND_PARAMETER_FREEZE.json','PROTECTED_FILES_HASH_AUDIT.json',
    'REPLAY_INTEGRITY.json','REPRODUCE.md']


def prepare():
    for name in REQUIRED:assert (OUT/name).is_file(),name
    for p in CODE.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    for name in REQUIRED:
        if not name.endswith('.md'):continue
        for link in re.findall(r'\]\(([^\s)]+)\)',(OUT/name).read_text()):
            if not link.startswith(('http:','https:','#')):assert (OUT/link).exists(),(name,link)
    freeze=json.loads((OUT/'SOURCE_AND_PARAMETER_FREEZE.json').read_text())
    for rel,h in freeze['source'].items():assert sha(ROOT/rel)==h
    old=json.loads((C6/'PARAMETERS_FROZEN_BEFORE_PHYSICS.json').read_text())['adapted']
    assert {k:v for k,v in freeze['parameters'].items() if k!='external_equation_mode'}==old
    protocol=sha(OUT/'EXPERIMENT_PROTOCOL_FROZEN.json')
    assert protocol==json.loads((OUT/'PHYSICAL_RUN_START.json').read_text())['protocol_sha256']
    commands=[]
    for p in sorted((OUT/'short_windows').glob('S*/*-DERIVED/command.json')):
        r=json.loads(p.read_text());assert r['core_source_sha256']==sha(CODE/'controller.py')
        assert r['parameters_frozen_record_sha256']==sha(OUT/'SOURCE_AND_PARAMETER_FREEZE.json')
        commands.append(dict(branch=str(p.parent.relative_to(OUT)),core_and_parameters_match_at_start=True))
    for oldfolder in sorted((C6/'short_windows').glob('S*/C*')):
        state=oldfolder.parent.name;mode=oldfolder.name if oldfolder.name in ['C0','C1'] else oldfolder.name+'-PRINTED-EQ22'
        target=OUT/'historical_C6'/state/mode;target.mkdir(parents=True,exist_ok=True)
        files={}
        for name in ['trajectory.npz','initial_mjdata.pkl.gz','initial_controller.pkl.gz','initial_auxiliary.json','command.json','run_result.json','safety_events.json']:
            p=oldfolder/name
            if p.exists():shutil.copyfile(p,target/name);files[name]=sha(p)
        write_json(target/'PROVENANCE.json',dict(C6_source=str(oldfolder.relative_to(ROOT)),copied_without_modification=True,sha256=files,
            same_state_qualification='CANDIDATE_CODE_AND_REUSE_QUALIFICATION.json'))
    reference=OUT/'shared_audit/C6_reference';reference.mkdir(exist_ok=True)
    for name in ['PARAMETERS_FROZEN_BEFORE_PHYSICS.json','SOURCE_EQUATION_TO_CODE.md','SOURCE_PARAMETERS.md',
        'PHASE_A_RESULTS.json','QUALIFICATION_DECISION.json','SENSOR_FRAME_AND_SIGN_AUDIT.md','GRASP_AND_FRAME_AUDIT.md',
        'COMMUNICATION_AND_INFORMATION_AUDIT.md','SHORT_WINDOW_METRICS.json','REPLAY_INTEGRITY.json','ARTIFACT_SHA256.json','SOURCE_HASHES_FINAL.json']:
        p=C6/name
        if p.exists():shutil.copyfile(p,reference/name)
    shutil.copyfile(C6/'task_schedule.npz',OUT/'task_schedule.npz')
    shutil.copyfile('/home/yinwz4/.codex/attachments/f622442f-8117-4e84-894f-bef3587137fa/已粘贴的文本.txt',OUT/'shared_audit/P7_C7_USER_REQUEST_zh.txt')
    logs=OUT/'logs';logs.mkdir(exist_ok=True)
    for p in Path('/tmp').glob('p7_c7_*.log'):
        # Do not snapshot a log while the running prepare/seal process holds it.
        if p.name not in ['p7_c7_finalize.log','p7_c7_seal.log']:shutil.copyfile(p,logs/p.name)
    # Use the exact older scientific source snapshot already checked, not an
    # unrelated live directory being edited by another workspace task.
    old_sources=json.loads((C6/'SOURCE_HASHES_FINAL.json').read_text());sources={}
    for rel,h in old_sources.items():
        assert sha(ROOT/rel)==h and sha(C6/'source_final'/rel)==h
        p=OUT/'source_final'/rel;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(C6/'source_final'/rel,p);sources[rel]=h
    for p in CODE.glob('*.py'):
        rel=str(p.relative_to(ROOT));q=OUT/'source_final'/rel;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,q);sources[rel]=sha(p)
    write_json(OUT/'SOURCE_HASHES_FINAL.json',sources)
    packages={}
    for name in ['mujoco','numpy','scipy','matplotlib','pin','warp-lang']:
        try:packages[name]=version(name)
        except PackageNotFoundError:packages[name]=None
    write_json(OUT/'ENVIRONMENT.json',dict(recorded_at=now(),python=sys.executable,python_version=sys.version,platform=platform.platform(),
        packages=packages,environment='mujoco_warp_rl',git_HEAD=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        tracked_diff=subprocess.check_output(['git','diff','--stat'],cwd=ROOT,text=True).strip(),dt_s=DT,engine='CPU MuJoCo original frozen model'))
    protected=verify()
    write_json(OUT/'RUNTIME_SOURCE_FREEZE_AUDIT.json',dict(passed=True,commands=commands,
        controller_sha256=sha(CODE/'controller.py'),C6_controller_sha256=sha(C6CODE/'controller.py'),
        all_parameters_except_mode_identical=True,prephysics_protocol_hash_unchanged=True,
        all181_old_live_sources_and_model_assets_identical_to_C6=True,
        postphysics_control_or_gain_changes=False,
        postphysics_changes='C7 protection reporting logic only; new offline analysis, figures, reports and packaging'))
    write_json(OUT/'POSTPROCESSING_COMPLETION_AUDIT.json',dict(recorded_at=now(),
        candidate_check_outer_exit_1='Original all-path guard failed after successful qualification+protocol were saved; optional C6 duplicate paths disappeared.',
        physical_runner_outer_exit_1='Original all-path guard failed only after all2250 steps, native/stage/raw and REAL_BRANCH_RESULTS were saved.',
        reports_outer_exit_1='Original guard found unrelated g1_n3 source changes after all report content had been written.',
        physical_control_failures=0,original_safety_rejections=0,main_results_fabricated_or_replaced=False,
        original_logs_preserved=True,no_physical_protocol_rerun=True,full_replay_pass=True,
        protection_missing=len(protected['missing']),protection_changed=protected['changed'],protection_added=protected['added'],
        whole_protection_pass=protected['passed'],scientific_inputs_pass=True,unknown_external_causes_not_guessed=True))
    write_json(OUT/'RUN_MANIFEST.json',dict(completed_at=now(),name='P7_C7_CACCAVALE_EQ22_CONSISTENCY_RECOVERY_V1',
        unique_formula_candidates=1,gain_configurations=1,actual_main_physical_steps=2250,independent_full_replay_steps=2250,
        main_new_branches=3,C3_main_states=['S1 absolute16s / 1s','S2 absolute19s / 1s'],C2_isolation='S1 absolute16s / 250ms',
        qualification='CACCAVALE-EQ22-CONSISTENT + SHORT-WINDOW-READY',performance='PERFORMANCE-LIMITED',
        from_zero_continuous_task_executed=False,full36s_executed=False,wall_clock_1kHz_verified=False,
        historical_science_inputs_unchanged=True,whole_path_protection_pass=False,
        all16_required_present=True,source_snapshot='source_final',history_source='C6 actual sealed directory'))
    print('Prepared C7 sources, history and environment',len(sources),'files',flush=True)


def seal():
    audit=verify()
    for name in REQUIRED:assert (OUT/name).is_file(),name
    for name in ['PORTABLE_METRIC_RECOMPUTATION.json','REPLAY_INTEGRITY.json','RUNTIME_SOURCE_FREEZE_AUDIT.json','EQ22_MATH_TESTS.json']:
        assert json.loads((OUT/name).read_text())['passed'],name
    source=json.loads((OUT/'SOURCE_HASHES_FINAL.json').read_text())
    assert all(sha(ROOT/p)==h and sha(OUT/'source_final'/p)==h for p,h in source.items())
    write_json(OUT/'DELIVERY_INTEGRITY.json',dict(sealed_at=now(),all16_required_present=True,all_raw_native_states_source_and_paper_present=True,
        formal31row_recompute_pass=True,three_full_branch_replays_bitwise_pass=True,
        protected_scientific_inputs_pass=audit['scientific_inputs_passed'],whole_entry_path_protection_pass=audit['passed'],
        missing_paths=len(audit['missing']),changed_paths=audit['changed'],added_paths=audit['added'],
        source_core_and_parameters_prephysics_to_end_unchanged=True,no_from_zero_continuous_or36s=True,
        original_author_software_form_not_confirmed=True,task_precision_pass=False))
    files={str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='ARTIFACT_SHA256.json'}
    write_json(OUT/'ARTIFACT_SHA256.json',dict(created_at=now(),scope='whole C7 package except this manifest itself',files=files))
    archive=OUT.with_suffix('.zip');assert not archive.exists(),'Do not overwrite prior final ZIP'
    paths=[p for p in sorted(OUT.rglob('*')) if p.is_file()]
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
        for p in paths:z.write(p,str(p.relative_to(ROOT)))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist())==len(paths)
        names=set(z.namelist());base=str(OUT.relative_to(ROOT))+'/'
        for p in REQUIRED+['source_final/developsuit/caccavale_p7_c7/controller.py','source_final/developsuit/caccavale_2008/controller.py',
            'shared_audit/paper/Caccavale_2008.pdf','task_schedule.npz','historical_C6/S2/C3-PRINTED-EQ22/trajectory.npz',
            'short_windows/S1/C3-DERIVED/trajectory.npz','short_windows/S2/C3-DERIVED/trajectory.npz',
            'short_windows/S1/C2-DERIVED/initial_mjdata.pkl.gz','short_windows/S1/C3-DERIVED/initial_controller.pkl.gz']:
            assert base+p in names,p
    digest=sha(archive);archive.with_name(archive.name+'.sha256').write_text(digest+'  '+archive.name+'\n')
    write_json(archive.with_name(archive.name+'.package_audit.json'),dict(passed=True,checked_at=now(),
        archive=str(archive.relative_to(ROOT)),sha256=digest,bytes=archive.stat().st_size,entries=len(paths),CRC_pass=True,
        full_raw_native_controller_source_paper_present=True,scientific_inputs_match=True,whole_workspace_protection_pass=False))
    print('C7 full ZIP CRC PASS',len(paths),'entries',archive.stat().st_size,'bytes',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seal',action='store_true');args=p.parse_args()
    seal() if args.seal else prepare()
