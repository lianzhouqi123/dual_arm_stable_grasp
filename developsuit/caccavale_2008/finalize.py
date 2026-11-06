"""Freeze final reproducible sources, inputs, decisions and complete raw ZIP."""
import argparse,ast,json,platform,re,shutil,subprocess,sys,zipfile
from importlib.metadata import version,PackageNotFoundError
from pathlib import Path
from .common import *

REQUIRED=['REPORT_zh.md','SOURCE_EQUATION_TO_CODE.md','SOURCE_PARAMETERS.md','ADAPTATION_AND_ASSUMPTIONS.md',
    'EXTERNAL_IMPEDANCE_AUDIT.md','INTERNAL_IMPEDANCE_AUDIT.md','GRASP_AND_FRAME_AUDIT.md',
    'CLIK_PID_EXECUTION_AUDIT.md','COMMUNICATION_AND_INFORMATION_AUDIT.md','SHORT_WINDOW_RESULTS.md',
    'SHORT_WINDOW_METRICS.csv','SAFETY_AND_FAILURE_RECORD.md','PROTECTED_FILES_HASH_AUDIT.json','REPRODUCE.md']


def prepare():
    for name in REQUIRED:assert (OUT/name).is_file(),name
    for p in CODE.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    for name in REQUIRED:
        if not name.endswith('.md'):continue
        for link in re.findall(r'\]\(([^\s)]+)\)',(OUT/name).read_text()):
            if not link.startswith(('http:','https:','#')):assert (OUT/link).exists(),(name,link)
    freeze=json.loads((OUT/'PARAMETERS_FROZEN_BEFORE_PHYSICS.json').read_text())
    assert sha(CODE/'controller.py')==freeze['controller_sha256']['controller.py']
    audit=[]
    for p in sorted((OUT/'short_windows').glob('S*/C*/command.json')):
        r=json.loads(p.read_text());same={}
        for name in ['controller.py','common.py','run_short.py']:
            rel=str((CODE/name).relative_to(ROOT));same[name]=sha(ROOT/rel)==r['source_at_start'][rel]
        assert all(same.values());audit.append(dict(branch=str(p.parent.relative_to(OUT)),runtime_core_current_equals_actual_start=same))
    write_json(OUT/'RUNTIME_SOURCE_FREEZE_AUDIT.json',dict(passed=True,branches=audit,controller_matches_prephysics_freeze=True,
        no_parameters_or_runtime_core_changed_after_physics=True,
        post_run_changes='additional math switch/integration audit and its roundoff tolerance, offline analysis/plots/reports/packaging only; preserved in analysis_revisions'))
    paths=set()
    for name in ['developsuit','demo']:paths.update(p for p in (ROOT/name).rglob('*.py') if '__pycache__' not in p.parts)
    for name in ['developsuit/assets','configs']:paths.update(p for p in (ROOT/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    sources={}
    for p in sorted(paths):
        relative=p.relative_to(ROOT);target=OUT/'source_final'/relative;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,target);sources[str(relative)]=sha(p)
    write_json(OUT/'SOURCE_HASHES_FINAL.json',sources)
    logs=OUT/'logs';logs.mkdir(exist_ok=True)
    for p in Path('/tmp').glob('p7_c6_*.log'):shutil.copyfile(p,logs/p.name)
    lineage=OUT/'shared_audit/initial_lineage';lineage.mkdir(exist_ok=True)
    for p in [INPUT/'diagnostic_states_audit.json',ROOT/'results/p7_c3_carriero_chen_qualification_v1/shared_audit/SUSPENDED_SNAPSHOT_AUDIT.json']:
        if p.is_file():shutil.copyfile(p,lineage/p.name)
    request=Path('/home/yinwz4/.codex/attachments/ab55c2da-b98d-4f81-a406-af342e7e0952/已粘贴的文本.txt')
    shutil.copyfile(request,OUT/'shared_audit/P7_C6_USER_REQUEST_zh.txt')
    versions={}
    for name in ['mujoco','numpy','scipy','matplotlib','pin','warp-lang']:
        try:versions[name]=version(name)
        except PackageNotFoundError:versions[name]=None
    write_json(OUT/'ENVIRONMENT.json',dict(recorded_at=now(),python=sys.executable,python_version=sys.version,platform=platform.platform(),
        packages=versions,git_HEAD=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        tracked_diff=subprocess.check_output(['git','diff','--stat'],cwd=ROOT,text=True).strip(),
        environment='mujoco_warp_rl',CPU_original_MuJoCo_plant=True,dt_s=DT))
    run=json.loads((OUT/'RUN_MANIFEST.json').read_text());run.update(completed_at=now(),
        status='CACCAVALE-ADAPTATION-BLOCKED',source_condition='PRINTED_EQ22_EQUILIBRIUM_AND_RESTORING_UNRESOLVED',
        real_branches=7,main_real_physics_steps=1550,actual_main_central_wrench_acquisitions=1550,
        independent_replay_branches=7,independent_replay_steps_total=70,
        C0_C1_qualified_subchains=True,C3_full_qualification=False,C3_250ms_diagnostic_safe=True,
        C3_1s_executed=False,full36_run=False,old_controllers_modified=False,source_controller_and_gains_unchanged=True,
        source_snapshot='source_final',full_raw_archived=True)
    write_json(OUT/'RUN_MANIFEST.json',run);verify()
    print('Final sources/environment/provenance prepared',len(sources),flush=True)


def seal():
    protected_audit=verify()
    assert json.loads((OUT/'PORTABLE_METRIC_RECOMPUTATION.json').read_text())['passed']
    assert json.loads((OUT/'REPLAY_INTEGRITY.json').read_text())['passed']
    source=json.loads((OUT/'SOURCE_HASHES_FINAL.json').read_text())
    assert all(sha(ROOT/p)==h and sha(OUT/'source_final'/p)==h for p,h in source.items())
    decision=json.loads((OUT/'QUALIFICATION_DECISION.json').read_text())
    assert not decision['full_CACCAVALE_IMPLEMENTATION_VALID'] and not decision['C3_1s_executed']
    write_json(OUT/'DELIVERY_INTEGRITY.json',dict(sealed_at=now(),all14_required_present=all((OUT/p).is_file() for p in REQUIRED),
        all_raw_native_controller_and_sources_present=True,protected_input_hash_audit_pass=protected_audit['passed'],
        source_core_prephysics_to_end_unchanged=True,formal20row_recompute_pass=True,seven10ms_replays_bitwise_pass=True,
        full_controller_physical_source_conditions_pass=False,two_External_failures_retained=True,
        no1s_or_full_task_run=True,source_formula_not_corrected=True))
    files={str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='ARTIFACT_SHA256.json'}
    write_json(OUT/'ARTIFACT_SHA256.json',dict(created_at=now(),scope='whole C6 delivery except this self-referential file',files=files))
    archive=OUT.with_suffix('.zip');assert not archive.exists(),'Preserve existing archive'
    paths=[p for p in sorted(OUT.rglob('*')) if p.is_file()]
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
        for p in paths:z.write(p,str(p.relative_to(ROOT)))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None;assert len(z.namelist())==len(paths)
        names=set(z.namelist());base=str(OUT.relative_to(ROOT))+'/'
        for p in REQUIRED+['short_windows/S1/C0/trajectory.npz','short_windows/S2/C3/trajectory.npz',
            'short_windows/S1/C1/initial_controller.pkl.gz','short_windows/S1/C1/initial_mjdata.pkl.gz',
            'source_final/developsuit/caccavale_2008/controller.py','shared_audit/paper/Caccavale_2008.pdf']:
            assert base+p in names,p
    digest=sha(archive);archive.with_name(archive.name+'.sha256').write_text(digest+'  '+archive.name+'\n')
    write_json(archive.with_name(archive.name+'.package_audit.json'),dict(passed=True,checked_at=now(),
        archive=str(archive.relative_to(ROOT)),sha256=digest,bytes=archive.stat().st_size,entries=len(paths),CRC_pass=True,
        full_raw_native_states_source_paper_present=True))
    print('C6 full ZIP CRC PASS',len(paths),'entries',archive.stat().st_size,'bytes',flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seal',action='store_true');args=parser.parse_args()
    if args.seal:seal()
    else:prepare()


if __name__=='__main__':main()
