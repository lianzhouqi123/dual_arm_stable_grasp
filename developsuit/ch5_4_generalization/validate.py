"""Independent full-rate RAW verification, file readability, and delivery hashes."""
import csv
import hashlib
import re
import shutil
from pathlib import Path
import numpy as np
from PIL import Image
from .configuration import *
from .evaluate import load,recompute_internal,metrics,printable,COLUMNS,KEYS
from .disturbance import generate


def validate(out):
    checks={}; details={}; recalculated=[]
    def check(name,condition,detail=None):
        checks[name]=bool(condition)
        if detail is not None: details[name]=safe(detail)
    frozen=read(out/'CONFIG_FROZEN.json'); hashes=read(out/'SOURCE_HASHES.json')
    scenario=frozen['scenario']; plan=scenario_plan(scenario); windows=scenario_windows(scenario)
    from . import evaluate as evaluate_module
    evaluate_module.WINDOWS=windows
    check('frozen_control_byte_equal',sha(out/'inputs/FROZEN_CONFIG.json')==hashes['frozen_control_sha256'])
    check('runtime_uses_snapshot_fix','scratch_mjdata_mj_kinematics_comPos' in (ROOT/'developsuit/g2g2_a4_n_arm/runtime.py').read_text() and 'def kinematic_snapshot' in (ROOT/'developsuit/g2b_n3/runtime.py').read_text())
    check('frozen_controller_unchanged',read(out/'inputs/FROZEN_CONFIG.json')==frozen['frozen_controller'])
    protected={name:digest for name,digest in hashes['protected_before'].items()
               if not name.startswith('developsuit/ch5_4_generalization/') and
               name!='demo/demo_ch5_4_generalization.py' and not unrelated_experiment_source(name)}
    bad=[name for name,digest in protected.items()
         if not (ROOT/name).exists() or
         (sha(ROOT/name)!=digest and not frozen_source_semantically_equal(name,ROOT/name,out/'source_snapshot'/name))]
    check('existing_sources_and_historical_RAW_unchanged',not bad,bad)
    bad_inputs=[name for name,digest in hashes['historical_inputs'].items() if sha(ROOT/name)!=digest]
    check('historical_inputs_unchanged',not bad_inputs,bad_inputs)
    changed_assets=[name for name,digest in hashes.get('referenced_model_assets',{}).items() if sha(ROOT/name)!=digest]
    check('referenced_model_meshes_unchanged',not changed_assets,changed_assets)
    seedrecord=read(out/'RANDOM_SEEDS.json'); shared={}; last_corr=None
    for case,(label,display,n) in CASES.items():
        path=raw_path(out,case); statuspath=out/'logs'/f'{case}_STATUS.json'
        check(case+'_raw_exists',path.exists())
        if not path.exists(): continue
        raw=load(path); status=read(statuspath); z=load(out/'disturbances'/f'{case}_DISTURBANCE.npz')
        noise_lo,noise_hi=plan['disturbance_window_ticks']
        replay=generate(n,count=noise_hi-noise_lo,start_s=noise_lo*DT)
        check(case+'_external_sequence_replay_bitwise',all(np.array_equal(z[k],v) for k,v in replay.items()))
        check(case+'_external_sequence_hash',sha(out/'disturbances'/f'{case}_DISTURBANCE.npz')==seedrecord['streams'][case]['sha256'])
        check(case+'_cutoff_10Hz',float(z['cutoff_Hz'])==10 and abs(20*np.log10(abs(__import__('scipy.signal',fromlist=['sosfreqz']).sosfreqz(z['filter_sos'],worN=[10],fs=1000)[1][0]))+3.01029995664)<1e-9)
        std=np.std(z['filtered'][:,:,:3],axis=0)
        check(case+'_filtered_translation_std_10mm',np.max(abs(std-.01))<1e-14,std)
        check(case+'_robot_streams_distinct',all(not np.array_equal(z['raw_white'][:,i],z['raw_white'][:,j]) for i in range(n) for j in range(i)))
        corr=z['translation_robot_correlation'];off=corr[:,~np.eye(n,dtype=bool)]
        check(case+'_independent_seed_children',len({tuple(v) for v in z['phase_stream_spawn_keys']})==n,dict(correlations=corr,max_abs_empirical_correlation=float(np.max(abs(off)))))
        for i in range(n):
            if i in shared: check(f'{case}_robot{i}_shared_input',np.array_equal(shared[i],z['injected'][:,i]))
            else: shared[i]=z['injected'][:,i].copy()
        count=len(raw['time']);ticks=raw['task_tick']; expected_count=plan['stop_tick']-START
        complete=count==expected_count and status['completed'] and status['physical_steps']==expected_count
        check(case+f'_full_{expected_count}_physical_steps',complete,status)
        check(case+'_canonical_time',np.array_equal(ticks,np.arange(START,START+count)) and np.max(abs(raw['time']-ticks*DT))<1e-12)
        ledger=load(out/'raw'/f'{case}_STEP_LEDGER.npz')['times']
        check(case+'_actual_step_ledger',len(ledger)==status['physical_steps'] and np.max(abs(np.diff(ledger,axis=1)-DT))<1e-9)
        for phase,(lo,hi) in windows.items(): check(case+'_'+phase+'_window_samples',int(np.sum((ticks>=lo)&(ticks<hi)))==hi-lo)
        internal,diag=recompute_internal(raw)
        check(case+'_internal_shape',internal.shape==(count,n,6))
        check(case+'_physical_internal_projection',diag['G_geometry_error']<1e-12 and diag['nullspace_residual']<1e-8 and diag['idempotency_error']<1e-12 and diag['saved_internal_error']<1e-9 and diag['saved_common_error']<1e-9 and diag['minimum_rank']==6 and diag['pinv_convention_error']<1e-12,diag)
        geom=kinematic_replay(out,case,raw)
        check(case+'_independent_native_geometry_replay',geom['max_position_error_m']<1e-12 and geom['max_rotation_matrix_error']<1e-12 and geom['max_COM_error_m']<1e-12,geom)
        check(case+'_unit_payload_quaternions',max(np.max(abs(np.linalg.norm(raw['payload_quat'],axis=1)-1)),np.max(abs(np.linalg.norm(raw['payload_quat_des'],axis=1)-1)))<1e-10)
        check(case+'_observer_geometry_phase_alignment',np.max(abs(raw['eef_pose_world'][:,:,:3]-raw['eef_from_packet']))<1e-12 and np.max(abs(raw['observer_sample_time']-raw['native_time'][:,None]))<1e-9)
        calculated=metrics(raw,case,internal);recalculated+=calculated['main']
        # Check all numeric auxiliary rows independently against the regenerated JSON.
        saved=read(out/'validation/RECOMPUTED_METRICS.json')
        for key in ('main','perarm','actuation','validity'):
            expected=[r for r in saved[key] if r['case']==case]; current=calculated[key]
            ok=len(expected)==len(current)
            for a,b in zip(expected,current):
                for field,value in b.items():
                    if isinstance(value,(float,int,np.number)) and not isinstance(value,(bool,np.bool_)):
                        ok=ok and np.isclose(value,a[field],rtol=1e-12,atol=1e-10)
                    else: ok=ok and a[field]==value
            check(case+'_independently_recomputed_'+key,ok)
        tau=raw['applied_torque']; rate=np.diff(tau,axis=0)/DT
        check(case+'_applied_torque_readback',np.max(abs(tau-raw['actuator_ctrl_readback']))<1e-12 and np.max(abs(tau-raw['actuator_qfrc_readback']))<1e-12)
        check(case+'_applied_rate_from_actual_sequence',np.max(abs(rate-raw['applied_torque_rate'][1:]))<1e-9)
        check(case+'_finite_weld_solver',raw['finite'].all() and raw['weld_active'].all() and np.all(raw['weld_constraint_rows']==6) and not np.any(raw['solver_warning_count']))
        check(case+'_original_torque_protections',not np.any(raw['requested_hard_limit']) and np.max(abs(tau))<80 and not np.any(raw['applied_saturation']),dict(max_requested=float(np.max(abs(raw['requested_torque']))),max_applied=float(np.max(abs(tau)))))
        check(case+'_command_decomposition',np.max(abs(raw['torque_decomposition_error']))<1e-9 and np.max(abs(raw['command_reconstruction_error']))<1e-9)
        check(case+'_forbidden_controller_paths_off',all(not np.any(raw[k]) for k in ('old_REF1_delta','old_Common_projection_delta','internal_JTF_torque','LF_torque')))
        expected=np.zeros_like(raw['disturbance_applied_reference']);mask=(ticks>=noise_lo)&(ticks<noise_hi);expected[mask]=z['injected'][ticks[mask]-noise_lo]
        check(case+'_no_old_disturbance_overlay',np.array_equal(expected,raw['disturbance_applied_reference']))
        init=read(out/'validation'/f'{case}_INITIALIZATION.json'); k=np.array(init['mount_stiffness'])
        check(case+'_physical_disturbance_interface',np.max(abs(k[None]*expected-raw['disturbance_applied_generalized_force']))<1e-10 and bool(mask.any()) and np.max(abs(raw['base_mount_qpos'][mask,:,:3]))>1e-5)
        check(case+'_initial_frozen_config',init['exact_archive_state'] and init['frozen_config_equal'] and init['n']==n)
        generated = hashes.get('generated_inputs', {})
        check(case+'_generated_inset_inputs',
              all(sha(out/'inputs'/label/name)==generated[f'{label}/{name}']
                  for name in ('ARCHIVED_INITIAL.pkl.gz','model.xml','TASK_SCHEDULE.npz','INPUT_PROVENANCE.json')))
        provenance=read(out/'inputs'/label/'INPUT_PROVENANCE.json')
        check(case+'_grasp_radius_230mm',abs(float(provenance['grasp_radius_m'])-GRASP_RADIUS_M)<1e-12)
        check(case+'_grasp_weld_rebuilt_without_preparation',provenance['physical_preparation_steps']==0)
        phase_ids={'Circle':6,'Disturbance':8}
        for phase,(lo,hi) in windows.items():
            check(case+'_'+phase+'_phase_labels',np.all(raw['phase'][(ticks>=lo)&(ticks<hi)]==phase_ids[phase]))
        if case=='G2': check('G2_axis_120_geometry',np.max(abs(np.array(init['axis_angles_deg'])-[0,120,240]))<1e-8)
        if case=='G4': check('G4_axis_90_geometry',np.max(abs(np.array(init['axis_angles_deg'])-[0,90,180,270]))<1e-8)
        check(case+'_raw_schema_hash',read(out/'raw'/f'{case}_SCHEMA.json')['raw_sha256']==sha(path))
        del raw
    # Verify all three manuscript formats against independently recalculated rounded numbers.
    target=[printable(r) for r in recalculated]
    with (out/'tables/TABLE_5_4_GENERALIZATION.csv').open(newline='') as f: csvrows=list(csv.reader(f))
    md=(out/'tables/TABLE_5_4_GENERALIZATION.md').read_text();mdrows=[line.strip('|').split('|') for line in md.splitlines() if line.startswith('|')][2:]
    tex=(out/'tables/TABLE_5_4_GENERALIZATION.tex').read_text();texrows=[line.removesuffix(' \\\\').split(' & ') for line in tex.splitlines() if line.startswith(tuple(v[1]+' &' for v in CASES.values()))]
    check('paper_exactly_expected_rows',len(target)==len(csvrows)-1==len(CASES)*len(windows))
    check('CSV_MD_TEX_identical_to_independent_RAW',csvrows[0]==COLUMNS and csvrows[1:]==mdrows==texrows==target)
    renderpath=out/'figures/RENDER_MANIFEST.json';check('render_manifest_exists',renderpath.exists())
    if renderpath.exists():
        manifest=read(renderpath); check('all_four_real_MuJoCo_renders',manifest['all_four_rendered'] and len(manifest['cases'])==4)
        for case,entry in manifest['cases'].items():
            path=out/entry['file']
            with Image.open(path) as im: readable=im.size==(1600,1200) and np.asarray(im).std()>10
            bbox=entry['foreground_bbox_px']; check(case+'_render_all_foreground_in_frame',bbox[0]>15 and bbox[1]>15 and bbox[2]<1585 and bbox[3]<1185,bbox)
            with np.load(raw_path(out,case)) as raw:
                idx=int(np.flatnonzero(raw['task_tick']==20000)[0]); statehash=hashlib.sha256(raw['qpos'][idx].tobytes()).hexdigest()
            check(case+'_render_from_matching_new_state',readable and entry['qpos_sha256']==statehash and entry['image_sha256']==sha(path) and entry['raw_sha256']==sha(raw_path(out,case)) and entry['n']==CASES[case][2] and entry['model_sha256']==sha(out/'inputs'/CASES[case][0]/'model.xml'))
    required=['REPORT_zh.md','PAPER_RESULTS_SUMMARY.md','CONFIG_FROZEN.json','ENVIRONMENT.json','SOURCE_HASHES.json','RANDOM_SEEDS.json','DISTURBANCE_AUDIT.md','REPRODUCE.md',
        'tables/TABLE_5_4_GENERALIZATION.csv','tables/TABLE_5_4_GENERALIZATION.md','tables/TABLE_5_4_GENERALIZATION.tex',
        'tables/TABLE_5_4_PER_ARM_INTERNAL.csv','tables/TABLE_5_4_ACTUATION_COST.csv','tables/TABLE_5_4_TRACKING_PEAK_AND_VALIDITY.csv','tables/TABLE_5_4_DISTURBANCE_AUDIT.csv',
        'figures/FIG_5_4_FOUR_GRASP_CONFIGURATIONS.png','figures/FIG_5_4_FOUR_GRASP_CONFIGURATIONS.pdf',
        'figures/FIG_5_4_DISTURBANCE_RESPONSE_CANDIDATE.png','figures/FIG_5_4_DISTURBANCE_RESPONSE_CANDIDATE.pdf']
    check('required_files_exist',all((out/p).is_file() and (out/p).stat().st_size>0 for p in required),[p for p in required if not (out/p).exists()])
    for path in (out/'figures').glob('*.png'):
        with Image.open(path) as im: im.verify()
    for path in (out/'figures').glob('*.pdf'): check(path.name+'_PDF_header',path.read_bytes().startswith(b'%PDF-'))
    for path in (out/'tables').glob('*.csv'):
        with path.open(newline='') as f: check(path.name+'_readable',len(list(csv.DictReader(f)))>0)
    tests=out/'validation/TEST_RESULTS.json'
    check('automated_tests_pass',tests.exists() and read(tests).get('exit_code')==0)
    result=dict(experiment=EXPERIMENT,passed=all(checks.values()),checks=checks,details=details,
        passed_checks=sum(checks.values()),total_checks=len(checks),failed_checks=[k for k,v in checks.items() if not v],
        independently_recomputed_from_new_RAW=True,physical_steps_during_validation=0)
    write(out/'VALIDATION_RESULTS.json',result)
    # Snapshot the complete final experiment pipeline, separately from protected pre-existing files.
    for p in [ROOT/'demo/demo_ch5_4_generalization.py',*(ROOT/'developsuit/ch5_4_generalization').glob('*.py')]:
        targetpath=out/'source_snapshot'/p.relative_to(ROOT);targetpath.parent.mkdir(parents=True,exist_ok=True)
        launch=out/'source_snapshot_launch'/p.relative_to(ROOT)
        if targetpath.exists() and not launch.exists() and str(p.relative_to(ROOT)) in hashes['protected_before'] and sha(targetpath)==hashes['protected_before'][str(p.relative_to(ROOT))]:
            launch.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(targetpath,launch)
        shutil.copy2(p,targetpath)
    write(out/'validation/PIPELINE_SOURCE_HASHES.json',{str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'demo/demo_ch5_4_generalization.py',*(ROOT/'developsuit/ch5_4_generalization').glob('*.py')]})
    create_manifest(out)
    if not result['passed']: print('FAILED:',result['failed_checks'],flush=True)
    return result

def create_manifest(out):
    entries=[]
    for p in sorted(out.rglob('*')):
        if not p.is_file() or p.name=='DELIVERY_MANIFEST.json' or p.suffix=='.log' or p.name.endswith('_PROGRESS.json'): continue
        item=dict(path=str(p.relative_to(out)),bytes=p.stat().st_size,sha256=sha(p))
        if p.suffix=='.npz':
            with np.load(p,allow_pickle=False) as z:
                item['arrays']={k:dict(shape=z[k].shape,dtype=str(z[k].dtype)) for k in z.files}
        entries.append(item)
    manifest=dict(experiment=EXPERIMENT,files=entries,file_count=len(entries),total_bytes=sum(e['bytes'] for e in entries),
        self_hash_excluded=True,live_log_files_excluded=True)
    write(out/'DELIVERY_MANIFEST.json',manifest)
    recorded=read(out/'DELIVERY_MANIFEST.json')
    mismatches=[e['path'] for e in recorded['files'] if (out/e['path']).stat().st_size!=e['bytes'] or sha(out/e['path'])!=e['sha256']]
    manifest['hash_verification']=dict(passed=not mismatches,checked_files=len(entries),mismatches=mismatches)
    write(out/'DELIVERY_MANIFEST.json',manifest)
    if mismatches:raise RuntimeError('Delivery manifest mismatch: '+repr(mismatches))
    print('Delivery manifest SHA256 verified:',len(entries),'files',flush=True)


def kinematic_replay(out,case,raw):
    import gzip,pickle
    from unittest.mock import patch
    import mujoco
    from scipy.spatial.transform import Rotation
    from developsuit.g2b_n3.common import registry
    label=CASES[case][0];n=CASES[case][2]
    with gzip.open(out/'inputs'/label/'ARCHIVED_INITIAL.pkl.gz','rb') as f:archive=pickle.load(f)
    m=archive['data'].model;d=mujoco.MjData(m);entries=registry(m,count=n);payload=m.body('transport_object').id
    indices=np.unique(np.r_[np.arange(0,len(raw['time']),1000),11500,len(raw['time'])-1])
    position=[];rotation=[];com=[]
    with patch.object(mujoco,'mj_step',side_effect=AssertionError('VALIDATION_CANNOT_STEP')),patch.object(mujoco,'mj_forward',side_effect=AssertionError('KINEMATIC_REPLAY_CANNOT_SOLVE_DYNAMICS')):
        for j in indices:
            if j<0 or j>=len(raw['time']):continue
            d.qpos[:]=raw['qpos'][j];d.qvel[:]=raw['qvel'][j];d.time=float(raw['native_time'][j])
            mujoco.mj_kinematics(m,d);mujoco.mj_comPos(m,d)
            for i,entry in enumerate(entries):
                site=entry['eef'];pose=raw['eef_pose_world'][j,i]
                position.append(float(np.max(abs(d.site_xpos[site]-pose[:3]))))
                rotation.append(float(np.max(abs(d.site_xmat[site].reshape(3,3)-Rotation.from_quat(pose[[4,5,6,3]]).as_matrix()))))
            com.append(float(np.max(abs(d.xipos[payload]-raw['payload_COM_world'][j]))))
    return dict(sampled_states=len(indices),max_position_error_m=max(position),max_rotation_matrix_error=max(rotation),max_COM_error_m=max(com),physical_steps=0,forward_dynamics_calls=0)
