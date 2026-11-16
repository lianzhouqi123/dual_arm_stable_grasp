"""Independent qualification from full-rate RAW, not stored summary promises."""
import csv,shutil
import numpy as np
from PIL import Image
from .common import *
from .evaluate import load,internal_reconstruction,phase_metrics,rates,FIELDS,formatted,relative,interactions


def validate(out):
 checks={};details={};recomputed=[];auxiliary={k:[] for k in ('per_arm','execution','safety')}
 def check(k,value,detail=None):
  checks[k]=bool(value)
  if detail is not None:details[k]=safe(detail)
 hashes=read(out/'configs/source_hashes.json')
 def new_pipeline(p):return (p.startswith('demo/_ablation_paper_v3/') or
  p.startswith('developsuit/ch5_4_generalization/') or
  p in ('demo/run_ablation_b0_b3_paper_v3.py','demo/ablation/report.py','demo/ablation/plot.py','tests/demo/test_ablation_b0_b3_paper_v3.py'))
 workspace_changes=[p for p,s in hashes['existing_sources'].items()
                    if not new_pipeline(p) and
                    (not (ROOT/p).is_file() or
                     (sha(ROOT/p)!=s and not source_semantics_equal(ROOT/p,out/'source_snapshot'/p,p)))]
 changed=[p for p in workspace_changes if original_runtime_source(p)]
 check('original_frozen_runtime_sources_unchanged',not changed,changed)
 write(out/'audit/WORKSPACE_SOURCE_CHANGES.json',dict(changed_paths=workspace_changes,participating_runtime_changes=changed,scope='All developsuit and configs, original B demo and _ablation_b/_comparison runtime modules; complete executed source_snapshot is checked separately',note='Unrelated workspace changes observed during the run are preserved, not reverted.'))
 changed=[p for p,s in hashes['historical_results'].items() if sha(ROOT/p)!=s]
 check('historical_results_unchanged',not changed,changed)
 expected=read(out/'SOURCE_SNAPSHOT_SHA256.json');changed=[p for p,s in expected.items() if sha(out/'source_snapshot'/p)!=s]
 check('frozen_source_snapshot_unchanged',not changed,changed)
 structural=read(out/'audit/CONTROL_FACTORIAL_AUDIT.json')
 check('original_factorial_arithmetic',structural['passed'],structural)
 cross=read(out/'audit/B0_CROSS_EXPERIMENT_AUDIT.json');check('B0_cross_experiment_hard_qualification',cross['passed'],dict(fields=cross.get('compared_fields'),all_bitwise=cross.get('all_compared_fields_bitwise_equal'),max_abs=cross.get('max_abs_across_numeric_fields')))
 master=load(out/'disturbance/matched_disturbance.npz')
 check('frozen_disturbance_hash',sha(out/'disturbance/matched_disturbance.npz')==read(out/'disturbance/disturbance_parameters.json')['sha256'])
 check('disturbance_exact_match_all_groups',read(out/'audit/DISTURBANCE_MATCH_AUDIT.json')['passed'])
 initial=None;schedule_reference=None;firstprimary=None
 for g,(F,R) in GROUPS.items():
  folder=out/'raw'/g;status=read(folder/'run_status.json');z=load(folder/'closed_loop.npz');pre=load(folder/'pregrasp_timeseries.npz');ledger=load(folder/'step_ledger.npz')['times']
  check(g+'_actual_36000_physical_steps',status['completed'] and len(ledger)==status['physical_steps']==36000,status)
  if 'time' not in z:check(g+'_valid_raw',False);continue
  fullindex=np.r_[pre['global_index'],z['global_index']]
  check(g+'_from_zero_continuous_full_history',np.array_equal(fullindex,np.arange(36000)) and len(pre['time'])==8500 and len(z['time'])==27500)
  check(g+'_physical_step_1ms',np.max(abs(np.diff(ledger,axis=1)-.001))<1e-8)
  check(g+'_time_index_phase_alignment',np.max(abs(z['time']-z['global_index']*.001))<1e-8 and np.max(abs(z['post_native_time']-z['time']-.001))<1e-8)
  for phase,(lo,hi) in WINDOWS.items():check(g+'_'+phase+'_exact_samples',int(np.sum((z['global_index']>=lo)&(z['global_index']<hi)))==hi-lo)
  check(g+'_F_R_switches',np.all(z['force_reference_enabled']==F) and np.all(z['eef_feedback_enabled']==R))
  check(g+'_force_jet_semantics',np.any(z['a4_effective_reference_jet']) if F else not np.any(z['a4_effective_reference_jet']))
  check(g+'_feedback_semantics',(np.any(z['a4_position_feedback']) and np.any(z['a4_velocity_feedback'])) if R else (not np.any(z['a4_position_feedback']) and not np.any(z['a4_velocity_feedback'])))
  if g=='B1':check('B1_secondary_execution_zero',np.max(abs(z['secondary_eef_acceleration']))<1e-12)
  if g=='B3':check('B3_force_execution_feedforward_zero',not np.any(z['a4_physical_feedforward']))
  check(g+'_old_mechanisms_off',all(not np.any(z[k]) for k in ('old_REF1_delta','old_Common_projection_delta','internal_JTF_torque','LF_torque')))
  check(g+'_same_original_local1kHz_primary100Hz',np.array_equal(z['communication_epoch'],((z['global_index']-8500)//10)*10) and np.max(abs(z['communication_packet_age_s']-((z['global_index']-8500)%10)*.001))<1e-12)
  ages=z['time'][:,None]-z['observer_measurement_time']
  check(g+'_original_causal_observer_timing',np.max(abs(ages-z['measurement_feedback_age']))<1e-9 and np.max(ages)<.001+1e-9 and np.min(ages)>-1e-9)
  world=z['contact_control_world'].reshape(-1,2,2,3)
  body=np.einsum('nji,nakj->naki',z['evaluation_payload_rotation_world'],world).reshape(-1,12)
  check(g+'_formal_observer_world_body_consistency',np.max(abs(body-z['F_contact']))<1e-10)
  fi,diag=internal_reconstruction(z);check(g+'_Physical_Internal_projection',diag['passed'],diag)
  metrics=phase_metrics(z,g,fi);recomputed+=metrics['main']
  for key in auxiliary:auxiliary[key]+=metrics[key]
  for row in metrics['main']:
   if row.get('complete_window'):
    check(g+'_'+row['phase']+'_per_arm_normalization',abs(row['internal_force_rms_N']-row['stacked_internal_force_rms_N']/np.sqrt(2))<1e-12 and abs(row['internal_moment_rms_Nm']-row['stacked_internal_moment_rms_Nm']/np.sqrt(2))<1e-12)
  actual=z['actual_applied_torque'];rate=rates(z)
  check(g+'_applied_actuator_and_joint_readbacks',np.max(abs(actual-z['actuator_qfrc_readback']))<1e-10)
  check(g+'_actual_rate_full_discrete_definition',np.max(abs(rate[1:]-z['actual_applied_rate'][1:]))<1e-9)
  check(g+'_legacy_applied_rate_agrees',np.max(abs(rate[1:]-z['applied_rate'][1:]))<1e-9)
  for phase,(lo,hi) in WINDOWS.items():
   j=int(np.flatnonzero(z['global_index']==lo)[0]);expected=(actual[j]-actual[j-1])/.001
   check(g+'_'+phase+'_boundary_previous_sample_preserved',z['global_index'][j-1]==lo-1 and np.max(abs(rate[j]-expected))<1e-10)
  check(g+'_execution_and_torque_reconstruct',np.max(abs(z['torque_reconstruction_error']))<1e-10 and np.max(abs(z['command_reconstruction_error']))<1e-10 and np.all(z['primary_calls']==2) and np.all(z['execution_calls']==2))
  check(g+'_genuine_finite_weld_solver_audit',z['finite'].all() and bool(z['weld_active'].all()) and not np.any(z['warning_counts']))
  check(g+'_shared_actual_disturbance',np.array_equal(z['base_disturbance'],master['mount_reference'][z['global_index']]))
  check(g+'_RAW_hash_and_schema',sha(folder/'closed_loop.npz')==read(folder/'RAW_SCHEMA.json')['sha256'])
  initialconfig=read(folder/'initial_configuration.json')
  if initial is None:initial=initialconfig
  check(g+'_same_Primary_parameters',initialconfig['primary_config']==initial['primary_config'] and initialconfig['NTSMC']==initial['NTSMC'] and initialconfig['admittance']==initial['admittance'])
  if firstprimary is None:firstprimary=z['primary_eef_acceleration'][0].copy()
  check(g+'_same_state_Primary_inputs_output',np.array_equal(z['primary_eef_acceleration'][0],firstprimary))
  schedule=load(out/f'full/{g}_full36/task_schedule.npz')
  if schedule_reference is None:schedule_reference=schedule
  check(g+'_matched_task_references',all(np.array_equal(schedule[k],schedule_reference[k],equal_nan=True) for k in schedule))
  # Read per-step monitor output independently of successful-run status.
  with (out/f'full/{g}_full36/limit_trace.csv').open() as f:trace=list(csv.DictReader(f))
  check(g+'_monitor_trace_full_coverage',len(trace)==len(z['time']))
  details[g+'_monitor_events']=read(out/f'full/{g}_full36/limit_summary.json')
  del z
 recomputed.sort(key=lambda r:(list(WINDOWS).index(r['phase']),list(GROUPS).index(r['method'])))
 with (out/'ablation_phase_metrics.csv').open() as f:table=list(csv.DictReader(f))
 check('formal_table_exact_8_rows',len(table)==len(recomputed)==8)
 ok=True
 for saved,new in zip(table,recomputed):
  for key in FIELDS:
   if key in ('phase','method'):ok=ok and saved[key]==new[key]
   else:ok=ok and saved[key]!='' and np.isclose(float(saved[key]),new[key],rtol=1e-12,atol=1e-12)
 check('CSV_independently_recomputed_from_RAW',ok)
 def check_csv(filename,expected_rows):
  with (out/filename).open() as stream:actual=list(csv.DictReader(stream))
  equal=len(actual)==len(expected_rows)
  for a,b in zip(actual,expected_rows):
   for key,value in a.items():
    expected=safe(b.get(key))
    if expected is None:equal=equal and value==''
    elif isinstance(expected,(int,float)) and not isinstance(expected,bool):
     equal=equal and value!='' and np.isclose(float(value),expected,rtol=1e-12,atol=1e-12)
    else:equal=equal and value==str(expected)
  check(filename+'_independently_recomputed_from_RAW',equal)
 for filename,key in [('ablation_per_arm_internal.csv','per_arm'),('ablation_execution_cost.csv','execution'),('ablation_phase_safety.csv','safety')]:check_csv(filename,auxiliary[key])
 check_csv('ablation_relative_changes.csv',relative(recomputed))
 check_csv('ablation_factorial_interactions.csv',interactions(recomputed))
 check_csv('figures_data/internal_rms_values.csv',[dict(phase=r['phase'],method=r['method'],force_rms_N=r.get('internal_force_rms_N'),moment_rms_Nm=r.get('internal_moment_rms_Nm'),complete_window=r['complete_window']) for r in recomputed])

 mdrows=[line.strip().strip('|').split('|') for line in (out/'ablation_phase_metrics.md').read_text().splitlines() if line.startswith('|')][2:]
 check('Markdown_matches_RAW_rounding',[[c.strip() for c in row] for row in mdrows]==[formatted(r) for r in recomputed])
 bars=read(out/'audit/FIGURE_DATA_AUDIT.json')
 for row in bars['bars']:
  key='internal_force_rms_N' if row['component']=='Force' else 'internal_moment_rms_Nm'
  heights=[next(r[key] for r in recomputed if r['phase']==row['phase'] and r['method']==g) for g in GROUPS]
  check(row['phase']+'_'+row['component']+'_bar_heights',
        np.array_equal(row['heights'],heights) and
        row['methods']==list(GROUPS) and
        row['source_methods']==list(GROUPS) and
        np.allclose(row['y_limits'], (2.5, 4.0) if row['component']=='Force' else (.8, 1.2)))
 curves=load(out/'figures_data/circle_position_timeseries.npz')
 curve_manifest={r['source_method']:r for r in bars['curves']}
 for g in GROUPS:
  z=load(out/'raw'/g/'closed_loop.npz');lo,hi=WINDOWS['Circle'];mask=(z['global_index']>=lo)&(z['global_index']<hi)
  rawcurve=1000*np.linalg.norm(z['object_pose'][mask,:3]-z['desired_pose'][mask,:3],axis=1)
  display_mask=(curves[g+'_global_index']>=17000)&(curves[g+'_global_index']<21000)
  expected_time=(curves[g+'_global_index'][display_mask]-17000)*.001
  manifest=curve_manifest[g]
  check(g+'_Circle_unsmoothed_exact_curve_and_peak',
        np.array_equal(rawcurve,curves[g+'_position_error_mm']) and
        np.array_equal(curves[g+'_global_index'],z['global_index'][mask]) and
        np.array_equal(curves[g+'_time'],z['time'][mask]) and
        np.array_equal(expected_time, np.arange(4000)*.001) and
        manifest['method']==g and
        manifest['samples']==4000 and
        np.isclose(manifest['peak_mm'],float(rawcurve[display_mask].max())))
  del z
 for name in ('fig_ablation_internal','fig_ablation_position_tracking'):
  with Image.open(out/(name+'.png')) as im:
   check(name+'_PNG1200dpi_70mm',3250<=im.width<=3360 and im.info.get('dpi',(0,0))[0]>=1199);im.verify()
  check(name+'_PDF_readable',(out/(name+'.pdf')).read_bytes().startswith(b'%PDF-'))
 tests=out/'audit/TEST_RESULTS.json';check('automatic_tests_pass',tests.exists() and read(tests)['exit_code']==0)
 required=['ablation_phase_metrics.csv','ablation_phase_metrics.md','ablation_per_arm_internal.csv','ablation_relative_changes.csv','ablation_factorial_interactions.csv','ablation_execution_cost.csv','ablation_phase_safety.csv','ABLATION_RESULT_SUMMARY_ZH.md','REPRODUCE.md']
 check('required_deliverables_readable',all((out/name).exists() and (out/name).stat().st_size>0 for name in required))
 result=dict(experiment=EXPERIMENT,passed=all(checks.values()),passed_checks=sum(checks.values()),total_checks=len(checks),checks=checks,details=details,failed_checks=[k for k,v in checks.items() if not v],physical_steps_during_postprocessing=0)
 write(out/'audit/DATA_INTEGRITY.json',result)
 pipeline=[ROOT/name for name in ('demo/run_ablation_b0_b3_paper_v3.py','demo/ablation/report.py','demo/ablation/plot.py')]+[ROOT/'tests/demo/test_ablation_b0_b3_paper_v3.py']+list((ROOT/'demo/_ablation_paper_v3').glob('*.py'))
 for p in pipeline:
  dst=out/'pipeline_snapshot'/p.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
 write(out/'audit/PIPELINE_SOURCE_HASHES.json',{str(p.relative_to(ROOT)):sha(p) for p in pipeline})
 manifest(out)
 print('VALIDATION',result['passed'],result['passed_checks'],'/',result['total_checks'],'failed:',result['failed_checks'],flush=True)
 return result


def manifest(out):
 files=[]
 for p in sorted(out.rglob('*')):
  if not p.is_file() or p.name=='DELIVERY_MANIFEST.json' or p.suffix=='.log' or p.name=='progress.json':continue
  row=dict(path=str(p.relative_to(out)),bytes=p.stat().st_size,sha256=sha(p))
  if p.suffix=='.npz':
   with np.load(p,allow_pickle=False) as z:row['arrays']={k:dict(shape=z[k].shape,dtype=str(z[k].dtype)) for k in z.files}
  files.append(row)
 data=dict(experiment=EXPERIMENT,files=files,file_count=len(files),total_bytes=sum(p['bytes'] for p in files),manifest_itself_excluded=True,live_logs_excluded=True)
 write(out/'DELIVERY_MANIFEST.json',data)
 mismatches=[x['path'] for x in read(out/'DELIVERY_MANIFEST.json')['files'] if sha(out/x['path'])!=x['sha256'] or (out/x['path']).stat().st_size!=x['bytes']]
 data['verification']=dict(passed=not mismatches,checked_files=len(files),mismatches=mismatches);write(out/'DELIVERY_MANIFEST.json',data)
 if mismatches:raise RuntimeError('Delivery manifest mismatch: '+str(mismatches))
 print('Delivery SHA256 verified:',len(files),'files',flush=True)
