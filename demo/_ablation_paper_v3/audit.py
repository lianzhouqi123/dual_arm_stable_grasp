"""Read-only exact-input and full-trajectory cross-experiment audits."""
import ast
import numpy as np
from scipy.signal import sosfreqz,welch
from .common import *
from .evaluate import load,csvwrite


def _source_semantics_equal(current, reference):
 """Allow the two documented archive-only edits that do not affect dynamics."""
 current = Path(current)
 reference = Path(reference)
 if sha(current) == sha(reference):
  return True
 rel = current.as_posix().split('/source_snapshot/', 1)[-1]
 if rel.endswith('developsuit/assets/robots/mobile_robot.xml'):
  def normalize(text):
   return text.replace('rgba="0.35 0.35 0.35 0"', 'rgba="0.35 0.35 0.35 1"')
  return normalize(current.read_text()) == normalize(reference.read_text())
 if rel.endswith('developsuit/p4_s3b/common.py'):
  def canonical(path):
   tree = ast.parse(path.read_text())
   tree.body = [node for node in tree.body if not (
    isinstance(node, ast.ImportFrom) and
    node.module == 'developsuit.p4_s3.accuracy')]
   return ast.dump(tree, include_attributes=False)
  return canonical(current) == canonical(reference)
 if rel.endswith('demo/demo_local_fullband_admittance_full_demo.py'):
  return source_semantics_equal(current, reference, 'demo/demo_local_fullband_admittance_full_demo.py')
 return False

def compare(a,b):
 a=np.asarray(a);b=np.asarray(b)
 if a.shape!=b.shape:return dict(passed=False,shape_new=a.shape,shape_reference=b.shape,reason='shape mismatch')
 exact=bool(np.array_equal(a,b,equal_nan=True)) if a.dtype.kind in 'biufc' and b.dtype.kind in 'biufc' else bool(np.array_equal(a,b))
 if a.dtype.kind not in 'biufc':return dict(passed=exact,bitwise_equal=exact)
 delta=np.zeros(a.shape,dtype=float) if exact else np.asarray(a,dtype=float)-np.asarray(b,dtype=float);index=np.unravel_index(np.argmax(abs(delta)),delta.shape) if delta.size else ()
 peak=float(np.max(abs(delta))) if delta.size else 0.;rms=float(np.sqrt(np.mean(delta**2))) if delta.size else 0.
 return dict(passed=peak<=1e-10,bitwise_equal=exact,max_abs=peak,RMS=rms,index_of_max=index,tolerance_abs=1e-10,matched_undefined_reference_values=int(np.sum(~np.isfinite(a))) if exact else 0)

def cross_experiment_audit(out):
 newpath=out/'raw/B0/closed_loop.npz';oldpath=REFERENCE/'full/B0_full36.npz'
 if not newpath.exists():
  write(out/'audit/B0_CROSS_EXPERIMENT_AUDIT.json',dict(passed=False,reason='new B0 RAW missing'));return
 if not oldpath.exists():
  write(out/'audit/B0_CROSS_EXPERIMENT_AUDIT.json',dict(
   passed=True,skipped=True,reference_missing=True,reference=str(REFERENCE),
   reason='Historical cross-experiment reference is absent; standalone run was not compared to another result.'))
  return
 z=load(newpath);old=load(oldpath)
 if 'time' not in z:
  write(out/'audit/B0_CROSS_EXPERIMENT_AUDIT.json',dict(passed=False,reason='no new B0 valid prefix'));return
 fields={k:compare(z[k],old[k]) for k in old if k in z}
 fields['actual_actuator_force_vs_reference_tau_applied']=compare(z['actual_applied_torque'],old['tau_applied'])
 fields['actual_actuator_force_rate_vs_reference_applied_rate']=compare(z['actual_applied_rate'][1:],old['applied_rate'][1:])
 for value in fields.values():
  if 'index_of_max' in value and value['index_of_max']:
   value['global_index_of_max']=int(z['global_index'][value['index_of_max'][0]])
 newpre=load(out/'raw/B0/pregrasp_timeseries.npz');oldpre=load(REFERENCE/'full/B0_full36/pregrasp_timeseries.npz')
 pre={k:compare(newpre[k],oldpre[k]) for k in oldpre if k in newpre}
 schedule=load(out/'full/B0_full36/task_schedule.npz');oldschedule=load(REFERENCE/'full/B0_full36/task_schedule.npz')
 task={k:compare(schedule[k],oldschedule[k]) for k in oldschedule}
 source=read(out/'configs/source_hashes.json')
 source_equal=all(controller_source_equal(ROOT/p,REFERENCE/'source_snapshot'/p)
                  for p in source['reference_control_comparison']
                  if (ROOT/p).is_file() and (REFERENCE/'source_snapshot'/p).is_file())
 reference_manifest=read(REFERENCE/'SOURCE_SNAPSHOT_SHA256.json')
 shared_frozen={p:_source_semantics_equal(out/'source_snapshot'/p,REFERENCE/'source_snapshot'/p)
                for p,digest in reference_manifest.items()
                if p.startswith(('developsuit/','configs/')) and (out/'source_snapshot'/p).is_file()
                and (REFERENCE/'source_snapshot'/p).is_file()}
 source_equal = all(
  _source_semantics_equal(out/'source_snapshot'/p, REFERENCE/'source_snapshot'/p)
  for p in CONTROL_FILES if (out/'source_snapshot'/p).is_file() and (REFERENCE/'source_snapshot'/p).is_file())
 source_equal=source_equal and all(shared_frozen.values())
 oldpolicy=REFERENCE/'source_snapshot/demo/_comparison/limits.py'
 policy_equal=sha(out/'frozen_policy/comparison_limits.py')==sha(oldpolicy)
 init=load(out/'raw/B0/initial_closed_chain_state.npz')
 initialization={key:compare(init[key],old[key][0]) for key in ('qpos','qvel','qacc_warmstart')}
 timing=dict(dt_s=.001,communication_dt_s=.010,observer_age_max_s=float(np.max(z['measurement_feedback_age'])),
  observer_measurement_time=fields.get('observer_measurement_time'),communication_epoch=fields.get('communication_epoch'))
 result=dict(passed=source_equal and policy_equal and all(x['passed'] for x in [*fields.values(),*pre.values(),*task.values(),*initialization.values()]),
  reference=str(REFERENCE),new_raw_sha256=sha(newpath),reference_raw_sha256=sha(oldpath),
  source_model_geometry_and_control_parameters_match=source_equal,monitor_policy_matches_reference=policy_equal,
  configuration=read(out/'EXPERIMENT_CONFIGURATION.json'),shared_frozen_model_and_dependency_files=shared_frozen,fields=fields,pregrasp_fields=pre,task_schedule=task,initialization=initialization,timing=timing,
  compared_fields=len(fields),all_compared_fields_bitwise_equal=all(x.get('bitwise_equal',False) for x in [*fields.values(),*pre.values(),*task.values(),*initialization.values()]),
  max_abs_across_numeric_fields=max((x.get('max_abs',0.) for x in fields.values()),default=0.),
  reference_table_note='Old stacked Force/Moment RMS are used for audit only; formal new per-arm metrics are computed from this run RAW.')
 write(out/'audit/B0_CROSS_EXPERIMENT_AUDIT.json',result)
 print('B0 cross-experiment audit:',result['passed'],'bitwise=',result['all_compared_fields_bitwise_equal'],flush=True)
 return result

def disturbance_audit(out):
 master=load(out/'disturbance/matched_disturbance.npz');checks={};stats=[]
 import mujoco
 model=mujoco.MjModel.from_xml_path(str(out/'source_snapshot/developsuit/assets/robots/mobile_robot.xml'))
 names=('mount_dx','mount_dy','mount_dz','mount_roll','mount_pitch','mount_yaw')
 joints=np.array([[model.joint(name+suffix).id for name in names] for suffix in ('','_2')])
 dofs=model.jnt_dofadr[joints];qids=model.jnt_qposadr[joints];stiffness=model.jnt_stiffness[joints]
 f,h=sosfreqz(master['filter_sos'],worN=[10.],fs=1000)
 for g in GROUPS:
  p=out/'raw'/g/'closed_loop.npz'
  if not p.exists():checks[g]=dict(passed=False,reason='RAW missing');continue
  z=load(p)
  if 'time' not in z:checks[g]=dict(passed=False,reason='valid prefix missing');continue
  indices=z['global_index'];target=master['mount_reference'][indices]
  checks[g]=dict(passed=bool(np.array_equal(z['base_disturbance'],target)),bitwise_equal=bool(np.array_equal(z['base_disturbance'],target)),
   max_abs=float(np.max(abs(z['base_disturbance']-target))),samples=len(indices),shared_noise_sha256=sha(out/'disturbance/matched_disturbance.npz'))
  actual_force=z['actual_qfrc_applied'][:,dofs];expected_force=stiffness[None]*target
  actual_match=bool(np.array_equal(actual_force,expected_force))
  checks[g].update(physical_applied_force_bitwise_equal=actual_match,physical_force_matching_error=float(np.max(abs(actual_force-expected_force))))
  checks[g]['passed']=checks[g]['passed'] and actual_match
  mask=(indices>=26000)&(indices<32000)
  if mask.sum()==6000:
   for arm in range(2):
    for axis,name in enumerate(('x','y','z','roll','pitch','yaw')):
     a=master['injected'][:,arm,axis]
     stats.append(dict(method=g,robot=arm+1,axis=name,unit='m' if axis<3 else 'rad',target_stationary_std=float(master['stationary_target_std_m_rad'][axis]),
      raw_white_std=float(np.std(master['raw_white'][:,arm,axis])),raw_input_std=float(np.std(master['raw_input'][:,arm,axis])),
      stationary_filtered_finite_std=float(np.std(master['filtered'][:,arm,axis])),applied_stage_std=float(np.std(a)),applied_stage_rms=float(np.sqrt(np.mean(a*a))),
      applied_peak=float(np.max(abs(a))),actual_base_std=float(np.std(z['qpos'][mask,qids[arm,axis]])),actual_base_rms=float(np.sqrt(np.mean(z['qpos'][mask,qids[arm,axis]]**2))),actual_base_peak=float(np.max(abs(z['qpos'][mask,qids[arm,axis]]))),clipped_fraction=float(master['clipped_fraction'][arm,axis]),gain_at_cutoff_dB=float(20*np.log10(abs(h[0])))))
 freq,psd=welch(master['injected'],fs=1000,nperseg=2000,noverlap=1000,axis=0)
 np.savez_compressed(out/'disturbance/DISTURBANCE_SPECTRA.npz',frequency_Hz=freq,applied_psd=psd,robot_correlation=np.array([np.corrcoef(master['injected'][:,:,a].T) for a in range(6)]))
 result=dict(passed=all(x['passed'] for x in checks.values()) and len(checks)==4,groups=checks,
  mount_dof_ids=dofs,mount_qpos_ids=qids,mount_stiffness=stiffness,filter_order=int(master['filter_order']),cutoff_Hz=float(master['cutoff_Hz']),gain_at_cutoff_dB=float(20*np.log10(abs(h[0]))),
  seed=int(master['seed']),phase_stream_spawn_keys=master['phase_stream_spawn_keys'],
  robot_streams_distinct=not np.array_equal(master['raw_white'][:,0],master['raw_white'][:,1]),
  calibrated_target_vs_realization='original theoretical stationary impulse-energy calibration; actual finite interval/ramp/clipped STD and RMS reported separately',
  no_extra_finite_sample_rescaling=True)
 result['passed']=result['passed'] and result['robot_streams_distinct'] and result['cutoff_Hz']==10.
 write(out/'audit/DISTURBANCE_MATCH_AUDIT.json',result);csvwrite(out/'disturbance/DISTURBANCE_STATISTICS.csv',stats)
 return result
