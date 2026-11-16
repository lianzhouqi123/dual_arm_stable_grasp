"""Only configuration, instrumentation and storage wrap the original B runner."""
from .common import *
import argparse,importlib.util,traceback
from demo._shared.experiment_scenarios import LEGACY,SCENARIOS,scenario_plan,plan_from_config,run_duration,noise_kwargs,mount_schedule

def frozen_backend(out):
 from demo._ablation_b.runtime import backend
 run=backend(out/'source_snapshot')
 from demo._comparison.engine import configure_runtime
 configure_runtime(run,read(out/'EXPERIMENT_CONFIGURATION.json'))
 return run

def policy(out):
 name='demo._comparison._paper_v3_frozen_policy'
 spec=importlib.util.spec_from_file_location(name,out/'frozen_policy/comparison_limits.py')
 mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
 return mod.ComparisonLimits

def prepare_worker(out):
 import numpy as np
 run=frozen_backend(out)
 run.arithmetic(out)
 write(out/'audit/CONTROL_FACTORIAL_AUDIT.json',read(out/'FACTORIAL_ARITHMETIC_CHECKS.json'))
 params,cal,rbf,well=run.legacy._configure_for_run('B0')
 from developsuit.utils.base_disturbance import filtered_white_noise
 cfg=read(out/'EXPERIMENT_CONFIGURATION.json')
 plan=plan_from_config(cfg)
 z=filtered_white_noise(**noise_kwargs(cfg))
 mount=mount_schedule(z,plan)
 np.savez_compressed(out/'disturbance/matched_disturbance.npz',**z,mount_reference=mount,time=np.arange(plan['stop_tick'])*.001,global_index=np.arange(plan['stop_tick']))
 write(out/'disturbance/disturbance_parameters.json',dict(**cfg,filter='causal scipy.signal.butter(2) SOS, fs=1000Hz',
  stationary_calibration='original impulse-response energy; realized finite-phase std is reported, not forced to target',
  physical_interface='original _apply_frozen_plant_protocol mount spring equilibrium forces',sha256=sha(out/'disturbance/matched_disturbance.npz')))
 write(out/'configs/FROZEN_PARAMETERS.json',dict(M=params.M,D=params.D,K=params.k0,local_KP=run.base.LOCAL_EEF_KP,local_KD=run.base.LOCAL_EEF_KD,
  primary_config=vars(run.base.frozen._v3_controller().config),NTSMC=vars(run.base.frozen._v3_controller().v3),rbf=rbf,
  physical_model_sha256=sha(run.base.XML_PATH),primary_reaching_Hz=run.base.SELF_REACH_CUTOFF_HZ,
  reference_constraint_policy='MONITOR_ONLY',F_R=GROUPS,REF1=False,relative=False,common_projection=False,LF_QP=False,highpass=False))
 write(out/'audit/DISTURBANCE_PREFLIGHT.json',dict(
  passed=True,standalone=True,reference_fields={},physical_steps=0,
  note='Disturbance generated from the current source/configuration; no historical result is required.'))
 print('Structural arithmetic and standalone disturbance preflight passed',flush=True)


def worker(out,group,duration=None):
 import contextlib,time
 from unittest.mock import patch
 import numpy as np,mujoco
 run=frozen_backend(out)
 plan=plan_from_config(read(out/'EXPERIMENT_CONFIGURATION.json'))
 duration=run_duration(duration,plan)
 from developsuit.p4_s3b.recording import ArrayRecorder
 import developsuit.controllers.local_fullband_admittance_fast as fast
 from developsuit.controllers.rbf_v3 import grasp_blocks_from_points
 folder=out/'raw'/group;folder.mkdir(exist_ok=False)
 with np.load(out/'disturbance/matched_disturbance.npz') as z:master={k:z[k] for k in z.files}
 recorder=ArrayRecorder(round((duration-8.5)/.001));env_ref={};runtime_ref={};captured={};ledger=[];started=time.perf_counter();failure=None
 old_schedule=run.base._build_schedule
 def schedule(anchor):
  s,detail=old_schedule(anchor)
  if not np.array_equal(s['mount_reference'],master['mount_reference']):raise RuntimeError('Generated disturbance does not match frozen shared array')
  s['mount_reference']=master['mount_reference'].copy()
  return s,detail
 old_physics=run.legacy._patched_physics
 @contextlib.contextmanager
 def physics(env,end):
  env_ref['env']=env
  with old_physics(env,end) as native:yield native
 native=mujoco.mj_step
 def advance(m,d,*args,**kwargs):
  before=float(d.time);native(m,d,*args,**kwargs);ledger.append([before,float(d.time)])
 old_attach=run.legacy._attach
 def attach(rt,ablation,params,well):
  result=old_attach(rt,ablation,params,well);runtime_ref['rt']=rt
  np.savez_compressed(folder/'initial_closed_chain_state.npz',qpos=rt.data.qpos,qvel=rt.data.qvel,
   qacc_warmstart=rt.data.qacc_warmstart,ctrl=rt.data.ctrl,time=rt.data.time,
   observer_sample_time=np.array([p.timestamp for p in rt.measurement_adapter.last_packets]))
  write(folder/'initial_configuration.json',dict(F=rt.force_reference_enabled,R=rt.eef_feedback_enabled,
   relative_reference=rt.relative_reference,primary_config=vars(rt.controller.config),NTSMC=vars(rt.controller.v3),
   admittance=[dict(M=n.parameters.M,D=n.parameters.D,K=n.parameters.k0) for n in rt.hf_nodes],
   primary_communication_ticks=run.base.COMM_PERIOD_TICKS,dt=run.base.CONTROL_DT,secondary_shadow_states='retained; F=OFF masks execution jet only'))
  local=rt.controller.local
  def primary(**kwargs):
   value=local(**kwargs);captured.setdefault('primary',[]).append(dict(tau_static=value['tau_static'].copy(),tau_self=value['v3_probe']['tau_self'].copy(),u_P=value['u_P'].copy(),u_D=value['u_D'].copy()))
   return value
  rt.controller.local=primary
  bias=rt.bias.evaluate
  def nominal(*args,**kwargs):
   value=bias(*args,**kwargs);captured['nominal_bias']=value.copy();return value
  rt.bias.evaluate=nominal
  for i,node in enumerate(rt.locals):
   propose=node.propose
   def proposed(*args,_original=propose,_arm=i,**kwargs):
    value=_original(*args,**kwargs);captured.setdefault('RBF',{})[_arm]=value['tau_E'].copy();return value
   node.propose=proposed
  return result
 execute=fast.execute_incremental_arm_reference
 def executed(*args,**kwargs):
  value=execute(*args,**kwargs);captured.setdefault('execution_tau_self',[]).append(value['tau_self'].copy());return value
 sample=run.base._sample
 def sampled(rt,well):
  captured.clear();q=rt.data.qpos.copy();v=rt.data.qvel.copy();warm=rt.data.qacc_warmstart.copy()
  previous_actual=rt.data.actuator_force[rt.setup['arm_actuators']].copy()
  geom=rt.kinematic_snapshot();body=rt.setup['object_body'];R=geom.xmat[body].reshape(3,3).copy();com=geom.xipos[body].copy()
  points=(R.T@(geom.site_xpos[rt.setup['site_ids']]-com).T).T
  G=np.hstack(grasp_blocks_from_points(np.zeros(3),points))
  row=sample(rt,well);d=rt.data;m=rt.model
  actual=d.actuator_force[rt.setup['arm_actuators']].copy();p=captured['primary'];exe=captured['execution_tau_self'];J=row['eef_jacobian_world']
  static=np.concatenate([p[i]['tau_static']-p[i]['tau_self']+exe[i] for i in range(2)])
  tauP=np.concatenate([J[i].T@(p[i]['u_P']/np.sqrt(2)) for i in range(2)])
  tauD=np.concatenate([J[i].T@(p[i]['u_D']/np.sqrt(2)) for i in range(2)])
  tauE=np.concatenate([captured['RBF'][i] for i in range(2)])
  reconstructed=captured['nominal_bias']+static+tauP+tauD+np.zeros(12)+tauE
  row.update(qpos=q,qvel=v,qacc_warmstart=warm,post_qpos=d.qpos.copy(),post_qvel=d.qvel.copy(),
   evaluation_payload_rotation_world=R,evaluation_payload_COM_world=com,grasp_matrix=G,
   raw_ft=np.array([p.sensor_wrench for p in rt.last_local_measurements]),raw_sensor_time=np.array([p.timestamp for p in rt.last_local_measurements]),
   contact_control_world=np.array([n.context['contact'] for n in rt.hf_nodes]),
   actual_applied_torque=actual,actual_applied_rate=(actual-previous_actual)/.001,
   actuator_qfrc_readback=d.qfrc_actuator[rt.setup['arm_dofs']].copy(),
   base_disturbance=master['mount_reference'][int(row['global_index'])],
   disturbance_active=plan['disturbance_window_ticks'][0]<=int(row['global_index'])<plan['disturbance_window_ticks'][1],
   actual_qfrc_applied=d.qfrc_applied.copy(),post_native_time=float(d.time),
   weld_active=d.eq_active[rt.setup['equality_ids']].copy(),warning_counts=np.array([w.number for w in d.warning]),
   solver_niter=d.solver_niter.copy(),finite=bool(np.isfinite(np.r_[d.qpos,d.qvel,d.qacc,actual,row['F_contact'],row['F_I_phys']]).all()),
   torque_reconstruction_error=row['requested_torque']-reconstructed,
   nominal_bias=captured['nominal_bias'],static_execution_torque=static,tau_P=tauP,tau_D=tauD,RBF_torque=tauE,
   primary_calls=len(p),execution_calls=len(exe),local_RBF_weight_norm=np.array([[np.linalg.norm(n.weights[k]) for k in ('M','C','B','G')] for n in rt.locals]))
  if not row['finite']:raise FloatingPointError('NONFINITE_ROW')
  recorder.append(row)
  if recorder.used%5000==0:write(folder/'progress.json',dict(samples=recorder.used,physical_steps=len(ledger),global_index=int(row['global_index']),wall_s=time.perf_counter()-started))
  return row
 limits=policy(out)
 with patch.object(mujoco,'mj_step',advance),limits(out,group,run,read(out/'EXPERIMENT_CONFIGURATION.json')['limit_policy']) as monitor:
  with patch.object(run.base,'_build_schedule',schedule),patch.object(run.legacy,'_patched_physics',physics),patch.object(run.legacy,'_attach',attach),patch.object(run.base,'_sample',sampled),patch.object(fast,'execute_incremental_arm_reference',executed):
   try:run.legacy._run_one(group,'full','circle',out,max_steps=None if duration==plan['duration_s'] else round((duration-8.5)/.001),headless=True,stop_tick=plan['stop_tick'])
   except BaseException as exc:
    failure=dict(error=repr(exc),traceback=traceback.format_exc(),native_physical_calls=len(ledger),valid_samples=recorder.used)
    write(folder/'failure.json',failure);traceback.print_exc()
   finally:
    e=env_ref.get('env',{})
    if e.get('pre_rows'):np.savez_compressed(folder/'pregrasp_timeseries.npz',**run.base._pack(e['pre_rows']))
    recorder.save(folder/'closed_loop.npz');np.savez_compressed(folder/'step_ledger.npz',times=np.array(ledger))
    data=recorder.values();write(folder/'RAW_SCHEMA.json',dict(arrays={k:dict(shape=v.shape,dtype=str(v.dtype)) for k,v in data.items()},
     units='SI: m,s,rad,N,Nm. Quaternions wxyz; wrench [Fx,Fy,Fz,Mx,My,Mz].',
     frames='F_contact/F_I_phys in current payload rotation axes, each EEF reference; grasp points relative to actual payload COM in same axes. World Contact is contact_control_world. qpos/qvel native MuJoCo coordinates.',
     timing='time/global_index are before-step; pose/G same current state. Controller Observer uses previous completed packet (usual age1ms), preserved frozen semantics. Actual actuator torque over [t,t+.001); after state separately logged.',
     source='original FastFullBandAdmittanceController.step, original B F/R gating; official LocalGraspCalibratedWrenchEstimator; no weld reaction replacement',sha256=sha(folder/'closed_loop.npz')))
 status=dict(group=group,completed=failure is None and len(ledger)==round(duration/.001) and recorder.used==round((duration-8.5)/.001),
  formal_completed=failure is None and len(ledger)==plan['stop_tick'] and recorder.used==plan['stop_tick']-8500,
  scenario=plan['scenario'],scenario_duration_s=plan['duration_s'],
  planned_steps=round(duration/.001),requested_duration_s=duration,partial=duration<plan['duration_s'],
  physical_steps=len(ledger),pregrasp_samples=len(env_ref.get('env',{}).get('pre_rows',[])),closed_loop_samples=recorder.used,
  from_zero=True,historical_trajectory_reuse=False,failure=failure,wall_s=time.perf_counter()-started,
  noise_sha256=sha(out/'disturbance/matched_disturbance.npz'),limit_summary=read(out/f'full/{group}_full36/limit_summary.json'))
 write(folder/'run_status.json',status);print(status,flush=True)
 return status

def main(default_scenario=LEGACY):
 p=argparse.ArgumentParser('Run B0--B3 from current sources and save experiment data.');p.add_argument('--output',type=Path)
 p.add_argument('--groups',nargs='+',choices=GROUPS,default=list(GROUPS))
 p.add_argument('--scenario',choices=SCENARIOS,default=default_scenario)
 p.add_argument('--duration',type=float,help='Optional partial run stop time; default is the selected scenario end')
 p.add_argument('--worker',choices=GROUPS);p.add_argument('--prepare-worker',action='store_true');p.add_argument('--prepare-only',action='store_true')
 p.add_argument('--run-prepared',action='store_true');p.add_argument('--postprocess-only',action='store_true');p.add_argument('--validate-only',action='store_true');args=p.parse_args()
 out=pathcheck(args.output or OUT.with_name(OUT.name+'_'+args.scenario+'_'+datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_%f')))
 if args.prepare_worker:prepare_worker(out);return
 if args.worker:
  if worker(out,args.worker,args.duration)['failure']:raise SystemExit(2)
  return
 if args.validate_only:
  from .validate import validate
  if not validate(out)['passed']:raise SystemExit(2)
  return
 if not args.postprocess_only:
  if not args.run_prepared:
   try:run_duration(args.duration,scenario_plan(args.scenario))
   except ValueError as exc:p.error(str(exc))
   prepare(out,args.scenario)
  else:
   assert read(out/'configs/frozen_configuration.json')['experiment']==EXPERIMENT
   assert not any((out/'raw').iterdir()),'Prepared continuation requires no previous physical runs'
  plan=plan_from_config(read(out/'EXPERIMENT_CONFIGURATION.json'))
  try:duration=run_duration(args.duration,plan)
  except ValueError as exc:p.error(str(exc))
  env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
  if not args.run_prepared:subprocess.run([sys.executable,'-B',str(ROOT/'demo/run_ablation_b0_b3_paper_v3.py'),'--output',str(out),'--prepare-worker'],cwd=ROOT,env=env,check=True)
  if args.prepare_only:
   print('OUTPUT',out,flush=True)
   return
  codes={}
  for g in args.groups:
   print('START',g,flush=True);native=out/'logs'/f'{g}_native';native.mkdir()
   with (out/'logs'/f'{g}.log').open('w') as log:
    code=subprocess.call([sys.executable,'-B',str(ROOT/'demo/run_ablation_b0_b3_paper_v3.py'),'--output',str(out),'--worker',g,'--duration',str(duration)],cwd=native,env=env,stdout=log,stderr=subprocess.STDOUT)
   codes[g]=code
   print('FINISH',g,'exit',code,flush=True)
  write(out/'audit/WORKER_EXIT_CODES.json',codes)
  print('OUTPUT',out,flush=True)
  if any(codes.values()):raise SystemExit(2)
  return
 configure_windows(read(out/'EXPERIMENT_CONFIGURATION.json')['scenario'])
 from .evaluate import postprocess
 from .plots import plot
 import mujoco
 from unittest.mock import patch
 with patch.object(mujoco,'mj_step',side_effect=AssertionError('POSTPROCESS_CANNOT_ADVANCE_PHYSICS')):
  postprocess(out);plot(out)
 env=dict(os.environ,PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',PAPER_V3_OUT=str(out))
 with (out/'logs/TESTS.log').open('w') as log:code=subprocess.call([sys.executable,'-B','-m','pytest','tests/demo/test_ablation_b0_b3_paper_v3.py','-q','-p','no:cacheprovider'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
 write(out/'audit/TEST_RESULTS.json',dict(exit_code=code,log='logs/TESTS.log'))
 from .validate import validate
 if not validate(out)['passed']:raise SystemExit(2)
