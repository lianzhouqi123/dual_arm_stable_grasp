"""Read-only independent RAW reconstruction and per-arm normalized paper metrics."""
import csv
import numpy as np
from scipy.spatial.transform import Rotation
from analysis.payload_com_metrics import com_tracking
from .common import *

FIELDS=['phase','method','position_rms_mm','position_peak_mm','orientation_rms_deg','internal_force_rms_N','internal_moment_rms_Nm','torque_rate_rms_Nm_s']
HEADERS=['Phase','Method','Position RMS (mm)','Position Peak (mm)','Orientation RMS (deg)','Internal Force RMS (N)','Internal Moment RMS (N·m)','Torque-rate RMS (N·m/s)']

def load(p):
 with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def csvwrite(p,rows,fields=None):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 fields=fields or list(dict.fromkeys(k for r in rows for k in r)) or ['status']
 with p.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(safe(rows))
def angle_error(z):
 actual=Rotation.from_quat(z['object_pose'][:,[4,5,6,3]])
 desired=Rotation.from_quat(z['desired_pose'][:,[4,5,6,3]])
 return (desired*actual.inv()).magnitude()

def position_tracking(z):
 return com_tracking(z['object_pose'],z['desired_pose'],actual_com_world=z['evaluation_payload_COM_world'])

def grasp_geometry(z):
 R=z['evaluation_payload_rotation_world'];com=z['evaluation_payload_COM_world']
 points=np.einsum('nji,naj->nai',R,z['actual_eef_pose_fresh'][:,:,:3]-com[:,None,:])
 G=np.tile(np.eye(6),(len(points),1,2))
 for i in range(2):
  r=points[:,i];b=G[:,3:,i*6:i*6+3]
  b[:,0,1]=-r[:,2];b[:,0,2]=r[:,1];b[:,1,0]=r[:,2];b[:,1,2]=-r[:,0];b[:,2,0]=-r[:,1];b[:,2,1]=r[:,0]
 return G

def internal_reconstruction(z):
 G=grasp_geometry(z);fc=z['F_contact'];fi=np.empty_like(fc)
 diag=dict(samples=len(G),minimum_rank=6,G_geometry_max_abs=0.,saved_PI_max_abs=0.,reconstruction_norm_max=0.,nullspace_norm_max=0.,idempotency_Frobenius_max=0.,symmetry_Frobenius_max=0.,SVD_pinv_max_abs=0.)
 for start in range(0,len(G),1000):
  gg=G[start:start+1000];P=np.eye(12)-gg.transpose(0,2,1)@np.linalg.solve(gg@gg.transpose(0,2,1),gg)
  current=(P@fc[start:start+1000,:,None])[:,:,0];fi[start:start+1000]=current
  diag['G_geometry_max_abs']=max(diag['G_geometry_max_abs'],float(np.max(abs(gg-z['grasp_matrix'][start:start+1000]))))
  diag['saved_PI_max_abs']=max(diag['saved_PI_max_abs'],float(np.max(abs(P-z['P_I'][start:start+1000]))))
  diag['reconstruction_norm_max']=max(diag['reconstruction_norm_max'],float(np.linalg.norm(current-z['F_I_phys'][start:start+1000],axis=1).max()))
  diag['nullspace_norm_max']=max(diag['nullspace_norm_max'],float(np.linalg.norm((gg@current[:,:,None])[:,:,0],axis=1).max()))
  diag['idempotency_Frobenius_max']=max(diag['idempotency_Frobenius_max'],float(np.linalg.norm(P@P-P,axis=(1,2)).max()))
  diag['symmetry_Frobenius_max']=max(diag['symmetry_Frobenius_max'],float(np.linalg.norm(P-P.transpose(0,2,1),axis=(1,2)).max()))
  diag['minimum_rank']=min(diag['minimum_rank'],int(np.min(np.linalg.matrix_rank(gg,tol=1e-12))))
  diag['SVD_pinv_max_abs']=max(diag['SVD_pinv_max_abs'],float(np.max(abs(P[0]-(np.eye(12)-np.linalg.pinv(gg[0],rcond=1e-12)@gg[0])))))
 diag['tolerances']=dict(reconstruction_norm=1e-9,nullspace_norm=1e-9,idempotency_Frobenius=1e-11,saved_PI=1e-11)
 diag['passed']=diag['minimum_rank']==6 and diag['reconstruction_norm_max']<1e-9 and diag['nullspace_norm_max']<1e-9 and diag['idempotency_Frobenius_max']<1e-11 and diag['saved_PI_max_abs']<1e-11
 return fi.reshape(-1,2,6),diag

def rates(z):
 tau=z['actual_applied_torque'];rate=np.empty_like(tau);rate[0]=z['actual_applied_rate'][0];rate[1:]=np.diff(tau,axis=0)/.001
 return rate

def phase_metrics(z,g,internal=None):
 if internal is None:internal,_=internal_reconstruction(z)
 pos=position_tracking(z)['error_norm_mm']
 rot=np.rad2deg(angle_error(z));rate=rates(z);tau=z['actual_applied_torque']
 main=[];per=[];cost=[];safety=[]
 for phase,(lo,hi) in WINDOWS.items():
  mask=(z['global_index']>=lo)&(z['global_index']<hi);count=int(mask.sum());base=dict(phase=phase,method=g,samples=count,expected_samples=hi-lo,complete_window=count==hi-lo)
  if not count:
   main.append(dict(base,**{key:None for key in FIELDS[2:]}));continue
  F=np.linalg.norm(internal[mask,:,:3],axis=2);M=np.linalg.norm(internal[mask,:,3:],axis=2);tv=tau[mask];dv=rate[mask]
  row=dict(base,position_rms_mm=float(np.sqrt(np.mean(pos[mask]**2))),position_peak_mm=float(np.max(pos[mask])),
   orientation_rms_deg=float(np.sqrt(np.mean(rot[mask]**2))),orientation_peak_deg=float(np.max(rot[mask])),
   internal_force_rms_N=float(np.sqrt(np.mean(F**2))),internal_moment_rms_Nm=float(np.sqrt(np.mean(M**2))),
   stacked_internal_force_rms_N=float(np.sqrt(np.mean(np.sum(F**2,axis=1)))),stacked_internal_moment_rms_Nm=float(np.sqrt(np.mean(np.sum(M**2,axis=1)))),
   torque_rate_rms_Nm_s=float(np.sqrt(np.mean(dv**2))),applied_torque_rms_Nm=float(np.sqrt(np.mean(tv**2))),
   applied_torque_peak_Nm=float(np.max(abs(tv))),torque_rate_peak_Nm_s=float(np.max(abs(dv))))
  main.append(row)
  for arm in range(2):
   per.append(dict(base,arm=arm+1,force_rms_N=float(np.sqrt(np.mean(F[:,arm]**2))),moment_rms_Nm=float(np.sqrt(np.mean(M[:,arm]**2))),
    force_peak_N=float(np.max(F[:,arm])),moment_peak_Nm=float(np.max(M[:,arm])),
    desired_preload_force_rms_N=float(np.sqrt(np.mean(np.sum(z['desired_preload_body'][mask,arm,:3]**2,axis=1)))),
    desired_preload_moment_rms_Nm=float(np.sqrt(np.mean(np.sum(z['desired_preload_body'][mask,arm,3:]**2,axis=1))))))
  first=int(np.flatnonzero(mask)[0]);previous=int(z['global_index'][first-1]) if first>0 else None
  cost.append(dict(base,scope='all_12_joints',arm='all',joint='all',applied_torque_rms_Nm=row['applied_torque_rms_Nm'],
   applied_torque_peak_Nm=row['applied_torque_peak_Nm'],torque_rate_rms_Nm_s=row['torque_rate_rms_Nm_s'],torque_rate_peak_Nm_s=row['torque_rate_peak_Nm_s'],
   boundary_previous_global_index=previous,boundary_torque_jump_peak_Nm=float(np.max(abs(tv[0]-tau[first-1]))) if first else None))
  for arm in range(2):
   for joint in range(6):
    j=arm*6+joint
    cost.append(dict(base,scope='joint',arm=arm+1,joint=joint+1,applied_torque_rms_Nm=float(np.sqrt(np.mean(tv[:,j]**2))),
     applied_torque_peak_Nm=float(np.max(abs(tv[:,j]))),torque_rate_rms_Nm_s=float(np.sqrt(np.mean(dv[:,j]**2))),
     torque_rate_peak_Nm_s=float(np.max(abs(dv[:,j]))),boundary_previous_global_index=previous,
     boundary_torque_jump_peak_Nm=float(abs(tv[0,j]-tau[first-1,j])) if first else None))
  safety.append(dict(base,position_3mm_exceeded_samples=int(np.sum(pos[mask]>3)),position_3mm_exceeded_s=float(.001*np.sum(pos[mask]>3)),
   orientation_2deg_exceeded_samples=int(np.sum(rot[mask]>2)),orientation_2deg_exceeded_s=float(.001*np.sum(rot[mask]>2)),
   requested_80Nm_exceeded_samples=int(np.sum(np.max(abs(z['requested_torque'][mask]),axis=1)>=80)),
   applied_80Nm_exceeded_samples=int(np.sum(np.max(abs(tv),axis=1)>=80)),
   requested_torque_peak_Nm=float(np.max(abs(z['requested_torque'][mask]))),applied_torque_peak_Nm=row['applied_torque_peak_Nm'],
   request_actual_difference_peak_Nm=float(np.max(abs(z['requested_torque'][mask]-tv))),
   weld_active_all=bool(z['weld_active'][mask].all()),finite_all=bool(z['finite'][mask].all()),
   warning_count_max=int(np.max(np.sum(z['warning_counts'][mask],axis=1))),orientation_peak_deg=row['orientation_peak_deg']))
 return dict(main=main,per_arm=per,execution=cost,safety=safety)

def relative(rows):
 result=[]
 for phase in WINDOWS:
  by={r['method']:r for r in rows if r['phase']==phase}
  for method,ref in [('B0','B1'),('B2','B1'),('B3','B1'),('B0','B3')]:
   a,b=by[method],by[ref]
   for metric in ('internal_force_rms_N','internal_moment_rms_Nm','position_rms_mm','orientation_rms_deg','torque_rate_rms_Nm_s'):
    valid=a.get('complete_window') and b.get('complete_window') and b.get(metric) not in (None,0)
    result.append(dict(phase=phase,method=method,reference=ref,metric=metric,value=a.get(metric),reference_value=b.get(metric),change_percent=100*(a[metric]/b[metric]-1) if valid else None))
 return result

def interactions(rows):
 result=[]
 for phase in WINDOWS:
  by={r['method']:r for r in rows if r['phase']==phase}
  for component,metric,unit in [('Force','internal_force_rms_N','N²'),('Moment','internal_moment_rms_Nm','(N·m)²')]:
   valid=all(r.get('complete_window') for r in by.values()) and len(by)==4
   diff=by['B0'][metric]**2-by['B2'][metric]**2-by['B3'][metric]**2+by['B1'][metric]**2 if valid else None
   result.append(dict(phase=phase,component=component,unit=unit,interaction_mean_square=diff,
    relative_to_B1_mean_square_percent=100*diff/by['B1'][metric]**2 if valid and by['B1'][metric] else None,
    interpretation='favorable non-additive' if diff is not None and diff<0 else 'unfavorable non-additive' if diff else 'additive' if diff==0 else 'unavailable'))
 return result

def formatted(row):return [str(row[k]) if k in ('phase','method') else 'NA' if row.get(k) is None or not row.get('complete_window') else f'{row[k]:.6f}' for k in FIELDS]

def postprocess(out):
 allrows={k:[] for k in ('main','per_arm','execution','safety')};projection={};coverage={};safety={};figurecurves={p:{} for p in WINDOWS}
 for g in GROUPS:
  folder=out/'raw'/g
  z=load(folder/'closed_loop.npz') if (folder/'closed_loop.npz').exists() else {}
  status=read(folder/'run_status.json') if (folder/'run_status.json').exists() else dict(completed=False,physical_steps=0)
  if 'time' not in z:
   for phase,(lo,hi) in WINDOWS.items():allrows['main'].append(dict(phase=phase,method=g,samples=0,expected_samples=hi-lo,complete_window=False,**{k:None for k in FIELDS[2:]}))
   coverage[g]=dict(passed=False,status=status,reason='No valid closed-loop prefix');continue
  fi,projection[g]=internal_reconstruction(z);values=phase_metrics(z,g,fi)
  for key in allrows:allrows[key]+=values[key]
  pre=load(folder/'pregrasp_timeseries.npz');ledger=load(folder/'step_ledger.npz')['times']
  fullindices=np.r_[pre['global_index'],z['global_index']]
  alltime=np.r_[pre['time'],z['time']]
  coverage[g]=dict(passed=bool(np.array_equal(fullindices,np.arange(36000)) and len(ledger)==36000 and status['completed']),
   status=status,pregrasp_samples=len(pre['time']),closed_loop_samples=len(z['time']),total_native_steps=len(ledger),
   global_indices_contiguous=bool(np.all(np.diff(fullindices)==1)),time_error_peak_s=float(np.max(abs(alltime-fullindices*.001))),
   step_duration_error_peak_s=float(np.max(abs(np.diff(ledger,axis=1)-.001))),windows={r['phase']:r['samples'] for r in values['main']})
  safety[g]=dict(status=status,finite_all=bool(z['finite'].all()),weld_all_active=bool(z['weld_active'].all()),
   native_warning_counts_max=np.max(z['warning_counts'],axis=0),
   request_actual_difference_max_Nm=float(np.max(abs(z['requested_torque']-z['actual_applied_torque']))),
   applied_rate_vs_legacy_max_Nm_s=float(np.max(abs(rates(z)[1:]-z['applied_rate'][1:]))),
   torque_reconstruction_max_Nm=float(np.max(abs(z['torque_reconstruction_error']))),
   command_reconstruction_max=float(np.max(abs(z['command_reconstruction_error']))))
  tracking=position_tracking(z);pos=tracking['error_norm_mm']
  for phase,(lo,hi) in WINDOWS.items():
   mask=(z['global_index']>=lo)&(z['global_index']<hi)
   figurecurves[phase][g+'_time']=z['time'][mask];figurecurves[phase][g+'_position_error_mm']=pos[mask]
   figurecurves[phase][g+'_global_index']=z['global_index'][mask]
   figurecurves[phase][g+'_position_error_COM_world_m']=tracking['error_world_m'][mask]
  del z
 allrows['main'].sort(key=lambda r:(list(WINDOWS).index(r['phase']),list(GROUPS).index(r['method'])))
 csvwrite(out/'ablation_phase_metrics.csv',[{k:r.get(k) if k in ('phase','method') or r.get('complete_window') else None for k in FIELDS} for r in allrows['main']],FIELDS)
 lines=['# B0–B3 Mechanism Ablation (10 Hz, 10 mm)','', '| '+' | '.join(HEADERS)+' |','|'+'|'.join(['---']*8)+'|']
 lines+=['| '+' | '.join(formatted(r))+' |' for r in allrows['main']]
 (out/'ablation_phase_metrics.md').write_text('\n'.join(lines)+'\n')
 for filename,key in [('ablation_per_arm_internal.csv','per_arm'),('ablation_execution_cost.csv','execution'),('ablation_phase_safety.csv','safety')]:csvwrite(out/filename,allrows[key])
 rel=relative(allrows['main']);inter=interactions(allrows['main'])
 csvwrite(out/'ablation_relative_changes.csv',rel);csvwrite(out/'ablation_factorial_interactions.csv',inter)
 csvwrite(out/'figures_data/internal_rms_values.csv',[dict(phase=r['phase'],method=r['method'],force_rms_N=r.get('internal_force_rms_N'),moment_rms_Nm=r.get('internal_moment_rms_Nm'),complete_window=r['complete_window']) for r in allrows['main']])
 for phase,data in figurecurves.items():np.savez_compressed(out/'figures_data'/f'{phase.lower()}_position_timeseries.npz',**data)
 write(out/'audit/RECOMPUTED_METRICS.json',allrows);write(out/'audit/PHYSICAL_INTERNAL_AUDIT.json',projection)
 write(out/'audit/SAMPLE_COVERAGE_AUDIT.json',coverage);write(out/'audit/SAFETY_AND_SOLVER_AUDIT.json',safety)
 from .audit import disturbance_audit,cross_experiment_audit
 disturbance_audit(out);cross_experiment_audit(out)
 from .report import report
 report(out,allrows,rel,inter)
 print('Independent RAW postprocessing complete:',len(allrows['main']),'paper rows',flush=True)
