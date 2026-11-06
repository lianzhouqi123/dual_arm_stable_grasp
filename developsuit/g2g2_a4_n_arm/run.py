"""Lossless independent task runner; all failures preserve the valid prefix."""
import argparse,copy,gzip,pickle,time,traceback
from pathlib import Path
from unittest.mock import patch
import mujoco
import numpy as np
from developsuit.g2a_n3.measurement import NArmWrenchEstimator
from developsuit.g2a_n3.oracles import weld_oracle
from developsuit.g2b_n3.primary import blocks,decompose_contacts
from developsuit.runtime import local_fullband_plant as f
from developsuit.p4_s3b.recording import ArrayRecorder
from .common import *
from .runtime import Runtime,OWNED
from .audit import math_checks,model_checks

def snapshot(rt,path,metadata=None):
 with gzip.open(path,'wb',compresslevel=1) as stream:
  pickle.dump(dict(data=rt.data,calibration=rt.calibration,state={k:getattr(rt,k) for k in OWNED},network=rt.network,acquisition=rt.acquisition,observer_count=rt.observer.estimate_count,metadata=metadata,config=config()),stream,protocol=5)

def capture(rt,p,q,v,observer):
 m,d=rt.model,rt.data;n=rt.n;payload=m.body('transport_object').id;adr=m.joint('transport_object_freejoint').dofadr[0];qa=m.joint('transport_object_freejoint').qposadr[0]
 geometry=rt.kinematic_snapshot();points=np.array([geometry.site_xpos[e['eef']] for e in rt.entries]);com=geometry.xipos[payload].copy();G=np.hstack(blocks(com,points))
 contacts=observer.estimate(rt.acquisition.last_packets);parts=decompose_contacts(contacts,G);truth=weld_oracle(m,d,rt.entries)
 row={k:np.asarray(value).copy() for k,value in p.items() if isinstance(value,(np.ndarray,int,float,bool,np.integer))}
 desired=p['primary_W_o_desired'][0].copy();desired[3:]+=np.cross(p['estimated_COM'][0]-com,desired[:3]);desired[:3]-=m.body_mass[payload]*m.opt.gravity
 actual=d.actuator_force[rt.actuators].copy();weld=[]
 for e in rt.entries:
  mask=(d.efc_type[:d.nefc]==mujoco.mjtConstraint.mjCNSTR_EQUALITY)&(d.efc_id[:d.nefc]==e['equality']);values=d.efc_pos[:d.nefc][mask]
  if values.shape!=(6,):raise RuntimeError('WELD_CONSTRAINT_ROWS_LOST')
  weld.append(values.copy())
 velocities=[];accelerations=[]
 for e in rt.entries:
  vv=np.zeros(6);aa=np.zeros(6)
  mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_SITE,e['eef'],vv,0);mujoco.mj_objectAcceleration(m,d,mujoco.mjtObj.mjOBJ_SITE,e['eef'],aa,0)
  velocities.append(np.r_[vv[3:],vv[:3]]);accelerations.append(np.r_[aa[3:],aa[:3]])
 row.update(qpos=q,qvel=v,post_qpos=d.qpos.copy(),post_qvel=d.qvel.copy(),native_qacc=d.qacc.copy(),native_qacc_warmstart=d.qacc_warmstart.copy(),
  native_ctrl=d.ctrl.copy(),native_sensor=d.sensordata.copy(),native_qfrc_constraint=d.qfrc_constraint.copy(),
  native_nefc=d.nefc,native_ncon=d.ncon,payload_pose=d.qpos[qa:qa+7].copy(),
  payload_twist=d.qvel[adr:adr+6].copy(),object_error=f._pose_error(p['desired_payload_pose'],d.qpos[qa:qa+7]),
  formal_contact_completed=contacts,Physical_Internal=parts['Internal'],Physical_Common=parts['Common'],G=G,P_I=parts['projector'],
  Common_desired_primary=desired,Physical_Common_error=parts['Common']-desired,Physical_Common_stitched_error=parts['Common']-G@p['desired_contact'].ravel(),
  ground_contact_crosscheck=truth['at_eef'],observer_weld_error=contacts-truth['at_eef'],weld_constraint_force=truth['multipliers'],
  weld_active=np.array([d.eq_active[e['equality']] for e in rt.entries]),weld_constraint_residual=np.array(weld),
  solver_niter=d.solver_niter.copy(),warning_count=sum(w.number for w in d.warning),
  applied_torque=actual,requested_torque=p['torque_requested'].reshape(n,6),
  torque_rate=p['torque_rate'].reshape(n,6),actual_EEF_velocity=np.array(velocities),actual_EEF_acceleration=np.array(accelerations),
  payload_qfrc_applied=d.qfrc_applied[adr:adr+6].copy(),payload_xfrc_applied=d.xfrc_applied[payload].copy(),
  finite=bool(np.isfinite(np.r_[d.qpos,d.qvel,d.qacc,actual.ravel(),contacts.ravel()]).all()))
 limits=config()['monitor_limits']
 row['reference_exceeded']=np.array([np.any(p['reference_'+k+'_peak']>np.array(limits[k])*(1+1e-10)) for k in ('position','velocity','acceleration','jerk')])
 row['geometry_source']=p['geometry_source']
 row['task_tracking_tolerance_exceeded']=bool(np.linalg.norm(row['object_error'][:3])>.003 or np.linalg.norm(row['object_error'][3:])>np.deg2rad(2))
 row['torque_decomposition_error']=p['torque_requested']-(p['nominal_bias']+p['tau_static_payload']+p['tau_primary_self']+p['tau_A4_self_delta']+p['tau_P']+p['tau_D']+p['RBF_torque'])
 return row

def run(label):
 np.random.seed(config()['seed']);folder=OUT/label;start=8500;stop=36000
 with gzip.open(folder/'ARCHIVED_INITIAL.pkl.gz','rb') as stream:archived=pickle.load(stream)
 m=archived['data'].model;d=mujoco.MjData(m);mujoco.mj_copyData(d,m,archived['data'])
 rt=Runtime(m,d,folder/'model.xml',archived['calibration'],archived)
 write(folder/'MATH_AUDIT.json',math_checks());model_checks(rt,archived,label)
 with np.load(folder/'TASK_SCHEDULE.npz') as z:schedule={k:z[k].copy() for k in z.files}
 snapshot(rt,folder/'INITIAL.pkl.gz',dict(stage='before first formal task step',initial_archive=read(folder/'INPUT_PROVENANCE.json')))
 arrays=ArrayRecorder(stop-start);observer=NArmWrenchEstimator(m,rt.entries);ledger=[];contacts=[];steps=0;failure=None;near=0;begin=time.perf_counter()
 cached=mujoco.MjData(m);source=mujoco.mj_step;last_candidate=None
 def advance(model,data,*args,**kwargs):
  nonlocal steps
  if model is not m or data is not d or args or kwargs:raise RuntimeError('UNEXPECTED_PHYSICAL_STEP')
  before=float(data.time);source(model,data);steps+=1;ledger.append((before,float(data.time)))
 with patch.object(mujoco,'mj_step',advance):
  for idx in range(start,stop):
   saved=rt.owned();acq=copy.deepcopy(rt.acquisition);mujoco.mj_copyData(cached,m,d);q=d.qpos.copy();v=d.qvel.copy();before=steps;rt.last_candidate=None;p=None;row=None;wall=time.perf_counter()
   try:
    desired=[schedule[k][idx] for k in ('desired_pose','desired_twist','desired_acceleration')]
    p=rt.compute(*desired,task_time=idx*DT);rt.apply(p,schedule['mount_reference'][idx]);row=capture(rt,p,q,v,observer)
    row['python_full_tick_s']=time.perf_counter()-wall;arrays.append(row)
    contacts.append([dict(geom1=int(c.geom[0]),geom2=int(c.geom[1]),dist=float(c.dist),position=c.pos.copy(),frame=c.frame.copy()) for c in d.contact])
    if steps!=before+1 or abs(ledger[-1][1]-ledger[-1][0]-DT)>1e-9:raise RuntimeError('PHYSICAL_CADENCE_FAILURE')
    if not row['finite']:raise RuntimeError('NONFINITE_PHYSICAL_STATE')
    if row['warning_count']:raise RuntimeError('SOLVER_WARNING')
    if not row['weld_active'].all():raise RuntimeError('WELD_INACTIVE')
    if not np.array_equal(row['applied_torque'],row['requested_torque']):raise RuntimeError('APPLIED_REQUESTED_TORQUE_MISMATCH')
    if np.max(abs(row['applied_torque']))>=80:raise RuntimeError('APPLIED_TORQUE_HARD_LIMIT')
    if np.any(row['payload_qfrc_applied']) or np.any(row['payload_xfrc_applied']):raise RuntimeError('IDEAL_PAYLOAD_SUPPORT')
    payload=m.body('transport_object').id
    if any(payload in m.geom_bodyid[np.array(c.geom)] for c in d.contact):raise RuntimeError('UNDECLARED_PAYLOAD_CONTACT')
    if np.max(abs(row['command_reconstruction_error']))>1e-9 or np.max(abs(row['torque_decomposition_error']))>1e-9:raise RuntimeError('COMMAND_DECOMPOSITION_MISMATCH')
    near=near+1 if np.max(abs(row['applied_torque']))>=78.4 else 0
    if near>=20:raise RuntimeError('PERSISTENT_NEAR_SATURATION')
    if arrays.used%1000==0:
     tmp=folder/'RAW_PROGRESS.tmp.npz';arrays.save(tmp);tmp.replace(folder/'RAW_PROGRESS.npz')
     write(folder/'PROGRESS.json',dict(samples=arrays.used,physical_steps=steps,task_time=idx*DT,tracking_exceed_rows=int(np.sum(arrays.values()['task_tracking_tolerance_exceeded']))))
     print(label,arrays.used,'/27500',idx*DT,flush=True)
   except Exception as exc:
    candidate=rt.last_candidate
    failure=dict(task_time=idx*DT,index=idx-start,global_index=idx,native_time=float(d.time),error=repr(exc),physical_step_taken=steps>before,physical_steps=steps,samples=arrays.used,
     candidate_torque_peak_Nm=float(np.max(abs(candidate['torque_requested']))) if candidate else None,
     candidate_torque_finite=bool(np.isfinite(candidate['torque_requested']).all()) if candidate else None)
    write(folder/'FAILURE.json',failure);snapshot(rt,folder/'FIRST_FAILURE.pkl.gz',failure)
    if candidate:np.savez_compressed(folder/'FAILED_CANDIDATE.npz',**{k:val for k,val in candidate.items() if isinstance(val,(np.ndarray,int,float,bool,np.integer))})
    rt.install(saved);rt.acquisition=acq;mujoco.mj_copyData(d,m,cached);snapshot(rt,folder/'LAST_VALID.pkl.gz',failure)
    if arrays.used:np.savez_compressed(folder/'PRE_FAILURE_200MS.npz',**{k:val[-200:] for k,val in arrays.values().items()})
    break
 arrays.save(folder/'RAW.npz');np.savez_compressed(folder/'STEP_LEDGER.npz',times=np.array(ledger));snapshot(rt,folder/'TERMINAL.pkl.gz',failure)
 with gzip.open(folder/'CONTACT_PAIRS.pkl.gz','wb') as stream:pickle.dump(contacts,stream,protocol=5)
 values=arrays.values();summary=dict(label=label,n=rt.n,requested_steps=27500,physical_steps=steps,samples=arrays.used,completed=failure is None and steps==27500,
  failure=failure,wall_s=time.perf_counter()-begin,tracking_exceed_rows=int(np.sum(values.get('task_tracking_tolerance_exceeded',[]))))
 write(folder/'SUMMARY.json',summary);write(folder/'COMMUNICATION_LEDGER.json',rt.network)
 print(summary,flush=True)

def main():
 p=argparse.ArgumentParser();p.add_argument('label',choices=list(CASES));args=p.parse_args()
 try:run(args.label)
 except Exception as exc:write(OUT/args.label/'HARNESS_FAILURE.json',dict(error=repr(exc),traceback=traceback.format_exc()));traceback.print_exc();raise
if __name__=='__main__':main()
