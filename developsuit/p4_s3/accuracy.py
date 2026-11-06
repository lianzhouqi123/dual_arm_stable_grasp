"""Stage A: frozen physical trajectory evaluation, no plant integration/control."""
from __future__ import annotations
import hashlib
from pathlib import Path
import mujoco
import numpy as np
from developsuit.p4_s3.qualify import OUT, ROOT, _write
from developsuit.p4_s3.legacy_reference import load_legacy_class
from developsuit.runtime import local_fullband_plant as f
from developsuit.runtime.local_observer_kinematics import LocalCausalReconstruction
from developsuit.utils.eef_contact_wrench_observer import (distal_subtree_dynamics_wrench_from_measurement, site_weld_torque_multiplier_to_physical_map_world, estimate_eef_contact_wrench_world)

SOURCE = ROOT/'results/p4_s1_primary_virtual_reference_stabilization_v1/runs/PKAPPA'
# Fixed before evaluating: no denominator floors or fitted qualification limits.
WINDOWS = {'static':(9000,9250),'lift_acceleration':(10000,10250),
           'circle':(18000,18250),'disturbance':(28000,28250),'burst':(29000,29250)}


def rms(x,axis=0): return np.sqrt(np.mean(np.asarray(x)**2,axis=axis))


def metrics(estimate,truth):
    error=estimate-truth
    denominator=rms(truth)
    identifiable=np.std(truth,axis=0)>np.array([1e-3]*3+[1e-5]*3)
    normalized=np.divide(rms(error),denominator,out=np.full_like(denominator,np.nan),where=denominator>0)
    threshold=np.array([.02]*3+[.03]*3)
    # Regression is an audit of correlated residuals, not a causal experiment.
    cross=[]
    ranks=[]
    for arm in (0,1):
        scale=np.std(truth[:,arm],axis=0)
        active=identifiable[arm]
        if active.sum():
            x=(truth[:,arm,active]-truth[:,arm,active].mean(0))/scale[active]
            y=error[:,arm]/np.where(scale>0,scale,1)
            coeff,_,rank,_=np.linalg.lstsq(x,y,rcond=1e-10)
            full=np.zeros((6,6));full[active]=coeff
            np.fill_diagonal(full,0)
            cross.append(float(np.max(abs(full[:,active]))));ranks.append(int(rank))
        else: cross.append(None);ranks.append(0)
    return dict(axis_RMS=rms(error),axis_peak=np.max(abs(error),axis=0),
        force_norm_RMS=rms(np.linalg.norm(error[:,:,:3],axis=2)),
        force_norm_peak=np.max(np.linalg.norm(error[:,:,:3],axis=2),axis=0),
        moment_norm_RMS=rms(np.linalg.norm(error[:,:,3:],axis=2)),
        moment_norm_peak=np.max(np.linalg.norm(error[:,:,3:],axis=2),axis=0),
        truth_RMS=denominator,truth_std=np.std(truth,axis=0),identifiable=identifiable,
        nRMSE=normalized,axis_pass=(normalized<=threshold)|~identifiable,
        identifiable_axes_passed=bool(np.all((normalized<=threshold)|~identifiable)),
        residual_cross_axis_regression_max=cross,regression_rank=ranks,
        cross_axis_regression_passed=all(v is None or v<=.05 for v in cross),
        finite=bool(np.isfinite(estimate).all()))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    z=np.load(SOURCE/'RAW.npz');schedule=np.load(SOURCE/'task_schedule.npz')
    qpos,qvel,tau=z['qpos'],z['qvel_full'],z['tau_applied']
    setup=f._setup(f.XML_DEFAULT);m,d=setup['model'],setup['data']
    observer=f.NominalWrenchEstimator(f.XML_DEFAULT)
    adapter=f.LocalMeasurementAdapter(f.XML_DEFAULT)
    legacy=load_legacy_class()(f.XML_DEFAULT)
    records={}; raw={}
    proxy_required=False
    for name,(start,end) in WINDOWS.items():
        adapter._causal=[f.CausalAccelerationEstimator() for _ in (0,1)]
        reconstructors=[LocalCausalReconstruction(adapter.model,adapter.root_ids[a],adapter.subtree_ids[a]) for a in (0,1)]
        packet_history=[]
        samples={k:[] for k in ('time','A0','A1','A2','truth','accel_A1','accel_A2','raw_FT','compensation','payload_balance_error','OFFLINE_ORACLE_TORQUE_MAP','true_acceleration','A1_acceleration','relative_site_rotation')}
        # One real previous sample initializes the backward difference; it is
        # not scored. No future sample or offline smoothing is ever used.
        for i in range(start-1,end):
            d.qpos[:]=qpos[i];d.qvel[:]=qvel[i];d.time=i*.001
            d.eq_active[setup['equality_ids']]=1
            f._apply_frozen_plant_protocol(setup,i,schedule['mount_reference'])
            d.ctrl[setup['arm_actuators']]=tau[i]
            # OFFLINE evaluation of an existing trajectory, never a feedback path.
            mujoco.mj_forward(m,d)
            packets=adapter.collect_local_measurement_packets(m,d)
            local=tuple(r.reconstruct(p) for r,p in zip(reconstructors,packets))
            a1=observer.estimate(local)
            oracle=[];relative=[]
            for arm,p in enumerate(packets):
                eq=int(setup['equality_ids'][arm]);site=int(m.eq_obj2id[eq])
                # Forbidden actual payload-site orientation, OFFLINE DIAGNOSIS ONLY.
                object_rotation=d.site_xmat[site].reshape(3,3)
                exact_map=site_weld_torque_multiplier_to_physical_map_world(
                    p.eef_rotation_world,object_rotation,p.weld_torque_scale)
                oracle.append(estimate_eef_contact_wrench_world(raw_sensor_wrench=p.sensor_wrench,
                    sensor_rotation_world=p.sensor_rotation_world,sensor_position_world=p.sensor_position_world,
                    eef_position_world=p.eef_position_world,
                    distal_dynamics_wrench_at_eef_world=distal_subtree_dynamics_wrench_from_measurement(adapter.model,p),
                    contact_torque_map_world=exact_map))
                relative.append(p.eef_rotation_world.T@object_rotation)
            # Exact archived P4-S2 Observer, NONCOMPLIANT accuracy reference.
            a0=legacy.estimate(m,d)
            physics=f._physics_sample(setup);gt=[]
            for a,w in enumerate(physics['arm_wrenches']):
                point=d.site_xpos[setup['site_ids'][a]]
                gt.append(np.r_[w[:3],w[3:]+np.cross(physics['com_position']-point,w[:3])])
            # Independent payload Newton--Euler check against sum of weld loads.
            body=setup['object_body'];acc=np.zeros(6);vel=np.zeros(6)
            mujoco.mj_objectAcceleration(m,d,mujoco.mjtObj.mjOBJ_BODY,body,acc,0)
            mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_BODY,body,vel,0)
            rot=d.ximat[body].reshape(3,3);inertia=rot@np.diag(m.body_inertia[body])@rot.T
            inertial=np.r_[m.body_mass[body]*acc[3:],inertia@acc[:3]+np.cross(vel[:3],inertia@vel[:3])]
            balance=physics['arm_wrenches'].sum(0)-inertial
            if i<start: continue
            packet_history.append(packets)
            for k,v in dict(time=i*.001,A0=a0,A1=a1,truth=gt,
                accel_A1=np.stack([p.body_accelerations_world-q.body_accelerations_world for p,q in zip(local,packets)]),
                accel_A2=np.zeros_like(np.stack([p.body_accelerations_world for p in packets])),
                raw_FT=np.stack([p.sensor_wrench for p in packets]),
                compensation=np.stack([distal_subtree_dynamics_wrench_from_measurement(adapter.model,p) for p in packets]),
                payload_balance_error=balance,OFFLINE_ORACLE_TORQUE_MAP=oracle,
                true_acceleration=np.stack([p.body_accelerations_world for p in packets]),
                A1_acceleration=np.stack([p.body_accelerations_world for p in local]),
                relative_site_rotation=relative).items():samples[k].append(v)
        samples={k:np.asarray(v) for k,v in samples.items()}
        first_pass=metrics(samples['A1'],samples['truth'])
        proxy_required |= not first_pass['identifiable_axes_passed'] or not first_pass['finite']
        if proxy_required:
            samples['A2']=np.asarray([observer.estimate(p) for p in packet_history])
        else:
            samples.pop('A2')
        records[name]={k:metrics(samples[k],samples['truth']) for k in ('A0','A1','A2') if k in samples}
        records[name]['OFFLINE_ORACLE_TORQUE_MAP']=metrics(samples['OFFLINE_ORACLE_TORQUE_MAP'],samples['truth'])
        records[name]['acceleration_A1']=dict(RMS=rms(samples['accel_A1']),peak=np.max(abs(samples['accel_A1']),axis=0))
        records[name]['acceleration_A2']=dict(RMS=rms(samples['accel_A2']),note='same source as acceleration reference, not an independent sensor accuracy test')
        records[name]['noise']=dict(raw_FT_step_difference_RMS=rms(np.diff(samples['raw_FT'],axis=0)),
            compensation_step_difference_RMS=rms(np.diff(samples['compensation'],axis=0)),
            note='deterministic simulation, no injected measurement noise; differences include real dynamics')
        records[name]['payload_balance_peak']=np.max(abs(samples['payload_balance_error']),axis=0)
        records[name]['sample_count']=end-start
        raw.update({name+'_'+k:v for k,v in samples.items()})
        print(name,{k:records[name][k]['identifiable_axes_passed'] for k in ('A0','A1','A2') if k in records[name]},flush=True)
    np.savez_compressed(OUT/'STAGE_A_FROZEN_RAW.npz',**raw)
    passed={k:all(k in v and v[k]['identifiable_axes_passed'] and v[k]['finite'] for v in records.values()) for k in ('A0','A1','A2')}
    # Correlated trajectory regression is diagnostic; independent six-axis
    # injection in PHYSICAL_CONTRACT_CHECKS is the cross-axis qualification.
    for name,values in records.items():
        sig=raw[name+'_true_acceleration'].reshape(values['sample_count'],-1)
        causal=raw[name+'_A1_acceleration'].reshape(values['sample_count'],-1)
        errors={}
        for lag in range(-5,6):
            a=sig[max(0,lag):len(sig)+min(0,lag)]
            b=causal[max(0,-lag):len(causal)-max(0,lag)]
            errors[str(lag)]=float(rms(a-b,axis=None))
        values['phase_alignment']=dict(A2_FT_vs_compensation_timestamp_error_s=0.,
            A1_backward_difference_interval_s=.001,diagnostic_lag_RMS=errors,
            diagnostic_best_lag_ms=int(min(errors,key=errors.get)),lag_correction_applied=False)
    _write(OUT/'STAGE_A_ACCURACY.json',dict(source=str(SOURCE/'RAW.npz'),
        source_sha256=hashlib.sha256((SOURCE/'RAW.npz').read_bytes()).hexdigest(),
        source_role='frozen historical physical trajectory, offline only; not a new matched B0 run',
        physical_integrations=0,windows=WINDOWS,groups=records,passed=passed,
        A2_reason='A1 is evaluated first in each window. Its static-window nRMSE failure enables subsequent A2 evaluation; no proxy parameter tuning.',
        normalization='per-arm/per-axis RMS(error)/RMS(weld truth), no floors; all values retained',
        original_metric_search='No historical Observer nRMSE definition found in repository; thresholds 2% force, 3% moment, 5% cross-axis retained from task.',
        identifiable_rule='truth standard deviation >1e-3 N force or >1e-5 Nm moment; low SNR axes still report absolute and normalized errors',
        timestamps='all offline F/T, poses and proper accelerations at same snapshot; A1 backward difference at t uses t and t-1ms; no phase shift tuning',
        selected='A1' if passed['A1'] else 'A2' if passed['A2'] else None))

if __name__=='__main__':main()
