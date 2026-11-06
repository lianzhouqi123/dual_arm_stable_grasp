"""Short supported physics, same-step exact diagnostic and causal packet replay."""
import gzip
import pickle
import traceback
from dataclasses import replace
from scipy.spatial.transform import Rotation
from .common import *
from .measurement import NArmAcquisition,NArmWrenchEstimator,torque_map
from .oracles import weld_oracle,payload_balance,native_B
from developsuit.g1_n3.grasp_math import grasp_matrix,internal_projection
from developsuit.utils.eef_contact_wrench_observer import (
    distal_subtree_dynamics_wrench_at_eef_world,distal_subtree_dynamics_wrench_from_measurement,
    site_weld_torque_multiplier_to_physical_map_world,estimate_eef_contact_wrench_world)
from developsuit.p4_s3b.observer import calibrated_contact_from_measurement


def run_case(name,*,yaw=0,axis=None,sign=0,count=150,amplitude=None):
    folder=OUT/'cases'/name;folder.mkdir(parents=True,exist_ok=False)
    m,d=make_state(yaw);entries=registry(m);support=d.qfrc_applied.copy()
    inherited_contacts={tuple(sorted((int(c.geom1),int(c.geom2)))) for c in d.contact}
    acquisition=NArmAcquisition(m,entries);observer=NArmWrenchEstimator(m,entries)
    rows=[];packets_saved=[];failure=None;physical_steps=0
    try:
        for k in range(count):
            # Synchronize current-state kinematics before positioning external COM
            # wrench. No post-integration forward or future acceleration is used.
            mujoco.mj_forward(m,d)
            input_=np.zeros(6)
            envelope=np.sin(np.pi*k/50)**2 if k<50 else 0.
            if axis is not None:input_[axis]=sign*amplitude*envelope
            d.qfrc_applied[:]=support
            payload=m.body('transport_object').id
            mujoco.mj_applyFT(m,d,input_[:3],input_[3:],d.xipos[payload],payload,d.qfrc_applied)
            sampleq,samplev,t=d.qpos.copy(),d.qvel.copy(),float(d.time)
            mujoco.mj_step(m,d);physical_steps+=1
            # Euler cache belongs to (sampleq,samplev,t), not integrated qpos.
            packets=acquisition.collect(m,d,sample_qpos=sampleq,sample_qvel=samplev,sample_time=t)
            estimate=observer.estimate(packets);oracle=weld_oracle(m,d,entries)
            balance=payload_balance(m,d,samplev,support,input_)
            exact=[];distal=[];old=[];gap=[];pose=[]
            for p,r in zip(packets,entries):
                inertia=distal_subtree_dynamics_wrench_at_eef_world(m,d,r['distal'],p.eef_position_world)
                distal.append(inertia)
                exact.append(calibrated_contact_from_measurement(p,inertia,torque_map(p)))
                old.append(estimate_eef_contact_wrench_world(raw_sensor_wrench=p.sensor_wrench,
                    sensor_rotation_world=p.sensor_rotation_world,sensor_position_world=p.sensor_position_world,
                    eef_position_world=p.eef_position_world,distal_dynamics_wrench_at_eef_world=inertia,
                    contact_torque_map_world=site_weld_torque_multiplier_to_physical_map_world(
                        p.sensor_rotation_world,d.site_xmat[r['payload_site']].reshape(3,3),p.weld_torque_scale)))
                gap.append(d.site_xpos[r['payload_site']]-d.site_xpos[r['robot_site']])
                e=p.eef_position_world;P=d.site_xpos[r['payload_site']]
                rg=d.site_xmat[r['robot_site']].reshape(3,3);rp=d.site_xmat[r['payload_site']].reshape(3,3)
                pose.append(np.r_[e-P,Rotation.from_matrix(rg@rp.T).as_rotvec()])
            points=np.array([p.eef_position_world for p in packets]);G=grasp_matrix(points,balance['COM_position']);PI=internal_projection(G)
            true=oracle['at_eef'];F=np.asarray(estimate).reshape(-1);trueF=true.reshape(-1)
            # Separate algebraic projection from physical input/balance errors.
            values=dict(time=t,available_time=float(d.time),qpos=sampleq,qvel=samplev,qacc=d.qacc.copy(),
                qpos_after=d.qpos.copy(),qvel_after=d.qvel.copy(),sensordata=d.sensordata.copy(),
                external_COM=input_,support_qfrc=support,applied_qfrc=d.qfrc_applied.copy(),
                raw_FT=np.array([p.sensor_wrench for p in packets]),exact=np.asarray(exact),candidate=np.asarray(estimate),legacy=np.asarray(old),
                exact_distal=np.asarray(distal),native_q=np.array([p.native_relative_quaternion for p in packets]),
                calibration=np.array([torque_map(p) for p in packets]),gap=np.asarray(gap),weld_pose_error=np.asarray(pose),
                G=G,PI=PI,common=G@F,common_truth=G@trueF,internal=(PI@F).reshape(3,6),internal_truth=(PI@trueF).reshape(3,6),
                GP=G@PI,G_internal=G@PI@F,projection_symmetry=PI-PI.T,projection_idempotence=PI@PI-PI,
                payload_contact_count=sum(int(m.geom_bodyid[c.geom1])==payload or int(m.geom_bodyid[c.geom2])==payload for c in d.contact),
                contact_count=d.ncon,warning_count=sum(w.number for w in d.warning),eq_active=d.eq_active.copy(),ctrl=d.ctrl.copy(),
                unexpected_contact=any(tuple(sorted((int(c.geom1),int(c.geom2)))) not in inherited_contacts or c.dist<-.0005 for c in d.contact),
                **{'oracle_'+k:v for k,v in oracle.items()},**balance)
            rows.append(values);packets_saved.append(packets)
            if not np.isfinite(np.r_[d.qpos,d.qvel,d.qacc,estimate.ravel()]).all() or values['warning_count'] or not all(d.eq_active[r['equality']] for r in entries):
                raise RuntimeError('finite/solver/weld condition failed')
            if np.max(np.linalg.norm(values['weld_pose_error'][:,:3],axis=1))>.0005 or np.max(np.linalg.norm(values['weld_pose_error'][:,3:],axis=1))>np.deg2rad(.1):
                raise RuntimeError('original G1 weld pose boundary exceeded')
            if values['payload_contact_count'] or values['unexpected_contact']:
                raise RuntimeError('unexpected contact in frozen collision-free bench')
            if np.max(abs(d.qvel))>1 or np.max(np.linalg.norm(true[:,:3],axis=1))>100 or np.max(np.linalg.norm(true[:,3:],axis=1))>20:
                raise RuntimeError('preregistered small-motion / original G1 force boundary exceeded')
    except Exception as exc:failure=dict(error=repr(exc),traceback=traceback.format_exc(),time_s=float(d.time))
    a={k:np.asarray([r[k] for r in rows]) for k in rows[0]} if rows else {}
    np.savez_compressed(folder/'RAW.npz',**a)
    with gzip.open(folder/'PACKETS.pkl.gz','wb',compresslevel=3) as f:pickle.dump(packets_saved,f,protocol=5)
    result=dict(name=name,yaw_deg=yaw,axis=axis,sign=sign,amplitude=amplitude,count=count,physical_steps=physical_steps,
        samples=len(rows),completed=failure is None and physical_steps==count,failure=failure,dt_s=DT,
        no_controller=True,fixture='constant initial qfrc_bias-qfrc_passive, no fixture feedback',
        nominal_matches_frozen_distal_inertias=True,window_s=count*DT)
    result['inherited_ground_contact_geom_pairs']=sorted(inherited_contacts)
    write(folder/'SUMMARY.json',result)
    print(name,'PASS' if result['completed'] else 'STOP',result['physical_steps'],flush=True)
    return result


def noise_and_preregister():
    assert json.loads((OUT/'G1_REPLAY_COMPARISON.json').read_text())['v1']['reproduced']
    # Physical noise floor measured before freezing any nonzero probe amplitude.
    result=run_case('zero',count=200)
    if not result['completed']:raise RuntimeError('zero-input fixture failed; no excitation authorized')
    a=load(OUT/'cases/zero/RAW.npz')
    noise=np.maximum(np.std(a['candidate'],axis=0),np.std(a['oracle_at_eef'],axis=0))
    scale=max(float(np.max(abs(a['raw_FT']))),1.)*np.finfo(float).eps
    effective=np.maximum(noise,scale)
    gates=dict(frozen_before_probes=True,noise_measured= noise,noise_numerical_resolution=scale,effective_noise=effective,
        noise_definition='max per-axis temporal std of zero-input observer and independent weld reference; resolution=max(abs(raw_FT),1)*machine_epsilon',
        force_amplitude_N=.1,moment_amplitude_Nm=.01,force_amplitude_rationale='G1 already qualified a0.1N pulse; zero floor many orders below response',
        moment_amplitude_rationale='0.01Nm small COM couple; compare actual per-arm response, never assign full external wrench to an arm',
        probe_steps=150,pulse_steps=50,pulse='sin(pi*k/50)^2 for k0..49; zero afterwards',
        dynamic_yaw_deg=[0,37],static_yaw_deg=[0,37,112],
        signed_gain_min=.97,signed_gain_max=1.03,cross_axis_max=.05,
        force_normalized_error_max=.02,moment_normalized_error_max=.03,response_SNR_min=20,
        rank_relative_tolerance=1e-7,regression_coordinates='6D responses scaled by [0.1N]*3+[0.01Nm]*3; estimate vs actual per-arm oracle, not vs externally commanded axis',
        original_G1_limits=dict(weld_position_m=.0005,weld_orientation_deg=.1,max_contact_F_N=100,max_contact_M_Nm=20),
        max_qvel=1,unexpected_contact_allowed=False,
        inherited_ground_contacts='G1 already contains12 zero-distance ground/base-cube contact points on3 geom pairs; retain these, reject new pairs / penetration>.5mm',
        oracle_balance_abs_F_N=1e-8,oracle_balance_abs_M_Nm=1e-8,
        static_J_abs=1e-10,n2_current_output_abs=1e-11,algebra_abs=1e-10,
        physics_case_count=25,total_max_new_physics_steps=3800,
        qualification_scope='200ms zero +24 independent150ms probes at two yaw poses; no36s or Primary')
    write(OUT/'NUMERICAL_QUALIFICATION_GATES.json',gates)
    print('Noise max',float(noise.max()),'probe design frozen before nonzero runs',flush=True)


def probes():
    gates=json.loads((OUT/'NUMERICAL_QUALIFICATION_GATES.json').read_text());summaries=[]
    for yaw in gates['dynamic_yaw_deg']:
        for axis in range(6):
            for sign in (1,-1):
                name=f'yaw{yaw}_{AXES[axis]}_{"pos" if sign==1 else "neg"}'
                result=run_case(name,yaw=yaw,axis=axis,sign=sign,count=gates['probe_steps'],
                    amplitude=gates['force_amplitude_N'] if axis<3 else gates['moment_amplitude_Nm'])
                summaries.append(result);write(OUT/'PROBE_SUMMARIES.json',summaries)
                if not result['completed']:raise RuntimeError('condition stopped; no increasing amplitude / changing solver')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('noise','probes'));a=p.parse_args()
    (noise_and_preregister if a.stage=='noise' else probes)()
