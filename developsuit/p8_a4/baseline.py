"""Phase 0/1: no rollout, no historical output writers."""
from __future__ import annotations
import gzip
import hashlib
import json
import pickle
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from developsuit.p4_s3b.common import f,demo,write,safe
from developsuit.p4_s3b.recording import cached_physics
from developsuit.p4_s3b.runtime_tools import load_fixture
from developsuit.p8_a3.run import W,DT,FORCE,MOMENT,csv_write
from developsuit.p8_a3.analyze import trajectory_decomposition,spectral

ROOT=Path(__file__).resolve().parents[2]
A2=ROOT/'results/p8_a2_fullband_admittance_dynamic_compliance_v1'
A3=ROOT/'results/p8_a3_local_admittance_execution_authority_v1'
C9=ROOT/'results/p7_c9_caccavale_parameter_adequacy_v1'
OUT=ROOT/'results/p8_a4_control_architecture_causal_audit_v1'
STATES=('circle_18s','disturbance_28s')
WINDOWS={'circle_18s':(18000,18500),'disturbance_28s':(28000,28500)}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def load(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}


def historical_hashes():
    return {str(p.relative_to(ROOT)):sha(p) for folder in (A2,A3,C9)
            for p in sorted(folder.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}


def rms(x):return float(np.sqrt(np.mean(np.asarray(x)**2)))


def relative_motion(object_pose,eef,grasps,rotation=None):
    """Remove payload rigid rotation before comparing the two physical grasps."""
    R=Rotation.from_quat(object_pose[:,[4,5,6,3]]) if rotation is None else Rotation.from_matrix(rotation)
    p=R.inv().apply(eef[:,1,:3]-eef[:,0,:3])-(grasps[1,:3]-grasps[0,:3])
    A=Rotation.from_quat(eef[:,0,[4,5,6,3]])*Rotation.from_quat(grasps[0,[4,5,6,3]]).inv()
    B=Rotation.from_quat(eef[:,1,[4,5,6,3]])*Rotation.from_quat(grasps[1,[4,5,6,3]]).inv()
    theta=(R.inv()*B*A.inv()*R).as_rotvec()
    return np.c_[p,theta]


def unified_metrics(z,grasps,kind='ours',count=None):
    n=min(count or len(z['time']),len(z['time']))
    q={k:v[:n] for k,v in z.items()}
    if kind=='ours':
        fi=q['F_I_weld'];eef=q['actual_eef_pose'];tau=q['tau_actual'];rate=q['torque_rate_actual']
        common=q['Common_weld'];twist=q['actual_eef_twist'];vel=q['qvel_full'];warn=q['warning_count']
    else:
        fi=q['F_I_phys'];eef=q['actual_eef_pose_fresh'];tau=q['tau_applied'];rate=q['applied_rate']
        common=q['payload_common_wrench_world'];twist=q['eef_twist'];vel=q['qvel'];warn=q['solver_warning_count']
    rel=relative_motion(q['object_pose'],eef,grasps,q.get('payload_rotation') if kind=='ours' else None)
    ep=np.linalg.norm(q['object_error'][:,:3],axis=1);eo=np.linalg.norm(q['object_error'][:,3:],axis=1)
    cost=.5*DT*np.sum((fi*W)**2,axis=0)
    result=dict(samples=n,duration_s=n*DT,JI=float(np.sum(cost)),JI_per_component=cost,
        internal_force_RMS_N=rms(fi[:,FORCE]),internal_moment_RMS_Nm=rms(fi[:,MOMENT]),
        internal_force_peak_N=float(np.max(abs(fi[:,FORCE]))),internal_moment_peak_Nm=float(np.max(abs(fi[:,MOMENT]))),
        payload_position_RMS_m=rms(ep),payload_orientation_RMS_rad=rms(eo),
        payload_position_peak_m=float(np.max(ep)),payload_orientation_peak_rad=float(np.max(eo)),
        J_C_position_m2_s=float(DT*np.sum(ep**2)),J_C_orientation_rad2_s=float(DT*np.sum(eo**2)),
        common_joint_tolerance_fraction=float(np.mean((ep<=.003)&(eo<=np.deg2rad(2)))),
        physical_common_force_RMS_N=rms(common[:,:3]),physical_common_moment_RMS_Nm=rms(common[:,3:]),
        physical_common_axis_RMS=np.sqrt(np.mean(common**2,axis=0)),
        physical_common_frame='payload axes' if kind=='ours' else 'world; at actual payload COM',
        relative_position_vector_RMS_m=float(np.sqrt(np.mean(np.sum(rel[:,:3]**2,axis=1)))),
        relative_orientation_vector_RMS_rad=float(np.sqrt(np.mean(np.sum(rel[:,3:]**2,axis=1)))),
        relative_pose_axis_peak=np.max(abs(rel),axis=0),relative_pose_axis_RMS=np.sqrt(np.mean(rel**2,axis=0)),
        torque_RMS_Nm=rms(tau),torque_rate_RMS_Nm_s=rms(rate),torque_peak_Nm=float(np.max(abs(tau))),
        finite=bool(all(np.isfinite(v).all() for v in q.values() if v.dtype.kind=='f')),
        weld_all=bool(q['weld_active'].all()),solver_warning_count=int(np.max(warn)),
        timing_semantics='completed pre-control contact sample, about t-1ms' if kind=='ours' else 'fresh scratch forward at t, previous accepted torque',
        physical_contact_provenance='weld generalized reaction' if kind=='ours' else 'legacy nominal Observer, fresh evaluation; native weld crosscheck separately qualified')
    if kind=='ours':
        err=q['Common_weld']-q['Common_desired']
        result.update(common_wrench_error_force_RMS_N=rms(err[:,:3]),common_wrench_error_moment_RMS_Nm=rms(err[:,3:]),
            observer_weld_force_error_RMS_N=rms((q['F_contact_est_body']-q['F_contact_weld_body'])[:,FORCE]),
            observer_weld_moment_error_RMS_Nm=rms((q['F_contact_est_body']-q['F_contact_weld_body'])[:,MOMENT]),
            request_applied_error_peak_Nm=float(np.max(abs(q['tau_applied']-tau))))
    return safe(result)


def phase_zero_one(out):
    demo._configure()
    frozen=json.loads((A2/'PROTECTED_SCIENTIFIC_INPUTS.json').read_text())['source_hashes']
    source_match={p:sha(ROOT/p)==h for p,h in frozen.items()}
    if not all(source_match.values()):raise RuntimeError('Production/source differs from P8-A2 freeze')
    rt,context=load_fixture(A2/'initial_states/circle_18s.pkl.gz')
    grasps=np.asarray(context['calibration']['grasps'])
    schedule=load(C9/'initial/task_schedule.npz')
    task_match={k:np.array_equal(v,rt.schedule[k],equal_nan=True) for k,v in schedule.items()}
    with gzip.open(C9/'initial/initial_8_5s_mjdata.pkl.gz','rb') as stream:native=pickle.load(stream)
    initial_match={k:np.array_equal(getattr(native,k),context['initial'][k]) for k in
                   ('qpos','qvel','act','ctrl','qacc_warmstart','eq_active')}
    current=dict(kappa=[x.reference.kappa for x in rt.locals],reach_hz=rt.controller.v3.reach_cutoff_hz,
        reach_alpha=rt.controller.reach_filter_alpha,execution_natural_hz=rt._natural_hz,
        independent_5Hz_shaper=False,linear_virtual_spring_natural_hz=5.,R1=False,C2=False,
        implicit_reference_injection='w_new=(w_old+dt*qdd_star+dt*kappa*dq)/(1+dt*kappa)',
        kappa_location='RBF local VirtualJointReference, not an added modification to NTSMC equations',
        observer=type(rt.wrench_estimator).__name__)
    metrics={};reproduced={};primary={};history=json.loads((A3/'ALL_BRANCH_METRICS.json').read_text())
    for state in STATES:
        for config in ('B0','H0'):
            for port in ('ON','OFF'):
                key=f'{state}/{config}_{port}';z=load(A3/'causal'/state/f'{config}_{port}'/'RAW.npz')
                m=unified_metrics(z,grasps);metrics['Ours/'+key]=m
                old=history[key]
                mapping={'JI':'internal_JI','internal_force_RMS_N':'internal_force_RMS_N',
                    'internal_moment_RMS_Nm':'internal_moment_RMS_Nm','torque_RMS_Nm':'torque_RMS_Nm',
                    'torque_rate_RMS_Nm_s':'torque_rate_RMS_Nm_s','payload_position_RMS_m':'payload_position_RMS_m',
                    'payload_orientation_RMS_rad':'payload_orientation_RMS_rad',
                    'common_wrench_error_force_RMS_N':'Common_error_force_RMS_N',
                    'common_wrench_error_moment_RMS_Nm':'Common_error_moment_RMS_Nm'}
                errors={name:abs(m[name]-old[target]) for name,target in mapping.items()}
                reproduced[key]=dict(errors=errors,passed=all(x<1e-10 for x in errors.values()),
                    torque_closure_peak_Nm=float(np.max(abs(z['audit_torque_closure']))),
                    shadow_purity_all=bool(z['audit_purity_verified'].all()),source=sha(A3/'causal'/state/f'{config}_{port}'/'RAW.npz'))
            on=load(A3/'causal'/state/f'{config}_ON/RAW.npz');off=load(A3/'causal'/state/f'{config}_OFF/RAW.npz')
            parts=trajectory_decomposition(on,off);port=parts['same_state_port']
            primary[f'{state}/{config}']={k:dict(vector_RMS_Nm=float(np.sqrt(np.mean(np.sum(v**2,axis=(1,2))))),
                projection_along_port=float(np.sum(v*port)/max(np.sum(port**2),1e-30)),
                opposite_fraction=float(np.mean(np.sum(v*port,axis=(1,2))<0))) for k,v in parts.items()}
    write(out/'P8_A3_READONLY_RECOMPUTATION.json',dict(passed=all(v['passed'] for v in reproduced.values()),
        metrics=reproduced,primary_response=primary,physical_steps=0,historical_outputs_written=False))
    z=load(C9/'continuous/trajectory.npz')
    for state,(lo,hi) in WINDOWS.items():
        sub={k:v[(z['global_index']>=lo)&(z['global_index']<hi)] for k,v in z.items()}
        metrics['Caccavale/'+state]=unified_metrics(sub,grasps,'caccavale')
        np.savez_compressed(out/'comparison_data'/f'Caccavale_{state}.npz',**sub)
    metrics['Caccavale/full_cooperation']=unified_metrics(z,grasps,'caccavale')
    for name,lo,hi in (('Circle',17000,25000),('Disturbance',26000,32000)):
        sub={k:v[(z['global_index']>=lo)&(z['global_index']<hi)] for k,v in z.items()}
        metrics['Caccavale/'+name+'_full_stage']=unified_metrics(sub,grasps,'caccavale')
    checkpoints=native_crosschecks(out,z,rt)
    legacy_observer_error=max(x['weighted_FI_relative_error'] for x in checkpoints.values())
    model_same=sha(demo.XML_PATH)==sha(C9/'runtime_source/developsuit/assets/robots/mobile_robot.xml')
    gate=model_same and all(source_match.values()) and all(task_match.values()) and all(initial_match.values()) and all(v['passed'] for v in reproduced.values()) and legacy_observer_error<.01
    comparison=dict(phase0_passed=gate,model_xml_identical=model_same,
        actual_payload_mass_kg=float(rt.model.body_mass[rt.setup['object_body']]),physical_dt_s=float(rt.model.opt.timestep),
        C9_timestamp_dt_range=[float(np.min(np.diff(z['time']))),float(np.max(np.diff(z['time'])))],
        C9_model_audit_0_002_field='stale unconfigured XML default; executed engine and raw time increments are 0.001s',
        initial_8_5s_causal_mechanical_fields_equal=initial_match,task_schedule_equal=task_match,
        initial_8_5s_full_native_bitwise_identity_proven=False,
        initial_scope='All archived P8 initial mechanical fields match C9 native state; P8 context does not include a complete 8.5s native cache. Within-Ours Phase2 starts from full A3 18/28s snapshots.',
        state_18_28_same=False,state_caveat='Different closed-loop histories; Caccavale vs Ours at equal task times is descriptive, not a matched controller intervention',
        contact_projector='same Euclidean full12D I-pinv(G)G; body axes; moments at each EEF; robot-on-payload',
        cost_factor_W=W,quadratic_W_I=np.diag(W**2),cost_formula='0.5*dt*sum((W*FI)^2) = 0.5*dt*sum(FI.T@diag(W^2)@FI)',
        weight_warning='4.523821833545546 is the moment factor; the corresponding quadratic diagonal is its square, not that value itself',
        C9_low_internal_qualified=legacy_observer_error<.01,
        C9_native_checkpoints_weighted_relative_error_max=legacy_observer_error,
        C9_full_per_tick_weld_ground_truth_archived=False,
        C9_physical_qualification_scope='legacy fresh Observer raw reconstructs 12D; six native frozen-state fresh weld checks; no claim of all-tick bitwise weld equality',
        observer_equal=False,observer_difference='C9 legacy full-state nominal forward estimator; Ours packet-only local calibrated Observer',
        evaluation_phase_equal=False,phase_difference='C9 fresh scratch forward vs Ours completed sample; at 1ms this prevents bitwise inter-method contact comparison',
        communication_equal=False,communication='C9 1kHz centralized dual-arm wrench/state; Ours 1kHz local and 100Hz EEF motion exchange',
        lower_execution_equal=False,execution='C9 second-order CLIK + joint PID; Ours damped incremental J inverse + nominal self inertia + RBF',
        safety_common='same 80Nm and actuator/weld/solver bounds; 3mm/2deg is evaluation tolerance, not C9 hard safety',
        strict_architecture_only_causal_attribution_allowed=False,current_controller=current,
        historical_C9_Ours_no_R1_full36_is_current=False,
        history_warning='P7 comparison Ours uses older Observer/RBF source; full36 historical JI240.38 is not promoted to current formal Primary kappa2 performance')
    write(out/'BASELINE_COMPARABILITY.json',comparison)
    write(out/'PHASE0_1_METRICS.json',metrics)
    write(out/'CURRENT_ARCHITECTURE_SOURCE_AUDIT.json',current)
    # One bounded envelope, fixed using full prior C9 stages, never Phase2 results.
    mask=(z['global_index']>=17000)&(z['global_index']<32000)
    relative=relative_motion(z['object_pose'][mask],z['actual_eef_pose_fresh'][mask],grasps)
    p=rt.hf_nodes[0].parameters;dH0=np.asarray(p.displacement)*10
    peak=np.max(abs(relative),axis=0)
    # Equal allocation of a prior relative excursion to two independent arms.
    # At least a twofold envelope is a bounded challenge even if C9 is inside H0.
    scale=float(max(2.,np.ceil(np.max((.5*peak)/dH0))))
    registration=dict(states=list(STATES),window_steps=500,windows_ms=[10,50,250,500],
        maximum_branches=10,planned_branches=8,baseline=['OFF','ON'],A='ORACLE_INTERNAL',
        B='EXPANDED_TOLERANCE_ONLY',C_applied='NOT_QUALIFIED_UNLESS_UNIQUE_CAUSAL_COMPONENT_IS_IDENTIFIED',
        B_original_H0_displacement=dH0,B_scale_relative_H0=scale,B_displacement=dH0*scale,
        B_rule='max(2,ceil(max(0.5*C9 full Circle+Disturbance actual relative pose peak/H0 d)))',
        C9_relative_pose_axis_peak=peak,C9_prior_relative_range_inside_H0_pair_envelope=bool(np.all(peak<=2*dH0)),
        B_caveat='Changes virtual tolerance d and its nonlinear restoring edge scale; M/D/K0/ke/rho, velocity limit and execution omega are unchanged. This tests tolerance permission only, not shaper frequency or arbitrary reference gain.',
        meaningful_JI_reduction_percent=5.,small_effect_percent=1.,numerical_absolute_JI_floor=1e-8,
        common_position_tolerance_m=.003,common_orientation_tolerance_rad=float(np.deg2rad(2)),
        execution_cost_screen_max_torque_rate_ratio_to_ON=1.25,
        A_amplitude_control_trigger_weighted_RMS_ratio=1.05,
        A_amplitude_control='Only if raw Oracle weighted input RMS is >1.05 times same-state original residual RMS. Scalar beta=min(1,norm(W r)/norm(W rI)) each tick; separate offline Oracle control, unchanged virtual gains.',
        B_scale_upper_bound_for_this_study=4.,no_new_36s=True,no_parameter_scan=True,
        frozen_before_new_physics=True)
    if scale>4:registration['B_qualified']=False
    else:registration['B_qualified']=True
    write(out/'PREREGISTRATION.json',registration)
    mechanism_table(out)
    return gate,registration,grasps


def native_crosschecks(out,z,rt):
    m=rt.model;setup=dict(rt.setup);d=mujoco.MjData(m);setup['data']=d
    results={}
    for index in (9500,14500,17000,25000,26000,32000):
        path=C9/'continuous'/f'checkpoint_{index:05d}_mjdata.pkl.gz'
        with gzip.open(path,'rb') as stream:native=pickle.load(stream)
        mujoco.mj_copyData(d,m,native)
        with patch.object(mujoco,'mj_step',side_effect=AssertionError('Phase0 cannot integrate')):
            mujoco.mj_forward(m,d) # reproduce the old evaluation scratch phase only
            p=cached_physics(SimpleNamespace(model=m,data=d,setup=setup))
        old=z['F_I_phys'][index-8500];true=p['F_I_weld'];difference=true-old
        results[str(index)]=dict(time_s=float(d.time),native_sha256=sha(path),
            raw_qpos_exact=bool(np.array_equal(d.qpos,z['qpos'][index-8500])),
            legacy_FI=old,true_weld_FI=true,FI_absolute_error=difference,
            force_RMS_error_N=rms(difference[FORCE]),moment_RMS_error_Nm=rms(difference[MOMENT]),
            weighted_FI_relative_error=float(np.linalg.norm(W*difference)/max(np.linalg.norm(W*true),1e-12)),
            legacy_contact_peak_error=float(np.max(abs(p['F_contact_weld_body']-z['F_contact'][index-8500]))),
            physical_steps=0,scratch_forward=True)
    write(out/'C9_NATIVE_WELD_CROSSCHECK.json',results)
    return results


def mechanism_table(out):
    rows=[
        dict(mechanism='Internal feedback',Caccavale='1kHz centralized estimated dual-arm wrench; geometric nullspace split, desired Internal zero',
             Ours='1kHz local contact residual Fc_est-Fc_des; Fc_des includes support and Primary command',status='CODE-VERIFIED',hypothesis='H-FEEDBACK'),
        dict(mechanism='Virtual permission',Caccavale='External COM and per-arm Internal impedance references; no micrometre/milliradian d envelope',
             Ours='H0 d=[400um x3,2mrad x3], nonlinear edge at 0.6d; same M0/D0 and velocity limits as B0',status='CODE-VERIFIED',hypothesis='H-AUTHORITY'),
        dict(mechanism='Common regulation',Caccavale='Compliant External impedance; reference can deviate from desired path',
             Ours='NTSMC object inertia command and per-arm 3Hz reaching nominal self execution',status='CODE-VERIFIED',hypothesis='H-PRIMARY'),
        dict(mechanism='Joint execution',Caccavale='Second-order square-J CLIK, integrated qr/dqr, joint P/D/I torque',
             Ours='Damped J inverse incremental acceleration, Mqq*qdd_star, bias/contact Primary/RBF; qdd enters virtual joint speed',status='CODE-VERIFIED',hypothesis='H-AUTHORITY/H-PRIMARY'),
        dict(mechanism='Reference shaping',Caccavale='Implicit-D/Lie integration in External/Internal dynamics',
             Ours='No independent 5Hz shaper; omega=2pi*2.5 incremental execution. 5Hz is virtual K0 natural frequency',status='CODE-VERIFIED',hypothesis='H-AUTHORITY'),
        dict(mechanism='Actual EEF relative motion',Caccavale='Measured in archived physical EEF poses; payload rigid rotation removed',
             Ours='Measured in matched 18/28s histories; same definition',status='MEASURED',hypothesis='No causal mediation inferred'),
        dict(mechanism='Physical Internal',Caccavale='Low archived contact-derived 12D cost; native weld qualification, different estimator/sample phase',
             Ours='Actual weld 12D cost crosschecked with packet Observer',status='MEASURED',hypothesis='Cross-method gap is descriptive'),
        dict(mechanism='Why C9 is lower',Caccavale='Different reference dynamics, centralized feedback, PID, histories and tracking',
             Ours='Different architecture and stricter observed Circle tracking',status='UNRESOLVED',hypothesis='No unique root cause from historical comparison')]
    csv_write(out/'MECHANISM_COMPARISON.csv',rows)
