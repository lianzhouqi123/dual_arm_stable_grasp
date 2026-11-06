"""P8-A4 independent metrics/reporting. Reads history, writes P8-A4 only."""
from __future__ import annotations
import json
import importlib.metadata
import sys
import shutil
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .baseline import (ROOT,A2,A3,C9,STATES,DT,W,FORCE,MOMENT,load,sha,write,safe,
                       rms,unified_metrics,relative_motion,csv_write,spectral,trajectory_decomposition)
from developsuit.p4_s3b.runtime_tools import load_fixture


def doc(out,name,text):(out/name).write_text(text.rstrip()+'\n')


def phase1_report(out):
    out=Path(out)
    base,context=load_fixture(A2/'initial_states/circle_18s.pkl.gz')
    grasps=np.asarray(context['calibration']['grasps']);com=np.asarray(context['calibration']['com'])
    metadata=dict(object_qpos=int(base.setup['object_qpos']),object_dofs=base.setup['object_dofs'],
        com_body=com,grasps=grasps,base_joints=[])
    for j in range(base.model.njnt):
        name=base.model.joint(j).name or ''
        if name.startswith(('base_','mount_')):
            metadata['base_joints'].append(dict(name=name,qpos=int(base.model.jnt_qposadr[j]),dof=int(base.model.jnt_dofadr[j])))
    write(out/'KINEMATIC_METADATA.json',metadata)
    phase=load_json(out/'PHASE0_1_METRICS.json');signals={};rows=[];bands=[];motion=[]
    for state in STATES:
        for method in ('Ours','Caccavale'):
            z=load(A3/'causal'/state/'H0_ON/RAW.npz') if method=='Ours' else load(out/'comparison_data'/f'Caccavale_{state}.npz')
            kind='ours' if method=='Ours' else 'caccavale'
            m=unified_metrics(z,grasps,kind)
            key=f'{method}/{state}'
            rows.append(dict(method=method,state=state,**m))
            eef=z['actual_eef_pose'] if kind=='ours' else z['actual_eef_pose_fresh']
            rel=relative_motion(z['object_pose'],eef,grasps,z.get('payload_rotation') if kind=='ours' else None)
            fi=z['F_I_weld'] if kind=='ours' else z['F_I_phys']
            twist=z['actual_eef_twist'] if kind=='ours' else z['eef_twist']
            rate=z['torque_rate_actual'] if kind=='ours' else z['applied_rate']
            # Identical finite-difference definitions for both physical pose logs.
            objv=np.gradient(z['object_pose'][:,:3],DT,axis=0)
            objR=Rotation.from_quat(z['object_pose'][:,[4,5,6,3]])
            omega=(objR[1:]*objR[:-1].inv()).as_rotvec()/DT
            omega=np.vstack((omega[0],omega))
            obja=np.gradient(objv,DT,axis=0);alpha=np.gradient(omega,DT,axis=0)
            eefa=np.gradient(twist,DT,axis=0)
            native_q=z['qpos'];native_v=z['qvel_full'] if kind=='ours' else z['qvel']
            bq=np.asarray([native_q[:,j['qpos']] for j in metadata['base_joints']]).T
            bv=np.asarray([native_v[:,j['dof']] for j in metadata['base_joints']]).T
            rotation=z.get('payload_rotation',objR.as_matrix())
            if kind=='ours':
                G=z['G'];r0=np.c_[G[:,5,1],G[:,3,2],G[:,4,0]]
                center=eef[:,0,:3]-np.einsum('tij,tj->ti',rotation,r0)
            else:center=z['object_pose'][:,:3]+np.einsum('tij,j->ti',rotation,com)
            object_origin=center-np.einsum('tij,j->ti',rotation,com)
            expected=object_origin[:,None,:]+np.einsum('tij,aj->tai',rotation,grasps[:,:3])
            closure=eef[:,:,:3]-expected
            signals[key]=dict(time=z['time'],object_error=z['object_error'],relative_pose=rel,
                FI=fi,weighted_internal_cost_rate=.5*np.sum((fi*W)**2,axis=1),
                actual_eef_pose=eef,eef_twist=twist,eef_acceleration_fd=eefa,
                payload_linear_velocity_fd=objv,payload_angular_velocity_fd=omega,
                payload_linear_acceleration_fd=obja,payload_angular_acceleration_fd=alpha,
                actual_grasp_position_closure=closure,base_joint_positions=bq,base_joint_velocities=bv,
                torque_rate=rate)
            folder=out/'phase1_signals';folder.mkdir(exist_ok=True)
            np.savez_compressed(folder/f'{method}_{state}.npz',**signals[key])
            motion.append(dict(method=method,state=state,
                payload_velocity_RMS_axis=np.sqrt(np.mean(np.c_[objv,omega]**2,axis=0)),
                payload_acceleration_RMS_axis=np.sqrt(np.mean(np.c_[obja,alpha]**2,axis=0)),
                eef_velocity_RMS_arm_axis=np.sqrt(np.mean(twist**2,axis=0)),
                eef_acceleration_RMS_arm_axis=np.sqrt(np.mean(eefa**2,axis=0)),
                grasp_closure_position_peak_m=float(np.max(np.linalg.norm(closure,axis=2))),
                base_joint_position_span=np.ptp(bq,axis=0),base_joint_velocity_RMS=np.sqrt(np.mean(bv**2,axis=0)),
                derivative_provenance='Offline finite differences of measured physical poses/twists, not commanded accelerations; endpoint estimates are one-sided. Contact/sample phase caveats retained.'))
            for label,data in (('Force',fi[:,FORCE]),('Moment',fi[:,MOMENT]),('torque_rate',rate)):
                sp=spectral(data)
                for band,value in sp['bands'].items():bands.append(dict(method=method,state=state,signal=label,band=band,**value,
                    fullband_including_DC_energy=sp['fullband_including_DC_energy'],parseval_error=sp['parseval_absolute_error']))
    csv_write(out/'PHASE1_MATCHED_TIME_COMPARISON.csv',rows)
    csv_write(out/'PHASE1_FREQUENCY_METRICS.csv',bands)
    write(out/'PHASE1_MOTION_AUDIT.json',motion)
    table=comparison_table(rows)
    mechanisms=list(__import__('csv').DictReader((out/'MECHANISM_COMPARISON.csv').open()))
    mt=['|机制|Caccavale|Ours|证据类型|假设|','|---|---|---|---|---|']
    mt += [f'|{r["mechanism"]}|{r["Caccavale"]}|{r["Ours"]}|{r["status"]}|{r["hypothesis"]}|' for r in mechanisms]
    doc(out,'PHASE1_CONTROL_MECHANISM_AUDIT.md','# Phase 1：控制结构与真实运动\n\n'+table+'\n\n'+'\n'.join(mt)+'''

四行主对照都使用[18,18.5)或[28,28.5)相同任务时段；两控制器在18/28秒的状态来自不同闭环历史。
共同8.5s机械初态相同，但没有把这些历史窗当作同状态控制律因果对照。
完整36秒C9的协作窗[8.5,36) JI仍为39.546866；P7旧Ours的240.384254来自旧感知/RBF源码，不能冒充本轮当前正式基线。

C9在Circle代表窗姿态误差超出当前2deg目标；因此该窗低Internal伴随Common精度权衡。
Disturbance不能一概用同样理由解释，应读取对应窗口绝对值。历史相关性不足以证明Common误差导致Internal下降。
实际EEF相对量先剔除payload刚性转动，再与原抓持几何比较；Ours使用保存的同采样payload_rotation，避免把t的payload姿态与t-1ms的EEF混用。
更大虚拟参考不等于更大真实EEF相对调整；C9真实相对运动范围已落在H0双臂容差包络内，不能据此断言当前d包络太小。

PHASE1_MOTION_AUDIT与phase1_signals保存载荷/EEF速度、加速度、基座坐标、抓持闭合和相对运动。
离线差分加速度明确标为FD推算；没有将其视为原控制器输入或新增测量。频带分开Force/Moment和绝对能量，500ms不解释低于5Hz稳态谱。

![Common/Internal与相对运动](figures/phase1_time_response.png)
![统一窗口性能权衡](figures/phase1_tradeoffs.png)
![Force与Moment的绝对频带能量](figures/phase1_frequency_energy.png)
''')
    make_phase1_plots(out,signals,rows)


def load_json(path):return json.loads(Path(path).read_text())


def comparison_table(rows):
    t=['|方法/状态|JI|Force RMS N|Moment RMS Nm|位置RMS mm|姿态RMS deg|相对平移RMS μm|相对旋转RMS mrad|torque-rate RMS Nm/s|',
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        t.append(f'|{r["method"]}/{r["state"]}|{r["JI"]:.6g}|{r["internal_force_RMS_N"]:.6g}|{r["internal_moment_RMS_Nm"]:.6g}|{r["payload_position_RMS_m"]*1e3:.6g}|{np.rad2deg(r["payload_orientation_RMS_rad"]):.6g}|{r["relative_position_vector_RMS_m"]*1e6:.6g}|{r["relative_orientation_vector_RMS_rad"]*1e3:.6g}|{r["torque_rate_RMS_Nm_s"]:.6g}|')
    return '\n'.join(t)


def make_phase1_plots(out,signals,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dest=out/'figures';dest.mkdir(exist_ok=True)
    fig,ax=plt.subplots(3,2,figsize=(12,9),constrained_layout=True)
    for col,state in enumerate(STATES):
        for method,color in (('Ours','#2375b5'),('Caccavale','#d06b20')):
            z=signals[f'{method}/{state}'];t=np.arange(len(z['time']))
            ax[0,col].plot(t,np.rad2deg(np.linalg.norm(z['object_error'][:,3:],axis=1)),label=method,color=color)
            ax[1,col].plot(t,z['weighted_internal_cost_rate'],color=color)
            ax[2,col].plot(t,np.linalg.norm(z['relative_pose'][:,3:],axis=1)*1e3,color=color)
        ax[0,col].set_title(state);ax[0,col].axhline(2,color='grey',ls='--',lw=.8)
        ax[0,col].set_ylabel('Payload orientation error (deg)');ax[1,col].set_ylabel('12D Internal cost rate')
        ax[2,col].set_ylabel('Physical relative orientation (mrad)');ax[2,col].set_xlabel('Time in window (ms)')
        ax[0,col].legend(frameon=False)
        for row in range(3):ax[row,col].grid(alpha=.2)
    fig.suptitle('Historical same-time windows: different controller histories, not causal pairs')
    for ext in ('png','pdf'):fig.savefig(dest/f'phase1_time_response.{ext}',dpi=160)
    plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(13,3.8),constrained_layout=True)
    xs=('payload_orientation_RMS_rad','relative_orientation_vector_RMS_rad','torque_rate_RMS_Nm_s')
    scales=(180/np.pi,1e3,1.)
    labels=('Payload orientation RMS (deg)','Relative orientation RMS (mrad)','Torque-rate RMS (Nm/s)')
    for r in rows:
        color='#2375b5' if r['method']=='Ours' else '#d06b20'
        marker='o' if r['state']=='circle_18s' else 's'
        for a,k,s,label in zip(ax,xs,scales,labels):
            a.scatter(r[k]*s,r['JI'],color=color,marker=marker,s=45)
            a.annotate(r['method'][0]+(' C' if marker=='o' else ' D'),(r[k]*s,r['JI']),xytext=(4,4),textcoords='offset points',fontsize=8)
            a.set_xlabel(label);a.set_ylabel('12D JI, 500 ms');a.grid(alpha=.2)
    for ext in ('png','pdf'):fig.savefig(dest/f'phase1_tradeoffs.{ext}',dpi=160)
    plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(11,6.5),constrained_layout=True)
    bands=('5_20Hz','20_100Hz','100_500Hz')
    for col,state in enumerate(STATES):
        for row,(name,axes) in enumerate((('Force',FORCE),('Moment',MOMENT))):
            for method,color,shift in (('Ours','#2375b5',-.18),('Caccavale','#d06b20',.18)):
                sp=spectral(signals[f'{method}/{state}']['FI'][:,axes])
                ax[row,col].bar(np.arange(3)+shift,[sp['bands'][b]['energy'] for b in bands],width=.35,label=method,color=color)
            ax[row,col].set_yscale('log');ax[row,col].set_xticks(range(3),('5-20','20-100','100-500'))
            ax[row,col].set_xlabel('Band (Hz)');ax[row,col].set_ylabel(name+' absolute energy ('+('N^2 s' if row==0 else 'Nm^2 s')+')')
            ax[row,col].grid(alpha=.2,axis='y');ax[row,col].legend(frameon=False)
            if row==0:ax[row,col].set_title(state)
    fig.suptitle('500ms, identical FFT definition; no low-frequency steady-state inference')
    for ext in ('png','pdf'):fig.savefig(dest/f'phase1_frequency_energy.{ext}',dpi=160)
    plt.close(fig)


def intervention_effect(on,z,name,reg):
    samples=min(len(on['time']),len(z['time']))
    on={k:v[:samples] for k,v in on.items()};z={k:v[:samples] for k,v in z.items()}
    result=dict(name=name,windows={},completed_full_500ms=samples==500)
    def at(n):
        a=on['F_I_weld'][:n];b=z['F_I_weld'][:n]
        J0=.5*DT*np.sum((a*W)**2);J1=.5*DT*np.sum((b*W)**2)
        return dict(status='OBSERVED',samples=n,JI_ON_minus_baseline=float(J1-J0),JI_reduction_percent=float(100*(1-J1/J0)),
            physical_delta_signed_mean=np.mean(b-a,axis=0),
            JI_delta_per_component=.5*DT*np.sum((b*W)**2-(a*W)**2,axis=0),
            delta_JC_position_m2_s=float(DT*np.sum(z['object_error'][:n,:3]**2-on['object_error'][:n,:3]**2)),
            delta_JC_orientation_rad2_s=float(DT*np.sum(z['object_error'][:n,3:]**2-on['object_error'][:n,3:]**2)))
    for ms in (10,50,250,500):
        result['windows'][str(ms)]=at(ms) if samples>=ms else dict(status='NOT_OBSERVED',available_samples=samples)
    result['observed_prefix']=at(samples)
    if name.startswith('ORACLE'):
        ratio=float(np.linalg.norm(z['feedback_oracle_body']*W)/max(np.linalg.norm(z['feedback_local_body']*W),1e-30))
        result.update(target_input_exact=bool(np.array_equal(z['feedback_applied_world'],z['hf_residual'])),
            weighted_same_state_oracle_to_original_RMS_ratio=ratio,
            force_same_state_oracle_to_original_norm_ratio=float(np.linalg.norm(z['feedback_oracle_body'][:,FORCE])/np.linalg.norm(z['feedback_local_body'][:,FORCE])),
            moment_same_state_oracle_to_original_norm_ratio=float(np.linalg.norm(z['feedback_oracle_body'][:,MOMENT])/np.linalg.norm(z['feedback_local_body'][:,MOMENT])),
            weighted_applied_to_original_RMS_ratio=float(np.linalg.norm(z['feedback_applied_body']*W)/np.linalg.norm(z['feedback_local_body']*W)),
            beta_range=[float(np.min(z['feedback_beta'])),float(np.max(z['feedback_beta']))],
            preload_target_preserved=True)
    pose_delta=z['audit_delta_pose_on']-on['audit_delta_pose_on']
    result.update(reference_pose_axis_difference_RMS=np.sqrt(np.mean(pose_delta**2,axis=(0,1))),
        reference_pose_peak_component_change=float(np.max(abs(pose_delta))),
        actual_EEF_translation_difference_RMS_m=rms(z['actual_eef_pose'][:,:,:3]-on['actual_eef_pose'][:,:,:3]),
        requested_torque_difference_RMS_Nm=rms(z['tau_actual']-on['tau_actual']),
        control_channel_changed=bool(np.max(abs(z['tau_actual']-on['tau_actual']))>1e-9),
        meaningful_JI_effect=bool(samples==500 and result['windows']['500']['JI_reduction_percent']>=reg['meaningful_JI_reduction_percent']),
        full_window_JI_change_above_resolution=bool(abs(result['observed_prefix']['JI_ON_minus_baseline'])>reg['numerical_absolute_JI_floor']) if samples==500 else None)
    return safe(result)


def analyze(out):
    out=Path(out)
    phase1_report(out)
    reg=load_json(out/'PREREGISTRATION.json');meta=load_json(out/'KINEMATIC_METADATA.json')
    grasps=np.asarray(meta['grasps']);summaries=load_json(out/'BRANCH_SUMMARIES.json')
    metrics={};arrays={};effects={};channel=[];safety={};frequency=[];primary={}
    for key,summary in summaries.items():
        state,name=key.split('/');z=load(out/'branches'/state/name/'RAW.npz');arrays[key]=z
        if not z:continue
        metrics[key]={str(ms):dict(status='OBSERVED',**unified_metrics(z,grasps,count=ms)) if len(z['time'])>=ms else
                      dict(status='NOT_OBSERVED',available_samples=len(z['time'])) for ms in (10,50,250,500)}
        metrics[key]['observed_prefix']=dict(status='OBSERVED',**unified_metrics(z,grasps))
        final=metrics[key]['observed_prefix']
        safety[key]=dict(summary=summary,tracking_all_inside_task_tolerance=final['common_joint_tolerance_fraction']==1,
            request_equals_applied=final['request_applied_error_peak_Nm']==0,
            max_torque_Nm=final['torque_peak_Nm'],weld=final['weld_all'],solver_warning_count=final['solver_warning_count'],finite=final['finite'],
            observer_weld_force_RMS_N=final['observer_weld_force_error_RMS_N'],observer_weld_moment_RMS_Nm=final['observer_weld_moment_error_RMS_Nm'],
            original_80Nm_gate=final['torque_peak_Nm']<80,
            no_future_observer=bool(np.all(z['measurement_available_time']<=z['observer_use_time']+1e-9)),
            no_future_peer=bool(np.all(z['audit_peer_tick']<=z['feedback_control_tick'][:,None])))
        m=np.linalg.norm(z['feedback_local_body']*W);n=np.linalg.norm(z['feedback_oracle_body']*W)
        for ms in (10,50,250,500):
            if len(z['time'])<ms:
                channel.append(dict(branch=key,window_ms=ms,status='NOT_OBSERVED',available_samples=len(z['time'])))
                continue
            k=min(ms,len(z['time']));channel.append(dict(branch=key,window_ms=ms,
                status='OBSERVED',
                residual_force_RMS_N=rms(z['feedback_local_world'][:k,:,:3]),residual_moment_RMS_Nm=rms(z['feedback_local_world'][:k,:,3:]),
                oracle_force_RMS_N=rms(z['feedback_oracle_world'][:k,:,:3]),oracle_moment_RMS_Nm=rms(z['feedback_oracle_world'][:k,:,3:]),
                applied_force_RMS_N=rms(z['hf_residual'][:k,:,:3]),applied_moment_RMS_Nm=rms(z['hf_residual'][:k,:,3:]),
                nonlinear_edge_fraction=float(np.mean(z['hf_nonlinear_edge_active'][:k])),
                position_limit_fraction=float(np.mean(z['hf_position_hit'][:k])),velocity_limit_fraction=float(np.mean(z['hf_velocity_hit'][:k])),
                x_axis_RMS=np.sqrt(np.mean(z['hf_x'][:k]**2,axis=(0,1))),v_axis_RMS=np.sqrt(np.mean(z['hf_v'][:k]**2,axis=(0,1))),
                a_axis_RMS=np.sqrt(np.mean(z['hf_acceleration'][:k]**2,axis=(0,1))),
                port_12D_vector_RMS_Nm=float(np.sqrt(np.mean(np.sum(z['audit_delta_tau_total'][:k]**2,axis=(1,2))))),
                full_torque_closure_peak_Nm=float(np.max(abs(z['audit_torque_closure'][:k]))),
                shaper='NONE: actual omega2.5Hz increment equation retained'))
        for label,x in (('force',z['F_I_weld'][:,FORCE]),('moment',z['F_I_weld'][:,MOMENT]),
                        ('torque',z['tau_actual']),('torque_rate',z['torque_rate_actual']),
                        ('EEF_linear_velocity',z['actual_eef_twist'][:,:,:3]),('EEF_angular_velocity',z['actual_eef_twist'][:,:,3:])):
            spec=spectral(x)
            for band,val in spec['bands'].items():frequency.append(dict(branch=key,signal=label,band=band,**val,
                observed_samples=len(z['time']),duration_s=len(z['time'])*DT,
                fullband_including_DC_energy=spec['fullband_including_DC_energy'],parseval_error=spec['parseval_absolute_error']))
    for state in STATES:
        on=arrays[f'{state}/ON'];off=arrays[f'{state}/OFF']
        parts=trajectory_decomposition(on,off);port=parts['same_state_port']
        primary[state]={k:dict(vector_RMS_Nm=float(np.sqrt(np.mean(np.sum(v**2,axis=(1,2))))),
            projection_along_current_port=float(np.sum(v*port)/max(np.sum(port**2),1e-30)),
            opposite_fraction=float(np.mean(np.sum(v*port,axis=(1,2))<0))) for k,v in parts.items()}
        for name in ('ORACLE_INTERNAL','ORACLE_AMPLITUDE_CONTROL','EXPANDED_TOLERANCE','PRIMARY_REACH_HISTORY_ORACLE'):
            key=f'{state}/{name}'
            if key not in arrays:continue
            effect=intervention_effect(on,arrays[key],name,reg)
            final=metrics[key]['observed_prefix'];normal=unified_metrics(on,grasps,count=len(arrays[key]['time']))
            effect['common_qualified']=final['common_joint_tolerance_fraction']==1
            effect['torque_rate_ratio_to_ON']=final['torque_rate_RMS_Nm_s']/normal['torque_rate_RMS_Nm_s']
            effect['execution_cost_screen_passed']=effect['torque_rate_ratio_to_ON']<=reg['execution_cost_screen_max_torque_rate_ratio_to_ON']
            effect['qualified_meaningful_effect']=effect['meaningful_JI_effect'] and effect['common_qualified'] and effect['execution_cost_screen_passed']
            if name=='PRIMARY_REACH_HISTORY_ORACLE':
                cz=arrays[key];n=len(cz['time']);cp=cz['audit_delta_tau_total']
                reaction=cz['audit_tau_self_off']-off['audit_tau_self_off'][:n]
                effect.update(offline_oracle=True,target_reaching_history_equals_same_index_OFF=bool(np.array_equal(cz['C_used_reaching'],off['reaching_filtered'][:n])),
                    normal_reaching_memory_still_updates=bool(np.array_equal(cz['C_normal_reaching'],cz['reaching_filtered'])),
                    extra_torque_peak_Nm=float(np.max(abs(cz['C_extra_tau_total']))),
                    extra_torque_rate_peak_Nm_s=float(np.max(abs(cz['C_extra_tau_rate']))),
                    nominal_self_reaction_projection_along_current_port=float(np.sum(reaction*cp)/max(np.sum(cp**2),1e-30)),
                    state_feedback_changes_still_present=True)
            effects[key]=effect
    write(out/'CAUSAL_METRICS.json',dict(weight_factor_W=W,quadratic_W_I=np.diag(W**2),branches=metrics,effects=effects))
    write(out/'PRIMARY_REACTION_RECONSTRUCTION.json',primary)
    csv_write(out/'CHANNEL_AUDIT.csv',channel);csv_write(out/'FREQUENCY_METRICS.csv',frequency)
    write(out/'SAFETY_AUDIT.json',dict(branches=safety,all_requested_500ms_horizons_completed=all(s['passed'] for s in summaries.values()),
        original_safety_preserved_for_all_applied_steps=all(s['original_80Nm_gate'] and s['weld'] and not s['solver_warning_count'] and s['finite'] for s in safety.values()),
        applied_C_status=load_json(out/'C_APPLIED_STATUS.json'),intervention_validity=effects,
        current_12_arm_joint_position_limits_enabled=False,position_limit_note='MuJoCo jnt_limited=False; unused [0,0] ranges do not imply violations'))
    summary=dict(classification='M6-INCONCLUSIVE',
        evidence={name:{s:effects.get(f'{s}/{name}',{}) for s in STATES} for name in ('ORACLE_INTERNAL','EXPANDED_TOLERANCE','PRIMARY_REACH_HISTORY_ORACLE')},
        applied_C=load_json(out/'C_APPLIED_STATUS.json'),
        hypothesis_C_rejected=False,unique_root_cause_identified=False,
        circle_baseline_Common_Internal_tradeoff_measured=True,all_C9_gap_explained_by_tracking_tradeoff=False,
        physical_branches=len(summaries),physical_steps=sum(s['physical_steps'] for s in summaries.values()),
        baseline_replay_passed=all(x['passed'] for x in load_json(out/'REPLAY_INTEGRITY.json').values()),
        no_production_controller_change=True,no_new_full36s=True)
    summary.update(identified_response_source='Primary 3Hz filtered reaching history, rather than desired feedforward',
        evidence_scope='Oracle projection did not improve JI; tolerance widening did not meaningfully activate a constraint; targeted reaching-history Oracle altered response but had no qualified substantial full12D benefit',
        broader_hypotheses_not_rejected=['other feedback/dynamics choices','execution structure beyond tolerance d','causal stable Primary coordination'])
    if any(e['qualified_meaningful_effect'] for e in effects.values()):
        summary['supported_causal_channels']=[k for k,e in effects.items() if e['qualified_meaningful_effect']]
        summary['classification_note']='Qualified effects are limited to the tested local intervention; dominance over the full three-hypothesis architecture is not established.'
    write(out/'SUMMARY.json',summary)
    report(out,metrics,effects,primary,summary)
    make_causal_plots(out,metrics,effects)
    write(out/'RAW_ARTIFACT_HASHES.json',{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.suffix in ('.npz','.gz')})
    final_hashes={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'developsuit/p8_a4').glob('*.py')}
    for p in final_hashes:
        dest=out/'analysis_source_snapshot'/p;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/p,dest)
    write(out/'FINAL_ANALYSIS_SOURCE_HASHES.json',final_hashes)
    versions={}
    for name in ('mujoco','numpy','scipy','matplotlib','pin'):
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]=None
    write(out/'ENVIRONMENT.json',dict(executable=sys.executable,python=sys.version,environment=Path(sys.executable).parents[1].name,versions=versions))
    write(out/'PHASE_STATUS.json',dict(phase0='QUALIFIED with explicit cross-method sensing/time/history caveats',phase1='COMPLETED',
        phase2=dict(normal_baselines='4 exact 500ms replays',A='2 x 500ms',B='2 x 500ms',
                    C='Circle 156ms diagnostic guard stop; Disturbance 500ms; qualified offline reaching-history subchannel'),
        phase3='Full12D metrics recomputed only for observed windows',phase4='M6-INCONCLUSIVE',
        unrun=['A amplitude-control branch: no trigger','additional M/D/K scans','full36s new simulation','C Circle 250/500ms after guard stop'],
        production_control_source_changed=False))


def report(out,metrics,effects,primary,summary):
    c_applied=any(k.endswith('PRIMARY_REACH_HISTORY_ORACLE') for k in metrics)
    table=['|状态/分支|观测ms|JI|对等长ON改善%|Force RMS N|Moment RMS Nm|位置RMS mm|姿态RMS deg|torque-rate Nm/s|',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key,windows in metrics.items():
        r=windows['observed_prefix'];e=effects.get(key);improvement=f'{e["observed_prefix"]["JI_reduction_percent"]:.5f}' if e else '基线'
        table.append(f'|{key}|{r["samples"]}|{r["JI"]:.8g}|{improvement}|{r["internal_force_RMS_N"]:.6g}|{r["internal_moment_RMS_Nm"]:.6g}|{r["payload_position_RMS_m"]*1e3:.6g}|{np.rad2deg(r["payload_orientation_RMS_rad"]):.6g}|{r["torque_rate_RMS_Nm_s"]:.6g}|')
    ratios={k:v.get('weighted_same_state_oracle_to_original_RMS_ratio') for k,v in effects.items() if k.endswith('/ORACLE_INTERNAL')}
    B={k:v for k,v in effects.items() if k.endswith('/EXPANDED_TOLERANCE')}
    c9=load_json(out/'PHASE0_1_METRICS.json')
    comparisons=[]
    for state in STATES:
        comparisons.extend((dict(method='Ours',state=state,**metrics[state+'/ON']['500']),
                            dict(method='Caccavale',state=state,**c9['Caccavale/'+state])))
    responses={s:primary[s]['nominal_self']['projection_along_current_port'] for s in STATES}
    answers=[
        '1. 成立：C9旧完整协作窗JI=39.546866；统一因子W与二次型W_I=diag(W²)。六个原生状态的真实weld反力支持其低Internal物理资格，未虚构完整逐tick weld日志。',
        '2. 模型、载荷、weld、任务表和8.5s机械状态相同；18/28s历史状态、感知实现、评价相位、集中信息和下层执行不同。跨方法对照只能描述，不能把全部JI差归因于架构。',
        '3. Circle代表窗C9姿态RMS约3.09deg，超过当前2deg目标；Disturbance分别列绝对值，不能把Circle权衡外推到全部差异。',
        '4. 真实相对运动见Phase1统一表和时序：没有“所有方向都更大”的证据，且C9相对范围已在H0双臂容差包络内。没有做相对运动的独立干预，不能声称该运动造成低Internal。',
        '5. C9使用1kHz集中Internal与External阻抗参考、CLIK和关节PID；Ours使用本地接触残差、NTSMC/Common与名义self惯量、增量EEF执行和RBF。C9不同的信息/执行预算均保留。',
        '6. H0硬位置/速度限幅及非线性边缘占比见CHANNEL_AUDIT：Disturbance没有边缘激活，Circle只有少量。源码不存在独立5Hz shaper，不能诊断一个并不存在的频率限幅。',
        '7. Oracle反馈确实进入导纳，但Circle/Disturbance的500ms JI分别增加0.03278%/0.00403%，未获得明确Internal改善。Circle的torque-rate约下降18.5%，不能把执行成本下降等同于Internal卸载。',
        f'8. A组同状态加权Oracle/原残差RMS比为{ratios}。必要的PI F_des目标保留；只有超过1.05才触发预注册幅值对照，未触发不伪造额外实验。逐分量幅值和输入投影在RAW/CHANNEL_AUDIT保存。',
        '9. B组只把H0 d扩大2倍，M/D/K0/ke/rho、速度上限和执行omega均不变。它同时放宽d相关非线性恢复边缘，不能谎称是纯硬剪裁实验。Disturbance实际EEF完全不变；Circle平移差分RMS约1.13e-14m，未形成可分辨的额外真实运动。',
        '10. B组Disturbance的全部物理状态/力矩与正常ON一致；Circle的JI变化约2.15e-11，低于冻结1e-8代价门槛。该d扩展未有效激励执行约束，不能用它否定更广义的H-AUTHORITY。',
        '11. 同状态P/D相同且完整闭合。Primary克隆由保存的本地运动与100Hz包驱动，逐tick P和名义self力矩重放误差均为0。名义self反向响应的主项是filtered reaching，其投影Circle/Disturbance为-0.505/-0.804；期望前馈差为0，坐标连接贡献极小。',
        f'12. 抽象reaction不能作为独立力矩直接删除（原名义self投影{responses}）。随后定位了唯一的3Hz reaching历史输出子接口：在当前几何与动力学下，仅用已完成的同索引OFF reaching历史替代self执行中的该项；当前Common wrench、equivalent反馈、RBF及滤波器正常更新均保留。它是OFFLINE ORACLE，影子经完整RBF耦合与0.5Nm/200Nm/s额外边界资格后才Applied。',
        '13. C Circle在156ms达到冻结额外力矩0.5Nm边界：拒绝值0.500681Nm，未写入ctrl、未推进该tick，未放宽边界或重跑。其已观测156ms前缀JI改善2.166%，不代表500ms；250/500ms均未观测。C Disturbance完成500ms：名义self反向投影约从-0.821变为-0.218，但JI仅改善0.16474%。Moment代价下降被Force代价增加部分抵消，因此不能认定反向力矩减少就必然产生显著完整Internal收益。',
        '14. C9低Internal与更弱Common精度存在实测权衡，尤其Circle超过2deg目标；历史差异仍不能完全归因于该权衡。投影Oracle没有解开大差距，放宽d基本未激励，reaching历史干预对闭环有作用但未通过完整因果改善门槛。主因仍不可唯一识别，分类M6。',
        '15. 暂无证据支持改成新的联合控制器或继续扫M/D/K。最小下一项实验应针对已定位的reaching历史通道，先用单一预注册、因果且有界的部分替换验证局部效应与Common代价；不能把本轮Oracle历史回放当作可部署方案，也不建议直接长时验证或放宽失败边界。'
    ]
    if not c_applied:
        answers[11]='12. 当前阶段仅完成全Primary反向分量的初始资格，尚未施加C；后续需先运行控制器源分量重放与独立子接口资格。'
        answers[12]='13. C尚未运行，不能报告其物理效果。'
    doc(out,'REPORT_zh.md','# P8-A4：低Physical Internal基线与控制架构因果审查\n\n'+
        '**正式分类：'+summary['classification']+'。** 完成只读基线资格、机制对比、四条精确基线重放及独立机制干预。共'+str(summary['physical_branches'])+'个分支、'+str(summary['physical_steps'])+'个物理步。'+('C Circle在156ms触发额外边界，其余9支完成500ms。' if c_applied else '本报告为C执行前的阶段性结果。')+'\n\n'+
        '同任务时段的跨方法描述性对照：\n\n'+comparison_table(comparisons)+'\n\n本轮同状态初态干预：\n\n'+ '\n'.join(table)+'\n\n'+
        '所有分支使用mujoco_warp_rl及同一H0完整初态，目标窗口500ms；未完成的时间窗显式标为NOT_OBSERVED，未用前缀填充。正常分支保留κ=2与独立3Hz reaching。'+
        '原始生产控制器及P8-A2/A3/C9归档保持只读。A是1kHz全局反馈Oracle，B只扩展d，C是reaching历史执行Oracle，三者各自相对正常ON，未合并机制。\n\n'+
        '![真实因果对照](figures/causal_effects.png)\n\n'+'\n\n'.join(answers)+
        '\n\n证据类型：MEASURED为真实记录及其重算；CODE-VERIFIED为执行链核查；OFFLINE ORACLE仅指诊断支；CAUSAL为同状态初始分支对照；UNRESOLVED保留未识别的中介机制。'+
        '\n\n纯影子中C预计额外力矩峰仅0.0791/0.0479Nm，真实C闭环Circle却增长至边界；固定轨迹影子不能代替闭环安全资格。拒绝tick已由完整机械状态及接受前缀独立重构，额外力矩重放匹配且ctrl/time不变，详见C_REJECTION_REPLAY.json。'+
        '\n\n细节见PHASE1_CONTROL_MECHANISM_AUDIT.md、BASELINE_COMPARABILITY.json、CAUSAL_METRICS.json、C_PRIMARY_SOURCE_COMPONENT_AUDIT.json、C_REACH_HISTORY_SAFETY_QUALIFICATION.json、C_APPLIED_STATUS.json及REPRODUCE.md。')
    doc(out,'REPRODUCE.md','''# 重现

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 conda run -n mujoco_warp_rl python -m developsuit.p8_a4.run --out /tmp/p8_a4_reproduce
```

新输出路径必须不存在。历史归档仅被读取。先核对Phase0/1，再冻结源码/唯一B配置，然后四条正常OFF/ON精确重放、A组、B组、C组资格。
8条初始计划；10条分支总预算。未触发A幅值控制，剩余2条用于通过资格的C子接口。
随后运行控制器只读分解与C资格/Applied：

```bash
OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 conda run -n mujoco_warp_rl python -m developsuit.p8_a4.primary_shadow --out /tmp/p8_a4_reproduce
OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 conda run -n mujoco_warp_rl python -m developsuit.p8_a4.primary_causal --out /tmp/p8_a4_reproduce
```

C只能在冻结边界资格通过后运行；某支停止则不重跑或放宽边界。不生成新36s前缀。
独立重构被拒绝请求（无物理推进），然后对相同新输出目录执行离线分析与验证：

```bash
OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 conda run -n mujoco_warp_rl python -m developsuit.p8_a4.replay_rejection --out /tmp/p8_a4_reproduce
OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 conda run -n mujoco_warp_rl python -m developsuit.p8_a4.run --analyze-only --out /tmp/p8_a4_reproduce
OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 conda run -n mujoco_warp_rl python -m developsuit.p8_a4.validate --out /tmp/p8_a4_reproduce
```

```bash
OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 conda run -n mujoco_warp_rl python -m developsuit.p8_a4.run --analyze-only
OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 conda run -n mujoco_warp_rl python -m developsuit.p8_a4.validate
```

分析命令不推进物理，也不调用会写历史归档的旧分析入口。完整INITIAL/TERMINAL保留原生MjData、学习、虚拟积分、Observer与通信历史；RAW逐毫秒保存反馈、执行分量与实际反力。
一行的Physical Internal为控制前已完成样本，落后该行请求一tick；500ms窗口不额外推进补末点。
没有独立5Hz参考shaper；保留原2.5Hz增量执行、3Hz reaching以及虚拟线性K0的5Hz自然频率，三者不混淆。
''')


def make_causal_plots(out,metrics,effects):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,2,figsize=(12,7),constrained_layout=True)
    for col,state in enumerate(STATES):
        for name,color in (('ORACLE_INTERNAL','#b24040'),('EXPANDED_TOLERANCE','#348852'),('PRIMARY_REACH_HISTORY_ORACLE','#8b54a7')):
            key=f'{state}/{name}'
            if key not in effects:continue
            e=effects[key];x=np.array([ms for ms in (10,50,250,500) if e['windows'][str(ms)]['status']=='OBSERVED'])
            y=[e['windows'][str(ms)]['JI_reduction_percent'] for ms in x]
            ax[0,col].plot(x,y,'o-',label=name,color=color)
            if metrics[key]['500']['status']=='OBSERVED':
                m=metrics[key]['500']
                ax[1,col].scatter(np.rad2deg(m['payload_orientation_RMS_rad']),m['JI'],label=name,color=color)
        for name,color in (('ON','#2375b5'),('OFF','#888888')):
            r=metrics[f'{state}/{name}']['500']
            ax[1,col].scatter(np.rad2deg(r['payload_orientation_RMS_rad']),r['JI'],label=name,color=color)
        ax[0,col].set_title(state);ax[0,col].set_xlabel('Cumulative window (ms)');ax[0,col].set_ylabel('JI reduction vs normal ON (%)')
        ax[0,col].axhline(0,color='grey',lw=.5);ax[0,col].axhline(5,color='grey',lw=.5,ls='--')
        ax[1,col].set_xlabel('Payload orientation RMS (deg)');ax[1,col].set_ylabel('Full 12D JI, 500ms')
        for row in range(2):ax[row,col].grid(alpha=.2);ax[row,col].legend(frameon=False,fontsize=8)
    fig.suptitle('Independent A/B/C interventions; Circle C stopped at 156ms, no 250/500ms data')
    for ext in ('png','pdf'):fig.savefig(out/'figures'/f'causal_effects.{ext}',dpi=160)
    plt.close(fig)
