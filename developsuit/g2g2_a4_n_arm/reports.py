"""Measured physical results, matched historical windows and frozen-method report."""
import json,gzip,pickle
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import *
PHASES={'Hold':(8.5,9.5),'Lift':(9.5,14.5),'FinalHold':(14.5,17),'Circle':(17,25),'Transition':(25,26),'Disturbance':(26,32),'Recovery':(32,36)}
NAMES={'N2_140':'A4-N2-140','N3_COM120':'A4-N3-SYMMETRIC','N3_ASYMMETRIC':'A4-N3-ASYMMETRIC','N4_SYMMETRIC':'A4-N4-SYMMETRIC','N3_SYMMETRIC':'A4-N3-HISTORICAL-O120'}
OLD_PATHS={'N2_140':G1/'N2_140/FULL_TASK/RAW.npz','N3_ASYMMETRIC':G1/'N3_ASYMMETRIC/FULL_TASK/RAW.npz','N4_SYMMETRIC':G1/'N4_SYMMETRIC/FULL_TASK/RAW.npz','N3_SYMMETRIC':B7R2/'N3_SECONDARY_FULL36/RAW.npz','N3_COM120':B7R2/'N3_SECONDARY_FULL36/RAW.npz'}
WEIGHT=np.array([1,1,1,4.523821833545546,4.523821833545546,4.523821833545546])
def md(name,text):(OUT/name).write_text(text+'\n')
def peak(x):return float(np.max(abs(x)))
def rms(x):return float(np.sqrt(np.mean(np.array(x)**2)))
def metric(z,sl=slice(None)):
 error=z['object_error_post'][sl] if 'object_error_post' in z else z['object_error'][sl]
 p=np.linalg.norm(error[:,:3],axis=1)*1000;r=np.rad2deg(np.linalg.norm(error[:,3:],axis=1));fi=z['Physical_Internal'][sl];tau=z['applied_torque'][sl];rate=z['torque_rate'][sl]
 return dict(samples=len(error),position_RMSE_mm=rms(p),position_peak_mm=float(p.max()),orientation_RMSE_deg=rms(r),orientation_peak_deg=float(r.max()),
  position_exceed_rows=int(np.sum(p>3)),orientation_exceed_rows=int(np.sum(r>2)),tolerance_exceed_rows=int(np.sum((p>3)|(r>2))),exceed_duration_s=float(np.sum((p>3)|(r>2))*.001),
  JI_weighted=.5*.001*float(np.sum((fi*WEIGHT)**2)),JI_force=.5*.001*float(np.sum(fi[:,:,:3]**2)),JI_moment=.5*.001*float(np.sum(fi[:,:,3:]**2)),
  Internal_force_axis_RMS=np.sqrt(np.mean(fi[:,:,:3]**2,axis=0)),Internal_force_axis_peak=np.max(abs(fi[:,:,:3]),axis=0),
  Internal_moment_axis_RMS=np.sqrt(np.mean(fi[:,:,3:]**2,axis=0)),Internal_moment_axis_peak=np.max(abs(fi[:,:,3:]),axis=0),
  Internal_force_peak_N=peak(np.linalg.norm(fi[:,:,:3],axis=2)),Internal_moment_peak_Nm=peak(np.linalg.norm(fi[:,:,3:],axis=2)),
  applied_torque_peak_Nm=peak(tau),torque_RMS_Nm=rms(tau),torque_rate_peak_Nm_s=peak(rate),torque_rate_RMS_Nm_s=rms(rate),
  Common_force_error_RMS_N=rms(np.linalg.norm(z['Physical_Common_error'][sl,:3],axis=1)),Common_moment_error_RMS_Nm=rms(np.linalg.norm(z['Physical_Common_error'][sl,3:],axis=1)))
def figsave(fig,name):
 (OUT/'figures').mkdir(exist_ok=True);fig.tight_layout();fig.savefig(OUT/'figures'/name,dpi=150);plt.close(fig)
def plots(label,z):
 t=z['task_time'];err=z['object_error'];n=len(CASES[label])
 fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True)
 axes[0].plot(t,np.linalg.norm(err[:,:3],axis=1)*1000);axes[0].axhline(3,color='r',ls='--');axes[0].set_ylabel('Payload position error (mm)')
 axes[1].plot(t,np.rad2deg(np.linalg.norm(err[:,3:],axis=1)));axes[1].axhline(2,color='r',ls='--');axes[1].set_ylabel('Payload attitude error (deg)');axes[1].set_xlabel('Task time (s)');fig.suptitle(label);figsave(fig,label+'_tracking.png')
 for field,suffix,units,scale in [('hf_x','admittance',['translation (mm)','rotation (mrad)'],1000),('A4_delta_acceleration','execution_delta',['linear (m/s2)','angular (rad/s2)'],1),('Physical_Internal','physical_internal',['force (N)','moment (Nm)'],1)]:
  data=z[field];fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True)
  for k in range(2):
   for i in range(n):axes[k].plot(t,np.linalg.norm(data[:,i,3*k:3*k+3],axis=1)*scale,label=f'arm {i+1}')
   axes[k].set_ylabel(units[k]);axes[k].legend(fontsize=8)
  axes[1].set_xlabel('Task time (s)');fig.suptitle(label);figsave(fig,label+'_'+suffix+'.png')
 fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True)
 for k in range(2):
  for j in range(3):axes[k].plot(t,z['Physical_Common'][:,3*k+j],label=['x','y','z'][j])
  axes[k].set_ylabel('Common '+('force (N)' if k==0 else 'moment (Nm)'));axes[k].legend()
 axes[1].set_xlabel('Task time (s)');figsave(fig,label+'_physical_common.png')
 fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True)
 for i in range(n):
  axes[0].plot(t,np.max(abs(z['requested_torque'][:,i,:]),axis=1),label=f'R{i+1} request')
  axes[0].plot(t,np.max(abs(z['applied_torque'][:,i,:]),axis=1),ls=':',alpha=.5)
  axes[1].plot(t,np.max(abs(z['torque_rate'][:,i,:]),axis=1))
 axes[0].axhline(80,color='r',ls='--');axes[0].legend(ncol=2,fontsize=8);axes[0].set_ylabel('Torque (Nm), actual dotted');axes[1].set_ylabel('Torque rate (Nm/s)');axes[1].set_xlabel('Task time (s)');figsave(fig,label+'_torque.png')
 fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True)
 for k,name in enumerate(('position','velocity','acceleration','jerk')):
  axes[0].plot(t,np.max(z['reference_'+name+'_peak']/np.array(config()['monitor_limits'][name]),axis=(1,2)),label=name)
 axes[0].axhline(1,color='r',ls='--');axes[0].legend(ncol=2);axes[0].set_ylabel('Conservative reference limit ratio')
 axes[1].plot(t,np.linalg.norm(z['A4_delta_acceleration'].mean(axis=1)[:,:3],axis=1),label='A4 linear EEF Common norm');axes[1].plot(t,z['task_tracking_tolerance_exceeded'].astype(int),label='task exceeded');axes[1].legend();axes[1].set_xlabel('Task time (s)');figsave(fig,label+'_monitoring.png')
 failure=OUT/label/'FAILURE.json'
 if not failure.exists() and np.any(z['task_tracking_tolerance_exceeded']):
  first=int(np.flatnonzero(z['task_tracking_tolerance_exceeded'])[0]);center=float(t[first]);mask=abs(t-center)<=.2
  write(OUT/label/'FIRST_TASK_TOLERANCE_EVENT.json',dict(task_time=center,index=first,position_error_mm=float(np.linalg.norm(err[first,:3])*1000),orientation_error_deg=float(np.rad2deg(np.linalg.norm(err[first,3:]))),command_rejected=False,physical_step_valid=True,classification='TASK_PERFORMANCE_FAILURE_MONITOR_ONLY',simulation_continued_to_36s=True))
  np.savez_compressed(OUT/label/'FIRST_TOLERANCE_EVENT_WINDOW.npz',**{key:z[key][mask] for key in z.files})
  fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True)
  axes[0].plot(t[mask],np.linalg.norm(err[mask,:3],axis=1)*1000);axes[0].axhline(3,color='r',ls='--');axes[0].set_ylabel('Position error (mm)')
  axes[1].plot(t[mask],np.max(abs(z['primary_acceleration'][mask]),axis=(1,2)),label='Primary');axes[1].plot(t[mask],np.max(abs(z['A4_delta_acceleration'][mask]),axis=(1,2)),label='A4 delta');axes[1].legend();axes[1].set_ylabel('Acceleration command peak')
  axes[2].plot(t[mask],np.max(abs(z['requested_torque'][mask]),axis=(1,2)),label='requested');axes[2].plot(t[mask],np.max(abs(z['applied_torque'][mask]),axis=(1,2)),ls=':',label='applied');axes[2].legend();axes[2].set_ylabel('Joint torque peak (Nm)');axes[2].set_xlabel('Task time (s)');figsave(fig,label+'_failure_zoom.png')
 if failure.exists():
  fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True);mask=t>=t[-1]-.2
  axes[0].plot(t[mask],np.max(abs(z['requested_torque'][mask]),axis=(1,2)));axes[0].axhline(80,color='r',ls='--');axes[0].set_ylabel('Requested torque peak (Nm)')
  axes[1].plot(t[mask],np.max(abs(z['primary_acceleration'][mask]),axis=(1,2)),label='Primary');axes[1].plot(t[mask],np.max(abs(z['A4_delta_acceleration'][mask]),axis=(1,2)),label='A4 delta');axes[1].legend();axes[1].set_xlabel('Task time (s)');figsave(fig,label+'_failure_zoom.png')

def analyze(label):
 folder=OUT/label;summary=read(folder/'SUMMARY.json');audit=read(folder/'INTERFACE_AUDIT.json');z=np.load(folder/'RAW.npz');t=z['task_time'];n=len(CASES[label]);count=len(t)
 if not count:return dict(label=label,classification=NAMES[label]+'-FAIL',summary=summary,empty=True)
 metrics=metric(z);phases={}
 for name,(a,b) in PHASES.items():
  mask=(t>=a-1e-9)&(t<b-1e-9);phases[name]=metric(z,mask) if mask.any() else dict(samples=0,status='NOT_REACHED')
 with np.load(folder/'STEP_LEDGER.npz') as l:ledger=l['times'].copy()
 epochs=int(np.sum(z['communication_deliveries']>0));epoch_expected=int(np.sum(z['tick']%10==0))
 controller=dict(Primary_acceleration_peak=peak(z['primary_acceleration']),A4_delta_peak=peak(z['A4_delta_acceleration']),
  local_state_peak_per_arm_axis=np.max(abs(z['hf_x']),axis=0),local_velocity_peak_per_arm_axis=np.max(abs(z['hf_v']),axis=0),
  local_PD_peak_per_arm_axis=np.max(abs(z['A4_local_feedback']),axis=0),physical_PD_peak_per_arm=np.max(abs(z['A4_physical_feedback']),axis=(0,2)),
  EEF_delta_peak_per_arm=np.max(abs(z['A4_delta_acceleration']),axis=(0,2)),EEF_Common_linear_RMS=rms(z['A4_delta_acceleration'].mean(axis=1)[:,:3]),
  old_REF1_peak=peak(z['old_REF1_delta']),old_Common_projection_peak=peak(z['old_Common_projection_delta']),
  internal_JTF_peak=peak(z['internal_JTF_torque']),LF_peak=peak(z['LF_torque']),ODE_residual_peak=peak(z['ODE_residual']),
  Primary_duplicate_reconstruction_peak=peak(z['command_reconstruction_error']),torque_reconstruction_peak=peak(z['torque_decomposition_error']),
  requested_applied_torque_delta=peak(z['requested_torque']-z['applied_torque']),
  communication_epochs=epochs,expected_epochs=epoch_expected,Primary_remote_deliveries=int(np.sum(z['communication_deliveries'])),
  expected_remote_deliveries=epoch_expected*n*(n-1),Primary_packet_age_peak_s=peak(z['primary_packet_age']),
  measurement_age_peak_s=peak(z['measurement_feedback_age']),local_executions_per_arm=count,
  RBF_updates_per_arm=z['local_RBF_update_counts'][-1]-z['local_RBF_update_counts'][0]+1,
  physical_dt_error_peak=peak(ledger[:,1]-ledger[:,0]-.001),
  actual_EEF_velocity_peak=peak(z['actual_EEF_velocity']),actual_EEF_acceleration_peak=peak(z['actual_EEF_acceleration']),
  secondary_participated=bool(np.all(np.max(abs(z['A4_physical_feedback']),axis=(0,2))>1e-14) and np.all(np.max(abs(z['A4_delta_acceleration']),axis=(0,2))>1e-14)),
  hard_realtime_claim=False)
 physics=dict(all_finite=bool(z['finite'].all()),all_weld_active=bool(z['weld_active'].all()),solver_warning_max=int(z['warning_count'].max()),
  weld_translation_peak_m=peak(z['weld_constraint_residual'][:,:,:3]),weld_native_rotation_residual_peak=peak(z['weld_constraint_residual'][:,:,3:]),
  Observer_weld_force_error_peak_N=peak(z['observer_weld_error'][:,:,:3]),Observer_weld_moment_error_peak_Nm=peak(z['observer_weld_error'][:,:,3:]),
  payload_ideal_force_peak=peak(z['payload_qfrc_applied'])+peak(z['payload_xfrc_applied']))
 geometry_exact=np.allclose(audit['actual_COM_angles_deg'],CASES[label],atol=1e-8) if label!='N3_SYMMETRIC' else None
 passed=bool(summary['completed'] and count==27500 and not metrics['tolerance_exceed_rows'] and physics['all_finite'] and physics['all_weld_active'] and not physics['solver_warning_max'] and controller['secondary_participated'] and controller['old_REF1_peak']==0 and controller['old_Common_projection_peak']==0 and controller['Primary_duplicate_reconstruction_peak']<1e-9 and controller['torque_reconstruction_peak']<1e-9 and controller['Primary_remote_deliveries']==controller['expected_remote_deliveries'])
 result=dict(label=label,classification=NAMES[label]+('-PASS' if passed else '-FAIL'),summary=summary,metrics=metrics,phases=phases,controller=controller,physics=physics,
  geometry_exact=bool(geometry_exact) if geometry_exact is not None else None,geometry_note='historical O120 baseline, not exact COM120' if label=='N3_SYMMETRIC' else 'specified COM geometry',
  initial_state_source=read(folder/'INPUT_PROVENANCE.json'),variant=config()['variant'],Internal_improvement_gate=False)
 with np.load(OLD_PATHS[label]) as old:
  shared=min(len(old['time']),count);old_metrics=metric(old,slice(0,shared));new_metrics=metric(z,slice(0,shared));
  comparison=dict(old_source=str(OLD_PATHS[label]),shared_samples=shared,old=old_metrics,A4=new_metrics,
   exact_geometry_and_mechanical_initial_match=label!='N3_COM120',Primary_state_match=label!='N3_COM120',
   A4_secondary_state_reset=True,comparison_scope='identical task-time prefix only; exact-COM120 differs from historical O120 geometry and state',
   JI_relative_change_pct=100*(new_metrics['JI_weighted']/old_metrics['JI_weighted']-1),
   torque_rate_relative_change_pct=100*(new_metrics['torque_rate_RMS_Nm_s']/old_metrics['torque_rate_RMS_Nm_s']-1),
   Internal_cost_increased=bool(new_metrics['JI_weighted']>old_metrics['JI_weighted']),
   position_peak_change_mm=new_metrics['position_peak_mm']-old_metrics['position_peak_mm'])
  result['historical_comparison']=comparison
 if label=='N4_SYMMETRIC':
  crossing=np.flatnonzero(abs(t-8.866)<1e-8)
  result['old_blocking_point']=dict(passed=bool(len(crossing)),old_rejected_torque_Nm=81.40729078483719,
   A4_requested_at_8_866_Nm=peak(z['requested_torque'][crossing[0]]) if len(crossing) else None)
 write(folder/'ANALYSIS.json',result);plots(label,z);z.close();return result

def table(rows,columns):
 return '|'+ '|'.join(k for k,_ in columns)+'|\n|'+'|'.join('---' for _ in columns)+'|\n'+'\n'.join('|'+ '|'.join(str(fn(r)) for _,fn in columns)+'|' for r in rows)

def geometry_plots():
 fig,axes=plt.subplots(2,2,figsize=(11,10))
 for ax,label in zip(axes.ravel(),FORMAL_CASES):
  with gzip.open(OUT/label/'INITIAL.pkl.gz','rb') as s:d=pickle.load(s)['data']
  m=d.model;com=d.xipos[m.body('transport_object').id];positions=[]
  ax.add_patch(plt.Circle(d.xpos[m.body('transport_object').id][:2],.25,color='steelblue',alpha=.3));ax.plot(*com[:2],'kx')
  for i in range(len(CASES[label])):
   suffix='' if i==0 else f'_{i+1}';p=d.site_xpos[m.site('end_effector_left'+suffix).id];b=d.xpos[m.body('base_link'+suffix).id];color=plt.get_cmap('tab10')(i)
   ax.plot([com[0],p[0]],[com[1],p[1]],'--',color=color);ax.plot([p[0],b[0]],[p[1],b[1]],color=color);ax.scatter(*b[:2],marker='s',s=170,color=color);ax.annotate(f'R{i+1}: {CASES[label][i]} deg',b[:2],fontsize=8)
  ax.set(xlim=(-1.4,1.4),ylim=(-1.4,1.4),aspect='equal',title=label,xlabel='world x (m)',ylabel='world y (m)');ax.grid(alpha=.2)
 figsave(fig,'four_formal_geometries.png')

def report():
 results={label:analyze(label) for label in CASES};formal=[results[k] for k in FORMAL_CASES];historical=results['N3_SYMMETRIC'];passes=sum(r['classification'].endswith('-PASS') for r in formal)
 classification='G2G2-A4-FOUR-CONFIGURATION-PASS' if passes==4 else 'G2G2-A4-PARTIAL-GENERALIZATION' if passes else 'G2G2-A4-CONTROL-EXECUTION-FAIL'
 geometry_plots()
 for component in ('position','orientation'):
  fig,ax=plt.subplots(figsize=(11,4))
  for label in FORMAL_CASES:
   with np.load(OUT/label/'RAW.npz') as z:
    v=np.linalg.norm(z['object_error'][:,:3],axis=1)*1000 if component=='position' else np.rad2deg(np.linalg.norm(z['object_error'][:,3:],axis=1))
    ax.plot(z['task_time'],v,label=label)
  ax.axhline(3 if component=='position' else 2,color='r',ls='--');ax.set(xlabel='Task time (s)',ylabel=component+' error '+('(mm)' if component=='position' else '(deg)'));ax.legend();figsave(fig,'comparison_'+component+'.png')
 columns=[('构型',lambda r:r['classification']),('物理步',lambda r:r['summary']['physical_steps']),('位置RMSE/max mm',lambda r:f"{r['metrics']['position_RMSE_mm']:.4f}/{r['metrics']['position_peak_mm']:.4f}"),('姿态RMSE/max deg',lambda r:f"{r['metrics']['orientation_RMSE_deg']:.5f}/{r['metrics']['orientation_peak_deg']:.5f}"),('超限行',lambda r:r['metrics']['tolerance_exceed_rows']),('实际力矩峰值Nm',lambda r:f"{r['metrics']['applied_torque_peak_Nm']:.3f}")]
 compact=table(formal,columns);allcompact=table(list(results.values()),columns)
 total=sum(r['summary']['physical_steps'] for r in formal)
 write(OUT/'GATE_RESULTS.json',dict(experiment=config()['experiment'],classification=classification,formal_physical_steps=total,
  supplementary_historical_baseline_steps=historical['summary']['physical_steps'],configurations={k:results[k] for k in FORMAL_CASES},supplementary_historical_N3=historical,
  variant=config()['variant'],no_tuning=True,reference_constraint_policy='MONITOR_ONLY',Internal_improvement_threshold=None))
 md('REPORT_zh.md',f'''# G2-G2 A4四构型实际闭环泛化

整体：`{classification}`。正式构型共 {total} 个真实1ms物理步；另保留原B7R2三臂成功基线的A4复用运行 {historical['summary']['physical_steps']} 步，独立列示，不计入正式四构型总数。

{compact}

采用明确实现变体 `{config()['variant']}`：线性SPD M/D/K、`−Jξᵀr`、gF=1、本臂1kHz EEF位姿参数P/D、精确SE(3)合成，再以相对于名义刚性EEF参考的增量叠加原Primary。没有REF1 Secondary通信、Relative反馈、Common投影、额外Internal JᵀF或LF QP。Primary载荷NTSMC、名义动力学、原RBF、100Hz运动交换及滤波保留。全组共用同一冻结数值；参考MONITOR_ONLY，真实80Nm保护始终有效。

## 几何与初态的重要区别

N2-140、N3-ASYM、N4-SYM直接复制G2-G1正式8.5s完整机械状态及Primary/RBF/通信/Observer采集状态。原B7R2三臂“120°”实际上按几何中心O布置，真实COM角约为[0,123.811261,236.188739]°。原模型及状态被完整保留并运行，结果为 `{historical['classification']}`。

为覆盖本次规定的严格COM[0,120,240]°，使用同一G2-G1通用生成接口建立 `N3_COM120`：载荷和机器人结构不变、COM射线与原圆柱边缘求交、独立IK构造合法闭链，零速度及新控制器自然初态直接进入正式8.5s任务。没有将旧机械状态移植到改变后的几何，也没有额外资格积分段。该组与历史O120的几何、机械/Primary初态有明确差别，不能称为严格匹配对照；其自身完整任务结论来自真实物理数据。两种三臂对称定义都实际运行，不以文字换名替代规定几何。

所有A4节点在8.5s切换时以ξ/ξdot=0开始，旧Secondary状态不移植；原三组以及原基线的Primary/RBF历史保持不变。它们是相同机械初态下的新控制器试验，不是完整旧Secondary状态匹配。

## 五个研究问题

1. 双臂140°：`{results['N2_140']['classification']}`；Circle位置峰值 {results['N2_140']['phases']['Circle'].get('position_peak_mm',float('nan')):.4f} mm，正式任务超限 {results['N2_140']['metrics']['exceed_duration_s']:.3f} s。有改善也不能把容差失败写成PASS。
2. 原三臂成功基线：`{historical['classification']}`；严格COM120°：`{results['N3_COM120']['classification']}`。详见几何/初态区别。
3. 三臂非对称：`{results['N3_ASYMMETRIC']['classification']}`。
4. 四臂：`{results['N4_SYMMETRIC']['classification']}`；是否越过旧8.866s阻塞点={results['N4_SYMMETRIC'].get('old_blocking_point',{}).get('passed')}；具体旧/新同时间请求力矩见ANALYSIS.json。
5. 相同冻结A4参数下正式四构型通过 {passes}/4，整体分类如上。各臂本地状态、EEF增量及实际力矩均有时序证据；结构、物理完整性和任务容差分别报告。

参数和控制律与旧B7R2同时存在多项变化，结果差异不能单独归因于取消REF1。Physical Internal改善率不作为门槛；显著增加的积分/执行成本均列入 OLD_VS_A4_COMPARISON.md。未重新运行旧控制器，未调参、扫描角度或开发Governor。

![四种正式几何](figures/four_formal_geometries.png)
![位置](figures/comparison_position.png)
![姿态](figures/comparison_orientation.png)
''')
 for label,r in results.items():
  filename={'N2_140':'N2_140_A4_FULL_TASK.md','N3_COM120':'N3_SYMMETRIC_A4_FULL_TASK.md','N3_ASYMMETRIC':'N3_ASYMMETRIC_A4_FULL_TASK.md','N4_SYMMETRIC':'N4_SYMMETRIC_A4_FULL_TASK.md','N3_SYMMETRIC':'N3_HISTORICAL_BASELINE_A4.md'}[label]
  phases=table([dict(phase=k,**v) for k,v in r['phases'].items()],[('阶段',lambda v:v['phase']),('行数',lambda v:v['samples']),('位置max mm',lambda v:f"{v['position_peak_mm']:.4f}" if v['samples'] else '未到达'),('姿态max deg',lambda v:f"{v['orientation_peak_deg']:.5f}" if v['samples'] else '未到达'),('超限行',lambda v:v.get('tolerance_exceed_rows','—'))])
  md(filename,f"# {r['classification']}\n\n"+table([r],columns)+f"\n\n{phases}\n\n本地A4实际参与：{r['controller']['secondary_participated']}；Primary通信epoch={r['controller']['communication_epochs']}，本地执行/臂={r['controller']['local_executions_per_arm']}；旧REF1增量与旧Common投影增量均为0。完整控制/力矩分解见 `{label}/RAW.npz`；所有有限状态、weld、求解器及Observer交叉验证见 `{label}/ANALYSIS.json`。\n\n初态来源：`{r['initial_state_source']}`。\n\n首个失败：`{r['summary']['failure']}`。\n\n![跟踪](figures/{label}_tracking.png)\n![A4](figures/{label}_execution_delta.png)\n![力矩](figures/{label}_torque.png)")
 comparisons=table(list(results.values()),[('构型',lambda r:r['label']),('共同窗口步数',lambda r:r['historical_comparison']['shared_samples']),('严格几何/机械初态匹配',lambda r:r['historical_comparison']['exact_geometry_and_mechanical_initial_match']),('旧/新位置max mm',lambda r:f"{r['historical_comparison']['old']['position_peak_mm']:.4f}/{r['historical_comparison']['A4']['position_peak_mm']:.4f}"),('JI变化%',lambda r:f"{r['historical_comparison']['JI_relative_change_pct']:+.2f}"),('torque-rate RMS变化%',lambda r:f"{r['historical_comparison']['torque_rate_relative_change_pct']:+.2f}")])
 md('OLD_VS_A4_COMPARISON.md','# 历史结果与A4\n\n'+comparisons+'''\n\n所有数值由双方原始NPZ以相同指标重新计算；共同窗口按相同task time截取，四臂只比较旧控制器有效的366步，不把旧0.366s与A4整程积分直接排名。原三臂O120复用组与历史B7R2相同几何和机械/Primary初态；严格COM120组与历史O120不匹配，只作背景比较。两者分开保存。新A4的Secondary初态为零。完整新任务指标见各组ANALYSIS.json。

线性K、功率对偶输入、gF1、本地执行/频率与旧方案不同，不能把所有性能差异解释为取消REF1的独立因果效应。没有A4同条件Primary-only运行，不能引用旧B7R2相对Primary-only的26.54%作为A4改善率。JI增长明确标记Internal成本，非PASS否决阈值。
''')
 phys=table(formal,[('构型',lambda r:r['label']),('JI weighted',lambda r:f"{r['metrics']['JI_weighted']:.6g}"),('JI force',lambda r:f"{r['metrics']['JI_force']:.6g}"),('JI moment',lambda r:f"{r['metrics']['JI_moment']:.6g}"),('force peak N',lambda r:f"{r['metrics']['Internal_force_peak_N']:.4g}"),('moment peak Nm',lambda r:f"{r['metrics']['Internal_moment_peak_Nm']:.4g}")])
 md('PHYSICAL_COMMON_INTERNAL.md','# Physical Common/Internal\n\n'+phys+'''\n\n正式Observer按各臂独立完成的FT/本地运动代理测量包估计，wrench为world轴、各自EEF点、[Fx,Fy,Fz,Mx,My,Mz]顺序。每个真实物理步从当前EEF位置及载荷COM构造G，P_I=I−Gᵀ(GGᵀ)⁻¹G；Operation/Common=GF，完整Internal=P_I F。n=2/3/4的完整wrench维数12/18/24，核空间6/12/18。无固定旧投影复用。

加权积分为0.5dtΣ||diag(1,1,1,4.5238218335,4.5238218335,4.5238218335)F_I||²；Force/Moment未加权积分、各臂各轴RMS/峰值也保存。weld真值仅用于步后诊断交叉验证，没有输入A4或Primary。native旋转约束残差与约束乘子使用MuJoCo自身的torquescale/四元数约定，不能直接当作姿态角/物理接触力矩。
''')
 md('TORQUE_AND_EXECUTION_COST.md','# 力矩与执行成本\n\n'+table(formal,[('构型',lambda r:r['label']),('实际峰值Nm',lambda r:f"{r['metrics']['applied_torque_peak_Nm']:.5g}"),('力矩RMS Nm',lambda r:f"{r['metrics']['torque_RMS_Nm']:.5g}"),('力矩率RMS Nm/s',lambda r:f"{r['metrics']['torque_rate_RMS_Nm_s']:.5g}"),('重构误差',lambda r:f"{r['controller']['torque_reconstruction_peak']:.2e}")])+'''\n\n请求力矩按原执行公式分为nominal_bias、static payload allocation、Primary self inertia、A4 self-inertia增量、Primary操作力矩tau_P/tau_D、RBF，精确求和重构。A4对RBF长期自适应的影响仍包含在RBF项，不能把这个分解解释为反事实因果归因。RAW同时保存Primary reaching、Common误差、本地A4前馈/位置/速度反馈、最终EEF/关节加速度、实际/请求力矩及力矩率。原80Nm请求拒绝、actuator range、近饱和、joint range、finite、solver、weld保护均生效，没有力矩裁剪冒充有效执行。
''')
 write(OUT/'FIGURE_MANIFEST.json',[str(p.relative_to(OUT)) for p in sorted((OUT/'figures').glob('*.png'))])
 print(compact);print('supplement:',historical['classification']);print(classification,flush=True)
if __name__=='__main__':report()
