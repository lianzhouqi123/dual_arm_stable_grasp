"""Read-only final audit and lossless full evidence archive (no MuJoCo import).

python -B -m analysis.ch5_3_final_evidence_audit --stage audit|package|all
Every write is restricted to a NEW final_audit directory (or extraction temp).
The mature metric module is used only through its side-effect-free functions.
"""
from __future__ import annotations
import argparse
import ast
import collections
import csv
import datetime
import gzip
import hashlib
import importlib.util
import io
import json
import pickletools
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline
# This script is also shipped under final_audit/tools in the archive.
if not __package__:
    for ancestor in Path(__file__).resolve().parents:
        candidate=ancestor/'analysis_source_snapshot'
        if (candidate/'analysis/ch5_3_independent_metrics.py').exists():
            sys.path.insert(0,str(candidate));break
        if (ancestor/'analysis/ch5_3_independent_metrics.py').exists():
            sys.path.insert(0,str(ancestor));break
from analysis import ch5_3_independent_metrics as metrics

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'results/ch5_3_comparative_studies_20261030'
METHODS=metrics.METHODS
METHOD_IDS={'Proposed':'B0','Liu':'LIU','Carriero':'CARRIERO'}
DT=.001

def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def read(path):return json.loads(Path(path).read_text())

def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(metrics._safe(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def csv_write(path,rows):
    metrics.write_csv(path,rows)

def old_files(out):
    return {str(p.relative_to(out)):dict(size=p.stat().st_size,sha256=sha(p))
            for p in sorted(out.rglob('*')) if p.is_file() and not p.is_relative_to(out/'final_audit')}

def source(out,rel):return (out/'source_snapshot'/rel).read_text()

def evidence_location(out,rel,needle):
    lines=source(out,rel).splitlines()
    return 'source_snapshot/'+rel+':'+str(next(i+1 for i,line in enumerate(lines) if needle in line))

def local_sample_stats(values,prefix):
    values=np.asarray(values,dtype=float);values=values[np.isfinite(values)]
    if not values.size:return {prefix+k:None for k in ('min','mean','median','p95','max')}
    return dict(zip([prefix+k for k in ('min','mean','median','p95','max')],
                    [float(values.min()),float(values.mean()),float(np.median(values)),float(np.percentile(values,95)),float(values.max())]))

def squared_contributions(rate):
    rate=np.asarray(rate,dtype=float)
    if rate.ndim!=2 or not len(rate):raise ValueError('Need nonempty N by J rates')
    per_sample=np.sum(rate**2,axis=1);total=float(per_sample.sum())
    order=np.argsort(-per_sample,kind='stable')
    return dict(rms=float(np.sqrt(total/rate.size)),total=total,per_sample=per_sample,order=order,
        top1=float(per_sample[order[:1]].sum()/total) if total else None,
        top5=float(per_sample[order[:5]].sum()/total) if total else None,
        top10=float(per_sample[order[:10]].sum()/total) if total else None)

def spectrum(values,cutoff):
    x=np.asarray(values,dtype=float);x=x-x.mean(axis=0)
    fourier=np.fft.rfft(x,axis=0);frequencies=np.fft.rfftfreq(len(x),DT)
    power=np.sum(abs(fourier)**2,axis=1)
    if len(x)%2==0:power[1:-1]*=2
    else:power[1:]*=2
    total=power.sum();high=power[frequencies>cutoff].sum()
    return dict(fraction=float(high/total) if total else None,
        RMS_per_joint=float(np.sqrt(high/(len(x)**2*x.shape[1]))),
        strongest_frequency_Hz=float(frequencies[np.argmax(power)]))

def peak_window_rows(z,d,ledger,schedule,peak,metadata,radius=20):
    ids=np.asarray(metadata['arm_actuators']);lo=max(0,peak-radius);hi=min(36000,peak+radius+1)
    tau=ledger['actual'][:,ids];req=ledger['requested'][:,ids]
    rates=np.full_like(tau,np.nan);rates[1:]=np.diff(tau,axis=0)/DT
    by_index={int(x):i for i,x in enumerate(z['global_index'])};rows=[]
    for k in range(lo,hi):
        j=by_index.get(k);row=dict(global_index=k,time_s=float(ledger['time'][k]),
            phase_id=int(schedule['phase_id'][k]),raw_state_available=j is not None,
            torque_rate_norm_Nm_s=float(np.linalg.norm(rates[k])) if k else None,
            request_actual_difference_Nm=float(np.max(abs(tau[k]-req[k]))),
            position_error_COM_mm=float(d['position_mm'][j]) if j is not None else None,
            orientation_error_deg=float(d['orientation_deg'][j]) if j is not None else None)
        for arm in range(2):
            for joint in range(6):
                a=arm*6+joint;prefix=f'arm{arm+1}_joint{joint+1}'
                row[prefix+'_applied_Nm']=float(tau[k,a]);row[prefix+'_requested_Nm']=float(req[k,a])
                row[prefix+'_rate_Nm_s']=float(rates[k,a]) if k else None
        for field in ('desired_pose','desired_twist','desired_acceleration'):
            for a,v in enumerate(schedule[field][k]):row[field+'_'+str(a)]=float(v) if np.isfinite(v) else None
        rows.append(row)
    return rows

def spike_analysis(out,audit,method,z,d):
    index=z['global_index'];tau=z['applied_joint_torque'];rate=d['rate']
    mask,complete=metrics.phase_mask(index,'Circle')
    if not complete:raise ValueError('No full Circle')
    rr=rate[mask];ii=index[mask];c=squared_contributions(rr)
    j=int(np.flatnonzero(mask)[c['order'][0]]);peak=int(index[j]);r=rate[j]
    first100=(index>=17000)&(index<17100);steady=(index>=17100)&(index<25000)
    near=mask&(abs(index-peak)<=20);rest=np.ones(len(rr),dtype=bool);rest[c['order'][0]]=False
    joint_energy=np.sum(rr**2,axis=0);joint_peak=r*r
    row=dict(Method=method,Circle_samples=int(mask.sum()),Circle_formal_rate_RMS_Nm_s=c['rms'],
        peak_time_s=float(z['time'][j]),peak_index=peak,peak_vector_norm_Nm_s=float(np.linalg.norm(r)),
        peak_joint_abs_Nm_s=float(np.max(abs(r))),dominant_arm=int(np.argmax(abs(r))//6+1),
        dominant_joint=int(np.argmax(abs(r))%6+1),
        top1_squared_fraction=c['top1'],top5_squared_fraction=c['top5'],top10_squared_fraction=c['top10'],
        peak_plusminus20ms_Circle_squared_fraction=float(np.sum(rate[near]**2)/c['total']),
        first100ms_squared_fraction=float(np.sum(rate[first100]**2)/c['total']),
        first100ms_RMS_Nm_s=metrics.rms(rate[first100]),
        sustained171to25_RMS_Nm_s=metrics.rms(rate[steady]),
        diagnostic_remove_one_sample_RMS_Nm_s=metrics.rms(rr[rest]),
        vector_norm_p95_Nm_s=float(np.percentile(np.linalg.norm(rr,axis=1),95)),
        vector_norm_p99_Nm_s=float(np.percentile(np.linalg.norm(rr,axis=1),99)),
        abs_component_p95_Nm_s=float(np.percentile(abs(rr),95)),abs_component_p99_Nm_s=float(np.percentile(abs(rr),99)),
        request_applied_difference_at_peak_Nm=float(np.max(abs(tau[j]-z['requested_joint_torque'][j]))),
        position_error_at_peak_mm=float(d['position_mm'][j]),orientation_error_at_peak_deg=float(d['orientation_deg'][j]))
    for a in range(2):
        s=slice(6*a,6*a+6)
        row[f'arm{a+1}_whole_squared_fraction']=float(joint_energy[s].sum()/c['total'])
        row[f'arm{a+1}_peak_squared_fraction']=float(joint_peak[s].sum()/joint_peak.sum())
    for a in range(12):
        row[f'arm{a//6+1}_joint{a%6+1}_whole_fraction']=float(joint_energy[a]/c['total'])
        row[f'arm{a//6+1}_joint{a%6+1}_peak_fraction']=float(joint_peak[a]/joint_peak.sum())
    diagnostics={}
    for name,values in (('applied_torque',tau[steady]),('applied_torque_rate',rate[steady])):
        diagnostics[name]={str(hz):spectrum(values,hz) for hz in (50,100)}
    buckets=[]
    for lo in range(17100,25000,500):
        b=(index>=lo)&(index<min(lo+500,25000))
        buckets.append(dict(start_s=lo*DT,end_s=min(lo+500,25000)*DT,samples=int(b.sum()),
            rate_RMS=metrics.rms(rate[b]),rate_spectrum50=spectrum(rate[b],50)))
    diagnostics['time_buckets']=buckets
    ledger=metrics.load(out/f'raw/{method}_step_ledger.npz')
    metadata=read(out/f'config/{method}_plant_metadata.json')
    schedule=metrics.load(out/f'full/{METHOD_IDS[method]}_full36/task_schedule.npz')
    selected=set()
    event_rows=[]
    for name,tick in [('peak',peak),('takeover',8500),('Circle_start',17000),('Circle_end',25000),('Disturbance_start',26000)]:
        windows=peak_window_rows(z,d,ledger,schedule,tick,metadata)
        csv_write(audit/f'windows/{method}_{name}_plusminus20ms.csv',windows)
        selected.update(int(x) for x in index[(index>=tick-20)&(index<=tick+20)])
        a=int(np.flatnonzero(index==tick)[0]);b=a-1
        e=dict(Method=method,event=name,index=tick,time_s=float(z['time'][a]),
            applied_torque_delta_norm_Nm=float(np.linalg.norm(rate[a]*DT)),
            rate_vector_norm_Nm_s=float(np.linalg.norm(rate[a])),phase_id=int(z['phase_id'][a]),
            requested_applied_difference_Nm=float(np.max(abs(z['requested_joint_torque'][a]-tau[a]))))
        for field in ('desired_pose','desired_twist','desired_acceleration'):
            e[field+'_delta_norm']=float(np.linalg.norm(schedule[field][tick]-schedule[field][tick-1])) if tick>8500 else None
        event_rows.append(e)
    selected_mask=np.isin(index,list(selected))
    # Every logged controller state in the diagnostic windows is preserved.
    np.savez_compressed(audit/f'windows/{method}_all_recorded_states.npz',
        **{k:v[selected_mask] for k,v in z.items() if v.ndim>0 and len(v)==len(index)})
    csv_write(audit/f'windows/{method}_event_summary.csv',event_rows)
    return row,dict(peak_position=j,spectrum=diagnostics,event_summaries=event_rows,
        peak_rate=r,peak_torque=tau[j],previous_torque=z['previous_actual_torque'][j],
        top10_indices=ii[c['order'][:10]])

def independent_recalculate(out,destination):
    """Only reads formal evidence, writes comparison outputs to destination."""
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    formal=metrics.csv_rows(out/'tables/comparison_phase_metrics.csv')
    look={(r['Phase'],r['Method']):r for r in formal}
    official_per=metrics.csv_rows(out/'tables/comparison_per_arm_metrics.csv')
    per_look={(r['Phase'],r['Method'],r['Arm']):r for r in official_per}
    rows=[];comparisons=[];per_rows=[];validity={};in_memory={}
    reference_pre=reference_initial=reference_schedule=None
    noise=metrics.load(out/'raw/frozen_disturbance.npz')
    for method in METHODS:
        z=metrics.load(out/f'raw/{method}_raw.npz');d=metrics.derived(z)
        in_memory[method]=(z,d)
        for phase in metrics.PHASES:
            row,mask=metrics.phase_metrics(z,d,phase,method);rows.append(row)
            if row[metrics.METRICS[0]] is None:raise ValueError(f'{method}/{phase} incomplete')
            for key in metrics.METRICS:
                reference=float(look[(phase,method)][key]);value=row[key];absolute=abs(value-reference)
                comparisons.append(dict(Phase=phase,Method=method,Metric=key,recomputed=value,formal=reference,
                    absolute_error=absolute,relative_error=absolute/abs(reference) if reference else None,
                    passed=bool(np.isclose(value,reference,rtol=1e-11,atol=1e-10))))
            per,execution=metrics.additional(out,z,d,phase,method,mask);per_rows.extend(per)
            for arm in per:
                ref=per_look[(phase,method,str(arm['Arm']))]
                for key,value in arm.items():
                    if key in ('Phase','Method','Arm'):continue
                    old=float(ref[key]);comparisons.append(dict(Phase=phase,Method=method,Metric=f'arm{arm["Arm"]}/{key}',
                        recomputed=value,formal=old,absolute_error=abs(value-old),relative_error=abs(value-old)/abs(old) if old else None,
                        passed=bool(np.isclose(value,old,rtol=1e-11,atol=1e-10))))
        ledger=metrics.load(out/f'raw/{method}_step_ledger.npz');meta=read(out/f'config/{method}_plant_metadata.json')
        pre=metrics.load(out/f'raw/{method}_pregrasp.npz');initial=metrics.load(out/f'raw/{method}_initial_state.npz')
        schedule=metrics.load(out/f'full/{METHOD_IDS[method]}_full36/task_schedule.npz')
        if reference_pre is None:reference_pre,reference_initial,reference_schedule=pre,initial,schedule
        ids=np.asarray(meta['arm_actuators']);idx=z['global_index'].astype(int)
        residual=float(np.max(abs(np.einsum('nij,nj->ni',d['G'],d['internal'].reshape(-1,12)))))
        flags=dict(physical_36000=len(ledger['index'])==36000 and np.array_equal(ledger['index'],np.arange(36000)),
            collaborative27500=np.array_equal(idx,np.arange(8500,36000)),
            finite=all(np.isfinite(z[k]).all() for k in ('qpos','qvel','applied_joint_torque','requested_joint_torque','physical_internal','payload_pose_actual','payload_pose_desired')),
            weld=bool(z['weld_active_logged'].all()),no_solver_warning=bool(np.all(z['warning_counts']==0)),
            no80Nm=bool(np.max(abs(z['applied_joint_torque']))<80),no_joint_limit=not bool(np.any(z['joint_limit_exceeded'])),
            disturbance_identical=bool(np.array_equal(z['shared_disturbance'],noise['mount_reference'][idx])),
            ledger_applied_exact=np.array_equal(ledger['actual'][idx][:,ids],z['applied_joint_torque']),
            previous_applied_exact=np.array_equal(ledger['actual'][idx-1][:,ids],z['previous_actual_torque']),
            requested_applied_exact=np.array_equal(z['requested_joint_torque'],z['applied_joint_torque']),
            requested_below80=bool(np.max(abs(z['requested_joint_torque']))<80),
            actual_mount_generalized_force=bool(np.allclose(z['qfrc_applied_logged'][:,np.asarray(meta['mount_dofs'])],
                 z['shared_disturbance']*np.asarray(meta['mount_stiffness']),atol=1e-10,rtol=0)),
            same_8500_pregrasp=len(pre['time'])==8500 and np.array_equal(pre['qpos'],reference_pre['qpos']) and np.array_equal(pre['qvel'],reference_pre['qvel']),
            same_takeover_all_fields=all(np.array_equal(value,reference_initial[key]) for key,value in initial.items()),
            same_task_reference=all(np.array_equal(schedule[key],reference_schedule[key],equal_nan=True)
                 for key in ('time','phase_id','desired_pose','desired_twist','desired_acceleration','mount_reference')),
            continuous_1ms_clock=bool(np.allclose(np.diff(z['time']),DT,atol=1e-9,rtol=0)) and bool(np.allclose(ledger['post_time']-ledger['time'],DT,atol=1e-9,rtol=0)),
            GFI_closes=residual<1e-8,FI_reconstruction=np.max(abs(d['internal']-z['physical_internal']))<1e-8)
        validity[method]=dict(passed=all(flags.values()),flags=flags,G_FI_max=residual,
            samples={phase:int(metrics.phase_mask(idx,phase)[0].sum()) for phase in metrics.PHASES})
    ordering={(p,m):i for i,(p,m) in enumerate((p,m) for p in metrics.PHASES for m in METHODS)}
    rows.sort(key=lambda r:ordering[(r['Phase'],r['Method'])])
    csv_write(destination/'independent_recalculation_metrics.csv',comparisons)
    csv_write(destination/'recomputed_six_rows.csv',rows)
    csv_write(destination/'recomputed_per_arm_metrics.csv',per_rows)
    result=dict(passed=all(r['passed'] for r in comparisons) and all(v['passed'] for v in validity.values()),
        comparisons=len(comparisons),max_absolute_error=max(r['absolute_error'] for r in comparisons),
        max_relative_error=max((r['relative_error'] or 0) for r in comparisons),methods=validity,rows=rows,
        physics_steps=0,source_metric_module_sha256=sha(Path(metrics.__file__)))
    write(destination/'independent_recalculation.json',result)
    return result,in_memory

def execution_semantics(out,audit,z):
    cfg=read(out/'config/Proposed_frozen_parameters.json')
    kp=np.asarray(cfg['local_KP']);kd=np.asarray(cfg['local_KD'])
    p_expected=kp*(z['hf_x']-z['a4_local_actual'])
    d_expected=kd*(z['hf_v']-z['a4_local_actual_velocity'])
    jet=np.stack([z['hf_x'],z['hf_v'],z['hf_acceleration']],axis=2)
    residuals=dict(position_feedback=float(np.max(abs(p_expected-z['a4_position_feedback']))),
        velocity_feedback=float(np.max(abs(d_expected-z['a4_velocity_feedback']))),
        force_reference_jet=float(np.max(abs(jet-z['a4_effective_reference_jet']))),
        local_correction=float(np.max(abs(z['a4_correction']-z['a4_physical_feedback']-z['a4_physical_feedforward']))),
        command_composition=float(np.max(abs(z['execution_eef_acceleration']-z['primary_eef_acceleration']-z['secondary_eef_acceleration']))),
        saved_command_error=float(np.max(abs(z['command_reconstruction_error']))),ODE=float(np.max(abs(z['ODE_residual']))))
    flags=dict(F_on=bool(np.all(z['force_reference_enabled']==1)),R_on=bool(np.all(z['eef_feedback_enabled']==1)),
        nonzero_force_reference=bool(np.any(abs(jet)>1e-12)),nonzero_EEF_feedback=bool(np.any(abs(p_expected)+abs(d_expected)>1e-12)),
        continuous_1ms=np.allclose(np.diff(z['time']),DT,atol=1e-9,rtol=0),
        latest_G2G5=bool(np.all(z['control_version']==cfg['control_version'])),
        algebra_consistent=all(v<1e-9 for v in residuals.values()))
    locations={
        'entry':evidence_location(out,'demo/_ch5_3/recording.py','status=engine.run_b0'),
        'instance':evidence_location(out,'demo/_comparison/engine.py','runtime = run.base.ExperimentRuntime'),
        'attach':evidence_location(out,'developsuit/controllers/local_fullband_admittance_fast.py','def attach_a4'),
        'publish':evidence_location(out,'developsuit/controllers/local_fullband_admittance_fast.py','def _publish'),
        'tick':evidence_location(out,'developsuit/controllers/local_fullband_admittance_fast.py','def step(self)'),
        'primary':evidence_location(out,'developsuit/controllers/fixed_shape_numerics.py','class FixedShapePrimary'),
        'nts':evidence_location(out,'developsuit/controllers/rbf_v3.py','class ReachBandlimitedSelfInertiaV3'),
        'ode':evidence_location(out,'developsuit/controllers/a4_local_admittance.py','class PowerDualAdmittance'),
        'FR':evidence_location(out,'developsuit/controllers/a4_local_admittance.py','def execute_local'),
        'torque':evidence_location(out,'developsuit/controllers/local_fullband_admittance_fast.py','applied = applied+np.concatenate'),
    }
    result=dict(passed=all(flags.values()),flags=flags,residuals=residuals,locations=locations,
        primary_RMS=float(np.sqrt(np.mean(z['primary_eef_acceleration']**2))),
        secondary_RMS=float(np.sqrt(np.mean(z['secondary_eef_acceleration']**2))),
        a4_translational_Common_correction_RMS=float(np.sqrt(np.mean(((z['a4_correction'][:,0,:3]+z['a4_correction'][:,1,:3])/np.sqrt(2))**2))),
        manuscript_available=False,manuscript_equation_match='NOT_INDEPENDENTLY_VERIFIED')
    write(audit/'primary_a4_execution_evidence.json',result)
    lines=['# Proposed Primary/A4实际执行语义','',
      '**结论：正式运行确为G2–G5 Primary + 本地功率对偶A4，F=ON、R=ON。R是local EEF feedback，不是Relative模块。Secondary Relative/REF1和Secondary Common projection关闭不等于A4关闭。**',
      '', '| 控制机制 | 代码位置 | 开关 | 实际状态 | 运行证据 | 与论文是否一致 |','|---|---|---|---|---|---|',
      f"| 实例与每tick | {locations['instance']}；{locations['attach']}；{locations['tick']} | group=B0，1ms | ExperimentRuntime被attach改为FastFullBandAdmittanceController | 27500个控制采样、版本字段及命令恒等式 | 与已冻结G2–G5一致；第三章文稿未取得 |",
      f"| Primary | {locations['primary']}；{locations['nts']} | NUMERIC_CORE_ENABLED=True | FixedShapePrimary，继承/特化ReachBandlimitedSelfInertiaV3.local | primary_eef_acceleration非零、实际执行命令参与 | 未逐式核对第三章 |",
      f"| Primary协调 | {locations['publish']} | 每10ticks | 当前own + 因果平滑peer；双方估计物体/共同运动 | 发送包、epoch、age；消费view未单独存档 | 不能称同等1ms网络条件 |",
      f"| A4力参考F | {locations['ode']}；{locations['FR']} | force_reference_enabled=1 | 每臂6D全频残差、RK4、gF1、线性M/D/K | hf_x/v/a、有效jet、ODE残差 | 局部A4核心已执行 |",
      f"| A4反馈R | {locations['FR']} | eef_feedback_enabled=1 | KP/KD本地虚拟坐标反馈，经完整SO(3)合成 | p/d代数重构、a4_physical_feedback | R不能解释为Relative开关 |",
      f"| Secondary Relative/REF1 | {locations['attach']} | relative_reference=None | 未执行 | 静态None/guard排除；old_REF1_delta为代码填零，不独立证明模块状态 | 第三章若宣称开启需修改表述或补证，不能据本实验支持 |",
      '| Secondary Common projection | a4_local_admittance.execute_local + fast.step | secondary_common_projection=false | 未执行额外模态/共同分量投影 | 实际A4共同平移增量非零；old_Common_projection_delta是占位零 | 不可宣称该投影的实验有效性 |',
      '| Primary Common映射 | rbf_v3.common_kinematics/object_inertia_command | Primary内生 | Common误差/物体惯量/wrench功率对偶映射仍在 | 静态确认；其全部中间矩阵/effort未单独记录 | 不等同Secondary Common投影 |',
      '| Physical Internal投影 | row/evaluation P_I | evaluation only | 12D评价投影执行 | 独立重构及G FI≈0 | 不能将评价P_I说成控制执行投影 |',
      f"| 关节输出/RBF | {locations['torque']} | 原RBF配置 | nominal arm bias + static payload +执行自惯量+Primary接触项+RBF | τrequested/actuator_force记录；RBF逐项未存 | 总输出确认，分项贡献不能完整量化 |",
      '', '## 实际命令组成','',
      r'$M_i\ddot\xi_i+D_i\dot\xi_i+K_i\xi_i=-J_\xi(\xi_i)^T(\hat F_{c,i}-F_{c,i}^{des})$。',
      r'$p_i=K_P(\xi_i-\eta_i),\ d_i=K_D(\dot\xi_i-\dot\eta_i)$；F使$(\xi,\dot\xi,\ddot\xi)$进入参考，R使$p,d$进入执行。',
      r'$a_{i}^{exec}=a_i^{Primary}+[\operatorname{Compose}_{SO(3)}(a_i^{nom},\xi_i,\dot\xi_i,\ddot\xi_i+p_i+d_i)-a_i^{nom}]$。名义前馈只计一次。',
      r'$\tau_i=h_i^{nom}+J_i^TF_{static,i}+M_{qq,i}\ddot q_i^{exec}+J_i^T(u_{P,i}+u_{D,i})/\sqrt2+\tau_{RBF,i}$；当前NTSMC输出$u_D=0$，下层仍有A4的D反馈。阻尼Jacobian解与bias处理见冻结执行函数。',
      '', '## 证据强度与第三章边界','',
      'RAW可直接核验F/R有效参考、p/d、Primary+A4加速度合成；最大残差：'+json.dumps(residuals,ensure_ascii=False)+'。',
      'Primary创建与specialization、RBF精确分项及reaching-filter历史仅可由冻结源码确认，RAW缺少完整分项，不能写成全部运行时独立验证。old_REF1/Common零字段是代码写出的占位断言；本审查不把它们作为唯一运行证据。',
      '项目文件检索未找到第三章tex/docx/论文稿；连接文档会话也为空。因此无法判断第三章现稿是否声称开启Secondary Relative/Common，更不能给出“与第三章逐式完全一致”的PASS。未发现据此必须认定A4未执行或METHOD_MISMATCH的证据。',
      '后续写作必须准确写为本地F/R A4、Primary100Hz协同、Secondary Relative/Common关闭。若第三章理论要求额外模块、只对零Common增量证明性质，需作者逐式核对并限定结论；本轮不重写正文。']
    (audit/'primary_a4_execution_semantics.md').write_text('\n'.join(lines)+'\n')
    return result

def communication_analysis(out,audit,method,z):
    events=read(out/f'raw/{method}_communication_events.json')
    sends=[e for e in events if e['event']=='send'];receives=[e for e in events if e['event']=='receive']
    times=z['time'];indices=z['global_index'];N=len(indices)
    by_tick=collections.defaultdict(list)
    for e in receives:by_tick[e['global_index']].append(e)
    latest=[None,None];old_stamp=[None,None];selected=[None,None]
    age=np.full((N,2),np.nan);physical=np.full_like(age,np.nan);consumed=np.full_like(age,np.nan)
    selected_physical=np.full_like(age,np.nan);weighted=np.full_like(age,np.nan);old_support=np.full_like(age,np.nan)
    estim=np.zeros((2,6));correction=np.zeros((2,6));errors=[];use_delays=[];used_packets=set();newest_source_errors=[]
    for j,(idx,t) in enumerate(zip(indices,times)):
        for e in by_tick[int(idx)]:
            receiver=e['receiver'];old_stamp[receiver]=latest[receiver]['send_stamp'] if latest[receiver] is not None else e['send_stamp']
            latest[receiver]=e
        for arm in range(2):
            packet=latest[arm]
            if packet is None:continue
            age[j,arm]=t-packet['send_stamp']
            source_index=int(round(packet['send_stamp']/DT))-8500
            if method=='Proposed':
                newest_source_errors.append(float(np.max(abs(np.asarray(packet['payload']['eef_pose_world'])-z['actual_eef_pose_fresh'][source_index,packet['sender']]))))
                raw_stamp=float(packet['payload']['timestamp'])
            else:
                raw_stamp=float(z['raw_sensor_time'][source_index,packet['sender']])
            physical[j,arm]=t-raw_stamp
            if method=='Proposed':
                alpha=np.clip((idx-packet['global_index'])/5,0,1);fraction=alpha*alpha*(3-2*alpha)
                weighted[j,arm]=(1-fraction)*(t-old_stamp[arm])+fraction*(t-raw_stamp)
                old_support[j,arm]=t-(old_stamp[arm] if fraction<1 else raw_stamp)
                consumed[j,arm]=weighted[j,arm]
            elif method=='Liu':
                if bool(z['correction_update'][j]):
                    selected[arm]=packet
                    correction[arm]=-.5*(z['liu_local_joint_error'][j,arm]-.2*np.asarray(packet['payload']['xi']))
                    key=(arm,packet['packet_tick'])
                    if key not in used_packets:
                        used_packets.add(key);use_delays.append(t-packet['time'])
                if selected[arm] is not None:
                    q=selected[arm];consumed[j,arm]=t-q['send_stamp']
                    src=int(round(q['send_stamp']/DT))-8500
                    selected_physical[j,arm]=t-z['raw_sensor_time'][src,q['sender']]
            else:
                estim[arm]+=.2*(np.asarray(packet['payload']['wrench'])-estim[arm])
                consumed[j,arm]=age[j,arm]
        if method=='Liu':errors.append(float(np.max(abs(correction-z['liu_correction'][j]))))
        if method=='Carriero':errors.append(float(np.max(abs(estim-z['carriero_estimated_peer'][j]))))
    if method=='Proposed':
        age_error=float(np.max(abs(age[:,0]-z['communication_packet_age_s'])))
    else:
        good=np.isfinite(age);age_error=float(np.max(abs(age[good]-z['communication_age_s'][good])))
    current_points=z['eval_eef_points_world']
    control_points=z['actual_eef_pose_fresh'][:,:,:3] if method=='Proposed' else z['actual_eef_pose'][:,:,:3]
    cache_current_error=float(np.max(abs(control_points-current_points)))
    cache_previous_error=float(np.max(abs(control_points[1:]-current_points[:-1])))
    cache_age=0. if method=='Proposed' else 1. if cache_previous_error==0 else None
    rows=[]
    for window,lo,hi in [('Collaborative',8500,36000),('Circle',17000,25000),('Disturbance',26000,32000)]:
        mask=(indices>=lo)&(indices<hi)
        send=[e for e in sends if lo<=e['global_index']<hi];recv=[e for e in receives if lo<=e['global_index']<hi]
        frequencies=[]
        for arm in range(2):
            tt=np.array([e['time'] for e in send if e['sender']==arm])
            frequencies.append(float(1/np.median(np.diff(tt))))
        row=dict(Method=method,Window=window,samples=int(mask.sum()),send_count=len(send),receive_count=len(recv),
            send_Hz_robot1=frequencies[0],send_Hz_robot2=frequencies[1],
            local_control_Hz=float(mask.sum()/((hi-lo)*DT)),
            logical_receipt_to_control_ms=0.,physical_hardware_execution_latency_ms=None,
            applied_interval_readout_ms=float(np.median((z['post_native_time']-times)[mask])*1000),
            local_EEF_pose_cache_age_ms=cache_age,
            local_EEF_pose_vs_current_max_error_m=cache_current_error,
            control_peer_consumption_proof='model reconstructed from frozen smoother; view not logged' if method=='Proposed' else 'logged correction algebra replay' if method=='Liu' else 'logged estimator recurrence replay',
            peer_state_age_single_timestamp='N/A: cubic two-sample mixture' if method=='Proposed' else 'contact component age, not whole xi timestamp' if method=='Liu' else 'input wrench age; filtered estimate has memory')
        row.update(local_sample_stats(np.array([e['time']-e['send_stamp'] for e in recv])*1000,'transport_ms_'))
        row.update(local_sample_stats(age[mask]*1000,'latest_header_age_ms_'))
        row.update(local_sample_stats(physical[mask]*1000,'latest_measurement_component_age_ms_'))
        row.update(local_sample_stats(consumed[mask]*1000,'consumed_header_or_proxy_age_ms_'))
        row.update(local_sample_stats(selected_physical[mask]*1000,'Liu_held_correction_measurement_age_ms_'))
        row.update(local_sample_stats(old_support[mask]*1000,'Proposed_oldest_source_support_age_ms_'))
        if method=='Liu':row['motion_correction_Hz']=float(z['correction_update'][mask].sum()/((hi-lo)*DT))
        else:row['motion_correction_Hz']=None
        rows.append(row)
    result=dict(Method=method,age_field_reconstruction_max_error_s=age_error,
        consumption_replay_max_error=max(errors) if errors else None,
        newest_packet_state_vs_RAW_pose_max_error=max(newest_source_errors) if newest_source_errors else None,
        header_missing_initial_local_ticks=int(np.sum(~np.isfinite(age[:,0]))),
        send_count=len(sends),receive_count=len(receives),
        duplicate_receipts=len(receives)-len(set((e['receiver'],e['packet_tick']) for e in receives)),
        selected_by_Eq9_packets=len(used_packets) if method=='Liu' else None,
        received_but_not_selected_by_Eq9=len(receives)-len(used_packets) if method=='Liu' else None,
        selected_receipt_to_first_use_ms=local_sample_stats(np.array(use_delays)*1000,'') if use_delays else None,
        all_received_nonfuture=all(e['time']>=e['send_stamp']-1e-10 for e in receives),
        local_EEF_cache=dict(age_ms=cache_age,current_max_position_difference_m=cache_current_error,
            previous_actual_position_alignment_max_m=cache_previous_error,
            source='RAW actual_eef_pose or actual_eef_pose_fresh compared to independent current eval_eef_points_world'),
        measured_or_logical='simulation timestamps only; no physical network or wall-clock transport measurement')
    if age_error>1e-8 or (errors and max(errors)>1e-9):raise ValueError(f'Communication replay failed: {result}')
    np.savez_compressed(audit/f'{method}_communication_reconstruction.npz',global_index=indices,time=times,
        latest_header_age=age,latest_measurement_component_age=physical,consumed_header_or_proxy_age=consumed,
        Liu_selected_measurement_age=selected_physical,Proposed_oldest_source_support_age=old_support)
    return rows,result

def communication_report(audit,rows,evidence):
    csv_write(audit/'communication_timing_metrics.csv',rows)
    write(audit/'communication_replay_checks.json',evidence)
    lines=['# 通信时间语义与公平性','',
      '**三者每臂实际发送均为100Hz、本地均为1kHz；Proposed同tick同步协调，Liu/Carriero消息排队1ms。因此只能声称共同物理任务和评价一致，不能声称完全相同信息条件。**',
      '', '| 方法 | 传输/调度 | 最新包header年龄 | 真正消费及信息年龄边界 |', '|---|---|---|---|',
      '| Proposed | 冻结_publish同步创建/receive；日志包装器在该函数成功返回后记录0ms | 稳态0–9ms | 5ms三次平滑，非ZOH也非预测；到包当tick新目标权重0（初包除外），旧包仍被消费。两源混合无单一物理时间戳，CSV给出来源权重年龄proxy及support上界 |',
      '| Liu | 实际queue.receive在发送后一tick，1ms | 稳态1–10ms | 接触分量采样通常再早1ms，因此最新F/T分量2–11ms；Eq9仅25Hz更新、修正保持40ms，所用peer接触分量在稳态11–50ms。未被选中是主动降频/覆盖，不等于丢包 |',
      '| Carriero | 实际deliver在发送后一tick，1ms | 稳态1–10ms | 最新wrench采样分量2–11ms，随后每tick通过k0=200/s的一阶估计器，estimate含历史，不能把估计器状态当作最新包或给定单一AoI |',
      '', '## 实测与重构界限','']
    for method,result in evidence.items():
        r=next(r for r in rows if r['Method']==method and r['Window']=='Circle')
        lines.append(f"- {method}：Circle发送/接收{r['send_count']}/{r['receive_count']}，频率{r['send_Hz_robot1']:.9f}Hz；传输中位{r['transport_ms_median']:.6f}ms。header年龄均值{r['latest_header_age_ms_mean']:.3f}ms，物理测量分量年龄均值{r['latest_measurement_component_age_ms_mean']:.3f}ms；header重构残差{result['age_field_reconstruction_max_error_s']:.3e}s。")
        if result['consumption_replay_max_error'] is not None:lines.append(f"  消费数据由RAW中的{'Eq9修正' if method=='Liu' else '估计器递推'}重放验证，最大误差{result['consumption_replay_max_error']:.3e}。")
    lines.extend(['',
      'Proposed只有发送/配对接收日志、目标包age和epoch，未保存每tick实际平滑view及其独立消费时间戳；平滑年龄是依据冻结源和真实已发送包进行的模型重构。三次位置插值和SLERP的混合不是某个过去状态的严格时间戳；weighted-source proxy只用于解释，不能称实测AoI。Primary在_publish中还同步利用当前双臂几何更新shared_rotation，随后分别用own+平滑peer估计载荷；这项信息条件应披露，不能声称每条路径均等价于1ms延迟的包式分布式实现。',
      'Liu的xi混合本地接触、Jacobian和当tick名义参考；raw_stamp标记接触采样分量，并不为整个xi赋予唯一物理时间。Carriero日志中估计邻臂误差是输出诊断，不回流；其节点输入只含本地测量和已送达包。',
      'Proposed最新包header平均年龄确实较小，但经过平滑后不能断言其所有消费信息比Carriero更新鲜；与Liu的25Hz修正保持相比，Liu消费的peer信息明显更旧。消息内容和估计滤波也不同，不能仅由0/1ms数字量化性能收益。',
      '另有本地几何缓存差异：Liu/Carriero的RAW actual_eef_pose[j]位置与独立当前几何[j−1]逐样本精确相同，而Proposed actual_eef_pose_fresh与当前几何相同。冻结Measurements.local调用原native data的site pose/Jacobian缓存，同时q/dq取当前数组；G2–G5 Proposed使用当前scratch快照。因此基线EEF位姿存在一物理步缓存相位，不能把整个local输入统称当前状态。该既有适配接口差异需披露；本轮不据此改参数/重跑，也不能据现有数据定量归因它的性能影响。',
      '', '## 消费到执行','',
      '冻结代码的receive→计算→同[t,t+1ms)安装力矩位于同一仿真tick，CSV中的logical_receipt_to_control=0ms只表示顺序/网格。actuator_force在积分后读取，约1ms是读出时刻差，不是硬件通信到生效时延。Python墙钟、真实传感/网络/驱动器时延均无独立时间戳，记N/A。Proposed新目标经平滑首次非零权重通常在下一tick，5ms到达目标；Liu选中peer包的到达→首次Eq9使用约9ms，再持有40ms；这些为调度/代数含义，不是实物测量。',
      '', '## 公平性与真值隔离','',
      '共同条件：模型、初态、载荷、任务、已施加广义扰动、36s/1ms、MONITOR_ONLY及独立评价。不同条件：包内容、同步/1ms排队、Proposed平滑与共享几何、Liu25Hz修正、Carriero分布式估计。差异不自动使比较无效，但限制“性能仅来自A4”或“等通信预算”的因果归因。',
      '冻结节点控制未以weld/efc反力作反馈。局部F/T惯性补偿依赖理想局部加速度/抓持相对旋转代理，公共pregrasp/参考anchor有既有初始载荷真值来源；hard_safety读取约束反力仅检查有限性。应保留这些边界，不能把平台写成纯实物腕F/T+编码器部署。',
      '本轮不运行延迟匹配实验。若论文要单独归因协调架构的收益，可另立试验：保持全部控制增益和任务冻结，为Proposed Primary加入同1ms队列并明确是否保留5ms平滑，对三者做预注册多seed/延迟敏感性比较；现有数据不提供该反事实结论。'])
    (audit/'communication_fairness_audit.md').write_text('\n'.join(lines)+'\n')

def spike_attribution(out,audit,memory,spikes):
    z=memory['Proposed'][0];idx=z['global_index'];j=int(np.flatnonzero(idx==17000)[0]);b=j-1
    delta=lambda field:z[field][j]-z[field][b]
    cfg=read(out/'config/Proposed_frozen_parameters.json');KD=np.asarray(cfg['local_KD'])
    desired_contact=z['contact_control_world']-z['hf_residual']
    proposed=dict(index=17000,nominal_velocity_step=delta('nominal_eef_twist'),
        nominal_acceleration_step=delta('nominal_eef_acceleration'),
        actual_EEF_velocity_change_norm=float(np.linalg.norm(delta('actual_eef_twist'))),
        measured_contact_change_norm=float(np.linalg.norm(delta('contact_control_world'))),
        desired_contact_change=desired_contact[j]-desired_contact[b],
        A4_residual_change_norm=float(np.linalg.norm(delta('hf_residual'))),
        Primary_acceleration_change=delta('primary_eef_acceleration'),
        A4_acceleration_change=delta('secondary_eef_acceleration'),
        A4_D_feedback_change=delta('a4_velocity_feedback'),
        A4_P_feedback_change=delta('a4_position_feedback'),
        D_identity_change_residual=float(np.max(abs(delta('a4_velocity_feedback')-
             KD*(delta('hf_v')-delta('a4_local_actual_velocity'))))),
        A4_state_change={k:float(np.linalg.norm(delta(k))) for k in ('hf_x','hf_v','hf_acceleration')},
        total_joint_velocity_acceleration_command_change=delta('qdd_star'),
        modes_unchanged=all(np.array_equal(z[k][j],z[k][b]) for k in ('force_reference_enabled','eef_feedback_enabled','lifecycle_state','lifecycle_gamma')),
        RBF_per_tick_terms_available=False,Primary_reaching_filter_state_available=False,
        component_torque_percent_attribution='N/A: missing separate M/h, Primary effort, RBF torque/weights in formal RAW')
    zc=memory['Carriero'][0];k=int(np.flatnonzero(zc['global_index']==17000)[0]);prior=k-1
    p=read(out/'configs/CARRIERO.json');kp=np.asarray(p['KP']);kd=np.asarray(p['KD'])
    # Exact recovery of the controller's desired chart velocity from Eq19 logs.
    chart_desired_velocity=zc['carriero_reference_velocity']-(kp*(zc['carriero_nominal_chart']-zc['carriero_reference_chart'])-zc['carriero_internal_generalized'])/kd
    total=zc['applied_joint_torque'][k]-zc['applied_joint_torque'][prior]
    parts={field:zc[field][k].ravel()-zc[field][prior].ravel() for field in ('servo_tau_proportional','servo_integral_torque','servo_tau_bias')}
    carrier=dict(index=17000,desired_chart_velocity_step=chart_desired_velocity[k]-chart_desired_velocity[prior],
        desired_chart_position_step=zc['carriero_nominal_chart'][k]-zc['carriero_nominal_chart'][prior],
        reference_velocity_step=zc['carriero_reference_velocity'][k]-zc['carriero_reference_velocity'][prior],
        servo_velocity_command_step=zc['servo_velocity_command'][k]-zc['servo_velocity_command'][prior],
        torque_delta_parts=parts,torque_delta_reconstruction_error=float(np.max(abs(sum(parts.values())-total))),
        signed_vector_projection_contributions={name:float(value@total/(total@total)) for name,value in parts.items()},
        full_torque_reconstruction_error=float(np.max(abs(zc['servo_tau_proportional'].reshape(-1,12)+zc['servo_integral_torque'].reshape(-1,12)+zc['servo_tau_bias'].reshape(-1,12)-zc['applied_joint_torque']))))
    zl=memory['Liu'][0];li=int(np.flatnonzero(zl['global_index']==spikes['Liu']['peak_index'])[0])
    liu=dict(index=int(zl['global_index'][li]),correction_update=bool(zl['correction_update'][li]),
        nominal_velocity_step=zl['nominal_velocity'][li]-zl['nominal_velocity'][li-1],
        distributed_correction_step=zl['liu_correction'][li]-zl['liu_correction'][li-1],
        velocity_command_step=zl['servo_velocity_command'][li]-zl['servo_velocity_command'][li-1],
        integral_torque_step=zl['servo_integral_torque'][li]-zl['servo_integral_torque'][li-1],
        control_phase_before=int(zl['phase_id'][li-1]),control_phase_after=int(zl['phase_id'][li]))
    evidence=dict(Proposed=proposed,Carriero=carrier,Liu=liu)
    write(audit/'torque_rate_component_evidence.json',evidence)
    return evidence

def spike_report(audit,rows,diagnostics,attribution):
    csv_write(audit/'torque_rate_spike_metrics.csv',rows)
    write(audit/'torque_rate_spike_details.json',diagnostics)
    lines=['# Circle applied torque-rate尖峰审查','',
      '正式RMS保持[17,25)全部8000点、12关节分母N×12。以下移除/截窗仅用于诊断，不覆盖正式CSV，也不删除真实瞬态。',
      '', '| 方法 | 最大范数 Nm/s | 时间 s / index | 正式RMS Nm/s | Top1/5/10平方占比 | 首100ms占比 | 17.1–25 RMS | 去单峰RMS（诊断） |',
      '|---|---:|---|---:|---|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['Method']} | {r['peak_vector_norm_Nm_s']:.6f} | {r['peak_time_s']:.6f} / {r['peak_index']} | {r['Circle_formal_rate_RMS_Nm_s']:.6f} | {100*r['top1_squared_fraction']:.3f}% / {100*r['top5_squared_fraction']:.3f}% / {100*r['top10_squared_fraction']:.3f}% | {100*r['first100ms_squared_fraction']:.3f}% | {r['sustained171to25_RMS_Nm_s']:.6f} | {r['diagnostic_remove_one_sample_RMS_Nm_s']:.6f} |")
    lines += ['', '## 已确认：时序与物理执行','',
      '逐步ledger中actuator_force与正式applied完全相同，τ[k-1]与上一步真实执行值逐样本吻合；17s第一帧没有置零差分。峰值requested=applied，非饱和剪裁、80Nm停止或自动重置产物。三组均无solver warning、weld失活或关节越界。',
      '全部窗口CSV保存峰值与8.5/17/25/26s前后各至少20ms实际/请求力矩；takeover前的力矩来自36000步ledger，尚不存在的控制器状态和期望轨迹记N/A。windows/*all_recorded_states.npz保留这些窗口的全部已记录控制状态。',
      '', '## Proposed：参考/反馈通路证据','',
      '17s名义位置连续，期望Y速度由0跳至0.078539816m/s（每臂），Z加速度由0跳至−0.246740110m/s²。实际EEF速度同拍变化极小。RAW的A4 D反馈Y分量从近0变至约4.46552m/s²，且ΔD=KD(Δhf_v−Δlocal_actual_velocity)代数残差'+f"{attribution['Proposed']['D_identity_change_residual']:.3e}"+'；不是仅凭“峰值接近17s”推断。',
      '同拍Primary EEF加速度Y分量约增5.79/5.75m/s²，A4修正Y分量约增4.886m/s²；执行加速度=Primary+A4修正逐样本闭合。接触测量变化范数仅'+f"{attribution['Proposed']['measured_contact_change_norm']:.3e}"+'，但由contact−residual重构的期望接触变化约3.061N/臂；因此同拍A4残差突变主要来自Primary期望接触变化，而非已测得的突然碰撞。',
      '该参考速度阶跃进入Primary等效项、本地D反馈及期望接触→导纳通路，随后关节命令、requested/applied出现真实跃变。F/R、gamma和lifecycle模式未切换；虚拟x/v仍按状态连续积分，未见重置证据。',
      '无法给出每个关节力矩突变中Primary接触项、自惯量、RBF各占多少百分比：正式RAW缺少逐tick nominal M/h、Primary effort/滤波状态及RBF分项/权重。不能把全部峰值独占归给某单一模块，也不能排除这些通路的叠加。',
      '', '## Carriero：可逐项重构的下层来源','',
      '17s期望chart位置连续，但其冻结CubicSpline计划的一阶导数在相邻采样间明显变化；由Eq19日志恢复的desired chart velocity及实际reference velocity、关节速度命令同步变化。下层τ=bias+proportional+integral可从RAW完整重构，峰值Δτ重构误差'+f"{attribution['Carriero']['torque_delta_reconstruction_error']:.3e}"+'Nm。',
      '按Δτ向量的有符号投影，P项、I项、bias对峰值Δτ的贡献分别为'+', '.join(f"{100*v:.4f}%" for v in attribution['Carriero']['signed_vector_projection_contributions'].values())+'；这是可直接核验的代数分解，不是外推被动性或稳定性结论。主尖峰与计划速度参考变化经PI比例项传播相符。',
      '', '## Liu：最大值并不在17s','',
      f"Liu最大值在index {attribution['Liu']['index']}（24.980s），仍在Circle阶段；correction_update={attribution['Liu']['correction_update']}。该拍包含25Hz修正更新和名义计划速度变化。完整变化向量见torque_rate_component_evidence.json；缺少M/h逐拍项，不能将小峰全部分配给Eq9或计划单一来源。不能用17s切换解释所有方法的最大点。",
      '', '## 持续高频成分与结论边界','']
    for r in rows:
        method=r['Method'];diag=diagnostics[method]['spectrum'];t=diag['applied_torque']['50'];rr=diag['applied_torque_rate']['50'];rr100=diag['applied_torque_rate']['100']
        lines.append(f"- {method}，17.1–25s：去均值applied torque的>50Hz能量占{100*t['fraction']:.3f}%，对应每关节HF RMS {t['RMS_per_joint']:.6f}Nm；rate的>50Hz能量占{100*rr['fraction']:.3f}%，>100Hz占{100*rr100['fraction']:.3f}%。")
    lines += ['',
      '频谱由原始7900×12样本的去均值rFFT、Parseval权重计算，未对正式时序滤波。它用于描述观测波动，不作因果辨识；端点不周期和窗泄漏也会影响频谱。分段0.5s证据见JSON。',
      '**Proposed不能被描述为“高RMS完全由一个切换点造成”或“去掉峰就平滑”：首100ms只占约48.2%，剩余RMS约51.44Nm/s；持续段具有明显高频力矩变化。** 高频力矩振幅相对持载偏置较小，但在连续差分中显著放大。不能仅以任务跟踪良好推断执行平滑，也不能仅由高频成分判定闭环数值失稳。',
      'Carriero约95.7%的Circle平方和集中在前100ms，去掉启动段后RMS约2.28Nm/s；Liu的峰值较小且分散。对Proposed持续高频的唯一来源，现有分项记录不足以区分NTSMC、A4反馈、RBF、离散执行与闭链动力学的耦合，本轮不以额外实验填补。',
      '论文必须保留正式Circle RMS及真实启动峰。诊断性去峰/截窗只作旁证；Carriero相对Proposed更平滑这一事实不因诊断截窗而删除。']
    (audit/'torque_rate_spike_audit.md').write_text('\n'.join(lines)+'\n')

def plot_spikes(audit,memory,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={'Proposed':'#153e75','Liu':'#db781b','Carriero':'#287b50'}
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'pdf.fonttype':42,'ps.fonttype':42})
    fig,axes=plt.subplots(3,3,figsize=(12,8),layout='constrained')
    for col,method in enumerate(METHODS):
        z,d=memory[method];r=next(x for x in rows if x['Method']==method)
        idx=z['global_index'];t=idx*DT;rate=np.linalg.norm(d['rate'],axis=1)
        circle=(idx>=17000)&(idx<25000);local=abs(idx-r['peak_index'])<=20
        axes[0,col].plot(t[circle],rate[circle],color=colors[method],lw=.65)
        axes[0,col].set(title=method,xlabel='Time (s)',ylabel='Torque-rate norm (N·m/s)',ylim=(0,None))
        axes[1,col].plot((t[local]-r['peak_index']*DT)*1000,rate[local],color=colors[method],lw=1,marker='.',ms=2)
        axes[1,col].set(xlabel='Time relative to peak (ms)',ylabel='Torque-rate norm (N·m/s)',ylim=(0,None))
        for a,label,color in ((0,'Arm 1, joint 1',colors[method]),(6,'Arm 2, joint 1','#555555')):
            axes[2,col].plot((t[local]-r['peak_index']*DT)*1000,z['applied_joint_torque'][local,a],color=color,label=label,lw=1)
            axes[2,col].plot((t[local]-r['peak_index']*DT)*1000,z['requested_joint_torque'][local,a],color=color,ls='--',lw=.6)
        axes[2,col].set(xlabel='Time relative to peak (ms)',ylabel='Applied torque (N·m)')
        axes[2,col].legend(fontsize=7,frameon=False)
        for ax in axes[:,col]:ax.grid(alpha=.2,lw=.4)
    fig.savefig(audit/'fig_torque_rate_spike_diagnostic.pdf',bbox_inches='tight')
    fig.savefig(audit/'fig_torque_rate_spike_diagnostic.png',dpi=350,bbox_inches='tight');plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    for j,name in enumerate(('top1_squared_fraction','top5_squared_fraction','top10_squared_fraction','first100ms_squared_fraction')):
        axs[0].bar(np.arange(3)+(j-1.5)*.18,[100*r[name] for r in rows],.18,label=('Top 1','Top 5','Top 10','First 100 ms')[j])
    axs[0].set_xticks(np.arange(3),METHODS);axs[0].set_ylabel('Circle squared-sum contribution (%)');axs[0].legend(fontsize=8,frameon=False)
    for j,name in enumerate(('Circle_formal_rate_RMS_Nm_s','sustained171to25_RMS_Nm_s','diagnostic_remove_one_sample_RMS_Nm_s')):
        axs[1].bar(np.arange(3)+(j-1)*.23,[r[name] for r in rows],.23,label=('Formal full Circle','17.1–25 s (diagnostic)','Remove top 1 (diagnostic)')[j])
    axs[1].set_xticks(np.arange(3),METHODS);axs[1].set_ylabel('Per-joint torque-rate RMS (N·m/s)');axs[1].legend(fontsize=7,frameon=False)
    for ax in axs:ax.grid(axis='y',alpha=.2,lw=.4);ax.set_ylim(bottom=0)
    fig.savefig(audit/'fig_torque_rate_squared_contributions.pdf',bbox_inches='tight')
    fig.savefig(audit/'fig_torque_rate_squared_contributions.png',dpi=350,bbox_inches='tight');plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(12,5.2),layout='constrained')
    for col,method in enumerate(METHODS):
        z,d=memory[method];mask=(z['global_index']>=20000)&(z['global_index']<20100)
        # Pick the largest steady-window rate-RMS joint, disclose its identity.
        steady=(z['global_index']>=17100)&(z['global_index']<25000)
        joint=int(np.argmax(np.mean(d['rate'][steady]**2,axis=0)))
        time=z['global_index'][mask]*DT
        axs[0,col].plot(time,z['applied_joint_torque'][mask,joint],color=colors[method],lw=1,marker='.',ms=2)
        axs[0,col].set(title=f'{method}: arm {joint//6+1}, joint {joint%6+1}',ylabel='Applied torque (N·m)')
        axs[1,col].plot(time,d['rate'][mask,joint],color=colors[method],lw=1,marker='.',ms=2)
        axs[1,col].set(xlabel='Time (s)',ylabel='Joint torque-rate (N·m/s)')
        for ax in axs[:,col]:ax.grid(alpha=.2,lw=.4);ax.ticklabel_format(axis='x',useOffset=False)
    fig.suptitle('Raw steady-Circle local window: no smoothing (20.000–20.099 s)',fontsize=10)
    fig.savefig(audit/'fig_sustained_torque_ripple_diagnostic.pdf',bbox_inches='tight')
    fig.savefig(audit/'fig_sustained_torque_ripple_diagnostic.png',dpi=350,bbox_inches='tight');plt.close(fig)

def readable_schema(path,relative):
    """Decode actual bytes; never execute archived Python or pickle objects."""
    suffix=path.suffix.lower();details={};ok=True
    if suffix=='.json':
        value=read(path);details=dict(format='JSON',container=type(value).__name__)
        ok=isinstance(value,(dict,list))
    elif suffix=='.py':
        ast.parse(path.read_text(),filename=relative);details=dict(format='Python AST',executed=False)
    elif suffix=='.npz':
        nonfinite={};arrays={}
        with np.load(path,allow_pickle=False) as z:
            for key in z.files:
                value=z[key];arrays[key]=dict(shape=value.shape,dtype=str(value.dtype))
                if value.dtype.kind in 'fci':
                    bad=~np.isfinite(value)
                    if bad.any():
                        # The frozen schedule deliberately leaves pregrasp
                        # desired payload pose undefined. No other NaN passes.
                        allowed=(key=='desired_pose' and 'task_schedule' in path.name and
                                 value.shape==(36000,7) and bool(np.all(np.isnan(value[:8500]))) and bool(np.isfinite(value[8500:]).all()))
                        nonfinite[key]=dict(count=int(bad.sum()),allowed_undefined_pregrasp=allowed)
                        ok &= allowed
            if path.name.endswith('_raw.npz'):
                required=('time','global_index','phase_id','qpos','qvel','payload_pose_actual','payload_pose_desired',
                    'physical_internal','contact_wrench_physical','grasp_matrix','applied_joint_torque','requested_joint_torque')
                ok &= all(k in z.files for k in required)
                ok &= np.array_equal(z['global_index'],np.arange(8500,36000))
                ok &= all(z[k].shape[0]==27500 for k in required)
        details=dict(format='NPZ',arrays=arrays,nonfinite=nonfinite)
    elif suffix=='.png':
        from PIL import Image
        with Image.open(path) as img:
            img.load();details=dict(format=img.format,size=img.size,dpi=img.info.get('dpi'))
            ok=img.format=='PNG' and min(img.size)>0
    elif suffix=='.pdf':
        result=subprocess.run(['pdfinfo',str(path)],capture_output=True,text=True)
        ok=result.returncode==0 and path.read_bytes().startswith(b'%PDF-')
        details=dict(format='PDF',pdfinfo_exit=result.returncode,pdfinfo=result.stdout,stderr=result.stderr)
    elif relative.endswith('.pkl.gz'):
        with gzip.open(path,'rb') as stream:data=stream.read()
        last=None;count=0
        for opcode,arg,pos in pickletools.genops(data):last=opcode.name;count+=1
        ok=last=='STOP';details=dict(format='gzip pickle structural opcodes',uncompressed_size=len(data),opcodes=count,unpickled=False)
    elif suffix in ('.xml','.urdf'):
        node=ET.parse(path).getroot();details=dict(format='XML',root=node.tag)
    elif suffix=='.stl':
        data=path.read_bytes();n=int.from_bytes(data[80:84],'little') if len(data)>=84 else -1
        binary=n>=0 and 84+50*n==len(data)
        if binary:
            dtype=np.dtype([('normal','<f4',(3,)),('vertices','<f4',(3,3)),('attr','<u2')])
            mesh=np.frombuffer(data,offset=84,dtype=dtype,count=n)
            ok=np.isfinite(mesh['vertices']).all();details=dict(format='binary STL',triangles=n)
        else:
            text=data.decode('utf-8');ok='solid' in text and 'endsolid' in text;details=dict(format='ASCII STL')
    elif suffix=='.obj':
        vertices=faces=0
        for line in path.read_text().splitlines():
            if line.startswith('v '):
                coordinates=np.asarray([float(x) for x in line.split()[1:4]])
                ok &= len(coordinates)==3 and bool(np.isfinite(coordinates).all());vertices+=1
            elif line.startswith('f '):faces+=1
        ok &= vertices>0 and faces>0;details=dict(format='OBJ',vertices=vertices,faces=faces)
    elif suffix=='.csv':
        with path.open(newline='') as stream:
            rows=list(csv.reader(stream))
        ok=bool(rows) and len(rows[0])>0 and all(len(r)==len(rows[0]) for r in rows)
        details=dict(format='CSV',rows=max(0,len(rows)-1),columns=len(rows[0]) if rows else 0)
    else:
        text=path.read_text();details=dict(format='UTF8 text',characters=len(text))
    return bool(ok),details

def directory_integrity(out,audit):
    manifest=read(out/'DELIVERY_MANIFEST.json');results=[]
    for relative,expected in manifest['files'].items():
        path=out/relative;exists=path.is_file()
        result=dict(path=relative,exists=exists,expected_size=expected['size_bytes'])
        if exists:
            result.update(size=path.stat().st_size,size_matches=path.stat().st_size==expected['size_bytes'],
                          sha256=sha(path),sha_matches=sha(path)==expected['sha256'])
            try:valid,details=readable_schema(path,relative);result.update(readable=True,schema_valid=valid,schema=details)
            except Exception as error:result.update(readable=False,schema_valid=False,error=repr(error))
        result['passed']=exists and all(result.get(k,False) for k in ('size_matches','sha_matches','readable','schema_valid'))
        results.append(result)
    write(audit/'file_integrity_inventory.json',dict(passed=all(r['passed'] for r in results),
        registered_files=len(results),bytes=sum(r.get('size',0) for r in results),files=results))
    csv_write(audit/'file_integrity_inventory.csv',[{k:v for k,v in r.items() if k!='schema'} for r in results])
    bad=[r['path'] for r in results if not r['passed']]
    if bad:raise RuntimeError(f'Original manifest validation failed: {bad}')
    return dict(passed=True,registered_files=len(results),registered_bytes=sum(r['size'] for r in results),
        exists_count=sum(r['exists'] for r in results),size_count=sum(r['size_matches'] for r in results),
        sha_count=sum(r['sha_matches'] for r in results),readable_schema_count=sum(r['schema_valid'] for r in results),missing_or_failed=bad)

def recalc_report(audit,result):
    lines=['# 正式指标独立复算','',
      '只读取原始NPZ、冻结配置和日志；使用现有独立模块的pure derived/phase_metrics/additional函数，不调用会覆盖正式文件的postprocess或verify入口，不导入MuJoCo，不积分。',
      f"共复算{result['comparisons']}个正式/每臂数值，全部一致={result['passed']}；最大绝对误差{result['max_absolute_error']:.3e}，最大相对误差{result['max_relative_error']:.3e}。",'',
      metrics.markdown(result['rows']),
      '位置以实际/期望COM，姿态SO(3)短弧；Physical Internal由独立重建G与Moore–Penrose投影计算。Force/Moment分母N×2臂，rate分母N×12关节；先用上一物理步真实actuator_force差分，再截窗。','']
    for method,v in result['methods'].items():
        lines.append(f"- {method}：36000步与27500个协作记录、8000/6000阶段点数、有限性、weld、无solver warning/80Nm/关节越界、共享扰动及ledger时序检查={v['passed']}；G FI最大残差{v['G_FI_max']:.6e}。")
    lines += ['', '冻结task_schedule.time采用区间结束标签（index+1）ms，实际控制/状态/力矩采用区间起点index ms。正式窗口和峰值定位始终以global_index与物理ledger为准；不能把schedule.time的1ms标签差误当消息延迟或力矩差分错位。该旧标签语义不改变本轮指标。',
      '本次还直接复核真实qfrc_applied安装座输入=stiffness×共享reference、8500步预抓取、接管初态逐字段、全参考逐元素、请求/实际力矩一致及完整物理时钟。',
      '逐项绝对/相对误差见independent_recalculation_metrics.csv；每臂复算值见recomputed_per_arm_metrics.csv。缺失/零分母相对误差记N/A。全部正式文件保持原字节，原评价定义未改变。']
    (audit/'independent_recalculation_report.md').write_text('\n'.join(lines)+'\n')

def readiness_report(audit,recalculation,semantics,communication,spike_rows):
    lines=['# 第五章5.3最终证据资格','',
      '**实验数据/既定G2–G5比较：READY_WITH_DISCLOSURES。第三章原稿逐式一致性：EVIDENCE_INCOMPLETE（文稿未取得）。未发现正式指标错误或可以据此直接确认的METHOD_MISMATCH。**',
      '', '## 方法正确性','',
      'Proposed静态路径与RAW代数证据确认Primary+A4、F/R有效；Secondary Relative/REF1与Common执行投影关闭。F/R中的R是本地EEF反馈。与归档G2–G5冻结参数一致，但未取得第三章实际方程，不能证明“第三章现稿全部匹配”。若第三章宣称开启上述额外Secondary机制，该表述不能由5.3支持，必须核对/限定。A4核心未因这些开关关闭而停用。',
      'Liu Eq9分布式运动修正及25Hz保持、Carriero六维导纳/分布式估计及各自PI执行适配仍在；当前资格属于适配实现，不继承原理想速度/弹性接触模型证明。',
      '', '## 比较公平性','',
      '模型、预抓取/接管初态、任务参考、已施加扰动、仿真时长/步长和独立评价一致；实际运动是闭环响应，不应强行一致。所有方法本地1kHz、消息100Hz；Proposed同tick同步+5ms平滑和共享几何，两个基线1ms队列，Liu另有25Hz修正保持，Carriero有估计滤波。因此不能写“等时延、等信息条件”，也不能把差异全归于A4；不因此自动否定本冻结平台整体比较。',
      '此外，RAW确认Liu/Carriero的本地EEF位姿缓存滞后一物理步，Proposed采用当前运动学快照；原适配接口的信息相位并不相同。需在实现条件中说明，尤其不能声称本地所有输入均同龄、或本比较唯一变量是A4。尚无反事实数据量化这一差异的影响。',
      '建议披露句：三方法在相同物理任务与统一评价下比较，各自保留冻结控制及通信实现；Proposed采用同步COMM100及因果平滑，Liu/Carriero采用1ms包延迟，相关信息年龄与执行代价差异一并报告。',
      '', '## 可支持的性能结论','',
      '- 在当前构型/单种子工况，Proposed两个阶段载荷位置和姿态RMS均低于两基线；随机扰动下位置保持更好。',
      '- Disturbance每臂归一化Physical Internal Force低于两基线；不能据此声称所有阶段或完整12D Internal全面最优。Circle Force略高于Liu，Moment高于两基线；Disturbance Moment高于Carriero。',
      '- Carriero的Moment在两阶段最低，相对Proposed的torque-rate RMS两阶段更低。不能说Carriero所有情况下比Liu更平滑：Circle Liu RMS更低。',
      '- 正确表述为跟踪、Force、Moment及执行代价的不同权衡，而非算法全局优越或统计显著性。',
      '', '## Torque-rate边界','',
      'Proposed峰值在17.000s，经参考速度阶跃→Primary/A4 D反馈/期望接触→执行命令的证据链确认相关直接通路；不是差分首帧置零错误、裁剪或求解器数值失败。最大单点约44.2%，首100ms约48.2%平方和；其余17.1–25s RMS约51.44Nm/s且有明显高频变化，所以不能用单一边界峰解释全部高执行成本。',
      'Carriero最大点亦在17.000s，P/I/bias分解可闭合，主要经速度命令和PI比例项；约95.7%平方和在首100ms。Liu最大点24.980s，包含25Hz修正更新。Proposed持续高频的分项唯一来源、RBF与Primary各自比例未被现有RAW辨识。必须保留正式[17,25) RMS，不删峰美化。',
      '', '## 写作资格与仍需的证据','',
      '5.3可以据这套有效正式数据开始写作，并同步披露上述控制结构、通信条件和执行成本。要声称与第三章原理论逐式完全一致，仍必须取得第三章原稿逐式核对；这不是本轮可以用代码名称替代的证据。',
      '如要解释Proposed持续高频的唯一通路，或声称同通信条件下的架构因果收益，需要额外完整分项日志或预注册延迟敏感性对照；本轮不新增仿真，且这些不是呈现当前整体性能权衡的前置条件。',
      '', '## 实质局限','',
      '单随机seed、固定机器人/抓持构型、MuJoCo而非实物、MONITOR_ONLY非安全证明、跨方法信息条件差异、理想局部传感代理/初始anchor、Python离散仿真时钟非真实硬实时。只在本冻结工况内解释结果。',
      '', '## 归档','',
      '完整证据包与解压后复算的最终文件数、大小、哈希和格式检查见FULL_EVIDENCE_VERIFICATION.md及外部ZIP_FINAL_VERIFICATION.json；不得用旧部分上传ZIP替代新完整包。']
    (audit/'PAPER_5_3_FINAL_READINESS.md').write_text('\n'.join(lines)+'\n')

def run_audit(out,resume=False):
    audit=out/'final_audit'
    if audit.exists() and any(audit.iterdir()) and not resume:raise ValueError('final_audit exists; use --resume for this new audit only')
    audit.mkdir(exist_ok=True)
    protected_path=audit/'formal_files_before.json'
    if not protected_path.exists():write(protected_path,old_files(out))
    before=read(protected_path)
    inventory=directory_integrity(out,audit)
    result,memory=independent_recalculate(out,audit)
    recalc_report(audit,result)
    semantics=execution_semantics(out,audit,memory['Proposed'][0])
    comm_rows=[];comm_evidence={};spike_rows=[];spike_details={}
    for method,(z,d) in memory.items():
        rows,evidence=communication_analysis(out,audit,method,z);comm_rows.extend(rows);comm_evidence[method]=evidence
        peak,detail=spike_analysis(out,audit,method,z,d);spike_rows.append(peak);spike_details[method]=detail
    communication_report(audit,comm_rows,comm_evidence)
    attribution=spike_attribution(out,audit,memory,{r['Method']:r for r in spike_rows})
    spike_report(audit,spike_rows,spike_details,attribution)
    plot_spikes(audit,memory,spike_rows)
    readiness_report(audit,result,semantics,comm_evidence,spike_rows)
    current=old_files(out);unchanged=current==before
    write(audit/'formal_readonly_verification.json',dict(passed=unchanged,files=len(before),before=before,after=current,physics_steps=0))
    summary=dict(passed=inventory['passed'] and result['passed'] and semantics['passed'] and unchanged,
        original_manifest=inventory,recalculation=result,semantics=semantics,
        communication=comm_evidence,spike_rows=spike_rows,formal_files_unchanged=unchanged,
        manuscript_equation_match='NOT_VERIFIABLE_WITH_AVAILABLE_DOCUMENTS',readiness='READY_WITH_DISCLOSURES',physics_steps=0)
    write(audit/'audit_summary.json',summary)
    if not summary['passed']:raise RuntimeError('Audit failed; inspect evidence, do not alter formal records')
    tools=audit/'tools';tools.mkdir(exist_ok=True)
    shutil.copy2(Path(__file__),tools/Path(__file__).name)
    test_source=ROOT/'tests/test_ch5_3_final_evidence_audit.py'
    if test_source.exists():shutil.copy2(test_source,tools/test_source.name)
    (audit/'REPRODUCE_FINAL_AUDIT.md').write_text('''# Read-only final audit reproduction

Use conda environment mujoco_warp_rl. No MuJoCo/controller import or physics step is needed.

From a complete extracted bundle (replace /tmp/recomputed with a new destination):

```bash
python -B final_audit/tools/ch5_3_final_evidence_audit.py --stage recalc-only --out . --write-to /tmp/recomputed
```

This loads the exact bundled analysis_source_snapshot module and only the extracted RAW/config/log files. It writes recomputation results outside the formal dataset. It does not call the old postprocess/verify entrypoints that would overwrite formal outputs.

Original formal DELIVERY_MANIFEST.json is preserved (773 registered files). package_contents_sha256.json covers the actual full bundle, including new final audit evidence; its own hash is recorded by the external final ZIP verification. Archive verification reads and hashes every entry, extracts into a new temporary directory, launches the above pure recomputation in a fresh process, and opens/renders PDF/PNG files. Pickles are only structurally parsed, never unpickled or executed.

The third-chapter manuscript was not present and no connected document session was available; no claim of equation-by-equation manuscript agreement is made.
''')
    print('READ_ONLY_AUDIT_PASSED',audit,flush=True)
    return summary

def archive_sources(out):
    """Seal all original files and final-audit evidence; exclude output archives."""
    excluded={'package_contents_sha256.json','ZIP_FINAL_VERIFICATION.json','ZIP_PROBE_VERIFICATION.json',
              'FULL_EVIDENCE_ARCHIVE.sha256','package_build_log.json'}
    return [p for p in sorted(out.rglob('*')) if p.is_file() and p.suffix!='.zip' and
            not p.name.endswith('.zip.sha256') and p.name not in excluded]

def build_archive(out,path):
    audit=out/'final_audit';files=archive_sources(out)
    index={str(p.relative_to(out)):dict(size=p.stat().st_size,sha256=sha(p)) for p in files}
    index_path=audit/'package_contents_sha256.json'
    write(index_path,dict(root_directory=out.name,files=index,
        self_exclusion='This index is not self-hashed. Its SHA256 is recorded in external ZIP_FINAL_VERIFICATION.json and protected by the ZIP SHA256 sidecar.'))
    files.append(index_path)
    with zipfile.ZipFile(path,'w',allowZip64=True,compression=zipfile.ZIP_DEFLATED,compresslevel=6) as package:
        for p in files:
            # NPZ, PNG and gzip are already losslessly compressed. Storing
            # their bytes avoids expensive re-compression and any conversion.
            method=zipfile.ZIP_STORED if p.suffix.lower() in ('.npz','.png','.gz') else zipfile.ZIP_DEFLATED
            package.write(p,(Path(out.name)/p.relative_to(out)).as_posix(),compress_type=method)
    return index,len(files)

def verify_archive(path,out,temporary_prefix):
    audit=out/'final_audit';entry_hashes={};entry_sizes={};inner_results={};total=0
    with zipfile.ZipFile(path) as package:
        names=package.namelist()
        if len(names)!=len(set(names)):raise ValueError('Duplicate archive member')
        if package.testzip() is not None:raise ValueError('ZIP CRC failure')
        for info in package.infolist():
            name=Path(info.filename)
            if name.is_absolute() or '..' in name.parts:raise ValueError('Unsafe archive path')
            digest=hashlib.sha256();count=0
            with package.open(info) as stream:
                while True:
                    chunk=stream.read(1024*1024)
                    if not chunk:break
                    digest.update(chunk);count+=len(chunk)
            if count!=info.file_size:raise ValueError('Archive size mismatch')
            entry_hashes[info.filename]=digest.hexdigest();entry_sizes[info.filename]=count;total+=count
        index_name=out.name+'/final_audit/package_contents_sha256.json'
        content=json.loads(package.read(index_name))
        for relative,expected in content['files'].items():
            name=out.name+'/'+relative
            inner_results[name]=name in entry_hashes and entry_hashes[name]==expected['sha256'] and entry_sizes[name]==expected['size']
        if not all(inner_results.values()) or len(inner_results)+1!=len(names):raise ValueError('Internal package manifest mismatch')
        # Compare every original 773 registered file against its preserved manifest.
        original=json.loads(package.read(out.name+'/DELIVERY_MANIFEST.json'))
        original_checks={relative:entry_hashes.get(out.name+'/'+relative)==expected['sha256'] and
            entry_sizes.get(out.name+'/'+relative)==expected['size_bytes'] for relative,expected in original['files'].items()}
        if not all(original_checks.values()):raise ValueError('Original registered evidence missing from ZIP')
        with tempfile.TemporaryDirectory(prefix=temporary_prefix) as temp:
            temp=Path(temp);package.extractall(temp);dataset=temp/out.name
            extraction={name:sha(temp/name)==digest and (temp/name).stat().st_size==entry_sizes[name]
                        for name,digest in entry_hashes.items()}
            if not all(extraction.values()):raise ValueError('Extracted hash failure')
            target=temp/'recalculation';script=dataset/'final_audit/tools/ch5_3_final_evidence_audit.py'
            command=[sys.executable,'-B',str(script),'--stage','recalc-only','--out',str(dataset),'--write-to',str(target)]
            process=subprocess.run(command,cwd=dataset,capture_output=True,text=True,
                env={**__import__('os').environ,'PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1'})
            if process.returncode:raise RuntimeError(f'Extracted recomputation failed: {process.stdout}\n{process.stderr}')
            recompute=read(target/'independent_recalculation.json')
            if not recompute['passed']:raise ValueError('Extracted metric mismatch')
            actual_source=read(target/'recalculation_origin.json')
            if not Path(actual_source['metric_module']).is_relative_to(dataset):raise ValueError('Recomputation borrowed a host metric module')
            formats={}
            for p in sorted((dataset/'figures').glob('*'))+sorted((dataset/'final_audit').glob('fig_*.pdf'))+sorted((dataset/'final_audit').glob('fig_*.png')):
                if p.suffix not in ('.pdf','.png'):continue
                valid,detail=readable_schema(p,str(p.relative_to(dataset)))
                if not valid:raise ValueError(f'Figure cannot open: {p}')
                if p.suffix=='.pdf':
                    render=subprocess.run(['pdftoppm','-f','1','-singlefile','-scale-to','512','-png',str(p),str(temp/'pdf_preview')],capture_output=True)
                    if render.returncode:raise ValueError(f'PDF cannot render: {p}')
                    from PIL import Image
                    with Image.open(temp/'pdf_preview.png') as preview:preview.load()
                    detail['rendered_first_page']=True
                formats[str(p.relative_to(dataset))]=detail
            scatter=read(dataset/'figures/figure_data.json');table=metrics.csv_rows(dataset/'tables/comparison_phase_metrics.csv')
            rows={(r['Phase'],r['Method']):r for r in table}
            scatter_checks={axis:{method:coordinates==[float(rows[('Disturbance',method)][metrics.METRICS[0]]),
                 float(rows[('Disturbance',method)][metrics.METRICS[4 if axis=='force' else 5]])]
                 for method,coordinates in mapping.items()} for axis,mapping in scatter['tradeoff'].items()}
            if not all(v for group in scatter_checks.values() for v in group.values()):raise ValueError('Extracted CSV/scatter mismatch')
            # A second fresh hash pass proves pure extracted recomputation did
            # not modify the package inputs, not merely the source directory.
            preserved=all(sha(temp/name)==digest for name,digest in entry_hashes.items())
            if not preserved:raise ValueError('Recomputation modified extracted inputs')
            result=dict(passed=True,archive=str(path),archive_bytes=path.stat().st_size,uncompressed_bytes=total,
                actual_file_count=len(names),fully_read_entries=len(entry_hashes),CRC_checked=True,
                individually_hashed_entries=len(entry_hashes),internal_manifest_hashed_entries=len(inner_results),
                internal_manifest_self_sha256=entry_hashes[index_name],original_registered_count=len(original_checks),
                original_registered_sha_passed=sum(original_checks.values()),
                extracted_sha_passed=sum(extraction.values()),fresh_extraction_directory=str(temp),
                extracted_metric_comparisons=recompute['comparisons'],extracted_metric_max_abs_error=recompute['max_absolute_error'],
                extracted_six_rows=recompute['rows'],extracted_metric_module=actual_source,
                scatter_coordinates=scatter_checks,figures_opened=len(formats),figure_open_results=formats,
                extracted_inputs_unchanged=preserved,physics_steps=0,
                entry_sha256=entry_hashes,entry_sizes=entry_sizes,
                stderr=process.stderr,stdout=process.stdout)
    return result

def full_evidence_report(out,probe):
    audit=out/'final_audit';summary=read(audit/'audit_summary.json')
    inventory=summary['original_manifest']
    lines=['# 完整证据包核验','',
      '**PASS：本地登记文件逐项读取/校验通过；完整ZIP实际读取、CRC、逐条SHA256、全新临时目录解压、解压后独立复算和PDF/PNG打开均执行。最终封包仍以外部ZIP_FINAL_VERIFICATION.json及ZIP SHA256 sidecar为准。**','',
      f"原DELIVERY_MANIFEST登记{inventory['registered_files']}项，实际存在/大小/SHA256/可读schema各通过{inventory['sha_count']}项；登记内容总计{inventory['registered_bytes']}字节。未按旧部分上传包作推断。",
      f"全包实际文件数{probe['actual_file_count']}，实际完整读取及逐文件哈希{probe['individually_hashed_entries']}；原773条登记文件全部包含。当前封包总非压缩大小约{probe['uncompressed_bytes']}字节，最终精确大小和ZIP字节数见外部最终验证JSON（报告文字变化会改变压缩大小）。",
      f"内部package_contents_sha256清单覆盖{probe['internal_manifest_hashed_entries']}个成员；清单自身不自引用，其SHA256及所有{probe['actual_file_count']}个成员的实际SHA256由外部最终核验记录。",
      f"全新目录实际解压并逐文件重新哈希；新进程从解压后的analysis_source_snapshot加载模块，复算{probe['extracted_metric_comparisons']}个正式/每臂数值，最大绝对误差{probe['extracted_metric_max_abs_error']:.3e}。没有借用宿主RAW或模块。",
      f"解压后正常打开{probe['figures_opened']}个PDF/PNG；PDF另实际渲染第一页，原正式散点坐标与CSV逐值一致。RAW无有损转换或降采样，NPZ/PNG/gzip按原字节ZIP_STORED。",
      '', '## 包内内容','',
      '- 原实验目录的全部776个既有文件，含完整三组RAW、前8500步、36000步ledger、控制/通信日志、冻结源码/模型、正式CSV、图件、原773项manifest及原16项测试日志。',
      '- 新A–D审查报告、细粒度通信重构、峰值窗口及全部已记录状态、诊断图、逐指标误差、文件可读性清单、审查脚本/新增测试/测试日志、README。',
      '- 新完整内容清单package_contents_sha256.json；原DELIVERY_MANIFEST未改写，不把新增审查文件伪称原773项。',
      '', '## 两阶段封包与独立证据','',
      '先完成同一内容集合的探测包验证，再将本文真实核验事实写入包内并重建最终ZIP；最终ZIP再完整读取/CRC/哈希/解压/新进程复算/图件检查。最终包只在这些复核全部通过后交付。外部ZIP_FINAL_VERIFICATION.json为最终字节版本的核验记录，ZIP旁.sha256封存最终字节。避免把ZIP自身哈希放入其内部导致自引用。',
      '完整性检查逐文件执行exists→size→SHA256→readable→schema。Python仅AST解析；native pickle/gzip仅校验压缩及pickle指令结构，不反序列化运行。task_schedule预抓取阶段未定义desired_pose的NaN单独标识，不能当作正式RAW非有限值。',
      '本轮不执行MuJoCo、不改正式评价和控制参数；正式原文件的审查前后SHA256见formal_readonly_verification.json。无缺失项或被删除的异常样本。']
    (audit/'FULL_EVIDENCE_VERIFICATION.md').write_text('\n'.join(lines)+'\n')

def package_all(out):
    audit=out/'final_audit';summary=read(audit/'audit_summary.json')
    if not summary['passed']:raise RuntimeError('Audit must pass before packaging')
    tests=read(audit/'new_test_results.json')
    if not tests['passed']:raise RuntimeError('New numerical tests must pass')
    final=audit/'ch5_3_comparative_studies_20261030_FULL_EVIDENCE.zip'
    if final.exists():raise ValueError('Final ZIP already exists; do not overwrite a sealed package')
    # The report already exists during both packaging rounds: same entry count.
    (audit/'FULL_EVIDENCE_VERIFICATION.md').write_text('# Full evidence verification\n\nPending actual ZIP verification; not a PASS statement.\n')
    candidate=audit/'.full_evidence_probe.zip'
    index,count=build_archive(out,candidate)
    print('VERIFY_PROBE',candidate,'entries',count,flush=True)
    probe=verify_archive(candidate,out,'ch5_3_probe_')
    write(audit/'ZIP_PROBE_VERIFICATION.json',probe)
    full_evidence_report(out,probe)
    index,count=build_archive(out,final)
    print('VERIFY_FINAL',final,'entries',count,flush=True)
    result=verify_archive(final,out,'ch5_3_final_')
    if result['actual_file_count']!=probe['actual_file_count']:raise ValueError('Sealed member set changed unexpectedly')
    result['archive_sha256']=sha(final)
    result['formal_originals_unchanged']=old_files(out)==read(audit/'formal_files_before.json')
    if not result['formal_originals_unchanged']:raise RuntimeError('Formal source evidence changed')
    write(audit/'ZIP_FINAL_VERIFICATION.json',result)
    final.with_suffix('.zip.sha256').write_text(result['archive_sha256']+'  '+final.name+'\n')
    candidate.unlink()
    print(json.dumps({k:result[k] for k in ('passed','archive','archive_bytes','actual_file_count','individually_hashed_entries','original_registered_sha_passed','extracted_metric_max_abs_error','archive_sha256')},ensure_ascii=False),flush=True)
    return result

def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--out',type=Path,default=DEFAULT)
    parser.add_argument('--stage',choices=('audit','package','all','recalc-only'),default='audit')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--write-to',type=Path)
    args=parser.parse_args();out=args.out.resolve()
    # Audit code cannot accidentally import or execute the simulator/controllers.
    class NoSimulationImports:
        @staticmethod
        def find_spec(fullname,path=None,target=None):
            if fullname=='mujoco' or fullname.startswith(('mujoco.','developsuit')):
                raise ImportError('Final evidence audit forbids simulator/controller imports')
    sys.meta_path.insert(0,NoSimulationImports())
    if args.stage=='recalc-only':
        if args.write_to is None:raise ValueError('--write-to outside the evidence directory required')
        target=args.write_to.resolve()
        if target==out or target.is_relative_to(out):raise ValueError('Cannot write into extracted formal evidence')
        result,_=independent_recalculate(out,target)
        write(target/'recalculation_origin.json',dict(metric_module=str(Path(metrics.__file__).resolve()),
            audit_script=str(Path(__file__).resolve()),data_root=str(out),simulator_imported='mujoco' in sys.modules,
            controller_imported=any(k.startswith('developsuit') for k in sys.modules)))
        if not result['passed']:raise SystemExit(2)
        print('Extracted independent recomputation passed; comparisons',result['comparisons']);return
    if args.stage in ('audit','all'):run_audit(out,args.resume)
    if args.stage in ('package','all'):package_all(out)

if __name__=='__main__':main()
