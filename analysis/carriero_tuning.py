"""Frozen finite study; original controller files and historical archives stay read-only."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from .communication_review import CORE_SOURCES, audit_archive
from .composite_metrics import ROOT, DEFAULT_DATA, Inputs, METRICS, analyze_run, sha, safe
from .composite_reports import write_json, write_csv

DEFAULT_OUTPUT=ROOT/'results/carriero_communication_tuning_20261109'


def candidate_plan():
    kp=np.array([1700.,1500.,1500.,82.28,72.6,72.6]);kd=np.array([600.,700.,1000.,29.04,33.88,48.4])
    return [dict(id=key,wn_rad_s=wn,upper_KP_scale=ps,upper_KD_scale=ds,
        upper=dict(k0=200.,KP=(kp*ps).tolist(),KD=(kd*ds).tolist(),mass_kg=.25,com_object_m=[.02,0.,.008],
            communication_period_s=.01,communication_delay_s=.001,local_period_s=.001,gravity_measurement_compensation=True),
        servo=dict(kv_per_s=2*wn,ki_per_s2=wn**2,nominal_natural_rate_per_s=wn,damping_ratio=1.))
        for key,wn,ps,ds in [('C0',20.,1.,1.),('C1',40.,1.,1.),('C2',80.,1.,1.),('C3',40.,4.,2.),('C4',80.,4.,2.)]]


def selection(rows):
    """No CoMLA result is an input to the selection rule."""
    baseline=next(r for r in rows if r['candidate']=='C0')
    valid=[r for r in rows if r['status']=='PASS']
    if not valid or baseline['status']!='PASS':raise ValueError('A valid original baseline is required')
    score_fields=('internal_force_rms_N','internal_moment_rms_Nm','torque_rate_rms_Nm_s')
    records=[]
    for row in valid:
        entry=dict(candidate=row['candidate'],meets_targets=row['position_peak_mm']<=3. and row['orientation_peak_deg']<=2.,
            violation_ratio=max(row['position_peak_mm']/3.,row['orientation_peak_deg']/2.),
            secondary_score=float(np.mean([row[k]/baseline[k] for k in score_fields])))
        records.append(entry)
    feasible=[r for r in records if r['meets_targets']]
    picked=min(feasible,key=lambda r:(r['secondary_score'],r['candidate'])) if feasible else min(records,key=lambda r:(r['violation_ratio'],r['secondary_score'],r['candidate']))
    return dict(selected=picked['candidate'],targets_met_on_selection_sequence=bool(feasible),ranking=records,
        policy='Among valid candidates satisfying both peaks, minimize equal-weight mean of Force/Moment/torque-rate ratios to C0. If none, minimize max(position_peak/3,orientation_peak/2), then the same secondary score, then candidate ID. No validation-driven reselection.')


def audit_and_freeze(out,history):
    if out.exists() and any(out.iterdir()):raise FileExistsError('Use --resume for an existing study, or a new output')
    out.mkdir(parents=True)
    inputs=Inputs();audits={m:audit_archive(history,m,inputs) for m in ('Proposed','Liu','Carriero')}
    frozen={}
    for relative in CORE_SOURCES:
        current=ROOT/relative;old=history/'source_snapshot'/relative
        frozen[relative]=dict(current_sha256=sha(inputs.track(current)),historical_sha256=sha(inputs.track(old)))
        if frozen[relative]['current_sha256']!=frozen[relative]['historical_sha256']:
            raise RuntimeError('Core differs from formal archive; cannot reuse it as a matched original: '+relative)
    # Numerical interface probes execute controller equations only; no physics.
    probe=out/'audit/interface_probes.json'
    subprocess.run([sys.executable,'-B','-m','analysis.carriero_tuning_worker','--probe',str(probe)],cwd=ROOT,check=True)
    probe_value=json.loads(probe.read_text())
    if not all(a['status']=='PASS' for a in audits.values()) or probe_value['status']!='PASS':
        write_json(out/'audit/communication_review.json',audits)
        raise RuntimeError('Communication review failed; do not run a parameter study')
    write_json(out/'audit/communication_review.json',audits)
    report='''# 第一阶段：只读通信审查

CoMLA、Liu、Carriero当前正式实现均符合每方向跨机器人消息不超过100Hz、本地控制不超过1kHz和因果缓存约束，无需通信接口适配。

| 方法 | 跨臂信息 | 周期/传输 | 本地机制 |
|---|---|---|---|
| CoMLA | EEF pose+twist | 10ms / 同tick到达 | 本地1ms；收到包后5ms因果三次平滑；Secondary无通信 |
| Liu | 本臂六维xi关节误差 | 10ms / 1ms后到达 | 本地1ms速度PI；Eq9修正每40ms更新并保持 |
| Carriero | 重力补偿wrench及估计副本 | 10ms / 1ms后到达 | 本地1ms估计/导纳/速度PI；邻臂源仅取已收到的wrench |

三者接触反馈使用本臂上一1ms完成Observer包。基线EEF/J/root几何沿用上一Euler缓存，q/dq仍为当前状态；CoMLA刷新当前几何。此差异与消息延迟分开披露，审查不修改控制时序。

Carriero根据自身EEF和已知刚性抓持标定重建全体抓持几何，不读取邻臂实时位姿。Liu和Carriero均需现有跨臂包，不加新通信层；CoMLA Secondary无需跨臂包，也不增加通信。预先给定的完整期望轨迹/静态标定是任务定义，不是未来物理状态；计划器不访问未来实际状态或扰动序列。

实际发送/接收事件、缓存年龄与源状态方程逐帧重建见communication_review.json；扰动邻臂当前测量但固定既有包的反事实接口检查见interface_probes.json。跨臂真值仅可用于记录/安全诊断，不进入各臂控制输入。CoMLA的0ms和基线的1ms传输差异保留，不能称完全等延迟条件。
'''
    (out/'audit/communication_review.md').write_text(report)
    plan=dict(created_utc=datetime.now(timezone.utc).isoformat(),historical_archive=str(history),
        candidates=candidate_plan(),max_unique_configurations=5,training_seed=20261025,validation_seed=20261109,
        task='circle_with_noise',evaluation_window_s=[17,25],physics_and_local_dt_s=.001,
        thresholds=dict(position_peak_mm=3.,orientation_peak_deg=2.),
        selection_rule='Eligible: complete valid RAW, peaks <=3mm and <=2deg. Among eligible minimize mean(F/F_C0,M/M_C0,rate/rate_C0). If none minimize max(p_peak/3,R_peak/2), then secondary score, then ID; report unmet requirements. Freeze selection before validation; never reselect from holdout.',
        scope='Carriero upper KP/KD and own PI gain values only, same gains both arms; no law/observer/communication/model/CoMLA changes.',
        motivation='PI nominal critically damped bandwidths 20/40/80 rad/s bracket the 10 Hz base-noise cutoff. KP*4,KD*2 doubles admittance relaxation poles, halves force-to-reference-velocity mobility and quarters static compliance. k0=200 fixed.',
        validation_runs=['Carriero_C0','Carriero_selected','Proposed','Liu'],
        core_sources=frozen,protected_inputs=inputs.verify(),no_communication_adaptation_needed=True,
        original_result_reuse='C0, Proposed and Liu reuse full verified 20261108 physical runs with exact same source/model/initial/reference/noise. No synthetic trajectory reuse.')
    write_json(out/'STUDY_PLAN_FROZEN.json',plan)
    write_json(out/'STUDY_PLAN_SHA256.json',dict(sha256=sha(out/'STUDY_PLAN_FROZEN.json')))
    return plan


def prepare_case(out,label,candidate,seed):
    """Fresh source snapshot and normal from-zero plant; override only run config."""
    from demo._ch5_3.pipeline import prepare
    case=out/'runs'/label
    if case.exists():return case
    case=prepare(case,['Carriero'],None,'circle_with_noise')
    cfg=json.loads((case/'EXPERIMENT_CONFIGURATION.json').read_text());cfg['white_noise_seed']=seed
    cfg['study_candidate']=candidate['id'];cfg['study_plan_sha256']=sha(out/'STUDY_PLAN_FROZEN.json')
    for path in ('EXPERIMENT_CONFIGURATION.json','config/frozen_experiment_config.json'):write_json(case/path,cfg)
    write_json(case/'configs/CARRIERO.json',candidate['upper'])
    write_json(case/'config/STUDY_EFFECTIVE_PARAMETERS.json',candidate)
    script=case/'source_snapshot/demo/demo_ch5_3_comparative_studies.py'
    log=case/'logs/preflight.log'
    with log.open('w') as stream:
        child=subprocess.run([sys.executable,'-B',str(script),'--out',str(case),'--prepare-worker'],cwd=case,stdout=stream,stderr=subprocess.STDOUT)
    if child.returncode:raise RuntimeError('Preflight failed; see '+str(log))
    return case


def run_case(case,method):
    status=case/'audit'/f'{method}_run_status.json'
    if status.exists():return dict(case=str(case),method=method,reused_existing_attempt=True,returncode=0)
    log=case/'logs'/f'study_{method}.log'
    print('START',case.name,method,flush=True)
    with log.open('w') as stream:
        process=subprocess.run([sys.executable,'-B','-m','analysis.carriero_tuning_worker','--data',str(case),'--method',method],
            cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    value=dict(case=str(case),method=method,returncode=process.returncode,log=str(log))
    write_json(case/'audit'/f'{method}_study_exit.json',value)
    print('FINISH',case.name,method,process.returncode,flush=True)
    return value


def run_batch(jobs,workers):
    # Separate native processes, isolated outputs; no shared simulation state.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(run_case,*job) for job in jobs]
        return [future.result() for future in as_completed(futures)]


def collect(out,plan,validation=False):
    inputs=Inputs();results=[]
    if not validation:
        jobs=[('C0',Path(plan['historical_archive']),'Carriero')]+[(c['id'],out/'runs'/('train_'+c['id']),'Carriero') for c in plan['candidates'][1:]]
    else:
        selected=json.loads((out/'SELECTION_FROZEN.json').read_text())['selected']
        jobs=[('C0',out/'runs/validation_C0','Carriero'),(selected,out/'runs'/('validation_'+selected),'Carriero'),
            ('Proposed',out/'runs/validation_C0','Proposed'),('Liu',out/'runs/validation_C0','Liu')]
        jobs=list(dict.fromkeys(jobs))
    for candidate,source,method in jobs:
        result=analyze_run('comparison',method,source,inputs)
        result.row.update(candidate=candidate,seed=plan['validation_seed'] if validation else plan['training_seed'],source=str(source))
        result.diagnostics['communication_review']=audit_archive(source,method,inputs)
        if result.diagnostics['communication_review']['status']!='PASS':result.row['status']='FAIL'
        results.append(result)
    prefix='validation' if validation else 'candidates'
    write_json(out/'tables'/f'{prefix}_full_precision.json',[r.row for r in results])
    write_json(out/'diagnostics'/f'{prefix}.json',{r.row['candidate']:r.diagnostics for r in results})
    for r in results:
        if r.curves:
            target=out/'data'/f'{prefix}_{r.row["candidate"]}_timeseries.npz';target.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(target,**r.curves)
    write_json(out/'diagnostics'/f'{prefix}_input_hashes.json',inputs.verify())
    return results


def verify_protected(plan):
    for path,digest in plan['protected_inputs'].items():
        if sha(Path(path))!=digest:raise RuntimeError('Protected source/history changed: '+path)


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--history',type=Path,default=DEFAULT_DATA/'comparison')
    parser.add_argument('--stage',choices=('audit','run','report'),default='run')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();out=args.output.resolve()
    if not 1<=args.workers<=4:parser.error('--workers must be 1..4')
    for name in ('demo','developsuit','configs','analysis','tests','archive'):
        path=ROOT/name
        if out==path or out.is_relative_to(path) or path.is_relative_to(out):raise ValueError('Output overlaps source')
    history=args.history.resolve()
    if history==out or history.is_relative_to(out) or out.is_relative_to(history):raise ValueError('Output overlaps original archive')
    if args.resume or args.stage=='report':
        plan=json.loads((out/'STUDY_PLAN_FROZEN.json').read_text())
        assert sha(out/'STUDY_PLAN_FROZEN.json')==json.loads((out/'STUDY_PLAN_SHA256.json').read_text())['sha256']
        verify_protected(plan)
    else:plan=audit_and_freeze(out,history)
    if args.stage=='audit':print('AUDIT PASS; frozen plan:',out/'STUDY_PLAN_FROZEN.json');return 0
    if args.stage=='run':
        jobs=[(prepare_case(out,'train_'+c['id'],c,plan['training_seed']),'Carriero') for c in plan['candidates'][1:]]
        write_json(out/'diagnostics/training_worker_exits.json',run_batch(jobs,args.workers))
        candidates=collect(out,plan)
        chosen=selection([r.row for r in candidates]);chosen['frozen_utc']=datetime.now(timezone.utc).isoformat()
        select_path=out/'SELECTION_FROZEN.json'
        if select_path.exists():
            old=json.loads(select_path.read_text());assert old['selected']==chosen['selected'];chosen=old
        else:write_json(select_path,chosen)
        print('SELECTION',chosen['selected'],'targets met:',chosen['targets_met_on_selection_sequence'],flush=True)
        configs={c['id']:c for c in plan['candidates']};selected=chosen['selected']
        base=prepare_case(out,'validation_C0',configs['C0'],plan['validation_seed'])
        tuned=base if selected=='C0' else prepare_case(out,'validation_'+selected,configs[selected],plan['validation_seed'])
        jobs=[(base,m) for m in ('Carriero','Proposed','Liu')]
        if tuned!=base:jobs.append((tuned,'Carriero'))
        # Same directory has independent per-method output trees. Preparation
        # is complete before concurrent runs; all immutable inputs are shared.
        write_json(out/'diagnostics/validation_worker_exits.json',run_batch(jobs,args.workers))
        collect(out,plan,validation=True)
    from .carriero_tuning_report import report
    from .offline import no_physics
    with no_physics():summary=report(out,plan)
    verify_protected(plan)
    return 0 if summary['status']=='PASS' else 2
