"""Independent Chapter 5.3 metrics: NumPy/SciPy only, no controller imports.

python -B analysis/ch5_3_independent_metrics.py --out RESULTS [--verify]
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
if __package__:
    from .payload_com_metrics import com_tracking
else:
    from payload_com_metrics import com_tracking

METHODS=('Proposed','Liu','Carriero')
PHASES={'Circle':(17000,25000),'Disturbance':(26000,32000)}
METRICS=('Position RMS (mm)','Position Peak (mm)','Orientation RMS (deg)','Orientation Peak (deg)',
         'Internal Force RMS (N)','Internal Moment RMS (N·m)','Torque-rate RMS (N·m/s)')
FIELDS=('Phase','Method',*METRICS)
DT=.001

def configure_phases(out):
    """Use only the selected evaluation stage for the 25 s composite task."""
    global PHASES
    cfg=read(Path(out)/'config/frozen_experiment_config.json')
    if cfg.get('scenario') == 'circle_with_noise':
        PHASES={'Circle':(17000,25000)}
    else:
        PHASES={'Circle':(17000,25000),'Disturbance':(26000,32000)}
    return PHASES

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def load(path):
    with np.load(path,allow_pickle=False) as f:return {k:f[k] for k in f.files}

def read(path):return json.loads(Path(path).read_text())

def _safe(x):
    if isinstance(x,np.ndarray):return _safe(x.tolist())
    if isinstance(x,np.generic):return _safe(x.item())
    if isinstance(x,dict):return {str(k):_safe(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [_safe(v) for v in x]
    if isinstance(x,float) and not np.isfinite(x):return None
    return x

def write(path,x):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(_safe(x),ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def write_csv(path,rows,fields=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fields=fields or list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fields);w.writeheader()
        for row in rows:w.writerow({k:('N/A' if v is None else v) for k,v in row.items()})

def csv_rows(path):
    with Path(path).open(newline='') as f:return list(csv.DictReader(f))

def skew(v):
    v=np.asarray(v);result=np.zeros(v.shape[:-1]+(3,3));x,y,z=np.moveaxis(v,-1,0)
    result[...,0,1]=-z;result[...,0,2]=y;result[...,1,0]=z
    result[...,1,2]=-x;result[...,2,0]=-y;result[...,2,1]=x
    return result

def grasp_matrix(points_world,com_world,rotation_world):
    """Wrenches at each EEF, body axes; resultant about actual COM, body axes."""
    points=np.asarray(points_world);R=np.asarray(rotation_world)
    radii=np.einsum('...ji,...aj->...ai',R,points-np.asarray(com_world)[...,None,:])
    shape=radii.shape[:-2];n=radii.shape[-2]
    G=np.zeros(shape+(6,6*n))
    for i in range(n):
        G[...,0:3,6*i:6*i+3]=np.eye(3);G[...,3:6,6*i+3:6*i+6]=np.eye(3)
        G[...,3:6,6*i:6*i+3]=skew(radii[...,i,:])
    return G

def transport_wrench(wrench,source,target):
    result=np.array(wrench,dtype=float,copy=True)
    result[...,3:]+=np.cross(np.asarray(source)-np.asarray(target),result[...,:3])
    return result

def project_internal(G,contact):
    G=np.asarray(G);P=np.eye(G.shape[-1])-np.linalg.pinv(G)@G
    fi=np.einsum('...ij,...j->...i',P,np.asarray(contact))
    return P,fi

def instant_internal(internal):
    w=np.asarray(internal,dtype=float)
    if w.ndim!=3 or w.shape[-1]!=6 or not len(w):raise ValueError('Need nonempty (N,n,6) internal wrench')
    return np.sqrt(np.mean(np.sum(w[...,:3]**2,axis=-1),axis=1)),np.sqrt(np.mean(np.sum(w[...,3:]**2,axis=-1),axis=1))

def rms(a):
    a=np.asarray(a,dtype=float)
    if not a.size:raise ValueError('Missing data cannot be zero RMS')
    return float(np.sqrt(np.mean(a*a)))

def pose_errors(actual,desired,offset):
    actual=np.asarray(actual);desired=np.asarray(desired)
    Ra=Rotation.from_quat(actual[:,[4,5,6,3]]);Rd=Rotation.from_quat(desired[:,[4,5,6,3]])
    tracking=com_tracking(actual,desired,offset_body=offset)
    return (tracking['error_world_m'],(Rd*Ra.inv()).as_rotvec(),
            tracking['actual_com_world'],tracking['desired_com_world'])

def torque_rate(torque,previous,dt=DT):
    torque=np.asarray(torque,dtype=float)
    if not len(torque):raise ValueError('Missing torque')
    if dt<=0:raise ValueError('Positive dt required')
    return np.diff(np.vstack([np.asarray(previous).reshape(1,-1),torque]),axis=0)/dt

def phase_mask(index,phase):
    lo,hi=PHASES[phase];index=np.asarray(index)
    mask=(index>=lo)&(index<hi)
    return mask,bool(np.array_equal(index[mask],np.arange(lo,hi)))

def derived(z):
    ep,eR,com,dcom=pose_errors(z['payload_pose_actual'],z['payload_pose_desired'],z['payload_COM_offset_body'])
    G=grasp_matrix(z['eval_eef_points_world'],z['eval_payload_COM_world'],z['eval_payload_rotation_world'])
    # Reconstruct body-axis contact independently from the saved world observer output.
    world=transport_wrench(z['eval_contact_world_sample'],z['eval_measurement_eef_points_world'],z['eval_eef_points_world'])
    R=z['eval_payload_rotation_world']
    body=np.concatenate([np.einsum('nji,naj->nai',R,world[...,:3]),
                         np.einsum('nji,naj->nai',R,world[...,3:])],axis=-1)
    P,fi=project_internal(G,body.reshape(-1,12));fi=fi.reshape(-1,2,6)
    force,moment=instant_internal(fi)
    rate=torque_rate(z['applied_joint_torque'],z['previous_actual_torque'][0])
    return dict(ep=ep,eR=eR,actual_com=com,desired_com=dcom,G=G,P=P,contact=body,internal=fi,
        force=force,moment=moment,position_mm=np.linalg.norm(ep,axis=1)*1000,
        orientation_deg=np.rad2deg(np.linalg.norm(eR,axis=1)),rate=rate)

def phase_metrics(z,d,phase,method):
    mask,complete=phase_mask(z['global_index'],phase)
    row=dict(Phase=phase,Method=method)
    if not complete:return dict(row,**dict.fromkeys(METRICS)),mask
    row.update(zip(METRICS,[rms(d['position_mm'][mask]),float(d['position_mm'][mask].max()),
        rms(d['orientation_deg'][mask]),float(d['orientation_deg'][mask].max()),
        rms(d['force'][mask]),rms(d['moment'][mask]),rms(d['rate'][mask])]))
    return row,mask

def frequency(events,sender):
    stamps=np.array([e['time'] for e in events if e['event']=='send' and e['sender']==sender])
    return float(1/np.median(np.diff(stamps))) if len(stamps)>1 else None

def additional(out,z,d,phase,method,mask):
    tau=z['applied_joint_torque'][mask];req=z['requested_joint_torque'][mask];rate=d['rate'][mask]
    fi=d['internal'][mask];per=[]
    if not len(tau):return [],None
    for arm in range(2):
        s=slice(arm*6,arm*6+6)
        row=dict(Phase=phase,Method=method,Arm=arm+1,
            internal_force_norm_RMS_N=rms(np.linalg.norm(fi[:,arm,:3],axis=1)),
            internal_moment_norm_RMS_Nm=rms(np.linalg.norm(fi[:,arm,3:],axis=1)),
            applied_torque_RMS_Nm=rms(tau[:,s]),applied_torque_peak_Nm=float(np.max(abs(tau[:,s]))),
            applied_torque_rate_RMS_Nm_s=rms(rate[:,s]),applied_torque_rate_peak_Nm_s=float(np.max(abs(rate[:,s]))))
        row.update({f'internal_{axis}_RMS':rms(fi[:,arm,j]) for j,axis in enumerate(('Fx_N','Fy_N','Fz_N','Tx_Nm','Ty_Nm','Tz_Nm'))})
        per.append(row)
    status=read(out/f'audit/{method}_run_status.json')
    events=read(out/f'raw/{method}_communication_events.json')
    calls=read(out/f'raw/{method}_control_calls.json')
    lo,hi=PHASES[phase]
    ce=[e for e in events if lo<=e['global_index']<hi]
    cc=[c for c in calls if lo<=c['index']<hi]
    lat=[e['latency_s'] for e in ce if e['event']=='receive']
    meta=read(out/f'config/{method}_plant_metadata.json')
    joint_difference=float(np.max(abs(tau-req)))
    absolute_rate=abs(rate).reshape(-1)
    return per,dict(Phase=phase,Method=method,samples=len(tau),complete_phase=phase_mask(z['global_index'],phase)[1],
        full36_complete=status['status']=='complete' and status['actual_successful_physical_steps']==36000,
        physical_steps=status['actual_successful_physical_steps'],
        requested_torque_RMS_Nm=rms(req),requested_torque_peak_Nm=float(np.max(abs(req))),
        applied_torque_RMS_Nm=rms(tau),applied_torque_peak_Nm=float(np.max(abs(tau))),
        requested_applied_difference_peak_Nm=joint_difference,
        requested_applied_difference_RMS_Nm=rms(req-tau),
        torque_rate_RMS_Nm_s=rms(rate),torque_rate_stacked_norm_RMS_Nm_s=rms(np.linalg.norm(rate,axis=1)),
        torque_rate_peak_component_Nm_s=float(np.max(abs(rate))),torque_rate_peak_norm_Nm_s=float(np.max(np.linalg.norm(rate,axis=1))),
        torque_rate_abs_p50_Nm_s=float(np.percentile(absolute_rate,50)),
        torque_rate_abs_p95_Nm_s=float(np.percentile(absolute_rate,95)),torque_rate_abs_p99_Nm_s=float(np.percentile(absolute_rate,99)),
        requested_above80_steps=int(np.sum(np.max(abs(req),axis=1)>=80)),
        applied_above80_steps=int(np.sum(np.max(abs(tau),axis=1)>=80)),
        actual_request_applied_difference_steps=int(np.sum(np.max(abs(tau-req),axis=1)>1e-8)),
        actuator_clipping_suspected_steps=int(np.sum(np.max(abs(tau-req),axis=1)>1e-8)),
        joint_limit_steps=int(np.sum(z['joint_limit_exceeded'][mask])),
        weld_all_active=bool(np.all(z['weld_active_logged'][mask])),
        solver_warning_count=int(np.max(z['warning_counts'][mask])),
        finite=bool(np.isfinite(np.r_[tau.ravel(),fi.ravel(),z['qpos'][mask].ravel(),z['qvel'][mask].ravel()]).all()),
        applied_generalized_readback_error_Nm=float(np.max(abs(tau-z['actual_generalized_arm_torque'][mask]))),
        control_calls=len(cc),control_Hz=float(len(cc)/((hi-lo)*DT)),
        control_period_median_s=float(np.median(np.diff([c['time'] for c in cc]))) if len(cc)>1 else None,
        message_sends=sum(e['event']=='send' for e in ce),message_receives=sum(e['event']=='receive' for e in ce),
        send_Hz_per_robot=frequency(ce,0),actual_latency_median_s=float(np.median(lat)) if lat else None,
        actual_latency_max_s=float(np.max(lat)) if lat else None,
        Liu_correction_updates=int(np.sum(z['correction_update'][mask])) if 'correction_update' in z else None,
        Liu_correction_Hz=float(np.sum(z['correction_update'][mask])/((hi-lo)*DT)) if 'correction_update' in z else None,
        observer_age_median_s=float(np.median(z['time'][mask,None]-z['eval_observer_timestamp'][mask])),
        joint_tolerance_fraction=float(np.mean((d['position_mm'][mask]<=3)&(d['orientation_deg'][mask]<=2))),
        force_stacked_RMS_N=rms(d['force'][mask])*np.sqrt(2),moment_stacked_RMS_Nm=rms(d['moment'][mask])*np.sqrt(2))

def markdown(rows):
    lines=['|'+'|'.join(FIELDS)+'|','|'+'|'.join(['---']*len(FIELDS))+'|']
    for r in rows:lines.append('|'+'|'.join(str(r[k]) if isinstance(r[k],str) else 'N/A' if r[k] is None else f'{r[k]:.6f}' for k in FIELDS)+'|')
    return '\n'.join(lines)+'\n'

def input_hashes(out):
    return {str(p.relative_to(out)):sha(p) for directory in ('raw','config')
            for p in sorted((out/directory).rglob('*')) if p.is_file()}

def postprocess(out, *, source=None):
    out=Path(out);source=Path(source) if source is not None else out;configure_phases(source);before=input_hashes(source);rows=[];per=[];execution=[];details={}
    # Executed controller snapshots remain immutable. Any subsequent, purely
    # offline reporting correction has its own exact source copy and hashes.
    import shutil
    analysis_root=Path(__file__).resolve().parent
    manifest={}
    for file in ('__init__.py','payload_com_metrics.py','ch5_3_independent_metrics.py','ch5_3_paper_figures.py'):
        analysis_source=analysis_root/file;target=out/'analysis_source_snapshot/analysis'/file
        target.parent.mkdir(parents=True,exist_ok=True)
        if analysis_source.resolve()!=target.resolve():shutil.copy2(analysis_source,target)
        manifest['analysis/'+file]=sha(analysis_source)
    write(out/'audit/ANALYSIS_SOURCE_SHA256.json',manifest)
    for method in METHODS:
        path=source/f'raw/{method}_raw.npz'
        if not path.exists():continue
        z=load(path);d=derived(z)
        for phase in PHASES:
            row,mask=phase_metrics(z,d,phase,method);rows.append(row)
            if all(row[k] is not None for k in METRICS):
                pa,ex=additional(source,z,d,phase,method,mask);per.extend(pa);execution.append(ex)
        # Supplemental body-origin values make the historical definition difference auditable.
        details[method]={}
        for phase,(lo,hi) in PHASES.items():
            mask,complete=phase_mask(z['global_index'],phase)
            if complete:
                details[method][phase]=dict(COM_position_RMS_mm=rms(d['position_mm'][mask]),
                    body_origin_position_RMS_mm=rms(np.linalg.norm(z['payload_pose_desired'][mask,:3]-z['payload_pose_actual'][mask,:3],axis=1))*1000,
                    old_logged_force_stacked_RMS_N=rms(np.linalg.norm(z['F_I_phys'][mask].reshape(-1,2,6)[...,:3].reshape(-1,6),axis=1)))
        good=(d['position_mm']<=3)&(d['orientation_deg']<=2);mask=z['global_index']>=32000
        runs=np.convolve(good[mask].astype(int),np.ones(100,dtype=int),'valid') if mask.sum()>=100 else np.array([])
        found=np.flatnonzero(runs==100)
        details[method]['recovery']=dict(rule='earliest 100 consecutive 1ms samples inside COM3mm/SO3 2deg after32s',
            delay_s=float((z['global_index'][mask][found[0]]-32000)*DT) if len(found) else None,
            observed_s=float(mask.sum()*DT),right_censored=not bool(len(found)),
            position_RMS_mm=rms(d['position_mm'][mask]) if mask.any() else None)
    index={(r['Phase'],r['Method']):r for r in rows}
    rows=[index.get((p,m),dict(Phase=p,Method=m,**dict.fromkeys(METRICS))) for p in PHASES for m in METHODS]
    effects=[]
    for phase in PHASES:
        for method in METHODS[1:]:
            for metric in (METRICS[0],METRICS[2],*METRICS[4:]):
                a=index.get((phase,'Proposed'),{}).get(metric);b=index.get((phase,method),{}).get(metric)
                change=100*(a-b)/b if a is not None and b is not None and b!=0 else None
                effects.append(dict(Phase=phase,Baseline=method,Metric=metric,Proposed=a,Baseline_value=b,
                                    Change_percent=change,status='valid' if change is not None else 'missing or zero denominator'))
    write_csv(out/'tables/comparison_phase_metrics.csv',rows,FIELDS)
    (out/'tables').mkdir(parents=True,exist_ok=True)
    (out/'tables/comparison_phase_metrics.md').write_text(markdown(rows))
    write_csv(out/'tables/comparison_relative_changes.csv',effects)
    write_csv(out/'tables/comparison_per_arm_metrics.csv',per)
    write_csv(out/'tables/comparison_execution_metrics.csv',execution)
    write(out/'audit/DEFINITION_AND_RECOVERY_DIAGNOSTICS.json',details)
    generate_report(out,rows,effects,execution,details,source=source)
    after=input_hashes(source)
    write(out/'audit/POSTPROCESS_INPUT_INTEGRITY.json',dict(passed=before==after,before=before,after=after,physics_steps=0))
    write(out/'audit/FORMAL_INPUT_HASHES.json',before)
    return rows

def generate_report(out,rows,effects,execution,details,*,source=None):
    source=Path(source) if source is not None else out
    cfg=read(source/'config/frozen_experiment_config.json')
    duration=cfg.get('duration_s',36.)
    phase_description='、'.join(f'{phase}=[{lo*DT:g},{hi*DT:g})s' for phase,(lo,hi) in PHASES.items())
    noise_lo,noise_hi=cfg.get('disturbance_window_ticks',[26000,32000])
    lines=['# 第五章5.3 Comparative Studies','',
      '本轮三组为从0秒新运行，历史轨迹不参与计算；正式数值由独立NumPy/SciPy模块从raw重算。',
      f"固定初始化seed={cfg['initialization_seed']}、扰动seed={cfg['white_noise_seed']}，1ms物理步，{duration:g}s，预抓取0–8.5s，{phase_description}。",'',
      'Proposed严格调用当前生产G2–G5 Primary+A4同一attach_a4(group=B0)，Primary100Hz、本地1kHz、原RBF；Secondary Relative/Common关闭。Liu保留Eq9分布式运动修正及独立速度PI，Carriero保留六维分散式导纳、分布式估计及独立速度PI；未调参或借用Proposed补偿。',
      f'2阶10Hz低通目标XYZ标准差各10mm是包络/裁剪前稳态定义，不强制有限{(noise_hi-noise_lo)*DT:g}s样本恰为10mm；共享时序只生成一次。扰动通过安装座参考转换为广义力，实际基座位移是闭环响应。',
      '',markdown(rows),'',
      '位置以COM为参考；姿态log(Rd Ro^T)最短弧；Internal用独立正式Observer、当前实际抓持几何与Moore–Penrose投影。Force/Moment含1/2臂归一化，不能直接与旧堆叠值混排。Applied torque为真实actuator_force；力矩率先连续1ms差分，再截窗。正式Torque-rate RMS分母为N×12关节，堆叠版本另列辅助表。',
      '', '## 所选阶段结果', '']
    for phase in PHASES:
        entries=[r for r in rows if r['Phase']==phase and r[METRICS[0]] is not None]
        if not entries:lines.append(phase+'：无完整合格阶段，不排名。');continue
        winners={metric:min(entries,key=lambda x:x[metric])['Method'] for metric in METRICS if 'Peak' not in metric}
        lines.append(f"{phase}：位置RMS最低为{winners[METRICS[0]]}，姿态RMS最低为{winners[METRICS[2]]}，Force最低为{winners[METRICS[4]]}，Moment最低为{winners[METRICS[5]]}，力矩率最低为{winners[METRICS[6]]}。Force和Moment须分开判断，不能从其中一个指标推出完整12D全部改善。")
        for method in METHODS[1:]:
            changes=[e for e in effects if e['Phase']==phase and e['Baseline']==method]
            lines.append('Proposed相对'+method+'：'+ '；'.join(e['Metric']+f" {e['Change_percent']:+.2f}%" for e in changes if e['Change_percent'] is not None)+'。负值表示该指标更低。')
    lines.extend(['','## 执行、通信与恢复',''])
    for ex in execution:
        lines.append(f"{ex['Phase']}/{ex['Method']}：实际物理步数{ex['physical_steps']}（计划{round(duration/DT)}），阶段{ex['samples']}点，控制{ex['control_Hz']:.0f}Hz，每臂发送{ex['send_Hz_per_robot']:.3f}Hz，接收延迟中位{ex['actual_latency_median_s']:.6f}s；实际力矩RMS/峰{ex['applied_torque_RMS_Nm']:.4f}/{ex['applied_torque_peak_Nm']:.4f}Nm，力矩率峰{ex['torque_rate_peak_component_Nm_s']:.2f}Nm/s；>80Nm步数{ex['applied_above80_steps']}，关节越界{ex['joint_limit_steps']}，weld全有效={ex['weld_all_active']}，warning={ex['solver_warning_count']}。")
    for method,v in details.items():
        if duration<=32:continue
        r=v['recovery'];lines.append(f"{method}：32s后连续100ms满足COM 3mm/2°的首次延迟="+(f"{r['delay_s']:.3f}s" if r['delay_s'] is not None else f"N/A，观察{r['observed_s']:.3f}s仍未恢复（右删失）")+'。')
    lines.extend(['','## Tracking–Internal取舍与方法边界','',
      '图1用所选正式阶段RMS定位三种方法，图2显示原始1kHz瞬时跨臂均方根，不作平滑或裁剪。跟踪精度、Force、Moment和执行成本可能有不同排名；较低内力不自动等价于更准确运动，更快跟踪也可能伴随更高力矩变化率。以上百分比和辅助执行表共同界定优势与代价。',
      'Proposed在Primary协调之外用本地全频残差导纳和EEF反馈；Liu低频关节修正保持、Carriero分散式导纳与邻臂wrench估计具有不同信息流。三组统一物理工况与评价，不声称完全相同通信预算或继承原论文理想输入定理。',
      '', '## 定义差异与局限','',
      '旧表位置为body-origin，本轮用真实/期望COM；旧Force/Moment为堆叠RMS，本轮加入臂归一化。旧比较中基线绘图评价fresh包与Proposed完成包相位不同，本轮统一同一完成包协议并将wrench搬运到当前EEF点；两套记录都保存，DEFINITION_AND_RECOVERY_DIAGNOSTICS.json解释差异。控制轨迹没有因评价定义而改变。',
      '本实验是单种子、单次仿真，不是实物验证或统计显著性证明。36秒数值完成不等于实物硬实时资格；MONITOR_ONLY不等于证明安全保护。weld有效性不认证真实摩擦抓持裕度。Observer仍包含仿真局部加速度/抓持旋转代理及公共初始anchor条件。',
      '完整资格、投影残差、初态/扰动逐元素核验、实测通信频率、测试和输入哈希以audit/independent_metric_verification.json、safety_and_validity.json及TEST_RESULTS.json为准。'])
    (out/'REPORT_zh.md').write_text('\n'.join(lines)+'\n')

def verify(out):
    out=Path(out);configure_phases(out);before=input_hashes(out);checks={};per_method={};data={};statuses={};truth_checks={};base_responses={};noise=load(out/'raw/frozen_disturbance.npz')
    original=read(out/'config/run_manifest.json')['workspace_root']
    protected=read(out/'audit/PROTECTED_INPUTS_BEFORE.json')
    all_changes=[name for name,h in protected.items() if not (Path(original)/name).exists() or sha(Path(original)/name)!=h]
    # New analysis tools are not production control code. Preserve and disclose
    # their revisions without confusing them with controller/model changes.
    analysis_changes=[name for name in all_changes if name.startswith('analysis/')]
    changed=[name for name in all_changes if name not in analysis_changes]
    checks['production_and_protected_inputs_unchanged']=not changed
    expected_source=read(out/'SOURCE_SNAPSHOT_SHA256.json')
    source_changed=[name for name,h in expected_source.items() if not (out/'source_snapshot'/name).exists() or sha(out/'source_snapshot'/name)!=h]
    checks['execution_snapshot_unchanged']=not source_changed
    checks['structural_preflight']=read(out/'audit/STRUCTURAL_PREFLIGHT.json')['passed']
    checks['postprocess_input_hashes_unchanged']=read(out/'audit/POSTPROCESS_INPUT_INTEGRITY.json')['passed']
    checks['formal_input_hashes_match']=before==read(out/'audit/FORMAL_INPUT_HASHES.json')
    table=csv_rows(out/'tables/comparison_phase_metrics.csv');computed=[];per=[];ex=[]
    for method in METHODS:
        path=out/f'raw/{method}_raw.npz';flags={}
        if not path.exists():
            per_method[method]=dict(passed=False,reason='raw unavailable');continue
        z=load(path);d=derived(z);data[method]=z
        status=read(out/f'audit/{method}_run_status.json');statuses[method]=status
        events=read(out/f'raw/{method}_communication_events.json')
        received=[e for e in events if e['event']=='receive']
        expected_latency=0. if method=='Proposed' else .001
        flags['all_actual_receive_latencies']=bool(received) and all(abs(e['time']-e['send_stamp']-expected_latency)<1e-8 for e in received)
        flags['no_future_received_packet']=all(e['send_stamp']<=e['time']+1e-10 for e in received)
        ledger=load(out/f'raw/{method}_step_ledger.npz')
        flags['full36000_physical_steps']=status['status']=='complete' and len(ledger['index'])==36000 and np.array_equal(ledger['index'],np.arange(36000))
        flags['27500_closed_loop_samples']=np.array_equal(z['global_index'],np.arange(8500,36000))
        flags['physical_time_1ms']=bool(np.allclose(ledger['post_time']-ledger['time'],DT,atol=1e-10,rtol=0))
        flags['timestamp_index_aligned']=bool(np.allclose(z['time'],z['global_index']*DT,atol=1e-8,rtol=0))
        flags['finite_raw']=all(np.isfinite(z[k]).all() for k in ('qpos','qvel','payload_pose_actual','payload_pose_desired','applied_joint_torque','requested_joint_torque','eval_contact_body','physical_internal'))
        flags['weld_active']=bool(np.all(z['weld_active_logged']))
        flags['no_solver_warning']=bool(np.all(z['warning_counts']==0))
        flags['same_shared_disturbance']=bool(np.array_equal(z['base_disturbance'],noise['mount_reference'][z['global_index'].astype(int)]))
        ids=np.asarray(read(out/f'config/{method}_plant_metadata.json')['arm_actuators'])
        actual_from_ledger=ledger['actual'][z['global_index'].astype(int)][:,ids]
        flags['actual_actuator_force_readback']=bool(np.array_equal(actual_from_ledger,z['applied_joint_torque']))
        previous_from_ledger=ledger['actual'][z['global_index'].astype(int)-1][:,ids]
        flags['continuous_torque_predecessor']=bool(np.array_equal(previous_from_ledger,z['previous_actual_torque']))
        flags['physical_mount_force_applied']=bool(np.allclose(z['qfrc_applied_logged'][:,np.asarray(read(out/f'config/{method}_plant_metadata.json')['mount_dofs'])],
            z['shared_disturbance']*np.asarray(read(out/f'config/{method}_plant_metadata.json')['mount_stiffness']),atol=1e-10,rtol=0))
        disturbance_mask=(z['global_index']>=26000)&(z['global_index']<32000)
        base_responses[method]=dict(samples=int(disturbance_mask.sum()),
            reference_STD_m_rad=np.std(z['shared_disturbance'][disturbance_mask],axis=0),
            actual_mount_position_STD_m_rad=np.std(z['base_mount_position'][disturbance_mask],axis=0),
            actual_mount_velocity_STD_m_s_rad_s=np.std(z['base_mount_velocity'][disturbance_mask],axis=0),
            actual_generalized_input_matches_reference=flags['physical_mount_force_applied'],
            note='Shared reference/generalized input is identical; actual base motion is method-dependent plant response. Complete mechanical base states are in qpos/qvel.')
        G,P=d['G'],d['P'];fi=d['internal'].reshape(-1,12)
        residuals=dict(G_FI=float(np.max(abs(np.einsum('nij,nj->ni',G,fi)))),
            projector_idempotence=float(np.max(abs(P@P-P))),projector_symmetry=float(np.max(abs(P-P.swapaxes(1,2)))),
            grasp_reconstruction=float(np.max(abs(G-z['grasp_matrix']))),
            observer_contact_reconstruction=float(np.max(abs(d['contact']-z['contact_wrench_physical']))),
            FI_reconstruction=float(np.max(abs(d['internal']-z['physical_internal']))),
            COM_reconstruction=float(np.max(abs(d['actual_com']-z['eval_payload_COM_world']))))
        flags['projection_properties']=residuals['projector_idempotence']<1e-10 and residuals['projector_symmetry']<1e-10
        flags['G_FI_closure']=residuals['G_FI']<1e-8
        flags['wrench_frames_and_reference_points']=residuals['observer_contact_reconstruction']<1e-9 and residuals['grasp_reconstruction']<1e-10
        flags['independent_FI_reconstruction']=residuals['FI_reconstruction']<1e-8
        flags['COM_pose_consistency']=residuals['COM_reconstruction']<1e-9
        flags['grasp_rank6']=bool(np.all(np.linalg.matrix_rank(G)==6))
        flags['projector_rank6']=bool(np.all(np.linalg.matrix_rank(P,tol=1e-10)==6))
        residuals['grasp_condition_peak']=float(np.max(np.linalg.cond(G)))
        ages=z['time'][:,None]-z['eval_observer_timestamp']
        flags['causal_observer_age']=bool(np.all(ages>=-1e-9) and np.all(ages<=.001+1e-9))
        # Diagnostic only: previous solved weld and completed packet share a
        # sample time. Never substitute this truth into the formal estimator.
        truth=transport_wrench(z['ground_truth_weld_world_COM'][:-1],
            z['ground_truth_weld_COM_world'][:-1,None,:],z['eval_measurement_eef_points_world'][1:])
        difference=z['eval_contact_world_sample'][1:]-truth
        truth_checks[method]=dict(samples=len(difference),reference='world axes, each measurement EEF point, previous completed interval',
            force_error_RMS_per_arm_N=rms(np.linalg.norm(difference[:,:,:3],axis=2)),
            force_error_peak_arm_norm_N=float(np.max(np.linalg.norm(difference[:,:,:3],axis=2))),
            moment_error_RMS_per_arm_Nm=rms(np.linalg.norm(difference[:,:,3:],axis=2)),
            moment_error_peak_arm_norm_Nm=float(np.max(np.linalg.norm(difference[:,:,3:],axis=2))),
            role='offline diagnostic only, never controller input or formal evaluation replacement')
        for phase in PHASES:
            row,mask=phase_metrics(z,d,phase,method);computed.append(row)
            flags[phase+'_exact_window']=phase_mask(z['global_index'],phase)[1]
            if row[METRICS[0]] is not None:
                pa,ee=additional(out,z,d,phase,method,mask);per.extend(pa);ex.append(ee)
                flags[phase+'_instant_RMS_consistent']=abs(rms(d['force'][mask])-np.sqrt(np.mean(np.sum(d['internal'][mask,:,:3]**2,axis=2))))<1e-10
                flags[phase+'_local_1000Hz']=ee['control_Hz']==1000
                flags[phase+'_network100Hz']=abs(ee['send_Hz_per_robot']-100)<1e-6
                flags[phase+'_complete_message_counts']=ee['message_sends']==(PHASES[phase][1]-PHASES[phase][0])//10*2 and ee['message_receives']==ee['message_sends']
                flags[phase+'_latency']=abs(ee['actual_latency_median_s']-(0 if method=='Proposed' else .001))<1e-8
                if method=='Liu':flags[phase+'_correction25Hz']=ee['Liu_correction_Hz']==25
        per_method[method]=dict(passed=all(flags.values()),flags=flags,residuals=residuals,
            physical_steps=len(ledger['index']),raw_sha256=sha(path),observer_age_range_s=[float(ages.min()),float(ages.max())])
    checks['all_method_checks']=len(per_method)==3 and all(v['passed'] for v in per_method.values())
    reference=None;initial_checks={};disturbance={}
    for method,z in data.items():
        pre=load(out/f'raw/{method}_pregrasp.npz');init=load(out/f'raw/{method}_initial_state.npz')
        if reference is None:reference=(pre,init)
        initial_checks[method]=dict(pregrasp_qpos_equal=np.array_equal(pre['qpos'],reference[0]['qpos']),
            pregrasp_qvel_equal=np.array_equal(pre['qvel'],reference[0]['qvel']),pregrasp_samples=len(pre['time']),
            takeover_all_fields_equal=all(np.array_equal(v,reference[1][k]) for k,v in init.items()))
        disturbance[method]=dict(shared_equal=per_method[method]['flags']['same_shared_disturbance'])
    checks['identical_from_zero_pregrasp_and_takeover']=len(initial_checks)==3 and all(v['pregrasp_qpos_equal'] and v['pregrasp_qvel_equal'] and v['pregrasp_samples']==8500 and v['takeover_all_fields_equal'] for v in initial_checks.values())
    schedules={}
    for method,internal in zip(METHODS,('B0','LIU','CARRIERO')):
        path=out/f'full/{internal}_full36/task_schedule.npz'
        if path.exists():schedules[method]=load(path)
    first=next(iter(schedules.values()),{})
    checks['identical_full_task_reference_and_schedule']=len(schedules)==3 and all(
        np.array_equal(z[k],first[k],equal_nan=True) for z in schedules.values()
        for k in ('time','phase_id','desired_pose','desired_twist','desired_acceleration','mount_reference'))
    def compare_csv(path,actual,keys):
        stored=csv_rows(path);lookup={tuple(str(r[k]) for k in keys):r for r in actual};peak=0.;ok=len(stored)==len(actual)
        for r in stored:
            calc=lookup.get(tuple(r[k] for k in keys))
            if calc is None:ok=False;continue
            for k,v in calc.items():
                if isinstance(v,(int,float)) and not isinstance(v,bool):
                    try:error=abs(float(r[k])-v);peak=max(peak,error);ok &= np.isclose(float(r[k]),v,rtol=1e-11,atol=1e-10)
                    except (ValueError,KeyError):ok=False
                elif isinstance(v,bool):ok &= r[k]==str(v)
                elif v is None:ok &= r[k]=='N/A'
                else:ok &= str(v)==r[k]
        return dict(passed=bool(ok),max_abs_error=peak,rows=len(stored))
    csv_checks=dict(phase=compare_csv(out/'tables/comparison_phase_metrics.csv',computed,['Phase','Method']),
        per_arm=compare_csv(out/'tables/comparison_per_arm_metrics.csv',per,['Phase','Method','Arm']),
        execution=compare_csv(out/'tables/comparison_execution_metrics.csv',ex,['Phase','Method']))
    independent_lookup={(r['Phase'],r['Method']):r for r in computed};effects=[]
    for phase in PHASES:
        for method in METHODS[1:]:
            for metric in (METRICS[0],METRICS[2],*METRICS[4:]):
                a=independent_lookup.get((phase,'Proposed'),{}).get(metric);b=independent_lookup.get((phase,method),{}).get(metric)
                c=100*(a-b)/b if a is not None and b is not None and b!=0 else None
                effects.append(dict(Phase=phase,Baseline=method,Metric=metric,Proposed=a,Baseline_value=b,Change_percent=c,status='valid' if c is not None else 'missing or zero denominator'))
    csv_checks['relative_changes']=compare_csv(out/'tables/comparison_relative_changes.csv',effects,['Phase','Baseline','Metric'])
    checks['all_CSV_independently_recomputed']=all(x['passed'] for x in csv_checks.values())
    checks['exactly_six_formal_rows']=len(table)==6 and [(r['Phase'],r['Method']) for r in table]==[(p,m) for p in PHASES for m in METHODS]
    scatter_path=out/'figures/figure_data.json'
    if scatter_path.exists():
        fd=read(scatter_path);lookup={(r['Phase'],r['Method']):r for r in table}
        checks['figure1_coordinates_equal_CSV']=all(
             float(lookup[('Disturbance',m)][METRICS[0]])==v[0] and float(lookup[('Disturbance',m)][METRICS[4 if axis=='force' else 5]])==v[1]
             for axis in ('force','moment') for m,v in fd['tradeoff'][axis].items())
        checks['raw_1kHz_figure2']=fd['response_samples']==6000 and fd['smoothing']==False and fd['response_samples_per_method']==dict.fromkeys(METHODS,6000)
    else:checks['figure1_coordinates_equal_CSV']=False;checks['raw_1kHz_figure2']=False
    tests=out/'audit/TEST_RESULTS.json'
    if tests.exists():checks['unit_and_delivery_tests']=read(tests)['passed']
    after=input_hashes(out);checks['verification_preserves_input_SHA256']=before==after
    result=dict(passed=all(checks.values()),checks=checks,methods=per_method,initial_state_checks=initial_checks,
        CSV_checks=csv_checks,protected_changed=changed,offline_analysis_changes_since_execution_freeze=analysis_changes,
        analysis_source_manifest='audit/ANALYSIS_SOURCE_SHA256.json',execution_snapshot_changed=source_changed,
        physics_steps_during_verification=0,input_hashes=before)
    write(out/'audit/independent_metric_verification.json',result)
    write(out/'audit/OBSERVER_GROUND_TRUTH_CROSSCHECK.json',truth_checks)
    write(out/'audit/ACTUAL_BASE_RESPONSE_AUDIT.json',base_responses)
    write(out/'audit/disturbance_consistency.json',dict(passed=len(disturbance)==3 and all(v['shared_equal'] for v in disturbance.values()),
        methods=disturbance,sha256=sha(out/'raw/frozen_disturbance.npz')))
    write(out/'audit/safety_and_validity.json',dict(passed=checks['all_method_checks'],methods=statuses,
        statement='Numerical completion and threshold monitoring are not a proof of hardware safety.'))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--verify',action='store_true')
    a=p.parse_args();result=verify(a.out) if a.verify else postprocess(a.out)
    print(json.dumps(_safe(result if a.verify else dict(rows=len(result))),ensure_ascii=False))
