"""Regenerate all manuscript numbers and plots directly from the new full-rate RAW."""
import numpy as np
from scipy.signal import welch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .configuration import *
from .evaluate import load,recompute_internal,metrics,position_tracking,write_csv,write_main,printable,COLUMNS
from analysis.payload_com_metrics import POSITION_DEFINITION
from .disturbance import audit

COLORS=['#1764a2','#da771b','#339769','#9b54a2']

def postprocess(out, *, source=None, draw=True, reports=True):
    source=Path(source) if source is not None else out
    scenario=read(source/'CONFIG_FROZEN.json')['scenario']
    windows=scenario_windows(scenario)
    from . import evaluate as evaluate_module
    evaluate_module.WINDOWS=windows
    for folder in ('validation','tables','figures','figures_data'):(out/folder).mkdir(parents=True,exist_ok=True)
    write(out/'POSITION_EVALUATION.json',POSITION_DEFINITION)
    environment=read(source/'ENVIRONMENT.json')
    environment.setdefault('shell_conda_default_env',environment['environment'])
    environment['environment']=Path(environment['executable']).parents[1].name
    write(out/'ENVIRONMENT.json',environment)
    allrows={k:[] for k in ('main','perarm','actuation','validity')}; diagnostics={}; statuses={}; audits=[]; curves={}
    for case,(label,_,n) in CASES.items():
        status_path=source/'logs'/f'{case}_STATUS.json'
        statuses[case]=read(status_path) if status_path.exists() else dict(completed=False,physical_steps=0,samples=0,failure='status missing')
        path=raw_path(source,case)
        if not path.exists():
            for phase in windows: allrows['main'].append(dict(case=case,configuration=CASES[case][1],phase=phase,complete_window=False,**{k:None for k in ('position_rms_mm','position_peak_mm','orientation_rms_deg','internal_force_rms_N','internal_moment_rms_Nm','torque_rate_rms_Nm_s')}))
            continue
        raw=load(path)
        if source==out:annotate_schema(out,case,raw)
        internal,diag=recompute_internal(raw); diagnostics[case]=diag
        values=metrics(raw,case,internal)
        for k in allrows: allrows[k].extend(values[k])
        for row in values['validity']:
            row.update(completed_physical_steps=statuses[case]['physical_steps'],planned_physical_steps=scenario_plan(scenario)['stop_tick']-START,
                full_task_completed=statuses[case]['completed'],stop_reason=str(statuses[case].get('failure')))
        noise_lo,noise_hi=scenario_plan(scenario)['disturbance_window_ticks']
        mask=(raw['task_tick']>=noise_lo)&(raw['task_tick']<noise_hi)
        tracking=position_tracking(raw)
        curves[case]=dict(time=raw['time'][mask],position_mm=tracking['error_norm_mm'][mask],
            force=np.sqrt(np.mean(np.sum(internal[mask,:,:3]**2,axis=2),axis=1)),moment=np.sqrt(np.mean(np.sum(internal[mask,:,3:]**2,axis=2),axis=1)))
        np.savez_compressed(out/'figures_data'/f'{case}_COM_TRACKING.npz',
            **curves[case],position_error_COM_world_m=tracking['error_world_m'][mask],
            actual_COM_world_m=tracking['actual_com_world'][mask],
            desired_COM_world_m=tracking['desired_com_world'][mask],COM_offset_body_m=tracking['offset_body_m'])
        write(out/'validation'/f'{case}_COM_TRACKING.json',dict(
            offset_body_m=tracking['offset_body_m'],reconstruction_max_m=tracking['reconstruction_max_m']))
        noise=load(source/'disturbances'/f'{case}_DISTURBANCE.npz'); noise_rows=audit(noise)
        spectra={}
        if mask.any():
            actual_input=raw['disturbance_applied_reference'][mask]; actual_response=raw['base_mount_qpos'][mask]
            nperseg=min(2000,int(mask.sum()))
            freq,input_psd=welch(actual_input,fs=1000,nperseg=nperseg,noverlap=nperseg//2,axis=0)
            _,response_psd=welch(actual_response,fs=1000,nperseg=nperseg,noverlap=nperseg//2,axis=0)
            np.savez_compressed(out/'validation'/f'{case}_DISTURBANCE_SPECTRA.npz',frequency_Hz=freq,applied_reference_psd=input_psd,base_response_psd=response_psd)
            write(out/'validation'/f'{case}_DISTURBANCE_CORRELATIONS.json',dict(filtered=np.array([np.corrcoef(noise['filtered'][:,:,a].T) for a in range(3)]),applied=np.array([np.corrcoef(actual_input[:,:,a].T) for a in range(3)]),base_response=np.array([np.corrcoef(actual_response[:,:,a].T) for a in range(3)]),axis_order=['x','y','z']))
        for row in noise_rows:
            i=row['robot']-1;a=list(noise['axis_names']).index(row['axis']); row.update(case=case,configuration=CASES[case][1])
            if mask.any():
                row.update(actual_raw_reference_std=float(np.std(raw['disturbance_applied_reference'][mask,i,a])),
                    actual_raw_reference_rms=float(np.sqrt(np.mean(raw['disturbance_applied_reference'][mask,i,a]**2))),
                    actual_base_response_std=float(np.std(raw['base_mount_qpos'][mask,i,a])),
                    actual_base_response_rms=float(np.sqrt(np.mean(raw['base_mount_qpos'][mask,i,a]**2))),
                    actual_base_response_peak=float(np.max(abs(raw['base_mount_qpos'][mask,i,a]))),
                    actual_applied_PSD_peak_Hz=float(freq[np.argmax(input_psd[:,i,a])]),
                    actual_base_PSD_peak_Hz=float(freq[np.argmax(response_psd[:,i,a])]))
            audits.append(row)
        del raw
    write(out/'validation/RECOMPUTED_METRICS.json',allrows)
    write(out/'validation/PHYSICAL_INTERNAL_AUDIT.json',diagnostics)
    write_main(out,allrows['main'])
    for filename,key in [('TABLE_5_4_PER_ARM_INTERNAL.csv','perarm'),('TABLE_5_4_ACTUATION_COST.csv','actuation'),('TABLE_5_4_TRACKING_PEAK_AND_VALIDITY.csv','validity')]:
        write_csv(out/'tables'/filename,allrows[key])
    write_csv(out/'tables/TABLE_5_4_DISTURBANCE_AUDIT.csv',audits)
    if draw:
        active_lo,active_hi=scenario_plan(scenario)['disturbance_window_ticks']
        fig,axes=plt.subplots(3,1,figsize=(9,8),sharex=True)
        for (case,curve),color in zip(curves.items(),COLORS):
            for ax,key in zip(axes,('position_mm','force','moment')): ax.plot(curve['time'],curve[key],color=color,lw=.8,label=CASES[case][1])
        for ax,title,ylabel in zip(axes,['(a) Payload Position Error Norm','(b) Instantaneous Internal Force RMS Across Robots','(c) Instantaneous Internal Moment RMS Across Robots'],['mm','N','N·m']):
            ax.set_title(title,loc='left',fontsize=10);ax.set_ylabel(ylabel);ax.grid(alpha=.2)
        axes[0].axhline(3.,color='gray',ls='--',lw=.7);axes[0].legend(ncol=4,fontsize=8)
        axes[-1].set(xlim=(active_lo*DT,active_hi*DT),xlabel='Task time (s)');fig.tight_layout()
        for ext in ('png','pdf'): fig.savefig(out/'figures'/f'FIG_5_4_DISTURBANCE_RESPONSE_CANDIDATE.{ext}',dpi=300)
        plt.close(fig)
        fig,axes=plt.subplots(2,1,figsize=(9,6))
        noise=load(source/'disturbances/G4_DISTURBANCE.npz')
        for i,color in enumerate(COLORS):
            axes[0].plot(noise['time'],noise['injected'][:,i,0]*1000,lw=.7,color=color,label=f'Robot {i+1}, x')
            axes[1].semilogy(noise['frequency_Hz'],noise['filtered_psd'][:,i,0],color=color,lw=.9)
        axes[0].set(xlabel='Task time (s)',ylabel='Applied x reference (mm)',xlim=(active_lo*DT,active_hi*DT));axes[0].legend(ncol=4,fontsize=8)
        axes[1].axvline(10,color='gray',ls='--');axes[1].set(xlabel='Frequency (Hz)',ylabel='Filtered PSD (m²/Hz)',xlim=(0,60))
        for ax in axes: ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(out/'figures/FIG_5_4_DISTURBANCE_AUDIT.png',dpi=220);plt.close(fig)
    if reports:write_reports(out,allrows,statuses,audits,diagnostics,windows,scenario)
    print('Postprocessed new RAW:',len(allrows['main']),'paper rows',flush=True)

def write_reports(out,rows,statuses,audits,diagnostics,windows,scenario):
    table=(out/'tables/TABLE_5_4_GENERALIZATION.md').read_text()
    planned=scenario_plan(scenario)['stop_tick']-START
    noise_lo,noise_hi=scenario_plan(scenario)['disturbance_window_ticks']
    noise_samples=noise_hi-noise_lo
    state='\n'.join(f"- {c} / {CASES[c][0]}：{s['physical_steps']}/{planned} 物理步，完成={s['completed']}，失败={s.get('failure')}。" for c,s in statuses.items())
    translation=[r for r in audits if r['axis'] in ('x','y','z')]
    applied=[r['applied_stage_std']*1000 for r in translation]
    imbalance=[]
    for case in CASES:
        for phase in windows:
            arms=[r for r in rows['perarm'] if r['case']==case and r['phase']==phase]
            if arms:
                fr=[r['force_rms_N'] for r in arms]; mr=[r['moment_rms_Nm'] for r in arms]
                imbalance.append(f"- {CASES[case][1]} / {phase}：每臂Force RMS {min(fr):.6f}–{max(fr):.6f} N（最大/最小 {max(fr)/min(fr):.3f}）；Moment RMS {min(mr):.6f}–{max(mr):.6f} N·m（最大/最小 {max(mr)/min(mr):.3f}）。")
    validity='\n'.join(f"- {r['configuration']} / {r['phase']}：位置>3 mm {r['position_exceed_3mm_s']:.3f} s，姿态>2° {r['orientation_exceed_2deg_s']:.3f} s，姿态峰值 {r['orientation_peak_deg']:.6f}°；solver warnings={r['solver_warning_count']}，finite={r['finite']}，weld active={r['weld_all_active']}，饱和采样={r['saturation_rows']}。" for r in rows['validity'])
    act='\n'.join(f"- {r['configuration']} / {r['phase']}：每关节归一化力矩RMS {r['applied_torque_rms_Nm']:.6f} N·m，力矩率RMS {r['applied_torque_rate_rms_Nm_s']:.6f} N·m/s，最大实际力矩 {r['max_applied_torque_Nm']:.6f} N·m。" for r in rows['actuation'] if r['scope']=='all')
    compare=[]
    for phase in windows:
        a=next((r for r in rows['main'] if r['case']=='G2' and r['phase']==phase),None)
        b=next((r for r in rows['main'] if r['case']=='G3' and r['phase']==phase),None)
        if a and b and a.get('position_rms_mm') is not None and b.get('position_rms_mm') is not None:
            compare.append(f"{phase}中，载荷轴对称120°/非对称三臂位置RMS为 {a['position_rms_mm']:.6f}/{b['position_rms_mm']:.6f} mm，Internal Force RMS为 {a['internal_force_rms_N']:.6f}/{b['internal_force_rms_N']:.6f} N，Internal Moment RMS为 {a['internal_moment_rms_Nm']:.6f}/{b['internal_moment_rms_Nm']:.6f} N·m。")
    trends=[]
    for phase in windows:
        ordered=[next((r for r in rows['main'] if r['case']==case and r['phase']==phase),None) for case in ('G1','G2','G4')]
        if all(r and r.get('position_rms_mm') is not None for r in ordered):
            series=lambda key:' → '.join(f'{r[key]:.6f}' for r in ordered)
            trends.append(f"- {phase}，沿n=2→严格对称n=3→对称n=4：每臂Internal Force RMS {series('internal_force_rms_N')} N，Moment RMS {series('internal_moment_rms_Nm')} N·m；每关节Torque RMS {series('torque_rms_Nm')} N·m，Torque-rate RMS {series('torque_rate_rms_Nm_s')} N·m/s。")
    trends.append('不同构型的每臂Internal与执行指标按实测值报告；Circle复合扰动阶段的臂间Moment可能不均衡，具体比例见上列实测值。')
    text=f'''# 第五章5.4 统一10 Hz / 10 mm泛化实验

实验：`{EXPERIMENT}`。所有论文指标来自本目录新MuJoCo闭环RAW；历史数据只用于合法初态、冻结参数和模型，不作为新表数据。

## 完成状态

{state}

## 正式论文表

{table}

## 扰动定义及实测

因果二阶Butterworth，fs=1000 Hz、截止10 Hz（幅频响应在10 Hz为−3.0103 dB，并非10 Hz正弦，也非理想砖墙频谱）。随机输入IID正态；各机器人独立SeedSequence流，各轴独立IID列；同编号机器人在四构型的时序逐位相同。先使用2000点独立warmup和冲激响应能量标定，再对{noise_samples}点平稳滤波段XYZ逐轴离线校准到10 mm总体标准差。校准只读取外部扰动，不使用任何控制性能。旋转轴保留0.004/0.004/0.005 rad理论稳态目标。之后±3σ裁剪，再乘0.5 s首尾五次包络。

平移滤波后总体标准差实测范围为 {min(r['filtered_steady_std']*1000 for r in translation):.6f}–{max(r['filtered_steady_std']*1000 for r in translation):.6f} mm；渐入、渐出与裁剪后阶段标准差范围为 {min(applied):.6f}–{max(applied):.6f} mm。不能将10 mm目标写成实际基座响应标准差。逐机器人、逐轴的原白噪声、滤波前后STD、阶段STD/RMS、平台STD、峰值、裁剪比例、PSD与实际基座响应见 `TABLE_5_4_DISTURBANCE_AUDIT.csv` 和 `disturbances/*.npz`。

物理接口严格沿用Runtime.apply：`qfrc_applied[mount_dofs] = mount_stiffness * reference`。这是移动基座原有弹簧平衡位置参考。RAW分别记录参考、实际广义力、mount状态及基座世界位姿。基座输入只在所选场景的扰动窗口填入；新场景与Circle同时发生，无旧正弦或burst叠加。Primary 3 Hz reaching滤波器保持原值。

现有5.3比较归档带development标记，不能声称本轮与正式5.3逐项一致。本轮沿用其滤波器、随机矩阵采样、旋转参数、包络、裁剪及物理接口，新增n臂扩展和XYZ有限序列离线幅值校准，约定已在首次正式积分前冻结。

## Internal与执行

Observer来自正式NArmWrenchEstimator的F/T、远端惯性补偿与局部抓持旋转代理；未用weld反力替代。接触wrench在世界轴、各自EEF参考点表达；G下左块为skew(EEF−载荷COM)，将EEF力矩正确搬运到COM。使用原Euclidean投影，不加权。独立后处理逐样本重构G并计算I−Gᵀ(GGᵀ)⁻¹G；检查满行秩、零空间、幂等性及SVD伪逆一致性。主表Force/Moment均按机器人数量n归一化；位置RMS、Peak、曲线及3 mm阈值统一使用载荷COM，向量误差为实际COM减期望COM。实际和期望位姿分别旋转同一个固定body→COM偏移。本次位置修正保留原接触wrench、抓持矩阵与Observer测量时序；姿态仍用SO(3)相对旋转角。

Applied Torque来自MuJoCo `actuator_force`，同时保存ctrl与关节qfrc_actuator读回。力矩率从完整实际序列差分，在窗口首点使用窗口前一实际样本。每关节均方聚合与当前5.3计算定义相同；5.3旧stacked Internal定义不直接用于本轮按n归一化的Force/Moment。

{act}

## 各臂均衡及构型差异

{chr(10).join(imbalance)}

{' '.join(compare)}

{chr(10).join(trends)}

随n变化的具体每臂RMS与执行成本见上表及辅助CSV。机器人数量、抓持几何和各构型合法初态同时变化；本实验不能据此单独推断增加机器人数量的因果效果。对称性也不保证各臂动力学、任务方向与随机扰动完全一致，均衡性须按实测值说明。

## 参考阈值和物理有效性

{validity}

3 mm/2°为报告参考阈值，与原80 Nm真实请求力矩硬保护区分；所有原保护保留。关节范围、weld、solver、finite、未声明载荷接触和近饱和检查均执行。参考导纳经验界保持monitor-only，超限数单独报告，未裁剪状态。

## 时间对齐与场景图

每组连续从原合法8.5 s任务初态运行到所选场景终点。MuJoCo native初始时钟与任务时钟单独保存。论文窗口按场景配置的整数任务tick统计，新场景为[17000,25000)，完整窗口为8000样本；旧场景另有[26000,32000)窗口。RAW位姿与G均为该tick积分前状态；正式Observer在积分后取得、时间戳仍指向同一积分前状态。控制器反馈保留原1 ms因果延迟，未改控制。

四张图片从本轮RAW任务t=20.0 s的qpos/qvel恢复到对应原归档模型独立MjData后渲染；不推进物理。统一45°方位、−50°俯仰、3.70 m距离，1600×1200面板；中性加大可视地面、关闭阴影仅用于渲染克隆。组合PNG为3600×2850，PDF文字为矢量、场景面板为位图。每张图的RAW/模型/state/image SHA256与相机参数在 `figures/RENDER_MANIFEST.json`。

## 论文限制

仅一个固定随机种子、每构型一次运行，无跨种子置信区间；10 mm指滤波后包络前平移STD，实际输入和基座响应见审计；10 Hz低通仍含高于10 Hz的能量。各构型的抓取点和夹爪闭链初态由合法历史状态重建，未进行物理预抓持积分。Observer沿用仿真加速度与局部相对旋转传感器代理，不能据此宣称无额外传感器的实物验证。Internal沿用含N/Nm的原Euclidean投影，几何长度单位固定为m。G2/G4的对称角以载荷圆柱几何轴为中心；载荷COM因附加质量偏移，不能用COM角度判断抓取对称性。动态响应图为候选，可展示非平稳响应，尚不构成随机鲁棒性结论。

自动验证实际结果保存在 `VALIDATION_RESULTS.json`；不能仅凭本报告存在推断全部检查通过。
'''
    (out/'REPORT_zh.md').write_text(text)
    (out/'PAPER_RESULTS_SUMMARY.md').write_text('# Paper results\n\n'+state+'\n\n'+table+'\n\n'+validity+'\n\n'+' '.join(compare)+'\n\n'+chr(10).join(trends)+'\n\n限制：单种子单次；包络前STD=10mm，实际阶段STD不同；n、几何和初态同时变化；保留仿真Observer代理。\n')
    (out/'DISTURBANCE_AUDIT.md').write_text('# 扰动审计\n\n'+text.split('## 扰动定义及实测\n\n')[1].split('## Internal与执行')[0]+'\n\n相关矩阵、PSD和完整外部序列保存于disturbances NPZ，数值明细见tables/TABLE_5_4_DISTURBANCE_AUDIT.csv。\n')
    command='python -B demo/demo_ch5_4_generalization.py'
    (out/'REPRODUCE.md').write_text(f'''# Reproduce

```bash
cd {ROOT}
conda activate mujoco_warp_rl
{command} --run-all --output results/ch5_4_a4_generalization_10hz10mm_v1_replay
{command} --postprocess-only
{command} --render-only
{command} --validate-only
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OPENBLAS_NUM_THREADS=1 python -B -m pytest developsuit/ch5_4_generalization/test_generalization.py -q -p no:cacheprovider
```

`--run-all`运行四构型、重算表格、渲染和独立核验。`--case G1`（也可原构型名）只重跑一组；其它组必须已有RAW才能通过完整交付验证。正式数据用新`--output`隔离保存；默认入口重复运行会明确重跑本轮命名空间，历史G2-G5不覆盖。`--prepare-only`冻结输入且不积分。

`--postprocess-only`在禁止mj_step的上下文中读取本轮RAW；`--render-only`只从RAW恢复状态并在独立渲染数据上forward，不积分；`--validate-only`重建G/PI和指标，并校验表格/图片/输入/源码哈希。输出中的`inputs/`保存原模型、初态和任务调度；`source_snapshot/`保存本轮源码，模型mesh路径仍依赖本仓库历史assets目录，哈希已记录。RAW单位、坐标系、参考点与数组形状见`raw/*_SCHEMA.json`。

外部序列由固定SeedSequence独立离线生成，控制器随机调用不影响其内容。平移校准按{noise_samples}点总体STD，控制性能不参与。未修改Primary/A4、物理模型或任何保护阈值。若保护停止保留有效RAW前缀、失败候选与完整扰动，继续下一组；不自动降幅或换种子。

CSV/MD/TEX均来自同一份从RAW计算的数值JSON；格式数值保留6位，独立验证允许至多0.5e-6四舍五入差。`DELIVERY_MANIFEST.json`列出各交付文件大小/SHA256/NPZ字段；清单本身不自哈希。验证状态与重算诊断不是历史资格证据替代。
''')


def annotate_schema(out,case,raw):
    path=out/'raw'/f'{case}_SCHEMA.json'; schema=read(path)
    schema['phase_names']=['hold','align','close','weld_hold','lift','final_hold','circle','compliance_release','disturbance','recovery']
    schema['units_and_frames']={
        'time/native_time/native_time_after/observer_sample_time/observer_use_time':'s; task/native clocks kept distinct',
        'payload_pos/payload_pos_des/payload_COM_world/grasp_r_world/eef_from_packet':'m; world axes; COM is actual inertial COM, EEF reference is corresponding site',
        'payload_quat/payload_quat_des':'unit wxyz; body-to-world rotation',
        'payload_twist':'native freejoint qvel: linear m/s in world, angular rad/s in body frame',
        'eef_pose_world/base_pose_world':'[x,y,z,qw,qx,qy,qz]; position m and body-to-world wxyz',
        'base_twist_world':'[vx,vy,vz,wx,wy,wz]; world axes; m/s,rad/s',
        'qpos/post_qpos':'native model coordinates; slides m, hinges rad, free/ball unit wxyz',
        'qvel/post_qvel':'native model generalized velocity; m/s or rad/s',
        'physical_contact_wrench/physical_internal_wrench/desired_internal_wrench/residual/desired_contact':'world axes, each EEF point; [Fx,Fy,Fz,Mx,My,Mz], N and Nm',
        'physical_common_wrench':'world axes at actual payload COM; [force N, moment Nm]',
        'physical_internal_force':'world axes, N; each EEF',
        'physical_internal_moment':'world axes, Nm; each EEF',
        'observer_raw_FT':'sensor local axes, sensor reference point; [force N, moment Nm]',
        'grasp_matrix':'maps stacked EEF world wrenches to world COM wrench; lower-left skew(EEF-COM) in m',
        'requested_torque/applied_torque/actuator_ctrl_readback/actuator_qfrc_readback':'Nm; [robot,6 arm joints], original generalized joint axes; gear=1 motor readback',
        'applied_torque_rate':'Nm/s; actual actuator force backward difference, including pre-window sample',
        'hf_x':'world translation m and left SO3 rotation-vector rad relative to nominal EEF',
        'hf_v/hf_acceleration':'time derivatives of the A4 chart, [m/s,rad/s] or [m/s²,rad/s²]',
        'hf_force':'A4 power-dual generalized drive: N and Nm; rotational chart includes J_left.T',
        'primary_acceleration/A4_delta_acceleration':'EEF [world linear m/s²,world angular rad/s²]',
        'primary_filtered_reaching/primary_raw_reaching':'original normalized common acceleration coordinates; original controller definitions',
        'base_mount_qpos/base_mount_qpos_after':'original [dx,dy,dz,roll,pitch,yaw] joint axes; m,rad',
        'base_mount_qvel/base_mount_qvel_after':'same joint axes; m/s,rad/s',
        'disturbance_raw_white':'dimensionless IID normal; [sample,robot,XYZRxRyRz]',
        'disturbance_raw_input/disturbance_filtered/disturbance_applied_reference':'original mount joint axes; XYZ m, rotation rad; reference is equilibrium offset, not actual base response',
        'disturbance_applied_generalized_force':'actual qfrc_applied on mount slide N / hinge Nm',
        'weld_constraint_residual':'original MuJoCo site-weld efc_pos: translation m and torque-scale-weighted quaternion rows (not SO3 angles)',
        'warning_counts/solver_niter/solver_warning_count':'native MuJoCo solver counters; warning count cumulative',
        'weld_active/finite/requested_hard_limit/applied_saturation/reference_monitor_exceeded':'boolean event/validity flags; monitor exceeded is not a stop protection',
        'task_tick/control_tick/physical_step/phase/random_seed/robot_ids/local_RBF_update_counts':'integer identifiers/counts; phase uses phase_names; robot_ids zero-based',
        'RBF_weight_norm':'original adaptive block Frobenius norms [M,C,B,G]; mixed physical units; diagnostic only',
        'reference_position_peak/reference_velocity_peak/reference_acceleration_peak/reference_jerk_peak':'original chart C2-bridge diagnostic: translation m and rotation rad, with time derivative orders 0/1/2/3',
        'torque_decomposition_error/internal_JTF_torque/LF_torque':'Nm in original arm joint channels',
        'old_REF1_delta/old_Common_projection_delta/command_reconstruction_error':'world EEF acceleration [m/s²,rad/s²]; forbidden old paths exactly zero',
        'payload_qfrc_applied/payload_xfrc_applied':'native payload generalized/body external forces; zero, no ideal support'}
    write(path,schema)
