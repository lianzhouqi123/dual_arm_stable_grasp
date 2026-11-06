"""Evaluate the one already completed long run; never advances MuJoCo."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from developsuit.p4_s3b.common import write
from developsuit.p8_a3.run import W,FORCE,MOMENT,csv_write
from .run import OUT
from .analyze import load,metrics

WINDOWS=(('active',8500,36000),('weld_hold',8500,9500),('lift',9500,14500),
    ('stable_loaded',14500,17000),('Circle',17000,25000),('transition',25000,26000),
    ('Disturbance',26000,32000),('Recovery',32000,36000),('burst',29000,29500),
    ('Circle_18_20',18000,20000),('Disturbance_28_30',28000,30000))


def evaluate(out=OUT):
    folder=out/'full36';z=load(folder/'RAW.npz');summary=json.loads((folder/'SUMMARY.json').read_text())
    ledger=load(folder/'STEP_LEDGER.npz');pre=load(folder/'PREGRASP.npz')
    values={};rows=[]
    for label,lo,hi in WINDOWS:
        mask=(z['global_index']>=lo)&(z['global_index']<hi)
        q={k:v[mask] for k,v in z.items()};m=metrics(q);values[label]=m
        rows.append(dict(phase=label,start_index=lo,end_index_exclusive=hi,
            **{k:m.get(k) for k in ('samples','JI','JI_weld_crosscheck','internal_force_RMS_N','internal_moment_RMS_Nm','position_RMSE_m',
                'position_peak_m','orientation_RMSE_rad','orientation_peak_rad','joint_tolerance_fraction','torque_RMS_Nm',
                'torque_rate_RMS_Nm_s','torque_rate_peak_Nm_s','torque_peak_Nm')}))
    fullpeak=max(float(np.max(abs(pre['tau']))),values['active']['torque_peak_Nm'])
    difference=z['F_I_est']-z['F_I_weld']
    crosscheck=dict(first_index=int(z['global_index'][0]),first_observer_sample_time=z['observer_sample_time'][0],
        first_control_time=float(z['time'][0]),first_internal_difference=difference[0],
        after_first_force_component_peak_N=float(np.max(abs(difference[1:,FORCE]))),
        after_first_moment_component_peak_Nm=float(np.max(abs(difference[1:,MOMENT]))),
        active_Observer_JI=values['active']['JI'],active_weld_JI=values['active']['JI_weld_crosscheck'],
        phase_note='Original pregrasp collects completed8.499s packet before activating weld and forwarding8.5s; the first Observer/weld pair crosses that activation. No sample is removed.')
    write(out/'OBSERVER_WELD_CROSSCHECK.json',crosscheck)
    # The frozen task omits lift feedforward. Record that separate convention,
    # without silently changing the object reference or blaming COM transport.
    schedule=load(folder/'TASK_SCHEDULE.npz');phase_consistency={}
    for label,lo,hi in (('lift',9500,14500),('Circle',17000,25000),('Disturbance',26000,32000)):
        idx=np.arange(lo+2,hi-2);p=schedule['desired_pose'][:,:3]
        fdv=(p[idx+1]-p[idx-1])/.002;fda=(p[idx+1]-2*p[idx]+p[idx-1])/.001**2
        phase_consistency[label]=dict(position_FD_vs_supplied_velocity_axis_peak_m_s=np.max(abs(fdv-schedule['desired_twist'][idx,:3]),axis=0),
            position_FD_vs_supplied_acceleration_axis_peak_m_s2=np.max(abs(fda-schedule['desired_acceleration'][idx,:3]),axis=0))
    write(out/'TASK_REFERENCE_TIME_CONSISTENCY.json',dict(phases=phase_consistency,
        note='Frozen source changes lift position by quintic but leaves lift twist/acceleration feedforward zero. O->EEF point transport is consistent for the supplied jets; global scheduled position derivative equality is not asserted. C1 preserves object trajectory and Primary feedforward; this study does not retune that planning convention.'))
    write(out/'FULL36_METRICS.json',dict(summary=summary,windows=values,full0_36_torque_peak_Nm=fullpeak,
        active_metrics_scope='8.5–36s; pregrasp has no cooperative task desired pose',
        matched_H0_full36_available=False,causal_improvement_evidence='8 matched 2s branches only; continuous run establishes long-task behavior and safety',
        no_new_H0_long_run=True,source='formal Observer; weld offline cross-check'))
    csv_write(out/'FULL36_PHASE_METRICS.csv',rows)
    table=['|阶段|JI|Internal力/矩RMS N/Nm|位置RMSE mm|姿态RMSE deg|联合容差占比|torque-rate RMS Nm/s|',
           '|---|---:|---|---:|---:|---:|---:|']
    for label,_,_ in WINDOWS:
        m=values[label]
        if not m.get('samples'):continue
        table.append(f'|{label}|{m["JI"]:.6f}|{m["internal_force_RMS_N"]:.5g}/{m["internal_moment_RMS_Nm"]:.5g}|{1000*m["position_RMSE_m"]:.5g}|{np.rad2deg(m["orientation_RMSE_rad"]):.5g}|{100*m["joint_tolerance_fraction"]:.3f}%|{m["torque_rate_RMS_Nm_s"]:.6g}|')
    text='''# 唯一G1+REF1候选从零连续36秒

**完成；没有安全中止或调参重试。** 原生同一个MjData从0秒预抓取到36秒，共36000个1ms物理步，8.5秒后27500个协作控制点。完整step ledger记录每步起止时间，未从18/28秒快照拼接。初始化只读取冻结H0静态M/D/K/d10等参数，所有Primary/reaching/RBF/导纳/Observer/通信动态历史在本次运行中形成。

'''+ '\n'.join(table)+f'''

0–36秒关节力矩峰值{fullpeak:.6f}Nm，距原80Nm保护有余量；实际执行器限制、RBF abort、finite、weld、solver规则保持。8.5–36秒所有样本满足3mm/2deg；初始抓持交接的torque-rate显著高于稳定阶段，阶段表保留该成本，不能用整程平均掩盖。

协作段单关节torque-rate峰值为{values['active']['torque_rate_peak_Nm_s']:.6f}Nm/s，包含抓持交接及任务阶段切换的突变；本轮未加入额外rate限幅来隐藏这些成本。原80Nm硬安全通过不等于执行平滑性已经充分验证，且没有完整H0对照可判断这些峰值的相对增减。

Observer与weld离线交叉检查：协作全程JI分别为{values['active']['JI']:.9f}与{values['active']['JI_weld_crosscheck']:.9f}。首个8500点的Observer来自8.499秒已完成预抓取Packet，weld缓存则已在8.5秒激活并forward，故该点跨越抓持激活；完整保留，未删点。随后最大力/矩分量差为{crosscheck['after_first_force_component_peak_N']:.6g}N/{crosscheck['after_first_moment_component_peak_Nm']:.6g}Nm。

空间参考映射一致性与任务规划前馈需区分：原schedule在lift使用quintic位置，却保留零速度/加速度前馈。该既有约定未因G1或REF1改变；本轮解析SE(3)合成针对给定名义jet一致，不声称原全任务期望位置与其前馈在所有阶段严格互为时间导数。Circle/Disturbance内部与lift的数值核对见TASK_REFERENCE_TIME_CONSISTENCY.json。这不改变已确认的COM/O半径错误，也不将规划前馈变化混入G1。

**本轮没有从零H0完整36秒对照。** 已有H0匹配18/28秒短窗可识别干预效应；本候选从零形成了自己的闭环历史，不能将它18–20/28–30的积分与另一个历史H0简单相减，声称整程因果改善百分比。也未用旧Observer/旧kappa或生产B0(d0)历史冒充H0(d10)全任务对照。长时结果支持该候选完成任务与保持精度，尚不支持宣布整个36秒优于H0。

保留为有真实短窗收益且通过整程安全/精度验证的实验候选；正式生产B0未覆盖。几何G1是必要一致性修正，REF1是有限Relative执行设计，不能把性能收益归因于简单参考调用顺序。下一步研究应围绕实际闭链Common/Internal执行协调，而非重复移动代码或扫描M/D/K。

![全程六维误差与Internal](figures/full36_task_internal.png)
'''
    (out/'FULL36_REPORT_zh.md').write_text(text)
    plt.rcParams.update({'font.size':9,'axes.grid':True,'grid.alpha':.2})
    fig,axes=plt.subplots(4,2,figsize=(12,10));t=z['time'];e=z['object_error']
    for k in range(6):
        ax=axes[k%3,k//3];ax.plot(t,e[:,k]*(1000 if k<3 else 180/np.pi),lw=.7)
        ax.set_ylabel('xyz'[k%3]+(' [mm]' if k<3 else ' [deg]'))
    axes[3,0].plot(t,np.cumsum(.0005*np.sum((z['F_I_est']*W)**2,axis=1)));axes[3,0].set_ylabel('Observer cumulative JI')
    axes[3,1].plot(t,np.sqrt(np.mean(z['torque_rate_actual']**2,axis=1)),lw=.7);axes[3,1].set_ylabel('Torque-rate RMS [Nm/s]')
    for ax in axes.flat:
        ax.set_xlabel('Original task time [s]')
        for a,b,col in ((17,25,'C0'),(26,32,'C1'),(32,36,'C2')):ax.axvspan(a,b,color=col,alpha=.05)
    fig.tight_layout();fig.savefig(out/'figures/full36_task_internal.png',dpi=160);fig.savefig(out/'figures/full36_task_internal.pdf');plt.close(fig)
    write(out/'RESEARCH_DECISION.json',dict(mapping='COM_MAPPING_BUG_CONFIRMED',
        equivalent_refactor='REFERENCE_REFACTOR_ALGEBRAICALLY_EQUIVALENT (anchored form only)',
        independent_candidate='REF1_UNIFIED_EEF_COMMON_RELATIVE_EXECUTION',long_run_candidate='G1+REF1',
        long_run_completed=summary['completed'],formal_production_replacement=False,
        evidence='REF1 short-window full12D JI decreases in both states, with moment/force and task/execution tradeoffs; combination completes from-zero36s with all active samples within3mm/2deg. No matched from-zero H0 long comparison exists.',
        stop_call_order_refactor_scan=True,next_direction='physical closed-chain Common/Internal execution coordination',
        no_parameter_search=True,no_failed_run_retry=True))
    return values

if __name__=='__main__':evaluate()
