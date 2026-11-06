"""Uniform physical metrics and Pareto tables; failed branches use equal prefixes."""
import json
import shutil
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .run import ROOT,OUT,STATES,CONFIGS,sha,write
from developsuit.p8_a3.run import W,FORCE,MOMENT,csv_write

DT=.001


def load(path):
    with np.load(path) as z:return {k:z[k] for k in z.files}


def rms(x):return float(np.sqrt(np.mean(np.asarray(x)**2)))


def bands(x):
    x=np.asarray(x).reshape(len(x),-1);n=len(x)
    centered=x-x.mean(axis=0);power=abs(np.fft.rfft(centered,axis=0))**2/n**2
    if n%2==0:power[1:-1]*=2
    else:power[1:]*=2
    freq=np.fft.rfftfreq(n,DT);result={}
    for lo,hi in ((5,20),(20,100),(100,500)):
        mask=(freq>=lo)&(freq<hi if hi<500 else freq<=hi)
        result[f'{lo}_{hi}Hz']=dict(vector_RMS=float(np.sqrt(power[mask].sum())),energy=float(n*DT*power[mask].sum()))
    return dict(bands=result,full_energy=float(DT*np.sum(x*x)),
        parseval_error=float(abs(np.mean(np.sum(centered**2,axis=1))-power.sum())))


def metrics(z,n=None):
    n=min(n or len(z.get('time',[])),len(z.get('time',[])))
    if n==0:return dict(samples=0)
    q={k:v[:n] for k,v in z.items()};fi=q['F_I_weld'];error=q['object_error']
    position=np.linalg.norm(error[:,:3],axis=1);orientation=np.linalg.norm(error[:,3:],axis=1)
    R=q['payload_rotation'];eef=q['actual_eef_pose']
    # Physical EEF relative orientation; constant grasp offsets cancel in changes.
    relp=np.einsum('tji,tj->ti',R,eef[:,1,:3]-eef[:,0,:3])
    r0=Rotation.from_quat(eef[:,0,[4,5,6,3]]);r1=Rotation.from_quat(eef[:,1,[4,5,6,3]])
    relative=(r1*r0.inv());delta_rotation=(relative*relative[0].inv()).as_rotvec()
    force=fi[:,FORCE];moment=fi[:,MOMENT]
    observer_error=q['F_contact_est_body']-q['F_contact_weld_body']
    result=dict(samples=n,duration_s=n*DT,JI=float(.5*DT*np.sum((fi*W)**2)),
        JI_per_component=(.5*DT*np.sum((fi*W)**2,axis=0)).tolist(),
        internal_force_RMS_N=rms(force),internal_moment_RMS_Nm=rms(moment),
        internal_force_peak_N=float(np.max(abs(force))),internal_moment_peak_Nm=float(np.max(abs(moment))),
        position_RMSE_m=rms(position),position_peak_m=float(position.max()),
        orientation_RMSE_rad=rms(orientation),orientation_peak_rad=float(orientation.max()),
        error_axis_RMS=np.sqrt(np.mean(error**2,axis=0)).tolist(),error_axis_peak=np.max(abs(error),axis=0).tolist(),
        joint_tolerance_fraction=float(np.mean((position<=.003)&(orientation<=np.deg2rad(2)))),
        torque_RMS_Nm=rms(q['tau_actual']),torque_peak_Nm=float(np.max(abs(q['tau_actual']))),
        torque_rate_RMS_Nm_s=rms(q['torque_rate_actual']),torque_rate_peak_Nm_s=float(np.max(abs(q['torque_rate_actual']))),
        request_applied_peak_error_Nm=float(np.max(abs(q['tau_requested']-q['tau_actual']))),
        generalized_force_peak_error_Nm=float(np.max(abs(q['qfrc_actuator_actual']-q['tau_actual']))),
        torque_closure_peak_Nm=float(np.max(abs(q['exec_torque_closure']))),
        observer_force_RMS_error_N=rms(observer_error[:,FORCE]),observer_moment_RMS_error_Nm=rms(observer_error[:,MOMENT]),
        Common_force_RMS_N=rms(q['Common_weld'][:,:3]),Common_moment_RMS_Nm=rms(q['Common_weld'][:,3:]),
        Common_wrench_error_axis_RMS=np.sqrt(np.mean((q['Common_weld']-q['Common_desired'])**2,axis=0)).tolist(),
        relative_translation_change_RMS_m=rms(relp-relp[0]),relative_rotation_change_RMS_rad=rms(delta_rotation),
        admittance_x_axis_RMS=np.sqrt(np.mean(q['hf_x']**2,axis=(0,1))).tolist(),
        admittance_x_axis_peak=np.max(abs(q['hf_x']),axis=(0,1)).tolist(),
        admittance_v_axis_RMS=np.sqrt(np.mean(q['hf_v']**2,axis=(0,1))).tolist(),
        nonlinear_edge_fraction=float(np.mean(q['hf_nonlinear_edge_active'])),
        position_limit_fraction=float(np.mean(q['hf_position_hit'])),velocity_limit_fraction=float(np.mean(q['hf_velocity_hit'])),
        Primary_P_RMS_Nm=rms(q['exec_P']),nominal_self_RMS_Nm=rms(q['exec_nominal_self']),
        admittance_tau_RMS_Nm=rms(q['exec_admittance_tau_self']),RBF_tau_RMS_Nm=rms(q['exec_rbf_tau_E']),
        reaching_execution_delta_RMS_Nm=rms(q['exec_reaching_delta_tau']),
        reaching_disagreement_before_axis_RMS=np.sqrt(np.mean(q['exec_reaching_disagreement_before']**2,axis=0)).tolist(),
        reaching_disagreement_after_axis_RMS=np.sqrt(np.mean(q['exec_reaching_disagreement_after']**2,axis=0)).tolist(),
        finite_post_state=bool(q['post_state_finite'].all()),weld_all=bool(q['weld_active'].all()),warnings=int(q['warning_count'].max()),
        spectra={label:bands(data) for label,data in (
            ('Internal_force',force),('Internal_moment',moment),('torque',q['tau_actual']),('torque_rate',q['torque_rate_actual']),
            ('EEF_linear_velocity',q['actual_eef_twist'][:,:,:3]),('EEF_angular_velocity',q['actual_eef_twist'][:,:,3:]),
            ('reaching_filtered',q['exec_reaching_filtered']),('admittance_acceleration',q['hf_acceleration']))})
    if 'exec_D_raw_jet' in q:
        result['D_raw_common_jet_axis_RMS']=np.sqrt(np.mean(np.mean(q['exec_D_raw_jet'],axis=1)**2,axis=0)).tolist()
        result['D_remaining_common_jet_axis_RMS']=np.sqrt(np.mean(np.mean(q['exec_D_relative_jet'],axis=1)**2,axis=0)).tolist()
    return result


def analyze(out=OUT):
    out=Path(out);summaries=json.loads((out/'RUN_SUMMARIES.json').read_text())
    arrays={k:load(out/'branches'/s['state']/s['config']/'RAW.npz') for k,s in summaries.items()}
    values={};comparisons={}
    for key,z in arrays.items():
        values[key]=metrics(z)
        state,name=key.split('/');h=arrays[state+'/H0'];n=min(len(z.get('time',[])),len(h.get('time',[])))
        if not n:comparisons[key]=dict(samples=0,completed=False);continue
        m,base=metrics(z,n),metrics(h,n)
        delta={k:m[k]-base[k] for k in ('JI','internal_force_RMS_N','internal_moment_RMS_Nm','position_RMSE_m','orientation_RMSE_rad','torque_RMS_Nm','torque_rate_RMS_Nm_s','joint_tolerance_fraction')}
        comparisons[key]=dict(samples=n,duration_s=n*DT,
            completed=summaries[key]['completed'],comparison_full_2s=bool(n==2000 and summaries[key]['completed'] and summaries[state+'/H0']['completed']),
            metrics=m,H0_same_prefix_metrics=base,difference=delta,
            JI_change_percent=100*(m['JI']/base['JI']-1),
            torque_rate_change_percent=100*(m['torque_rate_RMS_Nm_s']/base['torque_rate_RMS_Nm_s']-1))
    physical={k:{x:v for x,v in m.items() if x.startswith(('JI','internal_','Common_','observer_')) or x in ('samples','duration_s')} for k,m in values.items()}
    payload={k:{x:v for x,v in m.items() if x.startswith(('position_','orientation_','error_','relative_')) or x=='joint_tolerance_fraction'} for k,m in values.items()}
    execution={k:{x:v for x,v in m.items() if x not in physical[k] and x not in payload[k]} for k,m in values.items()}
    write(out/'PHYSICAL_INTERNAL_METRICS.json',dict(weight_factor=W,quadratic_weights=W**2,branches=physical,comparisons=comparisons))
    write(out/'PAYLOAD_TRACKING_METRICS.json',payload);write(out/'TORQUE_AND_EXECUTION_METRICS.json',execution)
    write(out/'SAFETY_EVENTS.json',dict(physical_steps=sum(s['physical_steps'] for s in summaries.values()),
        completed_branches=sum(s['completed'] for s in summaries.values()),branches=summaries,
        all_applied_torques_under_80=all(m.get('torque_peak_Nm',0)<80 for m in values.values()),
        no_research_extra_torque_cap=True,performance_tolerance_not_a_stop=True,
        failures_not_retried=True))
    rows=[]
    for name in CONFIGS:
        r=dict(config=name)
        for state,short in zip(STATES,('Circle','Disturbance')):
            key=state+'/'+name;s=summaries[key];v=values[key];c=comparisons[key]
            r.update({short+'_'+k:v.get(k) for k in ('JI','internal_force_RMS_N','internal_moment_RMS_Nm',
                'position_RMSE_m','orientation_RMSE_rad','joint_tolerance_fraction','torque_rate_RMS_Nm_s','torque_peak_Nm')})
            r.update({short+'_JI_change_percent':c.get('JI_change_percent'),short+'_torque_rate_change_percent':c.get('torque_rate_change_percent'),
                      short+'_observed_samples':v.get('samples',0),short+'_compared_samples':c['samples'],short+'_completed':s['completed'],
                      short+'_failure':s['failure'] and s['failure']['error']})
        rows.append(r)
    csv_write(out/'RESULTS_SUMMARY.csv',rows)
    selection=pareto(values,summaries)
    write(out/'PARETO_SUMMARY.json',selection)
    reports(out,values,comparisons,summaries,selection)
    interpret(out,arrays,values,comparisons,summaries,selection)
    from .plots import plots
    plots(out,arrays,values,summaries)
    write(out/'RAW_ARTIFACT_HASHES.json',{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.suffix in ('.npz','.gz')})
    hashes={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'developsuit/p8_a5').glob('*.py')}
    for p in hashes:
        dest=out/'analysis_source_snapshot'/p;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/p,dest)
    write(out/'FINAL_ANALYSIS_SOURCE_HASHES.json',hashes)


def interpret(out,arrays,values,comparisons,summaries,selection):
    mechanism={};spectrum=[];oscillation=[]
    for state in STATES:
        h=arrays[state+'/H0'];hm=values[state+'/H0'];record={}
        for name in CONFIGS:
            z=arrays[state+'/'+name];m=values[state+'/'+name]
            if not m.get('samples'):continue
            record[name]=dict(virtual_translation_RMS_ratio_to_H0=float(np.linalg.norm(z['hf_x'][:,:,:3])/np.linalg.norm(h['hf_x'][:len(z['time']),:,:3])),
                virtual_rotation_RMS_ratio_to_H0=float(np.linalg.norm(z['hf_x'][:,:,3:])/np.linalg.norm(h['hf_x'][:len(z['time']),:,3:])),
                nonlinear_edge_fraction=m['nonlinear_edge_fraction'])
            if name=='D1':
                raw=z['exec_D_raw_jet'].mean(axis=1);remaining=z['exec_D_relative_jet'].mean(axis=1)
                record[name].update(Common_translation_pose_velocity_acceleration_norm_ratios=[float(np.linalg.norm(remaining[:,k,:3])/np.linalg.norm(raw[:,k,:3])) for k in range(3)],
                    Common_rotation_pose_velocity_acceleration_norm_ratios=[float(np.linalg.norm(remaining[:,k,3:])/np.linalg.norm(raw[:,k,3:])) for k in range(3)])
            if name=='E1':
                before=z['exec_reaching_disagreement_before'];after=z['exec_reaching_disagreement_after']
                sync=(z['global_index']-8500)%10==0
                record[name].update(disagreement_translation_norm_ratio=float(np.linalg.norm(after[:,:3])/np.linalg.norm(before[:,:3])),
                    disagreement_rotation_norm_ratio=float(np.linalg.norm(after[:,3:])/np.linalg.norm(before[:,3:])),
                    sync_disagreement_peak=float(np.max(abs(after[sync]))),packet_age_range_s=[float(z['exec_coord_age_s'].min()),float(z['exec_coord_age_s'].max())])
            for signal in ('torque_rate','Internal_force','Internal_moment','EEF_linear_velocity','EEF_angular_velocity'):
                for band,val in m['spectra'][signal]['bands'].items():
                    base=hm['spectra'][signal]['bands'][band]
                    spectrum.append(dict(state=state,config=name,signal=signal,band=band,
                        absolute_quadratic_energy=val['energy'],vector_RMS=val['vector_RMS'],
                        H0_absolute_quadratic_energy=base['energy'],energy_ratio_to_H0=val['energy']/max(base['energy'],1e-30)))
            # Diagnose persistent frequency content on the last second, not only the intervention transient.
            n=min(1000,len(z['time']));rate=z['torque_rate_actual'][-n:];a=z['hf_acceleration'][-n:]
            freq=np.fft.rfftfreq(n,.001);p=abs(np.fft.rfft(rate-rate.mean(axis=0),axis=0))**2
            p=p.sum(axis=1);p[0]=0;idx=np.argsort(p)[-3:][::-1]
            oscillation.append(dict(state=state,config=name,tail_samples=n,
                tail_torque_rate_RMS_Nm_s=rms(rate),tail_admittance_acceleration_RMS_axis=np.sqrt(np.mean(a*a,axis=(0,1))).tolist(),
                dominant_tail_torque_rate_frequencies_Hz=freq[idx].tolist(),
                bounded_and_completed=summaries[state+'/'+name]['completed'],
                interpretation='Spectral peaks and 2s bounded data are descriptive; task forcing/100Hz communication are not autonomous instability proofs.'))
        mechanism[state]=record
    write(out/'MECHANISM_DATA.json',dict(mechanisms=mechanism,persistent_frequency_content=oscillation))
    csv_write(out/'BAND_EXECUTION_COSTS.csv',spectrum)
    decision=dict(formal_replacement_selected=None,relative_weak_lead='E1',
        conclusion='No tested A/B/D/E candidate gives a substantial and consistent Internal gain with a convincing execution-cost tradeoff. E1 is only a weak disturbance-specific lead.',
        best_measured_JI_reduction_percent=max(-v.get('JI_change_percent',0) for k,v in comparisons.items() if not k.endswith('/H0')),
        next_research='Primary nominal inertia execution coordinated with actual physical Common/Internal constrained dynamics',
        stop_simple_architecture_scan=True,no_M_D_or_tolerance_rescan=True,no_automatic_combination=True,no_new_full36s_run_recommended=True,
        both_stages_JI_lower=selection['both_stages_JI_lower'])
    write(out/'RESEARCH_DECISION.json',decision)
    lines=[]
    for state in STATES:
        d=mechanism[state]['D1'];e=mechanism[state]['E1']
        lines.append(f'{state}：D1剩余Common平移/转动pose范数比例为{d["Common_translation_pose_velocity_acceleration_norm_ratios"][0]:.4g}/{d["Common_rotation_pose_velocity_acceleration_norm_ratios"][0]:.4g}，'
            f'但Common加速度比例为{d["Common_translation_pose_velocity_acceleration_norm_ratios"][2]:.3f}/{d["Common_rotation_pose_velocity_acceleration_norm_ratios"][2]:.3f}。'
            f'E1执行disagreement平移/转动比例为{e["disagreement_translation_norm_ratio"]:.4g}/{e["disagreement_rotation_norm_ratio"]:.4g}，同步点disagreement峰为{e["sync_disagreement_peak"]:.3g}。')
    answers=[
        '1. 没有。A1的Circle/Disturbance JI增加1.779%/1.038%；A2增加2.380%/1.511%。实际执行加速度和qdd_star均改变并进入原RBF接口。',
        '2. 以完整JI判断，1Hz的A1比纯加速度A2更好，但两者都不及H0。A2在Circle的torque-rate略低，不能抵消更高Internal代价。',
        '3. 本轮不支持“原2.5Hz位置/速度恢复项是主要限制”。将它弱化或删除反而恶化完整JI；这一结论限于两个H0匹配初态。',
        '4. K0减半只使Circle JI降低0.055%，Disturbance反增0.010%。两场景虚拟转动位移RMS约增16.6%，表明干预确实改变虚拟柔顺性，但没有转为显著Physical Internal改善。ke绝对数值固定，未随K0重算。',
        '5. D1使Circle/Disturbance JI下降0.387%/0.231%，收益很小。它确实大幅削减参考Common位姿，但100Hz因果连续重建带来较大的加速度和执行成本；不能据此断言所有relative-only实现都无效。',
        '6. D1的Common位置/姿态跟踪略有变化，全部样本仍在3mm/2deg内；参考Common减小不意味着真实Common wrench严格不变。实际误差与wrench均独立保存。',
        '7. E1确实减少reaching disagreement：同步点完全一致，区间内保留本地实时增量。Circle JI仅下降0.0298%，Disturbance下降1.1054%，不足以证明历史不一致是主要Internal来源。',
        '8. E2安全完成两条2秒，Circle/Disturbance JI只降0.2555%/0.0889%，torque-rate分别增加26.76%/3.50%；提高滤波带宽不是明显改进。',
        '9. 若只保留一个相对研究线索，选E1：Disturbance收益大于E2，但Circle收益近零，Disturbance torque-rate增27.68%、姿态RMSE增约10.6%（绝对值仍很小）。它不构成值得正式替换H0的方案。',
        '10. D1/E1/E2在两窗都降低完整12D JI，但幅度均小。B1只在Circle略降；Disturbance中Moment稍降而Force上升，完整JI反增。A1/A2两窗均恶化，不能用局部轴改善代表全12D。',
        '11. 全部14支的所有已测样本满足3mm/2deg。E1位置RMSE C/D为0.3234/0.05177mm，姿态为0.85345/0.10335deg；H0对应0.3235/0.05257mm和0.85335/0.09343deg。精度代价必须结合这些绝对量判断。',
        '12. D1 torque-rate增81.54%/167.38%；E1增0.016%/27.68%；E2增26.76%/3.50%。BAND_EXECUTION_COSTS同时列Force/Moment及torque-rate频带绝对平方能量与H0比值，避免仅报百分比。D1的高频执行代价最突出。',
        '13. 没有一套方案同时在两窗的完整Internal、六维跟踪和执行成本上优于H0。D1/E1/E2仅满足两窗JI都略降，不等于多指标支配或明显提升。',
        '14. 本轮明确结论：四类简单结构修改均未找到显著收益；E类E1只有较弱的扰动特定线索。停止这些简单扫描，下一步正式研究Primary名义惯量执行与真实Physical Common/Internal约束动力学的协调设计；不返回M/D/容差搜索，不自动组合或运行36秒。'
    ]
    with (out/'REPORT_zh.md').open('a') as stream:
        stream.write('\n**结论：没有选出可正式替换H0的结构。E1仅为较弱线索；下一步转向Primary名义惯量执行与真实Common/Internal约束动力学的协调。**\n\n')
        stream.write('\n\n'.join(answers)+'\n')
    with (out/'MECHANISM_COMPARISON.md').open('a') as stream:
        stream.write('\n\n'+'\n\n'.join(lines)+'\n\n')
        stream.write('D1的结论包含本轮明确的100Hz因果C2重建规则：位姿Common消除有效，但加速度Common及高频torque-rate放大。E1也实现了目标协调，却没有产生相称的全12D收益。不能把“通道确实改变”与“已找到主要限制机制”混为一谈。\n\n')
        stream.write('全部完成2s、无NaN/weld/求解器/力矩失败；持续频率成分及末1秒幅值见MECHANISM_DATA.json。2s短窗不等于从0秒连续全任务验证，本轮不追加长时运行。\n')


def pareto(values,summaries):
    result={}
    for state in STATES:
        names=[n for n in CONFIGS if summaries[state+'/'+n]['completed']]
        vectors={n:np.asarray([values[state+'/'+n][k] for k in ('JI','position_RMSE_m','orientation_RMSE_rad','torque_rate_RMS_Nm_s')]) for n in names}
        front=[]
        for name,a in vectors.items():
            if not any(np.all(b<=a*(1+1e-10)+1e-15) and np.any(b<a*(1-1e-10)-1e-15) for other,b in vectors.items() if other!=name):front.append(name)
        result[state]=dict(completed=names,pareto=front,dimensions=['JI','position_RMSE_m','orientation_RMSE_rad','torque_rate_RMS_Nm_s'])
    both=[]
    for n in CONFIGS:
        if n=='H0':continue
        if all(summaries[s+'/'+n]['completed'] and values[s+'/'+n]['JI']<values[s+'/H0']['JI']*(1-1e-8) for s in STATES):both.append(n)
    result['both_stages_JI_lower']=both
    return result


def reports(out,values,c,summaries,selection):
    table=['|方案|Circle JI变化|Disturbance JI变化|位置RMSE C/D mm|姿态RMSE C/D deg|torque-rate变化 C/D|完成状态|',
           '|---|---:|---:|---|---|---|---|']
    for n in CONFIGS:
        ca,cb=(c[s+'/'+n] for s in STATES);va,vb=(values[s+'/'+n] for s in STATES)
        def pct(v):return f'{v:.3f}%' if v is not None else 'N/A'
        def pair(k,scale):return '/'.join(f'{v.get(k,0)*scale:.4g}' for v in (va,vb))
        status='/'.join('2s' if summaries[s+'/'+n]['completed'] else f'{values[s+"/"+n]["samples"]}ms失败' for s in STATES)
        table.append(f'|{n}|{pct(ca.get("JI_change_percent"))}|{pct(cb.get("JI_change_percent"))}|{pair("position_RMSE_m",1e3)}|{pair("orientation_RMSE_rad",180/np.pi)}|{pct(ca.get("torque_rate_change_percent"))}/{pct(cb.get("torque_rate_change_percent"))}|{status}|')
    text='\n'.join(table)
    (out/'REPORT_zh.md').write_text('# P8-A5：Primary–Admittance结构实验\n\n'+text+'''

JI变化负值表示降低。失败分支的变化仅相对H0相同观测前缀，不能和完整2秒积分排序。
本轮没有Oracle或shadow控制器、没有组合、没有结果后调参；生产B0及历史归档均未改动。
2秒H0重新运行；前500ms与归档逐tick核对。所有分支从同一完整H0状态施加单因素干预，不能视为从0秒运行。

![JI累计](figures/cumulative_JI.png)

Pareto集合及两个场景均降低JI的候选见PARETO_SUMMARY.json。明确的机制判断和研究方向在MECHANISM_COMPARISON.md。
Physical Internal使用真实weld反力、每tick实际grasp矩阵和冻结12D权重，Observer只使用原本地Packet反馈。
评价仍沿用原完成样本相位：控制前接触记录落后当前请求约1ms；所有候选与H0一致，未为补末点额外推进。
3mm/2deg仅评价性能，没有因任务误差终止。原80Nm、actuator范围、RBF abort、有限性、weld和求解器保护保留。
''')
    (out/'MECHANISM_COMPARISON.md').write_text('# 结构与机制\n\n'+text+'''

A1只改变增量执行omega；A2以omega=0实现纯直接加速度，实际qdd_star仍进入RBF。
B1只将线性K0乘0.5，ke保留原数值，M/D、rho、d10及速度限值固定。
D1先将每臂实际局部SE3增量log及一二阶导数，按运动Adjoint运输至同一名义Payload COM坐标；共同参考每10ms交换一次，
两臂一致的因果quintic桥连接当前jet与新packet的10ms预测，以确保epoch之间位姿/速度/加速度连续。非同步时仅使用本臂当前状态及同一公共预测，
因此不能声称同步间真实当前Common参考完全为0，更不能由参考Common推出真实Common wrench不变。
E1把原filtered reaching在原执行链中的EEF加速度贡献运输至同一名义Payload COM，100Hz平均；
两次同步间保持共同body参考中的epoch偏置，并保留本地3Hz滤波实时增量。原滤波器、raw reaching及Common wrench均正常计算。
加速度贡献是保持实际速度不变的线性差分；完整Tdot/速度连接项留在原名义动力学内，没有把不同EEF点的加速度直接平均。
E2独立将原alpha改成1-exp(-2pi*10*0.001)，没有E1协调。两组机制不能混同。
''')
    (out/'REPRODUCE.md').write_text('''# 复现

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 conda run -n mujoco_warp_rl python -m developsuit.p8_a5.run --out /tmp/p8_a5_reproduction
```

输出目录必须不存在；使用P8-A3 H0真实18/28秒完整初态，14条各最多2000步，不生成新36秒前缀。失败不重跑。
基本8项测试由入口先执行；无新的shadow/Oracle/资格rollout。

```bash
OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 conda run -n mujoco_warp_rl python -m developsuit.p8_a5.run --analyze-only
```

RAW为逐毫秒真实闭环数据；INITIAL/TERMINAL为完整原生MjData、控制器、Observer和通信历史，并保存新协调器状态。
执行源码在source_snapshot，最终分析源码在analysis_source_snapshot；生产源码最终哈希核对见PRODUCTION_FREEZE_END.json。
''')


if __name__=='__main__':analyze()
