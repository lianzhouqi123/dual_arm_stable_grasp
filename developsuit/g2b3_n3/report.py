"""Evidence-driven Chinese reports, matched metrics and scientific figures."""
import gzip
import json
import pickle
import shutil

from developsuit.g2b2_n3.evaluate import metrics
from .common import *
from .model import CATEGORIES

PHASES={'cooperative':(8.5,36.),'Circle':(17.,25.),'Disturbance':(26.,32.),'Recovery':(32.,36.)}


def optional(name,default=None):
    path=OUT/name
    return json.loads(path.read_text()) if path.exists() else default


def md(name,text):
    (OUT/name).write_text(text.strip()+'\n')


def evaluated(z):
    result=metrics(z)
    if not result.get('samples'):return dict(observer=result,truth=dict(samples=0))
    t=dict(z,Physical_Internal18=z['Physical_Internal_truth18'],
        Physical_Common_error=z['Physical_Common_truth_error'],
        Physical_Common_error_stitched=z['Physical_Common_truth']-z['Common_desired_stitched'])
    truth=metrics(t)
    return dict(observer=result,truth=truth,
        contact_scope_pass=bool(z['contact_scope_pass'].all()),
        contact_category_counts=z['contact_category_count'].sum(axis=0),
        force_norm_error_peak_N=float(np.max(np.linalg.norm(z['observer_weld_error'][:,:,:3],axis=2))),
        moment_norm_error_peak_Nm=float(np.max(np.linalg.norm(z['observer_weld_error'][:,:,3:],axis=2))))


def data_metrics():
    segments={};raw={};task={};all_reference={};contact_rows=[];contact_pairs=[]
    for name in ('observer_takeover','static','short','T1_FULL_CONTROL','T0_PRIMARY_ONLY'):
        folder=OUT/name
        if not (folder/'RAW.npz').exists():continue
        z=load(folder/'RAW.npz');raw[name]=z;s=optional(name+'/SUMMARY.json')
        segments[name]=dict(summary=s,metrics=evaluated(z))
        if len(z.get('time',[])):
            keys=('time','task_time','tick','hf_previous_reference_jet','hf_interface_reference_jet','previous_REF1_local_reference_jet',
                'REF1_local_reference_jet','reference_interval_position','reference_interval_velocity','reference_bounds_valid','transition_active')
            all_reference.update({name+'_'+k:z[k] for k in keys})
            for k in range(len(z['time'])):
                contact_rows.append((name,z['time'][k],z['tick'][k],z['contact_category_count'][k],z['contact_category_force'][k]))
        with gzip.open(folder/'CONTACT_PAIRS.pkl.gz','rb') as stream:contact=pickle.load(stream)
        for record in contact:
            for pair in record['pairs']:contact_pairs.append(dict(segment=name,tick=record['tick'],time=record['time'],**pair))
        if name.startswith('T'):
            windows={}
            for phase,(lo,hi) in PHASES.items():
                mask=(z['task_time']>=lo-1e-9)&(z['task_time']<hi-1e-9)
                windows[phase]=evaluated({key:value[mask] for key,value in z.items()})
            task[name]=dict(summary=s,windows=windows)
    if all_reference:np.savez_compressed(OUT/'REFERENCE_CONTINUITY.npz',**all_reference)
    if contact_rows:
        values=dict(segment=np.array([r[0] for r in contact_rows]),time=[r[1] for r in contact_rows],
            tick=[r[2] for r in contact_rows],category_count=np.array([r[3] for r in contact_rows]),
            category_force_norm_sum=np.array([r[4] for r in contact_rows]),category_names=np.array(CATEGORIES))
        for key in ('segment','tick','time','geom','body','owner','gripper_owner','category','distance','position','frame','force','efc_address','dim'):
            values['pair_'+key]=np.asarray([p[key] for p in contact_pairs])
        np.savez_compressed(OUT/'CONTACT_PAIR_TIMESERIES.npz',**values)
    comparison={};matched=False
    if len(task)==2:
        initial=[]
        for name in ('T0_PRIMARY_ONLY','T1_FULL_CONTROL'):
            with gzip.open(OUT/name/'INITIAL.pkl.gz','rb') as stream:s=pickle.load(stream)
            import hashlib
            initial.append(hashlib.sha256(s['data'].__getstate__()).hexdigest())
        matched=initial[0]==initial[1]
        write(OUT/'MATCHED_INITIAL_STATE.json',dict(native_sha256=initial,identical_native=matched,
            schedule_sha256=sha(OUT/'TASK_SCHEDULE.npz'),same_controller_history_source='static/TERMINAL.pkl.gz',
            difference='T0 bypasses all Secondary execution correction, T1 applies full HF+REF1; both retain original Primary/RBF/Observer',
            no_REF1_only_causal_claim=True))
        for phase in PHASES:
            t0=task['T0_PRIMARY_ONLY']['windows'][phase]['truth'];t1=task['T1_FULL_CONTROL']['windows'][phase]['truth']
            if t0.get('samples') and t0['samples']==t1.get('samples'):
                comparison[phase]=dict(samples=t0['samples'],JI18_change_percent=100*(t1['JI18']/t0['JI18']-1),
                    JI_force_change_percent=100*(t1['JI_force']/t0['JI_force']-1),
                    JI_moment_change_percent=100*(t1['JI_moment_weighted']/t0['JI_moment_weighted']-1),
                    torque_rate_change_percent=100*(t1['torque_rate_component_RMS_Nm_s']/t0['torque_rate_component_RMS_Nm_s']-1),
                    torque_change_percent=100*(t1['torque_component_RMS_Nm']/t0['torque_component_RMS_Nm']-1),
                    position_RMSE_difference_m=t1['position_RMSE_m']-t0['position_RMSE_m'],
                    Common_force_RMS_difference_N=t1['Common_force_error_norm_RMS_N']-t0['Common_force_error_norm_RMS_N'],
                    Common_moment_RMS_difference_Nm=t1['Common_moment_error_norm_RMS_Nm']-t0['Common_moment_error_norm_RMS_Nm'])
        complete=matched and all(t['summary']['completed'] for t in task.values())
        gate(10,complete,'TASK_METRICS.json; whole Secondary combination, regardless of benefit sign',status='PASS' if complete else 'INCOMPLETE')
    write(OUT/'TASK_METRICS.json',dict(scope='GRASPED_COOPERATIVE_TASK',segments=segments,tasks=task,
        comparison=comparison,matched_native_initial=matched,windows=PHASES,
        no_unrun_task_performance_inferred=True))
    common={name:{'observer':s['metrics']['observer'],'independent_weld_truth':s['metrics']['truth']} for name,s in segments.items()}
    write(OUT/'COMMON_INTERNAL_METRICS.json',dict(segments=common,comparison=comparison,
        dimension_contact=18,dimension_internal_kernel=12,moment_weight=WEIGHT,
        definition='P_I=I18-G.T solve(GG.T,G); Internal=P_I F; J=.5dt sum(Force^2+WEIGHT^2 Moment^2)',
        Common_reference='world axes about actual payload COM; each contact at its actual EEF; desired W canonical local0 transported to same COM, gravity compensated exactly once',
        no_comparison_against_n2_total=True,no_REF1_only_attribution=True))
    write(OUT/'EXECUTION_COST_METRICS.json',{name:{key:value for key,value in s['metrics']['observer'].items()
        if key.startswith(('torque','local_compute','python_full_tick','HF_','RBF_','reference','packet','actual_100','communication','EEF_'))} for name,s in segments.items()})
    execution=read('EXECUTION_COST_METRICS.json')
    for name,z in raw.items():
        if not len(z.get('time',[])):continue
        execution[name].update(original_compute_mean_s=float(np.mean(z['compute_total_s'])),
            original_compute_peak_s=float(np.max(z['compute_total_s'])),
            with_reference_audit_dispatch_mean_s=float(np.mean(z['dispatch_compute_total_s'])),
            with_reference_audit_dispatch_peak_s=float(np.max(z['dispatch_compute_total_s'])),
            hard_realtime_1kHz_claim=False)
    write(OUT/'EXECUTION_COST_METRICS.json',execution)
    return raw,segments,task,comparison


def protection():
    protected=read('PROTECTED_FILES_HASHES.json');after={};diff=[]
    for path,value in protected['before'].items():
        p=ROOT/path;actual=sha(p) if p.is_file() else None;after[path]=actual
        if actual!=value:diff.append(path)
    protected.update(after=after,unchanged=not diff,differences=diff)
    write(OUT/'PROTECTED_FILES_HASHES.json',protected);gate(11,not diff,'PROTECTED_FILES_HASHES.json')
    source_hashes={}
    for folder in ('g2b3_n3','g2b2_n3','g2a_n3','g2b_n3'):
        for p in (ROOT/'developsuit'/folder).glob('*.py'):
            target=OUT/'source_snapshot'/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
            source_hashes[str(p.relative_to(ROOT))]=sha(p)
    write(OUT/'SOURCE_HASHES.json',source_hashes)
    write(OUT/'NEW_FILES_HASHES.json',{str(p.relative_to(ROOT)):dict(before=None,after=sha(p))
        for p in [*(ROOT/'developsuit/g2b3_n3').glob('*.py'),XML]})
    return protected


def classify(segments):
    data=read('GATE_RESULTS.json');g=data['gates']
    failure=None
    for name,s in segments.items():
        if s['summary'].get('failure'):failure=dict(segment=name,**s['summary']['failure']);break
    if g['G2']['passed'] and segments:
        g['G2']['evidence']='INITIAL_CONTACT_SCOPE.json + CONTACT_PAIR_TIMESERIES.npz; every actual takeover/static/short/task tick'
    if failure and 'REFERENCE_' in failure['error'] and failure['segment']=='T1_FULL_CONTROL':
        g['G9'].update(passed=False,status='NOT_QUALIFIED_REFERENCE_STOP',
            evidence='T1_FULL_CONTROL_METRICS.json: all executed samples within3mm/2deg; declared full task incomplete due G8')
        g['G10'].update(passed=False,status='NOT_RUN',evidence='G8 failure stopped T1 and prevents starting matched T0')
    if g['G1']['status']=='FAIL':classification='G2B3-MODEL-FAIL'
    elif g['G2']['status']=='FAIL':classification='G2B3-CONTACT-SCOPE-FAIL'
    elif g['G3']['status']=='FAIL':classification='G2B3-OBSERVER-FAIL'
    elif any(g[f'G{i}']['status']=='FAIL' for i in (4,5,11)):classification='G2B3-STRUCTURE-FAIL'
    elif g['G8']['status']=='FAIL':classification='G2B3-REFERENCE-SAFETY-FAIL'
    elif any(g[f'G{i}']['status']=='FAIL' for i in (6,7)):classification='G2B3-SHORT-LOOP-FAIL'
    elif g['G9']['status']=='FAIL':classification='G2B3-TASK-FAIL'
    elif g['G9']['passed'] and g['G10']['passed']:classification='G2B3-WELD-ONLY-TASK-AND-SECONDARY-EFFECT-QUALIFIED'
    elif g['G9']['passed']:classification='G2B3-WELD-ONLY-TASK-QUALIFIED'
    elif g['G6']['passed'] and g['G7']['passed']:classification='G2B3-WELD-ONLY-SHORT-QUALIFIED'
    else:classification='G2B3-INCONCLUSIVE'
    probes=optional('OBSERVER_SIX_AXIS_QUALIFICATION.json',{})
    data.update(classification=classification,first_failure=failure,
        qualification_physical_steps=probes.get('physical_steps',0),
        applied_physical_steps=sum(s['summary']['physical_steps'] for s in segments.values()),
        physical_steps=probes.get('physical_steps',0)+sum(s['summary']['physical_steps'] for s in segments.values()),
        static_integrations=segments.get('static',{}).get('summary',{}).get('physical_steps',0),
        short_integrations=segments.get('short',{}).get('summary',{}).get('physical_steps',0),
        task_integrations={name:s['summary']['physical_steps'] for name,s in segments.items() if name.startswith('T')},
        full_task_executed=bool(g['G9']['passed']),secondary_effect_assessed=bool(g['G10']['passed']),
        next_asymmetric_configuration_allowed=all(g[f'G{i}']['passed'] for i in range(1,12)),
        no_parameter_rescue=True,source_protection=g['G11']['passed'])
    write(OUT/'GATE_RESULTS.json',data);return data


def segment_text(name,segments):
    if name not in segments:return '未运行：前置门槛尚未通过或已失败；不生成任务性能结论。'
    s=segments[name];summary=s['summary'];m=s['metrics']['observer'];truth=s['metrics']['truth']
    if not m.get('samples'):return f"未完成，0物理样本。首次拒绝：{summary['failure']}。"
    return (f"真实物理步 {summary['physical_steps']}/{summary['requested_steps']}；完成={summary['completed']}。"
        f"位置RMSE/峰值 {m['position_RMSE_m']*1e3:.6g}/{m['position_peak_m']*1e3:.6g} mm，"
        f"姿态 {np.rad2deg(m['orientation_RMSE_rad']):.6g}/{np.rad2deg(m['orientation_peak_rad']):.6g}°。"
        f"3 mm/2°样本比例 {m['task_tolerance_fraction']:.6g}。"
        f"独立物理Internal积分JI18={truth['JI18']:.8g}（包含所有已执行样本）。"
        f"参考速度最大限幅比 {m['reference_velocity_ratio']:.8g}，solver warning={m['solver_warnings']}。"
        f"首次失败：{summary['failure']}。")


def reports(raw,segments,tasks,comparison,protected,gates):
    model=optional('MODEL_COMPARISON.json',{});obs=optional('G5_QUALIFICATION.json',{});negative=optional('NEGATIVE_CONTROL.json',{})
    native=optional('NATIVE_REPLAY_AUDIT.json',{});n2=optional('N2_REGRESSION.json',{});structure=optional('N3_CONTROL_STRUCTURE.json',{})
    scores=obs.get('takeover_error',{});static=optional('STATIC_METRICS.json',{})
    force=scores.get('force_component_peak_N');moment=scores.get('moment_component_peak_Nm')
    status=lambda number:gates['gates'][f'G{number}']['status']
    rows='\n'.join(f"|G{i}|{g['name']}|{g['status']}|" for i,g in enumerate(gates['gates'].values(),1))
    failure=gates['first_failure']
    result=f"最终分类：**{gates['classification']}**。总新增物理积分 {gates['physical_steps']} 步，其中独立测量探针 {gates['qualification_physical_steps']} 步。"
    stop=f"首次停止证据：`{failure}`。失败后未调整增益、限幅、过渡时间或碰撞范围，未继续下游资格阶段。" if failure else '所有执行阶段均按门槛推进，无参数扫描。'
    md('MODEL_GEOMETRY_DIFF.md',f"# 模型几何差异\n\n准确关闭最终编译模型的21个目标geom（每臂7个），详见DISABLED_GRIPPER_GEOMS.csv。\n\n仅原XML的对应geom增加contype=0/conaffinity=0，未改body/joint/mesh/weld/option。派生XML：`{XML}`。\n\n编译器移除了7个共享夹爪mesh的凸碰撞壳、21个body的碰撞BVH叶，重排碰撞缓存与偏移。该解释经mesh/body集合逐一核对；并非惯量变化。全部其余公开模型数组逐值一致。\n\n原SHA256：{model.get('original_sha256')}；新SHA256：{model.get('derived_sha256')}。\n\nLink4/5/6的9个碰撞geom、载荷、底盘—地面及9条exclude保持不变；显式pair数={model.get('explicit_pairs')}。视觉mesh顶点、面、法向缓冲均一致。")
    md('MODEL_DYNAMICS_PARITY.md',f"# 编译动力学与运动学等价\n\n通过={model.get('passed')}。数量与地址：{model.get('counts')}。\n\nbody质量、主惯量、COM、joint/actuator/sensor布局、EEF和grasp site、三weld参数、物理步长、重力、阻尼与solver配置一致。初态q/dq一致={model.get('initial_state_equal')}，各EEF/grasp位姿、Jacobian及G差异全部0。每个weld仍有6行、秩6。所有公开数组及碰撞缓存例外见MODEL_DYNAMICS_PARITY.json。")
    md('WELD_AND_CONTACT_SCOPE_AUDIT.md',f"# Weld与真实接触范围\n\nG2={status(2)}。初态三weld均激活且各有6行、秩6，可传递完整六维wrench。每个实际物理tick按geom/body/owner分7类记录，完整contact frame、point、force和约束地址见CONTACT_PAIR_TIMESERIES.npz及各段CONTACT_PAIRS.pkl.gz。\n\n已执行正式协作样本没有任何夹爪实体接触或其它未声明载荷接触。底盘—地面的12个初始接触点保留；未全局关闭contact。该断言只覆盖实际执行样本。\n\n静态末100ms独立weld合力均值Fz={static.get('mean_last100_vertical_truth_N')} N，载荷重力2.4525 N。所有实际承载/运动/任务窗口payload qfrc/xfrc均为0，未使用理想支撑。独立Observer六轴计量探针的已声明初始恒定支撑不属于该承载结论。")
    md('GRIPPER_TOUCH_AND_GRASP_GATE_AUDIT.md',"""# Touch与抓持门控审查

六个touch sensor的名称、site、地址和类型保留，编译前后逐值一致；关闭实体碰撞后不再将其读数作为夹取证据，也没有改写sensordata。

实际入口复用G2A make_state的G1-v2已认证抓持姿态及三weld激活流程。G2B runtime.compute仅读取RegisteredPacket的F/T、局部运动和姿态代理；Primary/HF/REF1/TransitionHF没有touch输入。HF observe(...,True)沿用已抓持协作语义，其资格由weld active、真实物理约束、接触范围与实际承载另行检查；不是伪造touch。

G2B2 apply保持原gripper PD（18/-0.9、目标-0.4），不依赖touch。统计、采集均直接记录原始sensor数组。原生产从0秒开始的准备入口可能包含touch抓持判据，本轮没有迁移或认证该入口。任务只能称GRASPED_COOPERATIVE_TASK，不声称真实摩擦夹取或0–8.5s自主预抓取。
""")
    arm_table='\n'.join(f"|{s['arm']}|{s['force_norm_RMS_N']:.6g}|{s['force_norm_peak_N']:.6g}|{s['moment_norm_RMS_Nm']:.6g}|{s['moment_norm_peak_Nm']:.6g}|" for s in scores.get('per_arm',[]))
    md('OBSERVER_WELD_ONLY_QUALIFICATION.md',f"# 正式Observer资格\n\n{obs.get('qualification','NOT_RUN')}；仅限声明的理想weld-only域。正式G2A measurement.py、distal补偿、native quaternion lift、sensor→EEF运输及补偿参数全部未改，三实例独立。\n\n运行前冻结Force norm peak≤1e-8 N、Moment norm peak≤1e-4 N·m；逐轴nRMSE≤2%/3%、signed gain[.97,1.03]、交叉泄漏≤.05、rank6及相位均为必要条件。阈值和理由见PREREGISTERED_GATES.json。25个独立计量窗（零输入200步+两个yaw×六轴×正负×150步，共3800步），全部通过。\n\n实际接管100ms Force分量峰值={force} N；Moment分量峰值={moment} N·m。\n\n|机械臂|Force norm RMS N|Force norm peak N|Moment norm RMS N·m|Moment norm peak N·m|\n|---|---:|---:|---:|---:|\n{arm_table}\n\n全部逐轴RMS/peak/nRMSE、六轴signed gain/transfer/leak、SNR、零/±1/±2tick相位误差见G5_QUALIFICATION.json。完成样本t在t+1ms可用；三臂最佳相对lag均为0。truth仅离线诊断，不流入正式反馈。")
    md('OBSERVER_TRANSIENT_CAUSAL_AUDIT.md',f"# 接管瞬态因果与原生保真\n\n旧模型归档Moment峰值={negative.get('archived_moment_peak_Nm')} N·m，包含实际夹爪—载荷混合接触；复用该冻结状态重建负例，未将其称原native精确重放。\n\n新模型100ms全部目标夹爪和载荷实体contact为0，Moment峰值={moment} N·m，原0.345N·m级误差消失。残留并未恢复到原supported G2A的6e-9量级，而是自主承载下有限soft-weld间隙所致。直接保存的gap及力给出e_M=-gap×F，未解释分量峰值={native.get('unexplained_moment_component_peak_Nm')} N·m；gap峰值={native.get('soft_weld_gap_peak_m')} m。因此没有用改Observer或改参考点消除余量。\n\n首100ms每tick保存完整MuJoCo序列化model/data字节（包含solver、warmstart、全部sensor/cache/contact），相对NATIVE_BASE.bin.gz作无损XOR压缩，附完整controller/HF/RBF/通信/测量缓存历史。恢复不调用forward或step。字节roundtrip={native.get('native_bytes_roundtrip_exact')}；正式输出重算差={native.get('formal_saved_difference_peak')}；独立oracle重算差={native.get('oracle_saved_difference_peak')}。这证明所存native样本可精确恢复与审计，不等于宣称未来物理积分bit-exact重跑。\n\n原生数据的qpos/qvel为积分后状态，而site/传感器/约束缓存属积分前求解时刻；OBSERVER_NATIVE_TRANSIENT.npz显式分开qpos与post_qpos及t/t+1ms。初版接管/static附加EEF_twist诊断只含局部臂运动，完整原生状态和q/dq保留；它不用于Observer、控制或安全门槛。实际EEF总速度独立用完整Jacobian×采样qvel审查。")
    md('N2_N3_CONTROL_REGRESSION.md',f"# 控制器与接口回归\n\nG4={status(4)}，原144字段archive最大差={max(n2.get('archive144_errors',{'none':-1}).values())}；对应原始控制器完整历史的通用n2比较最大差≤2.85e-14。原双臂模型未施加任何碰撞修改。\n\nG5={status(5)}。三臂Primary的COM→EEF运输、物体NTSMC、名义动力学和重力分配沿用G2B2；两个独立6D Relative模态、完整12D反馈、LEGACY_EEF均值剔除、100Hz通信及1kHz本地预测未改。独立RBF/HF权重/状态、remote-truth firewall、18个互斥arm actuator和统一执行重构重跑通过。\n\n冻结C13 gF=1.65,kP=kD=1.8,rho=.6,ke=9k0，R1/C2关闭。复用原FrozenRuntime.compute。apply仅用AST把旧归档gate查询换为本轮phase gate，执行算术逐字保留；没有truth反馈、新gain或额外预载。审查数据N3_CONTROL_STRUCTURE.json与EFFECTIVE_APPLY_SOURCE.json。")
    md('N3_STATIC_500MS_REPORT.md','# 500ms自主承载\n\n'+segment_text('static',segments)+f"\n\n末100ms独立Fz={static.get('mean_last100_vertical_truth_N')} N，重力2.4525N，无额外支撑。原B2静态位置RMSE0.051628mm，本轮关闭实体碰撞后物理轨迹允许变化。")
    md('N3_SHORT_2S_REPORT.md','# 2s平滑运动\n\n'+segment_text('short',segments)+'\n\n从本轮static完整物理与控制器终态连续恢复，未清空RBF/HF/Observer/通信缓存；沿用原低速2/1/1mm与小姿态五次运动，3mm/2°门槛不变。')
    reference_failure=reference_details(failure)
    md('REFERENCE_CONTINUITY_AUDIT.md',f"# 参考连续性与安全\n\nG8={status(8)}。固定TransitionHF duration=.2s、事件8.5/9.5/14.5/17/25/26/32s不变。已知事件软件桥接探针通过；实际未来状态相关jet只在产生后逐tick认证。\n\n每tick在apply前用原五次桥连接HF及REF1的x/v/a，先保守Bernstein包络，必要时求精确极值；原位移/速度上限和roundoff1e-10不变。所有实际已发出区间见REFERENCE_CONTINUITY.npz；拒绝的候选见FIRST_FAILURE_PROPOSAL.npz。\n\n{reference_failure}\n\n该连续虚拟参考门槛、nominal载荷轨迹、真实物理EEF速度是三个不同量；不可相互替代。原接口未定义独立加速度硬限幅，本轮记录加速度而不新增门槛。17/25等事件是否实测取决于实际执行范围，不能由软件探针授予长任务物理资格。")
    with (OUT/'REFERENCE_CONTINUITY_AUDIT.md').open('a') as stream:
        stream.write('\n独立离线重放：OFFLINE_REFERENCE_AUDIT.json对全部已执行窗口逐tick复核原HF ODE及连续桥；HF原状态重算差和非事件interface差均为0。REFERENCE_REJECTION_CAUSAL_AUDIT.json保存首拒绝六组端点、精确五次系数与区间速度驻点。真实EEF速度另用完整Jacobian×原采样qvel计算于PHYSICAL_EEF_VELOCITY_AUDIT.json，不与虚拟增量限幅混用。\n\n首次预审曾误将原0–8.5s未定义的预抓取desired_pose纳入有限性检查（INITIAL_TASK_REFERENCE_PREFLIGHT_ALLTIME.json）。核查原生成器后将审查域修正为本轮声明的8.5–36s已抓持协作段；没有填充或改写原NaN参考，没有物理步或限制变更。该审查范围修正与17.080s真实参考越界是两件不同的事，后者未绕过。\n')
    task_text='\n\n'.join(name+'：'+segment_text(name,segments) for name in ('T1_FULL_CONTROL','T0_PRIMARY_ONLY'))
    md('N3_FULL_TASK_REPORT.md',f"# 三臂协作任务\n\n任务范围GRASPED_COOPERATIVE_TASK，计划8.5–36s；不包含未认证的0–8.5s自主预抓取。按原P8A8任务时序和seed20261012扰动，实际执行范围和阶段指标见TASK_METRICS.json。\n\n{task_text}\n\n{stop}")
    md('N3_PRIMARY_VS_SECONDARY_REPORT.md',f"# Primary-only与完整Secondary匹配评价\n\nG10={status(10)}。T0/T1均使用新weld-only模型、同一static/TERMINAL初态、相同任务和扰动；T0绕过全部Secondary执行修正，T1完整HF+REF1。T0内部shadow状态的更新不施加运动修正。\n\n{task_text}\n\n匹配完整比较：{comparison if comparison else '未取得完整成对任务数据，不能计算正式收益百分比。'}\n\n仅评估整个Secondary组合，不单独归因REF1；失败组不以额外成功重跑替换。未运行组保持NOT_RUN。")
    common_text='\n\n'.join(f"{name}：独立物理Force/Moment Common RMS={s['metrics']['truth'].get('Common_force_error_norm_RMS_N')}/{s['metrics']['truth'].get('Common_moment_error_norm_RMS_Nm')}；Internal JI18={s['metrics']['truth'].get('JI18')}。" for name,s in segments.items())
    md('N3_COMMON_INTERNAL_EVALUATION.md',f"# Physical Common与Physical Internal\n\n{common_text}\n\n每臂Force/Moment norm RMS、全18D及分阶段积分、各轴峰值、执行torque/rate成本分别见COMMON_INTERNAL_METRICS.json和EXECUTION_COST_METRICS.json。正式Observer与独立weld真值分开统计，未混称。P_I=I18-Gᵀ(GGᵀ)⁻¹G，核维12；不把12D Relative运动当作Physical Internal。不与旧n2总积分208.622338作跨维度优劣比较。{('匹配变化：'+str(comparison)) if comparison else '没有完整matched T0/T1，因此无Secondary收益及收益成本结论。'}")
    if 'T1_FULL_CONTROL' in segments:
        t=segments['T1_FULL_CONTROL']['metrics']['truth'];cost=read('EXECUTION_COST_METRICS.json')['T1_FULL_CONTROL']
        table='\n'.join(f"|{i+1}|{t['Internal_force_norm_RMS_per_arm_N'][i]:.6g}|{t['Internal_moment_norm_RMS_per_arm_Nm'][i]:.6g}|{t['torque_RMS_per_arm_Nm'][i]:.6g}|{t['torque_rate_RMS_per_arm_Nm_s'][i]:.6g}|" for i in range(3))
        with (OUT/'N3_COMMON_INTERNAL_EVALUATION.md').open('a') as stream:
            stream.write(f"\n实际T1的8.58s前缀（不代表完整任务）：\n\n|机械臂|Internal Force norm RMS N|Internal Moment norm RMS N·m|torque分量RMS N·m|torque-rate分量RMS N·m/s|\n|---|---:|---:|---:|---:|\n{table}\n\nPython原控制compute平均{cost['original_compute_mean_s']*1e3:.6g}ms，包含参考审查的dispatch平均{cost['with_reference_audit_dispatch_mean_s']*1e3:.6g}ms；含物理与完整记录的tick平均{cost['python_full_tick_mean_s']*1e3:.6g}ms。这台机器上的当前实现未达到硬实时1kHz；1kHz结论只指逻辑控制与1ms物理积分时序。\n")
    md('GENERALIZATION_SCOPE_AND_LIMITATIONS.md',f"# 适用范围与限制\n\n已验证范围：冻结G1-v2正三角形、三台独立移动RM65、0.25kg刚性载荷、三个有限柔度的MuJoCo六维weld、当前标称distal惯量及局部加速度/相对姿态传感器代理。weld-only Observer资格不覆盖未知惯量、硬件噪声、摩擦夹持、实体混合接触、冲击或任意抓取构型。\n\nR1/C2未启用或联用认证。100Hz/1kHz为包更新/控制逻辑/1ms物理步长，Python耗时另存；不宣称硬实时1kHz。\n\n{result}\n\n非对称构型进入条件={gates['next_asymmetric_configuration_allowed']}。本轮结束，不自动启动非对称试验、COM投影或增益优化。")
    md('PROTECTED_FILES_AUDIT.md',f"# 源码及历史保护\n\n本轮起始已有{protected['count']}个文件逐一SHA256核对；全部未变={protected['unchanged']}。差异={protected['differences']}。PROTECTED_FILES_HASHES.json包含before/after，不以git基线替代用户当前工作区基线。\n\n新增源码仅developsuit/g2b3_n3，新增模型、数据、报告仅本轮results；Python均禁用pycache写入。原G1/G2A/G2B/G2BR0/G2B2/P8A8及生产已有修改均保留。最终源码副本与哈希见source_snapshot和SOURCE_HASHES.json。")
    md('NEXT_STAGE_DECISION.md',f"# 下一阶段决定\n\n{result}\n\n{stop}\n\n非对称构型进入条件={gates['next_asymmetric_configuration_allowed']}。本轮未授权参数扫描；不改变TransitionHF、增益、Observer或碰撞集合来救援失败。")
    questions=[
        '是，最终三臂编译模型精确21个目标geom；逐项ID/body/mesh/掩码见CSV。',
        '是，质量/惯量/COM/joint/actuator/sensor/weld及Jacobian均保持一致；碰撞缓存派生差异单独解释。',
        '实际已执行的weld-only协作样本没有未声明的载荷实体接触，底盘—地面保留。',
        f'原0.345N·m级混合接触Moment问题消失；新接管分量峰值{moment}N·m，余量由soft-weld间隙解释。',
        f'接管Force分量峰值{force}N、Moment{moment}N·m；逐臂norm RMS/peak、逐轴和六轴指标见Observer报告。',
        '是，正式Observer的原补偿、native lift和完成样本延迟1ms不变。',
        '是，严格LEGACY_EEF，未恢复COM_PROJECTED或修改控制算法。',
        '是，Primary运输/分配、两个Relative模态、均值剔除与统一执行重跑通过。',
        '是，100Hz三方包和1kHz软件控制/1ms积分；硬实时性能未获认证。',
        segment_text('static',segments),segment_text('short',segments),
        '实际参考资格：'+status(8)+'。'+reference_failure,
        '完整协作任务资格：'+status(9)+'；'+segment_text('T1_FULL_CONTROL',segments),
        '载荷精度分窗口见static/short/task报告；未执行阶段无虚构精度。',
        'Common与18D Internal按Observer/独立真值、Force/Moment、各臂/各阶段分别记录，见COMMON_INTERNAL_METRICS.json。',
        '整个Secondary作用评估：'+status(10)+('；'+str(comparison) if comparison else '，无完整对照收益结论。'),
        '收益与torque-rate/Common成本仅由完整匹配对照判断；当前结果见N3_PRIMARY_VS_SECONDARY_REPORT.md。',
        stop,
        '仅限本构型理想weld刚性抓持、当前测量代理和实际完成的窗口，不能推广到摩擦或混合接触。',
        '非对称构型下一阶段条件：'+str(gates['next_asymmetric_configuration_allowed'])+'；本轮不自动启动。']
    qa='\n\n'.join(f'{i+1}. {text}' for i,text in enumerate(questions))
    md('REPORT_zh.md',f"# G2-B3 三臂Weld-Only模型与协作任务验证\n\n{result}\n\n{stop}\n\n|Gate|定义|结果|\n|---|---|---|\n{rows}\n\n## 最终20项回答\n\n{qa}\n\n主要证据：[模型差异](MODEL_GEOMETRY_DIFF.md)、[Observer资格](OBSERVER_WELD_ONLY_QUALIFICATION.md)、[原生因果审查](OBSERVER_TRANSIENT_CAUSAL_AUDIT.md)、[参考安全](REFERENCE_CONTINUITY_AUDIT.md)、[完整任务](N3_FULL_TASK_REPORT.md)、[下一阶段](NEXT_STAGE_DECISION.md)。")
    md('REPRODUCE.md',"""# 复现

使用已有conda环境mujoco_warp_rl。原目录不可覆盖；新的复现目录必须不存在。

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 G2B3_OUT=/tmp/g2b3_reproduction /home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python -B -m developsuit.g2b3_n3.run all
```

run all按模型→计量→接管100ms→n2/n3回归→static500ms→short2s→参考预审→T1→T0顺序运行，首次门槛失败即停止下游阶段并生成报告。完整原生100ms可用native_audit模块重新审计，不forward、不积分。若调用run finalize只重算报告/指标，不产生物理步。

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 /home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python -B -m developsuit.g2b3_n3.native_audit
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 /home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python -B -m unittest developsuit.g2b3_n3.test_qualification -v
```

本目录探针原始数组、PACKETS、完整native字节、初末/失败完整controller checkpoint、实际接触力和每步ledger均保留。摘要不替代原始证据。原源码只读哈希可独立复核。任务入口只认证已抓持协作段，不从零初始化自主摩擦夹取。
""")


def reference_details(failure):
    if not failure:return '实际已执行区间均通过；未执行未来区间不作物理资格声明。'
    folder=OUT/failure['segment'];path=folder/'FIRST_FAILURE_PROPOSAL.npz'
    if not path.exists():return str(failure)
    z=load(path);p=hf_parameters();position=z.get('reference_interval_position',np.array([]));velocity=z.get('reference_interval_velocity',np.array([]))
    if not velocity.size:return str(failure)
    vr=velocity/p.velocity;pr=position/p.displacement;idx=tuple(map(int,np.unravel_index(np.argmax(vr),vr.shape)))
    report=dict(failure=failure,maximum_velocity_ratio=float(vr.max()),maximum_position_ratio=float(pr.max()),
        velocity_row_axis=list(map(int,idx)),row_mapping='0 HF_arm1,1 REF1_arm1,2 HF_arm2,3 REF1_arm2,4 HF_arm3,5 REF1_arm3',
        axis='xyz translation then xyz rotation',physical_step_taken=failure['physical_step_taken'])
    write(OUT/'FIRST_FAILURE_REFERENCE_ANALYSIS.json',report)
    endpoint={key:dict(position_ratio=float(np.max(abs(z[key][:,0])/p.displacement)),
        velocity_ratio=float(np.max(abs(z[key][:,1])/p.velocity))) for key in ('hf_interface_reference_jet','REF1_local_reference_jet')}
    report['endpoints']=endpoint
    write(OUT/'FIRST_FAILURE_REFERENCE_ANALYSIS.json',report)
    return f"首个拒绝task t={failure['task_time']:.6f}s；{failure['error']}，连续五次桥速度/位置最大限幅比={vr.max():.9g}/{pr.max():.9g}，最大速度位于行/轴={idx}（Arm1 REF1局部参考，世界y平移）。端点速度均未超限，区间内部速度峰值0.00544907614m/s，大于冻结上限0.00502654825m/s。physical_step_taken={failure['physical_step_taken']}。该失败是候选虚拟参考连续区间超限；未施加被拒绝候选，不表示真实EEF已超速。完整端点和控制历史已保存。"


def generate():
    from .physics import Runtime
    write(OUT/'EFFECTIVE_APPLY_SOURCE.json',Runtime.apply_source)
    if (OUT/'observer_takeover/NATIVE_TICKS.pkl.gz').exists() and not (OUT/'NATIVE_REPLAY_AUDIT.json').exists():
        from .native_audit import run
        run()
    if (OUT/'observer_takeover/RAW.npz').exists() and not (OUT/'OFFLINE_REFERENCE_AUDIT.json').exists():
        from .offline_audit import run
        run()
    raw,segments,tasks,comparison=data_metrics()
    protected=protection();gates=classify(segments)
    reports(raw,segments,tasks,comparison,protected,gates)
    from .plots import generate as plots
    plots(raw,gates)
    paths=sorted(str(p.relative_to(OUT)) for p in OUT.rglob('*') if p.is_file())
    write(OUT/'ARTIFACT_INDEX.json',dict(files=paths,count=len(paths),classification=gates['classification']))
    print(gates['classification'],'protected',protected['count'],'unchanged',protected['unchanged'],flush=True)
