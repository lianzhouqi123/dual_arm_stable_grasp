"""Chinese finite-tuning report and genuine matched held-out comparison."""
import json
from pathlib import Path
import shutil

import numpy as np

from .communication_review import audit_archive
from .composite_metrics import Inputs, analyze_run, sha, METRICS, ROOT
from .composite_reports import write_json, write_csv, table_md, CONVENTIONS

FIELDS=[('配置/方法','name'),('数据状态','status'),('位置RMS(mm)','position_rms_mm'),('位置峰值(mm)','position_peak_mm'),
    ('姿态RMS(deg)','orientation_rms_deg'),('姿态峰值(deg)','orientation_peak_deg'),('Internal Force RMS(N)','internal_force_rms_N'),
    ('Internal Moment RMS(Nm)','internal_moment_rms_Nm'),('Torque-rate RMS(Nm/s)','torque_rate_rms_Nm_s'),
    ('最大实际力矩(Nm)','max_applied_torque_Nm'),('最大力矩率(Nm/s)','max_torque_rate_Nm_s'),('满足3mm/2deg','meets_targets')]


def annotate(row,name):
    return dict(row,name=name,meets_targets=bool(row['status']=='PASS' and row['position_peak_mm']<=3 and row['orientation_peak_deg']<=2))


def matched(results,inputs):
    usable=[r for r in results if r.row['status']=='PASS'];checks={}
    if not usable:return dict(status='NOT_AVAILABLE')
    first=usable[0];initial=inputs.npz(first.paths['raw'],('qpos','qvel'))
    for r in usable:
        z=inputs.npz(r.paths['raw'],('qpos','qvel'))
        checks[r.row.get('candidate',r.row['variant'])]=dict(
            model_identical=sha(inputs.track(first.paths['model']))==sha(inputs.track(r.paths['model'])),
            initial_qpos_equal=np.array_equal(initial['qpos'][0],z['qpos'][0]),
            initial_qvel_equal=np.array_equal(initial['qvel'][0],z['qvel'][0]),
            task_reference_equal=np.allclose(first.curves['desired_payload_COM_world'],r.curves['desired_payload_COM_world'],rtol=0,atol=1e-12),
            window_equal=np.array_equal(first.curves['time_s'],r.curves['time_s']),
            actual_base_input_equal=np.array_equal(first.curves['actual_mount_generalized_force'],r.curves['actual_mount_generalized_force']),
            noise_reference_equal=np.array_equal(first.curves['base_disturbance'],r.curves['base_disturbance']))
    return dict(status='PASS' if len(usable)==len(results) and all(all(v.values()) for v in checks.values()) else 'FAIL',checks=checks)


def report(out,plan):
    from .carriero_tuning import collect
    chosen=json.loads((out/'SELECTION_FROZEN.json').read_text());selected=chosen['selected']
    selected_parameters=next(c for c in plan['candidates'] if c['id']==selected)
    candidates=collect(out,plan);validation=collect(out,plan,True)
    inputs=Inputs();history=Path(plan['historical_archive'])
    original=[analyze_run('comparison',method,history,inputs) for method in ('Proposed','Liu')]
    original_carriero=candidates[0]
    selected_result=next(r for r in candidates if r.row['candidate']==selected)
    training_formal=original+[selected_result]
    tables=dict(candidates=[annotate(r.row,r.row['candidate']) for r in candidates],
        selection_comparison=[annotate(r.row,'CoMLA' if r.row['variant']=='Proposed' else 'Carriero '+selected if r is selected_result else r.row['method']) for r in training_formal],
        independent_validation=[annotate(r.row,'CoMLA' if r.row['variant']=='Proposed' else 'Carriero '+r.row['candidate'] if r.row['variant']=='Carriero' else 'Liu') for r in validation])
    heldout=[row for row in tables['independent_validation'] if row['variant']!='Carriero' or row['candidate']==selected]
    heldout.sort(key=lambda row:('Proposed','Liu','Carriero').index(row['variant']))
    tables['formal_external_comparison']=heldout
    for name,rows in tables.items():
        write_csv(out/'tables'/(name+'.csv'),rows,FIELDS);write_json(out/'tables'/(name+'.json'),rows)
    match=dict(selection_sequence=matched(candidates+original,inputs),independent_sequence=matched(validation,inputs))
    seed0=candidates[0].curves['base_disturbance'];seed1=validation[0].curves.get('base_disturbance')
    independent=seed1 is not None and seed0.shape==seed1.shape and not np.array_equal(seed0,seed1)
    match['independent_disturbances_differ']=bool(independent)
    write_json(out/'diagnostics/matched_task_initial_input_audit.json',match)
    runtime={}
    for source in sorted((out/'runs').glob('*')):
        for p in sorted((source/'audit').glob('*_runtime_law_and_information_audit.json')):
            runtime[source.name+'/'+p.stem]=json.loads(p.read_text())
    original_parameters=inputs.json(history/'config/Proposed_frozen_parameters.json')
    original_liu=inputs.json(history/'configs/LIU.json')
    parameter_checks={}
    for source in sorted((out/'runs').glob('*')):
        parameter_checks[source.name]=dict(CoMLA_frozen_parameters_identical=inputs.json(source/'config/Proposed_frozen_parameters.json')==original_parameters,
            Liu_parameters_identical=inputs.json(source/'configs/LIU.json')==original_liu)
    write_json(out/'diagnostics/CoMLA_Liu_parameters_unchanged.json',parameter_checks)
    all_rows=tables['candidates']+tables['independent_validation']
    status='PASS' if all(r['status']=='PASS' for r in all_rows) and all(v['status']=='PASS' for v in runtime.values()) and all(all(v.values()) for v in parameter_checks.values()) and independent and all(match[k]['status']=='PASS' for k in ('selection_sequence','independent_sequence')) else 'FAIL'
    valid_selected=next(r for r in tables['independent_validation'] if r['candidate']==selected and r['variant']=='Carriero')
    validation_summary=dict(status=status,meaning='Numerical/data/communication validity; tracking requirements are separate.',
        selection_targets_met=chosen['targets_met_on_selection_sequence'],selected=selected,
        independent_validation_targets_met=valid_selected['meets_targets'],
        selection_plan_sha256=sha(out/'STUDY_PLAN_FROZEN.json'),selection_frozen_sha256=sha(out/'SELECTION_FROZEN.json'),
        unique_Carriero_configurations=5,training_seed=plan['training_seed'],validation_seed=plan['validation_seed'],
        matched_checks=match,runtime_audits={k:v['status'] for k,v in runtime.items()},no_validation_reselection=True)
    validation_summary['CoMLA_Liu_parameters_unchanged']=parameter_checks
    write_json(out/'report/validation_summary.json',validation_summary)
    lines=['# CoMLA 第五章外部对比：低频通信审查与Carriero有限整定','',
        '## 1. 三种方法的通信与执行条件','',
        (out/'audit/communication_review.md').read_text().replace('# 第一阶段：只读通信审查','### 第一阶段：只读通信审查',1),'',
        '本轮没有修改任何正式控制器文件或历史归档。新增内容仅为研究运行入口、隔离进程内的Carriero参数注入、只读仪表和报告。'
        '原始C0、CoMLA与Liu训练序列结果来自已验证的20261108真实闭环RAW；新增四组候选和独立序列由MuJoCo真实从零运行。所有失败尝试和不达标组均保留。',
        '', '原正式归档每方法记录16500次本地调用，每方向1650次发送（双向3300次发送、3300次接收）。CoMLA包年龄0–9ms；Liu/Carriero包年龄1–10ms，启动首帧尚无peer时的−1是哨兵值。'
        'Liu的Eq9及Carriero邻臂wrench估计由实际接收包逐帧重建，最大残差均为0；这验证的是实际缓存路径，不只检查声明频率。',
        '', '源码定位：CoMLA `local_fullband_admittance_fast.py::_publish/step`、`comm100_interface.py::CausalEEFPacketSmoother`；'
        'Liu `published_baselines_v2/liu_adapted/controller.py::step`、`published_baselines_v2/communication.py::CausalBus`；'
        'Carriero `published_baselines_v4/carriero_2025/controller.py::CausalBus/Estimator/Node/VelocityPI`；'
        '本地采集/记录 `demo/_comparison/engine.py::Measurements` 与 `demo/_ch5_3/recording.py::worker`。完整相对路径与SHA256见冻结计划core_sources。',
        '', '初始化信息也予以区分：三者共享模型、预抓取和任务标定；Liu名义规划器还使用8.5s接管时的两臂根位姿和关节初态，之后不从邻臂实时状态刷新该规划。'
        '这是一次初始化/离线规划信息共享，不能表述为只靠各臂独自初态生成整条双臂计划；不属于1kHz邻臂在线反馈，也不含未来实际状态。'
        '在线频率与缓存核验覆盖8.5–25s的完整16500次控制调用。',
        '', '## 2. Carriero实际控制律与有效参数','',
        '当前平台实现为接触wrench分布式估计、完整六维Internal投影、一阶参考导纳、局部运动学逆和名义动力学速度PI。各臂根据自身EEF与固定抓持标定重建几何；没有高频读取邻臂实际位姿。核心代码是 `developsuit/published_baselines_v4/carriero_2025/controller.py`，通信与控制源码在各运行的 `source_snapshot/` 中冻结。',
        '', '```text',
        'h_i = official_observer_i - minimum_norm_gravity_component_i',
        'hhat_peer[k] = hhat_peer[k-1] + dt*k0*(received_cached_wrench - hhat_peer[k-1])',
        'P_I,i = I - G_i.T solve(G_i G_i.T, G_i)',
        'hI_i = [P_I,i stack_by_arm(h_i,hhat_peer)]_i',
        'Q_i = A(xr_i).T hI_i',
        'vr_i = vd_i + KD^-1 (KP (xd_i-xr_i) - Q_i)',
        'xr_i[k+1] = xr_i[k] + dt*vr_i; Vref_i=A(xr_i) vr_i',
        'qdot_cmd_i = Jq_i^-1 (Vref_i - Jbase_i*root_twist_i)',
        'evi = qdot_cmd_i - qdot_actual_i',
        'integral_tau_i += dt*Mqq_i*ki*evi',
        'tau_i = hq_i + Mqq_i*kv*evi + integral_tau_i',
        '```','',
        '`x`为平移加局部空间旋转向量，`A`包含SO(3)左Jacobian，保持功率对偶。这里的KP是参考导纳恢复刚度，作用于xd−xr；'
        '并非实际EEF位置误差P反馈。实际xr−x字段只作诊断，不能把增大KP表述为新增实际EEF位置反馈。代码没有参考加速度前馈到该速度PI，未为整定添加该项。',
        '', '控制器内部P_I,i由本臂重建的body-origin抓持几何构造，源wrench扣除名义重力；正式评价则对独立正式Observer的未减期望Internal数据，以实际COM和当前EEF统一投影。'
        '表中Physical Internal不是直接抄取Carriero内部hI_i、估计误差或重力补偿残差。',
        '',
        '| 参数 | 原始数值 | 作用/单位 |',
        '|---|---|---|',
        '| k0 | 200 | s⁻¹；接收缓存wrench的估计收敛率，本轮固定 |',
        '| KP | [1700,1500,1500,82.28,72.6,72.6] | 前三N/m、后三Nm/rad；参考导纳恢复刚度 |',
        '| KD | [600,700,1000,29.04,33.88,48.4] | 前三Ns/m、后三Nms/rad；阻尼/力到参考速度的逆增益 |',
        '| kv | 40 s⁻¹ | 本臂名义M加权速度PI比例系数 |',
        '| ki | 400 s⁻² | 本臂名义M加权速度PI积分系数 |',
        '| tracking_rad_s | 20（历史元数据） | Node/VelocityPI未读取，改此字段不会改变控制结果 |',
        '| 通信/本地周期 | 10ms/1ms；传输1ms | 原CausalBus硬编码生效，不由同名参数JSON自动改动 |',
        '',
        'PI候选取kv=2ωn、ki=ωn²：仅在冻结名义惯量的局部速度伺服近似下对应临界阻尼二阶尺度，不等于宣称整个闭链实际带宽就是ωn。'
        '选择20/40/80rad/s是覆盖原3.18Hz、6.37Hz、12.73Hz尺度与10Hz基座扰动截止频率；不是从CoMLA结果反推。'
        'KP乘4、KD乘2使KP/KD恢复率乘2、静态柔顺性减为1/4、wrench到参考速度增益减半。',
        '', '## 3. 事先冻结的候选与选择规则','',
        f"计划在任何新增候选运行前冻结于 `{out/'STUDY_PLAN_FROZEN.json'}`，时间为{plan['created_utc']}；训练seed={plan['training_seed']}，独立seed={plan['validation_seed']}。",
        '', '| 候选 | ωn(rad/s) | kv(s⁻¹) | ki(s⁻²) | KP倍数 | KD倍数 |', '|---|---|---|---|---|---|']
    for c in plan['candidates']:
        lines.append(f"| {c['id']} | {c['wn_rad_s']:g} | {c['servo']['kv_per_s']:g} | {c['servo']['ki_per_s2']:g} | {c['upper_KP_scale']:g} | {c['upper_KD_scale']:g} |")
    lines.extend(['', '优先要求完整有效运行且位置峰值≤3mm、姿态峰值≤2deg。合格组中最小化 '
        '`S=(Force/Force_C0 + Moment/Moment_C0 + torque_rate/torque_rate_C0)/3`；三项等权、仅以原始Carriero归一化。'
        '若无组合格，选择 `max(position_peak/3,orientation_peak/2)` 最小者，再按S、配置编号打破并列；明确标记未达目标。'
        '规则不读取CoMLA性能。独立序列只用于验证，不得据此更换候选、扩展网格或调整阈值。',
        '', '完整参数向量见 `STUDY_PLAN_FROZEN.json` 与每个运行的 `config/STUDY_EFFECTIVE_PARAMETERS.json`；运行时PI和导纳方程逐次重算核对见 `*_runtime_law_and_information_audit.json`。',
        '', '原准备器的 `config/METHOD_PROVENANCE.json` 和 `audit/baseline_fidelity_and_adaptation.md` 保留默认基线来源及40/400历史说明；'
        '**本研究覆盖后的实际Carriero参数以configs/CARRIERO.json、STUDY_EFFECTIVE_PARAMETERS.json及Carriero_effective_runtime_gains.json为准**。'
        '只改变tracking_rad_s、JSON中的通信周期字段或默认来源文字均不会改变实际控制，不能据这些元数据认证增益生效。',
        '', '### 候选结果：同一训练扰动序列','',table_md(tables['candidates'],FIELDS),
        '', '## 4. 选择依据与独立扰动验证','',
        f"所选配置为 **{selected}**，选择序列是否存在同时满足两项峰值要求的候选：**{chosen['targets_met_on_selection_sequence']}**。"
        f"选择在{chosen['frozen_utc']}冻结，然后才生成/运行独立验证序列。独立验证中所选配置满足双峰值要求：**{valid_selected['meets_targets']}**。",
        '',table_md(chosen['ranking'],[('候选','candidate'),('满足峰值要求','meets_targets'),('最大违约比','violation_ratio'),('等权Internal/执行成本得分','secondary_score')]),
        '', '独立验证同时保留原始Carriero C0，以及参数保持原样的CoMLA和Liu；随机过程参数与8s窗口不变，仅随机序列独立。',
        '', table_md(tables['independent_validation'],FIELDS),
        '', '## 5. 正式外部对比表','',
        '以下采用未用于选择参数的独立扰动序列。三方法模型、预抓取初态、名义参考和实际注入广义力逐项匹配；双方延迟/缓存差异按各自原实现保留。',
        '', table_md(tables['formal_external_comparison'],FIELDS),
        '', '选择序列上的对应对比也完整保留，属于已用于调参的成绩，不作为独立泛化证据：','',table_md(tables['selection_comparison'],FIELDS),
        '', '## 6. 可直接用于论文V-C的配置说明与客观分析','',
        '外部对比采用同一双移动机械臂与刚性载荷模型。三方法从0s物理预抓取，8.5s接管，9.5–14.5s抬升，17–25s同时执行半径25mm、周期2s的YZ圆轨迹和独立基座六轴滤波白噪声扰动。'
        '噪声为10Hz二阶因果Butterworth低通、平移目标STD10mm、旋转目标STD[0.004,0.004,0.005]rad，首尾各0.5s五次包络并3σ限幅，输入通过原mount弹簧平衡位置转为广义力。'
        '训练seed=20261025、独立验证seed=20261109，模型、初始条件和任务时段均未随候选改变。',
        '', '本地控制及物理积分周期为1ms，每方向跨机器人消息周期为10ms。CoMLA在同tick接收并经5ms因果平滑；Liu、Carriero经1ms传输并使用ZOH缓存，Liu分布式修正另以25Hz更新。'
        'Carriero保留wrench估计、Internal投影、一阶导纳和速度PI执行结构，仅按预注册有限候选选择增益。CoMLA控制律、M/D/K、EEF P/D和RBF均未更改，Liu参数也不变。'
        '基线几何缓存相位与CoMLA刷新几何不同。预规划已知期望轨迹可用；未知未来状态、邻臂高频真值和未来扰动不可用。',
        '', f"本轮选定{selected}：k0=200s⁻¹，KP={selected_parameters['upper']['KP']}，KD={selected_parameters['upper']['KD']}，"
        f"速度PI kv={selected_parameters['servo']['kv_per_s']}s⁻¹、ki={selected_parameters['servo']['ki_per_s2']}s⁻²。"
        f"训练峰值门槛达标={chosen['targets_met_on_selection_sequence']}，独立验证达标={valid_selected['meets_targets']}；这两项必须与数值有效性状态一起披露。",
        '', '指标统一使用COM位置、SO(3)姿态、正式Observer接触广义力及实际COM/当前EEF构建的Euclidean Internal投影。Internal按臂归一化，实际扭矩率按12关节和真实采样间隔计算；窗口固定[17,25)s，包含渐入/渐出及17s切换尖峰，无平滑、无剔除。'
        '原比较的MONITOR_ONLY及XML约束保持不变；80Nm作为监测参考，不伪称新增统一力矩限幅或变化率限制。数值有效与峰值达标分别记录。'])
    for dataset,label in [(tables['candidates'],'候选序列'),(heldout,'独立正式对比')]:
        valid=[r for r in dataset if r['status']=='PASS']
        if valid:
            lines.extend(['', label+'：'+'；'.join(f"{field}最低为{min(valid,key=lambda r:r[field])['name']}（{min(r[field] for r in valid):.8g}）" for field in ('position_rms_mm','orientation_rms_deg','internal_force_rms_N','internal_moment_rms_Nm','torque_rate_rms_Nm_s'))+'。'])
    lines.extend(['','独立正式对比的峰值门槛逐项核查：'+'；'.join(
        f"{r['name']}位置峰值{r['position_peak_mm']:.8g}mm（{'达标' if r['position_peak_mm']<=3 else '超3mm'}），姿态峰值{r['orientation_peak_deg']:.8g}deg（{'达标' if r['orientation_peak_deg']<=2 else '超2deg'}）"
        for r in heldout if r['status']=='PASS')+'。'])
    if not any(r['meets_targets'] for r in heldout):
        lines.extend(['','**独立序列中三种正式对比方法均未同时达到两项峰值门槛。** CoMLA的位置峰值超限也完整保留；不能将数值/通信审查PASS解释为跟踪阈值达标。'])
    baseline=next(r for r in tables['independent_validation'] if r['candidate']=='C0' and r['variant']=='Carriero')
    if baseline['status']==valid_selected['status']=='PASS':
        lines.extend(['','独立序列相对C0，所选参数：'+'；'.join(f"{key}变化{100*(valid_selected[key]/baseline[key]-1):+.5g}%" for key in ('position_peak_mm','orientation_peak_deg','internal_force_rms_N','internal_moment_rms_Nm','torque_rate_rms_Nm_s'))+'。'])
    if not chosen['targets_met_on_selection_sequence']:
        lines.extend(['','**未有候选在训练序列同时满足3mm/2deg。** 所选项仅是预先规则下违约程度最小的有限候选，不能称为达标Carriero；无论独立序列表现如何，都不回头扩大整定范围。'])
    if not valid_selected['meets_targets']:
        lines.extend(['','**所选参数未通过独立序列双峰值验证。** 此结果完整保留；不以剔除不利样本或更换序列挽救结论。'])
    lines.extend(['','相对CoMLA的排序按各项指标分别报告，不将调参目标设为CoMLA获胜。单个训练序列与一个独立序列不足以声明统计显著、任意扰动下达标、原论文理想执行条件成立或无条件稳定。'
        '该有限候选网格也不能证明Carriero的全局最优性能。','', '## 7. 有效性、来源与复现','',
        f"数值/数据/通信审计总体状态：{status}。逐帧有限性、抓持约束、warning、力矩、饱和、控制/通信次数和原始状态保留在 `diagnostics/` 及各运行 `audit/`、`raw/`。"
        '同种子所有方法的初始q/dq、模型、完整窗口、参考和实际mount广义力比较见 `diagnostics/matched_task_initial_input_audit.json`。'
        '全部新运行的CoMLA冻结参数与Liu参数逐项等于原正式归档，见 `diagnostics/CoMLA_Liu_parameters_unchanged.json`。',
        '', '复现命令（使用mujoco_warp_rl环境，输出须为新目录）：','',
        '```bash','conda activate mujoco_warp_rl',
        'python -B demo/comparison/run_carriero_communication_study.py --stage audit --output results/carriero_study_new',
        'python -B demo/comparison/run_carriero_communication_study.py --resume --output results/carriero_study_new',
        '# 仅由既有RAW重新生成报告，不运行仿真',
        'python -B demo/comparison/run_carriero_communication_study.py --stage report --output results/carriero_study_new','```',
        '', 'JSON/CSV保存原始精度；评价曲线在data/中完整保留，原始完整闭环数据保留在runs/*/raw/以及被引用的历史归档，绝不以表格倒造时域数据。'])
    target=out/'report/communication_and_carriero_tuning_report.md';target.parent.mkdir(parents=True,exist_ok=True);target.write_text('\n'.join(lines)+'\n')
    write_json(out/'diagnostics/report_input_hashes.json',inputs.verify())
    analysis_sources=list((ROOT/'analysis').glob('carriero_*.py'))+[ROOT/'analysis/communication_review.py',ROOT/'analysis/composite_metrics.py',ROOT/'analysis/composite_reports.py',ROOT/'demo/comparison/run_carriero_communication_study.py',ROOT/'demo/comparison/README_carriero_communication_study.md',ROOT/'tests/test_carriero_tuning.py']
    for source in analysis_sources:
        saved=out/'analysis_source_snapshot'/source.relative_to(ROOT)
        saved.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,saved)
    manifest=dict(producer='CoMLA low-rate communication review and finite Carriero tuning v1',status=status,
        study_plan_sha256=sha(out/'STUDY_PLAN_FROZEN.json'),selection_sha256=sha(out/'SELECTION_FROZEN.json'),
        selected=selected,validation_targets_met=valid_selected['meets_targets'],historical_archive=plan['historical_archive'],
        analysis_source_sha256={str(p.relative_to(ROOT)):sha(p) for p in analysis_sources},
        protected_sources_and_archives_unchanged=True,
        artifacts={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json' and '__pycache__' not in p.parts})
    write_json(out/'manifest.json',manifest)
    print('REPORT',status,target,flush=True)
    return validation_summary
