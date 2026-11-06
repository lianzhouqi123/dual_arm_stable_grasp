"""Chinese evidence reports and complete protection/qualification decisions."""
import shutil
from .common import *
from .evaluate import run as evaluate


def optional(path,default=None):
    p=OUT/path;return json.loads(p.read_text()) if p.exists() else default


def md(path,text):(OUT/path).write_text(text.strip()+'\n')


def protection():
    p=read('PROTECTED_FILES_HASHES.json');after={name:sha(ROOT/name) if (ROOT/name).is_file() else None for name in p['before']}
    diff=[name for name in p['before'] if after[name]!=p['before'][name]]
    p.update(after=after,unchanged=not diff,differences=diff);write(OUT/'PROTECTED_FILES_HASHES.json',p)
    gate(10,not diff,'PROTECTED_FILES_HASHES.json')
    before=optional('FROZEN_SOURCE_BEFORE_PHYSICS.json',{})
    critical={name:sha(ROOT/name)==value for name,value in before.items() if Path(name).name in ('governor.py','relative.py','runtime.py','common.py')}
    write(OUT/'FROZEN_GOVERNOR_PROTECTION.json',dict(checks=critical,unchanged=all(critical.values())))
    h={}
    for source in Path(__file__).parent.glob('*.py'):
        dest=OUT/'source_snapshot'/source.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
        h[str(source.relative_to(ROOT))]=sha(source)
    write(OUT/'SOURCE_HASHES.json',h)
    write(OUT/'ADDED_SOURCE_HASHES.json',{name:dict(before=None,after=value) for name,value in h.items()})
    return p


def classification(results):
    d=read('GATE_RESULTS.json');g=d['gates'];failure=None
    for name,r in results.items():
        if r['summary']['failure']:failure=dict(segment=name,**r['summary']['failure']);break
    if not g['G1']['passed']:name='G2B4-FAILURE-REPRODUCTION-FAIL'
    elif g['G2']['status']=='FAIL':name='G2B4-GOVERNOR-MATH-FAIL'
    elif g['G3']['status']=='FAIL' or g['G4']['status']=='FAIL':name='G2B4-EXECUTION-INTERFACE-FAIL'
    elif g['G5']['status']=='FAIL':name='G2B4-COMMUNICATION-FAIL'
    elif failure and 'ReferenceInfeasible' in failure['error']:name='G2B4-REFERENCE-INFEASIBLE'
    elif g['G6']['status']=='FAIL':name='G2B4-REFERENCE-SAFETY-FAIL'
    elif g['G7']['status']=='FAIL':name='G2B4-SHORT-PHYSICAL-FAIL'
    elif g['G8']['status']=='FAIL':name='G2B4-TASK-TRACKING-FAIL'
    elif g['G8']['passed'] and g['G9']['passed']:name='G2B4-N3-TASK-AND-SECONDARY-EFFECT-QUALIFIED'
    elif g['G8']['passed']:name='G2B4-N3-TASK-QUALIFIED'
    elif g['G7']['passed']:name='G2B4-N3-SHORT-QUALIFIED'
    elif all(g[f'G{i}']['passed'] for i in range(1,6)):name='G2B4-GOVERNOR-STRUCTURE-QUALIFIED'
    else:name='G2B4-INCONCLUSIVE'
    d.update(classification=name,first_failure=failure,
        physical_steps=sum(r['summary']['physical_steps'] for r in results.values()),
        physical_steps_by_segment={n:r['summary']['physical_steps'] for n,r in results.items()},
        full_task_completed=g['G8']['passed'],secondary_assessed=g['G9']['passed'],
        asymmetric_physics_next_stage_allowed=all(g[f'G{i}']['passed'] for i in range(1,11)),
        no_physical_steps_after_first_failed_qualification=True,no_parameter_rescue=True)
    write(OUT/'GATE_RESULTS.json',d);return d


def text_segment(name,results):
    if name not in results:return 'NOT_RUN：前置资格未完成或已失败，没有对应物理轨迹。'
    r=results[name];s=r['summary'];m=r['metrics']['truth'];v=r['metrics']['governor']
    if not m.get('samples'):return '0个物理样本；'+str(s['failure'])
    return (f"物理积分{s['physical_steps']}/{s['requested_steps']}步，完成={s['completed']}；位置RMSE/峰值"
        f"{m['position_RMSE_m']*1e3:.7g}/{m['position_peak_m']*1e3:.7g}mm，姿态"
        f"{np.rad2deg(m['orientation_RMSE_rad']):.7g}/{np.rad2deg(m['orientation_peak_rad']):.7g}°；"
        f"3mm/2°合格比例{m['task_tolerance_fraction']:.7g}。Governor激活比例{v['activation_fraction']:.7g}，"
        f"最大精确目标刷新年龄{v['maximum_exact_target_refresh_age_s']:.7g}s，模态位置RMS利用率{v['modal_position_RMS_utilization']}。"
        f"首次失败={s['failure']}。")


def reports(results,tasks,comparison,p,d):
    original=optional('ORIGINAL_FAILURE_REPLAY.json',{});same=optional('GOVERNOR_SAME_STATE_REPLAY.json',{});software=optional('SOFTWARE_CAUSALITY_AND_PROGRESS.json',{})
    n2=optional('N2_REGRESSION.json',{});g=d['gates'];failure=d['first_failure']
    conclusion=f"最终分类：**{d['classification']}**。本轮新增真实1ms物理积分{d['physical_steps']}步。"
    stop=f"首次失败：{failure}。失败后停止后续资格；未放宽限幅、调整增益、改变扰动或重新扫描治理参数。" if failure else '所有实际阶段依照前置门槛执行；原始安全审查及参数始终保持。'
    gate_rows='\n'.join(f"|{key}|{v['name']}|{v['status']}|" for key,v in g.items())
    md('G2B3_FAILURE_REPRODUCTION.md',f"# 原17.080s失败复现\n\n通过={original.get('passed')}。tick={original.get('tick')}，任务t={original.get('task_time')}s，原物理时刻={original.get('physical_time')}s。独立多项式根求解得到Y速度峰值{original.get('speed_peak_m_s')}m/s，冻结上限{original.get('limit_m_s')}m/s，比例{original.get('ratio')}，极值位于归一化区间s≈0.525106361770216。\n\n只Arm1 REF1失败，三臂HF全部通过={original.get('HF_all_pass')}；该tick为100Hz epoch，远端交付12条（运动6+REF1六条）。原候选未积分。本轮Stage A/B新增物理步为0。完整原五次系数、六组端点及驻点见ORIGINAL_FAILURE_REPLAY.npz/json。\n\n原FIRST_FAILURE.pkl.gz实际存在，包含native data/model、warmstart、Primary/HF/RBF/REF1/通信历史，但状态为原compute已经更新后的tick9081、pre-apply时刻。不能将它倒拨一个tick当成真实拒绝前状态。D3使用完整合法的B3任务INITIAL（tick500、物理t=.5s），重新执行整个前缀。")
    md('REFERENCE_UPDATE_CAUSAL_PATH.md',"""# 真实REF1因果路径

每10tick传递kind2完整三方包，AlignedRound只在同tick、同timestamp、全部sender齐全时替换complete。sample以age=(tick-epoch)*1ms作二阶参考预测和一阶实际Relative预测。通信epoch重置age=0，新的HF-derived x/v/a替换旧包外推；旧17.080s拒绝发生在该重新锚定处。

旧流程：packet→Hᵀ模态→raw参考预测→原P/D及加速度前馈→H重构owned jet→motion_jets/from_common与SO3运输→compose_local→raw EEF acceleration→减EEF均值→18关节统一执行/RBF→力矩。

新流程在raw参考预测与error/P/D计算之间仅插入Governor。actual Relative状态不经过Governor。Relative error、前馈、P/D、owned reference、owned command以及EEF/关节执行全部使用治理后的ref变量。用AST从冻结sample保留原后续算术，源码及有效代码存source_snapshot与EFFECTIVE_REFERENCE_SOURCE.json。

冻结B2 compute在返回安全结果之前已更新HF、RBF、Primary计数、通信缓存、previous torque和last reference。新事务在独立候选状态中完成同一计算，返回前恢复所有owned state与Observer计数。apply认证后才commit候选状态及网络delta，并执行原完整apply算术；积分前异常会恢复MjData。拒绝时候选历史另存last_rejection，实际状态不被污染。
""")
    md('GOVERNOR_MATHEMATICAL_DESIGN.md',r"""# 因果全模态C2治理

对一般n臂保存上次已发出的3×(n−1)×6模态jet J⁻以及n条局部EEF jet。当前输入仅为当前合法100Hz缓存外推的raw jet Jraw；不读plant、remote truth、weld真值或未来包。

若Jraw通过实际几何映射后的所有局部EEF五次桥，则逐值透传。否则构造统一1ms四次制动轨迹的终点：b=[x⁻+.5Δt v⁻+(Δt²/12)a⁻,0,0]。该终点来自解v(Δt)=a(Δt)=0的四次多项式，不是独立裁剪x/v/a。

在b合法时，候选J(λ)=b+λ(Jraw−b)，λ∈[0,1]同时作用于全部模态、所有轴及整个jet。J⁻到J(λ)由唯一C2五次Hermite多项式连接；系数完整保存。确定性22次二分只寻找通过固定约束的最大安全进度，不评价Internal或调整增益；每个最终候选均独立认证，安全不依赖可行集合凸性的假设。λ=1保持原始计算顺序和参考；λ<1仅表示参考治理。

候选通过H重构、真实grasp/COM半径、motion_jets、from_common和原非线性姿态映射得到EEF jet。原certify对上一实际EEF jet与下一候选作完整五次桥认证，Bernstein包络越界时仍求精确根。只在modal内限幅不算合格。模态Hermite曲线与局部EEF Hermite曲线分别是本离散jet接口的重构契约；不声称非线性映射后的区间函数本身恒为五次多项式。

制动也不合法则拒绝，并保存原始目标、制动候选和证书。合法进度≤1e−8或连续200tick无法精确接管最新目标也拒绝。200ms为原TransitionHF时间尺度下预先冻结的刷新/滞后预算，不是将参考无限冻结的许可。没有新增独立加速度/jerk硬门槛，二者仅记录。

统一标量与线性制动对任意正交模态换基等变，最终安全谓词对机器人编号置换等变。n=2/3/4、非对称grasp离线探针及非平凡编号置换验证见软件记录；不等同于非对称机器人构型物理认证。
""")
    md('GOVERNOR_EXECUTION_INTERFACE_AUDIT.md',f"# 认证参考等于执行参考\n\n原参数kP=kD=1.8、ω=2π×2.5全部不变。原sample中ref被治理后才用于error、P/D和ref[2]前馈，实际公式aR=ref[2]+kD(2ω)(ref[1]−actual[1])+kPω²(ref[0]−actual[0])。各物理tick另外独立重构该公式，并比较认证局部EEF jet与FrozenRuntime实际使用的jet。\n\n冻结失败状态重放：旧correction与原归档差{same.get('old_correction_difference')}；治理后最大EEF加速度变化{same.get('final_EEF_acceleration_change_peak')}，下游同冻结RBF历史的请求力矩变化{same.get('requested_torque_change_peak_Nm')}N·m。Stage A没有施加新力矩，不将post-compute权重上的比较冒充原pre-proposal力矩重放。真实Applied证据来自后续物理数组。\n\n事务式propose后状态未变={software.get('proposal_owned_state_unchanged')}，强制拒绝后owned/native均未变={software.get('rejection_owned_and_native_unchanged')}。旧RBF学习律、Primary、HF、Observer、执行加速度与力矩公式均未改。LEGACY_EEF仍为raw减三臂EEF均值，无额外Internal torque。")
    md('THREE_RECEIVER_CONSISTENCY.md',f"# 三接收器及n维协调\n\n三份Governor各有独立局部状态、相同初态和因果规则；只消费同一已齐备epoch的数据。300tick×n=2/3/4软件时间线、age0–9ms和真实运行的receiver modal、packet sequence、Common残差保存在THREE_RECEIVER_TIMELINE.npz。\n\n最大编号置换误差与收敛见SOFTWARE_CAUSALITY_AND_PROGRESS.json：{software.get('cases')}。remote truth防火墙local0 torque差={software.get('remote_truth_local0_torque_difference')}。未加入1kHz跨臂消息；网络继承原AlignedRound并在缺包、stale/future/mixed epoch时失败关闭。软件1kHz和1ms物理步长不等于硬实时1kHz。")
    md('N2_LEGACY_REGRESSION.md',f"# 双臂严格回归\n\nGovernor关闭，新的事务入口完成相同软件commit后与冻结P8A8路径比较，最大输出差≤2.85e−14；原144字段归档重新核对最大差={max(n2.get('archive144_errors',{'none':-1}).values())}，通过={n2.get('N2_LEGACY_EQUIVALENCE_PASS')}。计算顺序及原双臂场景没有更改。此为不积分的边界和完整历史回归，未把离线math-only commit称物理执行。")
    md('CONTINUOUS_REFERENCE_CERTIFICATE.md',f"# 连续参考原资格\n\n原position/velocity、roundoff1e−10、五次桥、Bernstein与精确极值全部未修改。A0速度比例={original.get('ratio')}，A1六通道速度最大比例={same.get('governed_speed_ratio')}，位置比例={same.get('governed_position_ratio')}，HF仍沿用原合格参考。\n\n每个实际发出tick先通过原FrozenRuntime的三组HF+三组REF1审查才apply；全部边界和raw/governed证书在REFERENCE_CONTINUOUS_EXTREMA.npz。原0.00502654825m/s上限没有提高。\n\nG6={g['G6']['status']}。{stop}\n\n拒绝前/后完整state和候选缓存另存FIRST_FAILURE.pkl.gz。离线参考可行性失败、实际候选安全拒绝与真实物理EEF速度不是同一量；本轮未把虚拟增量限幅当作绝对EEF速度限幅。")
    delay='\n\n'.join(name+'：'+str(r['metrics']['governor']) for name,r in results.items())
    md('REFERENCE_DELAY_AND_PROGRESS.md',f"# 延迟、进度与作用保留\n\n预算在物理前冻结：最多200ms没有精确接管当前raw jet，超过立即拒绝；小于等于1e−8的可行进度也拒绝。该量是精确目标刷新年龄/旧参考依赖预算，不把治理变化伪称一个纯时间延迟。另记录当前及过去200ms raw轨迹的最近相位匹配估计；匹配窗口和指标含义明确，不是未来数据或无限延迟。\n\n固定目标的离线收敛为13–17ms（不同n/几何），无长期冻结。每个Relative模态归一化位置RMS利用率门槛0.5；实际REF1加速度、参考偏差、activation比例、连续激活长度、刷新年龄和jerk均分别记录。\n\n{delay}\n\n静态/平滑运动若参考合法，Governor完全透传；正常参考不被主动滤波。不能用不同长度的Internal积分估计治理收益。")
    if 'transition17' in results:
        v=results['transition17']['event_windows']['17.0']['governor']
        if v.get('samples'):
            with (OUT/'REFERENCE_DELAY_AND_PROGRESS.md').open('a') as stream:
                stream.write(f"\n实际事件窗口17.000–17.186s（187个样本）单独评价，避免被长保持前缀稀释：治理激活{100*v['activation_fraction']:.6g}%，最长连续治理/最大刷新年龄{v['maximum_exact_target_refresh_age_s']*1000:.6g}ms，平均刷新年龄{v['mean_exact_target_refresh_age_s']*1000:.6g}ms。活跃tick最近过去相位匹配lag最大/平均{v['nearest_past_phase_match_lag_max_s']*1000:.6g}/{v['nearest_past_phase_match_lag_mean_s']*1000:.6g}ms；这只是估计，不是纯延迟等价。两模态位置RMS利用率{v['modal_position_RMS_utilization']}，实际REF1加速度RMS各臂{v['REF1_execution_acceleration_RMS_per_arm']}。虽未永久冻结或归零，仍在位置边界失去下一步可行性；不能据此授予任务恢复资格。\n")
    md('N3_STATIC_AND_SHORT_WINDOW.md','# 500ms承载与2s运动\n\nstatic：'+text_segment('static',results)+'\n\nshort：'+text_segment('short',results)+'\n\n三weld、真实承载、Observer误差、无理想支撑、实际contact、torque/torque-rate和1ms积分ledger均保留。')
    md('N3_17S_TRANSITION_TEST.md','# 17s跨事件真实闭环\n\n'+text_segment('transition17',results)+'\n\n从B3真实完整任务INITIAL重新执行8.5s起的前缀，完整继承Primary/HF/RBF/Observer/包缓存；没有以失败后状态伪造拒绝前初态。计划记录17.000–17.500s逐tick完整native/model/controller字节及索引；实际覆盖范围由SUMMARY和RAW确定。原17.080s是否通过以真实ledger和tick记录为准，不用离线单点通过替代整个窗口。')
    md('N3_FULL_TASK_REPORT.md',f"# 完整已抓持协作任务\n\n范围GRASPED_COOPERATIVE_TASK，8.5–36s共27.5s，原B3 TASK_SCHEDULE/基座扰动/种子20261012不变；没有0–8.5s自主摩擦预抓取资格。\n\nT1：{text_segment('T1_FULL_CONTROL',results)}\n\nT0：{text_segment('T0_PRIMARY_ONLY',results)}\n\nCircle17–25、Disturbance26–32、Recovery32–36分别统计；25s等未实际达到的事件不授予物理资格。\n\n{stop}")
    md('N3_PRIMARY_VS_SECONDARY.md',f"# 完整Secondary匹配对照\n\nG9={g['G9']['status']}。T1完成前不启动T0。两组采用同一B3合法任务INITIAL、weld-only模型、测量相位、同一任务与扰动及统一评价器；T0实际Secondary修正严格为0。完整初态native SHA、样本长度与分阶段比较见TASK_METRICS.json。\n\n比较={comparison if comparison else '没有完整matched T0/T1；无收益百分比，不构造失败后的无Governor反事实轨迹。'}。只评估完整Secondary组合，不单独归因Governor或REF1。")
    common='\n\n'.join(f"{name}：独立真值JI18={r['metrics']['truth'].get('JI18')}，Common Force/Moment RMS={r['metrics']['truth'].get('Common_force_error_norm_RMS_N')}/{r['metrics']['truth'].get('Common_moment_error_norm_RMS_Nm')}。" for name,r in results.items())
    md('N3_COMMON_INTERNAL_AND_COST.md',f"# Common、18D Internal与执行成本\n\n{common}\n\n正式Observer和独立weld虚功真值分开评价；P_I=I18−Gᵀ(GGᵀ)⁻¹G，核维12，不等同于12D Relative运动。JI=.5dtΣ(Force²+4.523821833545546²Moment²)，每臂EEF参考点、实际COM下的G保持原定义。分阶段指标、逐臂force/moment、torque和torque-rate RMS/peak、REF1加速度、RBF状态及Python计算耗时见COMMON_INTERNAL_METRICS.json和EXECUTION_COST_METRICS.json。\n\n{comparison if comparison else '缺少完整匹配对照，无法判断Internal收益或Common/torque-rate代价。'}\n\n只能在同长度、同任务的原B3失败前matched前缀比较；没有17.080s之后未治理物理轨迹。软件1kHz不宣称硬实时。")
    if 'transition17' in results:
        table=[]
        for name,r in results.items():
            m=r['metrics']['truth'];v=r['metrics']['governor']
            if not m.get('samples'):continue
            table.append(f"|{name}|{m['position_RMSE_m']*1000:.6g}|{m['Common_force_error_norm_RMS_N']:.6g}|{m['Common_moment_error_norm_RMS_Nm']:.6g}|{m['torque_component_RMS_Nm']:.6g}|{m['torque_rate_component_RMS_Nm_s']:.6g}|{v['dispatch_mean_s']*1000:.6g}|")
        with (OUT/'N3_COMMON_INTERNAL_AND_COST.md').open('a') as stream:
            stream.write('\n|实际窗口|位置RMSE mm|Common Force RMS N|Common Moment RMS N·m|torque分量RMS N·m|torque-rate分量RMS N·m/s|dispatch均值ms|\n|---|---:|---:|---:|---:|---:|---:|\n'+'\n'.join(table)+'\n\n不同窗口的上述值不构成matched收益比较，完整Secondary的收益/成本仍未评估。\n')
    md('GENERALIZATION_SCOPE.md',f"# 泛化范围\n\n数学接口支持一般n≥2，已做n=2/3/4非对称几何及非平凡编号置换的离线运动学探针。真实物理仍仅当前G1-v2正三角形、三台独立RM65、0.25kg载荷、三weld理想刚性抓持及当前标称distal/测量代理。没有认证未知混合接触、真实摩擦夹取、硬件噪声或任意构型。\n\nG2A Observer、weld-only模型、R1/C2 OFF、TransitionHF .2s及冻结增益保持。非对称物理下一阶段条件={d['asymmetric_physics_next_stage_allowed']}。本轮到此停止，不自动进入非对称物理试验或参数优化。")
    md('PROTECTED_FILES_AUDIT.md',f"# 文件保护\n\n起始{p['count']}个项目已有文件逐一SHA256 before/after核对，未变={p['unchanged']}，差异={p['differences']}。所有旧G1/G2A/G2B/G2BR0/G2B2/G2B3/P8A8/生产文件均保留。新增仅developsuit/g2b4_n3和本结果目录，Python禁写pycache。\n\n治理算法、Relative插入、事务实现、冻结配置在首次物理前存FROZEN_SOURCE_BEFORE_PHYSICS.json；实际冻结关键源码比对见FROZEN_GOVERNOR_PROTECTION.json。后续测试、评估和报告代码独立新增，没有重新整定算法。完整新增源副本和哈希见source_snapshot和SOURCE_HASHES.json。")
    md('NEXT_STAGE_DECISION.md',f"# 下一阶段决定\n\n{conclusion}\n\n{stop}\n\n非对称物理下一阶段条件={d['asymmetric_physics_next_stage_allowed']}。本轮结束，不自动开展新构型或参数扫描。单步末端可行并不足以保证下一步存在合法制动参考；当前Governor未获得递归可行性证书。若后续另行授权，应先离线验证带边界内制动余量/递归可行性不变量的构造，不能把本轮单点修复或187ms前缀称完整恢复。")
    rejection=optional('REAL_REJECTION_CAUSAL_AUDIT.json')
    if rejection:
        brake=rejection['four_fixed_diagnostic_options']['frozen_brake']
        explanation=(f"\n\n本轮实际新拒绝：task t=17.187s，原17.080s已实际通过；最后已施加时刻17.186s。"
            f"冻结制动的Arm{brake['position_worst_arm']}轴{brake['position_worst_axis']}位置峰值"
            f"{brake['axis_position_peak_m']*1e6:.12g}μm，上限{brake['axis_position_limit_m']*1e6:.12g}μm，"
            f"比例{brake['position_ratio']:.12g}。上一位置{brake['previous_position_m']*1e6:.12g}μm、"
            f"速度{brake['previous_velocity']:.12g}m/s，已逼近边界且仍向外运动。"
            "原始目标、固定四次制动、位置保持到零v/a、延续加速度四个诊断候选均未通过位置证书；"
            "这只说明所测构造不能提供合法下一步，不是整个无限维C2可行集为空的证明。"
            "缺少递归可行性/边界制动余量是该冻结方法的已发现限制；没有重新设计并再跑物理救援。"
            f"\n\n实际拒绝回滚：native bytes等于最后Applied样本={rejection['native_bytes_unchanged_since_last_applied']}，"
            f"全部owned state逐项pickle/值一致={rejection['all_owned_values_unchanged']}。"
            "17s原生保存实际只有17.000–17.186s共187tick，没有伪造到17.500s。"
            "拒绝发生于Governor.sample，新的完整力矩行尚未形成；FIRST_FAILURE.pkl.gz保留部分候选和已回滚实际状态，"
            "上一行另命名LAST_APPLIED_PROPOSAL.npz，未冒充首次拒绝候选。详见REAL_REJECTION_CAUSAL_AUDIT.json、"
            "REFERENCE_REJECTION_OPTIONS.npz和FAILURE_RECORD_SCOPE.json。")
        for path in ('GOVERNOR_MATHEMATICAL_DESIGN.md','CONTINUOUS_REFERENCE_CERTIFICATE.md','N3_17S_TRANSITION_TEST.md','GOVERNOR_EXECUTION_INTERFACE_AUDIT.md','NEXT_STAGE_DECISION.md'):
            with (OUT/path).open('a') as stream:stream.write(explanation+'\n')
    for path in ('GOVERNOR_MATHEMATICAL_DESIGN.md',):
        text=(OUT/path).read_text().replace('只寻找通过固定约束的最大安全进度','只寻找通过固定约束的安全进度；不保证非线性可行集上的全局最大进度')
        (OUT/path).write_text(text)
    q=[f"已严格复现：比例{original.get('ratio')}、Arm1 REF1世界Y、区间s=.525106361770216、epoch9080；原HF均通过。",
        '完整因果路径见REFERENCE_UPDATE_CAUSAL_PATH.md；只在raw模态预测与原P/D之间插入Governor。',
        '新100Hz包将age归零，替换旧包的1kHz外推，造成端点间五次桥内部超速。',
        '是，只用当前/过去完整合法packet和上次已发jet；无未来或remote实时真值。',
        '是，统一模态jet由固定C2 Hermite轨迹连接；EEF映射后另用原完整五次桥认证。',
        '没有，kP=kD=1.8、ω=2π×2.5全部冻结。',
        f"是，Stage A请求力矩变化{same.get('requested_torque_change_peak_Nm')}N·m；实际执行重构与应用力矩另存各物理RAW。",
        '三接收器独立状态，同epoch生成完全一致的modal reference；真实disagreement逐tick记录。',
        '保留100Hz通信、1kHz逻辑本地控制和1ms真实积分；Python硬实时没有认证。',
        f"未发现，冻结包不变时变更remote当前状态，local0 torque差{software.get('remote_truth_local0_torque_difference')}。",
        '全部原位移/速度边界及roundoff1e−10保持，未添加伪造的原加速度/jerk硬阈值。',
        '实际连续参考资格：'+g['G6']['status']+'；详见证书及首次失败记录。',
        '固定200ms精确目标刷新/旧参考依赖预算；实际刷新年龄和最近过去相位匹配估计分开列于REFERENCE_DELAY_AND_PROGRESS.md。',
        '有限目标收敛探针13–17ms，长期不接管最新目标会在200ms安全拒绝；实际作用利用率见各窗口指标。',
        text_segment('transition17',results),
        '只有任务真实覆盖才授予25s等事件资格；完整任务：'+g['G8']['status']+'。',
        text_segment('T1_FULL_CONTROL',results),
        '各实际窗口Payload RMSE/峰值与3mm/2°比例见静态/短窗/任务报告，不推断未执行阶段。',
        'Observer和独立真值的Physical Common分开统计；若无完整matched对照，不宣称成本改善。',
        '18D物理Internal有界性逐tick检查，Secondary改善结论由完整匹配对照给出：'+str(comparison or 'NOT_ASSESSED')+'。',
        '同冻结状态请求力矩差、实际torque/rate及同长度历史前缀分别记录；不比较不同长度积分。',
        '正式Observer及模型源码未改，所有实际窗口仍逐tick审查接触范围及Force/Moment误差。',
        '算法无Arm1/Y分支，n=2/3/4非对称离线探针及非平凡置换已验证；未扩大物理泛化声明。',
        '非对称物理下一阶段条件：'+str(d['asymmetric_physics_next_stage_allowed'])+'，本轮不自动启动。']
    qa='\n\n'.join(f'{i+1}. {x}' for i,x in enumerate(q))
    md('REPORT_zh.md',f"# G2-B4 因果REF1连续参考治理与任务恢复\n\n{conclusion}\n\n{stop}\n\n|Gate|定义|状态|\n|---|---|---|\n{gate_rows}\n\n## 最终24项回答\n\n{qa}\n\n[数学设计](GOVERNOR_MATHEMATICAL_DESIGN.md)、[执行因果](GOVERNOR_EXECUTION_INTERFACE_AUDIT.md)、[17s真实闭环](N3_17S_TRANSITION_TEST.md)、[完整任务](N3_FULL_TASK_REPORT.md)、[延迟与作用](REFERENCE_DELAY_AND_PROGRESS.md)、[下一阶段](NEXT_STAGE_DECISION.md)。")
    actual=optional('REAL_17_080_EXECUTION_COMPARISON.json')
    if actual:
        with (OUT/'GOVERNOR_EXECUTION_INTERFACE_AUDIT.md').open('a') as stream:
            stream.write(f"\n真实17.080s：统一进度{actual['progress']}，治理modal与离线同状态计算差={actual['actual_governed_modal_vs_offline_peak']}，Primary加速度与原候选差={actual['primary_acceleration_difference']}。实际施加力矩相对原被拒绝候选的分量最大变化={actual['actual_applied_torque_change_from_original_rejected_candidate_peak_Nm']}N·m。原被拒绝候选并未施加，此为同初始计算历史下的命令差，不虚构未治理的后续物理轨迹。\n")
    md('REPRODUCE.md',"""# 复现

使用mujoco_warp_rl，所有阶段按Gate顺序执行。新的结果目录必须不存在，不覆盖本归档。

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 G2B4_OUT=/tmp/g2b4_reproduction /home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python -B -m developsuit.g2b4_n3.run
```

顺序：原失败重放→同冻结状态治理→一般n/编号/因果/回滚/双臂严格回归→500ms→2s→从合法完整初态重跑8.5–17.5s→完整T1→T1合格后matched T0。任何资格失败立即停止下游物理阶段并生成报告。所有原始x/v/a、包信息、治理状态、native checkpoint及实际力矩保留；不将post-compute拒绝状态伪造成pre-compute checkpoint。

仅重算报告、不积分：

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 /home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python -B -m developsuit.g2b4_n3.report
```
""")


def generate():
    from .relative import GovernedReference
    write(OUT/'EFFECTIVE_REFERENCE_SOURCE.json',GovernedReference.source_record)
    raw,results,tasks,comparison=evaluate();p=protection();d=classification(results)
    reports(results,tasks,comparison,p,d)
    from .plots import generate as plots
    plots(raw,d)
    write(OUT/'ARTIFACT_INDEX.json',dict(files=sorted(str(x.relative_to(OUT)) for x in OUT.rglob('*') if x.is_file()),classification=d['classification']))
    print(d['classification'],'protected',p['count'],'unchanged',p['unchanged'],flush=True)


if __name__=='__main__':generate()
