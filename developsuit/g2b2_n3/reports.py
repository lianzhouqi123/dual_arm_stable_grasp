"""Evidence-based final gates and Chinese reports; never advances physics."""
import ast
import shutil
from developsuit.p8_a3.run import digest
from .common import *
from .evaluate import classification


def run():
    structure=json.loads((OUT/'N3_STRUCTURE_RESULTS.json').read_text());reg=json.loads((OUT/'N2_REGRESSION_RESULTS.json').read_text())
    static=json.loads((OUT/'STATIC_METRICS.json').read_text());short=json.loads((OUT/'SHORT_METRICS.json').read_text())
    contact=json.loads((OUT/'TOTAL_CONTACT_AUDIT.json').read_text());refs=json.loads((OUT/'REFERENCE_PHYSICAL_AUDIT.json').read_text())
    gates=json.loads((OUT/'GATE_RESULTS.json').read_text());cfg=json.loads((OUT/'FROZEN_CONTROLLER_CONFIG.json').read_text())
    with gzip.open(A9/'full36/C0_REPLAY_FULL36/active/checkpoints/18s.pkl.gz','rb') as stream:archived=pickle.load(stream)
    rbf=json.loads(demo.RBF_CONFIG_PATH.read_text());rbf['virtual_reference_kappa']=2.
    parity=digest(rbf)==digest(archived['context']['rbf'])
    write(OUT/'RBF_STATIC_CONFIGURATION_PARITY.json',dict(passed=parity,current_source=str(demo.RBF_CONFIG_PATH),
        current_source_sha256=sha(demo.RBF_CONFIG_PATH),static_template_by_physical_arm=[0,1,0],
        independent_zero_learned_state_on_fresh_initialization=True,archived_C13_rbf=archived['context']['rbf'],current_fresh_rbf=rbf))
    assert parity,'fresh RBF static prior differs from archived C13'
    cfg['legacy_policy']='LEGACY_EEF_SELECTED_N2_QUALIFIED'
    with configured():
        controller=f._v3_controller();cfg.update(primary_PD=vars(controller.config),primary_NTSMC=vars(controller.v3),
            RBF_static_prior_indices=[0,1,0],RBF_config_sha256=sha(demo.RBF_CONFIG_PATH),
            RBF_prior_note='third robot independent zero learned state, copied static prior0; no claim arbitrary new hardware priors are automatically identified')
    write(OUT/'FROZEN_CONTROLLER_CONFIG.json',cfg)
    protected=json.loads((OUT/'PROTECTED_FILES_HASHES.json').read_text());differences=[]
    for name,expected in protected['before'].items():
        p=ROOT/name
        if not p.is_file() or sha(p)!=expected:differences.append(name)
    protected.update(checked_after=True,unchanged=not differences,differences=differences)
    write(OUT/'PROTECTED_FILES_HASHES.json',protected)
    gates['gates']['G12']=dict(passed=not differences,status='PASS' if not differences else 'FAIL',files_checked=protected['count'],differences=differences)
    evidence={1:'N2_MATCHED_REGRESSION.npz + N2_REGRESSION_RESULTS.json',2:'N3_PRIMARY_STRUCTURE.npz + N3_OBJECT_STATE_FUSION_TESTS.json',
        3:'N3_REF1_MODE_AND_PROJECTION.npz',4:'N3_COMMUNICATION_TIMELINE.npz + REMOTE_TRUTH_FIREWALL.npz',
        6:'N3_EXECUTION_RECONSTRUCTION.npz + independent nonzero RBF history permutation + RBF_STATIC_CONFIGURATION_PARITY.json',
        7:'N3_REFERENCE_CONTINUITY.npz + STATIC/SHORT_REFERENCE_AUDIT.npz; actual prefixes only, not long-task certification'}
    for number,path in evidence.items():gates['gates'][f'G{number}']['evidence']=path
    gates['classification']=classification(gates)
    gates.update(overall_qualified=False,full_task_executed=False,task_integrations=0,physical_steps=2500,
        next_task_allowed=False,production_source_modified=False,source_protection=not differences)
    write(OUT/'GATE_RESULTS.json',gates)
    m0,m1=static['metrics'],short['metrics'];c=contact['static'];geo=contact['geometry'];docs={}
    docs['FROZEN_CONTROL_CONFIGURATION.md']='''# 冻结配置

正式策略LEGACY_EEF；原P8-A8非线性C13：gF=1.65，REF1 P=D=1.8，2.5Hz，rho=.60，ke=9k0，d=[400um×3,2mrad×3]。M/D/k0与虚拟速度逐轴从真实归档读取，完整数值在FROZEN_CONTROLLER_CONFIG.json。k0/M对应原5Hz基底刚度；不存在额外新加的5Hz低通参考滤波器。未凭提示词增加该算法。

Primary保留原NTSMC、G1 COM→EEF、名义载荷动力学、RBF学习与统一惯量执行。RBF静态配置与原C13 replay逐值相同。第三臂使用独立的原Arm1静态先验拷贝，学习权重/积分从零、逐臂独立，模板索引[0,1,0]；未调参，也不宣称自动辨识任意新机器人。R1/C2均OFF，gamma原直接接管；新参考transition是独立实验适配器，不是恢复R1。

本轮当前demo的线性低D与10Hz白噪声均未采用或改写。原task使用17–25s Circle、26–32s正弦及原固定burst、32–36s Recovery。将同一原六维mount关节参考复制到第三基座，不将每个基座的幅值乘3。该长任务及扰动因新G5失败未实际运行。
'''
    docs['N2_LEGACY_REGRESSION.md']=f'''# N2_LEGACY_EQUIVALENCE_PASS

真实C13完整18s/28s历史快照，包含native MjData、Controller/reaching、Observer相位、RBF四块权重/虚拟积分、HF、100Hz通信和REF1历史。新通用控制器固定legacy_eef、transition关闭，与原A8 JointAdapter比较算法边界。各窗口分别复核实际通信epoch和相同冻结物理状态的下一软件1ms tick。

最大误差{max(r['max_error'] for r in reg['results'].values()):.12g}，门槛1e-9；144个P8-A8归档字段再次逐值核对，全部零差异。一般化数学/传感器/执行没有新增非投影差异。原G2-B COM候选FAIL不作为本轮LEGACY失败。

下一软件tick不推进物理：原proposal包含必要mj_forward，新candidate的compute只计算，因此必须复制同一个完整Mujoco派生缓存，而不仅q/dq。首次harness未同步该缓存导致假差异，已在无任何N3物理积分前定位并修正，原失败输出保留于diagnostics/initial_n2_cache_harness；未修改控制算法或放宽容差。
'''
    docs['N3_PRIMARY_AUDIT.md']=f'''# 三臂Primary

复用G2-B通用ObjectEstimator、Primary和原NTSMC/物体动力学数值原语。物体状态融合含第三臂；SO(3)使用原半球对齐归一化四元数均值。每臂COM力臂为真实抓点−实际/估计COM，不以几何原点替代COM。

24组刚体运输纯平移/旋转/复合及非零omega/alpha，最大误差{structure['primary']['COM_to_EEF_peak']:.6g}。共同动态wrench重构误差{structure['primary']['operation_reconstruction_peak']:.6g}；静态重力分配误差{structure['primary']['gravity_reconstruction_peak']:.6g}。

分配沿用原原则：pinv(G,rcond1e-12)分配静态重力，H_C.T共同operation effort，归一化sum/sqrt(n)。分布式每臂会根据自身缓存重算物体目标；“载荷补偿一次”指合成的物理负载而非Python只调用一次函数。没有将完整载荷重力/惯量乘3。不同本地缓存的desired wrench可以有差异，物理报告保留每臂目标及实际拼接目标，不以集中真值替代。

G1单位径向1N仅作零空间方向测试，在线幅值为0。没有新增第三臂预载控制；实际夹爪闭合引起的实体接触是冻结模型和原夹爪PD的物理响应，已另行审查。
'''
    docs['N3_REF1_RELATIVE_AND_EEF_PROJECTION.md']=f'''# 两模态与LEGACY_EEF

固定Helmert H3两列分别[1,−1,0]/sqrt2与[1,1,−2]/sqrt6，H.T H=I、H.T1=0；n=2严格恢复原差分。先按motion_jets/to_common/actual_departure统一有限log状态及导数，100Hz共享，参考Taylor2和actual常速度在1kHz预测，两个独立6D模态均用冻结2.5Hz、P=D=1.8。

H重构 → 每个抓点有限from_common/compose_local → 世界EEF raw → raw−mean(raw)仅一次 → Primary加一次。无末端再投影、无COM_PROJECTED、无额外Internal torque。最终P_E3对称幂等、rank12，EEF和COM运动Common是不同定义。

24组探针覆盖Common/单模态/双模态、移动名义运动、不同EEF姿态、12组非对称几何及世界共同旋转。几何旋转误差{structure['relative']['world_rotation_kinematic']:.6g}，编号置换误差{structure['relative']['permutation']:.6g}。未修改真实实体模型，不把这些数学探针称非对称物理闭环。

18D接触Internal投影的12维kernel与12D Relative motion不是同一空间，不互相赋值。
'''
    docs['N3_OBSERVER_AUDIT.md']=f'''# Observer：旧接口通过，新混合接触条件失败

G2-A正式measurement.py及P4-S3B/distal内核未改；3份本地F/T、加速度和相对旋转代理、native quaternion lift、参考点、1ms完成测量缓存均保持。3800个原G2-A样本重放差异0。原G2-A还明确冻结unexpected_contact_allowed=False，已测窗口没有新的夹爪/载荷碰撞。本轮不追溯改写其资格。

实际N3接管中，冻结模型+原夹爪PD产生额外实体接触。全500/2000个保存物理姿态逐一几何核查：静态{geo['STATIC']['contact_ticks']}个tick有载荷/远端夹爪接触，起止约{geo['STATIC']['first_contact_time']}/{geo['STATIC']['last_contact_time']}s；2s短运动{geo['SHORT']['contact_ticks']}个tick有此接触。weld反力不等于混合条件的总Physical Contact Wrench。

独立总物理参考=weld的J.T lambda/虚功wrench + 每个真实contact force/torque按frame、符号和作用点搬到同一EEF的wrench。碰撞转换规则按[MuJoCo3.11实现](https://github.com/google-deepmind/mujoco/blob/3.11.0/src/engine/engine_core_smooth.c#L2237-L2275)核对。该参考仅作离线审查，未送入正式反馈。

冻结状态重新forward而不积分：Force误差最大{c['formal_total_force_error_peak']:.6g}N；Moment误差最大{c['formal_total_moment_error_peak']:.9f}Nm。无碰撞短运动探针Moment最大约{contact['short']['formal_total_moment_error_peak']:.6g}Nm。

原因：在同一G点扣除惯性后，传感器净力矩为lambda_pseudo + m_collision。现有校准得到B(lambda_pseudo+m_collision)，真实目标却是B lambda_pseudo + m_collision；偏差=(B−I)m_collision。这个已有物理碰撞力矩不应再次作weld伪couple变换。逐点预测最大未解释残差{c['moment_bias_reconstruction_peak']:.6g}Nm，远小于0.345Nm主效应。

限制：这些counterexample从真实保存q/dq/torque重建，但原瞬间完整warmstart/缓存未每tick保存；重解solver与原记录Formal Force/Moment最大差约{c['reconstructed_formal_force_difference_peak']:.6g}N/{c['reconstructed_formal_moment_difference_peak']:.6g}Nm，不能冒充原native bit-exact重放。已保存同一重建状态两条独立计算链；模型、Observer、反馈均未改。该代数不可等价性和量级远超重解差异，足以否决把旧资格无条件扩展至混合接触。

G5=FAIL，保留旧无碰撞接口资格。没有Arm专属符号补丁，没有关闭碰撞、改夹爪增益或调力矩映射。本轮不能靠F/T总力矩和已知B唯一分离未知weld/collision两部分，需独立测量语义资格工作。
'''
    docs['N3_THREE_PARTY_COMMUNICATION.md']=f'''# 三方通信与实际拼接

复用G2-B Message和每接收者独立AlignedRound，真实序列化32byte header + EEF13double(136byte)或REF1 30double(272byte)。每10tick发布；缺失/异步混轮/重复/过期/未来/截断包在执行前拒绝，没有远端真值补齐。

500个软件1ms tick、50个100Hz epoch，乱序到达及各负面测试通过。完整18D投影与每个机器人真正拥有的一条6D命令分别记录；实际拼接线性/角Common峰值{structure['communication']['actual_stitched_linear_Common']:.6g}m/s²/{structure['communication']['actual_stitched_angular_Common']:.6g}rad/s²。物理两窗也逐tick记录该拼接量，未用集中输出冒充。

Primary使用自身当前局部状态+缓存远端包；REF1三接收者使用相同轮次，间隔内一致预测。远端真值更改而包冻结时，本地力矩差{structure['execution']['remote_truth_local0_torque_difference']:.6g}。Python共享进程编排每个owned计算，不将跨臂当前truth用于1kHz协调投影。

实际物理步/通信/字节/计算耗时见STATIC_METRICS/SHORT_METRICS。逻辑1kHz与1ms物理步通过，不宣称硬实时1kHz。
'''
    docs['N3_EXECUTION_AUDIT.md']=f'''# 执行所有权

三臂共18个不重叠关节执行器，每臂使用自身Pinocchio质量/Jacobian/bias、独立HF状态、独立RBF网络权重/积分。原Primary inertia项被统一加速度算出的self inertia替换一次，REF1 correction只叠加一次；没有附加J.T F_Internal通道。

冻结同状态torque重构误差{structure['execution']['torque_reconstruction_error']:.6g}，含非零独立学习历史的编号置换力矩误差{structure['execution']['permutation_torque_peak']:.6g}，权重更新误差{structure['execution']['permutation_nonzero_RBF_weight_update_peak']:.6g}。新鲜RBF静态配置与原C13完整归档相同，未通过inherit_n2掩盖N3新鲜初始化差异。

真正apply端口在G1–G7通过后清除全部理想支撑、设置原夹爪PD及原mount端口、写每臂唯一力矩、原必要mj_forward、一次mj_step，然后采集已完成包。不通过旧G2-B失败JSON驱动，也不篡改旧Gate。

原RM65范围仍是离线诊断/执行前拒绝，不把原MJCF并未启用的arm range说成已有在线限位器；未加机械关节clamp。原80Nm、执行器范围、finite/weld/solver、HF端点/RBF规则保持。没有放宽限幅。
'''
    rp=refs['results'];rawref=rp['STATIC'].get('raw_REF1_frozen_input_probe',{})
    docs['REFERENCE_TRANSITION_AND_SAFETY.md']=f'''# 独立参考过渡与实际前缀约束

新增TransitionHF仅包装原HF输出接口；内部仍用同一Contact Residual、force、M/D/k0/ke/rho/RK4/clip状态。原R1/C2依旧OFF、gamma直接接管，不能称恢复R1资格。

预先固定duration=.2s（原R1 duration静态数值作为独立接口时间，不启用R1协议）。声明事件8.5、9.5、14.5、17、25、26、32s。事件内将原始jet与从原接口端点出发的quintic anchor作五次权重混合，正确包含w_dot/w_ddot；事件外逐位回到原raw jet。实际D1触发8.5窗口，低速D2按其声明9–11s测试时钟触发9.5窗口；没有把该短探针当原任务17/25s切换认证。

每个实际HF和REF1 force-reference的相邻x/v/a都按原五次桥定义检查完整1ms区间；不通过在apply前拒绝。位置/速度原限幅不变，原接口未给独立加速度硬限幅，只记录六轴a。该连续参考契约是已发出jet间的C2连接，不等于连续物理EEF误差证明。

独立重放实际残差序列，原HF内部x/v/a最大差均0；非事件窗口输出差0。D1最大p/v限幅比{rp['STATIC']['actual_position_ratio']:.6f}/{rp['STATIC']['actual_velocity_ratio']:.6f}；D2为{rp['SHORT']['actual_position_ratio']:.6f}/{rp['SHORT']['actual_velocity_ratio']:.6f}，保留所有区间。

在相同已记录raw HF输入上独立重建未过渡的100Hz REF1参考，其静态窗口速度桥比例{rawref.get('velocity_ratio',float('nan')):.6f}，超过1；实际发出的参考最大比例0.921087。这支持过渡接口在该输入序列的作用，但不是未适配控制器的反事实物理性能实验，未据此声称改进Internal或稳定性。

未实际运行的原任务17/25/26/32s窗口只有软件探针，没有长任务实际连续性证据。G7的PASS只限必要前缀/逐步拒绝能力，不能绕过G5把之后任务称安全合格。
'''
    docs['N3_STATIC_AND_SHORT_WINDOW.md']=f'''# 实际承载与短运动

G1-v2合法抓持状态初始化，三weld激活；不存在经过认证的N3零秒预抓取流程。D0 shadow不施加力矩，D1另用未被shadow更新污染的新鲜状态。

D1：500个1ms真实积分，无payload qfrc/xfrc理想支撑、无外部support接触。末100ms总接触Fz={static['physical_support']['last_mean_vertical_contact_N']:.9f}N，重力2.4525N。位置RMSE/峰值{m0['position_RMSE_m']*1000:.6f}/{m0['position_peak_m']*1000:.6f}mm，姿态RMSE/峰值{np.rad2deg(m0['orientation_RMSE_rad']):.6f}/{np.rad2deg(m0['orientation_peak_rad']):.6f}deg。真实自主承载的运动学和力平衡证据成立；其中早期Moment测量不能无条件延用G2A资格。

D2：从同一D1终态完整控制历史开始，2000个真实步，固定2mm/1mm/1mm低速位置变化和小幅姿态变化。位置RMSE/峰值{m1['position_RMSE_m']*1000:.6f}/{m1['position_peak_m']*1000:.6f}mm，姿态{np.rad2deg(m1['orientation_RMSE_rad']):.6f}/{np.rad2deg(m1['orientation_peak_rad']):.6f}deg，所有样本3mm/2deg内。2000个姿态逐一检查没有额外payload/夹爪碰撞；独立Moment探针μNm量级差异。

两窗均无solver warning、nonfinite、weld失效或持续饱和。共2500个真实积分，发现混合接触Moment问题后新增物理步0。G8/G9保存已完成的承载/运动事实，不能覆盖G5失败并授予整体闭环资格。
'''
    docs['N3_FULL_TASK_REPORT.md']='''# 三臂完整协作任务：NOT_RUN

G5在真实接管出现mixed weld+finger contact的Moment语义问题。故没有启动T0或T1长任务，没有N3_PRIMARY_ONLY_TASK.npz、N3_FULL_CONTROL_TASK.npz，也没有任何Circle/Disturbance/Recovery实际性能指标。

原三臂模型没有已认证0–8.5s自主预抓取；若将来前置门槛通过，只能先从已认证自主抓持状态执行GRASP_PHASE_TASK_VALIDATION，并保持P8-A8真实8.5–36s时间窗。不能将G1理想支撑200ms或本轮500ms静态窗口当成完整预抓取。

尚待任务定义为原weld_hold/lift/final_hold/Circle/transition/Disturbance/Recovery。附件将8.5–17写Circle及17–25写Disturbance，与真实档案相反，本轮未据此改任务。扰动预定复制原局部六维mount端口至三台基座，不乘3、不换白噪声、不换随机种子。没有实际扰动任务可供性能比较。
'''
    docs['N3_COMMON_INTERNAL_EVALUATION.md']=f'''# 物理Common/Internal与适用限制

正式接触wrench顺序[F,T]，机械臂→载荷、世界平行轴、各自实际EEF点。G按实际COM及实际EEF建立6×18；P_I=I−G.T solve(G G.T,G)，rank12，Internal为完整18维投影。代价J=.5*.001Σ(||Force||²+{WEIGHT:.15g}²||Moment||²)。12D Relative运动与12维Physical Internal kernel不同。

物理Common同时记录各局部Primary期望wrench、local0 canonical物体参考（含重力并搬到实际COM）、以及实际拼接desired contact的G F_des。正式eW以canonical Primary参考为准，另存拼接参考误差，不能用EEF命令Common残差替代真实wrench误差。

D2各臂Internal Force norm RMS [N]：{m1['Internal_force_norm_RMS_per_arm_N']}；Moment norm RMS [Nm]：{m1['Internal_moment_norm_RMS_per_arm_Nm']}。短窗估计J18={m1['JI18']:.12f}，Force积分{m1['JI_force']:.12f}，加权Moment积分{m1['JI_moment_weighted']:.12f}。逐样本空碰撞检查及独立Moment探针支持其已测条件。

D1保存原Formal输出的完整积分{m0['JI18']:.12f}，但早期Moment受mixed-contact校准偏差，不能标为已准确认证的真实全18D Internal积分。所有样本保留，没有删除接管区间来获得PASS。

没有T0/T1对照，REF1的独立Internal收益、执行成本代价与完整任务作用均NOT_TESTED。禁止用这些短窗18D值与旧双臂12D J208.622338相减宣称泛化性能提升。
'''
    docs['N3_GENERALIZATION_ASSESSMENT.md']='''# 泛化判断

数学：n维Primary/原分配原则、6(n−1) Relative、n维LEGACY_EEF及编号置换/世界运动学旋转、非对称几何代数探针通过。

软件：G2-B核心复用，注册表/机器人数量/几何驱动，三方100Hz和本地逻辑1kHz通过；没有第三臂特殊反馈增益或符号补丁。机器人还需要明确的静态动力学/RBF先验与传感器注册；第三臂沿用未学习的模板0，不声称任意硬件只传一个n就已辨识完毕。

物理：已测正三角形中完成500ms无理想支撑承载与2s小幅运动。运动/力平衡事实不等于整个测量—控制联合架构已认证。真实mixed-contact暴露Moment测量语义边界，G5失败；长任务、原Circle/扰动和同构型T0/T1效果没有证据。

世界旋转只验证运动学运输，未声称各轴各向异性反馈增益对任意物理姿态有相同性能。非对称构型仅代数探针。当前不能宣称该方法已完成跨任意n/构型的物理泛化。
'''
    docs['PROTECTED_FILES_AUDIT.md']=f'''# 保护与版本差异

本轮epoch对{protected['count']}个原有文件逐一哈希，最终差异={differences}。旧G1-v1/v2、G2-A、G2-B、G2-BR0、P8-A8及生产demo/控制器/模型/历史结果均未覆盖。新增仅developsuit/g2b2_n3和本结果目录。

与任务文字不同处均有依据：G1-v2 elbow-up路径替代段落误写的v1；任务时序采用P8-A8真实17/26/32s阶段；“5Hz参考整形”按实际k0/M基底频率解释，没有凭空加低通；当前demo低D白噪声保持，研究仍冻结C13。G1单位1N预载仅离线数学测试，运行幅值0。

本轮新增LEGACY显式入口、Secondary执行旁路接口（T0未运行）、事件参考transition、真实apply/日志、数学/回归与接触诊断。旧函数无源文件修改，compute私有副本仅增加Secondary旁路并将审计包络计算换为等价保守快速途径；原控制算术不变。过渡是独立新机制且n2回归关闭，不能把物理结果称完全无新增接口机制的原算法证明。

首次非通信tick回归harness派生缓存不同已记录，发生于0个N3物理步之前。首次混合接触测量问题由已保存短窗离线发现，最早瞬态完整native/controller checkpoint此前未保存：保留FIRST_MIXED_CONTACT_RECORDED_SAMPLE.npz中的原始首帧q/dq/命令/参考/RBF诊断，以及全部逐步数据和初/终完整历史，另存冻结重建证据；不冒充瞬态native bit-exact恢复。发现后没有新Applied物理积分。
'''
    docs['NEXT_STAGE_DECISION.md']='''# 下一步决定

G2B2-N3-STRUCTURE-FAIL，具体为G5在实际mixed-contact域未通过。G1(n2回归)、Primary、Relative、通信、执行结构及必要已测参考边界通过；G8/G9记录真实已完成承载/小幅运动。G10 NOT_RUN，G11 NOT_TESTED。

停止本轮长任务，不改Observer内核、不关闭碰撞、不改gripper/控制增益、不加预载、不放宽约束、不进行参数救援。需要先独立解决并资格验证weld伪couple与真实碰撞力矩并存时的测量语义/可辨识性，再重做联合G5与后续物理门槛。

之后才可重新授权/开展N3协作段T0/T1。当前不授予完整任务资格或REF1 Internal收益结论，不自动进入非对称构型或优化。
'''
    answers=[
        '1. 是。通用LEGACY n=2最大差2.84e-14，原P8-A8归档144字段重新核对全部0差。',
        '2. 是。同一NTSMC、名义物体动力学与RBF规则；物体级补偿按n归一化，未复制三份完整负载。',
        '3. 是。静态pinv与动态H_C.T分配原则及真实COM力臂通过代数重构；本地缓存差异另记录。',
        '4. 是。两组六维模态独立，完整12D Relative，无平均成单模态。',
        '5. 是。世界EEF raw减均值，幂等/对称/rank12，真实三本地输出拼接Common也到浮点精度。',
        '6. 未重复。COM坐标只构造Relative中间状态，有限运输一次、EEF投影一次、Primary叠加一次。',
        '7. 是。实际wire、序号、缓存与50/200个物理窗同步epoch记录，另500tick逻辑测试。',
        '8. 防火墙未发现。远端真值变更不更新包时本地力矩不变；不以同进程全真值做1kHz投影。',
        '9. 是。HF、学习权重、积分、测量缓存独立；第三臂仅复用静态先验模板，非共享学习状态。',
        '10. 是。18执行器互斥，统一qdd/名义惯量/RBF只一条输出，request=actuator_force。',
        '11. 是。500ms真实承载，无理想支撑/外部载荷接触；末段接触合力2.46083N对重力2.4525N。',
        '12. 是。真实2s小幅位姿运动完成，所有样本3mm/2deg内；不等于原Circle/扰动任务。',
        '13. 已测500ms+2s参考区间通过，原HF重放一致；17/25s等长任务切换尚未实测，不能整体授予长程参考资格。',
        '14. 未运行。真实接管出现超出原G2A测量资格的混合碰撞Moment条件，G5失败后停止。',
        f"15. 静态位置RMSE{m0['position_RMSE_m']*1000:.6f}mm；短运动{m1['position_RMSE_m']*1000:.6f}mm、姿态{np.rad2deg(m1['orientation_RMSE_rad']):.6f}deg；无长任务指标。",
        '16. 短运动各臂Force/Moment norm RMS见N3_COMMON_INTERNAL_EVALUATION.md；静态Moment积分含已发现测量偏差，完整任务值不存在。',
        '17. 未评估独立作用。T0/T1都未开始，不能由T1单独短运动证明REF1改善。',
        '18. 未知。同构型任务对照NOT_TESTED，无收益百分比或跨n总积分比较。',
        '19. 已识别几何/实例数变化及mixed-contact测量边界；增益未变。另有显式transition接口，作用时窗和偏差单独保存，不能混称只改变n。',
        '20. 数学/软件推广成立；物理仅已测正三角形的承载和小幅运动演示。联合测量门槛、完整任务和任意构型泛化尚未通过。'
    ]
    lines=['# G2-B2：三臂LEGACY_EEF迁移与门槛结论','',f"最终分类：**{gates['classification']}**。原因是本轮真实接管的新混合接触Moment域G5失败；不是沿用旧COM候选回归FAIL。",'',
        f"已完成n2严格回归、n3结构及参考探针、500ms自主承载和2s真实运动，共2500物理步。长任务与T0/T1均未启动。接触counterexample Moment峰值{c['formal_total_moment_error_peak']:.6f}Nm，预测偏差解释到{c['moment_bias_reconstruction_peak']:.6g}Nm残差。",'',
        '|Gate|状态|','|---|---|']
    lines.extend(f"|{name}|{v['status']}|" for name,v in gates['gates'].items())
    lines.extend(['','## 必须回答的20项','', '\n\n'.join(answers),'','## 主要交付与限制','',
        '[测量根因](N3_OBSERVER_AUDIT.md)、[承载与短运动](N3_STATIC_AND_SHORT_WINDOW.md)、[参考过渡](REFERENCE_TRANSITION_AND_SAFETY.md)、[完整任务未运行](N3_FULL_TASK_REPORT.md)、[版本和保护](PROTECTED_FILES_AUDIT.md)、[下一步](NEXT_STAGE_DECISION.md)。',
        '',f"所有原有{protected['count']}文件未改={not differences}。测量瞬态原native逐tick warmstart未全存，冻结重建与原记录有小量差异，已明确披露；没有把它当精确轨迹重放。没有修改Observer或模型来回避门槛。"])
    docs['REPORT_zh.md']='\n'.join(lines)
    docs['REPRODUCE.md']='''# 复现

环境/home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python，命令前设置PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1。独立重跑先设置新的空G2B2_OUT；不覆盖本历史输出。

```bash
python -m developsuit.g2b2_n3.common
python -m developsuit.g2b2_n3.regression
python -m developsuit.g2b2_n3.structure
# 仅前置G1–G7全部通过才允许物理前缀
python -m developsuit.g2b2_n3.physical static
python -m developsuit.g2b2_n3.physical short
python -m developsuit.g2b2_n3.contact_audit
python -m developsuit.g2b2_n3.analyze
python -m developsuit.g2b2_n3.reports
python -m unittest developsuit.g2b2_n3.test_qualification -v
python -m developsuit.g2b2_n3.plots
```

本归档G5已经失败，不可继续task或手改Gate。只有独立测量资格解决且所有前置Gate重过，才可在新隔离输出中使用physical task入口。它会在创建任务状态前检查G1–G9，当前明确拒绝。没有零秒N3预抓取，不能以该入口名义伪造完整自主抓取。

regression的第二tick是相同冻结物理下的软件时钟/完整派生缓存比较，不是真实积分。contact_audit只重建q/dq/已保存控制并forward、geometry-only fwdPosition，不调用mj_step。它不是原瞬态完整warmstart精确恢复；参考分析则使用真实记录的完整虚拟jet与原HF状态重放，所有实际区间保留。
'''
    for name,text in docs.items():(OUT/name).write_text(text.strip()+'\n')
    sources=list((ROOT/'developsuit/g2b2_n3').glob('*.py'));hashes={}
    for p in sources:
        ast.parse(p.read_text());dest=OUT/'source_snapshot'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest);hashes[str(p.relative_to(ROOT))]=sha(p)
    write(OUT/'SOURCE_HASHES.json',hashes)
    write(OUT/'ARTIFACT_INDEX.json',dict(classification=gates['classification'],reports=list(docs),
        raw_files=sorted(str(p.relative_to(OUT)) for p in OUT.rglob('*.npz')),
        plots=json.loads((OUT/'PLOT_MANIFEST.json').read_text()) if (OUT/'PLOT_MANIFEST.json').exists() else [],
        physical_steps=2500,task_steps=0,source_snapshot='source_snapshot',tests='TEST_RESULTS.txt'))
    print(gates['classification'],'physical2500 task0; protected',protected['count'],'differences',differences,flush=True)


if __name__=='__main__':run()
