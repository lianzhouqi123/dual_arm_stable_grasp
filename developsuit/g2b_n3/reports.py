"""Current-source audit and G2-B deliverables, including the failed gate."""
import csv
import re
from .common import *


def run():
    g=json.loads((OUT/'GATE_RESULTS.json').read_text());s=json.loads((OUT/'STRUCTURAL_RESULTS.json').read_text())
    bounds=json.loads((OUT/'N3_OFFLINE_REFERENCE_BOUNDS.json').read_text())
    match=json.loads((OUT/'N2_MATCHED_REPLAY.json').read_text());protected=json.loads((OUT/'PROTECTED_FILES_HASHES.json').read_text())
    cfg=frozen_config();cfg['actual_primary']=match['config'];cfg['RBF_config_sha256']=sha(demo.RBF_CONFIG_PATH)
    cfg['RBF_static_prior_indices']=[0,1,0];cfg['RBF_third_arm_note']='fresh zero learned weights/integrator, cloned unchanged static arm1 prior; not a fitted n3 configuration'
    write(OUT/'FROZEN_CONTROLLER_CONFIG.json',cfg)
    write(OUT/'FROZEN_RBF_CONFIG.json',json.loads(demo.RBF_CONFIG_PATH.read_text()))
    pages={}
    def put(name,text):
        pages[name]=text.strip()+'\n';(OUT/name).write_text(pages[name],encoding='utf-8')
    audit_rows=[
        ('Object fusion','developsuit/controllers/rbf_v3.py','NominalPayloadGraspEstimator','N2-HARDCODED','two fixed grasps and dataclass fields; _mean_pose helper already supports n normalized hemisphere quaternions'),
        ('Primary common terms','developsuit/controllers/rbf_v3.py','DeployableCommonPD.common_terms','N2-HARDCODED','sum/sqrt2 -> sum/sqrt(n); object dimension remains6'),
        ('NTSMC scalar law','developsuit/controllers/rbf_v3.py','regularized_terminal_map / terminal_jacobian','N-READY','reuse original alpha/epsilon/lambda/kr/ks unchanged'),
        ('Common object inertia','developsuit/controllers/rbf_v3.py','object_inertia_command / common_kinematics','GEOMETRY-DEPENDENT','same6D inertia algebra; H_C and stacked rigid maps become n-wide'),
        ('Gravity allocation','developsuit/controllers/rbf_v3.py','minimum_norm_static_contacts','N2-HARDCODED','same pinv G rcond1e-12; noQP; gravity once'),
        ('Operation wrench allocation','developsuit/controllers/local_fullband_admittance_fast.py','desired=static+u_P/sqrt2','GEOMETRY-DEPENDENT','same H_C.T effort, not a new pinv operation allocator'),
        ('Contact residual','developsuit/controllers/local_fullband_admittance_fast.py','node.observe(raw-desired)','MEASUREMENT-DEPENDENT','full local Physical Contact Residual; no Common/internal-only filtering'),
        ('Six-axis HF','developsuit/controllers/local_fullband_admittance_fast.py','FastFullBandCore.observe','N-READY','one independent original core per arm; P8A8nonlinear candidate frozen'),
        ('REF1 transport','developsuit/controllers/relative_admittance_reference.py','motion_jets / to_common / from_common','N-READY','reuse finite log and moving COM transport, no raw absoluteEEF subtraction'),
        ('REF1 single relative mode','developsuit/controllers/relative_admittance_reference.py','RelativeAdmittanceReference.receive','N2-HARDCODED','sqrt2 difference -> fixed Helmert n-1 modes'),
        ('REF1 Common rejection','developsuit/controllers/relative_admittance_reference.py','correction=raw-raw.mean(axis=0)','UNCERTAIN','proved incompatible with COM-zero and strict n2 equivalence; this is the failedB1'),
        ('COMM100 Primary','developsuit/communication/comm100_interface.py','MinimalEEFPacket / CausalEEFPacketSmoother','TIMING-DEPENDENT','generic sender header; original causal smoother per directed neighbor'),
        ('REF1 coordinator','developsuit/controllers/relative_admittance_reference.py','receive/sample epoch age','TIMING-DEPENDENT','serialized3-party aligned rounds, own caches per receiver, Taylor2/constant-velocity prediction'),
        ('Observer factory','developsuit/g2a_n3/measurement.py','NArmAcquisition / NArmWrenchEstimator','MEASUREMENT-DEPENDENT','unchanged certified kernels, replay3800 saved packets'),
        ('Arm dynamics','developsuit/controllers/rbf_v3.py','MovingBasePinocchioArm','N-READY','explicit registered body/joint/gripper per arm; independent Pinocchio data'),
        ('Joint acceleration / self inertia','developsuit/controllers/common_centered_eef_admittance_v1.py','execute_incremental_arm_reference','N-READY','Primary+REF1 once; original damped J#, Mqq and bias'),
        ('RBF law / factory','developsuit/controllers/rbf_v3.py','RBFV3LocalArm / _phase_b_controllers','N2-HARDCODED','law unchanged; new independent state factories with existing static priors'),
        ('R1/C2','developsuit/controllers/local_fullband_admittance_fast.py','FastLifecycleRecovery','TIMING-DEPENDENT','candidate OFF/OFF gamma1; no3-party R1 safety claim'),
        ('Logging / Internal','developsuit/controllers/local_fullband_admittance_fast.py','12D plot basis and2-arm rows','N2-HARDCODED','N3 wrench18D / kernel12D; separate from12D Relative motion')]
    with (OUT/'N3_ADAPTATION_MATRIX.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['component','source','actual_path','classification','adaptation_or_evidence']);w.writerows(audit_rows)
    evidence=[];pattern=re.compile(r'range\(2\)|reshape\(2|SQRT2|1-arm|1 - arm|raw-raw.mean|raw - raw.mean|\(2, 6|\(6, 12')
    for source in sorted({r[1] for r in audit_rows}):
        for line,text in enumerate((ROOT/source).read_text().splitlines(),1):
            if pattern.search(text):evidence.append(dict(source=source,line=line,text=text.strip()))
    write(OUT/'N2_SOURCE_SHAPE_EVIDENCE.json',evidence)
    put('CURRENT_N2_CONTROL_CALL_GRAPH.md',r'''# 当前双臂路径与冻结候选

实际生产demo入口为`demo_local_fullband_admittance_full_demo -> _attach_fullband -> FastFullBandAdmittanceController.step`；G1修正已在rbf_v3及fixed_shape_numerics内生效。P8-A8优化研究入口是`p8_a8.run.wrapped_segment -> JointAdapter/JointReference`，C13=(1.65,1.8,1.8)，研究reference与现生产REF1都在EEF还原后执行`raw-raw.mean(axis=0)`。

```mermaid
flowchart TD
 A[Own current EEF/q/dq and cached local sensor packet] --> O[G2A/current physical Observer]
 A --> C[100Hz motion publish; 5ms causal peer smoother]
 C --> F[Own fresh + communicated peers -> nominal object fusion]
 F --> P[Common NTSMC / one payload inertia / G1 COM-to-EEF]
 P --> W[pinv static gravity + H_C transpose operation effort]
 O --> R[Physical Contact Residual: contact minus desired]
 W --> R
 R --> H[Local6D Full-Band HF at1ms]
 H --> X[100Hz local log-reference/actual packets]
 X --> M[Taylor2 reference + constant velocity actual]
 M --> E[Relative P/D -> geometric EEF correction]
 E --> Z[Old extra EEF arithmetic mean removal]
 P --> U[Primary EEF acceleration + REF1 once]
 Z --> U
 U --> J[Original damped J# and nominal inertia]
 J --> B[Own RBF features / own weight update]
 B --> T[Own actuator torque block]
```

Formal Observer读取的是已完成t−1ms缓存，不从weld反力读取控制输入。REF1当前peer真值只在100Hz进入；中间时刻使用缓存预测。Primary亦用自己的当前状态与因果平滑后的peer包。代码证据逐行见N2_SOURCE_SHAPE_EVIDENCE.json。

本轮按明确任务要求另存P8-A8非线性d10候选：M/D/k0/ke与速度帽从归档读取，rho=.60，gF1.65，REF1 2.5Hz/P=D1.8，R1/C2均OFF。当前demo已被用户改为较新的线性低阻尼D，保持原文件，不用它替代本轮冻结候选；也未覆盖任何生产默认。
''')
    put('PRIMARY_N3_MAPPING_AUDIT.md',f'''# 三臂Primary映射

`primary.ObjectEstimator`从全部n个EEF/抓取先验产生物体位姿候选。复用原hemisphere符号对齐后归一化S3 chordal均值，输出有效SO(3)；不无约束平均欧拉角或未归一化四元数。n=2采用同一原helper，非重新设计状态融合。物体twist字段仍沿用原EEF twist平均语义；COM运动twist由原Common刚体变换解出，不把O当COM。

G1刚体加速度原语直接复用，每臂r_i=p_Ei−p_COM，包含alpha×r和omega×(omega×r)。24组纯平移/角加速度/非零角速度及复合输入的最大运输误差{s['primary']['COM_to_EEF_peak']:.6g}；物体位姿最大平移误差{s['primary']['pose_position_peak']:.6g}m、旋转误差{s['primary']['pose_rotation_peak']:.6g}rad。只改变第三臂EEF位置3mm时融合位置变化1mm，证明第三臂未遗漏。

NTSMC的alpha/epsilon/lambda/kr/ks、3Hz reaching、自惯性Jacobian阻尼.03以及原object_inertia_command公式均保持。变化只有n归一化与几何栈；载荷物体惯性只构建一次，各臂自身惯性分别计算，不复制完整载荷动力学。

N3_PRIMARY_MAPPING.npz逐项保存pose/twist/COM加速度、radii、每臂期望/实际映射、G及重构量。这里是数学资格，未运行自主承载。
''')
    put('GRASP_ALLOCATION_AND_PRELOAD.md',f'''# 实际分配器与预载

原P8-A8不是统一QP或加权分配器：静态重力用`pinv(G,rcond=1e-12) @ [0,0,mg,0,0,0]`；动态operation wrench先通过Common惯量坐标得到u_C，再用H_Cᵀ分到各EEF，即每臂u_C/sqrt(n)。本轮分别推广这两条实际路径，未把动态分配换成新伪逆或QP。

三臂G为6x18、秩6、核维12。动态合wrench重构峰值误差{s['primary']['operation_reconstruction_peak']:.6g}，静态重力{s['primary']['gravity_reconstruction_peak']:.6g}。SVD仅保留原rcond阈值，无新正则项；报告的残差是实际浮点误差，不把载荷重力补偿n次。

旧计划的“G1径向预载”需要区别用途：G1的1N是离线nullspace检验方向，未认证为最低安全摩擦预载，也不是P8-A8运行时新增力。原控制无显式径向预载幅值，因此本轮运行候选幅值保留0；仅用单位1N验证三角形径向向内方向，GF_I峰值{s['primary']['unit_preload_closure_peak']:.6g}。没有为了三臂运行而偷偷加1N。

frame为world，接触Moment关于各EEF，operation合wrench关于估计COM；方向机器人作用于载荷。desired contact=static gravity contact+operation contact+explicit preload0。REF1执行反馈不加入desired contact，不从residual扣tracking或REF1修正，不启用A9 Common残差剔除。

这里“不得再扣tracking反馈”不应误读为删除实际源码desired中的u_P/sqrt(n)：原u_P本来就是NTSMC生成的operation effort，本轮按真实P8-A8路径保留它。没有在完成contact−desired后再扣独立tracking项，也没有把REF1执行修正当作期望wrench。
''')
    put('REF1_N3_RELATIVE_MODE_DERIVATION.md',r'''# 通用Relative运动模态

固定Helmert生成：第k列（k从1到n−1）前k行为1/sqrt(k(k+1))，第k+1行为−k/sqrt(k(k+1))，其它为0。故H2=[1,−1]ᵀ/sqrt2；H3列正是[1,−1,0]/sqrt2和[1,1,−2]/sqrt6，没有QR任意符号。

各臂先沿原motion_jets/to_common/actual_departure算法，把有限局部偏差及导数运输到统一名义载荷COM的log运动坐标。Reference、actual、velocity和acceleration同用`Hᵀ⊗I6`；不是不同抓取点的绝对EEF相减。

模态z_R=(Hᵀ⊗I6)z，大小(n−1)x6。两组模态共同使用原2.5Hz、P=D=1.8：a_R=ddot z_ref+1.8*(2omega)*e_dot+1.8*omega²*e。重构owned command=(H⊗I6)a_R，因1ᵀH=0，先在统一COM坐标剔除Common，再分别做原非线性几何还原。没有第三组冗余两两差分，没有把两模态平均成6D，也没有额外Internal torque。

不同编号会旋转模态坐标：置换P时z_R'=(HᵀPH⊗I6)z_R。应要求重构物理臂命令等变，不要求模态逐元素不变。N3_RELATIVE_MODE_TESTS保存12组零/纯Common/单模态/双模态及置换输入输出，其中7组含非零名义角速度/角加速度和移动COM变换。N3_EXECUTION_PERMUTATION另用非零独立RBF/积分/HF/reaching软件状态检验完整力矩和更新。

这里12D是Relative motion的log坐标；Physical Internal则是18D接触wrench经G零空间得到的12维子空间，两者不相互赋值。运动零Common也不能推断真实接触Common严格为零。
''')
    put('COMMON_REJECTION_AUDIT.md',f'''# Common剔除审计：阻塞资格的实质冲突

原实现`RelativeAdmittanceReference.sample`（研究版JointReference继承的对应原语也如此）在COM模态PD、几何还原和compose_local之后，做`correction=raw-raw.mean(axis=0)`。这是原始EEF坐标的算术均值剔除，消掉的是所有EEF相同加速度，不是一个刚性物体COM的共同运动。不同EEF半径下，旋转运动对应不同线加速度，不能用这种均值替代COM几何投影。

通过未修改的原类构造合法小参考：仅Relative z角度0.0003rad，末端虚拟位移/旋转远小于原限幅，名义物体静止。原最终EEF均值接近0，但逆原有限几何映射后COM均值为{s['relative']['legacy_n2_COM_mean']}（前三m/s²，后三rad/s²），最大{s['relative']['legacy_n2_COM_violation_peak']:.9g}。这不是浮点余量或真实wrench Common，也不需要物理rollout才能判别。

本轮正确COM候选取消这个额外EEF均值投影，直接将H模态的零Common命令作几何还原。逆几何恢复的COM残差最大{s['relative']['COM_mean_peak']:.6g}，重构误差{s['relative']['COM_recovery_peak']:.6g}。原双臂归档同状态比较却随之改变执行加速度、qdd、力矩、RBF特征与更新。

因此：严格复制原n2语义与正确COM剔除无法在同一政策下同时通过。保留旧策略的通用实现是诊断正对照，其算法边界匹配至浮点精度；它不被偷换为通过COM条件的候选。没有根据n分支让n2用旧策略、n3用新策略并宣称统一同配置通过，也未改生产基线或放宽B1。

这不否定P8-A8已有经验性能数字；那些结果对应其实际EEF-mean实现，只是不能当作正确COM零命令的证明。后续需要独立的双臂Common投影迁移/新基线资格，然后才继续本轮的严格回归与三臂物理短窗。

![Common反例](figures/06_Common_projection_counterexample.png)
''')
    c=s['communication'];e=s['execution']
    put('THREE_PARTY_COMMUNICATION_AUDIT.md',f'''# 三方100Hz及本地逻辑1kHz

每sender每100Hz轮次广播两个实际序列化包：Primary EEF pose/twist13个float64，32B header，总136B；REF1 own COM reference jet3x6与actual2x6共30个float64，总272B。header为sender/sequence/tick/timestamp/kind/valid。每个接收方独立反序列化、缓存全部同轮次包；自己的包亦按相同语义进入本地轮次，不计为远端wire流量。

本轮执行500个逻辑1ms tick、3个接收方共1500次sample、50轮真实encode/decode交换，600次远端包投递，总122400B。每轮按3x2条有向链路计量，没有把六条链路误算成只广播一次。严格按照记录的500tick/50epoch计算，最大包age9ms，接收方12D命令差异{c['receiver_command_difference']}。

Reference采用原二阶Taylor，actual采用原常速度预测；sample接口只有已收包、公共名义轨迹及静态几何，没有远端当前真实状态入口。Primary为每个有向邻居各建原5ms因果平滑器，自己的新鲜状态只用于自己的local controller。

不完整/未来/陈旧/重复/错误sender/截断wire/非100Hz tick/混合timestamp都显式拒绝。上一完整轮次只可用到age9，age10仍未齐时在输出力矩前停止，不读取新真值补包，不静默把异步三方当同期。

远端真值防火墙保持自身测量包和通信字节不变，只修改第三臂真实q/dq并重算冻结物理状态，在非通信tick本地0力矩差={e['remote_truth_local0_torque_difference']}，模态命令亦逐值不变。这里是软件时钟/冻结状态干预，不是物理1ms积分。

耗时记录：完整冻结N3 compute约{e['compute_wall_s']*1000:.3f}ms，各臂计入本地运动学/偏置/Primary/HF/REF1/执行/RBF的时间约{np.round(np.asarray(e['local_wall_s'])*1000,3).tolist()}ms，序列化与公共调度另含在总时间。这个Python参考候选尚非1ms硬实时实现；只验证了1ms逻辑时钟与10tick通信节拍，未将其宣称硬实时。
''')
    put('OBSERVER_INTERFACE_AUDIT.md',f'''# G2-A接口保持

直接复用G2-A的NArmAcquisition/NArmWrenchEstimator，源码未改。对原25个物理短窗的全部3800个已保存不可变包做重放，结果与G2-A formal逐值相等，最大差{s['observer']['maximum_delta']}。frame=world、Moment关于各自EEF、方向robot-on-payload、顺序[Fx,Fy,Fz,Tx,Ty,Tz]，样本在下一1ms可用的相位保持。

通用欧氏Physical Internal计算另用G2-A实际物理几何G重放，18D Internal/6D Common最大差分别{s['observer']['Physical_Internal_replay_peak']:.6g}/{s['observer']['Physical_Common_replay_peak']:.6g}，原始数据为N3_PHYSICAL_INTERNAL_REPLAY.npz。Runtime中的F_I_est18明确只用本地估计G作日志诊断，不作反馈，也不冒充实际闭环真几何Physical Internal指标。

保留当前完整distal标称惯量补偿、本地加速度代理、本地G/P相对旋转代理和MuJoCo3.11 native quaternion校准。仍不声称纯腕部F/T硬件资格。不按Arm1反号，不将weld ground truth接入反馈，不重新定义Physical Internal。

N3_OBSERVER_OUTPUTS明确标记来源是旧G2-A物理样本的重放，不是本轮新三臂闭环。冻结执行单点另用新采集的有效G1-v2状态，未用真值代替测量。
''')
    put('UNIFIED_EXECUTION_AUDIT.md',f'''# 统一执行与归属

每臂A_exec=A_Primary,G1+delta A_REF1；之后原execute_incremental_arm_reference以natural_hz=0执行，避免再加一次位置/速度反馈。使用原J阻尼.03、frame bias、Mqq与RBF律。先从旧tau_static扣旧tau_self，再加统一端口算出的tau_self，保持原算术顺序；不额外叠Internal torque。

三组actuator IDs={e['actuator_blocks']}，独立18维，按真实joint transmission索引，不假设连续排列。各自Pinocchio data、RBF权重/虚拟积分、HF状态均独立。第三臂静态RBF prior沿用未经调整的Arm1配置，学习权重与积分全新初始化为零，不复制第一臂学习历史；完整配置另存FROZEN_RBF_CONFIG。

冻结执行单点最大计算力矩{e['torque_peak_Nm']:.6g}Nm，有限且未超过80Nm；加速度合成残差{e['unified_acceleration_residual']:.6g}，力矩重构残差{e['torque_reconstruction_error']:.6g}。固定种子非零控制历史重编号后力矩误差{e['permutation_torque_peak']:.6g}、RBF更新误差{e['permutation_nonzero_RBF_weight_update_peak']:.6g}。这些均未施加到物理系统。

R1/C2保留C13 OFF/OFF，gamma每臂直接1；没有认证三方R1资格同步。原HF端点位移/速度、有限性、80Nm、actuator range保持；已核查G1关节范围和三个weld静态有效。单点离线C2连续桥最大位置/速度上限比例分别{e['offline_C2_position_ratio_max']:.6g}/{e['offline_C2_velocity_ratio_max']:.6g}；仅此单点通过不等于启用完整C2在线资格。

另对已保存500tick软件REF1参考的499段、每段三臂六维连续quintic桥核查，位置/速度上限比例峰值为{bounds['position_ratio_peak']:.6g}/{bounds['velocity_ratio_peak']:.6g}。这些固定测试轨迹符合原参考caps，但不作为任意极限输入的全局C2证明。Observer phase新增明确守卫：只有初始fresh包或已完成1ms包可读取，未来可用/陈旧/物理时钟不对齐在控制更新前拒绝。

Runtime.compute不写arm ctrl、不积分；Runtime.apply只有B1–B6及B8全部通过才可进入，并核查tick/time防重复。本次B1失败，因此实际施加/支撑撤除/载荷承载均未执行，不能把8.63Nm计算值当实际扭矩RMS。
''')
    rows=['|保存状态|旧策略兼容对照最大差|COM候选REF1加速度最大差|关节加速度最大差|最终力矩最大差Nm|',
        '|---|---|---|---|---|']
    for stage,r in match['results'].items():
        rows.append(f'|{stage}|{max(r["legacy_eef"]["errors"].values()):.6g}|{r["com"]["errors"]["REF1_correction"]:.9g}|{r["com"]["errors"]["joint_acceleration"]:.9g}|{r["com"]["errors"]["torque_requested"]:.9g}|')
    put('N2_REGRESSION_REPORT.md',f'''# n2严格matched回归：FAIL

从真实circle17s与disturbance26s原生快照分别恢复同一物理/测量/reaching/HF/RBF/通信历史，显式启用同一P8-A8 C13参数。对原生产路径、通用旧策略诊断对照、通用COM候选三者独立克隆；原控制step的最后mj_step被计数no-op替换，保持所有原算法边界运算，实际新积分0次。这不是新的轨迹性能对比。

逐项保存object pose/twist/COM/G、Primary effort、static与desired contact、实际测量和residual、HF x/v/a/force、Relative ref/actual/error/command、REF1 correction、最终EEF与qdd、RBF每块特征/权重/虚拟积分/更新计数和最终requested torque。原始N2_MATCHED_REPLAY.npz不是只比较Payload RMS。

{chr(10).join(rows)}

相同策略的通用化对照全部边界小于预设1e-9，证明问题不是n通用化、传感器或RBF公式移植误差。要求COM正确性的候选在Relative模态指令之前一致，差异从额外EEF均值投影处开始，随后真实传递到qdd、RBF特征和权重更新。逐项误差在JSON中，不将混合单位最大值当性能指标。

本轮没有把“同策略两者一致”的对照偷换成“COM候选同旧n2一致”；B1按原要求判FAIL。也没有为两种n静默选择不同投影规则来绕过同候选配置约束。

![逐边界回归差异](figures/13_n2_matched_boundary_differences.png)
''')
    put('N3_SHORT_CLOSED_LOOP_REPORT.md',r'''# 三臂物理短窗：未运行

B1严格n2回归失败，故A–F尚未全部通过。按照原计划门槛，G0正式shadow资格、G1撤支撑500ms自主承载、G2最多2s平滑运动均未启动。本轮mj_step实际调用0次；原n2 step中的2个积分入口均由no-op替代并记录，无隐藏预抓取或36s。

F6仅进行冻结G1-v2状态下的控制方程/执行归属计算，另有软件时钟的通信/防火墙测试，不作为G0/G1/G2通过证据。理想支撑没有撤除，未认证实际载荷重力由控制器承载。原模型、weld、质量、关节、碰撞和限幅没有修改。

不生成N3_SHORT_LOOP_TIMESERIES.npz。Payload RMS/峰值、各臂Physical Internal RMS、实际Contact、实际torque/rate、Common重构和weld动态残差均为NOT_RUN/null，见PHYSICAL_METRICS_STATUS.json；未用0填缺失，也未拿G2-A旧轨迹冒充新控制器结果。相关三张图仅为NOT_RUN信息面板。

后续应先在单独资格步骤中处理双臂Common剔除/新基线语义，再重新完成同一策略的n2回归；B1通过后才允许继续规定的物理短窗。这里没有以调增益、加预载或关安全限制来获取PASS。
''')
    put('PROTECTED_FILES_AUDIT.md',f'''# 代码与历史保护

本轮建立当前epoch保护快照，共{protected['count']}个原有项目文件，包含生产demo、控制器、G2-A测量核、G1-v1/v2模型/旧数据以及历史实验。最终差异={protected['differences']}，本轮已有文件未改。

新增源码仅developsuit/g2b_n3，新增数据仅results/g2b_n3_coordinated_control_architecture_v1。运行环境mujoco_warp_rl、MuJoCo3.11.0、固定1ms逻辑控制；未调用外部通信服务。

旧计划与当前实现差异：其G1-v2段落给出了v1路径，本轮实际使用已资格v2_elbow_up；当前demo已整合优化REF1且用户已切到线性低D，不再是“REF1仅存在研究入口”的旧状态。本轮依明确要求单独冻结P8-A8非线性C13，不回写生产。G2-A最新测量接口和两个传感器代理保持。

旧计划的径向preload1N仅是G1测试量，当前实际P8-A8没有该在线项，本轮保留幅值0并做单位方向闭合测试。当前原REF1额外EEF均值处理与COM规则冲突是本轮新发现，不通过重写原档案掩盖。旧P8-A8经验指标仍对应其实际实现。

两个固定软件历史重编号/远端状态干预均明确是冻结状态数学测试，没有改物理模型或执行轨迹。没有把逻辑1kHz宣称为硬实时1kHz。
''')
    conclusion=f'''最终分类：**{g['classification']}**。B1失败，B2/B3/B4/B5/B6/B8通过，B7未运行；不授予整体STRUCTURE-QUALIFIED或SHORT-LOOP-QUALIFIED。

关键原因是原双臂REF1的EEF算术均值剔除与任务要求的COM几何剔除不等价。通用旧策略对照与原n2全部算法边界一致到2.84e-14；正确COM候选最终力矩差约0.029–0.031Nm，并改变后续RBF特征/更新。不能用浮点容差、换策略或调整增益把这个差异说成通过。'''
    put('NEXT_STAGE_DECISION.md','# 下一阶段决策\n\n'+conclusion+r'''

不具备进入36秒正式泛化性能实验的资格。首先需要明确并单独认证双臂Common剔除的修正及其新基线，再完成同策略n2回归、500ms真实自主承载和最多2s运动资格。

本轮到此停止，不自动修改原n2生产控制、不运行物理短窗、不调NTSMC/RBF/HF/REF1参数，不启动36秒任务。已交付的通用候选供后续结构修正使用，不能直接部署成已验证控制器。
''')
    answers=[
        '三臂Primary的数学映射、归一化、COM力臂、载荷单次补偿和实际分配原则通过；尚无物理承载证据。',
        '两个六维Relative模态通过。H3固定正交，两模态均独立，12D motion不混用Physical Internal。',
        '三方100Hz实际序列化与独立缓存通过500个软件逻辑tick检查，不是仅看配置变量。',
        '非通信tick的本地计算只读自己的当前状态及缓存远端包；远端真值变更但自身测量/包冻结时，本地力矩不变。Python执行耗时不能称硬实时1kHz。',
        '正确COM候选保持命令级Common控制权；原n2的额外EEF均值处理不满足这一几何条件，形成B1冲突。',
        'G2-A接口未改，3800个已认证物理测量包重放逐值一致，仍需要原加速度/相对旋转代理。',
        '不能。兼容旧策略的通用化恢复原n2；正确COM策略会改变实际n2执行，所以严格B1失败，未偷换定义。',
        '未运行真实自主承载和平滑运动，不能回答能稳定承载。B1门槛禁止继续相应物理阶段。',
        '尚需处理原双臂Common投影/新基线迁移、严格回归、支撑退出、夹爪/基座实际执行协议和短时运动资格；第三臂静态RBF prior适用性也未做性能优化或鲁棒性认证。',
        '不具备36秒正式泛化资格；必须先解决上述回归冲突并通过规定物理短窗。']
    main='# G2-B：三机器人控制结构适配与资格报告\n\n'+conclusion+'\n\n## Gate结果\n\n|Gate|状态|\n|---|---|\n'
    main+='\n'.join(f'|{key}|{r["status"]}|' for key,r in g['gates'].items())
    main+='\n\n## 完成的实现与证据\n\n通用n维ObjectEstimator/Primary、固定Helmert模态、独立三方通信轮次、G2-A采集/估计、每臂原HF核心、独立RBF及统一执行端口已实现；生产文件未改。三臂12D Relative与18D接触Internal保持分离。\n\n'
    main+=f'24组刚体运输误差{s["primary"]["COM_to_EEF_peak"]:.5g}；动态wrench重构误差{s["primary"]["operation_reconstruction_peak"]:.5g}；COM投影逆恢复误差{s["relative"]["COM_recovery_peak"]:.5g}；非零控制历史重编号力矩误差{e["permutation_torque_peak"]:.5g}；Observer重放误差0。软件通信500tick/50epoch、packet age0–9ms，远端防火墙本地力矩差0。\n\n'
    main+='冻结执行单点约8.63Nm并未实际施加。真实新MuJoCo积分0步，没有撤支撑，没有新Payload/Internal RMS。图10–12明确标NOT_RUN，不以归档数据假冒短闭环。\n\n## 最终十个问题\n\n'
    main+='\n\n'.join(f'{i+1}. {answer}' for i,answer in enumerate(answers))
    main+='\n\n## 交付入口\n\n[回归报告](N2_REGRESSION_REPORT.md)、[Common冲突推导](COMMON_REJECTION_AUDIT.md)、[原参数和源码保护](PROTECTED_FILES_AUDIT.md)、[短窗未运行说明](N3_SHORT_CLOSED_LOOP_REPORT.md)、[完整数据索引](ARTIFACT_INDEX.json)。\n\n'
    main+='测试程序通过表示证据及检测器可复核，不表示B1通过；GATE_RESULTS.json是资格结论的权威入口。\n'
    put('REPORT_zh.md',main)
    put('REPRODUCE.md',r'''# 可复核命令

环境：`/home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python`。每条命令前设置`PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`。

```bash
python -m developsuit.g2b_n3.matched
python -m developsuit.g2b_n3.structures
python -m developsuit.g2b_n3.reference_bounds
python -m developsuit.g2b_n3.gates
python -m unittest developsuit.g2b_n3.test_structure -v
python -m developsuit.g2b_n3.plots
python -m developsuit.g2b_n3.reports
```

这些是冻结状态/软件逻辑时钟计算，真实积分为0；matched把原n2最后积分入口替换为计数no-op，structures全程把mj_step替换为禁止函数。不要把它们当物理rollout。

本归档已有结果；独立重跑时使用新隔离结果目录（common.OUT），禁止覆盖历史结果。prepare只对空目录执行，先建立本轮当前保护epoch；以新包源码快照、冻结P8-A8 config、G1-v2和原阶段快照来源及其SHA重现。

N2_MATCHED_REPLAY.npz逐状态/策略/算法边界命名；N3_PRIMARY_MAPPING保存原输入和重构；N3_RELATIVE_MODE_TESTS保存模态/几何逆映射；N3_COMMUNICATION_TIMELINE保存全部wire bytes/接收序列；N3_EXECUTION_PERMUTATION保存非零控制历史及每块RBF前后权重；N3_OBSERVER_OUTPUTS注明来源为G2-A重放。

目前Gate B1明确失败，Runtime.apply拒绝实际驱动。不得手工改Gate JSON绕过500ms/2s门槛。需要先独立认证投影修正/新n2基线，届时才可重新进行后续物理资格。没有N3_SHORT_LOOP_TIMESERIES.npz就是正确的未运行状态。
''')
    # File-level field semantics, including absent physical performance data.
    write(OUT/'DATA_SEMANTICS.json',dict(scope='all currentG2B measurements are mathematical/frozen-state/software-clock diagnostics; physical steps0',
        force_order=['Fx','Fy','Fz','Tx','Ty','Tz'],contact_direction='robot-on-payload',contact_frame='world',contact_moment_reference='ownEEF',
        common_wrench_reference='estimated payloadCOM',mode_dimension=[2,6],mode_frame='nominal moving payloadCOM log-motion coordinates',
        physical_internal_not_equal_motion_modes=True,torque='requested, never applied',clock='software logicaltickdt1ms; no wall-clock1kHz claim',
        F_I_est18='logging with local estimatedG, no feedback; distinct from G2A physical-geometry Internal replay',
        actual_physical_performance_file=None,physical_metrics='NOT_RUN/null; see PHYSICAL_METRICS_STATUS.json'))
    write(OUT/'ARTIFACT_INDEX.json',dict(classification=g['classification'],reports=list(pages),raw_files=[p.name for p in OUT.glob('*.npz')],
        plots=json.loads((OUT/'PLOT_MANIFEST.json').read_text()),physical_steps=0,physical_timeseries_generated=False,
        research_source='developsuit/g2b_n3',tests='NEW_STRUCTURE_TEST_RESULTS.txt',qualification='GATE_RESULTS.json'))
    print('Reports written:',len(pages),'classification',g['classification'],'no physical performance invented',flush=True)


if __name__=='__main__':run()
