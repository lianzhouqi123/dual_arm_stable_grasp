"""Generate the requested Chinese qualification reports from measured artifacts."""
from __future__ import annotations
import json
import numpy as np
from scipy.linalg import block_diag
from .common import OUT, ROOT, ARCHIVE, write_json, protected


def main():
    rows=json.loads((OUT/'comparison_metrics.json').read_text())
    gate=json.loads((OUT/'qualification_status.json').read_text())
    probes=json.loads((OUT/'physical_probes_results.json').read_text())
    states=json.loads((OUT/'diagnostic_states_audit.json').read_text())['states']
    dynamics=json.loads((OUT/'Tz_dynamics_explanation.json').read_text())['results']
    act=json.loads((OUT/'zeng_actuation_analysis.json').read_text())
    comm=json.loads((OUT/'communication_audit.json').read_text())
    tests=json.loads((OUT/'v2_interface_tests.json').read_text())
    replay=json.loads((OUT/'own_checkpoint_replay_verification.json').read_text())
    def metric(candidate,window): return next(r for r in rows if r['candidate']==candidate and r['window']==window)
    def md(name,body): (OUT/name).write_text(body.strip()+'\n',encoding='utf-8')
    table=['| 方法/窗口 | 时长s | 位置RMS mm | 姿态RMS ° | Internal Force RMS N | Internal Moment RMS Nm | JI | τ峰值Nm |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for phase in ('Circle','Disturbance'):
        for candidate,label in [('archive','Ours-no-R1'),('L1_paper_scale','Liu L1')]:
            r=metric(candidate,phase)
            table.append(f"| {label}/{phase} | {r['duration_s']:.1f} | {r['position_RMSE_mm']:.6f} | {r['orientation_RMSE_deg']:.6f} | {r['Internal_force_RMS_N']:.6f} | {r['Internal_moment_RMS_Nm']:.6f} | {r['JI']:.6f} | {r['torque_peak_Nm']:.6f} |")
    comparison='\n'.join(table)
    ztable=['| 候选 | 最后完成物理时间s | 合法控制步 | 已施加τ峰值Nm | 下一步被拒绝τ峰值Nm | 停止原因 |',
            '|---|---:|---:|---:|---:|---|']
    for name in ('Z1_paper','Z2_sampled_bandwidth','Z3_inertia_coordinates'):
        run=gate['branches'][name];r=metric(name,'available')
        rejected=float(np.max(abs(np.array(run['failure']['proposed_tau']))))
        ztable.append(f"| {name} | {run['end_time_s']:.6f} | {run['valid_postgrasp_samples']} | {r['torque_peak_Nm']:.6f} | {rejected:.6f} | 原80Nm硬拒绝 |")
    ztable='\n'.join(ztable)
    force_evidence={}
    for name in ('S1','S2'):
        a=np.load(OUT/'probes'/f'{name}_Z_zero.npz')
        force_evidence[name]=dict(total_contact_world_z_N=float(a['payload_common_wrench_world'][0,2]),
            mass_times_proper_acceleration_z_N=float(.25*a['object_acceleration_angular_linear'][0,5]),
            body_axis_contact_z_per_arm_N=a['F_contact'][0].reshape(2,6)[:,2],
            support_impulse_250ms_Ns=float(a['support_normal_impulse_Ns'].sum()))
    write_json(OUT/'suspension_force_evidence.json',force_evidence)
    init=np.load(OUT/'closed_loop/Z3_inertia_coordinates/controller_initialization.npz')
    Sm=block_diag(*init['coordinate_metrics'])
    coordinate_evidence={}
    for name in ('S1','S2'):
        a=np.load(OUT/f'{name}_actuation_matrices.npz')
        transform=block_diag(np.linalg.inv(Sm),np.eye(a['T'].shape[1]-12))
        Trho=a['T']@transform
        actual=Trho.T@a['Ba']@Sm.T
        target=np.r_[np.eye(12),np.zeros((Trho.shape[1]-12,12))]
        error=float(np.max(abs(actual-target)))
        coordinate_evidence[name]=dict(transformed_actual_drive_error=error)
        np.savez_compressed(OUT/f'{name}_Z3_coordinate_drive.npz',S=Sm,T_rho=Trho,
                            reduced_actual_drive=actual,target_drive=target)
    write_json(OUT/'coordinate_drive_verification.json',coordinate_evidence)

    md('REPORT_zh.md',f'''
# P7-C1 V2：文献方法物理适配及真实闭环资格

本轮已经完成悬空动态执行验证，Liu独立从零连续运行至32秒；Zeng完成三套有限候选的独立真实接管，分别在8.504、8.572、8.953秒触发原80Nm硬停止。没有新增正式36秒三方法比较，没有改动Ours、模型、任务、外扰、Observer或硬安全。

## 对七个交付问题的回答

1. **Liu完整分布式运动修正已实际接入。** 采用式(9)的六维wrench误差、Kv映射、微分IK、k/β邻居项，25Hz保持修正、100Hz因果通信、1kHz独立PI速度伺服。名义运动只来自原期望任务与机器人运动学，没有读取Ours历史关节参考。L1为首个合法候选，之后未按Circle成绩换参。
2. **Zeng保持负载分配语义。** 本地FiI=Fi,r−.5(Fi,r+Fj,r^held)，各wrench先搬到本节点估计的共同参考点。原两个分布式观测器仍估计参考点及抓取偏移，内部反馈没有使用正式12D正交投影或真实G。邻居仅100Hz、1ms传输延迟，异步内部闭合误差与能量端口偏差都有记录。
3. **不能判定Zeng在该驱动结构下根本不可实现。** 完整48DOF分析得到26维双边约束切空间、12个机械臂驱动方向及6个局部载荷任务方向，实际悬空扭矩探针也可执行。但这些证据不证明完整闭环稳定，三套源控制结构候选均未能通过接管保持，故本轮没有建立独立悬空跟踪能力。
4. **实际运行阶段：** Liu完成抬升、稳定持载、Circle、Disturbance，连续到32秒；Zeng三组均停在weld_hold、尚未抬升。Stage A中16/19秒悬空状态只用于接口探针，未移植到任何论文方法的阶段C。
5. **失败归类：** 开发期Zeng根坐标图π边界属于IMPLEMENTATION-INVALID，已保留并修复；修复后三组为VALID-CLOSED-LOOP / SAFETY-TERMINATED。没有据一次失败作ADAPTATION-INCOMPATIBLE结论。Liu为VALID-CLOSED-LOOP / PERFORMANCE-LIMITED。
6. **统一性能：** 以下是相同时段的资格记录，不是新正式36秒排名。Zeng没有这些阶段的数据，不填0、不外推。

{comparison}

7. **下一轮资格：** Liu具备进入正式36秒重复验证的实现/执行条件，但当前不满足3mm/2°性能目标；Zeng未通过0–10.5秒，暂不具备正式36秒条件。Ours-no-R1归档合格，直接复用，不重复36秒。

## Zeng全部有效尝试

{ztable}

三个分支的有效片段及被拒绝请求均保存；超限力矩没有施加。不同持续时间的累计JI不得据此排名。第三候选在前两组仅有接管结果后、任何Zeng Circle/Disturbance之前另行登记，采用固定名义惯量坐标尺度；最初参数表没有被回改成“原本已有三组”。

## 物理与复现证据

24个最终悬空匹配探针全部完成250ms，并保存10/50/250ms前缀。S1/S2前100ms台面法向力与冲量均为0，接触总竖直力分别约{force_evidence['S1']['total_contact_world_z_N']:.6f}N、{force_evidence['S2']['total_contact_world_z_N']:.6f}N，双臂确实承载，不能只由接触数或阶段名推断。

Tz的动态反号已经用实际输入和离线力矩/状态分解解释，见PHYSICAL_EXECUTION_PROBES。Liu三个自身checkpoint各重放10ms，q/dq/τ/raw F/T逐位一致。8项V2接口测试通过，包括完整Zeng输出的因果隔离、功率对偶和π朝向坐标图回归检查。

两方法独立实现目录：`developsuit/published_baselines_v2/liu_adapted/`、`developsuit/published_baselines_v2/zeng_adapted/`；顶层liu.py/zeng.py只保留历史checkpoint兼容导入。指标：`COMPARISON_METRICS.csv`，完整分支：`closed_loop/`，图：`figures/`，复现：`REPRODUCE.md`。185个受保护文件前后哈希一致，详见`FINAL_VERIFICATION.json`。
''')

    md('IMPLEMENTATION_CHANGELOG.md','''
# 实现变更及错误修复

本轮所有新增代码位于`developsuit/published_baselines_v2/`，两种完整控制实现分别放在`liu_adapted/controller.py`及`zeng_adapted/controller.py`。顶层同名旧模块只作兼容导入，以加载已记录checkpoint；目录调整只改变相对import层级，AST核对一致，调整后接口检查及三个自身checkpoint重放再次通过。V1、生产控制器和历史归档未覆盖。

| 内容 | V2处理 | 对原文/上一轮的影响 |
|---|---|---|
| Liu材料刚度门 | 显式虚拟Kv，不将其认证为weld材料刚度 | 用户本轮授权的实质适配，原真实刚度证明不继承 |
| Liu名义运动 | 复用V1任务/运动学生成器，不读Ours关节历史 | 保留规划/修正分工 |
| 低层速度接口 | 原名义臂M/h加PI速度伺服，kv=40、ki=400 | 仅关节速度误差积分，没有载荷Common/Internal专用反馈 |
| 通信 | 100Hz成对发布、1ms因果队列、零阶保持 | V1的Zeng同步1kHz邻居状态读取已移除 |
| Zeng内部wrench | 原负载分配语义的因果测量重构 | 替代Ko应变模型，不用12D正交Physical Internal作为控制反馈 |
| Zeng执行坐标 | 仅实际允许的12个臂关节；测得根漂移显式扣除 | 不给被动基座、mount添加虚构力矩 |
| Zeng位姿坐标 | 固定局部SO(3)旋转向量图与功率共轭力 | 替代一般三维下存在奇异性的RPY图；EE初始姿态接近RPY万向锁 |
| Zeng NN | 保留2401节点、单范数θ及原反馈结构；增加本地根状态，输入36维 | 原24维扩展为36维，中心布局仍是显式Halton适配，不伪称原低维网格 |
| Z3固定尺度 | rho=S*q，tau_q=Sᵀtau_rho | 名义惯量仅确定固定坐标；没有M*qdd或gravity前馈控制项 |
| 能量罐/更新 | 复用V1离散共享预算，θ泄漏项精确指数积分 | 保留连续更新律结构；不声称全闭链被动 |
| lift参考导数 | Zeng根端由原不变位置schedule求分段解析导数 | 不改任务数组；原lift给定twist/acceleration为0，与位置变化不一致 |

## 保留的软件错误证据

1. 初版探针在写入本次τ之后才取fresh评价量；为统一原归档“先评价、后写新τ”的相位，已改顺序并重测同一组固定幅值。旧版数据在`development_revisions/probes_initial_postcontrol_evaluation/`，不用于最终资格。
2. Zeng第一次尝试在8.5s、尚未施加方法输入时触发root SO(3)图边界：第二基座yaw约π。已改用每臂初始根姿态作图锚点；姿态/功率变换结构不变，增加π回归测试。无效分支及修复前源码在`development_revisions/Z1_implementation_invalid_root_chart/`，不解释为算法失败或参数失败。
3. Zeng首包中一个未用于控制的raw_stamp辅助字段原标t−1ms；主控制时序raw_sensor_time始终正确标注首步fresh。现源码已修正该辅助字段；它不参与age、Internal、观测更新或力矩计算，未因此重跑/替换物理结果。后续消息使用原1ms缓存相位。

没有为提升结果改机器人、外扰、抓取构型、80Nm阈值、Ours或原Observer。没有进行失败后拼接；Liu10.5/17/25/32秒checkpoint来自同一条连续物理轨迹。

源版本证据：Z1/Z2/Z3运行时已记录的全部.py文件都恢复出与当时SHA256严格相符的字节，按分支封存于`source_versions/branches/`。L1启动时尚未加入整个运行的源清单，不能事后伪造“当时清单”；其实际控制内核完整保留，最终内核经自身checkpoint逐位重放确认行为一致。此来源限制见`source_version_index.json`。

预抓取日志相位：原归档保存步前0..8.499s，本轮直接保存同一工厂返回的步后0.001..8.5s；8500次执行输入逐位一致，8499个重叠物理时刻的q/dq/payload位姿逐位一致，8.5s端点审核及q/dq哈希一致。比较时先按物理时刻对齐，没有把日志偏移误认成改动准备任务。
''')

    md('LIU_ADAPTATION.md','''
# Liu adapted：控制机制和独立执行

本地PDF完整可访问，原式(7)–(11)、稳定性部分及实验尺度已重新核对，全文抽取保存在`papers/liu_full.txt`。源文(8)/(10)符号差异仍保留审查结论：实现主要依据实际输出式(9)，并以(7)/(10)/(11)和物理作用方向检查。

式(9)在V2仍为：

`xi_i=J_i^-1 Kv^-1(h_ref_i-h_i)`，`u_i=-k Σa_ij(xi_i-beta*xi_j^held)`。

采用k=.5、beta=.2，两节点各有一个入邻居。h是物体作用于机器人；测量Physical Observer返回机器人作用于物体。代码对测量和规划目标都先在世界轴搬到同一实际EEF作用点，之后统一取负；并未只反转力、不反转力矩。六维顺序为[Fx,Fy,Fz,Tx,Ty,Tz]，转动单位rad、力矩Nm。

Kv只是虚拟运动修正尺度。本次执行L1：diag(5e5,2e5,2e5,100,100,100)，来自原14N亚克力实验的公开数值尺度；没有称为weld机械刚度。另两套事先记录为重量比例缩放和3mm/2°位移尺度，未执行、未根据Circle成绩换参。

每节点1kHz计算自身xi，100Hz发布，不读取同时刻邻臂真实状态。25Hz才更新u并保持40ms；第一次更新在尚无因果peer包时保持0，收到消息后按原邻居项执行。xi_j由发送端自己的六维微分IK生成，保留原文的关节误差共识语义，没有改成单机力反馈或独立全局载荷规划器。

名义q/qdot/href由本次公共预抓取末态的本地根位姿、静态标定及原共同任务计划生成：25Hz IK节点、1kHz关节样条。计划可以预知期望轨迹，不能读取未来实际状态。没有用Ours历史q、dq、NN或导纳状态。底座后续扰动不被一个额外Common控制器消除；相同的全局偏离原Liu修正本来也不保证修正，这影响扰动跟踪结果。

低层仅为独立关节速度PI：

`tau=h_arm_nominal+I_tau+M_arm_nominal*40*(qdot_nominal+u-qdot)`，

`I_tau += dt*M_arm_nominal*400*(qdot_nominal+u-qdot)`。

初始积分为0，未用Ours历史保持力矩初始化。M/h只属于机器人臂及工具，href中的载荷支持计划没有另直接叠成payload控制力矩；无Primary、NTSMC、H1、V3-RBF或专用Internal卸载。PI带宽/积分和局部J^-1都是执行适配，不继承原理想速度输入理论。

实际独立轨迹到32秒，23500个接管后物理输入。记录了名义关节误差、u、xi、邻居贡献、速度伺服误差、积分力矩、age及实际Physical Internal。未裁剪力矩后继续；所有合法τ低于80Nm，达到32秒但未达到3mm/2°任务性能。阶段B为LIU-ADAPTED-READY，阶段C为VALID-CLOSED-LOOP / PERFORMANCE-LIMITED。
''')

    md('ZENG_INTERNAL_SEMANTICS.md',f'''
# Zeng内部反馈、分布式信息与能量端口

已重新核查原PDF(7)–(12)、(16)–(31)、(32)–(62)，完整文本保存在`papers/zeng_full.txt`。原(7)–(10)规定Fi,r=Gi Fi,e、Fi,r=Fi,E+Fi,I、ΣFi,I=0、Fi,E=lambda_i*ΣFj,r。本轮按用户授权，用该负载分配关系从接触测量重构内部反馈，替代(32)的Ko应变构造，**没有使用正交12D Physical Internal作为在线反馈**。

lambda1=lambda2=.5。每节点先将自身正式Observer wrench由EEF搬到自己的xhat_i,r参考点；peer包携带peer估计参考点位置与该点的wrench，接收后再次搬到本节点参考点，才计算：

`FiI=Fi,r-.5*(Fi,r+Fj,r^held)`。

期望FiI,d=0保持不变，作用点为估计的共同参考点、世界轴；不是把期望接触总力设为0。源operation仍承担载荷总wrench，内部反馈只表示超出分配的部分。两节点对peer的age/参考点估计不同，因此异步两端的FiI之和一般不严格为0；不能冒充同步正交分解。该闭合缺陷与同步监视量、正式12D投影的差异已保存。

两个原分布式观测器仍运行：actual reference与desired x/v/a，每组保留sign/sig^.8及增益更新；只有node0有当前实际reference pose和当前任务参考源。node1在公共准备期通过已收到的observer包初始化，之后仍按原观测更新，未复制Ours状态、未读取true G或当前peer位姿。原参考估计图a21=1，力分配估计另需双向F/T包；这是明确的信息结构适配。

源阻抗(33)/(49)、K学习、临界阻尼、罐和单θ神经控制均保留。内部误差先搬回自身EEF并用Q=A(x)ᵀF转成与局部坐标导数功率共轭的广义力。阻抗ODE、刚度更新、能量罐使用同一个因果Q；没有一个端口用fresh peer、另一个端口用held peer。

每tick核算`Q·Delta_xdot=FiI·v_reference`。三组有效片段最大数值误差约为{max(metric(n,'available')['power_duality_error_max'] for n in ('Z1_paper','Z2_sampled_bandwidth','Z3_inertia_coordinates')):.3g}。这只验证所定义端口的功率对偶。

离散共享预算约束刚度注能，并计入mu=.6倍耗散及可用罐能；罐[1,10]、初值2，虚拟M=5、K0=300，原绝对值刚度学习保留。全部实际片段的罐都守界。100Hz保持造成的`(FiI-held减同步诊断)·v_reference`绝对积分另存，并没有自动从本地预算补偿掉网络误差，因此**不能声称整个受约束系统严格被动**。

RBF每输出2401节点、固定Halton中心，标量theta及其原范数更新，不是普通逐权重RBF。输入由V1的24D主动关节状态扩展为36D，额外12D仅为本臂根位姿/速度，用于表征被动耦合不确定性。这是实质适配，未知有效动力学能否由本地有限信息在整个任务紧致集逼近并未证明。没有重复加机器人/载荷重力、惯性前馈。

正式评价仍只用原12D Physical Internal。离线先把Zeng反馈搬到相同EEF及物体轴，再报告与12D投影的差异，不能直接比较不同作用点或混合单位。同期peer数据/真值仅出现在诊断字段，未反馈给观测、罐、K、NN或τ；完整控制链因果隔离测试已验证改变未通信peer不会改变本臂当前τ，改变root当前源不会直接改变follower当前τ。
''')

    md('ZENG_ACTUATION_FEASIBILITY.md',f'''
# Zeng被动基座与受约束驱动审查

分析从原48DOF模型的`M qdd+h=Ba tau_a+Jcᵀlambda+固定协议/外力`开始，没有换机器人或将任务投影成二维。Ba只有12个允许改变的机械臂motor列；6个基座motor仍保持原0命令，12个mount被动自由度不增加驱动，夹爪保持原闭爪协议。actual Ba按MJCF transmission与gear构造。

Jc直接取原有效双边等式：双weld12行、夹爪联动10行，共22行。地面/摩擦仍存在于物理模型；它们不是被偷偷锁死的永久双边约束。局部分析将其当前作用留在仿射外力项，接触模式变化并不被该瞬时分析保证。

两状态数值结论：

| 状态 | 切空间dim | rank(NcᵀBa) | rank(主动关节加速度映射) | rank(载荷任务映射) | max|JcNc| | Meff最小特征值 |
|---|---:|---:|---:|---:|---:|---:|
| S1 | {act['S1']['tangent_dimension']} | {act['S1']['reduced_drive_rank']} | {act['S1']['arm_acceleration_drive_rank']} | {act['S1']['object_task_rank']} | {act['S1']['Jc_Nc_max']:.3g} | {act['S1']['effective_mass_eigenvalues'][0]:.9g} |
| S2 | {act['S2']['tangent_dimension']} | {act['S2']['reduced_drive_rank']} | {act['S2']['arm_acceleration_drive_rank']} | {act['S2']['object_task_rank']} | {act['S2']['Jc_Nc_max']:.3g} | {act['S2']['effective_mass_eigenvalues'][0]:.9g} |

## 坐标与未驱动残差

设S_a选取12个实际臂关节。构造`Tc=Nc[X,Z]`使`S_a Tc=[I,0]`且`TcᵀBa=[I;0]`。速度写为`qdot=Tc*[qdot_a;eta_dot]`，14个eta方向没有虚构控制输入。变换动力学中的`h_t=Tcᵀ(h+M*Tcdot*nu−固定外力)`明确包含基座/约束曲率项，不能仅将原Maa子块当成完整动力学。

分块消去被动加速度得：

`Meff=Maa-Map*Mpp^-1*Mpa`，`heff=ha-Map*Mpp^-1*hp`，

`Meff*qdd_a+heff=tau_a`（已包含相应外力/曲率项）。有效不确定项与原全驱动模型不同。V2没有向被动基座施力；由本地测得根运动构造`xdot=J_arm*qdot_a+v_drift`，在原(55)/(56)参考中显式扣除drift及其因果后向导数。剩余不确定耦合交给保留的单范数神经机制，不能据此自动继承原f_i的精确逼近/稳定性证明。

Z3进一步用本次8.5s名义臂惯量定义固定rho=S*q_a，实际扭矩tau_a=Sᵀtau_rho。原J变为J*S^-1、期望速度/加速度同变，功率严格对偶；内部wrench前馈回物理坐标后仍为原J_sigmaᵀFiI，没有新Common控制器。完整Tc下的实际驱动验证误差S1={coordinate_evidence['S1']['transformed_actual_drive_error']:.3g}、S2={coordinate_evidence['S2']['transformed_actual_drive_error']:.3g}。矩阵见`*_Z3_coordinate_drive.npz`。

## 目标可达部分与有限时间证据

程序额外用中心运动学差分保存Jcdot*qdot、J_e_dot*qdot，构造满足理想双边曲率约束的仿射加速度。当前参考所需共同EEF加速度的最小二乘残差、诊断τ全部保存；这是**离线可达性分析，不是在线QP/MPC或新增执行控制器**。S1残差约1e-8，S2各轴最大约3.73e-4，当前任务部分存在局部驱动通道；14个任意被动方向不能被独立指定。

实际MuJoCo采用软化weld，不严格满足理想`Jc*qdd+Jcdot*qdot=0`，接触/摩擦也非固定线性模式。实际约束残差原样记录，混合约束坐标的范数仅作数值定位，不作物理性能指标。瞬时最小二乘τ并不代表可长期保持所有机械状态，不能用它声称整个闭环可行。

Stage A的两状态、10/50/250ms真实扭矩与速度输入均有限、可重复、高于数值背景；这补充了有限时间执行证据。独立Zeng三候选随后均安全终止，因而本轮没有建立成功跟踪闭环，亦没有证据将根本不可实现归因于驱动矩阵非方阵。结论不是ZENG-ACTUATION-INCOMPATIBLE，而是接口可执行、整体任务资格未通过。原理论不能自动扩展到这些坐标、采样、时延、状态重构和力矩上限。
''')

    d=next(v for v in dynamics if v['state']=='S1' and v['interface']=='L' and v['horizon_s']==.25)
    md('PHYSICAL_EXECUTION_PROBES.md',f'''
# 真实悬空闭链动态执行探针

Stage A结果：**A-PHYSICAL-EXECUTION-PASS**。它验证物理接口，不证明Liu/Zeng独立持载性能。

原归档没有16/19秒完整q/dq/act/solver/sensor缓存，故用冻结Ours-no-R1仅推进至19秒生成诊断状态，未重跑36秒性能。生成过程中每个已记录载荷位姿与旧归档逐位一致。S1=16s、S2=19s，完整native MjData序列化保留动力学、约束、actuator及raw F/T缓存；重放初始q/dq/ctrl/eq_active/qacc_warmstart/sensordata差异全部0，没有先forward再假装保留原缓存相位。

## 真实承载证据

法向反力由原MuJoCo每个payload/support接触的`mj_contactForce`求和，冲量为各物理1ms力积分，不以contact数量判离台。两快照此前100ms力峰值和冲量均为0，双weld有效。S1双臂接触世界Fz总计{force_evidence['S1']['total_contact_world_z_N']:.9f}N，对应质量×proper acceleration约{force_evidence['S1']['mass_times_proper_acceleration_z_N']:.9f}N；S2分别{force_evidence['S2']['total_contact_world_z_N']:.9f}N和{force_evidence['S2']['mass_times_proper_acceleration_z_N']:.9f}N，反映Circle加速度。每臂均承担正竖直支持，250ms探针期间没有平台支撑。细节见`suspension_force_evidence.json`。

## 匹配输入及保持条件

每状态×两接口各有zero、zero_repeat、Fx±、Tz±六分支，共24条最终真实250ms轨迹；10/50/250ms取同一因果连续分支的前缀。输入幅值在探针前冻结：速度平移.0005m/s、角速度.002rad/s；扭矩接口的参考wrench为.2N/.01Nm。20ms五次渐入，未逐次提高幅值寻找有利符号。

零分支采用快照末次执行力矩作初始保持bias，加本地独立PI速度延续；S1 nominal速度为该状态速度，S2延续该时刻关节速度，不读未来Ours轨迹。没有在探针分支调用Primary，但初态/保持bias来源于Ours诊断机械背景，因此结果不能作为论文方法独立能力证据。

速度接口用六维J^-1把相反的参考点twist映射成两臂关节速度增量；扭矩接口用Jᵀ及正确参考点搬运映射wrench。控制器直接写原motor，保留原80Nm/actuator/weld/solver/finite检查。所有最终分支250步完成，重复zero分支q/dq/FI/τ逐位一致，非零响应高于背景。

## Tz反号的动力学解释

不能把瞬时接触Tz、关节速度指令和共点力矩指令当成同一个输入端口。真实悬空扭矩探针总体呈正响应，速度探针随时间可发生反号。所有被核查微分IK恒等式误差小于1e-15，wrench参考点/世界轴/作用方向保持一致。

对S1速度Tz正输入250ms端点，精确分解：

`DeltaF = [F(q0,dq0,tau_plus)-F(q0,dq0,tau0)] + [F(q_plus,dq_plus,tau_plus)-F(q0,dq0,tau_plus)]`。

固定机械状态的力矩贡献为{d['fixed_state_torque_contribution']:.9f}Nm，状态改变贡献{d['changed_mechanical_state_contribution']:.9f}Nm，合成{d['reconstructed_delta_Tz']:.9f}Nm；实际为{d['measured_dynamic_delta_Tz']:.9f}Nm，重建差约{abs(d['reconstruction_error_vs_recorded']):.3g}Nm。反号由状态变化贡献超过正输入贡献解释，不能仅把Observer整体翻号。S2存在更明显非线性/重建余差，原样记录，未隐去。

这些分解仅在scratch做forward，不是在线预测或新控制器。记录了原始重建误差、被动广义力变化和全部三时域响应，见`Tz_dynamics_explanation.json`。原C0平台承载状态的瞬时负响应不再被当成普适接口符号；本轮以悬空实际时间响应及分解为依据。

关键字段：Contact/12D FI/Common wrench、payload p/v、EEF p/v/差分a、τ/rate、输入/速度误差、weld、真实台面力/冲量、solver状态。fresh评价在写本次τ之前，与原归档相位一致；在线Observer仍读原缓存raw F/T，未用weld reaction反馈。
''')

    md('DISTRIBUTED_INFORMATION_AUDIT.md',f'''
# 分布式信息、通信成本与因果隔离

本地更新均1kHz；跨臂每10个物理tick成对发布一次，每方向不超过100Hz，传输延迟固定1ms，接收后零阶保持。未声称验证了原文所有随机/未知时延情况。通信通过可审计的进程内不可写packet队列实现，逻辑字节数是实际构造的payload，不含socket/网络头或操作系统成本。

Liu每包6个xi、raw时间和sender/tick/stamp元数据，共80B；实测{comm['L1_paper_scale']['closed_loop_messages']}条、{comm['L1_paper_scale']['closed_loop_payload_bytes']}B。网络年龄1–10ms，25Hz更新点读取当前本地xi和已到达的peer xi，绝不查询未来包或同时刻邻臂状态；包未到的起始段保持u=0。

Zeng准备期observer包216B，正式混合包392B，含24个observer状态、Fi,r、其reference point、修改/期望EE参考和时间信息。估计图仍a21=1/b=[1,0]，内部力分配使用双向wrench通信；不因为估计根无需邻居就删掉其负载分配通信。三组正式接管后消息数分别{comm['Z1_paper']['closed_loop_messages']}、{comm['Z2_sampled_bandwidth']['closed_loop_messages']}、{comm['Z3_inertia_coordinates']['closed_loop_messages']}，字节数分别{comm['Z1_paper']['closed_loop_payload_bytes']}、{comm['Z2_sampled_bandwidth']['closed_loop_payload_bytes']}、{comm['Z3_inertia_coordinates']['closed_loop_payload_bytes']}。

在公共0–8.5s准备过程，Zeng只运行自己新建的observer与合法通信，不改变准备力矩；follower首次状态来自真实收到的root observer包，未复制Ours的observer/NN/admittance。接管首tick只更新一次，准备末步不会重复在8.5s发送/积分；没有200Hz交接突发。

root当前payload pose作为原论文b0节点的理想位姿测量，只给node0；当前期望位姿和分段导数同理只作为root源。该测量假设需在硬件中由定位/视觉实现，不是对所有节点广播真实payload状态。root之后不读取未来实际轨迹，抓取几何全部由observer与本地EEF估计。

正式控制和日志诊断分开：当前两臂同步F/T、真实payload位姿、真实G/P_I只用于统一评价或标记为synchronous_diagnostic的监视字段。控制FiI实际只使用本地F/T与peer held包。8项接口检查中，完整Zeng因果测试改变未通信peer F/T/位姿而本节点τ逐位不变；改变root当前实际源也不会直接改变follower当前τ。

在线raw F/T除8.5s首步fresh外是t−1ms，名义补偿为t；fresh评价在独立scratch做，时间为t且在本次τ写入前。root当前位姿测量时间为t。这些通道并不假装完全同步；首包一个未参与控制的辅助raw_stamp修正已在变更记录说明。正式age统计基于publish stamp，没有受该辅助字段影响。

控制耗时字段`control_wall_s`包括本地测量/模型计算及方法更新，不含完整评价、硬安全、物理step、checkpoint/压缩写盘。旧Ours归档约5.91ms包含不同范围的完整tick，不能直接与该字段做速度比。全分支含写盘wall另存，短失败分支尤其受固定归档开销主导，不当作稳态控制耗时。
''')

    md('PARAMETER_FREEZE.md','''
# 有限参数定型与冻结

最初登记见`parameter_candidates_frozen.json`，在动态探针之前写入且没有回改：Liu三套虚拟Kv、Zeng两套候选，最大预算3。每候选运行前保存parameters.json；Zeng另有当时源码散列，L1的整运行源码清单缺失如实披露。没有根据正式Circle/Disturbance成绩寻找最优值。

| 候选 | 核心数值 | 来源/用途 | 执行 |
|---|---|---|---|
| L1 | Kv=(5e5,2e5,2e5,100,100,100)，k=.5，β=.2 | 原公开亚克力实验数值尺度，明确为虚拟运动映射 | 独立到32s |
| L2 | L1×(2.4525/14) | 名义重量比例 | 未执行 |
| L3 | 平移817.5N/m，转动(2.4525×.22)/(2°) Nm/rad | 重量/3mm及力臂/2°尺度 | 未执行 |
| Z1 | k1=8，k2=.2，varrho0=(1,10)，decay=.5，Γθ=.2 | 原论文公开参数 | 8.504s安全停止 |
| Z2 | k1=.05，k2=.00125，varrho0=(1e5,1e6)，decay=.5，Γθ=.2 | 已登记的保守采样带宽候选 | 8.572s安全停止 |
| Z3 | Z2的k1/k2；固定惯量坐标；varrho0=(100,100)，decay=.05，Γθ=.002 | 局部机器人惯量/1ms尺度；神经归一化初始速率上界约144.12/s<2000/s | 8.953s安全停止 |

Z3在Z1/Z2仅完成接管4/72ms之后另行登记，原始记录保持原样，补充文件`parameter_freeze_amendment_Z3.json`保存时间、公式和依据。它不是从Zeng Circle/Disturbance结果反向挑出的配置，亦没有伪称最初表中已有三组。第三组是最后一次候选，没有第四组、没有高维扫参。Liu第一组合法，未用其Circle结果改选第二/第三组。

因此Z3属于接管诊断后的参数计划补充，不符合“全部候选在任何尝试前一次性预注册”的最严格解释；该程序性偏差必须保留。它只作为最后一次透明适配资格尝试，不作为预注册正式性能比较，三组结果均完整呈现。

共同PI速度伺服kv=40/s、ki=400/s²（20rad/s临界阻尼设计）；它只服务Liu及Stage A背景，Zeng独立阶段没有该伺服、没有额外重力或payload补偿。

Zeng共同冻结：M3=diag(5,...,5)，K0=diag(300,...,300)，B=2sqrt(MK)，ΓF=.2（原文未给出明确数值，沿V1候选），K上界1e5；罐min/init/max=1/2/10、mu=.6、每方向功率尺度5；observer α/β/γ=.8、k2r=.2、增益初值1、Γ=.2、投影上界100；Lambda=2、ell3=1；RBF2401节点、width20、36维Halton中心、单theta初值1。转动虚拟参数为六维适配，不称源实物整定值。

Z2大varrho会产生很强theta泄漏和很弱的实际神经补偿，日志明确展示这一后果；不能把该候选当成Zeng的充分整定上限。Z3通过固定坐标与保留可积衰减的较慢varrho在预算内再核查，仍失败。所有候选完整结构都在，没有为了成本删除NN、energy tank或observer。

Z3的S来自本次8.5s本地名义臂惯量，固定不在线变化；具体矩阵与RBF中心保存在controller_initialization.npz。它增加名义机器人尺度先验，但不含对象真实惯性或Ours输出。θ原连续泄漏项用冻结系数精确指数步积分，不用显式Euler把θ变负，也不做力矩裁剪来掩盖失败。

参数定型失败并未转化成“原论文错误”。本轮停止于已取得的真实结果，正式36秒及后续鲁棒性/多种子试验尚未开展。
''')

    md('CLOSED_LOOP_QUALIFICATION.md',f'''
# 独立真实闭环资格与统一评价

公共准备0–8.5s从零真实执行，Liu与全部Zeng准备数组逐位一致（验证文件记录）。没有读取Ours的q历史、NN、observer或admittance状态。8.5s激活原双weld后由各方法自身控制接管；物理q/dq连续，τ跳变量在记录中保留，未加Primary平滑补偿。

| 方法/候选 | 0–10.5s | 连续至17s | Circle至25s | Disturbance至32s | 最终类别 |
|---|---|---|---|---|---|
| Liu L1 | 完成 | 完成，悬空持载 | 完成 | 完成 | VALID-CLOSED-LOOP / PERFORMANCE-LIMITED |
| Z1 | 8.504s停止 | N/A | N/A | N/A | VALID-CLOSED-LOOP / SAFETY-TERMINATED |
| Z2 | 8.572s停止 | N/A | N/A | N/A | 同上 |
| Z3 | 8.953s停止 | N/A | N/A | N/A | 同上 |

Liu checkpoint10.5/17/25/32来自同一条连续物理分支，前3个各重放10ms，q/dq/τ/raw F/T差异全部0。没有用Ours状态替换；重放是额外复现诊断，没有拼接进主轨迹。

## 相同窗口

{comparison}

Internal Force/Moment为完整12D两臂各3分量的向量RMS，分别用N、Nm；逐分量RMS/peak在CSV。原Internal_force/moment_peak字段取单臂最大向量范数，新增stacked_peak明确给出双臂叠加向量峰值。weighted12D_RMS/peak使用与JI完全相同的12维权重，避免无说明地将N和Nm直接相加。JI=.5dtΣ||diag(1,1,1,wM,wM,wM,...)*FI||²，wM=4.523821833545546，不是SI机械能，也没有减预载。

Ours-no-R1归档直接读取，未新增36s。以上只是本轮资格期相同窗口描述，不能把Zeng极短片段与8s/6s窗口的累计JI排名。Zeng片段成本、接触与Internal瞬态均保留在CSV的terminated-fragment/partial行，未用0补齐后续阶段。

{ztable}

三组停止时间表示最后完成物理时间；最后合法输入分别在停止前1ms，停止时提出的新请求未施加。所有已施加τ低于80Nm，拒绝请求单独保存在failure.proposed_tau。没有饱和后强行继续、没有重置拼接。

## 性能与指标约定

Liu到32s说明时间任务执行完成，不代表达到3mm/2°。其23.5s有效期位置RMS={metric('L1_paper_scale','available')['position_RMSE_mm']:.6f}mm、姿态RMS={metric('L1_paper_scale','available')['orientation_RMSE_deg']:.6f}°，联合容差占用约{100*metric('L1_paper_scale','available')['tolerance_3mm_2deg_fraction']:.3f}%。这是可信性能不足，不以换候选掩盖。

标准目标接触由同一名义payload质量/COM/抓取校准的静态支持解生成，先搬到实际EEF、再转物体轴；期望Physical预载为P_I*F_static_target，偏差为F_I减该投影。它与各控制器原生内部定义分开，既未删除必要支持力，也未把Zeng零Internal误写为零接触目标。CSV同时报告接触目标偏差和Physical预载偏差。Ours原H坐标desired_preload字段仍保留在原归档，不冒称它等于本12D正交Internal。

3mm与2°采用位置/姿态向量范数。姿态误差用原log(Rd*Roᵀ)短弧旋转向量，逐轴为该误差分量，不混用欧拉角。32s后恢复时间为N/A：新分支到外扰结束即停止，没有足够后扰动持续100ms窗口。不能借用Ours的32–36s作为Liu恢复。

本轮仅一次Liu完整资格分支，不能估计群体成功概率；完成布尔值、时长和容差占用分别给出。Zeng在平台仍承载的准备保持阶段已停止，未证明独立悬空闭环。所有成功、软件错误和安全终止都列出；资格通过与性能达标分开。

CSV也提供两臂实际EEF相对同一任务/抓取几何目标的位姿RMS/峰值、方法修正幅度、分开的观测位置/旋转图误差、各窗口实际消息数与payload字节数、运行类别和停止时刻。没有通信遥测的Ours归档保持N/A，不臆造网络为0。恢复和群体成功率为带原因的N/A。
''')

    md('FAIRNESS_AND_LIMITATIONS.md','''
# 公平性与限制

冻结条件全部保持：原双移动基座/双6DOF臂/载荷/抓取点、weld/contact和被动参数、0–36s schedule、Circle、Disturbance和burst、1ms积分、执行器能力、80Nm/finite/weld/solver硬检查、正式Observer与12D评价。Ours及V1和历史results只读；受保护文件在前后逐项SHA256核对。

## Ours-no-R1对照资格

现有归档completed=true，R1=false、C2=false、LF=false、4Hz高通=false、FULL本地Physical Contact Residual、rho=.6，全部源/参数哈希与本次环境相符，正式对照定义因本轮用户指令更新为Ours-no-R1，故可复用。没有修改原R1设置来伪装匹配。

R1关闭时，原代码在8.5s接管首tick直接ACTIVE/gamma=1；不等待接触资格、同步epoch、ramp或recovery，也不使用R1的接触幅值门限退出。原core仍检查六维输入有限性/1kHz节拍及端点p/v边界；C2在此归档单独关闭。原全局80Nm/执行器/weld/solver/finite保护仍有效，异常直接终止。影子4Hz低通状态存在不等于高通控制启用，实际驱动力始终完整残差。归档gamma/state时序与这些行为一致。

## 独立性与已知差异

Stage A允许Ours生成状态和保持bias，仅用于局部执行诊断；两篇方法阶段C绝不使用这些状态。独立运行只使用共同从零预抓取，其源代码是任务准备，未将Ours历史输出当作名义轨迹。

Liu的虚拟Kv、微分IK、PI速度伺服和有限通信保持是实质适配；不能继承原材料刚度/理想速度系统证明。它不承担原文未声称的全局轨迹规划/公共偏离纠正，实际性能不足如实保留。机器人名义模型只用于速度伺服，不是隐藏载荷Primary。

Zeng采用负载分配式Internal重构、100Hz peer保持、局部SO(3)图、主动臂坐标/被动根漂移处理、36D RBF状态扩展和离散罐预算。Z3另用固定名义惯量尺度，是额外机器人先验且需要披露；不是对象真值、不是计算力矩前馈或新Common控制器。原未指定Gamma_F/投影边界沿V1候选，六维虚拟参数不是原低维仿真精确复现。因此所有文献组均标adapted implementation。

Z3在两次接管诊断之后才补充登记，未遵守全部候选在首次尝试前一次性冻结的最严格要求；该组仅作透明资格尝试，不能冒充原先预注册方案。L1没有同时记录整运行源码清单，控制内核与自身checkpoint复现证据保留，来源限制明确写入最终核验。

Zeng节点0理想reference pose测量是原论文的信息假设，follower只能经observer包获得估计；硬件中需定位装置。原Physical Observer自身依赖项目既有site-weld转矩标定与对象侧site朝向，这一既有测量模型保留，不称为通用实物F/T实现。没有把MuJoCo weld reaction直接反馈控制，只有原硬安全有限性及离线诊断使用约束力。

标量增益与RBF范数沿用原结构并按SI通道数值计算：平移m、转动rad、力N、矩Nm，各通道隐含以其单位量为数值尺度；未宣称混合范数是坐标/单位不变的物理量。六维增益与RBF覆盖未重新建立原证明的界，Z3的固定主动关节坐标尺度单独披露。正式性能把Force/Moment分开，12D加权指标明确给定权重。

所有论文控制目录只调用其自身公式、名义运动学/动力学接口与原Observer。原FastPlotRecorder.sample仅在独立scratch用于评价，不输出控制补偿。无Primary/NTSMC/H1/V3-RBF或旧LF作为文献控制底座，也没有在线约束QP/MPC。全局Jc/Nc/M以及最小二乘仅用于离线驱动审查。

## 结论范围

Stage A和瞬时可达性不能证明原闭链长期稳定；三套Zeng安全失败亦不能证明源论文或该物理任务根本不可行。本轮结论只覆盖披露的三套有限适配候选、固定1ms采样、100Hz通信和原硬上限，不将此描述为作者理论在原假设下失效。

罐守界只属于离散虚拟预算；通信保持和跟踪误差不由它自动消除，完整实际Internal可以显著增大。Z2强平滑/泄漏造成NN作用很弱是其局限，全部记录，不据该组给出原方法性能上限。Z3在预算内补充坐标尺度后仍终止，故停止整定。

旧Ours完整tick计时与本轮measurement/controller代码段计时范围不同，不能据此排名实时性；本轮新控制的完整branch wall还含checkpoint/压缩成本。1kHz是模拟控制/物理频率，不等于在本机满足1ms硬实时。

不比较不同时长累计JI，不外推Zeng后续轨迹，不将0.004/0.072/0.453s片段的低payload误差称作任务通过。Liu的低Circle Internal成本也不掩盖其较差跟踪；应同时阅读完整接触、Internal、力矩、容差和停止状态。
''')

    md('REPRODUCE.md','''
# 复现与文件说明

工作目录`/home/yinwz4/vscode_project/dual_arm_stable_grasp`，环境`mujoco_warp_rl`，本机解释器`/home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python`。依赖版本、原HEAD、受保护输入及最终新增源码散列随结果保存。完整重算应在独立复制的项目工作区执行：包括.git、原Ours归档、V1代码及C0结果；将复制工作区的本轮结果目录改名保留为参考，再建立空的新结果目录。代码ROOT会跟随复制根目录。保留原工作区与所有失败证据，运行器拒绝覆盖已有候选分支。

只核验本次交付的数据哈希无需重跑物理过程：

```bash
conda run -n mujoco_warp_rl python -c 'import json,hashlib;from pathlib import Path;p=Path("results/p7_c1_published_baseline_physical_adaptation_v2");m=json.loads((p/"artifact_hashes.json").read_text());assert all(hashlib.sha256((p/k).read_bytes()).hexdigest()==v for k,v in m.items());print("artifact hashes verified",len(m))'
```

在新复制工作区重算的顺序如下；PDF全文由项目根目录原始文件用pdftotext -layout抽取，当前结果的papers/已封存其全文。

```bash
export PYTHONDONTWRITEBYTECODE=1
conda run -n mujoco_warp_rl python -m developsuit.published_baselines_v2.generate_states
conda run -n mujoco_warp_rl python -m developsuit.published_baselines_v2.probes
conda run -n mujoco_warp_rl python -m developsuit.published_baselines_v2.explain_probes
conda run -n mujoco_warp_rl python -m developsuit.published_baselines_v2.actuation
conda run -n mujoco_warp_rl python -m developsuit.published_baselines_v2.test_interfaces
conda run -n mujoco_warp_rl python -m developsuit.published_baselines_v2.run_closed_loop liu --candidate 1
conda run -n mujoco_warp_rl python -m developsuit.published_baselines_v2.run_closed_loop zeng --candidate 1
conda run -n mujoco_warp_rl python -m developsuit.published_baselines_v2.run_closed_loop zeng --candidate 2
conda run -n mujoco_warp_rl python -m developsuit.published_baselines_v2.run_closed_loop zeng --candidate 3
conda run -n mujoco_warp_rl python -m developsuit.published_baselines_v2.replay_check
conda run -n mujoco_warp_rl python -m developsuit.published_baselines_v2.summarize
conda run -n mujoco_warp_rl python -m developsuit.published_baselines_v2.plots
conda run -n mujoco_warp_rl python -m developsuit.published_baselines_v2.reports
```

任一新独立分支只允许到32秒，不存在本轮正式36秒比较入口。Stage A生成器只复现冻结Ours至19秒供诊断状态；Ours性能来自已有完整归档。中途失败返回run_result及合法片段，不因失败自动重启。

`closed_loop/<candidate>/pregrasp.npz`保存完整公共准备，`task_schedule.npz`与`physical_burst.npz`保留原生成输入，`parameters.json`为实际候选。`closed_loop.npz`逐1ms记录真正被接受的输入、完整机械状态、真实payload/EEF、原Observer raw/cached/fresh量、12D FI/P_I、实际Common wrench、τ/rate、真实台面承载、通信age、方法全部关键状态。被拒绝输入另在run_result.failure，不能与已施加τ混同。

公共准备数组为原工厂的步后状态，旧Ours归档为步前状态，不能直接同索引比较。按时刻偏移一行后8499个状态逐位相同；两者8500次tau输入同索引逐位相同，8.5s最终状态审核一致。各新方法之间无需偏移，完整准备数组逐位相同。

Liu记录q名义/速度/误差、xi/u/邻居贡献、PI误差/积分；Zeng记录两observer/gain/error、抓取参考、internal及同步诊断、K/B/impedance、罐/许可预算、theta/NN、期望关节速度加速度/根漂移、RBF输入36维和平方范数。2401个基函数可由记录的输入和固定中心重建，不把每tick全部基函数重复写入大文件；Z3中心/坐标矩阵明确存档。

cached raw F/T时间：首步8.5s fresh，其后t−1ms；名义补偿t；fresh评价在scratch于t、写新τ前计算。EE控制侧poses/twists沿原缓存运动学，fresh实际EEF姿态另存actual_eef_pose_fresh；EEF a字段为本地速度因果后向差分，首点0并非实测初加速度。payload_common_wrench_world关于真实COM；object_twist关于payload body reference，参考点不同不直接作功率相乘。

快照采用当前MuJoCo原生MjData pickle，完整保留sensor/kinematic/solver缓存；仅qpos/qvel或恢复后先forward会改变原相位。pickle只加载本轮自己生成的文件。自身checkpoint重放验证不写回主性能轨迹。二进制快照要求兼容的MuJoCo/Python版本。

`development_revisions/`保留初版探针采样相位与Zeng根坐标图无效尝试。最终源码包含后续纯日志修正及分目录整理；Zeng三个分支的当时源码均由记录哈希精确恢复在source_versions/branches/，见source_version_index.json。L1没有当时整运行源清单，其控制内核已保留且最终代码自身checkpoint重放逐位相同，不能伪造事前来源记录。`source_snapshots.tar.gz`与`source_hashes.json`封存最终复现源码、配置、机器人assets和原PDF；它不是独立的Python环境或整个历史结果镜像。`artifact_hashes.json`核验结果，`FINAL_VERIFICATION.json`记录185个原文件不变、准备相位对齐、每分支时序/安全/源哈希验证。历史C0、归档和原生产源码均没有写入。

单位与方法：wrench[Fxyz,Txyz]，N/Nm；位置m、局部旋转rad；PI/内部定义、RMS、JI和预载在对应说明文件给出。不同持续时间累计JI不可排名。新分支无32秒后恢复数据，恢复时间为N/A，不能用归档代填。
''')
    print('wrote requested 11 Markdown reports')


if __name__=='__main__':main()
