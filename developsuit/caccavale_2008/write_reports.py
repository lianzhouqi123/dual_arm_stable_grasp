"""Final audit documents; printed-source limitations cannot become a PASS."""
import json
from .common import *


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(str(v) for v in r)+' |' for r in rows])


def main():
    params=json.loads((OUT/'PARAMETERS_FROZEN_BEFORE_PHYSICS.json').read_text());p=params['adapted'];original=params['original']
    phase=json.loads((OUT/'PHASE_A_RESULTS.json').read_text());rows=json.loads((OUT/'SHORT_WINDOW_METRICS.json').read_text())['rows']
    pairs=json.loads((OUT/'MATCHED_MODE_COMPARISONS.json').read_text())['pairs']
    data={(r['state'],r['mode'],r['duration_ms']):r for r in rows}
    def rr(s,m,d=250):return data[s,m,d]
    def mt(subset):
        return table(['初态','模式','ms','位置RMS/峰 mm','姿态RMS °','FI力RMS N','FI矩RMS Nm','JI','τ峰 Nm'],[
            [r['state'],r['mode']+(' 诊断' if r['mode'] in ['C2','C3'] else ''),r['duration_ms'],
            f"{r['position_RMSE_mm']:.4f}/{r['position_peak_mm']:.4f}",f"{r['orientation_RMSE_deg']:.4f}",f"{r['Internal_force_RMS_N']:.4f}",
            f"{r['Internal_moment_RMS_Nm']:.4f}",f"{r['JI']:.4f}",f"{r['torque_peak_Nm']:.4f}"] for r in subset])
    pair_table=table(['初态','C1对C0同窗ms','FI力RMS变化%','FI矩RMS变化%','JI变化%','位置RMS变化%'],[
        [r['state'],r['matched_ms'],f"{r['Internal_force_RMS_N_percent_change']:.3f}",f"{r['Internal_moment_RMS_Nm_percent_change']:.3f}",
        f"{r['JI_percent_change']:.3f}",f"{r['position_RMSE_mm_percent_change']:.3f}"] for r in pairs if r['mode']=='C1'])
    def write(name,text):(OUT/name).write_text(text.strip()+'\n')
    write('SOURCE_EQUATION_TO_CODE.md',r'''
# 原始公式到独立代码

来源为项目主目录真实PDF，11页全文已读，关键公式、Fig.1和SectionVI经原页图核对。原文件SHA、全文与页图在shared_audit/paper/。以下代码均为developsuit/caccavale_2008/controller.py，未修改或继承其他方法控制器。

|原文|机制|函数/状态|实现及差异|
|---|---|---|---|
|1|双臂动力学、robot-on-object h，机器人受力−Jᵀh|输入Physical Observer；JointPID|机器人动力学不用于逆动力学或接触抵消；只在预先选定PID常值增益时取名义质量对角量|
|2|物体M、C、g，he为双臂施加合力，henv为物体对环境|external_acceleration|原物体质量/完整COM惯量；C=diag(mSω,SωJ)，g=[−mRᵀg0,0]，未替换为跟踪误差|
|3–6|grasp、operation/Internal|grasp / split_wrench|W=[I,0,I,0;S(r1),I,S(r2),I]；正r从COM到EEF；V=orth null(W)，hI=VVᵀh，hE=W†Wh|
|7|刚性映射|rigid / com_plan|从任务物体原点转COM，再转两EEF；保留原不同EEF固定旋转偏移，使用共同虚拟刚度轴|
|8–9|二阶CLIK；误差为四元数向量部|clik_acceleration / qr,dqr|在q_ref,dq_ref做FK/J/Jdot；移动基座完整二阶偏置及因果基座加速度；角误差不替换为欧拉差或2倍rotvec|
|10|标准关节PID|JointPID.step / integral|tau=Gp(qr−q)+Gv(dqr−dq)+Gi integral(qr−q)，零积分初值，无M/h前馈、无裁剪|
|11–12|pd−pr、RrᵀRd四元数|quaternion_error / spring|保留原符号，选η≥0连续半球，world epsilon=Rr epsilon_body|
|14–15|有限位移平移势能与耦合矩|spring|Kp'=(Rd Kp Rdᵀ+Rr Kp Rrᵀ)/2，f=Kp' dp，mu_p=.5 S(dp)RdKpRdᵀ dp|
|16–19|有限姿态势能与几何转矩|spring|Vo=2 epsilon_bodyᵀKo epsilon_body；mu_o=2(ηI−S(epsilon_world))ᵀRrKoRrᵀ epsilon_world|
|20|二阶六维阻抗|internal_acceleration|M dotDeltaV+D DeltaV+hDelta=h，未降为一阶|
|21|能量论证|记录Vp/Vo，仅作审查|原页动能项印作K而非M，未据此宣称闭环证明|
|22|External物体参考ODE|external_acceleration / ext.p,R,v|严格印刷符号；没有把问题项偷偷改成稳定版本。物理静态平衡/恢复方向失败，不能称完整方法验证|
|23|期望环境阻抗|独立反例与代数审查|不另写替代式23控制器绕过式22；henv不直接测量/反馈|
|24|每臂完整二阶Internal|internal_acceleration / ins[2]|独立p,R,v状态；M、D、几何刚度齐全，hI仍是各臂6D；输出参考a后进入CLIK|
|Fig.1|External→刚性映射→Internal→运动内环|CaccavaleAdapted.step|C0/C1/C2/C3同内环，OFF为精确参考旁路，避免残留柔顺|
|SectionVI|集中式传感和1ms控制|run_short|两臂因果F/T每1ms同时可得，无100Hz总线；原0–36任务定义只按当前索引读取|

每1ms流程：本地/集中可用测量→W与Internal分解→印刷External（若ON）→刚性映射→二阶Internal（若ON）→参考关节处二阶FK/CLIK→纯PID→原80Nm安全拒绝→原1ms物理推进。参考p/R/v与qr/dqr在同tick计算完成后推进到下一tick，raw日志保留pre-step状态。

必须区分：37项实现恒等式/方向/接口测试通过，另两项原文External物理条件失败。不能把这39项合称PASS。详见PHASE_A_RESULTS.json和EXTERNAL_IMPEDANCE_AUDIT.md。
''')
    param_rows=[]
    defs=[('PID_P','Nm/rad','关节位置'),('PID_D','Nm·s/rad','关节速度'),('PID_I','Nm/(rad·s)','关节位置积分'),
        ('clik_kPp','s⁻²','CLIK平移恢复'),('clik_kPo','s⁻²（乘四元数向量）','CLIK姿态恢复'),
        ('clik_kVp','s⁻¹','CLIK平移速度'),('clik_kVo','s⁻¹','CLIK角速度'),
        ('alpha','无量纲','External惯性比例'),('D_external','前三N·s/m，后三Nm·s/rad','External阻尼'),
        ('Kp_external','N/m','External平移刚度'),('Ko_external','Nm/rad小角度','External转动刚度'),
        ('M_internal','前三kg，后三kg·m²','Internal虚拟惯性'),('D_internal','前三N·s/m，后三Nm·s/rad','Internal阻尼'),
        ('Kp_internal','N/m','Internal平移刚度'),('Ko_internal','Nm/rad小角度','Internal转动刚度')]
    for key,unit,meaning in defs:
        param_rows.append([key,original[key],unit,p[key],meaning+'；'+('按机器人惯量一次适配' if key.startswith('PID_') else '原值保留')])
    write('SOURCE_PARAMETERS.md',f'''
# 来源参数与唯一预先冻结适配

SectionVI pp.582–583的原实验为两台6关节COMAU Smart-3 S；其中滑轨机械锁止，实际高频集中式1ms采样。载荷为0.24×0.24×0.45m纸箱，质量1.3792kg、COM惯量diag[.03,.03,.0123]kg·m²，橡胶盘抓取；115s任务包含9s抓取、30s自由运动与76s环境接触。与本项目被动动基座、0.25kg刚性weld及36s任务不同，不替换当前机器人或载荷来贴近原实验。

{table(['参数','原论文值','实现物理单位','本次A1值','用途/依据'],param_rows)}

PID原页只列数值，没有把工业servo-amplifier命令与本项目Nm接口的标定关系写出。表中单位是将式10解释为当前关节力矩输出时的量纲，不能伪称原工业驱动器的标定单位已经确认。原文参数作为配置完整保留，但本轮未用它另跑一个物理候选；只有一套预先冻结A1实际运行。

A1仅对PID取S1两臂名义Mqq对角平均Iref={p['PID_frozen_effective_joint_inertia_kg_m2']}，一次选择标量λ=20/s，常量Gp=3λ²Iref、Gv=3λIref、Gi=λ³Iref。对应孤立常惯量关节特征(s+20)³；不是全闭链稳定性证明。增益在所有模式、S1/S2完全相同，执行时不再在线乘M或加h。初始化积分为0，未用历史Ours力矩或静态重力前馈填入积分。此选择会产生可见的重力接管瞬态，本轮不为改善短窗重调。

External原αp=αo=1.5、全部External/Internal阻尼/刚度/虚拟惯量和CLIK原值保留，没有缩小Internal反馈。实际物体M依据原MJCF的0.25kg、COM[.02,0,.008]m和旋转后的完整惯量构造：

`J_COM_object_axes={p['inertia_object_axes']}` kg·m²。

控制器实际使用object_mass_matrix与inertia_object_axes。冻结JSON中保留的inertia_kg_m2是原论文来源列[.03,.03,.0123]，未作为本项目动态惯量使用。配置名称中的ONE_DIMENSIONAL表示一次标量λ整定标识，实际控制与状态始终全六维。

原SectionVI第二处称“式22”的M_pI/D_pI/K_pI等参数，按其I下标、式24和矩阵尺寸明确属于Internal，不把它误作第二套External。kVp按原页印刷192保留，未改成19.2。旋转刚度几何表达不是直接三个欧拉PD。

数值适配只用1ms隐式阻尼保持高D/M下可计算性，刚度/C/测得wrench在本tick保持；1ms步长和物理求解器未变。该离散方式与原论文未披露的积分器不能声称相同。数学和实际运行每步都记录印刷式的离散残差及未隐式处理前的连续加速度，未以限幅隐藏大加速度。

完整冻结与源SHA见PARAMETERS_FROZEN_BEFORE_PHYSICS.json；控制核心自冻结至所有闭环/重放未改。
''')
    write('EXTERNAL_IMPEDANCE_AUDIT.md',r'''
# 印刷式22与其物理目标不一致：未获完整资格

实际原PDF p.581的式22是：

\[(A-I)M\dot v_r+Dv_r+h_\Delta=-h_e-C(v_r)v_r-g+AM\dot v_d+Dv_d.\]

本文沿其式11/15取Δp=pd−pr，hDelta的平移为正K'Δp；式1/2及正文明确he是机器人作用于物体、henv是物体作用于环境，g=[−m g0,0]。本轮没有更换这些正方向来掩盖符号问题。

第一反例为静止悬空：vd=vr=ad=ar=0、pd=pr、Rd=Rr，无环境接触，式2给he=g。式22右侧却为−he−g=−2g，左侧为0。实际0.25kg载荷的z残差为−4.905N，α=1.5下连续参考z加速度为−39.24m/s²；1ms隐式阻尼后仍非零，约−3.01846m/s²。这不是把Common误叫环境力所致，恰恰是按原定义使用包含承载重量的真实he得到的矛盾。

第二反例隔离弹性符号：用人工−g输入抵消原式固定重力偏置，只令desired y比reference正向1mm，速度均0。式15弹性力为+0.65N，但印刷式22解出的参考ay为负，向更远离期望的位置运动。该人工输入仅用于独立数学反例，不施加到真实机器人。阻尼耗散方向本身正确，不能由阻尼掩盖恢复项的符号。

此外，由式2与式23直接消元，并沿用其DeltaV=vd−vr、正hDelta的定义，应满足下列关系：

\[(A-I)M\dot v_r+Dv_r-h_\Delta=-h_e+Cv_r+g+AM\dot v_d+Dv_d.\]

这只是说明同一组印刷定义的代数冲突，**不是本轮采用的新控制律**。代码仍执行印刷版，未加入corrected模式，也不凭直觉翻转几项后称完整原方法。若要认定作者实际程序采用何种定义/勘误，需要进一步来源证据；当前不能唯一宣称上式就是原实验实现。

本轮保留了完整质量/惯量、A、D、几何刚度、C和g前馈及连续参考状态。按当前虚拟参考坐标表达body twist，求其导数时保留Rdot坐标连接项。隐式D解保持所有惯性项，离散方程残差在实际raw中可重算；连续原式加速度另存，未用滤波或限幅删除它。反例用零速度、单位姿态，因此与旋转坐标导数解释或数值积分选择无关。

原环境阻抗的目标是管理载荷与环境交互；he只是式22可测输入，不等于henv。在本轮悬空短窗，原平台支持力/冲量为0。没有把payload误差、Physical Common tracking error或移动基座外扰当henv，也没有直接读取真实物体加速度或weld反力来补偿公式。

C2/S1真实50ms、C3/S1与S2真实250ms作为PRINTED_EQ22_DIAGNOSTIC保留，全部原安全通过。C3的参考持续有下移偏置，不能解释为对环境接触的正确柔顺。没有运行C2/S2、任何1s分支或完整任务；没有给完整C3发IMPLEMENTATION-VALID或SHORT-WINDOW-READY。原文声称α≥1可保证其(22)稳定，但在当前相同符号定义下独立条件未通过；不把此源公式一致性障碍写成原理论在本机器人上已被证伪。
''')
    write('INTERNAL_IMPEDANCE_AUDIT.md',f'''
# 完整六维二阶Internal与可测物理作用

原式24：M_I(dot v_d^r−dot v_r^r)+D_I(v_d^r−v_r^r)+hDelta_I^r=hI^r。代码internal_acceleration保留该符号，对每臂分别存p、R、v，输出六维a；正robot-on-object hI使参考向负方向让步，不能改写成正力跟随。全部三力、三矩符号测试、零输入平衡、1秒独立1D矩阵指数响应对照、多轴有限性及刚体移动零误差测试通过。

惯性[2,1,2]kg和转动惯性2I kg·m²、阻尼[1000,1000,1000,80,80,80]及原Kp/Ko完整保留。spring实现式14–18的耦合平移矩与有限姿态弹性矩。不是Carriero的一阶柔顺，也未叠加Ours局部全频补偿。

每臂使用同点、共同虚拟刚度轴表示的内部6D wrench。物理EEF原抓取旋转偏移没有改变；世界角速度/角加速度不因固定偏移而改变，CLIK目标物理姿态为R_virtual R_grasp。External输出先做式7，再进入两个Internal状态，顺序符合Fig.1。

C0/C2的Internal OFF为当前nominal位姿/速度/加速度的精确旁路；C0/C1的External OFF亦旁路，避免旧虚拟位移残留。数学检查包含C0→C1→C3→C2→C0实际对象切换。真实短窗每种模式从相同机械状态独立、零PID状态初始化，不使用在线切换来取巧。

所有ON层真实逐tick参考p/v积分递推均重构一致，SO(3) Lie更新误差<1e−12；各支线/角速度及加速度的最大相邻步变化在PHYSICAL_AND_EXECUTION_AUDIT的reference_continuity单列。参考p/v为连续状态积分，a随1ms保持测量可出现有限步变，本轮不声称采样输入下a为全时连续可微，也没有为曲线好看加平滑器。

{pair_table}

以上每行只比较相同初态与相同时长，10/50/250ms均如实保留，未拿不同长度累计JI排名。250ms下S1/S2力RMS分别从2.9443/2.7110降为1.2065/1.3394N，矩RMS从4.9432/4.9051降为4.5165/4.4436Nm；实际施加力矩、12D正式FI和真实payload相对C0均有非零差异。证明Internal通道具有实际执行作用，但位置误差变大、矩RMS仍较大，不能宣称已达目标精度或抓持更安全。

C1参考平移范数峰S1/S2为0.1881/0.2045mm，旋转峰0.5070/0.5008°。小参考改动不等于没有控制权限，实际作用以matched raw计算；也不能由一次250ms改善外推到1秒、稳态或36秒。正式指标并非在线hI的六维系数，两个表示始终分开。
''')
    write('GRASP_AND_FRAME_AUDIT.md',r'''
# Grasp、正方向及正式12D评价

在线使用冻结Physical Contact-Wrench Observer，h=[h1;h2]为机器人作用于物体的wrench，各自实际EEF点、世界轴、每臂[Fx,Fy,Fz,Tx,Ty,Tz]。物体受到的合矩为Σ(mu_k+(p_k−p_COM)×f_k)。因而程序r_k=p_EEF−p_COM，W下行块为+S(r_k)。原文p.577文字将r称为“EEF到物体”的方向，而式7又写p_k=p_e+R_e r_k；本轮明确采用与式7及物理力矩搬运一致的COM到EEF约定，不偷偷保留相反位矢。

在线物体COM几何由两臂当前可用EEF位姿及固定标定grasp逆变换集中估计；不读取真实payload pose。两个重构对象旋转取SO(3)均值，两个原点取平均，再加原COM偏移；当前数值soft-weld残差不被掩盖。实际抓点、weld、工具坐标均保持原样，仅在相同EEF点引入与对象共同朝向的虚拟刚度轴，以满足原文R1=R2=Re的坐标表述。

## 广义逆的明确边界

原文式4/5只写W†，并明确警告一般Moore–Penrose分配可能有不必要的物理应力，没有给出本实验唯一可实现的数值右逆；式6又给hI=V V†h，V是null(W)的满列秩basis。此PDF本身不足以重建其“应力最优”载荷分配。

本轮为保留式6的Euclidean含义，明确用正交V=orth null(W)，hI=VVᵀh；相容operation为hE=Wᵀ(WWᵀ)⁻¹Wh。于是W hI≈0、h≈hE+hI、rankW=6、dimnullW=6，逐样本核查。它不是声称任意右逆等价，也不是声称该MP选择消除了原文所警告的物理应力；这是须披露的实现选择和来源未指定内容。若以后选择基于柔性/载荷分配的不同右逆，将是实质改变，需重新审计，不能静默替换。

程序保存完整W、V、P、右逆、hE/hI与6D basis系数。数学测试检查力矩搬运、正负线性、投影、力/矩轴旋转一致性和12D重构；实际七支全程检查W hI、contact split和正式FI重构，残差接近机器精度。

## 正式Physical Internal

评价仅用原FastPlotRecorder/fresh Physical Observer：接触wrench旋转到实际物体轴、力矩仍在各自实际EEF，G搬至实际COM；FI12=P_I Fc，P_I=I−Gᵀ(GGᵀ)⁻¹G，原实现采用等价Cholesky正交null basis。raw完整保留F_contact/F_I_phys/P_I，未把控制器6D系数当12D指标。

控制器在线几何估计、1ms缓存及virtual轴与fresh真实对象评价不同，因此即使同为Euclidean projector也不能把在线hI与正式FI逐点等同。离线对照先将在线Internal力矩从cached EEF搬到fresh实际EEF，再转实际物体轴；仅用于诊断，不回流。

正式力/矩RMS分别是两臂6个分量堆叠的范数RMS，CSV另给单臂峰/堆叠峰、12轴RMS/峰和接触预载偏差。JI=.5*.001Σ||Wweight FI12||²，矩权4.523821833545546，和冻结链相同；它是加权二次代价，不是耗散能量。
''')
    write('CLIK_PID_EXECUTION_AUDIT.md',f'''
# 独立式8 CLIK与式10 PID

CLIK在积分生成的q_ref、dq_ref上做FK/Jacobian及速度，不把实际q的动力学逆算伪装为CLIK。式8的角误差为R_current epsilon_body，是原四元数向量部，而非欧拉差或直接rotvec。原kPp/kPo/kVp/kVo均保留。积分采用q_ref_next=q_ref+dt dq_ref+.5dt² ddq_ref、dq_ref_next=dq_ref+dt ddq_ref，实际所有分支逐tick重构一致。

移动基座使用世界参考点关系V_EEF=Jq dq_ref+Jbase vbase；完整二阶关系为a_EEF=Jq ddq_ref+frame_bias+Jbase[a_base−omega_base×v_base,alpha_base]。frame_bias由参考q/dq与当前根速度的Pinocchio零切向加速度运动学给出，包含Jdot及全部速度二次项；根世界加速度只由当前/上一次因果root twist差分，首步设0，没有读取未来样本或真实weld约束解加速度。原模型类rbf_v3只作静态名义机器人FK/Jacobian供应者，未实例化其Primary/RBF控制器。

独立有限差分测试同时扰动free-flyer与六关节，二阶重构误差<2e−6；另验固定根、移动根一阶速度、Jacobian正方向与CLIK反解已知关节加速度。仅减base速度而漏base加速度的固定基座公式未使用。

PID严格tau=P+V+I；没有机器人h或载荷前馈、没有在线M乘误差、没有Carriero速度PI、不限幅、不隐藏饱和。实际每步请求/施加完全相等，P/V/I分项精确重构tau。增益为预先一次模型量纲适配，两个模式/初态均相同。初始q_ref=q、dq_ref=dq、积分0，所以首请求tau=0；原历史ctrl仅保留原生传感缓存和评价首步torque-rate，不作为控制输出或积分初值。

该零积分接管的重力瞬态明确存在。C0/S1和S2位置峰约7.557/7.568mm，250ms末误差约4.637/4.547mm；不能把250ms无安全异常说成满足3mm精度或长期渐近稳定。各支PID积分扭矩到250ms最大约5.07–5.41Nm，数据记录其建立过程，本轮没有为了消除瞬态再换初始化或增益。

{table(['初态','模式','τ峰 Nm','rate RMS含首步','rate RMS剔首步','CLIK ddq峰 rad/s²','PID I torque峰Nm'],[[r['state'],r['mode'],f"{r['torque_peak_Nm']:.4f}",f"{r['torque_rate_RMS_Nm_s']:.3f}",f"{r['torque_rate_after_initial_handover_RMS_Nm_s']:.3f}",f"{r['clik_acceleration_peak_rad_s2']:.3f}",f"{r['PID_integral_torque_peak_Nm']:.3f}"] for r in rows if r['duration_ms']==250])}

含首步RMS受真实接管力矩跳变影响，因此完整保留并另列去首步口径，不能只展示低者。未触发80Nm硬拒绝；7支安全日志均为空。

印刷式22 C3有较大的“连续ODE原始参考加速度”（S1平移z约39.24m/s²，S2含旋转分量可更大），隐式阻尼用于稳定求解1ms虚拟状态，并不证明公式正确。raw同时保留原始与离散参考a、Internal a、CLIK目标a/ddq及所有PID分项，不能把六维混单位最大值当一个物理加速度范数；CSV线/角峰另列。未出现此前Carriero那种直接把参考差分加速度乘M进入力矩的结构，本次PID不直接使用ddq参考，但保留CLIK完整二阶路径。
''')
    write('COMMUNICATION_AND_INFORMATION_AUDIT.md',r'''
# 高频集中式信息与真实控制时序

本轮是原生高频集中式经典参考：MuJoCo1ms、本地/集中控制1ms、两臂wrench集中采集1ms、两臂各自PID1ms；没有强加100Hz总线、1ms通信延迟或Carriero peer缓存。当前raw的central_contact_refresh_index、PID_refresh_index和模式标志逐tick保存。七支共1550次集中采集/每臂1550次PID更新，另7×10步独立重放单列，不计为主实验重复样本。

在线可用：两臂当前可得q/dq、EEF pose/twist、本臂root pose/twist、原F/T Observer，两臂集中几何重构与全h分解，以及已知固定载荷/抓取几何和当前计划样本。每个节点不被要求只能读本臂信息，因此它比有限通信本地方案获取更多高频全局信息。不存在把它与Ours的100Hz通信当同预算的比较。

控制律直接接口以外的离线评价量：真实payload pose、fresh全局Physical Internal和实际COM投影、真实payload twist/acceleration、平台支持评价。原hard_safety内部允许用其固有物理量判定finite；这个安全路径不是控制反馈。控制器文件不导入MuJoCo或任何历史控制器，信息源由Measurements的正式传感接口提供。没有weld ground-truth作为在线wrench，无额外Common tracking补偿。

需要完整披露继承的测量模型：冻结NominalWrenchEstimator内部会把plant的完整qpos/qvel、上一实际ctrl、已施加外载、eq_active复制到静态名义模型做distal补偿，其中包含载荷机械状态；并采用静态weld torque-map标定。它不读取plant的实时efc_force/weld反力。以上是本轮按要求保留的原Observer模型，Ours等同链已有此条件，不能声称整条感知链只需本臂关节传感。Caccavale控制核心没有另外直接读取真实payload、qacc或全局FI；“离线评价量”指不将该评价输出直接反馈，不是否认Observer内部既有状态依赖。

旧native MjData恢复后不额外forward：raw F/T、site/root通常为t−1ms，名义补偿t，fresh正式评价t。记录raw_sensor_time、compensation_time、evaluation_time、centralized_sensor_time；不从当步weld解填补该相位差。所算tau(t)施加[t,t+1ms)。不同模式初始原生qpos/qvel/qacc/raw F/T及正式FI逐位相同。

本次无网络模拟器或真实网络包日志。每次实际采集记录两臂12个float64 wrench，raw.nbytes为96字节，分支run_result保存实际内存样本计数与字节；这只是已记录集中wrench数组量，不冒充传输包或物理网络流量。额外q/dq/EEF/root等集中读取字段也已列明，不能把96B说成完整算法通信成本。physical_network_bytes=N/A。

真实“测量+控制”平均每tick约4.1–4.35ms（见CSV，I/O和fresh评价不在其中），1kHz是虚拟调度，未证明硬实时。单机负载与历史方法不同，本轮不做耗时排名。

参考采用原schedule当前整数索引的desired_pose/desired_twist/desired_acceleration，不读取未来索引、不构建整条未来样条，也不读真实未来状态。初始化External/Internal使用当前计划运动，CLIK取当前实际关节；S2的Circle当前速度/加速度由合法任务参考给出，不从未来真值推导。基座加速度首步0假设及后续因果差分公开记录。
''')
    write('SHORT_WINDOW_RESULTS.md',f'''
# 七支实际短窗；20个同窗统计

S1=原16s稳定持载、S2=原19s Circle代表状态，来自已有合法Ours机械运行存档，仅用于资格；不移植任何Ours控制内态。初态原生哈希、前100ms平台支持为0的历史证据、当前support=0、双weld有效和J有效见shared_audit/SNAPSHOT_AUDIT及对应旧原始审计。每支保存初态MjData/controller，10/50/250ms在同实例推进并各存checkpoint，未为了各窗口重置。

C0先执行；通过其250ms原安全后才运行相同初态C1与印刷C3。C2仅补S1的50ms。所有请求均真实施加、实际1ms物理推进，总主实验1550步。未执行C2/S2、1s或从0秒连续任务。C3为原文一致性未解决下的诊断，不是完整方法资格PASS。

{mt(rows)}

{pair_table}

力/矩/12D加权JI以原正式链评价，不以控制器估计误差替代。所有JI按同初态、同10/50/250ms比较，不跨长度排名。C1对C0的真实施加力矩、正式FI和payload运动均有可测变化；完整差异与初态逐位一致证据在MATCHED_MODE_COMPARISONS.json。

各支平台支持力和冲量均0、双weld始终有效；250ms平均接触Common Fz约2.40–2.47N，和0.25kg重力相近但存在载荷加速度瞬态，完整时序绘图保留，不能把瞬时差异当承载不足。原预载偏差/实际接触/全部12轴FI均在raw/CSV，不由Internal降低自动推断抓持更安全。weld状态不能认证真实摩擦裕度。

7次各10ms独立原生初态重放均通过，全部非计时数组逐位一致；只报告这70个验证步，不声称完成1s或整程重放。见REPLAY_INTEGRITY.json。

![payload](figures/01_payload_errors.png)

![S1完整FI](figures/02_S1_complete12D_Internal.png)

![S2完整FI](figures/03_S2_complete12D_Internal.png)

![阻抗内态](figures/04_impedance_reference_states.png)

![执行代价](figures/05_actual_torque_rate_and_CLIK_acceleration.png)

![积分与承载](figures/06_PID_integral_and_actual_load.png)
''')
    write('SAFETY_AND_FAILURE_RECORD.md',r'''
# 安全与未通过项分开记录

7个主物理分支均无原硬安全拒绝、无NaN/Inf、双weld有效、无求解器warning、无力矩或速度裁剪。最大请求/施加力矩7.021482Nm，原门槛严格|tau|<80Nm，余量72.978518Nm。10/50/250ms只是监控和checkpoint，未重置；6支250ms、1支50ms，共1550物理步。日志和raw全部保留。

失败的是两项印刷式22物理条件：静态悬空零误差非平衡、弹性恢复方向反向。它们是原文同组定义之间可独立复现的数学一致性障碍，不是“真实机器人力矩超限”，不是求解器故障，也不是已正确执行物理一致完整方法后得到的纯性能现象。数值残差等于0只表示忠实执行印刷式，不能使该源条件变成PASS。

CLIK与PID没有发现确定的实现错误；其短窗重力接管瞬态/载荷误差及较高Internal是本冻结零积分PID适配的真实结果，仍有性能局限。C1通道物理作用成立，但不能外推为稳态或全任务合格。

一次附加离线关节积分测试曾要求不同浮点结合顺序下逐位相等，产生约1ulp差异。旧测试/分析/日志保留analysis_revisions/floating_point_association；最终独立代数检查使用1e−14舍入容差，实际原运算顺序重构则逐位一致。没有改变控制器、参数或重跑短窗挑选数据。物理执行前PhaseA的C0/C1实现接口子门通过，式22两项已失败；后加的是模式切换与积分审计，附加测试修正不改变最初的两项External阻塞。

最终不发完整CACCAVALE-IMPLEMENTATION-VALID、CACCAVALE-SHORT-WINDOW-READY，不进入1秒或0秒连续任务。保留CACCAVALE-INNER-LOOP-READY（只限已测250ms）、CACCAVALE-IMPEDANCE-AUTHORITY-VERIFIED（仅Internal）、CACCAVALE-PERFORMANCE-LIMITED（C0/C1短窗），完整C3为CACCAVALE-ADAPTATION-BLOCKED／SOURCE-EQ22-UNRESOLVED。没有将原论文的理论保证在不满足/未明确的前提下宣布失效。
''')
    write('ADAPTATION_AND_ASSUMPTIONS.md',r'''
# 实质适配与理论边界

1. 原两台工业六关节固定根（其中滑轨锁死）改为项目原两独立被动移动基座六关节臂。原抓取/weld/质量惯量/悬架/执行器/扰动/schedule全部不动；没有把本项目改成原115s纸箱接触实验。仅短窗从原Ours机械存档初始化，非正式性能排名。
2. 原Σ1=Σ2=Σe的共同朝向通过同EEF点的虚拟刚度轴实现，物理EEF保留原固定抓取旋转。物体参考在真实COM，当前任务原点参考先正确搬至COM；完整旋转惯量由原模型静态参数取得，不把载荷重复加进关节PID。
3. 本轮实际采用原式6的Euclidean nullspace表示，相容W†为MP。原文警告MP可能产生不必要的物理应力且未给唯一数值替代，此来源缺口明确保留；不称任意广义逆等价或应力最优。r位矢方向按式7及实际力矩搬运统一。
4. External严格按印刷式22，未修正明显不一致的弹性/C/g符号。其物理平衡/恢复条件未过，不等同已复现具有原文宣称物理行为的完整External。只读式23作代数审查，不偷换成另一个控制器。
5. Internal保留完整二阶M/D/几何刚度；External也保留M/C/g/A。数值上采用1ms隐式D、held spring/C/h与Lie姿态积分，克服原高阻尼和当前小载荷导致的离散刚性。它是数值实现差异，不是删除惯性、加经验接触K、降低反馈或引入高频Internal增强器。
6. 移动根二阶运动学含Jdot/速度二次项、根加速度及Pin切向/世界classical转换。根加速度用因果相邻测得twist差分，首步0；不可将其称为精确已知基座加速度。该误差与原静止根条件不同。
7. 原式10PID不加逆动力学/重力前馈。依据固定模型惯量一次适配其常值P/D/I；没有扫描参数。零积分启动会出现毫米级落差和Internal接管瞬态，保留而未用历史Ours力矩补偿。
8. 传感接口和延迟相位完全沿原NominalWrenchEstimator；集中1kHz两臂信息是额外资源，不与Ours有限100Hz交换等预算。fresh真payload/全局FI只作评价，weld真值只可能出现在原硬安全路径，不做控制。
9. 原文(20)/(22)/(24)连续时间/理想精确内环/刚体tight grasp推论不自动覆盖有限PID、1ms数字积分、F/T缓存延迟、被动根与数值soft-weld。安全250ms与确定性10ms重放不证明渐近稳定、硬实时、真实摩擦安全或跨工况性能。

当前停止理由是完整External源定义一致性尚未解决，同时零积分PID适配仍有精度代价；不是以换接触模型、修改预载、放宽力矩、继承其他控制器来获取合格标签。名称始终为Caccavale2008 adapted printed-equation diagnostic / C0-C1 qualified subchains。
''')
    write('REPORT_zh.md',f'''
# P7-C6：经典六维协作阻抗独立实现与初步闭环

**已完成独立源码、全文公式核查、39项数学/接口检查及7支真实MuJoCo短窗；完整C3暂不具备后续连续任务资格。** 37项实现/运动学/信息/安全测试通过，两项原文印刷式22的静态平衡与弹性恢复方向未通过。没有改符号后冒充原式，没有调参或修改任何旧控制器/归档，没有运行1秒或36秒。

明确结论：C0/C1子链达到**CACCAVALE-INNER-LOOP-READY**与**CACCAVALE-IMPEDANCE-AUTHORITY-VERIFIED（仅Internal）**，同时**CACCAVALE-PERFORMANCE-LIMITED**；完整C3为**CACCAVALE-ADAPTATION-BLOCKED（SOURCE-EQ22-UNRESOLVED）**。不发完整IMPLEMENTATION-VALID或SHORT-WINDOW-READY，不把印刷公式的有限短窗安全运行当作其目标环境阻抗已实现。

## 本轮实际做了什么

论文为主目录真实11页PDF，DOI10.1109/TMECH.2008.2002816；全文、Fig.1、控制方程、SectionVI和关键原页已核查并归档。新控制代码仅在developsuit/caccavale_2008/，顺序完整保留External→刚性映射→Internal→二阶CLIK→纯关节PID。全部三维力与三维矩都执行，没有平面化、普通PD替代阻抗、Carriero一阶柔顺、Ours Primary/NTSMC/RBF/LocalFullBand或HQP/MPC。

参数只采用一套预先冻结A1：原External/Internal及CLIK参数原值保留，实际载荷质量/完整COM惯量来自未修改模型，关节PID按名义对角惯量和一次λ=20/s量纲整定，所有模式一致。PID零积分初值、无M/h前馈、无力矩/速度裁剪。原MuJoCo1ms、模型、weld、传感Observer、被动根、执行器与80Nm硬安全均不改。

S1=16s稳定悬空、S2=19s Circle代表状态，用合法历史Ours机械native快照，只恢复真实机械/传感缓存，不复制控制器。C0先在两初态各完成10/50/250ms同实例监控，再同初态运行C1和印刷C3各250ms；C2只补S1的50ms。共1550主实验物理步，全部原安全通过、双weld有效、平台支持/冲量0、无warning或非有限。原始raw、请求/实际tau、完整阻抗/CLIK/PID内态、初态/终态和各stage原生checkpoint全部保存。

## 为什么完整External尚未合格

原文式2及定义给静止无环境接触时he=g，式11/15给弹性恢复方向K(pd−pr)。但原印刷式22静止零误差右端为−he−g=−2g；本0.25kg系统残差−4.905N，原连续参考az=−39.24m/s²，1ms隐式阻尼后仍非零。隔离重力偏置时，desired y正移1mm又得到负参考ay。这两项均有独立数字反例；与坐标导数、PID、参数或weld有限刚度无关。

用式2和式23消元可明确看出与印刷式22的hDelta/C/g符号不一致，但本轮不选择一个修正版控制律，也不声称知道作者实际工业程序的符号。C3只执行并记录印刷版诊断。更完整代数、原页及明确未通过条件见[External审计](EXTERNAL_IMPEDANCE_AUDIT.md)。不把实际合wrench he叫环境wrench henv，不用跟踪误差或基座外扰充当环境力，不用真物体加速度/weld反力修补公式。

## 实际250ms结果与权衡

{mt([r for r in rows if r['duration_ms']==250])}

同250ms，C1对C0的JI下降S1约17.66%、S2约18.78%；力RMS明显下降，矩RMS下降约8.6%/9.4%，但位置RMSE分别由5.852/5.787mm增至7.333/7.248mm，体现Internal作用与运动代价。S1/S2所有10ms、50ms、250ms变化均在[短窗报告](SHORT_WINDOW_RESULTS.md)，包括不利结果；未按不同运行长度累计JI排名。C0的零积分重力接管使位置峰约7.56mm，到250ms回落约4.6mm，不能称达到3mm精度或长期稳定。C3安全250ms不改变其External源条件失败。

主实验最大tau7.021482Nm，原80Nm余量72.978518Nm。torque-rate含真实首步接管约294–295Nm/s RMS，剔除首步约35.6–38.4Nm/s；两种口径均保留。C1参考平移范数峰约0.19–0.20mm、转动约0.50°，通过独立CLIK/PID对真实tau/12D FI产生可测作用；PID积分扭矩峰约5.4Nm。不能把小参考改动说成无作用，也不能由Internal减小推断抓持更安全。平均实际Common Fz约2.40–2.47N、平台支持0，时序保留载荷加速度引起的变化；weld不认证摩擦裕度。

## 实现与论文的差异

原文为115s工业固定根纸箱/橡胶盘与环境接触实验；本项目保持原动基座/0.25kg/weld/任务。当前不同抓取朝向以同EEF点虚拟共同刚度轴处理，参考与wrench正确搬至COM。原文未唯一指定W†且警告MP物理应力，本轮显式保留式6 Euclidean V V†，相容operation用MP，不声称它物理应力最优；此来源缺口单列。

完整原式8保留，在q_ref/dq_ref做FK/J/Jdot，移动根的速度、完整二阶偏置和因果加速度进入CLIK；不是仅减根速度。关节输出仍原式10的独立位置/速度/积分反馈，常值增益一次适配，不在线加名义重力/逆动力学。虚拟阻抗用1ms隐式阻尼和Lie姿态积分，连续原式a与离散a均记录，这一数值实现未被原文披露；原连续证明不自动推广。

本轮集中1kHz两臂wrench、关节及根状态读取，比Ours有限100Hz信息结构有更多高频全局资源，未强制100Hz。真实测量+控制平均约4.1–4.35ms，1ms虚拟调度不等于硬实时。网络传输量N/A，只记录真实集中采样数及内存数组字节。原F/T/site/root缓存t−1ms、名义补偿t、fresh评价t保留；没有用真值补齐传感时序。当前索引读取原计划pose/twist/acc，不构建未来样条。冻结Observer内部原有完整机械状态/上一实际ctrl及名义约束模型补偿也如实继承，包括载荷状态依赖；控制核心没有额外直接读取真payload或实时weld反力。完整感知边界见信息审计，不能把“评价不回流”写成“整条感知链不需要载荷状态”。

## 最终十二问

|问题|回答|
|---|---|
|1 完整六维双层结构是否实现？|印刷结构与所有状态/参数均实现；但式22目标物理一致性未通过，不能称完整方法复现资格通过|
|2 集中双臂Physical Wrench正确获取？|是，原Observer每1ms两臂因果输出，真实缓存相位保留，未读weld反馈|
|3 Internal分解一致？|rank6、null维6、零合力/矩与contact=operation+internal通过；采用Euclidean表示，原W†未唯一指定的物理分配限制公开|
|4 两层机制保留？|二阶M/D/有限姿态几何刚度及External动力学/A齐全，没有改成PD/一阶；印刷External反例仍阻塞|
|5 动基座进入CLIK正确？|完整速度与二阶关系通过独立free-flyer有限差分；因果加速度估计及首步0假设如实记录|
|6 独立PID闭环？|是，只有式10三项、同一预先冻结增益、零积分，不继承任何其他控制器|
|7 C0能稳定运行？|两初态250ms无原安全异常、状态有界；只支持基本短窗执行，精度与长期渐近稳定尚不足|
|8 C1可测作用？|是，同初态/同窗真实tau、payload与正式FI均变化，JI下降但位置误差增大|
|9 C3安全250ms/1s？|两初态印刷诊断250ms均安全；因源条件未过且参考物理方向不合理，不执行1s，不标SHORT-WINDOW-READY|
|10 失稳/失败属于什么？|本轮无物理安全失稳；完整资格受源式22定义一致性阻塞，PID启动精度是可测适配性能限制，不冒充纯原算法性能失败|
|11 进入原0秒连续任务？|暂不建议。先解决External来源一致性和完整C3数学资格；本轮不继续改符号/调参或跑10.5/17/36秒|
|12 相较Ours额外资源？|每1ms集中获取两臂F/T与状态、集中grasp分解，已知载荷质量/惯量与抓持标定；不等100Hz通信预算、不做本轮排名|

## 可复查证据

39项测试明细在[PHASE_A_RESULTS](PHASE_A_RESULTS.json)，37项PASS、2项明确未过；附加积分检查的浮点结合顺序误报及修正保留在analysis_revisions，控制核心/参数/真实短窗未改。七次独立初态10ms重放全部非计时数组逐位一致，见[REPLAY_INTEGRITY](REPLAY_INTEGRITY.json)；没有声称重放了1秒或完整任务。

全部历史科学文件在本轮入口以实际存在清单冻结并作末尾哈希检查，包括C5结果及完整ZIP；旧C5已登记的可选C4归档缺口不被重建或改写。见[保护审计](PROTECTED_FILES_HASH_AUDIT.json)。新raw、模型参数、实际源码快照、环境、输入哈希、日志和六张图完整封存。统一指标保留[20行CSV](SHORT_WINDOW_METRICS.csv)，独立重算入口见[REPRODUCE](REPRODUCE.md)。

详细文档：[公式映射](SOURCE_EQUATION_TO_CODE.md)、[参数来源](SOURCE_PARAMETERS.md)、[适配边界](ADAPTATION_AND_ASSUMPTIONS.md)、[Internal](INTERNAL_IMPEDANCE_AUDIT.md)、[frame](GRASP_AND_FRAME_AUDIT.md)、[CLIK/PID](CLIK_PID_EXECUTION_AUDIT.md)、[信息](COMMUNICATION_AND_INFORMATION_AUDIT.md)、[安全](SAFETY_AND_FAILURE_RECORD.md)。
''')
    write('REPRODUCE.md',r'''
# 复现与停止范围

环境解释器为/home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python，项目根/home/yinwz4/vscode_project/dual_arm_stable_grasp。实际模块执行顺序：initialize→test_equations→run_short（C0 S1/S2，再C1，再印刷诊断C3，再C2/S1）→replay_short→analyze→plots→write_reports→finalize。没有运行任何历史控制器或完整任务。

不要在已有short_windows里重跑；run_short对现存目录拒绝覆盖。若需重做真实物理测试，在完整项目独立副本中配置新OUT，保持controller和参数SHA不变，保留所有旧科学输入。原冻结模型为developsuit/assets/robots/mobile_robot.xml，必须设置model.opt.timestep=.001而不改XML默认值/求解器。所有分支均先恢复原生MjData，保留qacc_warmstart、F/T/site缓存、约束和时间；不可只恢复qpos/qvel后额外fresh-forward。

每支initial_controller.pkl.gz保存独立PID/CLIK/两层参考状态；pickle的models字段按__getstate__置None，恢复后attach新Measurements.bias.arms名义运动学模型，不能把别的控制器当模型恢复。initial_auxiliary记录previous_tau和evaluation-only last_eef_twist，初态为None；零滤波Observer无需额外滤波历史。previous_tau只计算首步rate，绝不灌入PID输出/积分。

```bash
cd /home/yinwz4/vscode_project/dual_arm_stable_grasp
PYTHONDONTWRITEBYTECODE=1 /home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python -m developsuit.caccavale_2008.test_equations
```

测试审计正常退出表示检查完成，不代表所有条件PASS：必须查看PHASE_A_RESULTS.json，完整源条件仍False，blocked两项式22物理反例。不要因37项实现测试通过而删掉两个失败。最终数学/信息等补充检查和先前执行日志均保留。

当前已完成的物理实验命令记录在每支command.json；run_short --state S1 --mode C0等只适用于新的独立OUT。C3/C2永远标PRINTED_EQ22_DIAGNOSTIC，保持源式符号，不引入corrected分支。本轮不运行1秒，也不扩展0秒任务；原80Nm门与finite/weld检查必须保留。

## 包内独立正式指标重算

完整ZIP包含source_final、原始论文、七支全部raw/native/controller、initial_states、任务schedule、参数、图表和日志。解压后，无需旧结果目录即可运行：

```bash
PYTHONDONTWRITEBYTECODE=1 /path/to/python /path/to/results/p7_c6_caccavale_2008_initial_qualification_v1/source_final/developsuit/caccavale_2008/recompute_metrics.py --result-dir /path/to/results/p7_c6_caccavale_2008_initial_qualification_v1 --output /tmp/p7_c6_metric_check.json
```

该命令只用包内raw与snapshot内原正式metrics函数重算20行全部正式字段并校验P_I F_contact=FI，绝不执行仿真、不读取真实weld反馈，不把C2的50ms JI拿去比C3的250ms。包内PORTABLE_METRIC_RECOMPUTATION.json记录本次实际运行结果。

trajectory.npz是每个接受输入之前t的物理/参考样本，tau用于[t,t+.001)；attempted_control_ticks保留全部请求，若有被拒绝请求则request_accepted=False、tau_applied记之前实际值，failure记录完整分项。本次7支均无拒绝，两数组相同。10/50/250ms只是同实例前缀和checkpoint，不是三次独立run。

raw内包含真实payload/desired六维误差、原Observer contact、正式F_contact/P_I/FI、每臂12D控制Internal及6D坐标、W/V/右逆、External/Internal p/R/v/a/弹性能、连续原式a与离散a、CLIK qr/dqr/ddqr/J/bias/残差、PID误差/积分/PVI/实际tau/rate、实际Common、平台/weld/solver/真实时序。静态source参数及原始来源在冻结JSON，模型/源码快照在source_final；全部文件SHA在ARTIFACT_SHA256.json，完整ZIP及CRC/条目检查在包外.package_audit.json。

C0/C1允许作子链基础资格证据；C3仅诊断，没有获得完整物理一致External资格。重放覆盖七支各10ms共70步，不是1s或整程。当前有限短窗结论不外推为真实抓持裕度、硬实时、连续鲁棒稳定或正式论文性能排名。
''')
    write_json(OUT/'QUALIFICATION_DECISION.json',dict(
        classification=['CACCAVALE-INNER-LOOP-READY','CACCAVALE-IMPEDANCE-AUTHORITY-VERIFIED','CACCAVALE-PERFORMANCE-LIMITED','CACCAVALE-ADAPTATION-BLOCKED'],
        scope=dict(inner_ready='C0/S1,S2 safe250ms only',authority='C1 Internal measured real effect only',performance_limited='C0/C1 short windows; not a ranking of original full method',adaptation_blocked='full C3: source Eq22 physical equilibrium/restoring inconsistency unresolved'),
        full_CACCAVALE_IMPLEMENTATION_VALID=False,full_CACCAVALE_SHORT_WINDOW_READY=False,
        math_tests_total=len(phase['tests']),math_tests_passed=sum(r['passed'] for r in phase['tests']),
        source_conditions_failed=phase['blocked_conditions'],C3_250ms_safety_pass=True,C3_1s_executed=False,
        continuous_task_executed=False,source_external_law_modified=False,parameter_search=False,
        main_real_physics_steps=1550,independent_replay_physics_steps=70,
        recommend_original_zero_to10_5_17_36s=False,
        next_required_condition='Resolve source Eq22 definitions/signs with source evidence, then requalify full six-dimensional External before any continuous task. No new control-law variant selected in this task.'))
    print('All14 required reports/metrics/audit files prepared')


if __name__=='__main__':main()
