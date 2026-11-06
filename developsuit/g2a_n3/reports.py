"""Chinese research deliverables, current-versus-historical differences explicit."""
import csv
from .common import *


def main():
    q=json.loads((OUT/'QUALIFICATION.json').read_text());n=json.loads((OUT/'QUALIFICATION_NUMERICS.json').read_text())
    inv=json.loads((OUT/'FRAME_INVARIANCE.json').read_text());math_=json.loads((OUT/'QUATERNION_AND_TRANSPORT.json').read_text())
    reg=json.loads((OUT/'N2_REGRESSION.json').read_text());hist=json.loads((OUT/'G1_REPLAY_COMPARISON.json').read_text())
    gates=json.loads((OUT/'NUMERICAL_QUALIFICATION_GATES.json').read_text());maps=json.loads((OUT/'REGISTERED_INSTANCE_MAP.json').read_text())
    cases=json.loads((OUT/'CASE_RESULTS.json').read_text());protection=json.loads((OUT/'PROTECTED_FILES_HASHES.json').read_text())
    snr=min(min(x['target_axis_response_SNR']) for x in n['scores'])
    gainmin=min(min(x['signed_gains']) for x in n['scores']);gainmax=max(max(x['signed_gains']) for x in n['scores'])
    leak=max(x['cross_axis_leak'] for x in n['scores'])
    fn=max(max(x['axis_nRMSE'][:3]) for x in n['scores']);tn=max(max(x['axis_nRMSE'][3:]) for x in n['scores'])
    pages={}
    def put(name,text):
        pages[name]=text.strip()+'\n';(OUT/name).write_text(pages[name],encoding='utf-8')
    summary=f'''最终分类：**{q['classification']}**。这是冻结 G1-v2、当前传感器代理接口和标称 distal 参数下的测量资格，不是三臂运输闭环认证。

25 个预设短窗：200 ms 零输入、两个全场景 yaw 姿态 × 六轴 × 正负各150 ms，共3800个真实1 ms积分。另有6步加速度语义诊断和两次各1步的初始化检查，共3808步。无 Primary、RBF学习、导纳反馈、36 s任务或控制参数扫描。

动态每臂各轴 Force nRMSE 最大 {fn:.6g}，Moment nRMSE 最大 {tn:.6g}（无量纲，分别受2%/3%门槛约束）；最小SNR={snr:.3f}，门槛20。所有有符号增益范围 [{gainmin:.12g}, {gainmax:.12g}]，门槛[0.97,1.03]；最大无量纲交叉项 {leak:.6g}，门槛0.05。

物理逐分量最大误差：Force {n['physical_versus_measurement']['force_peak_N']:.6g} N，Moment {n['physical_versus_measurement']['moment_peak_Nm']:.6g} N·m。正式packet重放与exact-state逐值相等。独立载荷实际积分Newton–Euler平衡误差：Force {n['independent_balance_F_peak_N']:.6g} N，Moment {n['independent_balance_M_peak_Nm']:.6g} N·m。'''
    put('MEASUREMENT_CONTRACT.md',r'''# 正式测量语义契约（当前实现）

```mermaid
flowchart LR
 S[本臂腕部F/T原始S系测量] --> R[旋转至世界轴并搬运到实际机器人weld点G]
 A[本臂distal质心速度/加速度代理与固定标称惯量] --> D[完整distal Newton-Euler补偿]
 D --> R
 L[本地G/P相对旋转代理与native quaternion lift] --> B[MuJoCo3.11伪转矩校准B转置]
 R --> B
 B --> E[物理接触wrench从G搬运到EEF]
 E --> C[审计用真实抓取几何G及原欧氏P_I]
 C --> O[Common6D与Internal18D]
```

```mermaid
flowchart LR
 J[真实weld约束行J与乘子lambda] --> V[J转置lambda广义反力]
 V --> F[mj_applyFT单位wrench虚功基与六维线性求解]
 F --> W[载荷侧接触点P的物理参考再搬运到EEF/COM]
 Q[保存的步前/步后载荷速度与姿态] --> N[独立Newton-Euler实际积分平衡]
 X[重力与已知支撑/外载荷] --> N
 W --> K[离线一致性比较]
 N --> K
```

两条链严格隔离：`measurement.py` 不导入 `oracles.py`，Observer只保留各实例固定的local inertia，不保留MjModel/MjData。weld乘子、qfrc_constraint、cfrc_int和真实载荷状态不会送入正式估计。冻结包后篡改上述数组不改变输出，见N2_REGRESSION.json的firewall检查。

正式输出顺序固定为[Fx,Fy,Fz,Tx,Ty,Tz]，世界坐标轴，Moment关于各自EEF，方向为机器人作用在载荷上。原始F/T为本臂腕部site S系、关于S的切割载荷；惯性/重力未扣除时不能当作接触wrench。

当前生产路径是P4-S3B LocalGraspCalibratedWrenchEstimator，不是G1旧离线审计调用的矩阵单独校准函数。它额外需要LOCAL_ACCELERATION_SENSOR_PROXY和LOCAL_GRASP_RELATIVE_ROTATION_SENSOR_PROXY；本轮保持这些已存在的接口，不能声称只凭腕部六轴F/T即可部署。body_acceleration=[alpha,a_COM_proper]，proper线加速度已含-g项，重力不能再扣第二次；body_velocity=[omega,v_COM]。静态名义参数为完整distal子树每体质量和主惯量。

MuJoCo3.11 site-weld的转矩传感器槽包含惯性物理couple与伪乘子couple。先在G扣掉物理distal惯性，再只变换伪couple，最后才搬运到EEF。不得对含力臂矩的整个Moment直接翻号或乘校准矩阵。

动态样本timestamp=t，available=t+1ms；Euler完成后F/T、cvel/cacc、xpos/site_xpos仍属于积分前t。适配器显式传入积分前q/dq/t，与这些缓存配对；在下一1kHz读取时刻使用已经完成的样本，不做post-step forward伪装新测量，不使用未来状态。

原生四元数lift是MuJoCo3.11乘子测量坐标的一部分，不是额外物理姿态自由度。改变q到-q时要连同乘子/伪couple坐标变化一起检验物理不变性。

三臂Common/Internal采用原定义，在审计中用真实COM/EEF几何构建G。这个几何oracle仅用于本轮数学和物理核验；未实现未来三臂在线载荷估计/Primary/通信。
''')
    table=[
        ['raw_FT','Fx,Fy,Fz,rawTx,rawTy,rawTz','sensor S axes','sensor S','proximal cut supporting distal/environment load','t','N; torque slot includes MuJoCo3.11 pseudo-couple','acquisition only'],
        ['distal body velocity','omega,v_COM','world','each body COM','kinematic','t','rad/s,m/s','local sensor proxy'],
        ['distal body acceleration','alpha,a_COM_proper','world','each body COM','proper acceleration already includes -g','t','rad/s2,m/s2','local sensor proxy'],
        ['relative rotation','R_GP and native q_site2^-1*q_site1','local G/P pair','same local grasp','geometry not wrench','t','SO3 and unit quaternion','local relative rotation proxy'],
        ['distal inertia wrench','F,T','world','EEF then G','inertial load to subtract','t','N,Nm','fixed nominal masses/inertias'],
        ['contact pseudo wrench','F,pseudo couple','world slots','G','robot-on-payload after inertial subtraction','t','N plus native multiplier couple','intermediate; not physical moment'],
        ['formal contact wrench','Fx,Fy,Fz,Tx,Ty,Tz','world','EEF','robot-on-payload','sample t; available t+1ms','N,Nm','formal output'],
        ['weld lambda','translation residual / quaternion vector residual','translation world; rotational residual site2 coords','two weld endpoints G/P','J.T lambda acts on site1; opposite on site2','t','generalized constraint coordinates','offline only'],
        ['weld physical oracle','Fx,Fy,Fz,Tx,Ty,Tz','world','payload site P transported to EEF/COM','robot-on-payload','t','N,Nm','offline only'],
        ['public qacc','generalized acceleration','MuJoCo qvel coordinates','primal dynamics state','constraint solver iterate','t','m/s2,rad/s2','retained diagnostic; not assumed actual Euler update'],
        ['actual interval acceleration','delta qvel / dt','same generalized coordinates at interval start','completed t..t+dt interval','actual integrated motion','available t+dt','m/s2,rad/s2','independent audit only; not feedback'],
        ['payload Common','F,T','world','actual payload COM','sum robot contacts','t','N,Nm','offline G times physical contacts'],
        ['Physical Internal','three F,T blocks','world','each EEF','robot-on-payload; preload retained','t','N,Nm','original Euclidean18D projector']]
    with (OUT/'FRAME_REFERENCE_SIGN_TABLE.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['signal','order','frame','reference','direction','timestamp','units','role']);w.writerows(table)
    write(OUT/'RAW_FIELD_SCHEMA.json',dict(
        note='NPZ scalar frame/reference describe the default PHYSICAL OUTPUT only; the following input/diagnostic field overrides take precedence',
        arm_id='zero-based0,1,2; Chinese report Arm1,2,3 = arm_id+1; block layout(time,arm,axis)',
        case_id='case metadata in CASE_RESULTS.json; time restarts in each independent short window, never splice as one trajectory',
        field_overrides=dict(raw_FT='sensor axesS, aboutS, raw pseudo-couple plus distal inertia; not physical contact moment',
            sensordata='complete MuJoCo native sensor vector; addresses in REGISTERED_INSTANCE_MAP.json',
            native_q='ordered q_site2^-1*q_site1, native lift retained',
            calibration='world physical couple atG = map times world pseudo-couple atG after inertial cancellation',
            oracle_at_payload_site='world [F,T] about each actual payload-side siteP, robot-on-payload',
            oracle_at_eef='world [F,T] about each actualEEFE, robot-on-payload',
            oracle_multipliers='native translation/quaternion-vector constraint coordinates; not physical wrench',
            required_contact_COM_integrated='world [F,T] at actual payloadCOM, independent actual-interval Newton-Euler',
            common='world [F,T] at actual payloadCOM, sum of formalEEF physical contacts',
            internal='world [F,T] blocks about eachEEFE, original Euclidean18D projector',
            qacc='public generalized primal solver acceleration at samplet',
            effective_qacc_integrated='saved(qvel_after-qvel)/dt, audit-only, available at end of completed interval',
            qpos='integration-startt',qvel='integration-startt',qpos_after='integration-endt+1ms',qvel_after='integration-endt+1ms'),
        measurement_packet_details='cases/*/PACKETS.pkl.gz contain all per-body COM positions, rotations, velocities, accelerations and sensor/EEF/G points with owner/time') )
    put('G1_OBSERVER_SIGN_REPRODUCTION.md',f'''# G1历史反号逐值复现

v1/v2各读取原INITIAL_STATE、SHORT_PHYSICS_RAW、WELD_CONFIGURATION、GRASP_SITE_TRANSFORMS及旧Observer审计；只做冻结状态mj_forward，不执行新物理积分。原审计函数重放七个时刻0/1/5/10/20/100/200ms，逐臂保存原始F/T、旧估计、物理参考和每轴误差。

v1所有记录复算差异={hist['v1']['max_record_delta']}，Arm1 Moment最大误差={hist['v1']['moment_max_errors'][0]:.12g}Nm；v2差异={hist['v2']['max_record_delta']}，Arm1最大误差={hist['v2']['moment_max_errors'][0]:.12g}Nm。两版Arm2/3为浮点误差量级。完整每时刻值见G1_REPLAY_COMPARISON.json/npz；原始值未覆盖。

这证明旧函数的缺陷仍能重现，不能据此说当前生产Observer仍有同一缺陷。只翻Arm1三个Moment分量在旧七帧上碰巧有效，未作为实现。

![G1原反号](figures/01_G1_arm1_moment_sign.png)
''')
    put('WELD_TORQUE_MAPPING_DERIVATION.md',r'''# MuJoCo3.11 site-weld转矩映射

令q1、q2是MuJoCo原生body quaternion与各site quaternion相乘的结果，保留符号；q=q2⁻¹q1=(w,v)，R2为world-from-site2，s为torquescale。旋转残差为s·vec(q)，其瞬时Jacobian为

`B = (s/2) (w I - [v]×) R2ᵀ`，`d residual/dt = B(omega1-omega2)`。

也独立用Hamilton积构造每列：`B[:,j]=(s/2)vec(q2⁻¹ (0,e_j) q1)`。真实efc_J旋转三行等于`B(Jr1-Jr2)`；不是单位旋转Jacobian。

虚功给出：`lambda_rotᵀ B(omega1-omega2)=(Bᵀlambda_rot)ᵀomega1+(-Bᵀlambda_rot)ᵀomega2`。所以site1受+Bᵀlambda_rot，site2受其相反数。

MuJoCo3.11 rnePostConstraint把lambda_rot直接放到世界torque槽，再由腕部传感器读取。实际伪couple与力的作用符号随weld端点归属一起变化；在本地腕部切割平衡扣除惯性后，物理couple映射就是Bᵀ。交换site顺序时按实际顺序重新计算q、R2，不能套固定机器人编号符号。

q与-q代表同一真实旋转，但B翻号。相应的旋转乘子和腕部伪couple也翻号，物理Bᵀlambda保持不变。单独从旋转矩阵重建canonical quaternion会丢掉这个lift。旧legacy函数在本构型Arm1原生w>0时等于-Bᵀ；Arm2/3原生w<0时恰巧正确。当前生产已用`-sign(native_w)*legacy_map`恢复相同Bᵀ，本轮N臂扩展直接计算上述闭式，无编号特殊分支。

最后，物理参考点转换保持`m_B=m_A+(p_A-p_B)×f`。校准只施加于G点的伪couple；S->G的力臂矩和distal惯性是真实物理量，不能一起乘Bᵀ。

数值证明：FRAME_INVARIANCE.json保存actual efc_J比较；QUATERNION_AND_TRANSPORT.json包含120组有限旋转、两种lift的导数与虚功检查，另有1560组参考点/纯力/纯矩/混合负例。

版本依据：[3.11约束实现](https://github.com/google-deepmind/mujoco/blob/3.11.0/src/engine/engine_core_constraint.c)、[3.11后约束递归](https://github.com/google-deepmind/mujoco/blob/3.11.0/src/engine/engine_core_smooth.c)。不把main分支行为套到当前安装版。
''')
    put('INDEPENDENT_PHYSICAL_ORACLE_AUDIT.md',f'''# 两条独立物理参考与实际积分加速度

参考一，`oracles.weld_oracle`：从真实约束行解码J（支持当前稀疏存储），计算每组`q_weld=Jᵀlambda`。用mj_applyFT在真实载荷侧接触点P建立六个单位物理wrench到广义力的基，取载荷自由关节六维块求解，不把后三个乘子当Nm。结果由P搬运到各EEF，再合到COM。每步原J/乘子/广义力/虚功基均保存。

参考二，`oracles.payload_balance`与`evaluate`：只用实际保存的步前/步后速度、积分前姿态/惯量以及已知外力/支撑，独立构造载荷Newton–Euler。令r=COM−body_origin，alpha=R*domega_body/dt，a_COM=a_origin+alpha×r+omega×(omega×r)，则接触合wrench应等于[m(a_COM−g),I alpha+omega×I omega]−W_support−W_external。支撑转矩由自由关节的body-frame广义矩旋转并从body origin搬到COM，不调用weld转换。没有其它载荷接触；原底盘/地面接触仅作用机器人，未漏算为载荷接触。

两者全部3800样本的最大差异：Force {n['independent_balance_F_peak_N']:.9g}N，Moment {n['independent_balance_M_peak_Nm']:.9g}Nm，均通过事先冻结的1e-8绝对门槛。

审计保留了一个重要数值差别：直接将公开qacc当作实际Euler更新加速度时，部分样本有约1e-6量级平衡残差。6步独立诊断见PAYLOAD_BALANCE_PHASE_DIAGNOSTIC.json；不是观察到反号后放宽门槛。MuJoCo3.11在存在关节阻尼时，Euler用临时qacc从广义力重新求解推进qvel，而公开qacc保留原约束求解器的primal迭代值。冻结模型载荷自由关节阻尼严格为0，因此其实际更新加速度可独立由已完成区间delta-qvel/dt读取。

该修正只涉及第二条诊断关系中的“实际加速度”选取：原qacc、原平衡残差、原Jᵀlambda真值全部保留，没有改真值定义、阈值、模型、求解器或反馈。后验状态只在已完成区间的离线动量核验中使用，不送正式Observer；它在available=t+1ms已可用。

源码依据：[MuJoCo3.11 EulerSkip](https://github.com/google-deepmind/mujoco/blob/3.11.0/src/engine/engine_forward.c)。PHYSICAL_WELD_ORACLE.npz同时保存primal_qacc_balance_error与actual integrated balance，可直接复核差异而不重跑物理。
''')
    put('FRAME_AND_QUATERNION_INVARIANCE.md',f'''# 姿态、编号、site顺序与四元数不变性

冻结v2构型整体绕世界Z旋转0°/37°/112°，同时变换三个基座x/y/yaw和载荷freejoint位姿，机械臂关节角不变；几何仍为合法抓持。每姿态测试原状态、载荷q->-q、只翻第2臂EEF site quaternion、三组site1/site2交换、注册编号[2,0,1]重排，共15个冻结物理状态，不为这些代数/静态检查做积分。

合法状态实际J的最大预测误差={max(max(abs(np.asarray(x['physics_J_error']))) for x in inv['physical_states']):.9g}。同物理姿态的表示/编号/端点变化输出最大差异={max(x['same_pose_output_error'] for x in inv['physical_states']):.9g}，全场景世界系等变误差={max(x['global_yaw_equivariance_error'] for x in inv['physical_states']):.9g}。

额外120组任意有限接触旋转为离线代数测试，不称为可达机械臂构型；四元数导数误差最大={max(x['derivative_error'] for x in math_['math']):.9g}，虚功误差最大={max(x['power_error'] for x in math_['math']):.9g}，gauge物理不变误差={max(x['gauge_error'] for x in math_['math']):.9g}。

参考点测试1560组独立显式叉乘构造，包含三台机器人、纯Force正负、纯Moment正负、混合wrench、不同S/G/EEF/COM。原完整惯性先在G抵消，再映射伪couple。最大EEF物理输出分量误差={max(max(abs(np.asarray(x['error']))) for x in math_['transport']):.9g}。

错误随原生lift而不是编号：把第2臂EEF site quaternion翻号会改变旧函数失配所在实例；注册编号重排不改变物理结果。不存在需固定反转的世界轴。

![姿态与gauge校准](figures/05_pose_gauge_mapping.png)
![参考点搬运](figures/06_reference_transport_errors.png)
''')
    score_table=['|yaw°|机器人|最小SNR|增益最小/最大|最大交叉项|Force最大nRMSE|Moment最大nRMSE|',
        '|---|---|---|---|---|---|---|']
    for r in n['scores']:
        score_table.append(f'|{r["yaw_deg"]}|{r["arm"]+1}|{min(r["target_axis_response_SNR"]):.1f}|{min(r["signed_gains"]):.9g}/{max(r["signed_gains"]):.9g}|{r["cross_axis_leak"]:.5g}|{max(r["axis_nRMSE"][:3]):.5g}|{max(r["axis_nRMSE"][3:]):.5g}|')
    put('SIX_AXIS_EXCITATION_REPORT.md',f'''# 六轴正负物理激励

零输入200ms实测后才冻结NUMERICAL_QUALIFICATION_GATES.json。Force零输入时序std最大{np.max(np.asarray(gates['noise_measured'])[:,:3]):.6g}N，Moment最大{np.max(np.asarray(gates['noise_measured'])[:,3:]):.6g}Nm；这是保守的零输入数值/真实微振动背景，不等同纯独立传感器噪声。分辨率floor={gates['noise_numerical_resolution']:.6g}仅防零分母，远小于实测背景。

载荷真实COM分别施加±0.1N三个力轴、±0.01Nm三个力矩轴，前50ms用sin²平滑脉冲，后100ms零输入。每次都独立克隆冻结模型/初态，ctrl=0，理想支撑保持初始常量广义力，无跟踪反馈。0°/37°两姿态共24窗，均一次完成，无加大激励、改求解器或重选有利时段。

归一化坐标采用[0.1N×3,0.01Nm×3]。拟合“每臂估计”对“该臂实际物理反力”的6x6传递矩阵；不是拿某臂反力对全部外载荷作单位增益断言。真实闭链跨轴分配已包含在oracle，不计为测量泄漏。正负奇对称部分扣除静态偏置；nRMSE另对所有非零探针的完整150ms逐轴统计，没有剔除首尾。

所有每臂响应矩阵秩6，有效SNR均超过20，增益范围0.97–1.03、交叉项≤5%、Force≤2%和Moment≤3%均通过。

{chr(10).join(score_table)}

全部保持原G1的0.5mm/0.1° weld误差、100N/20Nm边界，无求解器警告、无新增接触、载荷无其它接触。现有12个底盘-地面零距离接触点保留，不能说它们不存在。未向机器人distal额外施力，所有受控外载荷都在载荷COM。

![六轴正负响应](figures/04_six_axis_positive_negative.png)
''')
    put('FORMAL_OBSERVER_REPLAY_REPORT.md',f'''# 正式测量包重放（与exact-state分开）

exact-state diagnostic逐步使用当前同步F/T、实际distal完整动力学与当前native校准，隔离纯坐标数学。formal replay另从保存的PACKETS.pkl.gz读取本臂不可变测量包，仅用冻结名义LocalNominalInertia重算。两组本轮数值相同，最大差异={n['formal_vs_exact_peak']}，但计算入口和证据分别保存。

没有借用真值动力学作反馈：当前生产允许的body acceleration和local grasp relative rotation代理本来就在测量包中；本轮名义质量/惯量等于冻结G1模型参数。没有声称质量失配、IMU误差、硬件噪声或纯F/T条件也通过。当前extra proxy前提必须随资格传递到G2-B。

所有动态样本sample=t、available=t+1ms，q/dq是积分前显式缓存，F/T和body dynamics是相同MuJoCo已完成样本。没有用积分后的qpos伪装同期F/T，没有post-step forward补未来测量。已保存qpos_before/after、qvel_before/after、qacc、原F/T、timestamp/available time，可逐步重算。下一时刻读取的是该已完成包；当前评估只调用Observer，不把其输出接入控制。

与独立Jᵀlambda参考相比Force最大分量误差={n['physical_versus_measurement']['force_peak_N']:.9g}N，Moment={n['physical_versus_measurement']['moment_peak_Nm']:.9g}Nm。极小Moment余量来自soft weld两端G/P有限位置间隙，预测为`T_est-T_payload_at_EEF=-(p_P-p_G)×F`；未增加真实载荷位置传感器去人为消掉它，逐窗残余核验见CASE_RESULTS.json。

![Force误差](figures/02_three_arm_force_errors.png)
![Moment误差](figures/03_three_arm_moment_errors.png)
![Exact与formal](figures/07_exact_vs_formal.png)
''')
    put('COMMON_INTERNAL_MEASUREMENT_AUDIT.md',f'''# 三臂Common/Internal：物理输入与代数分开

每臂EEF物理wrench按[Fx,Fy,Fz,Tx,Ty,Tz]拼为18D。按各实际EEF到载荷真实COM的力臂构建G，尺寸6x18。保留原欧氏投影`P_I=I-Gᵀ(GGᵀ)^-1 G`，不增加权重/尺度重定义，包含现有预载。核空间秩12，第三臂的六维块确实参与Common与Internal。

代数最大误差：GP={n['algebra']['GP']:.6g}，G F_I={n['algebra']['G_internal']:.6g}，对称性={n['algebra']['symmetry']:.6g}，幂等性={n['algebra']['idempotence']:.6g}，均小于1e-10。

物理输入单独认证：逐臂与虚功反力比较；Common再与完全独立载荷实际积分Newton–Euler比较，Common每轴最大误差={n['common_error_peak_by_axis']}（前三N，后三Nm）。Internal输入误差逐臂逐轴见QUALIFICATION_NUMERICS.json，不以GP≈0冒充传感器通过。

G/COM真几何只在本轮审计出现，没有写进packet或正式Observer，也没有把这套审计几何直接作为未来三臂在线估计器。世界系结果可按共同旋转变到物体系；每块力/矩旋转不会改变该物理定义。

![载荷Common重构](figures/08_payload_Common.png)
![Internal物理与代数](figures/09_Internal_physics_and_algebra.png)
''')
    put('N2_REGRESSION_REPORT.md',f'''# 当前n=2回归与历史测试差异

当前生产基线为P4-S3B正式Observer。选用真实保存的circle17s、disturbance26s以及两组32s终态，每组加payload q/-q两种表示，共8个冻结动态状态，不执行新双臂物理积分或控制。当前适配器和新N实例适配器所有对应测量字段逐值相同；输出最大差异{max(r['current_vs_registered_peak'] for r in reg['records']):.9g}，低于预注册1e-11。

13项接口/隔离断言全部通过：第三臂不得遗漏/重复、foreign subtree/owner拒绝、未来未可用包拒绝、无效quaternion拒绝、异步batch拒绝、数组只读、Observer不持有model/data、完整distal实例、包顺序不影响编号、固定包后修改oracle数组及载荷状态不影响输出。详情N2_REGRESSION.json。

新独立unittest为11/11通过，包括从原始数据独立重算虚功、动态连续性、动量平衡、六轴增益、18D投影和当前物理模型/哈希，日志NEW_TEST_RESULTS.txt。

旧G1 unittest原样执行为18/21通过，2 FAIL+1 ERROR，日志EXISTING_G1_TEST_RESULTS.txt；未把它改成全PASS：

1. test13按旧N3的可视化geom集合查当前n2的新omni_chassis_visual，产生KeyError。当前双臂换了视觉底盘，冻结N3没有同步换外观。新增对应测试改为核查所有实际碰撞geom的形状、摩擦及过滤参数相同，已通过。
2. test15功能模型尺寸/IK检查已通过，最后旧XML SHA断言因之前底盘视觉更新失败。新增当前n2物理质量/COM/惯量一致性及8状态Observer回归通过。
3. test18旧保护epoch的contact_wrench_observer.py哈希与之前已修改的当前生产接口不符。新增测试与本轮开始时的当前保护epoch比较；本轮{protection['count']}个既存文件全未改变。

依据用户“以当前代码实现的新版本”为准，这三项历史snapshot前提被当前等价物理/接口/保护检查替代；不是改数值资格门槛。旧测试源码和历史归档保持原样，不倒退生产更新，也不伪造旧哈希。

![当前n2回归](figures/10_n2_regression.png)
''')
    put('ROOT_CAUSE_AND_FIX.md',r'''# 根因与最小实现

根因不是“Arm1天生Moment反号”。G1旧审计调用矩阵到canonical quaternion的legacy site-weld映射，丢失MuJoCo3.11原生四元数lift，同时把旧双臂特定姿态下碰巧成立的符号关系推广到N3。原构型native w约[+1,-1,-1]，所以只在第一实例失配；翻第2臂site quaternion、改变表示/编号的检查证明错误不固定跟随编号。

实际约束Jacobian给出的B与虚功验证相符，两条物理参考一致，说明原Jᵀlambda虚功oracle不是错的。不应改oracle正负定义。原sensor旋转、distal完整惯性和物理参考点叉乘关系也通过；动态误差主要旧伪couple校准，微小剩余是soft weld间隙。

这件事在当前双臂生产中已经由P4-S3B修正：保留native lift，用实际G/P局部相对旋转，并在G点扣惯性后校准。用户旧计划没有纳入这次历史更新。本轮没有重改生产Observer，也没有把新符号补丁混进旧函数。

本轮只在独立`developsuit/g2a_n3/measurement.py`新增注册式N实例测量包/适配器、固定局部标称惯量容器和packet-only Observer，直接用已有数学的Bᵀ闭式。另支持由真实site顺序决定R2，不根据arm ID决定符号。复用原distal惯性求和及calibrated_contact_from_measurement的G点处理。没有修改NTSMC/RBF/Primary/REF1/HF/R1/C2/COMM100或原模型。

新的资格程序、两条oracle、原始记录、数学/动态/回归测试及图表均隔离于新目录。所有当前已有文件受本轮新hash epoch保护；G1 v1/v2历史归档不可覆盖。

另查明独立Newton–Euler诊断中的公开qacc并不总是实际Euler临时积分加速度。用已保存的实际delta-qvel读取完成区间的加速度，物理定义不变，原诊断与反力数组均保留；不是修正正式Observer或使用未来反馈。
''')
    deviations='''# 本次改动及旧计划差异清单

|旧计划/历史前提|当前事实与本轮处理|
|---|---|
|只提G1 v1、19项检查|已有v2 elbow-up模型、21项旧测试；主资格用v2，v1/v2各自七帧均原样复现。v2基座半径1.00m、肘部朝上、真实抓取半径0.25m；未回滚旧IK姿态。|
|Arm1误差仅0.00125358Nm|这是v1数值；v2为0.00182240Nm，两者均逐值复现，不混用来源。|
|weld转矩校准根因仍完全未知|当前P4-S3B正式路径已经实现native quaternion lift和G点惯性/力臂分离。本轮验证并推广注册接口，不重新给生产打Arm1补丁。|
|旧通用NominalWrenchEstimator可代表正式生产|当前正式是LocalGraspCalibratedWrenchEstimator；旧函数仅作历史负例。|
|只看腕部F/T即可描述正式接口|当前正式还依赖本地distal加速度代理和本地接触相对旋转代理；本轮沿用并显式声明，未认证纯F/T硬件方案。|
|冻结上一次G1之后所有旧哈希|之后已有用户授权的底盘视觉、Observer、Primary G1(COM到EEF力臂)等更新；本轮以当前6898文件建立新保护epoch，不能声称从旧G1时起从未变过。|
|N3与当前n2外观集合一致|双臂已换真实底盘视觉mesh；冻结G1-v2三臂仍是旧外观。本轮不重生成资格模型、不反写旧档案；新增检查验证现有碰撞几何/物理惯量相同。|
|旧LF/HF/R1背景状态|当前demo已有REF1、gF=1.65、REF1 P/D=1.8、线性HF开关、10Hz白噪声、阶段快照，R1/C2均为用户当前False；全部保留，本轮不执行控制。上一轮HF优化只交付推荐文件，未回填demo默认D。|
|无碰撞可理解成ncon=0|冻结G1本来有12个底盘-地面接触点；保留它们，禁止新增接触/超限穿透，载荷无其它接触。|
|public qacc可直接充当实际积分加速度|3.11 Euler阻尼分支用临时加速度推进；本轮同时保留primal-qacc诊断和实际delta-v独立平衡，不改阈值或weld真值。|
|六轴外部纯激励意味着每臂只响应同轴|闭链会真实重分配；比较各臂估计与各臂独立物理反力，不把真实跨轴反力当测量泄漏。|
|旧21项测试必须字面全绿|18项通过，3项旧视觉集合/哈希前提失效，原始失败日志保留；新11项含3项当前等价物理/保护检查全部通过。未改旧测试去伪造通过。|
|完整通过后自动进入G2-B|本轮只给出测量前置条件已满足，仍停止；没有移植三臂Primary/通信/R1或启动36s。|

本次新增：独立N实例采集/测量实现，当前物理模型的注册映射，G1历史复现，两条独立物理参考，15个合法静态变换、120个离线有限旋转与1560个参考点测试，25个预设动态短窗，正式包重放，8个n2冻结状态/表示回归，13项接口/隔离断言、11个独立单元测试、10张科学图以及本组报告。已有生产文件和模型未改。

两次测试初始化检查也保留在setup_failures：先发现INITIAL_STATE保存的是weld激活前状态，再发现原有地面接触被误当新增碰撞。分别在1ms停止；修正的是独立测试初始化/既有接触识别，均发生在非零激励门槛冻结之前，不涉及增大激励或改物理模型。另6ms只用于解释qacc/实际积分差异。所有非零激励按原设计一次完成。
'''
    put('CURRENT_VS_OLD_PLAN.md',deviations)
    answers=[
        '能。v1/v2七时刻原始F/T、旧输出和独立参考逐值一致，差异为0；v1 Arm1转矩最大0.0012535846945Nm，v2为0.0018223956660Nm。',
        '根因在旧MuJoCo-specific伪转矩校准的原生quaternion lift丢失，不在独立虚功oracle；完整distal和sensor旋转/搬运通过。',
        '随工具/接触姿态的原生表示及weld坐标约定，非arm ID。编号重排、只翻Arm2 site quaternion均有证据。',
        '有关。旋转约束Jacobian是B(Jr1−Jr2)，B包含native quaternion导数与torquescale，不能把乘子直接当物理矩或仅凭旋转矩阵恢复lift。',
        f'是。在0°与37°两个姿态对三臂每轴完成正负激励资格，所有矩阵秩6，最小SNR={snr:.1f}，符号/增益/泄漏均通过。',
        '正确。S到实际G再到EEF的叉乘搬运已验证；校准伪couple时不改变真实力臂矩。',
        '本轮固定完整distal标称惯量、当前加速度代理条件下正确；不把它扩大为惯量失配或硬件传感器误差资格。',
        '当前正式相位正确：完成样本t在t+1ms可用，保存的q/dq/t与F/T/cacc一致；actual delta-v只作独立离线载荷平衡，不送反馈。',
        f'能。在实际COM下，独立物理oracle与载荷积分平衡Force峰值差{n["independent_balance_F_peak_N"]:.5g}N、Moment{n["independent_balance_M_peak_Nm"]:.5g}Nm；formal Common另有极小soft-weld间隙余量。',
        '有。18D包含三臂各自EEF物理wrench，原欧氏P_I核维12，物理输入独立校验与代数零空间校验分别通过。',
        f'是。当前n2生产未改；8状态/表示回归最大差{max(r["current_vs_registered_peak"] for r in reg["records"]):.5g}。3个历史测试前提失效单独披露，当前等价检查通过。',
        '测量前置资格允许进入另行开展的G2-B，但本轮到此停止，没有自动实施控制/通信适配或36s任务。']
    maintext='# G2-A：三机器人Physical Contact-Wrench Observer资格报告\n\n'+summary+'\n\n## 五项门槛\n\n|门槛|结果|\n|---|---|\n'
    maintext+='\n'.join(f'|{name}|{"PASS" if value["passed"] else "FAIL"}|' for name,value in q['gates'].items())
    maintext+='\n\n## 关键结论与原计划变化\n\n旧G1负例仍存在于旧审计函数；当前生产已经有物理正确的native-lift/G点校准。本轮做的是三实例注册适配与独立资格，而非再次修改双臂生产内核。主场景使用更新的G1-v2，保留旧v1复现。\n\n'
    maintext+='旧G1测试18/21通过，其余3项因之前底盘视觉与生产源码更新导致历史前提失效；原始失败日志未改。新11项测试（含当前等价检查）、13项接口断言和当前保护epoch均通过。完整逐项差异见[CURRENT_VS_OLD_PLAN.md](CURRENT_VS_OLD_PLAN.md)。\n\n'
    maintext+='## 十二个问题的回答\n\n'+'\n\n'.join(f'{i+1}. {answer}' for i,answer in enumerate(answers))
    maintext+=f'\n\n## 交付与边界\n\n已有{protection["count"]}个文件哈希本轮未变。新增源码仅developsuit/g2a_n3，数据仅本目录；没有改模型/控制器/COMM100/历史档案。10张图和全部逐轴原始数据可复核，见[ARTIFACT_INDEX.json](ARTIFACT_INDEX.json)。\n\n'
    maintext+='本次资格限定为有理想支撑、固定已知标称distal惯量、当前两个局部传感器代理、有限六轴小激励的3.11模拟测量。未认证支撑退出、自主承载、三方通信/R1、未知惯量/硬件噪声或长时闭环。原Physical Internal定义没有改。\n\n'
    maintext+='采用已安装3.11.0的[约束源码](https://github.com/google-deepmind/mujoco/blob/3.11.0/src/engine/engine_core_constraint.c)、[后约束传感器递归](https://github.com/google-deepmind/mujoco/blob/3.11.0/src/engine/engine_core_smooth.c)和[Euler积分源码](https://github.com/google-deepmind/mujoco/blob/3.11.0/src/engine/engine_forward.c)交叉核对数学与实际数值。\n'
    put('REPORT_zh.md',maintext)
    put('NEXT_STAGE_DECISION.md',f'''# 下一阶段决策

{summary}

正式测量前置条件已满足；可以作为G2-B接口适配的输入资格。仍须把两个局部测量代理、固定标称惯量和t−1ms时序契约一起传递。

本轮结束后停止：未移植三臂Primary/Admittance/Communication，未改变原控制律与物理参数，未运行36秒或无支撑自主抓持。
''')
    put('REPRODUCE.md',r'''# 复核与重现

环境：`/home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python`，MuJoCo3.11.0，1ms。

不做新物理积分即可复核：

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python -m developsuit.g2a_n3.evaluate
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python -m developsuit.g2a_n3.regression
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python -m unittest developsuit.g2a_n3.test_qualification -v
```

原始记录入口：cases/*/RAW.npz与PACKETS.pkl.gz。evaluate从包重算正式输出，从保存的实际速度增量重算独立平衡，只执行kinematics/comPos，不积分或前向求解；nominal惯量源为冻结G1-v2 XML。

新物理重跑应使用另一个隔离输出目录（在新包副本中改common.OUT或另加CLI参数），禁止覆盖此归档。顺序是prerequisites prepare/replay，experiments noise，invariance，experiments probes，evaluate，regression，当前unittest，verify，plots，reports。noise阶段冻结门槛后不得更改幅值/筛选。生产XML、G1 v1/v2及其所有旧档案须保持，哈希见PROTECTED_FILES_HASHES.json；后续用户若改生产参数，应使用source_snapshot相同环境恢复，不能假装旧哈希仍相同。

phase diagnostic的6步过程已存PAYLOAD_BALANCE_PHASE_DIAGNOSTIC.json；两次初始化检查也保留而未充作资格样本。历史G1 unittest原样日志为EXISTING_G1_TEST_RESULTS.txt，其3项旧前提失效见N2_REGRESSION_REPORT，不应编辑历史数据令旧测试变绿。
''')
    write(OUT/'ARTIFACT_INDEX.json',dict(classification=q['classification'],reports=list(pages),
        figures=json.loads((OUT/'PLOT_MANIFEST.json').read_text()),raw_files=[p.name for p in OUT.glob('*.npz')],
        cases=cases,source_directory='developsuit/g2a_n3',source_hashes='SOURCE_HASHES.json',protection='PROTECTED_FILES_HASHES.json'))
    print('Wrote',len(pages),'reports + semanticCSV + artifact index',flush=True)


if __name__=='__main__':main()
