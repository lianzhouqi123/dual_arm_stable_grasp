"""Source-grounded signal/point definitions and the fifteen research answers."""
import ast
import json
import shutil
import numpy as np
from .run import ROOT,STATES,CONFIGS,sha,write


def reports(out,arrays,m,c,summaries):
    table=['|方案|Circle JI变化|Disturbance JI变化|位置RMSE C/D mm|姿态RMSE C/D deg|torque-rate C/D Nm/s（变化）|状态|',
           '|---|---:|---:|---|---|---|---|']
    for name in CONFIGS:
        keys=[s+'/'+name for s in STATES];a,b=[m[k] for k in keys]
        def pair(key,scale=1):return '/'.join(f'{m[k].get(key,float("nan"))*scale:.6g}' for k in keys)
        status='/'.join('2s完成' if summaries[k]['completed'] else f'{m[k].get("samples",0)}ms终止' for k in keys)
        table.append(f'|{name}|{c[keys[0]].get("JI_change_percent",float("nan")):+.4f}%|{c[keys[1]].get("JI_change_percent",float("nan")):+.4f}%|{pair("position_RMSE_m",1000)}|{pair("orientation_RMSE_rad",180/np.pi)}|{pair("torque_rate_RMS_Nm_s")} ({c[keys[0]].get("torque_rate_change_percent",float("nan")):+.2f}%/{c[keys[1]].get("torque_rate_change_percent",float("nan")):+.2f}%)|{status}|')
    table='\n'.join(table)
    same=json.loads((out/'SAME_STATE_COMPARISON.json').read_text())
    mapping=json.loads((out/'MAPPING_NUMERICAL_TESTS.json').read_text())
    mapping_lines=[]
    for state in STATES:
        h=m[state+'/H0']
        mapping_lines.append(f'{state}，H0的原映射线加速度误差：两臂各轴RMS={h["mapping_original_linear_axis_RMS"]} m/s²；峰值={h["mapping_original_linear_axis_peak"]} m/s²。'
            f'Common各轴RMS={h["mapping_common_axis_RMS"]}；Relative各轴RMS={h["mapping_relative_axis_RMS"]}。两个本地估计包含异步邻臂状态，因此实际两臂误差不必完全相同。')
    source_map=[]
    for file in ('controllers/rbf_v3.py','controllers/fixed_shape_numerics.py','controllers/local_fullband_admittance_fast.py',
                 'controllers/local_admittance_primitives.py','controllers/common_centered_eef_admittance_v1.py',
                 'runtime/local_fullband_runtime.py','runtime/local_fullband_plant.py','p4_s3b/observer.py'):
        path=ROOT/'developsuit'/file;tree=ast.parse(path.read_text())
        wanted={'local','common_terms','desired_eef_poses','desired_common_twist','common_kinematics','desired_common_acceleration',
            'object_inertia_command','rigid_grasp_acceleration','self_inertia_terms','damped_minimum_norm','evaluate','propose','update',
            'compose_local','compose_eef_references','execute_incremental_arm_reference','_nominal_eef_references','step','_publish','estimate_arm',
            'calibrated_contact_from_measurement','_build_task_schedule','_local_measurements'}
        for node in ast.walk(tree):
            if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in wanted:
                source_map.append(f'|`developsuit/{file}:{node.lineno}`|`{node.name}`|')
    flow='''# 实际物体—EEF—力矩信号流

```mermaid
flowchart TD
  O["物体原点O期望 T_Od,V_Od,a_Od"] --> PD["desired_eef_poses / desired_common_twist"]
  O --> DA["desired_common_acceleration: O→EEF→H_C"]
  ME["本臂1kHz测量 + 100Hz邻臂平滑消息"] --> PD
  PD --> EC["各EEF误差→H_C common_error; H_R relative_error只记录"]
  EC --> SM["NTSMC e_C,V_tilde_C,psi,s_C,u_reach"]
  DA --> EQ["a_C_eq"]
  SM --> EQ
  EQ --> OBJ["object_inertia_command: T_C=H_C B_COM; D_oC; a_o_star@COM"]
  SM --> OBJ
  OBJ --> W["W_o_desired@COM → u_C_desired → 每臂Jᵀu_C/√2"]
  OBJ --> RE["各臂3Hz reaching滤波; a_C_self"]
  EQ --> RE
  RE --> AC["a_o_self=T_C⁻¹(a_C_self−Tdot V_COM)"]
  AC --> AP["rigid_grasp_acceleration → a_EEF^P"]
  AP --> NOMSELF["J#(a_EEF^P−a_bias), Mqq qdd → 原self"]
  O --> NOM["_nominal_eef_references: T_E_nom,V_E_nom,a_E_nom"]
  OBS["本臂已完成测量Packet → 正式Physical Observer"] --> ADM["contact−static−u_C/√2 → 本地全频导纳x,v,a"]
  W --> ADM
  NOM --> REF["zero_reference → compose_local → 完整EEF合成参考"]
  ADM --> REF
  REF --> EXEC["H0/G1: execute_incremental_arm_reference"]
  AP --> EXEC
  EXEC --> QDD["最终a_E_exec → J#(a−a_bias) → qdd_star"]
  QDD --> SELF["Mqq qdd_star → tau_self"]
  QDD --> RBF["同一个实际qdd_star → VirtualJointReference/原RBF propose"]
  SELF --> SUM["bias+payload_static+tau_self+Jᵀu_C/√2+tau_RBF"]
  W --> SUM
  RBF --> SUM
  SUM --> SAFE["原80Nm/actuator拒绝 → 原protocol/ctrl/forward/finite/weld/solver"]
  SAFE --> PHY["RBF update → 一次1ms mj_step → 完成样本采集"]
```

Primary `controller.local` 在每臂 `node.observe` 之前，且两臂Primary调用均早于名义EEF参考构造和导纳参考合成。图中的T_E_nom并没有回流到Primary；Primary内部独立由同一物体期望和抓点生成名义EEF位姿/速度/加速度。重复计算参考数值并不等于重复施加加速度前馈。

Primary读取名义EEF**位姿**的世界平移误差与左SO(3)误差；读取名义EEF**速度**的Common分量；直接读取物体原点期望**加速度**，内部按刚体O→EEF映射生成a_C_desired。它不读取运行态后面生成的nominal_eef_acceleration数组，也不读取导纳修改后的EEF数组。

e_C=-common_error，V_tilde_C=H_C V_E−H_C V_E_nom，s_C=V_tilde_C+lambda1 e_C+lambda2 psi(e_C)。a_C_eq=a_C_desired−(lambda1+lambda2 Jpsi)V_tilde_C。u_reach=-kr s_C−ks clip(s_C/phi)。D_oC=T_C⁻ᵀ diag(mI,I_COM_world) T_C⁻¹；delta_a_C_reach=D_oC⁻¹u_reach。Common wrench使用未滤波reaching；self-inertia只使用原本的每臂3Hz滤波reaching。u_P在V3是完整Common wrench命令，u_D=0，不能误读成普通PD两项。

原relative_error=(e_1−e_2)/√2被记录但u_R=0，未进入NTSMC或self-inertia。RBF接收的是最后一次执行接口返回的qdd_star；它形成M/C/B/G特征、参考关节速度和s_E，并在原gate后更新权值。

名义self先在Primary中算出，执行层随后以新的tau_self**替换**旧self，未将两套self相加。最终力矩为bias+static_payload+executed_self+Jᵀu_C/√2+RBF；本轮逐tick记录其闭合误差。

运行时FixedShapePrimary是原函数的私有globals特化。G1在独立adapter作用域替换其中真正调用的rigid_grasp_acceleration，退出即恢复；只改公开模块同名符号不会改变这条实际路径。

|源码位置|函数|
|---|---|
'''+ '\n'.join(source_map)+'\n'
    (out/'OBJECT_TO_EEF_SIGNAL_FLOW.md').write_text(flow)
    definitions='''# COM与物体原点的参考点核查

**分类：COM_MAPPING_BUG_CONFIRMED。** 结论来自T_C、速度逆解、质心惯量方程与刚体前向映射的连贯语义和独立数值验证。

所有控制6D运动顺序为[vx,vy,vz,wx,wy,wz]，wrench为[Fx,Fy,Fz,Tx,Ty,Tz]；除REF1明确的名义COM body log坐标外，以下运动向量均表达在世界坐标轴中。

|变量|参考点与物理定义|运输项|
|---|---|---|
|desired_pose|物体参考原点O的世界位姿T_WO；不是COM|原点轨迹|
|desired_twist|[v_O,omega]世界经典点速度|O→EEF时加omega×Rr_i|
|desired_acceleration|[a_O,alpha]世界经典点加速度|O→EEF加alpha×Rr_i和omega×(omega×Rr_i)|
|object_pose_est|两臂T_E G_i⁻¹候选均值，物体参考原点O|不是COM pose|
|payload_COM_est|p_O_est+R_est c^o|明确非零COM偏移|
|common_twist / V_C|H_C=[I I]/√2作用于两EEF点世界twist|是规范化Common坐标，不是单点速度|
|a_C_desired|H_C作用于由期望O运动生成的两EEF经典加速度|含两EEF各自向心与角加速度运输|
|a_C_star|a_C_eq+D_oC⁻¹u_reach，Common坐标加速度|随后扣Tdot V_COM|
|V_o|solve(T_C,V_C)；语义为[v_COM,omega]|T_C=H_C B_COM|
|a_o_star|solve(T_C,a_C_star−Tdot V_o)，COM经典加速度|线性mass块mI，转动块I_COM_world；Newton-Euler在COM成立|
|a_o_self|同上，用a_C_eq+3Hz reaching代替a_C_star|仍是COM，滤波没有改变参考点|
|a_eef_self|Primary期望EEF经典加速度|原版错误使用Rr_i；G1使用p_O+Rr_i−p_COM|
|a_bias|Pinocchio LOCAL_WORLD_ALIGNED的EEF classical acceleration，generalized acceleration为0|含现有基座速度、关节速度产生的运动学偏置；不含未知基座真实加速度|
|nominal_eef_acceleration|期望O运动映射到名义EEF点|同desired_common_acceleration，原版此处一致|
|qdd_star|Jq.T solve(Jq Jq.T+0.03²I,a_exec−a_bias)|是关节坐标加速度；阻尼逆使重构残差不严格为0|

估计器还有一个名为object_twist_est的简单EEF速度均值；Primary在这里并不拿它作COM速度，而是从T_C逆解V_o。不能据这个未使用字段给a_o_star重新解释为O加速度。

common_kinematics的r_i= p_O+Rr_i^o−p_COM，因而T_C=H_C B_COM。object_inertia_command用V_o=T_C⁻¹V_C及Tdot(omega)；a_o_star=T_C⁻¹(a_C_star−Tdot V_o)，并以m*a_o_star.linear计算COM惯性力。没有任何中间步骤将它搬运回O。滤波后的a_o_self同理。

原rigid_grasp_acceleration却用Rr_i^o，将COM加速度当作O加速度。因此原−正确的线加速度误差为

`epsilon_i = alpha × (R c^o) + omega × (omega × (R c^o))`。

若两臂估计相同，此误差是Common项，Relative项为0；本地异步估计会产生小的Relative差。G1只把该最终半径改为p_O+Rr_i^o−p_COM；不改T_C、不改Newton-Euler、不改期望O轨迹、不改desired_common_acceleration及_nominal_eef_references。后两者直接从O映射到EEF，本来就应使用Rr_i^o。

独立验证采用非单位姿态、非零COM、两不同抓点，零角运动/纯角速度/纯角加速度/两者同时四组状态。位置曲线独立构造成p_O(t)+Exp(omega*t+alpha*t²/2)R0 r_i；中心速度及二阶差分步长为1e-3、3e-4、1e-4秒，报告所有每轴误差。3e-4秒同时避开大步截断与小步二阶相消，解析与修正版误差在浮点精度内；原版若输入O加速度也正确，但本调用链输入的是COM。

完整每轴结果见MAPPING_NUMERICAL_TESTS.json。当前任务真实闭环状态量化：

'''+ '\n\n'.join(mapping_lines)+'''

G1的几何修复不等于整个逆动力学模型完美：阻尼J逆、基座加速度未建模、本地异步估计、刚性闭链耦合及Primary全wrench和滤波self的不同频带均保持原样。不得把这些既有近似归为此次已确认的COM半径错误。

另一个独立的既有任务约定：原schedule在lift的期望位置使用quintic，但该阶段速度/加速度前馈为零。两个O→EEF函数对给定输入jet仍采用相同且正确的点运输；这不等于整条原轨迹的所有前馈严格为期望位姿的时间导数。按照保留物体轨迹/Primary的要求，本轮没有修改该规划前馈，亦未把它混入G1；从零运行的TASK_REFERENCE_TIME_CONSISTENCY.json单独量化。
'''
    (out/'COM_ORIGIN_MAPPING_VERIFICATION.md').write_text(definitions)
    eq='''# 参考前置与后置执行的等价性边界

**REFERENCE_REFACTOR_ALGEBRAICALLY_EQUIVALENT**适用于保持原Primary名义输出、原姿态增量定义的anchored重写。它不代表NTSMC等于普通EEF二阶PD，也不代表任意SO(3)绝对误差可以直接相减。

令a_P为当前Primary输出。定义名义执行偏差b=a_P−[a_nom+Kd(V_nom−V_actual)+Kp e_nom]。在平移坐标中，以同一个b执行完整参考，与后置delta_a+Kd delta_v+Kp delta_p严格等价。这样把引用提前仅是代数重排，Primary反馈关系未变。

旋转方面H0使用Log(R_ref R_nomᵀ)。若以这个锚定增量来定义参考重写，目标加速度、J#、self、同一历史下的RBF和总力矩也数值等价；本轮不为这个重写做物理rollout。

若改为普通绝对SO(3)误差Log(R_ref R_actualᵀ)−Log(R_nom R_actualᵀ)，一般不等于Log(R_ref R_nomᵀ)，有BCH交叉项。这已经是轻微控制律变化；不能声称严格等价。SAME_STATE_COMPARISON.json同时保存两种版本的a_EEF、qdd、self、RBF及total差分。未把这种小的旋转误差定义变化包装成新算法。

Primary本身使用Common NTSMC和载荷惯量变换，不能直接把它替换成a_ref+Kd误差+Kp误差并仍称原Primary。简单把导纳两臂误差送入H_C，只会保留其Common部分；理想反对称平移偏移的H_C增量严格为0。反对称小旋转的一阶项也被消除，有限SO(3)留下高阶项；若两臂当前姿态误差不同，则不能断言旋转严格为0。

每状态最多四次本轮所需controller-only同状态提案：复用完整历史，在原protocol前中止，mj_forward/mj_step均被禁止。随后使用同一初始RBF状态纯函数提案比较锚定与绝对SO(3)版本；不学习、不推进物理、不改匹配初态。REF1同状态确实不等价，Primary的P、e_C和3Hz reaching仍相同，差异来自有限Relative执行。

'''
    projection=json.loads((out/'REFERENCE_COMMON_RELATIVE_DIAGNOSTICS.json').read_text())
    for state,r in same.items():
        error=max(np.max(abs(np.asarray(e['anchored_total_delta']))) for e in r['equivalence'])
        bch=max(np.max(abs(np.asarray(e['literal_absolute_SO3_PD_total_delta']))) for e in r['equivalence'])
        eq+=f'{state}：锚定重写总力矩峰差{error:.6g} Nm；普通绝对SO(3)PD重写峰差{bch:.6g} Nm。REF1相对H0总力矩峰差{r["comparisons"]["REF1"]["requested"]["peak"]:.6g} Nm。\n\n'
        cases=projection[state]['initial_state_projection']
        eq+=f'直接误差投影：实际导纳参考的Common误差增量={cases["actual_admittance_reference"]["Common_error_increment"]}；理想反对称平移={cases["ideal_antisymmetric_translation"]["Common_error_increment"]}；理想反对称旋转={cases["ideal_antisymmetric_rotation"]["Common_error_increment"]}。后者还包含两臂不同当前姿态误差的效应，不应一概归为二阶项。\n\n'
    (out/'REFERENCE_EXECUTION_EQUIVALENCE.md').write_text(eq)
    interface='''# REF1统一参考与Common/Relative执行责任

REF1_UNIFIED_EEF_COMMON_RELATIVE_EXECUTION是**新的有限Relative反馈候选**，不是修复调用顺序。原物体O期望、Common误差、NTSMC、reaching、3Hz滤波、载荷wrench、RBF学习律与M/D/K全部保留。

1. 从物体O轨迹得到完整名义EEF参考；每臂原本地导纳x/v/a通过原compose_local形成一致的世界平移与左SO(3)完整参考。世界平移是固定世界方向的加法；旋转为Exp(theta_world)R_nom，是SE(3)中明确的点平移/左旋转组合，绝对四元数从不直接相加。
2. 将每臂完整参考的相对变换取SE(3) log：rho_E=J(theta)⁻¹x_p。通过名义EEF到同一**名义载荷COM**的Adjoint和一、二阶导数运输，得到z_ref_i及其导数。此处使用R_d、omega_d、alpha_d；包含旋转坐标系运输、Coriolis、角加速度及向心项。它仅定义控制参考，不读取真实payload世界状态。
3. 用当前本臂EEF测量减去名义EEF参考，反解theta_dot=J(theta)⁻¹[omega_actual−Exp(theta)omega_nom]，再用同一运动Adjoint得到z_act_i及一阶导数。若两抓点符合相同刚体运动，则两个z_act完全相同，即便存在Common跟踪误差，Relative零点仍为0。这避免把(R_d−R_actual)(r1−r2)这种Common转动误差误当作闭链Relative形变。
4. 每100Hz同步时交换每臂z_ref/zd_ref/zdd_ref与z_act/zd_act，形成z_R=(z_1−z_2)/√2。区间内参考用二阶Taylor因果外推，实际Relative状态用一阶Taylor外推；所有量由当前/过去packet产生，年龄0–9ms。1kHz执行只更新当前名义运动学、共享预测和本臂J/M/偏置，不读取新的邻臂状态。参考反馈的创新信息速率为100Hz；不是新增1kHz跨臂反馈。
5. Relative误差e_R=z_R_ref−z_R_act，速度误差为二者导数之差；b_R=zdd_R_ref+2omega_e edot_R+omega_e²e_R，omega_e=2pi*2.5。用±1/√2分配到两臂，再以完整逆运动jet及compose_local生成局部参考加速度。相同位置/速度参考配合有限加速度反馈，不设置几何约束、不试图解除weld。
6. 取该加速度相对名义EEF加速度的差，并在**原Primary定义**H_C=[I I]/√2的零空间中投影：correction_i=raw_i−mean(raw)。因此每tick H_C correction=0，Primary承担全部Common加速度职责；逆J及闭链动力学之后的真实Common wrench仍可改变，不能由目标零空间推断物理解耦。
7. 最终a_exec=a_P+correction；只执行一次原阻尼J逆、Mqq和实际RBF提案。旧delta_a+Kd delta_v+Kp delta_pose端口不再执行。导纳完整参考的前馈只以相对名义的差加入一次，Primary的物体/Common前馈也只保留一次。

参考合成用解析SO(3) Jacobian及运动Adjoint jets；每个10ms区间内位姿、速度、加速度一致。100Hz新packet到达时会重新锚定Taylor预测，**不保证epoch间C2连续**；这是冻结的离散实现选择，跳变量与torque-rate代价被记录，未使用结果后平滑或参数救援。与上一轮D1的C2预测器是不同候选。

新Relative反馈是有限2.5Hz加速度执行，经原M/J/RBF进入关节力矩。刚性weld下实际Relative误差很小，不能强制实现参考虚拟位移；反馈可能通过闭链反力而非几何形变起作用。真实Internal和执行成本决定是否有益。

H0并不存在一套完整的Common EEF PD与Primary重复施加：其增量只响应导纳相对名义的差。H0缺少真实Relative几何误差反馈，但已有有限导纳参考执行，不能称Relative控制完全缺失。REF1的非等价性包括Common导纳分量剔除、真正Relative误差反馈、共同参考点一致化和明确100Hz预测；结果不能只归因于“前移一行代码”，也不能将这些REF1内部选择的贡献单独识别。

新增状态统一由分支首个当前100Hzpacket初始化，不使用匹配时刻以后的数据、不预跑。2s分支保留全部旧RBF/reaching/Observer/通信历史；36s若运行则从原生0秒重新模拟预抓取、8.5秒创建零初值控制器，不移植18/28秒历史。
'''
    (out/'REFERENCE_INTERFACE_ANALYSIS.md').write_text(interface)
    answers=[
        '1. 物体O期望位姿乘各抓点G_i得到EEF位姿；v_E=v_O+omega×Rr_i，a_E=a_O+alpha×Rr_i+omega×(omega×Rr_i)。Primary内部再作H_C形成期望Common速度/加速度。完整函数/先后顺序见信号流。',
        '2. Primary使用名义EEF位姿和速度生成Common NTSMC误差；加速度来自物体O期望的内部刚体映射。运行态后面生成的导纳合成EEF参考没有进入NTSMC。',
        '3. a_o_star以及filtered a_o_self均为COM经典加速度，证据是T_C=H_C B_COM、扣Tdot项、逆解与COM Newton-Euler质量/惯量块的完整链条。',
        '4. 原版不一致：common_kinematics使用COM半径，rigid_grasp_acceleration使用O半径。G1仅修正最终COM→EEF半径。',
        '5. desired_common_acceleration与_nominal_eef_references一致，均从O期望映射到EEF，含角加速度及向心项；不能在这两处重复减COM。',
        '6. COM_MAPPING_BUG_CONFIRMED。原−正确误差为alpha×Rc+omega×(omega×Rc)，详细独立解析/步长收敛及实际任务每轴RMS/峰值见COM_ORIGIN_MAPPING_VERIFICATION和JSON。',
        '7. 没有。导纳位姿、速度、加速度只进入后置增量惯量执行与实际RBF qdd_star，不进入Primary误差。此事实本身尚不能证明接入位置错误。',
        '8. 保留原anchored姿态增量和Primary名义输出的完整参考重排数值等价；普通绝对SO(3)误差重写有BCH差，不能称严格相同。Primary本身不是该EEF PD，因此“直接以完整EEF PD替代Primary”也是算法改变。',
        '9. 理想反对称平移进入H_C后为0；两臂名义姿态误差一致时反对称小旋转一阶为0，有限SO(3)及不同当前姿态误差会留下非零项。实际数值投影见等价性报告。把Relative参考提前送给只用Common的NTSMC，不能自动得到Relative执行。',
        '10. H0的导纳增量相对名义相减，未重复加入物体前馈；无独立真实Relative误差反馈，但已由局部导纳增量承担柔顺执行。REF1给Primary保留全部Common责任，以有限Relative反馈替代旧端口，无第二套Common位置恢复。',
        f'11. G1在Circle/Disturbance的Observer完整JI变化为{c["circle_18s/G1"]["JI_change_percent"]:+.4f}%/{c["disturbance_28s/G1"]["JI_change_percent"]:+.4f}%。几何正确性修复成立，物理收益很小且Circle略恶化，不能将此错误称为主要Internal根因。',
        f'12. REF1的Circle/Disturbance JI变化{c["circle_18s/REF1"]["JI_change_percent"]:+.4f}%/{c["disturbance_28s/REF1"]["JI_change_percent"]:+.4f}%；G1+REF1为{c["circle_18s/G1+REF1"]["JI_change_percent"]:+.4f}%/{c["disturbance_28s/G1+REF1"]["JI_change_percent"]:+.4f}%。真实效果支持这个明确的Relative接口候选，但不能证明所有统一参考结构更好。',
        '13. 2s所有方案保持3mm/2deg；具体六轴和位置/姿态RMSE、峰值及Common wrench误差均保存。REF1/组合在Circle位置稍增、姿态略降；Disturbance位置改善而姿态略增，保留这些权衡。',
        '14. 同状态Primary P/reaching不变，self、qdd和RBF随执行接口改变；RBF消费同一个实际qdd。Circle REF1降低torque-rate约20.9%，Disturbance增加约30.7%；不能只报Internal收益。组件RMS/实际力矩差与Jacobian重构残差见执行JSON。',
        '15. 已确认一个真实映射错误，但其短窗Internal影响很小。单纯参考重排不能解决主要问题；REF1改变Common/Relative反馈分工后有场景相关收益，证据更接近刚性闭链Common/Internal执行耦合及接口责任分配，而非导纳“没有进入NTSMC”这一调用顺序事实本身。'
    ]
    text='# P8-A6：物体—EEF参考映射与统一参考闭环实验\n\n'+table+'''

[实际信号流](OBJECT_TO_EEF_SIGNAL_FLOW.md) · [COM/O映射验证](COM_ORIGIN_MAPPING_VERIFICATION.md) · [参考等价性](REFERENCE_EXECUTION_EQUIVALENCE.md) · [REF1定义](REFERENCE_INTERFACE_ANALYSIS.md) · [统一结果CSV](MATCHED_RESULTS.csv) · [复现](REPRODUCE.md)

JI变化以正式Physical Contact-Wrench Observer的完整12D PI投影和冻结W计算，负值代表下降。MuJoCo weld仅用于离线交叉检查；与前几轮默认weld主指标的来源区别已明确，H0机械/控制轨迹与P8-A5的完整2000点逐位一致。不同来源的历史JI不混用百分比。

**COM_MAPPING_BUG_CONFIRMED；原参考重排等价；REF1为明确非等价的有限Relative反馈候选。** G1修复COM参考点，但没有显著Internal收益。REF1在两窗降低Internal，Circle同时降低执行成本，Disturbance仍有torque-rate增加。组合交互用combination−G1−REF1+H0保存于INTERACTION.json，未把组合收益全部归给G1。

本轮8条分支均从P8-A5 H0完整18/28秒原生MjData及全部控制器、reaching、RBF、Observer与通信历史开始；无q/dq简化重建。新增REF1状态由首个当前100Hzpacket初始化。原80Nm/actuator/RBF abort/finite/weld/solver保护保留，无0.5Nm研究门槛；3mm/2deg仅评价，不作终止条件。未调M/D/K、reaching或RBF参数，未调参救援，正式B0与历史归档未覆盖。

接触wrench沿用完成样本相位：原测量Packet在当前控制时刻使用，sample_time约落后1ms；没有为补最后接触点额外推进。所有短窗采用完全相同相位。PI使用冻结完整12D定义及评价时实际抓点/载荷轴系；这些真实几何只用于离线评价，没有回流到REF1/Observer控制。

![累计Internal](figures/cumulative_JI.png)

'''+ '\n\n'.join(answers)+'\n'
    text+='''

选择唯一G1+REF1进行从0秒连续36秒验证，理由是两窗Internal同向改善、Common精度保持，且Circle成本下降；Disturbance的30.98% rate增加在绝对量上约4.758→6.232Nm/s，仍需长时验证。保留G1是物理一致性选择，不是宣称它带来Internal收益。该选择不等于批准正式替换生产基线。
'''
    text+='\n完整JI降低主要来自Internal Moment，Force并未全部下降：\n\n'
    directions=['|状态/方案|Fx代价|Fy代价|Fz代价|Tx代价|Ty代价|Tz代价|','|---|---:|---:|---:|---:|---:|---:|']
    for state in STATES:
        h=m[state+'/H0'];a=m[state+'/G1+REF1']
        text+=f'- {state}：组合Force RMS变化{100*(a["internal_force_RMS_N"]/h["internal_force_RMS_N"]-1):+.4f}%，Moment RMS变化{100*(a["internal_moment_RMS_Nm"]/h["internal_moment_RMS_Nm"]-1):+.4f}%。\n'
        for name,v in (('H0',h),('G1+REF1',a)):
            directions.append('|'+state+'/'+name+'|'+'|'.join(f'{x:.6g}' for x in v['JI_six_direction'])+'|')
    text+='\n'+ '\n'.join(directions)+'\n'
    text+='\n实际Relative姿态变化采用R_E0ᵀR_E1，Common刚体转动不改变该量；没有沿用旧诊断中会受Common转动影响的世界左相对旋转乘积。每轴绝对运动学数值误差另见MAPPING_ABSOLUTE_AXIS_ERRORS.csv。\n'
    full=out/'full36/SUMMARY.json'
    if full.exists():
        s=json.loads(full.read_text());text+=f'\n36秒唯一候选结果：completed={s["completed"]}，实际总步数{s["physical_steps"]}，终止时刻{s["terminal_time_s"]}秒；failure={s["failure"]}。详细全程/阶段评价见[FULL36_REPORT_zh.md](FULL36_REPORT_zh.md)。\n'
    else:text+='\n36秒尚在执行或未执行，不能将短窗结果写成全任务已通过。\n'
    (out/'REPORT_zh.md').write_text(text)
    (out/'REPRODUCE.md').write_text('''# 复现

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python -m developsuit.p8_a6.tests
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python -m developsuit.p8_a6.run --out /tmp/p8_a6_reproduction
```

输出目录必须不存在；8条各最多2000步，失败不重跑。controller-only同状态对比禁止mj_forward及mj_step。新代码独立启用，无生产文件修改。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python -m developsuit.p8_a6.run --analyze-only
```

只离线重算已有RAW，不推进MuJoCo。物理执行源码在source_snapshot，后续离线分析在analysis_source_snapshot。所有RAW、完整INITIAL/TERMINAL、Observer测量/12D FI、Primary/导纳/self/RBF、请求/实际力矩与通信都保留在branches。

若选择唯一36秒候选，入口为developsuit.p8_a6.full36（默认本轮输出）；full36目录必须不存在，避免重试覆盖。它重新执行0–8.5秒预抓取并沿同一原生MjData继续到36秒，只读取预先冻结H0静态参数，绝不移植18/28秒状态。后续full_evaluate模块仅作离线评价。

短窗物理8分支已完成后，首次离线分析曾因report模块尚未写完而停止；继续完成分析模块后从RAW重算，没有因此重复任何物理分支。
''')
    hashes={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'developsuit/p8_a6').glob('*.py')}
    for path in hashes:
        dest=out/'analysis_source_snapshot'/path;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/path,dest)
    write(out/'ANALYSIS_SOURCE_HASHES.json',hashes)
