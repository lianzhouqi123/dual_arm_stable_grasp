"""Final reports: qualified interfaces, actual N2 rejection and blocked stages."""
import shutil
from .common import *

def md(name,text):(OUT/name).write_text(text.strip()+'\n')
def protect():
    p=read('PROTECTED_FILES_HASHES.json');p['after']={name:sha(ROOT/name) if (ROOT/name).exists() else None for name in p['before']}
    p['differences']=[name for name,value in p['before'].items() if p['after'][name]!=value];p['unchanged']=not p['differences'];write(OUT/'PROTECTED_FILES_HASHES.json',p)
    pdf=read('PAPER_PROTECTION.json');pdf['after_sha256']=sha(pdf['path']);pdf['unchanged']=pdf['before_sha256']==pdf['after_sha256'];write(OUT/'PAPER_PROTECTION.json',pdf)
    assert p['unchanged'] and pdf['unchanged'];gate(12,True,'PROTECTED_FILES_HASHES.json + PAPER_PROTECTION.json');return p

def generate():
    from .rejection import run as audit
    rejection=audit();protected=protect();m=read('N2_S3_STATIC_CORRECTED/METRICS.json');reg=read('N2_REGRESSION_RESULTS.json');same=read('S0_S3_SAME_STATE_RESULTS.json');math=read('MATH_RESULTS.json')
    g=read('GATE_RESULTS.json');g.update(classification='G2B7-N2-PHYSICAL-FAIL',new_physical_steps=15,
        physical_steps_by_attempt=dict(N2_S3_STATIC=1,N2_S3_STATIC_CORRECTED=14),
        first_controller_qualification_failure=rejection['failure'],mathematical_interface_qualification=True,n2_physical_qualified=False,
        n3_physical_qualified=False,from_zero36s_executed=False,secondary_effect_assessed=False,no_control_parameter_rescue=True,
        no_new_physics_after_true_reference_rejection=True,failed_channel='HF continuous output; REF1 passes this tick',
        old_performance_baselines_unchanged=True)
    for i in (7,8,9,10,11):g['gates'][f'G{i}']['evidence']='NOT_RUN: blocked by N2 continuous-reference qualification failure at8.514s'
    write(OUT/'GATE_RESULTS.json',g)
    initial=read('FROZEN_BEFORE_PHYSICS.json');corrected=read('CORRECTED_HARNESS_BEFORE_PHYSICS.json')
    critical={name:sha(ROOT/name)==value for name,value in initial['source'].items() if Path(name).name in ('ports.py','geometry.py','relative.py','runtime.py','common.py')}
    freeze=dict(original_algorithm_sources=critical,algorithm_unchanged_since_first_physical_step=all(critical.values()),
        config_unchanged=sha(OUT/'FROZEN_CONFIG.json')==initial['config'],preregistration_unchanged=sha(OUT/'PREREGISTERED_GATES.json')==initial['gates'],
        initial_harness_source_changed_with_disclosed_scope_correction=True,
        corrected_physical_harness_unchanged=sha(ROOT/'developsuit/g2b7_n_arm/physical.py')==corrected['source']['developsuit/g2b7_n_arm/physical.py'])
    write(OUT/'FROZEN_METHOD_AUDIT.json',freeze)
    assert all(critical.values()) and freeze['config_unchanged'] and freeze['preregistration_unchanged'] and freeze['corrected_physical_harness_unchanged']
    stages=dict(N2_S3_STATIC='HARNESS_SCOPE_ERROR_1_STEP_PRESERVED',N2_S3_STATIC_CORRECTED='FAIL_14_OF_500',N2_S3_SHORT='NOT_RUN',N2_S3_FULL36='NOT_RUN',N2_S0_NEW_PHYSICAL_AB='NOT_RUN_ARCHIVE_ONLY',
        B1_OFFLINE_QUALIFICATION='NOT_RUN',N3_B0_STATIC='NOT_RUN',N3_B1_STATIC='NOT_RUN',N3_B0_SHORT='NOT_RUN',N3_B1_SHORT='NOT_RUN',N3_TRANSITION17='NOT_RUN',N3_T1_FULL='NOT_RUN',N3_T0_PRIMARY='NOT_RUN')
    write(OUT/'STAGE_STATUS.json',stages)
    write(OUT/'REF1_BOUND_CANDIDATE_STATUS.json',dict(local_HF_scale=hf_parameters().displacement,
        B0_position=output_bounds('B0').displacement,B1_position=output_bounds('B1').displacement,
        velocity_both=output_bounds().velocity,semantics_separated=True,B1_qualified=False,B1_physical_test='NOT_RUN',
        reason='N2 qualification failed before StageE; rejected interval isHF, so changing independent REF1 position box cannot repair it',
        no_larger_candidate_scan=True))
    write(OUT/'TASK_METRICS.json',dict(stage_status=stages,actual_corrected_N2_prefix=m,full_N2='NOT_RUN',full_N3='NOT_RUN',scope='14-step continuous actual prefix, not500ms qualification'))
    write(OUT/'COMMON_INTERNAL_METRICS.json',dict(n=2,contact_dimension=12,kernel_dimension=6,actual_prefix=m,matched_Secondary_effect='NOT_RUN',
        measurement_phase='completed post-step Observer and weld truth diagnostics; pre-step feedback remains separately logged; no matched full-task wrench benefit'))
    write(OUT/'EXECUTION_COST_METRICS.json',dict(actual_prefix=m,matched_original_prefix=rejection['original_S0_archived_same_tick'],
        full_cost_ratios='NOT_RUN',B0_B1_physical_comparison='NOT_RUN',no_n2_n3_absolute_JI_comparison=True))
    manifest=read('EXPERIMENT_MANIFEST.json');manifest.update(classification=g['classification'],new_physical_steps=15,stage_status=stages,
        harness_scope_correction='1 preserved step; original n2 real table contacts are not artificial payload support',theory_interfaces_implemented=True,physical_qualification=False)
    write(OUT/'EXPERIMENT_MANIFEST.json',manifest)
    legacy_error=max(v['max_error'] for v in reg['results'].values());paper=('指定mypaper(20261026-153505).pdf仍未找到；仅找到不同内容的旧mypaper.pdf，未代作最新版。理论依据为本任务完整核心公式及G2-B6，未声称逐页审读原PDF，也未验证完整式(70)及第四章全部充分条件。')
    stop=('修正后的双臂S3+B0在8.514s拒绝，14/500步；两臂HF Z五次桥速度峰6.094271975/5.637757730mm/s，原帽5.026548246mm/s，比例1.212416887/1.121596263。'
        'REF1该tick全部合法，两个HF端点位置也远低于400μm。拒绝proposal未施加，原生与控制器owned状态回滚完全一致。'
        '按停止条件不运行2s、双臂36s、B1资格/物理、任何三臂短窗、17s或T1/T0；未放宽速度帽、调增益或开启新Governor。')
    harness=('首次N2_S3_STATIC在1步后因验证脚本把三臂零支撑接触要求套到原双臂支撑台阶段而停止。旧P8-A8相同阶段也有5个真实table接触，新增载荷qfrc/xfrc均为零。'
        '保留初次RAW/快照/源文件及GATE_RESULTS_ATTEMPT1，另存HARNESS_SCOPE_CORRECTION。仅修正真实接触判据适用范围及pre/post误差记录，从同一原始完整INITIAL重启；'
        'ports/geometry/relative/runtime/common、控制配置、PREREGISTERED_GATES哈希均与首个物理步前一致。总实际积分是1+14=15步，不把两次前缀拼成15步连续轨迹。')
    inherited=('原P8-A8 S0同一归档tick的HF桥比例为1.212407674/1.121563589，同样不符合本轮额外外层连续证书。'
        '原core R1/C2仍OFF，旧P8-A8完整任务成功和144字段档案不变；本轮增加的外层区间资格不能被说成原控制器原本已具备，也不能将拒绝解释为S3造成物理发散。')
    md('FROZEN_BASELINE_AND_NEW_CONFIG.md',f'''# 冻结基线与候选配置

{paper}

原P8-A8 C13与归档只读保留。gF=1.65、kP=kD=1.8、omega=2π2.5、rho=.6、ke=9k0；M/D/k0、RBF、Primary、Observer、weld/模型、100Hz/1kHz和1ms积分均保持。dH=400μm/2mrad，原速度帽5.026548mm/s及25.132741mrad/s，不随d10重新乘10。

新开关仅在独立B7：RAW_RESIDUAL/POWER_DUAL和SE3_LOG/PAPER_WORLD_COM；生产默认及旧入口不改。S0=RAW+LOG，S1=RAW+WORLD，S2=DUAL+LOG，S3=DUAL+WORLD。

ref1_output_bounds独立于HF参数：B0平移400μm，B1平移800μm；旋转均2mrad、速度帽均不变。本地HF状态clip保持；n2保留原无TransitionHF接口，n3保留B3的TransitionHF。B4/B5 Governor不启用，200ms精确raw接收规则不用于当前安全判定，通信缺包/过期仍拒绝。

本轮在N2首步前预注册外层HF/REF1连续五次p/v证书；这是独立于原OFF core C2的附加资格。{inherited}

性能相对门槛及分母floor见PREREGISTERED_GATES，取自既有G2BR0预注册数据；原任务8.5–9.0静态前缀及9.0–11.0短窗，参考/扰动直接复制原INITIAL内36000步schedule，没有重新生成更容易的任务。

{harness}
''')
    md('POWER_DUAL_PORT_IMPLEMENTATION.md',r'''# EEF功率对偶广义力端口

本地状态仍为世界EEF平移偏移及左旋rho，未改成COM状态，M/D/K和势函数不作COM变换。输入[r_force;r_moment]均在同一EEF点世界表达。新增
$$Q_H=[f;J_l(\rho)^T\mu],\quad Q_H^T\dot\xi=r^T\mathrm{diag}(I,J_l)\dot\xi.$$
没有增加r_COM×f。负反馈仍为-gamma*gF*Q，gamma原R1旁路为1。固定Primary姿态时的虚拟空间速度是[dot xi_p;J_l dot rho]；时变Primary的完整角速度还含Q omega_Primary，未混作同一虚功端口。

每个原RK4子阶段先按原三次时间插值生成空间wrench drive，再按该子阶段rho施加J_l转置；不能只在整步起点算一次Q。last_input仍保存原空间drive以保持原插值状态含义；当前force日志保存端点generalized drive，另记原始drive及四个RK4子阶段和端点，共5组端口值。原x/v clip、边界向外v/a抑制、有限性和节拍均保留。

旧检查点GainCore把C13倍率存在joint_parameters，当前FastCore则有独立force_feedback_gain_multiplier。移植在新增物理前识别并保留两条原乘法路径：S0直接调用相应原observe，S3只替换各阶段wrench到广义力的映射，避免漏乘/重复gF。旧路径回归通过后才物理冻结。两个有效源码快照包括POWER_DUAL_EFFECTIVE_SOURCE及源类p8_source_record。
''' + f"\n64组功率/有限旋转/混合三轴探针：功率误差{math['power_error']:.3g}W，固定Primary虚拟角速度有限差分误差{math['virtual_angular_velocity_error']:.3g}rad/s。实际14步的5阶段端口值在RAW保存，可独立逐项重算。\n")
    md('COM_COORDINATE_AND_DERIVATIVES.md',r'''# 世界COM协调坐标与完整导数

令ell=R_o^d r_body、Q=Exp(rho)，名义p_E=c_d+ell。固定抓持下虚拟推定COM为p_E^H−Q ell，故
$$z=[\xi_p+(I-Q)\ell;\rho].$$
使用世界坐标和左旋约定；力臂r_body为grasp−COM，未重复名义运输。取omega_Q=J_l dot rho、alpha_Q=J_l ddot rho+dot J_l dot rho，Qdot=[omega_Q]Q，Qddot=([alpha_Q]+[omega_Q]^2)Q，
$$\dot z_p=\dot\xi_p+(I-Q)\dot\ell-\dot Q\ell,$$
$$\ddot z_p=\ddot\xi_p+(I-Q)\ddot\ell-2\dot Q\dot\ell-\ddot Q\ell.$$
ell_dot=omega_nom×ell，ell_ddot=alpha_nom×ell+omega_nom×(omega_nom×ell)。逆映射先保留同一rho/dot rho/ddot rho，准确减去以上几何偏移及导数；并非只改位置、保留旧log速度。

旧代码COM body log转到世界后满足eta_p=J_l zeta_p^W，速度/加速度需Jdot/Jddot及名义R导数。B7将直接几何实现与完整旧图转换交叉核验，而非把SE3_LOG重命名。实际状态也用同一推定COM公式：Q_act=R_E_act R_E_nom^T，dot rho=J_l^-1(omega_act−Q_act omega_nom)。只用同一时间/包内状态，不读取未来或1kHz远端真实状态。

REF1仍是modal参考二阶前馈+原P/D。重构world COM命令jet，经完整逆几何和SO3合成得到EEF加速度，减名义加速度后再做LEGACY_EEF均值剔除。有限图convective项仍存在；矩阵TJ_z的简写不能用来丢弃这些项。
''' + f"\n64组运动几何探针（非零名义角速度/角加速度、有限旋转）COM二阶差分最大误差{math['COM_acceleration_error']:.3g}，完整旧图jet转换最大误差{math['log_conversion_error']:.3g}。n3旧G4失败所指的精确坐标问题在B7候选数学接口中修正；没有回写B6历史判定。\n")
    lines=['# S0–S3同状态隔离','', '|冻结状态|组|HF加速度差峰（分量原SI）|请求力矩差峰Nm|','|---|---|---:|---:|']
    for name,value in same['results'].items():
        for group,diff in value['differences'].items():lines.append(f"|{name}|{group}|{diff['HF_acceleration_delta_peak']:.9g}|{diff['torque_component_delta_peak_Nm']:.9g}|")
    md('S0_S3_THEORY_INTERFACE_AUDIT.md','\n'.join(lines)+'''

每组复制同一原始MuJoCo物理数组、原测量/Primary/RBF/本地导纳初态和通信历史，模式标志是处理变量。n2取18/28s完整checkpoint，n3取合法8.5s抓持INITIAL；下一tick都是通信epoch，先更新完整一致坐标包再使用。没有用仅modal旧缓存猜造非线性逐臂坐标转换；非epoch旧n2移植入口明确拒绝。

Primary与Observer输出相等；最终力矩差由实际返回的惯性/静态执行项和RBF项差解释至浮点精度，未重新学习一次RBF伪造力矩。所有compute提案后owned和原生状态回滚一致。n3 S2瞬时差为零与此状态的旋转/残差有关，不代表端口未进入算法。

FIXED_INPUT_CAUSAL_REPLAY保存60ms纯控制器演化：两臂节点接收同一已记录残差序列（取自B5前缀，明确是外生反事实输入），S0/S1与S2/S3各自HF一致，DUAL和RAW累积差异可观测。该文件不是n2或n3真实闭环，不用于宣称Internal收益。
''')
    md('N2_STRICT_REGRESSION.md',f'''# 原双臂基线严格保留

144字段实际P8-A8与既有独立LEGACY归档逐项重核：最大差0。当前B7 S0不开新接口时，同状态旧C13与通用n2执行最大差{legacy_error:.9g}；误差门槛未放宽。Circle/Disturbance两个完整状态、epoch及下一1ms软件tick均通过。

原P8-A8完整任务、约208.622338的12D加权Internal积分及原成功性能仍是旧归档结果，本轮未覆盖或重算为新物理成果。原生产默认RAW_RESIDUAL/SE3_LOG未改。

{inherited}

新S3与S0不要求数值相同；G4仅证明旧路径可复现，不自动授予新S3完整双臂任务或所有连续参考资格。
''')
    md('N2_PHYSICAL_AB_REPORT.md',f'''# 双臂真实验证与原基线比较

{stop}

{harness}

有效S3前缀14步：pre-step位置RMSE/峰值{m['position_RMSE_m']*1000:.9g}/{m['position_peak_m']*1000:.9g}mm；姿态RMSE/峰值{np.rad2deg(m['orientation_RMSE_rad']):.9g}/{np.rad2deg(m['orientation_peak_rad']):.9g}°。两weld有效，solver warning0、finite通过、无外加理想载荷支撑。双臂原table接触单独记录，不称三臂式无支撑自主承载。

同一原任务归档S0前14步位置RMSE为{rejection['original_S0_archived_same_tick']['position_RMSE_m']*1000:.9g}mm；S3与S0载荷误差分量最大差{rejection['original_S0_archived_same_tick']['new_old_payload_error_peak_difference']:.9g}，Applied Torque分量最大差{rejection['original_S0_archived_same_tick']['new_old_applied_torque_peak_difference_Nm']:.9g}Nm。控制能力前缀接近，但14ms不能外推为500ms/2s/36s通过。

本轮未新增S0完整物理AB分支，只有严格历史归档及合法前缀对照，不能声称完成新S0/S3匹配完整任务。n2两秒和从零36秒入口因G6失败未执行。原R1/C2关闭而新外层证书启用的区别明确保留。
''')
    md('N_ARM_CONTROLLER_STRUCTURE.md',r'''# 统一n臂接口与当前证据

全局维数为6n，正交Relative维数6(n−1)，n=2/3分别6/12；使用原Helmert、n缩放Primary、原Grasp Wrench分配、每臂独立HF/RBF/测量、原惯性/关节执行。没有独立Internal torque，没有更改RBF学习。最终仍P_E,n=P_n⊗I6，H_CE DeltaA≈0；world COM坐标不等于恢复COM_PROJECTED。

n=2/3/4/6的软件端口、几何/Relative、非对称抓取点及编号置换测试通过。Primary和执行端口沿用既有n参数化实现；并不声称任意n硬件已形成物理闭环。新物理仅原双臂模型14步有效前缀，n3只有同状态数学证据。

通信仍100Hz完整对齐包及1kHz本地二阶参考/一阶actual预测，包未来/过期/缺失仍拒绝。每个独立候选runtime的所有发送方与接收方必须使用同一个冻结坐标模式，原wire长度不变；协议未新增坐标版本字段，因此不支持在一组runtime混发新旧坐标包。恢复时需在合法epoch更新，不能任意把旧缓存解释为新图。

REF1真正进入原P/D、有限几何加速度运输、J#/惯性/RBF和Applied Torque。当前实际prefix的命令重构及拼接Common残差均有原始记录；Python墙钟约若干十ms/tick，逻辑1kHz不等于硬实时实现。
''')
    md('REF1_BOUND_SEMANTICS_AND_GEOMETRY.md',r'''# 本地dH与最终dE的独立语义

本地dH继续用于恢复势及原HF状态clip；ref1_output_bounds另有独立参数对象，仅用于REF1映射后虚拟参考x/v/a的连续p/v证书。B0与dH数值相同不再意味着必须共享参数所有权。真实关节范围、80Nm、weld/finite/solver与载荷容差仍独立。

P3的无穷范数为4/3，对[400,−400,−400]μm可得到[533.333,−266.667,−266.667]μm。完整几何还含(I−Q)ell及其导数；旋转力臂幅度可用2sin(theta/2)|ell|有限界审查，但不能把4/3当全链上界。n2纯算术P保盒也不意味着所有几何反变换/时序参考都保同一盒。

旧652μm样本和155μm去逆力臂反事实属于B4/B6旧SE3图下的归档证据，不冒充S3闭环将出现的同一目标。B1=800μm只是几何/历史启发的有限候选，不是机械臂工作空间，也不是理论安全上限。旋转仍2mrad，速度不变，不扫描更大候选。

由于n2已经在HF通道的连续速度条件失败，正式StageE/G7未运行。当前只有变量所有权和配置分离，未给B1颁发离线/物理执行资格。本轮拒绝的HF位置使用本地dH，REF1位置放宽不会改变其检查或修复该固定端点速度矛盾。
''')
    md('REF1_400_VS_B1_BOUND.md',f'''# 400μm与有限B1候选状态

正式离线B1资格与B0/B1真实matched对照均为**NOT_RUN**，受N2 G6失败阻挡。配置仅定义平移B0=400μm/B1=800μm，旋转2mrad和速度帽相同，不含新Governor。

因此没有可报告的B0/B1利用率、Common/Internal或力矩变化百分比；不得把S0/S3同状态接口差异混作边界效果。800μm未被实际测试，也没有继续扫描1000/1200/1600μm。

{stop}
''')
    for name,title in [('N3_STATIC_AND_SHORT_MOTION.md','三臂500ms及2s'),('N3_17S_TRANSITION_REPORT.md','三臂17s真实跨事件'),('N3_FULL_TASK_REPORT.md','三臂8.5–36s协作任务'),('N3_PRIMARY_VS_SECONDARY.md','三臂T0/T1完整Secondary匹配消融')]:
        md(name,f'# {title}\n\n**NOT_RUN**。前置N2物理资格未通过，B1也未获资格。无B7三臂Applied时序，不能沿用B3历史短窗或离线数学探针授予新资格。\n\n{stop}\n')
    md('N3_COMMON_INTERNAL_AND_COST.md',f'''# 三臂成本未测；单列已有双臂前缀

三臂Physical Common、完整18D Internal及T0/T1均**NOT_RUN**，没有改善百分比。n2与n3 JI不作绝对性能优劣比较。

当前N2有效14步完整12D Internal加权积分={m['JI_full']:.9g}，Common Force/Moment误差norm RMS={m['Common_force_error_RMS_N']:.9g}N/{m['Common_moment_error_RMS_Nm']:.9g}Nm；torque RMS/峰值={m['torque_RMS_Nm']:.9g}/{m['torque_peak_Nm']:.9g}Nm，torque-rate RMS/峰值={m['torque_rate_RMS_Nm_s']:.9g}/{m['torque_rate_peak_Nm_s']:.9g}Nm/s。这些是失败前prefix描述，不是完整Secondary收益结论。

wrench诊断使用post-step已完成Observer样本与weld真值；控制实际使用的约1ms滞后feedback另存，不能把不同采样相位的Common/Internal直接算匹配收益。n2原模型包含真实支撑台接触；Observer-weld Moment RMS={m['Observer_weld_moment_RMS']:.9g}Nm，仅诊断，未冒称本轮取得新weld-only测量认证。位置成本与旧归档比较已明确用pre-step相位，post-step跟踪安全另存object_error_post。

计算墙钟平均={m['full_tick_wall_mean_s']*1000:.6g}ms/tick；实际1ms积分和100Hz包语义正确，不主张硬实时。
''')
    md('PAPER_THEORY_IMPLEMENTATION_MAPPING.md',r'''# 理论核心定义到代码

''' + paper + r'''

|理论核心|B7实现|证据|
|---|---|---|
|EEF虚拟xi及Jxi^T r|ports.generalized/InterfaceHFCore，五个阶段端口|POWER_DUAL_TESTS及实际RAW|
|z=xi_p+(I−Q)ell;rho|geometry.to_world_com|COM_DERIVATIVE_TESTS及SE3图转换交叉核验|
|同一图actual及log导数|geometry.actual_world_com|同状态Primary/Observer相同、actual字段独立|
|z_R=H_Rz，原P/D前馈|relative.InterfaceReference|n2/3/4/6及S0–S3|
|有限图逆运输及LEGACY_EEF|from_world_com/compose_local/P_E均值剔除|实际command误差与Common残差|
|原Primary/RBF/执行|private dispatch复用原compute/apply，仅替换声明接口|EFFECTIVE_RUNTIME_SOURCE及严格回归|
|条件性导纳储能|正确功率端口在未裁剪连续ODE成立|不外推至hard clip/RK4/通信混合系统全局稳定|

完整闭环稳定性不只依赖两个接口的代数正确。保留的状态clip、采样/包更新、有限精度与新外层拒绝规则都要说明；n2拒绝已经暴露连续输出条件冲突，不可凭数学G1–G5替代真实物理Gate。
''')
    md('GENERALIZATION_SCOPE.md',f'''# 泛化与资格范围

数学接口采用一般n，n=2/3/4/6软件几何、Relative、LEGACY投影/置换有证据；当前物理只有原n2对称基线的14步有效前缀。n3正三角形只有合法同状态compute，未运行B7真实闭环，更无非对称构型资格。

完整n2任务、三臂短窗、17s、三臂任务及Secondary效果均未完成。归档S0的旧成功独立有效；本轮没有推翻旧任务性能，也不将额外连续资格当作它过去已满足的条件。

{inherited}
''')
    md('PROTECTED_FILES_AUDIT.md',f'''# 文件与冻结方法保护

开始前的{protected['count']}个原有文件SHA全部未变={protected['unchanged']}。生产、P8-A8、G1/G2A、B3/B4/B5/B6、两种原模型、原PDF均保持。新增仅B7源码/输出。

FROZEN_METHOD_AUDIT确认首个物理步前的ports/geometry/relative/runtime/common及控制配置、预注册阈值未变。仅验证脚本纠正了双臂实体支撑台接触判据和误差采样相位；旧脚本源码、错误停止快照、旧Gate完整保留。纠正脚本在真正8.514s拒绝后也未变。无重调增益、改速度帽或第三代Governor。

{harness}
''')
    md('NEXT_STAGE_DECISION.md',f'''# 决定：本轮停止

最终分类：**G2B7-N2-PHYSICAL-FAIL**。理论接口及严格旧路径G1–G5通过，新增总15物理步，其中1步验证脚本判据适用错误、14步为修正后的连续前缀。{stop}

根因是HF输出连续速度，不是REF1的400μm位置帽。两臂HF固定端点距离/允许vmax*1ms为1.113289006/1.057003547，由积分必要条件，这组端点不能在1ms内由任何满足该速度帽的C1曲线连接；仅换五次桥形状也不能解决。此结论不涉及机器人真实工作空间或任意输出接口策略。

若后续另行授权，应先离线研究HF内部状态RK4+端点clip与连续输出参考的最小一致接口；必须明确允许改变哪一个输出轨迹条件，并保持功率对偶、M/D/K、速度边界和实际安全语义。当前不自动启用n2 TransitionHF、不取消外层检查、不增加位置/速度帽或复杂Governor，也不启动三臂部署。
''')
    rows='\n'.join(f"|{key}|{v['name']}|{v['status']}|" for key,v in g['gates'].items())
    answers=[
        '独立候选S3已采用EEF点J_xi^T r；原生产/旧S0仍RAW，未覆盖。',
        '平移力不变，转矩变为J_l(rho)^T mu；同状态差异和实际五阶段端口均保存，无COM力臂项。',
        '保持世界EEF点、[F;M]排列与原负反馈；gamma/gF保留原GainCore或FastCore乘法路径，没有重复倍率。',
        'world COM位置、速度、加速度含Qdot/Qddot和名义力臂导数，有限差分与旧log图完整转换通过。',
        '本地状态未改为COM，M/D/K及恢复势、clip全部保留。',
        'S1只改协调图，S2只改功率端口，S3同时改；Primary/Observer同状态完全一致，力矩差由原执行惯性/RBF差解释。',
        '未获n2完整任务资格；修正后的500ms试验只完成14步，8.514s因HF连续参考被拒绝，2s/36s未运行。',
        f'原144字段零差，通用S0最大差{legacy_error:.9g}；原P8-A8归档及生产默认保持。',
        'n=2/3/4/6软件Relative/LEGACY及置换通过；实际分布式拼接Common残差在14步接近机器精度。',
        '参数对象已分离：本地dH与REF1输出dE独立；正式B1资格阶段未到达，不能称放宽已安全验证。',
        '算术P3逐轴4/3，加上(I−Q)ell非线性力臂与时间导数；完整幅值不能仅按4/3估算。',
        '800μm只是旧几何/历史启发的有限候选，本轮未授予资格、未测试或扫描更大值。',
        'B0/B1实际对照NOT_RUN，没有利用率或执行效果百分比。',
        'B7没有运行到17.080；更早8.514的HF速度问题已阻断，不能声称17秒问题解决。',
        'S3参考实际进入原P/D和关节执行，实际14步Applied记录与独立重构一致。',
        '三臂500ms/2s均NOT_RUN；不能沿用B3历史结果称B7通过。',
        '17秒NOT_RUN。',
        '三臂完整协作任务及从零双臂36s均NOT_RUN。',
        '只有N2 14步12D Common/Internal描述，N3 18D指标没有数据；没有完整Secondary收益结论。',
        '同状态请求力矩差和实际前缀torque/rate已记录；没有完整匹配任务成本比，不能外推改善或恶化。',
        '反馈修正实际存在，但无完整T0/T1，Internal调节收益未验证。',
        '一般n的几何/功率/正交Relative/LEGACY接口及置换软件证据支持结构泛化；不构成任意硬件物理保证。',
        '原P8-A8完整任务只属n2旧基线；B7新物理只n2 14步，n3正三角形仅同状态数学检查。',
        '不具备进入非对称三臂物理验证资格，本轮停止。']
    md('REPORT_zh.md',f'''# G2-B7 理论一致接口与真实执行资格

最终分类：**G2B7-N2-PHYSICAL-FAIL**。G1–G5数学/同状态/旧基线回归通过；有效新S3前缀14步，8.514s在HF连续速度条件拒绝；另有1步保留的验证脚本适用范围错误记录，总真实积分15步。

{stop}

{inherited}

{harness}

{paper}

|Gate|定义|状态|
|---|---|---|
{rows}

## 最终24项回答

'''+'\n\n'.join(f'{i+1}. {a}' for i,a in enumerate(answers))+'''

[真实双臂验证](N2_PHYSICAL_AB_REPORT.md)、[功率端口](POWER_DUAL_PORT_IMPLEMENTATION.md)、[完整COM导数](COM_COORDINATE_AND_DERIVATIVES.md)、[边界候选状态](REF1_400_VS_B1_BOUND.md)、[下一步决定](NEXT_STAGE_DECISION.md)。
''')
    md('REPRODUCE.md',r'''# 复现

环境mujoco_warp_rl。已有实验目录禁止重启物理试验或重冻结算法。B7明确在8.514s首次真实参考资格拒绝后停止，后续均NOT_RUN。

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 G2B7_OUT=/tmp/g2b7_reproduction /home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python -B -m developsuit.g2b7_n_arm.reproduce
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python -B -m unittest developsuit.g2b7_n_arm.test_validation -v
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python -B -m developsuit.g2b7_n_arm.reports
```

第一条在新目录复现数学、S0–S3、旧回归及修正后的14步真实前缀，在首次参考拒绝后停止；不重复那次已确认的支撑台判据错误额外1步，故干净复现总步数应为14。第二条核验当前完整归档（包括原错误尝试），第三条仅重算当前报告/图，不物理积分。原错误脚本另存供复核，不能把其一额外步计成同一连续轨迹。

本轮原始物理入口physical支持n2_static/n2_short/n2_full及已说明harness更正入口。当前目录已有完整失败记录，所有重现都必须新目录，且不得跳过Gate启动三臂。未运行三臂阶段没有伪造NPZ或成功指标。
''')
    from .figures import run as figures
    figures()
    source={str(p.relative_to(ROOT)):sha(p) for p in Path(__file__).parent.glob('*.py')};write(OUT/'ANALYSIS_SOURCE_HASHES.json',source)
    write(OUT/'ARTIFACT_INDEX.json',dict(files=sorted(str(p.relative_to(OUT)) for p in OUT.rglob('*') if p.is_file()),classification=g['classification'],new_physical_steps=15))
    print(g['classification'],'physical steps15 (1 harness +14 valid prefix); protected',protected['count'],protected['unchanged'],flush=True)

if __name__=='__main__':generate()
