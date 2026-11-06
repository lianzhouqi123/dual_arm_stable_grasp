"""Evidence-based C7 Chinese delivery; no control or physics execution."""
import json
from .common import *


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(str(v) for v in r)+' |' for r in rows])


def main():
    rows=json.loads((OUT/'SHORT_WINDOW_METRICS.json').read_text())['rows']
    pairs=json.loads((OUT/'MATCHED_MODE_COMPARISONS.json').read_text())['pairs']
    lookup={(r['state'],r['mode'],r['duration_ms']):r for r in rows}
    def get(s,m,d=250):return lookup[s,m,d]
    def write(name,text):(OUT/name).write_text(text.strip()+'\n')
    def mt(rs):
        return table(['初态','模式','ms','位置 RMS/峰 mm','姿态 RMS/峰 °','FI力 RMS N','FI矩 RMS Nm','JI','τ峰 Nm','3mm/2°联合比例'],[
            [r['state'],r['mode'],r['duration_ms'],f"{r['position_RMSE_mm']:.4f}/{r['position_peak_mm']:.4f}",
             f"{r['orientation_RMSE_deg']:.4f}/{r['orientation_peak_deg']:.4f}",f"{r['Internal_force_RMS_N']:.4f}",f"{r['Internal_moment_RMS_Nm']:.4f}",
             f"{r['JI']:.5f}",f"{r['torque_peak_Nm']:.4f}",f"{r['tolerance_3mm_2deg_fraction']*100:.2f}%"] for r in rs])
    full=[r for r in rows if r['duration_ms']==1000]
    match=[r for r in rows if r['duration_ms']==250]
    pairtable=table(['初态','250ms候选/参照','位置RMS变化%','姿态RMS变化%','FI力RMS变化%','FI矩RMS变化%','JI变化%'],[
        [r['state'],r['mode']+' / '+r['reference'],*[f"{r[k+'_percent_change']:+.5f}" for k in ['position_RMSE_mm','orientation_RMSE_deg','Internal_force_RMS_N','Internal_moment_RMS_Nm','JI']]]
        for r in pairs if r['matched_ms']==250])
    write('EQ22_PRINTED_VS_DERIVED.md',r'''
# 印刷式与推导一致性版：固定定义下的逐项差异

完整来源推导见[独立推导](EQ22_SOURCE_DERIVATION.md)，原PDF、全文、核心页图在shared_audit/paper/。原式2是 `Ma+c+g=h−f`，式20/23采用 `DeltaV=u−v`、`s=hDelta`，目标为 `AM(b−a)+D(u−v)+s=f`。h是双臂robot-on-object合COM wrench；f是object-on-environment。下面所有量在同一COM、同一参考轴表达。

|项|C3-PRINTED-EQ22（C6冻结）|C3-DERIVED-EQ22（唯一候选）|
|---|---|---|
|参考惯性|`(A−I)Ma`|相同|
|合接触力|右侧`−h`|相同，包含承载重量|
|科氏/离心|右侧`−c`|右侧`+c`|
|重力|右侧`−g`|右侧`+g`|
|几何弹性|左侧`+s`，加速度右端`−s`|左侧`−s`，加速度右端`+s`|
|阻尼|左侧`Dv`，右侧`Du`|相同|
|期望加速度|右侧`AMb`|相同|
|实际执行积分|1ms implicit-D，held spring/C/h，Lie midpoint|完全相同|

消元唯一给出 `(A−I)Ma+Dv−s=−h+c+g+AMb+Du`。在固定alpha=1.5>1及原文指定约定下没有可选符号分支。单纯frame旋转、换wrench方向、换相对速度或重力定义，必须同步改动式2/3/11/20/23；不能选择性改变22而仍声称同一约定下代数等价。印刷式对应的连续目标残差为 `2(c+g+s)`，推导式为0。

静止悬空测试使用正确非零支撑h=g=[0,0,2.4525,0,0,0]，不是h=0。derived连续/离散a均0；printed连续az=−39.24m/s²，冻结隐式az≈−3.01846m/s²。reference沿x比desired正偏1mm，derived连续ax=−5.2m/s²、隐式ax≈−0.45614m/s²；printed弹性贡献反向。六轴正负误差及非平凡姿态的实际数值见[恢复测试](RESTORING_DIRECTION_AUDIT.json)。

连续方程恢复与数值实现必须分开：冻结数值解以 `N=(A−I)M+dtD` 求a，满足 `D(v+dt a)` 的离散恒等式。它不等于有限dt下精确实现瞬时连续式23。原始连续a与实际隐式a同时保留。原论文未披露相同积分器，也未提供可确认作者实际软件符号的证据。

正式名称为 **Caccavale 2008 — Equation-Consistent Adapted Baseline / CACCAVALE-DERIVED-EQ22**。不能把候选称为原作者未经修改的完整软件，不能据此声称原论文实验错误，也不能用闭环性能反推作者采用了哪种形式。
''')
    write('CONTROLLER_DIFF_AUDIT.md',r'''
# 最小控制差异与完整执行链审计

独立实现目录：`developsuit/caccavale_p7_c7/`。C6 `developsuit/caccavale_2008/`未编辑。两个控制器核心SHA与完整diff见[AST审计](CONTROLLER_DIFF_AUDIT.json)、[源码差异](CONTROLLER_SOURCE.diff)、[预物理冻结](SOURCE_AND_PARAMETER_FREEZE.json)。

|模块|审计结果|
|---|---|
|External `external_acceleration`|唯一有行为改变的函数：derived分支改变s/Cv/g三项符号；printed分支直接调用冻结C6原函数|
|Internal式24|函数及所有状态更新AST完全相同|
|几何弹簧、四元数/SO(3)定义|完全相同，没有欧拉角替代|
|二阶CLIK、基座二阶运动学、qr/dqr积分|完全相同|
|JointPID、零积分初值、P/V/I项|完全相同，没有重力/接触/动力学前馈|
|grasp、右逆、nullspace和Internal|完全相同，仍为Euclidean W†与VVᵀ|
|1ms implicit-D/Lie积分|完全相同；不凭性能更换积分器|
|Observer、F/T符号、采样与安全/apply|继续调用冻结项目接口，没有更换或裁剪|
|参数|完整C6字典逐字段相同，仅新增预先固定的`external_equation_mode=derived_consistent`|

全部16个非External函数/类AST相同。`external_source=EQ22_PRINTED_NO_SIGN_CORRECTION`是保留的C6来源元数据，实际版本只由新增mode决定；不得把该字符串误解为C7实际仍运行印刷式。模式在初始化前选定，运行中没有按性能切换。参数名ONE_DIMENSIONAL_ADAPTATION_A1沿用C6单标量PID适配标识，实际始终六维。

[候选与复用资格](CANDIDATE_CODE_AND_REUSE_QUALIFICATION.json)包含20组独立数学对实际代码输出的随机一致性检查。C0/C1/printed完整首tick的tau、全部非计时extra及动态状态与C6逐位相同；不是仅对External函数单独核对。S1/S2机械、传感缓存和控制器各状态初始化规则逐项一致。没有推进旧控制器的物理仿真，也没有继承Ours控制器状态。

实际新增2250步上，`tau_requested = P_term+V_term+I_term = tau_applied`逐位相等；CLIK qr/dqr和阻抗p/v逐步积分逐位一致，SO(3)矩阵更新误差<1e−12。详见[真实执行审计](PHYSICAL_AND_EXECUTION_AUDIT.json)。

新增日志对已算External输出分解为spring、gravity−contact、Cv、AMb、relative damping五项，只在控制输出生成后计算；不回灌控制器，不新增Common反馈。离线指标、图表、重放、封包代码也不参与原闭环计算。实际运行后修改过新C7 `common.verify`的保护报告逻辑，以如实区分可选复件缺失和真实科学输入一致；没有改变控制核心、run_physical执行链或参数，详见[安全审计](SAFETY_AND_EXECUTION_AUDIT.md)。
''')
    write('SHORT_WINDOW_RESULTS.md',f'''
# matched真实短窗及完整1秒有限验证

主候选只有一套。先完成A推导和27项独立数学检查，再建立候选、完成代码/复用资格，最后真实物理运行。顺序与SHA见PHASE_A_DERIVATION_DECISION、EQ22_MATH_TESTS、SOURCE_AND_PARAMETER_FREEZE、EXPERIMENT_PROTOCOL_FROZEN、PHYSICAL_RUN_START及EXTENSION_1S_DECISION。

S1从原悬空16s机械状态起；S2从原Circle 19s状态起。S1/S2各自同一活实例经过10/50/250ms检查点；两条250ms均通过原安全、有限性和弹性恢复分量审查后，才分别沿本实例延长至1s。不是每阶段重置、拼接或重新加载历史状态。S1的16–17s有限窗口不等于从0秒运行到17s。最后另建S1 C2-DERIVED250ms隔离External，没有增加参数候选。

以下全部为严格同初态、同采样区间[0,250ms)；C6旧结果在其原有250ms范围内复用，PRINTED仅为源公式诊断对照。最后一行观测时间为249ms，250ms checkpoint是推进后的机械/控制器状态。

{mt(match)}

新分支独立1秒绝对指标如下。**C0、C1及印刷版没有1秒数据，未运行，所有1秒方法间累计JI比较均N/A。** 1秒内两条位置误差均曾达到约8.6mm，末时刻仍约4mm；S2的姿态误差从约0.42°经过振荡到4.72°，不能据安全运行声称跟踪稳定或任务精度合格。

{mt(full)}

完整31行10/50/250/1000ms指标及逐轴、峰值、局部接触、预载偏差在[CSV](SHORT_WINDOW_METRICS.csv)与JSON。C6 C2只有S1的50ms印刷诊断数据，未伪造其250ms或1秒指标。

{pairtable}

相对印刷版，250ms位置RMSE分别下降5.63%、5.80%，但S1 JI反而升0.186%，S2仅降0.00192%；S1姿态RMSE也略升（绝对量仍<0.02°）。相对C1，新External的额外作用较小，位置RMSE分别降0.124%、0.495%，不能把它包装为大幅性能改善。无环境接触时，External本就用于环境阻抗，不能改成额外载荷位置servo以改善此结果。

真实末端/载荷/力矩差异与同初始状态证据见[MATCHED_MODE_COMPARISONS](MATCHED_MODE_COMPARISONS.json)。三条新增分支完整2250步独立重放全部非计时日志、末态native数组和控制器状态逐位一致，见[重放](REPLAY_INTEGRITY.json)。2250验证步单独统计，未作为第二套调参试验。

图表：[载荷](figures/payload_tracking_1s.png)、[External同窗](figures/external_matched250ms.png)、[S1全12D Internal](figures/physical_internal_12d_S1.png)、[S2全12D Internal](figures/physical_internal_12d_S2.png)、[执行成本](figures/execution_cost_1s.png)、[恢复/参考链](figures/restoring_and_reference_chain.png)、[S2加速度分量](figures/external_acceleration_components_S2.png)。历史曲线在实际250ms处终止，不外推到1秒。
''')
    write('PHYSICAL_INTERNAL_AUDIT.md',f'''
# 完整12D Physical Internal及Internal通道作用

正式评价继续使用原FastPlotRecorder及独立fresh Physical Contact-Wrench Observer。每臂[Fx,Fy,Fz,Tx,Ty,Tz]，转到真实物体轴，但力矩仍在各自实际EEF点；G用实际COM→EEF力臂将接触wrench合到COM。`FI12=P_I F_contact`，P_I为原正交nullspace投影，等价Euclidean `I−Gᵀ(GGᵀ)⁻¹G`。绝不把控制器6D nullspace坐标或本地交互误差当正式12D指标。

控制器W/V来自因果局部测量估计几何、缓存EEF和world轴；正式P_I来自独立fresh评价。它们定义、采样相位与参考点应明确区分。新三分支重算 `P_I Fc−FI12` 最大绝对误差≤1.78e−15；控制分解的净力矩闭合和op+internal=contact也分别通过。离线真实payload、fresh全局投影或真weld反力没有回灌控制器。

Force RMS是两臂共6个力分量堆叠范数RMS，Moment RMS是共6个矩分量堆叠范数RMS。CSV同时给每轴RMS/峰、每臂向量峰、堆叠峰以及加权12D RMS/峰。固定moment weight={json.loads((OUT/'SHORT_WINDOW_METRICS.json').read_text())['moment_weight']}，`JI=.5*dt*sum(||W FI12||²)`；它是加权指标积分，不是机械能。预载沿用原正式静态承重分配期望并投影P_I；未为C7另造零预载目标，未用论文的局部量替代。

{pairtable}

在S1同一derived External下，C3对C2增加Internal后，250ms FI力RMS降59.03%、FI矩RMS降8.64%、JI降17.668%，真实tau差峰0.884Nm、载荷位置差峰3.092mm；因此Internal机制实际存在且有执行权。同时位置RMSE从5.8446升至7.3239mm（+25.31%），不能以卸载掩盖运动代价。相对C1，新C3的JI分别略降0.0562%和0.0637%，原Internal卸载未被External取消。

S2没有新增C2，故不声称在S2完整隔离了Internal的因果效应。1秒FI力/矩RMS与JI是本分支绝对评价，没有同窗C0/C1/printed，不能据250ms旧结果计算1秒“改善率”。平台支持力、支持冲量和接触次数全为0；观测接触力/矩、预载偏差及Common都在raw/CSV，未将平台承载混入Internal收益。

原论文未指定唯一物理应力最优grasp右逆；C6采用Euclidean W†与nullspace的适配边界保持。不能称此投影自动等同于任何接触材料应力最优分配，也不能把刚性weld下所有柔性环境假设视为已验证。
''')
    exec_table=table(['状态/模式/ms','τ峰 Nm','含接管τrate RMS','去首tickτrate RMS','CLIK qdd峰 rad/s²','PID积分峰 rad·s','External位移峰 mm','Internal位移峰 mm','控制均值/P95 ms'],[
        [r['state']+'/'+r['mode']+'/'+str(r['duration_ms']),f"{r['torque_peak_Nm']:.4f}",f"{r['torque_rate_RMS_Nm_s']:.3f}",
         f"{r['torque_rate_after_initial_handover_RMS_Nm_s']:.3f}",f"{r['clik_acceleration_peak_rad_s2']:.4f}",
         f"{r['PID_integral_position_peak_rad_s']:.6f}",f"{r['external_reference_translation_peak_mm']:.6f}",
         f"{r['internal_reference_translation_peak_mm']:.6f}",f"{r['measurement_and_controller_ms_mean']:.3f}/{r['measurement_and_controller_ms_p95']:.3f}"]
        for r in rows if r['origin']=='C7_NEW_REAL_PHYSICS' and r['duration_ms']>=250])
    acc_table=table(['状态/1s','External线/角a峰','Internal线/角a峰','CLIK任务线/角a峰','J最小奇异值'],[
        [r['state'],f"{r['external_linear_acceleration_peak_m_s2']:.4f}/{r['external_angular_acceleration_peak_rad_s2']:.4f}",
         f"{r['internal_reference_linear_acceleration_peak_m_s2']:.4f}/{r['internal_reference_angular_acceleration_peak_rad_s2']:.4f}",
         f"{r['clik_task_linear_acceleration_peak_m_s2']:.4f}/{r['clik_task_angular_acceleration_peak_rad_s2']:.4f}",f"{r['reference_Jacobian_min_sigma']:.6f}"] for r in full])
    write('SAFETY_AND_EXECUTION_AUDIT.md',f'''
# 原安全、执行成本、恢复作用及审计异常

实际三条新增物理分支：S1/C3-DERIVED1000步、S2/C3-DERIVED1000步、S1/C2-DERIVED250步，共2250个原MuJoCo1ms积分步；独立重放另2250步。原始结果failure均null，原安全全部通过：无80Nm拒绝、无执行器范围违规、无clip、weld始终有效、solver warning0、所有状态有限、无平台支持接触。最大请求/实际力矩11.12235Nm，距严格80Nm限69Nm以上。没有力矩补偿、饱和后重启或拼接。该有限样本不产生正式任务完成率/扰动恢复时间，二者N/A。

{exec_table}

rate单位Nm/s。初始化遵守C6零PID积分和qr=q、dqr=dq，所以首tick请求tau=0，而上一历史施加力矩用于传感因果和rate计算；约9Nm承重力矩被交接，产生较大首tick torque-rate和下沉。含首tick和去首tick指标均保留，不用筛掉接管来伪称低执行代价。没有将历史Ours积分或力矩填入Caccavale状态。

{acc_table}

线加速度单位m/s²、角加速度rad/s²；关节qdd不能与任务线加速度直接比倍数。二阶Internal和CLIK确实产生可见参考动态，最大CLIK qdd约14.98rad/s²，1秒内未数值爆炸、J最小奇异值>0.107。S2 CLIK任务角a峰约12.48rad/s²，说明内环动态成本不可忽略。不能据此认定全任务无串联放大风险，也不能为平滑改滤波或增益。PID积分及各级p/R/v/a、q/dq/ddq完整保留。

每tick wall-time计量从local Measurements开始到controller.step结束，**不包含正式离线评价、原安全、apply或mj_step**。本机均值约4.2ms、P95约4.3–4.6ms，大于1ms；1kHz是模拟采样频率，未取得墙钟1kHz实时能力。中央双臂F/T每tick12个float64，逻辑拷贝96bytes/tick；共2250次=216000bytes。无网络传输实验，实际网络packet/headers/延迟成本N/A，不能与Ours100Hz通信预算视作相同。

## External恢复作用在真实系统中的证据

每个已执行tick将实际External a按冻结N逆分解为spring、g−h、Cv、AMb、D(u−v)，重构误差≤1.3e−14。真实状态下`sᵀN⁻¹s≥0`，最小0；结合独立±六轴几何误差测试，弹性分量正确指向desired。总加速度还受接触、阻尼、前馈及坐标连接影响，不能要求它每tick与单个位姿误差同号。

相对同初态印刷版，S1/S2在249ms的真实载荷z分别高0.82112、0.85630mm（减少原式非物理下偏），末时刻z速度分别增0.003834、0.003670m/s，真实EEF位移差峰0.82605、0.85680mm、真实tau差峰0.18316、0.18149Nm。源方程变更确实经阻抗→CLIK→PID影响了载荷，而非仅改变内部诊断变量。

相对C1，250ms C3的真实载荷位置差峰仅0.03048/0.05715mm、tau差峰0.27877/0.13023Nm。S1 C2对C0隔离也观察到真实tau差0.30397Nm、载荷位置差峰0.03032mm。无环境接触时净External作用很小，有合理物理解释；本轮没有专门植入新扰动或改原schedule放大效果。S1 External z偏移在1s为−0.00366mm，参考保持近任务；S2姿态参考偏离任务峰仅0.01155°而真实误差峰4.718°，故不能把payload等同reference。该误差与有限内环/被动基座闭链动态同时存在，当前数据不足以唯一归因，更没有原理论的实机六维稳定性保证。

连续raw加速度代入同一参考状态的Eq2/23，残差达机器精度；实际隐式a满足离散式。对实际隐式a作当前时刻连续Eq23假想重构，S1/S2力残差峰约2.2496/2.0344N，矩残差峰约0.03468/0.11305Nm，**并非零**。这源于冻结C6的有限步implicit-D，不能把离散残差小包装为真实物体瞬时实现了连续目标。真实物体还存在跟踪误差。

## 保护审计异常与外层程序退出

C7入口保护清单包含实际C6及可选“（复件）”目录/小ZIP。之后239条可选复件路径缺失，原因未独立确认；没有C7命令写入/删除它们。本轮不重建历史文件、不改入口清单、不把缺失宣称为hash匹配。实际C6正式目录408个封存文件始终全部匹配，既有其他科学输入也未发现内容变更。

旧的全路径断言分别在候选资格结果已写入之后、真实2250步及REAL_BRANCH_RESULTS已写入之后触发。因而原候选检查/物理脚本外层exit=1，日志保留在logs；这属于结束时的归档保护异常，不是原硬安全拒绝、控制失效或未运行。只调整新C7 common.verify的报告逻辑，保持`passed=false`、`scientific_inputs_passed=true`、完整缺失路径及入口哈希。随后完整重放和离线审计通过。

报告生成末尾还观测到共享工作区的`developsuit/g1_n3/`五个既有源码变化及一个新增comparison.py，原全路径断言使该次报告进程exit1（报告内容已写完）；这些路径不是本实验依赖，C7未发出其写入命令。最终保护JSON保留具体路径、入口/当前SHA和新增清单，不覆盖或回滚其他工作。原C6全部408封存文件、181个实际源/模型/标定快照对应的live文件仍全部匹配。新保护审计允许产生含异常的报告，但相关科学输入不一致仍拒绝；不得将整轮所有工作区文件写成未变化。原因未独立确认，见[保护JSON](PROTECTED_FILES_HASH_AUDIT.json)与POSTPROCESSING_COMPLETION_AUDIT.json。
''')
    write('REPORT_zh.md',f'''
# P7-C7：External源公式恢复完成；短窗可执行，任务精度仍受限

本轮冻结一条 **Caccavale 2008 — Equation-Consistent Adapted Baseline / CACCAVALE-DERIVED-EQ22**。在统一原文定义后，式2与式23唯一导出的External动力学与印刷式22有弹性、科氏、重力三项符号差异。27项独立数学检查通过；只改该External函数，未改Internal、CLIK/PID、积分、参数、传感、机器人或安全。S1/S2的完整C3均依次通过10/50/250ms，并在各自同一活实例完成1s；另做S1 External-only250ms隔离。三条分支完整独立重放逐位一致。

**资格分类：`CACCAVALE-EQ22-CONSISTENT + SHORT-WINDOW-READY`。性能分类：`CACCAVALE-EQ22-MATH-VALIDATED + PERFORMANCE-LIMITED`。** 前者限定为本次有限高频集中式闭环候选资格；后者明确未达3mm/2°。没有运行从0秒连续到17秒、完整36秒或Disturbance窗口，没有正式任务通过率/扰动恢复结论。没有调参或新增第二种公式。

{mt(full)}

## 对12个研究问题的回答

1. **式22与2/20/23是否数学一致？** 在同一点/轴、h为robot-on-object、f为object-on-environment、DeltaV=desired−reference、s按原几何刚度的定义下，一般不一致。先从 `Ma+c+g=h−f` 与 `AM(b−a)+D(u−v)+s=f` 独立消元，未先翻转代码符号。详细推导见[EQ22_SOURCE_DERIVATION](EQ22_SOURCE_DERIVATION.md)。

2. **哪些项不同？** 唯一消元结果为 `(A−I)Ma+Dv−s=−h+c+g+AMb+Du`。印刷式是左侧+s、右侧−c−g。惯性、A、−h、D和期望前馈保持。见[逐项对照](EQ22_PRINTED_VS_DERIVED.md)。

3. **能用frame/wrench/速度定义解释吗？** 单纯合法坐标变换不能选择性翻三项；更换方向需要同时更改2/3/11/20/23，不是同一套原文约定的等价。静止单位姿态反例也排除了旋转导数解释。不能排除作者软件使用不同内部约定，但没有证据确认。

4. **候选是否唯一？** 对上述指定约定与冻结alpha=1.5>1是唯一线性代数解。alpha=1为退化DAE，不能推广显式逆解；未按仿真表现选择分支。A完成后才做B，B通过后才生成机器人候选。

5. **静态和六维恢复是否通过？** 通过。正确静态h=g而非0，derived a=0。三平移/三旋转各±误差同时覆盖单位及非平凡姿态，方向、有限性和正负对称通过；阻尼相对功率负。27项是汇总测试项，不是把24个轴向样本漏成二维。见[数学检查](EQ22_MATH_TESTS.json)、[静态](STATIC_EQUILIBRIUM_AUDIT.json)、[恢复](RESTORING_DIRECTION_AUDIT.json)。

6. **能重构原目标23吗？** 连续源公式可，动态非零速度、旋转、环境wrench、期望加速度及多轴误差均从原23构造加速度、从原2构造contact，再独立检查两式；并检查被动旋转的重力与完整惯量变换。实际代码20组随机对照也通过。冻结1ms implicit-D满足对应离散恒等式，不是瞬时连续23精确实现。真实机器人有限PID更不等于原理想tracking假设；见[TARGET_IMPEDANCE_RECONSTRUCTION](TARGET_IMPEDANCE_RECONSTRUCTION.json)。

7. **控制改动范围？** 只有external_acceleration的s/Cv/g三项。16个非External函数/类AST相同，printed/C0/C1全链首tick逐位相同；参数完整相同仅增版本mode。没有改wrench符号、姿态误差、Internal映射、PID/CLIK、积分或Observer。见[最小差异](CONTROLLER_DIFF_AUDIT.md)。

8. **具备物理执行能力吗？** 具备本次短窗执行能力。2250主物理步全接受，request=applied、无clip，weld有效、状态有限、solver warning0，最大tau11.12235Nm。2250独立重放步全部非计时状态逐位一致。真实计算均值约4.2ms，未取得墙钟1kHz能力。见[安全执行](SAFETY_AND_EXECUTION_AUDIT.md)。

9. **External恢复实际传到载荷吗？** 传到。分量分解和六轴独立方向都通过；相同初态derived对printed在249ms少下沉0.821/0.856mm，EEF、twist、CLIK、tau同时不同。对C1和C0的隔离效果较小，未夸大为强环境扰动恢复验证。总a并非仅弹性贡献，实际载荷也未精确跟随reference；S2末时姿态误差仍增长，不能据此证明渐近稳定。

10. **Internal卸载保留吗？** 保留。C3对C1的250ms JI变化−0.0562%/−0.0637%；S1同derived External下C3对C2 JI降17.668%、FI力RMS降59.03%，同时位置RMSE增25.31%。不是仅用Internal下降判成功。见[完整12D审计](PHYSICAL_INTERNAL_AUDIT.md)。

11. **精度及力矩代价怎样？** 250ms位置RMSE比printed降5.63%/5.80%，S1 JI升0.186%、S2近乎不变；相对C1位置改善仅0.124%/0.495%。1s位置RMSE6.729/6.676mm，S2姿态RMS2.847°、峰4.718°，联合容差比例仅3.1%/3.2%。不宣称任务通过。CLIK最大qdd14.98rad/s²，零积分交接的首tick torque-rate保留；没有为改善这些现象改底层控制。见[31行指标](SHORT_WINDOW_METRICS.csv)、[同窗结果](SHORT_WINDOW_RESULTS.md)。

12. **值得进入下一轮连续验证吗？** 可以把冻结候选提交下一轮有限、原安全下的从0秒连续资格验证，用于回答是否能在原抓取/接管过程中执行；这不是对精度或完整任务成功的肯定。已知S2姿态振荡、位置偏差和计算耗时均需保留；若下一轮真实失效应终止并分类，不再增加公式候选或无限修补。本轮依要求停止，不自动进入连续或36秒。

## 与原论文及C6的边界

这是依据原文动力学与目标阻抗建立的**透明公式恢复适配版**，没有证据确认作者原实验软件采用相同修正，也不能据此否定作者实验。原实验使用两COMAU6关节、锁止滑轨、橡胶抓持纸箱及115s环境任务；当前仍是原动基座、双六轴、0.25kg载荷及刚性weld。C6既有PID一次惯量尺度适配、Euclidean grasp右逆、虚拟共同刚度轴、基座二阶运动学、1ms隐式D/Lie积分保持，均不能冒充原工业实验原样复现。

传感仍是原正式NominalWrenchEstimator/F/T路径，无MuJoCo plant weld反力作为在线wrench。需要保留原Observer边界：其内部静态名义模型会复制完整qpos/qvel、上一控制/外力和eq_active（包括payload状态）以做偏置补偿及约束力矩映射；因此不能说整个测量链完全不依赖负载状态。C7控制器本身不读离线真实payload状态/加速度/未来轨迹；每tick仅读取当前schedule索引，历史Ours只提供合法机械及传感器缓存，不提供控制内部状态。中央两臂1kHz信息结构与Ours100Hz不同，不在本轮进行其性能排名。

数学源、原印刷对照、实际原始数据/native/controller状态、全部参数和源码、信息因果性及完整重放均封存。报告同时披露保护异常：C6实际408文件及181个源/模型快照对应的live文件全部匹配，但可选历史“复件”239条路径缺失，共享工作区无关g1_n3源码也有变化/新增，原因未独立确认。C7未写入这些路径，整体路径保护审计为false，没有把异常写成无条件通过。具体路径及SHA见[保护审计](PROTECTED_FILES_HASH_AUDIT.json)；它与控制器安全/重放分别记录。

复现入口、数据语义、未运行项目见[REPRODUCE](REPRODUCE.md)。
''')
    write('REPRODUCE.md',r'''
# 复现与封存结构

环境：`/home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python`；所有命令加`PYTHONDONTWRITEBYTECODE=1`，避免改动历史源码目录的pycache。ENVIRONMENT.json保留精确Python/库/HEAD；SOURCE_HASHES_FINAL、ARTIFACT_SHA256、ZIP旁的sha256及package_audit分别覆盖源码、内容及压缩包。包保留用户任务原文。

方法：**Caccavale 2008 — Equation-Consistent Adapted Baseline**。根目录PDF保留完整原文，关键公式页图/全文在shared_audit/paper。新源码位于developsuit/caccavale_p7_c7/，最终逐文件快照在source_final/；C6源码也保存在快照，供printed分支直接调用及AST审计。

已执行的严格顺序（模块入口位于项目根）为：

```bash
python -m developsuit.caccavale_p7_c7.derive
python -m developsuit.caccavale_p7_c7.math_tests
python -m developsuit.caccavale_p7_c7.build_candidate
python -m developsuit.caccavale_p7_c7.check_candidate
python -m developsuit.caccavale_p7_c7.run_physical
python -m developsuit.caccavale_p7_c7.replay
python -m developsuit.caccavale_p7_c7.analyze
python -m developsuit.caccavale_p7_c7.plots
python -m developsuit.caccavale_p7_c7.write_reports
```

这是记录实际研究过程，**不要在已封存结果目录重新运行产生物理数据或覆盖冻结记录**。run_physical拒绝覆盖已存在PHYSICAL_RUN_START和分支。候选校验及主物理脚本旧版末尾全路径保护断言曾返回exit1，真实结果已完整写出；原因是可选复件消失，详见POSTPROCESSING_COMPLETION_AUDIT和原日志。新common.verify保留科学输入检查，并如实将全路径保护标为false。未因该异常重跑选择另一结果。

新raw在`short_windows/S1/C3-DERIVED/`、`S2/C3-DERIVED/`、`S1/C2-DERIVED/`；每个目录包括完整trajectory、attempted ticks、initial/10/50/250/1000ms（实际有则保存）和terminal native MjData、controller pickle、Observer辅助状态、参数、命令、safety及stage信息。C2仅250ms，S2 C2未运行。`trajectory_first250ms`是同一原始实例的前缀快照，逐位等于最终trajectory前250行。主分支延长时从未加载该checkpoint，直接延续RAM状态。

历史对照在`historical_C6/`，含原C0/C1/C3及S1 C2实际raw、初态、原控制器初态和对应来源哈希；C6参数/协议/指标等在shared_audit/C6_reference/，完整task_schedule在本包根。旧C6原完整ZIP在入口就不存在；本轮使用其实际目录，408项seal全部匹配，未将摘要复件当作完整native来源。

## 仅用本包重算正式指标，不执行物理仿真

解压完整ZIP后，任选Python环境具备ENVIRONMENT所列依赖：

```bash
PYTHONDONTWRITEBYTECODE=1 /path/to/python /path/to/p7_c7_caccavale_eq22_consistency_recovery_v1/source_final/developsuit/caccavale_p7_c7/recompute_metrics.py --result-dir /path/to/p7_c7_caccavale_eq22_consistency_recovery_v1 --output /tmp/p7_c7_recomputed_metrics.json
```

该入口只从本包raw、原评价函数及原标定重算31行全部正式字段，逐行比对封存指标并核查12D的P_I Fc=FI，参考本次实际输出PORTABLE_METRIC_RECOMPUTATION.json。不需要旧结果目录，不把历史250ms成本与新1s成本混比。数值字段与CSV/JSON一一对应，后处理没有改变原Observer或权重。

## 机械状态及信息因果性

S1 absolute16s、S2 absolute19s。native pickle保留完整MuJoCo状态、qacc_warmstart、sensordata和site缓存，加载后初始化不先mj_forward；首tick原F/T/site/root缓存相位约t−1ms、名义补偿t、独立正式评价scratch t。上一施加力矩只保留传感因果/torque-rate，不作为PID补偿；PID零积分，qr/dqr取当前测量，External/Internal参考按当前名义轨迹初始化。首根加速度FD为0；以后仅由当前/上一local root twist计算。计划器每tick只取当前global_index的pose/twist/acceleration，无未来插值。

controller pickle为了可移植将models置None，重放时重新构造同一Measurements和其名义arm模型并恢复`controller.models=io.bias.arms`。Observer的last_eef_twist及previous_tau在aux保留。`replay.py`独立加载每支初始native/controller，逐步重建，完整持续到各自真实终态；其全部非wall raw、终态native及动态状态逐位相等，不能以仅前10ms相等冒充1秒重放。

解压包也可独立重放全部新增分支，输出写入包外新目录：

```bash
PYTHONDONTWRITEBYTECODE=1 /path/to/python /path/to/p7_c7_caccavale_eq22_consistency_recovery_v1/source_final/developsuit/caccavale_p7_c7/replay_package.py --result-dir /path/to/p7_c7_caccavale_eq22_consistency_recovery_v1 --output-dir /tmp/new_c7_full_replay
```

可选`--max-steps 2`仅核查每支前两步的解包初始化/依赖路径。本次另外实际执行该6步portable smoke并保留PORTABLE_REPLAY_SMOKE.json，它不替代先前完整2250步独立重放，也不作为新增参数试验；主数据2250步、完整重放2250步、portable smoke6步分别计数。

历史机械状态来自冻结任务既有Ours轨迹，属于状态启动资格，不意味着本方法从0秒能到达此状态；没有导入其控制器、PID积分或未来真实运动。原测量模型内部名义补偿所需payload全状态复制边界保持，详见主报告。

## 时间、定义与未运行项目

日志pre-step，样本[0,Nms)最后是(N−1)ms，checkpoint在N次原1ms积分后；真实姿态误差为SO(3)旋转向量，角速度使用twist，wrench始终[力,矩]。F_contact/FI为正式fresh物体轴、实际EEF点；控制Internal是缓存EEF/world轴，不混为一个信号。连续raw_a、执行implicit_a、离散残差同时存在，后者不代表瞬时连续式23或真实闭环完全成立。

未运行：S2 C2-derived、任意C0/C1/printed1秒、从0秒连续到17秒、正式36秒、Disturbance/恢复、种子群体成功率、真实网络延迟和墙钟1kHz实时实验。不得在表内以0或预期值填充。主数据2250物理步，另2250重放验证步，参数候选只有1，未做性能扫参。
''')
    write_json(OUT/'QUALIFICATION_DECISION.json',dict(recorded_at=now(),
        method_name='Caccavale 2008 — Equation-Consistent Adapted Baseline',
        qualification='CACCAVALE-EQ22-CONSISTENT + SHORT-WINDOW-READY',
        performance='CACCAVALE-EQ22-MATH-VALIDATED + PERFORMANCE-LIMITED',
        unique_source_candidate=True,independent_math_pass=True,only_external_changed=True,
        both_C3_250ms_and1s_safe=True,physical_restoring_contribution_and_execution_verified=True,
        Internal_mechanism_retained=True,full_replay_pass=True,continuous_severe_saturation=False,
        task_3mm_2deg_pass=False,original_author_software_reproduction_confirmed=False,
        continuous_stability_proved=False,real_time_1kHz_verified=False,
        protected_scientific_inputs_match=True,whole_entry_path_protection_pass=False,
        new_parameter_candidates=1,new_main_physical_steps=2250,replay_validation_steps=2250,
        recommended_next='frozen performance-limited candidate may undergo a separately authorized from-zero continuous qualification; no additional formula variants',
        from_zero_17s_executed=False,formal36s_executed=False,one_second_matched_old_baselines='NOT RUN'))
    verify();print('Wrote Chinese C7 reports and qualification decision')


if __name__=='__main__':main()
