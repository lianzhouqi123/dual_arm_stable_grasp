"""Conditional causal conclusions, with force/moment and execution tradeoffs."""
import json
import numpy as np
from developsuit.p4_s3b.common import write
from developsuit.p8_a3.run import FORCE,MOMENT
from .run import ROOT,STATES
from .report import table


def interpret(out,lm,fc,pm,pc,pairs,mech,summaries,long_table,port_text):
    force_lines=[];feedback_lines=[];cost_rows=[]
    for state in STATES:
        q=pairs[state]
        force_lines.append(f'{state}：FULL相对ZERO的JI变化{q["V1_vs_V2"]["change_percent"]["JI"]:+.5f}%；'
            f'仅前馈相对负对照{q["V3_vs_V4"]["change_percent"]["JI"]:+.5f}%。V3相对V0为{pc[state+"/V3"]["V0"]["change_percent"]["JI"]:+.5f}%。')
        feedback_lines.append(f'{state}：ZERO相对V4的JI变化{q["V2_vs_V4"]["change_percent"]["JI"]:+.5f}%；'
            f'FULL相对FF-only为{q["V1_vs_V3"]["change_percent"]["JI"]:+.5f}%。')
        for name in ('V0','V1','V2','V3','V4'):
            m=pm[state+'/'+name]
            cost_rows.append((state,name,f'{m["torque_RMS_Nm"]:.6g}',f'{m["torque_rate_RMS_Nm_s"]:.6g}',
                f'{m["torque_rate_peak_Nm_s"]:.6g}',f'{m["relative_interface_tau_RMS_Nm"]:.6g}',f'{m["RBF_tau_RMS_Nm"]:.6g}'))
    zero_rows=[]
    for phase in ('active','Circle','Disturbance','Recovery'):
        x=fc[phase]
        if 'V2_NATIVE' not in x:continue
        zero_rows.append((phase,f'{x["V0"]["JI"]:.8f}',f'{x["V1"]["JI"]:.8f}',f'{x["V2_NATIVE"]["JI"]:.8f}',
            f'{x.get("V2_vs_V0_percent",{}).get("JI",float("nan")):+.5f}%',f'{x.get("V1_vs_V2_percent",{}).get("JI",float("nan")):+.5f}%'))
    zero_table=table(['阶段','G1-only JI','FULL JI','native ZERO JI','ZERO相对G1','FULL相对ZERO'],zero_rows)
    (out/'REF1_FORCE_DEPENDENCE_ANALYSIS.md').write_text('''# 力驱动参考的条件贡献

'''+ '\n\n'.join(force_lines)+ '\n\n'+zero_table+'''

短窗为同一G1-only状态上的PORT_INTERVENTION；原生ZERO则从0秒重新预抓取，8.5秒后持续阻断REF1参考端口，所有上游Observer、接触残差和导纳节点仍运行。不是无接触力信息的整个控制器。

FULL相对ZERO在两短窗及原生Circle/Disturbance均降低完整12D JI。正常力参考对完整性能和跨场景一致性有贡献，但**不是全部收益都依赖力参考**：零参考仍保留Circle卸载及部分整程收益。不能把native ZERO的剩余收益归给被阻断的接触残差导纳参考。

仅前馈V3在Circle与Disturbance都未优于原独立执行V0，而且接近零增量V4：相对V4的JI变化一窗略好、一窗略差。力参考加速度单独不足；正常参考与Relative位置/速度误差伺服的组合才在这些工况下产生完整效果。

原生ZERO是本轮唯一延长实验，选择理由在NATIVE_ZERO_SELECTION.json；未对FF/V4扩展36秒，也未为任何结果修改参数。持续策略的比较是长期机制证据，不用不同历史的短窗冒充。
''')
    (out/'REF1_RELATIVE_FEEDBACK_ANALYSIS.md').write_text('''# 实际Relative反馈的独立作用

'''+ '\n\n'.join(feedback_lines)+'''

V2与V4均阻断ref的全部位置/速度/加速度，区别只有actual Relative误差伺服，因此V2−V4是实际状态反馈的条件因果比较。它在两窗降低JI，证明不依赖力参考的执行作用真实存在；V2相对原G1-only却仅在Circle有益，说明独立作用不等于跨工况优于原柔顺接口。

V1与V3的区别是整个Kd(ref_dot−act_dot)+Kp(ref−act)，同时含参考恢复和实际状态项。因此不能把其收益全部归为actual传感器反馈；它识别的是正常力参考下完整Relative误差伺服的贡献。FULL相对FF-only明显更好，支持这种有限反馈在当前工况下有用。

名义COM中的actual log差对共同刚体运动为0；weld仍有数值/物理顺从与本地估计、100Hz预测误差，反馈会通过关节惯量执行改变约束反力。不能把该控制称为直接测量或闭环控制完整Physical Internal，也不能声称零参考必然零力矩。V4关闭两端后a_correction、qdd−qdd_nominal、tau_self−tau_nominal严格为0；原RBF学习残差力矩仍可非零。

MECHANISM_METRICS分别给出reference restoring、actual-state feedback、feedforward与总feedback的轴RMS；原始jet和packet、误差、投影前后修正、实际qdd/RBF/torque完整保留。四种闭环的机械历史会随干预分离，积分差不能线性叠加成收益分摊。
''')
    with (out/'REF1_RELATIVE_FEEDBACK_ANALYSIS.md').open('a') as stream:
        stream.write('\n离线用每tick两臂已记录的各自当前状态，重算同一定义下的fresh Relative jet，与在线100Hz actual预测比较；这些新鲜邻臂状态从未用于在线控制。\n\n')
        for state in STATES:
            audit=mech[state+'/V2']['actual_state_prediction_audit'];blocks=audit['physical_unit_blocks']
            stream.write(f'{state}：同步点prediction−current峰值{audit["sync_current_prediction_peak"]:.6g}；预测造成的伺服差相对在线伺服范数，平移{100*blocks["translation"]["difference_over_predicted_norm"]:.4f}%、转动{100*blocks["rotation"]["difference_over_predicted_norm"]:.4f}%。\n\n')
        stream.write('因此在线伺服不全由预测误差产生，但预测影响非零。actual jet也含名义抓点校准偏差、weld有限顺从及估计误差；均值/标准差与RMS分开保存。没有另跑预测器干预，不能把JI收益在真实Relative运动、名义零点偏差与预测/执行历史之间唯一分摊。准确定位是对因果重建Relative状态的有限伺服，而不是理想无误差相对约束反馈。\n')
    trade_rows=[];cost36=[]
    for phase in ('active','Circle','Disturbance','Recovery'):
        a,b=lm['V0'][phase],lm['V1'][phase]
        fa=np.asarray(a['JI_per_component'])[FORCE].sum();fb=np.asarray(b['JI_per_component'])[FORCE].sum()
        ma=np.asarray(a['JI_per_component'])[MOMENT].sum();mb=np.asarray(b['JI_per_component'])[MOMENT].sum()
        trade_rows.append((phase,f'{fa:.7g}',f'{fb:.7g}',f'{ma:.7g}',f'{mb:.7g}',
            f'{1000*a["position_RMSE_m"]:.6g}→{1000*b["position_RMSE_m"]:.6g}',
            f'{np.rad2deg(a["orientation_RMSE_rad"]):.6g}→{np.rad2deg(b["orientation_RMSE_rad"]):.6g}'))
        cost36.append((phase,f'{a["torque_rate_RMS_Nm_s"]:.6g}',f'{b["torque_rate_RMS_Nm_s"]:.6g}',
            f'{fc[phase]["change_percent"]["torque_rate_RMS_Nm_s"]:+.5f}%',
            f'{a["torque_rate_peak_Nm_s"]:.6g}',f'{b["torque_rate_peak_Nm_s"]:.6g}'))
    (out/'COMMON_INTERNAL_TRADEOFF.md').write_text('# Common/Internal权衡\n\n'+table(
        ['阶段','V0力方向代价','V1力方向代价','V0矩方向代价','V1矩方向代价','位置RMSE mm V0→V1','姿态RMSE deg V0→V1'],trade_rows)+'''

整程收益主要来自Moment，Force RMS略增加；三轴及两臂完整12D贡献和峰值见FULL36_METRICS/PHYSICAL_INTERNAL_METRICS。不能以总JI下降描述为所有力方向都改善。

H_C投影后目标Common加速度增量严格为0，但逆Jacobian、Mqq、RBF、被动基座与刚性闭链动力学使真实Common wrench仍会变化。全部native与短窗都满足3mm/2deg；详细位置、姿态六轴RMSE/峰值与Observer Physical Common wrench误差均保留。Disturbance姿态RMSE略升、Recovery位置和姿态相对增幅也存在，绝对量均小但不隐藏。

原schedule的lift仍省略速度/加速度前馈，交接和phase切换也保留原跳变；本轮不借生产G1修复改轨迹或平滑执行，不把这些成本归为新发现的映射问题。
''')
    (out/'TORQUE_COST_COMPARISON.md').write_text('# 执行成本\n\n'+table(
        ['阶段','V0 rate RMS','FULL rate RMS','变化','V0 rate peak','FULL rate peak'],cost36)+'\n\n'+table(
        ['短窗','模式','tau RMS Nm','rate RMS Nm/s','rate peak Nm/s','接口self增量 RMS Nm','RBF tau RMS Nm'],cost_rows)+'''

Circle和Disturbance的rate变化方向不同；整程平均下降不代表每个阶段下降。Recovery rate RMS与峰值增加，原始交接/phase突变未限幅。所有requested、ctrl、actual actuator和qfrc逐tick一致，原80Nm规则通过不等于rate峰值已经最优。

在Circle，V4严格零新增执行仍有与其他REF模式近似的rate下降，但JI反而高于V0；故大部分rate下降不能单独归功于力驱动卸载或actual Relative伺服，而与撤掉原独立导纳执行端口的结构变化有关。FULL再相对V4以相近rate显著降低JI，才说明新执行作用的物理价值。

MECHANISM_METRICS还列100Hz同步/非同步tick的rate RMS，供区分packet重锚定和持续动作；本轮未改变A6的Taylor预测或引入结果后滤波。
''')
    f=fc['active'];zero=f.get('V2_NATIVE',{})
    answers=[
        '1. 是。生产rigid_grasp_acceleration直接使用COM半径；普通RBFV3Controller与FixedShapePrimary私有绑定均验证，并各真实运行100ms默认d0入口。',
        '2. 是。A7控制路径不导入A6 control.py，不安装G1 patch.dict，不含G0或enable_g1参数。REF1关闭后仍用同一个生产G1。',
        '3. 是。解析/有限差分和COM重合退化测试通过；55000个旧实际映射输入在普通、优化、新旧正确公式三者之间峰差均为0。',
        f'4. 是。G1-only从0秒连续36000步，协作窗JI={lm["V0"]["active"]["JI"]:.8f}；原安全通过，完整18/28秒状态用于本轮匹配消融。',
        f'5. 完整协作窗JI由{f["V0"]["JI"]:.8f}降至{f["V1"]["JI"]:.8f}，变化{f["change_percent"]["JI"]:+.5f}%；Circle/Disturbance/Recovery分别{fc["Circle"]["change_percent"]["JI"]:+.5f}%/{fc["Disturbance"]["change_percent"]["JI"]:+.5f}%/{fc["Recovery"]["change_percent"]["JI"]:+.5f}%。',
        f'6. 主要来自Internal Moment：整程矩RMS变化{f["change_percent"]["internal_moment_RMS_Nm"]:+.5f}%，力RMS变化{f["change_percent"]["internal_force_RMS_N"]:+.5f}%；完整加权方向代价单独保存。',
        f'7. 整程位置RMSE {1000*f["V0"]["position_RMSE_m"]:.6f}→{1000*f["V1"]["position_RMSE_m"]:.6f}mm，姿态{np.rad2deg(f["V0"]["orientation_RMSE_rad"]):.6f}→{np.rad2deg(f["V1"]["orientation_RMSE_rad"]):.6f}deg；rate RMS {f["V0"]["torque_rate_RMS_Nm_s"]:.6f}→{f["V1"]["torque_rate_RMS_Nm_s"]:.6f}Nm/s。全部样本在容差内，分阶段权衡仍存在。',
        '8. 完整收益和跨场景一致性依赖正常力驱动参考的附加贡献，但不是全部收益都依赖它。FULL优于ZERO，而ZERO仍有Circle及部分整程收益。原生ZERO对照进一步排除了仅凭端口短窗外推长期的歧义。',
        '9. 是。V2实际反馈非零，V2−V4在两窗均降低JI；ZERO模式正常运行导纳但严格阻断全部ref jet，不将该收益归给上游力参考。',
        '10. 有条件独立收益：零参考下actual-state伺服相对V4有益；相对原V0则Circle改善、Disturbance略恶化。正常参考下FULL优于FF，但这包含参考恢复和actual反馈整体，不能全部归给actual项。',
        '11. 在本轮不够。FF-only相对V0两窗均恶化，且与V4很接近；仅参考加速度不是FULL收益的主要解释。',
        '12. 是。V4的ref jet、feedback、投影前/后correction、qdd−nominal qdd、self−nominal self均严格为0；RBF消费nominal qdd，未关闭其原学习残差力矩。',
        f'13. 存在权衡：整程rate RMS变化{f["change_percent"]["torque_rate_RMS_Nm_s"]:+.5f}%，但Disturbance {fc["Disturbance"]["change_percent"]["torque_rate_RMS_Nm_s"]:+.5f}%、Recovery {fc["Recovery"]["change_percent"]["torque_rate_RMS_Nm_s"]:+.5f}%；Force略升及部分Common六轴误差变化均保留。目标H_C增量为0不保证物理Common不变。',
        '14. 更接近力驱动柔顺参考与有限Relative误差伺服的组合：actual伺服有独立作用，参考位置/速度恢复带来额外且跨场景一致的卸载，纯加速度前馈弱。它不是直接完整Physical Internal闭环，也不是简单引用顺序重排。',
        '15. 值得进入下一轮有边界、由机制指导的REF1参数研究：分别辨别参考恢复与actual-state项的作用，约束Force、Common精度及分阶段rate成本；不做无依据全局扫参。本轮没有调任何增益，REF1仍实验开关，生产仅默认G1和原d0独立柔顺执行。'
    ]
    if zero:
        native_note=f'持续ZERO原生协作窗JI={zero["JI"]:.8f}，相对G1-only {f["V2_vs_V0_percent"]["JI"]:+.5f}%；FULL相对该ZERO {f["V1_vs_V2_percent"]["JI"]:+.5f}%。ZERO在Disturbance相对G1-only {fc["Disturbance"]["V2_vs_V0_percent"]["JI"]:+.5f}%，不具备FULL的同向跨场景表现。'
    else:native_note='原生ZERO未完成，长期依赖性结论仅限已观察相同前缀。'
    text='''# P8-A7：G1生产修复与REF1机制消融

**G1已成为普通/优化Primary正式默认实现；REF1仍为实验开关，生产d0和原独立导纳执行未替换。**

公平完整36秒对照支持REF1带来适度收益；消融支持“力驱动参考＋有限Relative误差伺服”的组合机制。actual Relative伺服能独立改变闭链反力，单独参考加速度不足以替代完整结构。收益主要在Internal Moment，Force与部分阶段执行成本仍有权衡。

[生产修复](G1_PRODUCTION_FIX.md) · [默认入口验证](G1_DEFAULT_ENTRY_TESTS.md) · [完整36秒对照](REF1_FULL36_COMPARISON.md) · [消融定义](REF1_ABLATION_DEFINITIONS.md) · [消融CSV](REF1_ABLATION_RESULTS.csv) · [力参考归因](REF1_FORCE_DEPENDENCE_ANALYSIS.md) · [Relative反馈](REF1_RELATIVE_FEEDBACK_ANALYSIS.md) · [执行成本](TORQUE_COST_COMPARISON.md)

'''+ '\n\n'.join(answers)+'\n\n'+native_note+'\n\n'+port_text+'''

![匹配消融累计JI](figures/port_cumulative_JI.png)

所有10条短窗来自本轮G1-only正确历史的完整18/28秒状态，非A6旧G0/H0历史；所以不能把A6的短窗百分比当作本轮相同起点数据。native FULL按模型/初态/参数/Observer/扰动/时钟与数值等价核对复用A6，只读不重跑。另执行一条native ZERO澄清持续策略归因，没有扩展FF/V4、没有参数救援。

全部比较由同一冻结Observer完整12D W指标脚本重算，weld仅离线交叉检查。Observer完成样本相位沿用原约1ms滞后；抓持激活的首点也保留，未额外物理推进来补末点。原80Nm、真实actuator限制、RBF abort、finite、weld、solver保护均保留，无0.5Nm研究门槛，3mm/2deg仅作性能评价。
'''
    (out/'REPORT_zh.md').write_text(text)
    write(out/'RESEARCH_DECISION.json',dict(production_mapping='G1 default, no switch',production_d0_unchanged=True,
        REF1_production_replacement=False,mechanism='force-driven reference and finite Relative-error servo have complementary conditional effects; acceleration-only weak',
        independent_actual_state_feedback_effect=True,all_benefit_requires_force_reference=False,
        full_cross_scenario_benefit_includes_force_reference=True,worth_next_bounded_mechanism_based_REF1_optimization=True,
        gain_search_this_round=False,full36_JI_change_percent=f['change_percent']['JI'],
        next_stage='Separate reference-restoring and actual-state feedback effects with Force/Common/rate constraints; no blind M/D/tolerance scans'))
    (out/'REPRODUCE.md').write_text('''# 复现

Python：mujoco_warp_rl；当前MuJoCo3.11.0。先应用G1_PRODUCTION_PATCH.diff中的正式源码修复；新生产入口不需要G1开关。历史G0重放应使用旧归档source_snapshot，不能用已修复的生产函数冒充旧G0。

```bash
mkdir -p /tmp/p8_a7_reproduction
cp -r results/p8_a7_g1_production_fix_ref1_mechanism_ablation_v1/production_before /tmp/p8_a7_reproduction/
cp results/p8_a7_g1_production_fix_ref1_mechanism_ablation_v1/HISTORICAL_READ_ONLY_HASHES.json /tmp/p8_a7_reproduction/
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python -m developsuit.p8_a7.tests
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python -m developsuit.p8_a7.run baseline --out /tmp/p8_a7_reproduction
OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python -m developsuit.p8_a7.compare --out /tmp/p8_a7_reproduction
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python -m developsuit.p8_a7.run matched --out /tmp/p8_a7_reproduction
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python -m developsuit.p8_a7.run native-zero --out /tmp/p8_a7_reproduction
```

独立复现时out目录应先创建，并提供本轮production_before副本；实体分支目录必须不存在，避免覆盖/重试。compare.qualify可传对应Path输出目录。source_record在baseline保存实际执行源码，source_snapshot保留运行版本；analysis_source_snapshot保留最终离线分析。

从零baseline保存18/28秒checkpoints；matched加载它们全部原生状态和历史，而非只q/dq。REF1新状态在首个合法当前epoch初始化。本轮按NATIVE_ZERO_SELECTION理由执行了唯一一条native-zero；复现完整交付也执行上面的这条命令，8.5秒起一直ZERO，无参数变化，不扩展FF或V4。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python -m developsuit.p8_a7.run analyze --out /tmp/p8_a7_reproduction
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python -m developsuit.p8_a7.validate --out /tmp/p8_a7_reproduction
```

最后两条只读RAW重算/验证，不推进MuJoCo。旧A5/A6历史受HISTORICAL_READ_ONLY_HASHES保护，本轮只写A7目录。compare曾在首次读取burst的RNG对象元数据时因allow_pickle默认False停止；修正为仅对可信本地归档元数据加载后完成比对，未因此重跑任何物理分支。
''')
