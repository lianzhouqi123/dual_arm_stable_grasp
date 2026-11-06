"""Chinese scientific report and the fifteen requested research answers."""
import json
import shutil
import numpy as np
from developsuit.p4_s3b.common import write
from .run import ROOT,STATES,ROUND1,sha


def table(headers,rows):
    return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join('---' for _ in headers)+'|',*['|'+'|'.join(map(str,r))+'|' for r in rows]])


def pct(a,b,key='JI'):return 100*(a[key]/b[key]-1)


def report(out,r,full,held,choice):
    (out/'JOINT_PARAMETER_DEFINITION.md').write_text('''# 三参数联合定义

theta=(force_feedback_gain_multiplier,relative_position_gain_multiplier,relative_velocity_gain_multiplier)，均为有限正数，六个轴统一倍率，基准theta0=(1,1,1)。

导纳动力学唯一受力表达式：force=gamma*g_F*p.input_sign*residual。仅在1kHz RK4积分的力输入处加入g_F，不缩放残差/Observer/Primary目标，不改变input_sign、M/D/K0、非线性势能、d10或速度限值。gamma仍是原生命周期系数，R1关闭时原流程将其置1；独立测试还检查gamma=.23/.37时语义保持。

REF1唯一反馈表达式：velocity_feedback=k_D*(2omega0)*error_dot；position_feedback=k_P*(omega0²)*error；feedback=velocity_feedback+position_feedback，omega0=2pi*2.5。完整命令保留原reference acceleration前馈，随后仍按原SE(3)运动jet、100Hz二阶reference/一阶actual预测、H_C剔除、1kHz J#/Mqq与原RBF执行。

实现是对原FastFullBandCore.observe和A7 RelativeReference.sample各一处赋值作私有AST特化，另加入两个反馈分量日志；原RK4、限位/安全、点运输、预测和执行代码直接复用，未复制整套控制器，未修改任何生产符号。EFFECTIVE_KERNELS.json保存实际原始/生效函数体，所有源码可逐行复核。

4项必要单元测试通过。C0从零完整36000步重放，27500个协作控制点的机械/Observer/导纳/qdd/力矩与A7复用的原REF1逐位一致。SAME_STATE_PARAMETER_ORTHOGONALITY还用第一tick实际数据验证Primary Common wrench、残差及nominal qdd不受直接参数改动，P/D与力输入独立。

原REF1缺少完整18/28秒快照，本轮C0重放保存了18/20/28/30秒完整MjData、reaching、RBF、Observer、导纳及REF1 epoch/ref/actual/packet。全部短窗从C0原生历史18/28秒开始。改变参数前保留x/v/a、上一采样last_input和REF1缓存；按原顺序在当前tick积分后发新的100Hz packet。首tick RK4仍从上一真实输入平滑到新倍率端点，没有重置或未来参考。

选择规则预先写入PREREGISTRATION：以L=0.5*(JI_C/C0_C+JI_D/C0_D)为主；安全完整2s且所有样本在3mm/2deg内为可选条件；L距离最小值5e-4内优先两场景均改善且Common跟踪稳定者。torque-rate不参与排序，也没有新软门槛。C0不是各高低水平的严格算术中点，因子效应仅描述8个角点。
''')
    short_rows=[]
    for name,v in r.items():
        if v['L'] is None:continue
        c,d=(v['states'][s] for s in STATES)
        short_rows.append((name,'/'.join(map(str,v['theta'])),f'{v["L"]:.8f}',f'{100*(c["ratio"]-1):+.4f}%',f'{100*(d["ratio"]-1):+.4f}%',
            f'{1000*c["metrics"]["position_RMSE_m"]:.5f}/{1000*d["metrics"]["position_RMSE_m"]:.5f}',
            f'{np.rad2deg(c["metrics"]["orientation_RMSE_rad"]):.5f}/{np.rad2deg(d["metrics"]["orientation_RMSE_rad"]):.5f}',v['eligible']))
    short_table=table(['配置','gF/kP/kD','L','Circle JI变化','Disturbance JI变化','位置RMSE C/D mm','姿态RMSE C/D deg','完整且达标'],short_rows)
    best_name,best=choice if choice else ('C0',r['C0'])
    round1_best=min(((n,r[n]) for n in ROUND1 if n in r and r[n]['eligible']),key=lambda a:a[1]['L'])
    combined=[]
    for method,phases in full.items():
        for phase in ('active','Circle','Disturbance','Recovery'):
            m=phases[phase]
            if not m.get('samples'):continue
            c0=full['C0'][phase];g1=full['G1_ONLY'][phase]
            combined.append((phase,method,f'{m["JI"]:.8f}',f'{pct(m,c0):+.4f}%',f'{pct(m,g1):+.4f}%',
                f'{m["internal_force_RMS_N"]:.6f}/{m["internal_moment_RMS_Nm"]:.6f}',
                f'{1000*m["position_RMSE_m"]:.6f}',f'{np.rad2deg(m["orientation_RMSE_rad"]):.6f}',
                f'{m["torque_rate_RMS_Nm_s"]:.6f}',f'{100*m["joint_tolerance_fraction"]:.3f}%'))
    full_table=table(['阶段','方案','JI','相对C0','相对G1-only','Force/Moment RMS','位置RMSE mm','姿态RMSE deg','rate RMS Nm/s','联合容差'],combined)
    if 'OPTIMIZED' in full:
        (out/'FULL36_REPORT_zh.md').write_text('# 冻结唯一候选的从零36秒\n\n'+full_table+'''

G1-only只读复用A7正确映射、d10、相同Observer的从零完整任务；C0本轮重放与原REF1逐位一致；优化版从原0秒重新执行预抓取，8.5秒起固定三个倍率，无短窗拼接或中途调参。全部接触评价沿用完成样本约1ms滞后，weld仅离线交叉检查。

选择先依据短窗L，整程结果独立呈现，不能把短窗百分比当作完整任务改善。Rate和峰值不作为本轮选择/淘汰项，原80Nm、actuator、finite、RBF abort、weld和solver保护均未放松。

![完整任务累计JI](figures/full36_cumulative_JI.png)
''')
    held_rows=[]
    for method,phases in held.items():
        for phase in ('active','Circle','Disturbance','Recovery'):
            m=phases[phase]
            if not m.get('samples'):continue
            held_rows.append((phase,method,f'{m["JI"]:.8f}',f'{pct(m,held["C0"][phase]):+.4f}%' if 'C0' in held else 'N/A',
                              f'{1000*m["position_RMSE_m"]:.6f}',f'{np.rad2deg(m["orientation_RMSE_rad"]):.6f}'))
    held_table=table(['阶段','方案','JI','相对同工况C0','位置RMSE mm','姿态RMSE deg'],held_rows)
    if held:
        (out/'HELDOUT_REPORT_zh.md').write_text('''# 未用于调参的固定外扰验证

在第一轮之前预先确定：原被动基座正弦扰动幅度乘1.25，原noise burst的种子/幅度保持；只改变物理mount_reference，物体Common轨迹不改。G1-only、C0与优化theta均从0秒各连续36秒，参数冻结，没有根据该数据改参数。重点看被改变的26–32秒Disturbance及Recovery，Circle在扰动之前不作为独立泛化证据。

'''+held_table+'''

这是单一幅度条件检验，保留同一burst不是新随机种子试验；不宣称覆盖模型失配或所有扰动。前26秒同方法应与名义运行一致，原始schedule/完整预抓取/原生初态均保存以供核对。
''')
    mechanism_rows=[]
    for name,v in r.items():
        for state,p in v['states'].items():
            if not p.get('samples'):continue
            m=p['mechanism'];physical=p['metrics']
            mechanism_rows.append((name,state,f'{m["virtual_translation_RMS_m"]*1e6:.5g}',f'{m["virtual_rotation_RMS_rad"]*1000:.5g}',
                f'{m["relative_reference_rotation_RMS_rad"]*1000:.5g}',f'{m["relative_error_rotation_RMS_rad"]*1000:.5g}',
                f'{m["nonlinear_edge_fraction"]:.5g}',f'{physical["JI"]:.7g}'))
    (out/'ADMITTANCE_REF1_MECHANISM.md').write_text('# 导纳幅值、Relative执行与物理卸载\n\n'+table(
        ['配置','场景','虚拟平移RMS um','虚拟转动RMS mrad','Relative转动ref RMS mrad','转动error RMS mrad','非线性边缘占比','JI'],mechanism_rows)+'''

每tick保存不变的Contact Residual、gamma、倍率前后受力、hf x/v/a、非线性恢复、限位/边缘；REF1保存reference jet、actual预测、位置/速度误差、前馈、独立P/D分量、完整命令、投影前/后修正及qdd/self/RBF。gF=1.4不等于位移必为原来的1.4倍：恢复非线性、边界与闭环残差也会变化。

同gF条件下只改变P/D仍能大幅改变JI，而力驱动参考并不需要同比变化，这支持下游执行匹配的作用；同P/D提高gF又改变参考和物理JI。不能将最终收益唯一分配为“更大位移”和“更高执行效率”：完整闭环下Primary误差、RBF及Contact Residual历史同时分离。全因子主效应/交互是此有限任务的经验对比，不是真实约束动力学模型。

100Hz预测/重锚定和H_C剔除均保持原结构；目标Common增量为0不保证真实Common wrench严格不变。六轴Common误差与完整Physical Common wrench误差均在统一JSON中保留。
''')
    if 'C13' in r:
        with (out/'ADMITTANCE_REF1_MECHANISM.md').open('a') as stream:
            for state in STATES:
                a=r['C13']['states'][state]['mechanism'];b=r['C0']['states'][state]['mechanism']
                stream.write(f'\n{state}：C13相对C0，虚拟转动RMS增加{100*(a["virtual_rotation_RMS_rad"]/b["virtual_rotation_RMS_rad"]-1):.4f}%，Relative转动参考RMS增加{100*(a["relative_reference_rotation_RMS_rad"]/b["relative_reference_rotation_RMS_rad"]-1):.4f}%；非线性边缘占比{100*a["nonlinear_edge_fraction"]:.4f}%。参考增大与实际JI下降不是同一数量，不能据此声称位移—内力线性转换。\n')
    if 'OPTIMIZED' in full:
        with (out/'FULL36_REPORT_zh.md').open('a') as stream:
            stream.write('\n执行成本完整保留，未用来排序或淘汰。优化相对C0的torque-rate RMS变化：\n\n')
            for phase in ('active','Circle','Disturbance','Recovery'):
                a=full['OPTIMIZED'][phase];b=full['C0'][phase]
                stream.write(f'- {phase}：{pct(a,b,"torque_rate_RMS_Nm_s"):+.5f}%，rate峰值{a["torque_rate_peak_Nm_s"]:.6f}Nm/s（C0为{b["torque_rate_peak_Nm_s"]:.6f}）。\n')
    from .conclude import conclude
    conclude(out,r,full,held,best_name,best,round1_best,short_table,full_table,held_table)
    paths={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'developsuit/p8_a8').glob('*.py')}
    for path in paths:
        dest=out/'analysis_source_snapshot'/path;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/path,dest)
    write(out/'FINAL_ANALYSIS_SOURCE_HASHES.json',paths)
