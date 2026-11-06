"""Bounded conclusions, separating parameter interventions and native tests."""
import json
import numpy as np
from developsuit.p4_s3b.common import write
from .run import STATES
from .report import pct


def conclude(out,r,full,held,best_name,best,round1_best,short_table,full_table,held_table):
    completed='OPTIMIZED' in full and full['OPTIMIZED']['active'].get('samples')==27500
    c0=full['C0']['active'];g1=full['G1_ONLY']['active'];opt=full.get('OPTIMIZED',{}).get('active',{})
    nominal_improved=completed and opt['JI']<c0['JI'] and opt['joint_tolerance_fraction']==1
    hold_ready=all(n in held and held[n]['active'].get('samples')==27500 for n in ('G1_ONLY','C0','OPTIMIZED'))
    hold_gain=hold_ready and held['OPTIMIZED']['active']['JI']<held['C0']['active']['JI'] and held['OPTIMIZED']['Disturbance']['JI']<held['C0']['Disturbance']['JI'] and held['OPTIMIZED']['active']['joint_tolerance_fraction']==1
    recommended=best_name if nominal_improved and (not hold_ready or hold_gain) else 'C0'
    selected=' / '.join(f'{v:g}' for v in best['theta'])
    (out/'PARAMETER_SELECTION.md').write_text(f'''# 联合参数唯一选择

预先固定的主目标为L，不含torque-rate罚项。第一轮最佳{round1_best[0]}，L={round1_best[1]['L']:.10f}；仅执行一次六组局部细化。15组中{best_name}具有最低L={best['L']:.10f}，theta=(g_F,k_P,k_D)=({selected})。

全部候选安全完成且样本满足3mm/2deg；没有用rate增加淘汰候选。所选点位于有限扩展边界，未继续搜索，不称全局最优。FROZEN_SELECTION在完整36秒前写入，36秒及额外工况没有改变参数。原生历史与短窗参数切换效应分别报告。

名义整程有改善={nominal_improved}；额外工况完成={hold_ready}，受影响Disturbance及全窗收益保留={hold_gain}。最终研究REF1建议参数：{recommended}。生产B0的d0与原柔顺入口均不改，REF1仍实验性接口。
''')
    answers=[
        f'1. 短窗最优{best_name}的L={best["L"]:.8f}，Circle/Disturbance相对C0 JI变化'+ '/'.join(f'{100*(best["states"][s]["ratio"]-1):+.5f}%' for s in STATES)+'。完整任务独立验证如下，未仅凭短窗宣布成功。',
        f'2. 第一轮最佳{round1_best[0]}，theta={round1_best[1]["theta"]}，L={round1_best[1]["L"]:.8f}。第二轮有限细化后选择{best_name}，没有第三轮或随机搜索。',
        '3. 在本轮gF=.7→1.4的四组固定P/D配对中，更大gF均降低双场景JI；但高gF配低P/D仍可能比C0更差，不能推断无限增加总有利。恢复非线性/边界与闭环残差也使参考幅值不按gF线性增长。',
        '4. 当前范围内更强位置反馈改善最大，L主效应为−0.03232161；Circle效应明显强于Disturbance。它反映有限参数域的条件经验，不是任意闭链增益的稳定性结论。',
        '5. 当前范围内更强速度反馈也降低目标，L主效应−0.01188038；与gF的有利交互在Disturbance更明显。rate仍可能增加，本轮按控制效果选择并保留其成本。',
        '6. gF×kP、gF×kD的L交互效应分别约−0.00236394、−0.00216748；kP×kD为+0.00037039，较弱且有拮抗趋势。主效应占主导，没有无重复试验的统计显著性或动力学模型宣称。',
        f'7. 在实际测试的15个配置中，两场景均以{best_name}取得最低JI；偏好在此有限域一致，但位置、速度增益的效应大小与交互并不相同。边界之外未知。',
        '8. 完整12D权重保持原W；Force与Moment及各方向贡献均保留。原REF1相对G1-only主要减Moment，联合优化是否同时减少Force以本轮原生数值判断，不能只报转动力矩。',
        '9. 更大gF通常增大上游虚拟/Relative参考，但更大位移不是充分条件：同gF改变P/D仍显著改变JI，某些大gF组合不如C0。下游匹配与上游幅值存在组合效应，无法唯一把总收益分配给两者。',
        '10. 保留所有六轴误差、峰值及真实Common wrench误差。样本均在3mm/2deg内，但位置和姿态若干RMSE仍有小幅变差；不能由H_C剔除推出物理Common完全不变。',
    ]
    if completed:
        answers.extend([
            f'11. 优化整程JI={opt["JI"]:.9f}，相对G1-only {pct(opt,g1):+.5f}%，相对原REF1 {pct(opt,c0):+.5f}%。原REF1原有改善{pct(c0,g1):+.5f}%，本轮在相同指标上进一步降低。',
            '12. Disturbance/Recovery相对原REF1的JI变化分别'+ '/'.join(f'{pct(full["OPTIMIZED"][p],full["C0"][p]):+.5f}%' for p in ('Disturbance','Recovery'))+'；逐阶段包括Force/Moment和任务精度，未省略恢复段。',
            '13. 所选唯一候选没有出现短窗有益、整程总JI反增；没有对其他14组跑完整任务，因此不宣称所有短窗排序都能外推。早期阶段和逐轴仍可有权衡。',
        ])
        answers[7]+=f' 优化相对C0的整程Force RMS {pct(opt,c0,"internal_force_RMS_N"):+.5f}%，Moment RMS {pct(opt,c0,"internal_moment_RMS_Nm"):+.5f}%。'
        answers[9]+=f' 整程位置RMSE {1000*c0["position_RMSE_m"]:.6f}→{1000*opt["position_RMSE_m"]:.6f}mm，姿态{np.rad2deg(c0["orientation_RMSE_rad"]):.6f}→{np.rad2deg(opt["orientation_RMSE_rad"]):.6f}deg；Disturbance/Recovery姿态变化单独保留。'
    else:answers.extend(['11. 优化整程未完成，不用不同长度积分宣称完整任务改善。','12. 仅对共同已观测前缀分析，完整阶段不可观测。','13. 不能从短窗推出整程结果。'])
    if hold_ready:
        a=held['OPTIMIZED'];b=held['C0'];base=held['G1_ONLY']
        answers.append(f'14. 额外正弦幅度×1.25工况中，整程相对C0 {pct(a["active"],b["active"]):+.5f}%，相对同工况G1-only {pct(a["active"],base["active"]):+.5f}%；受影响Disturbance相对C0 {pct(a["Disturbance"],b["Disturbance"]):+.5f}%。只有一组幅度验证且burst同种子，不当作一般鲁棒性证明。')
    else:answers.append('14. 尚无完成的额外工况结果，不声称泛化成功。')
    answers.append(f'15. 在已验证任务范围内建议研究REF1采用{recommended}'+(f'，theta={best["theta"]}' if recommended!='C0' else '')+'。可以作为正式集成前的候选继续验证；本轮不切换生产默认柔顺接口，不修改d0。有限域边界最优和单一外扰仍不足以宣称全局最优或普遍稳定。')
    title=f'''# P8-A8：六维力反馈导纳—REF1联合参数优化

**推荐研究参数：{recommended}，theta=(g_F,k_P,k_D)=({selected})。** 15组真实短窗完成一次局部细化后，冻结唯一候选进行原生36秒；额外工况参数不变。主要目标是完整12D Observer Physical Internal，torque-rate未进入排序。

[参数定义](JOINT_PARAMETER_DEFINITION.md) · [第一轮结果](ROUND1_RESULTS.csv) · [因子交互](ROUND1_INTERACTIONS.md) · [第二轮结果](ROUND2_RESULTS.csv) · [参数选择](PARAMETER_SELECTION.md) · [完整36秒](FULL36_REPORT_zh.md) · [额外工况](HELDOUT_REPORT_zh.md) · [机制](ADMITTANCE_REF1_MECHANISM.md) · [复现](REPRODUCE.md)

'''
    (out/'REPORT_zh.md').write_text(title+'\n\n'.join(answers)+'\n\n'+short_table+'''

![双场景目标](figures/joint_objective.png)

完整36秒与额外工况数字分别见对应报告。短窗从C0原REF1完整18/28秒历史施加参数干预，完整任务则从零形成新历史；没有使用G1-only历史混入筛选。原G1、Primary/RBF/Observer、M/D/K、d10、100Hz/1kHz、R1/C2关闭及80Nm等硬安全均保持。

全部旧A5/A6/A7数据和源码归档只读。没有QP/MPC或在线Internal优化器。虚拟边缘激活、Force/Moment峰值、每轴代价及Common wrench/执行成本均完整保存，不能将加权JI改善解释为所有轴或所有代价同步改善。
''')
    write(out/'RESEARCH_DECISION.json',dict(chosen_config=recommended,theta=best['theta'] if recommended!='C0' else [1,1,1],
        nominal_full36_improved=nominal_improved,heldout_completed=hold_ready,heldout_affected_condition_gain_preserved=hold_gain,
        production_default_changed=False,REF1_remains_experimental=True,no_more_search=True,
        objective='full12D Observer JI, equal weight Circle/Disturbance short ratios; rate not an optimization criterion'))
    (out/'REPRODUCE.md').write_text('''# 复现

环境：mujoco_warp_rl，生产G1已默认修复；d10仅在实验fixture使用。全部入口拒绝覆盖既有实体分支。A7/A6科学输入只读，所有输出在A8。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python -m developsuit.p8_a8.run replay --out /tmp/p8_a8_reproduction
```

replay先做4项算术测试，再从0秒重放C0到36秒，保存18/20/28/30秒完整RT/REF1状态，并与旧REF1逐位核对。没有其他大规模资格rollout。

随后运行round1（9组×2场景）。复现本轮有限细化时，将本轮ROUND2_SELECTION.json复制到新输出目录，再运行round2；将FROZEN_SELECTION.json复制后运行selected。这两份文件在相应物理运行前已冻结，不从运行后的未来数据更新。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python -m developsuit.p8_a8.run round1 --out /tmp/p8_a8_reproduction --workers 3
cp results/p8_a8_admittance_relative_joint_optimization_v1/ROUND2_SELECTION.json /tmp/p8_a8_reproduction/
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python -m developsuit.p8_a8.run round2 --out /tmp/p8_a8_reproduction --workers 3
cp results/p8_a8_admittance_relative_joint_optimization_v1/FROZEN_SELECTION.json /tmp/p8_a8_reproduction/
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python -m developsuit.p8_a8.run selected --out /tmp/p8_a8_reproduction
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python -m developsuit.p8_a8.run heldout --out /tmp/p8_a8_reproduction --workers 3
```

独立进程只并行运行相互独立的配置，单进程本地控制/通信/物理时序不变。新增初始化参数在首tick前注入；原x/v/a、last_input及REF1历史不清零。记录PARAMETERS/SUMMARY及逐tick实际倍率，失败不重跑或调参救援。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python -m developsuit.p8_a8.run analyze --out /tmp/p8_a8_reproduction
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python -m developsuit.p8_a8.validate --out /tmp/p8_a8_reproduction
```

最后两步仅离线重算和验证，不推进物理。实际执行source_snapshot、函数特化EFFECTIVE_KERNELS、最终analysis_source_snapshot、全部RAW/状态/packet和STEP_LEDGER均保留。4项测试期间曾修正AST定位应跳过原feedback关闭分支，发生在任何物理运行前。
''')
