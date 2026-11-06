"""Write the qualification ledger, Chinese reports and reproducibility hashes.

Does not execute or authorize a 36 s experiment. Reads only completed local
audit artifacts and the explicitly identified existing Ours archive.
"""
from __future__ import annotations
import ast
import hashlib
import json
import subprocess
import tarfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
from .plant_interface import OUT, ROOT, write_json, sha, protected_hashes


def main():
    b = json.loads((OUT/'phase_b_results.json').read_text())
    c = json.loads((OUT/'plant_interface_results.json').read_text())
    manifest = json.loads((OUT/'input_manifest_before.json').read_text())
    if not b['passed'] or not c['protected_inputs_unchanged']:
        raise RuntimeError('failed component tests or modified frozen inputs')
    if protected_hashes() != manifest['protected_inputs']:
        raise RuntimeError('frozen files changed after physical audit')
    arrays = np.load(OUT/'interface_hold_timeseries.npz', allow_pickle=False)
    support_samples = int(np.count_nonzero(arrays['support_contact_count']))
    plan = json.loads((OUT/'liu_nominal_plan_kinematic_audit.json').read_text())
    m = c['metrics']
    probe = c['same_state_probe']
    from .probe_signs import main as audit_signs
    signs = audit_signs()
    old_path = ROOT/'results/local_fullband_admittance_full_demo/controllers_cleanup_validation/run_audit.json'
    old = json.loads(old_path.read_text())
    archive_r1 = bool(old['controller']['R1_enabled'])
    if archive_r1:
        raise RuntimeError('archive R1 assumption changed; inspect Ours eligibility before reporting')
    # Static dependency audit of the two mathematical controller folders.
    imports = {}
    for method in ('liu', 'zeng'):
        imports[method] = []
        for p in (ROOT/'developsuit/published_baselines'/method).glob('*.py'):
            for node in ast.walk(ast.parse(p.read_text())):
                if isinstance(node, ast.ImportFrom):
                    imports[method].append(dict(file=str(p.relative_to(ROOT)), module=node.module,
                                                names=[n.name for n in node.names]))
        if any(any(s in str(item) for s in ('RBFV3', 'H1', 'Primary', 'local_fullband')) for item in imports[method]):
            raise RuntimeError('hidden controller dependency in paper implementation')
    write_json(OUT/'controller_dependency_audit.json', imports)

    ledger = dict(
        phase_A='AUDIT_COMPLETE_WITH_BLOCKING_FINDINGS',
        phase_B=dict(component_tests_passed=len(b['tests']), component_tests_failed=0,
                     source_counterexamples_verified=True, whole_baseline_qualified=False),
        methods={
            'liu_adapted': dict(phase_C='NOT_ADMITTED', phase_D='NOT_RUN', formal_task_pass=None,
                                failure_time_s=None, category='原文假设与物理模型不兼容',
                                blockers=['未建立有限机械K与weld接触反力的物理一致映射',
                                          '微分IK/速度伺服与原理想速度模型存在实质差异，未做方法短窗资格']),
            'zeng_adapted': dict(phase_C='NOT_ADMITTED', phase_D='NOT_RUN', formal_task_pass=None,
                                 failure_time_s=None, category='原文假设与物理模型不兼容；算法适配尚未完成',
                                 blockers=['Eq32机械Ko、应变与共同参考内部wrench映射缺失',
                                           '被动移动根/悬架与原全驱动约化动力学尚未适配',
                                           '印刷能量罐边界条件及静止观测器有限时间条件需澄清']),
            'ours_primary_local_fullband_R1': dict(phase_D='NOT_RUN', formal_task_pass=None,
                                                   archive_eligible=False,
                                                   archive_reason='现有归档R1_enabled=false，与指定Ours不符')},
        actual_plant_audit=dict(controller='independent nominal-arm velocity servo only',
                               original_pregrasp_steps=8500, postgrasp_steps=250,
                               time_span_s=[8.5, 8.75], completed=c['completed'],
                               failure=c['failure'], support_contact_samples=support_samples,
                               method_qualification=False, all_six_plant_directions_qualified=False,
                               instantaneous_Tz_reversal_in_observer_and_weld_diagnostic=True),
        phase_D_allowed=False,
        formal_rollouts_this_qualification=0,
        paper_controller_rollouts_this_qualification=0,
        task_completion_rate=None,
        frozen_inputs_unchanged=True)
    write_json(OUT/'qualification_gate.json', ledger)
    write_json(OUT/'ours_archive_eligibility.json', dict(path=str(old_path.relative_to(ROOT)),
               sha256=sha(old_path), completed=old['completed'], R1_enabled=archive_r1,
               formal_comparison_eligible=False, modified=False))

    def md(name, text):
        (OUT/name).write_text(text.strip()+'\n', encoding='utf-8')

    md('PARAMETER_TUNING_RECORD.md', f'''
# 参数、候选预算与冻结记录

本轮参数整定没有产生可进入正式测试的配置。不能为弥补模型缺失而调经验K或用Primary稳定对比方法。

| 项目 | Liu adapted | Zeng adapted |
|---|---|---|
| 最终代码/参数 | `developsuit/published_baselines/liu/` | `developsuit/published_baselines/zeng/` |
| 预设候选预算 | 1组 | 1组 |
| 完整方法真实短窗整定次数 | 0 | 0 |
| 正式36s次数 | 0 | 0 |
| 机械刚度 | K=null，未赋经验值 | Ko=null，未赋经验值 |
| 原文核心参数 | k=.5、beta=.2、25Hz | Observer .2/.8，M=5，K0=300，罐1/2/10，mu=.6，k1=8、k2=.2 |
| 新执行/数值参数 | 名义臂速度伺服g_v=40/s，1ms；sigma_min=1e-5 | 1ms Euler观测/RK4虚拟阻抗；投影上限100/1e5；Gamma_F=.2；离散共享罐预算 |
| 六维RBF | 不适用 | 每输出2401节点、24D固定Halton中心、width20、单theta_hat |

JSON参数文件记录最终代码默认值，不能把编辑JSON自动视为控制器已加载新配置；正式配置加载/冻结应随后续真实适配一并审查。转动通道的M=5kgm²、K=300Nm/rad属于6D数学测试候选，并非依据本载荷惯量调出的正式值。

Liu名义计划已独立生成：689个25Hz IK节点、1kHz三次关节插值，输入只有当前预抓取根位姿、静态标定及原期望轨迹。2752个离线FK样本的末端位置峰值误差为{plan['eef_position_peak_m']*1000:.6f}mm、姿态{np.rad2deg(plan['eef_orientation_peak_rad']):.6f}°；这包括原解析IK的模型近似与相位交界插值误差，不是实际载荷跟踪成绩。

原schedule的lift位置变化与其给定twist/acceleration并不完全导数一致；本轮保留其全部原始值，Liu名义关节速度由规划q的样条导数得到，期望接触wrench使用原给定对象加速度。此接口差异必须在未来方法资格中审查，不能为了论文方法静默修正任务发生器。

开发中共4次从零短接口诊断，均使用相同g_v=40及相同物理参数；重跑原因是增加缓存F/T时序记录、完整名义计划及离线FK审计，未扫描增益。归档保留最终运行作为本轮证据，先前三次不用于资格计数或性能比较。数学开发稿的RBF中心数量在最终核查前恢复为原文2401节点，最终{len(b['tests'])}项检查使用该完整节点数。没有运行大规模扫参、挑最优种子或修改扰动。

最终配置及源码SHA256见`source_hashes.json`，输入/运行时版本见`input_manifest_before.json`；参数处于“独立测试候选冻结、物理准入未通过”，不是已冻结的正式比赛配置。Ours参数、R1开关和生产源码均未修改。
''')

    md('QUALIFICATION_RESULTS.md', f'''
# 分阶段资格结果

**两方法均未获真实闭环资格；没有运行任何论文方法的36秒测试。**

| 阶段 | Liu adapted | Zeng adapted |
|---|---|---|
| A 论文控制律审查 | 完成，发现K物理映射与原式符号问题 | 完成，发现Ko、全驱动接口、罐边界与静止观测条件问题 |
| B 独立组件测试 | 与公共空间工具一并通过 | 与公共空间工具一并通过，原式反例亦得到验证 |
| C 稳定抓持方法短窗 | 未准入 | 未准入 |
| C 原Circle方法短窗 | 未运行：物理准入条件缺失 | 未运行：物理/动力学适配缺失 |
| C 原Disturbance方法短窗 | 未运行：同上 | 未运行：同上 |
| D 正式0–36s | 禁止启动 | 禁止启动 |

Phase B共{len(b['tests'])}项全部通过。检查覆盖wrench作用方向、单位/功率、参考点搬运、RPY与omega映射、满秩/奇异IK、全六轴正负扰动、零误差、邻居传播/未来包拒绝、25Hz修正保持、速度伺服方向和80Nm拒绝、Zeng观测/参考/阻抗/刚度/能量罐/单范数RBF/完整数学信号链。`phase_b_results.json`逐项保存结果与反例；测试通过不意味着印刷原式的下界疑点已被消除。

## 原模型接口微实验

仅执行原0–8.5s预抓取与[8.5,8.75)s独立零速度伺服，真实积分步数8500+250、dt=1ms，无历史状态加载/重放。两臂sigma_min最小值分别{c['jacobian_min_singular_over_window'][0]:.8f}、{c['jacobian_min_singular_over_window'][1]:.8f}。原硬安全全部通过，未发生连续饱和、非有限状态、solver warning或weld失活。

峰值τ={m['torque_peak_Nm']:.6f}Nm；τ-rate RMS={m['torque_rate_RMS_Nm_per_s']:.6f}Nm/s。载荷位置误差峰值{m['position_peak_m']*1000:.6f}mm、姿态{np.rad2deg(m['orientation_peak_rad']):.6f}°。原Physical Internal的完整12D加权JI={m['JI']:.9f}，不减预载；逐轴RMS/峰值和接触F/T均见JSON/NPZ。

**{support_samples}/250个样本仍检测到支撑台接触，且没有lift/Circle/外扰。上述数值只能说明接口在该窗口通过有限性与原硬安全检查，不能证明悬空抓持或全部六轴响应方向，更不能当成Liu或Zeng成绩。**

13个同状态六轴正负探针不推进物理时间：q、dq和接触位姿差变化均为0，但接触wrench变化峰值为`{np.array(probe['wrench_change_peak_by_axis']).round(9).tolist()}`（前三维N、后三维Nm）。因此目前反力不是已证明的纯几何机械刚度映射。探针不用于给K拟合值或作为控制传感器。

进一步方向审计发现：Fx/Fy/Fz/Tx/Ty的有符号瞬时响应为正，但Tz两向为负；Observer最后两个评分约-3.85e-6，离线weld诊断约-3.84e-6（评分为输入×对应内部响应，不同单位轴不可直接求和）。对±.01Nm的Tz输入，对应瞬时内部Tz响应约∓.000385Nm。两路一致，故不是单独把Observer作用方向写反可以解释；当前闭链/支撑/被动自由度动态映射仍需分析，**六轴实际执行方向没有全部通过资格**。离线诊断只在scratch重建本次初态、零物理积分，ground truth没有进入控制。见`probe_sign_diagnostic.json`。

## 失败分类

Liu：**原文假设与物理模型不兼容/尚无符合定义的有限K映射**。Zeng：同类机械Ko障碍，加上**算法适配尚未完成**（被动动基座动力学接口）；两者都不是“控制已正确执行但无法完成任务”。尚未开始论文控制，故算法失败时间为N/A，准入阻断发生在方法启动前；没有强行重启或拼接任务。

可机读资格门：`qualification_gate.json`，`phase_D_allowed=false`。未来只有两方法各自Phase A–C全部有合格证据后才能开启36秒；本次没有该证据。
''')

    md('CLOSED_LOOP_COMPARISON.md', '''
# 闭环比较状态

本轮没有可公平发表的正式三方法数值比较。

| 方法 | 正式36s | 6D跟踪/12D Internal/JI | 恢复/完成率 | 原因 |
|---|---|---|---|---|
| Ours: Primary + Local Full-Band Admittance + R1 | 未新增运行 | N/A | N/A | 两文献方法未完成资格；现有归档R1=false，不满足指定组 |
| Zeng adapted | 未运行 | N/A | N/A | Ko/内部wrench和被动动基座接口未解决 |
| Liu adapted | 未运行 | N/A | N/A | 有限物理K映射未建立 |

N/A不是零误差、零Internal或0%成功率。未准入不能被拿来支持“Ours优于已发表方法”，也不能声称论文理论失效。250ms原模型速度接口审计和独立简化数学测试不进入此表的性能列。

统一评价接口已明确：真实payload位置/姿态、SO(3)六维误差、12D Physical Internal、原加权JI、局部Force/Moment、名义预载偏差、力矩与torque-rate、恢复时间、weld/硬安全、完成率、完整控制计时和消息成本。已采样窗口的全部逐轴指标归入`plant_interface_results.json`，缺少的正式指标保留N/A。

未来恢复时间约定：32s外扰结束后首次进入3mm/2°并持续100ms；不足100ms连续记录则N/A。完成率应由预先冻结的独立运行集合计算，单次运行只给完成布尔值。此定义不改变原评价阈值或任务。

现有归档`results/local_fullband_admittance_full_demo/controllers_cleanup_validation`记录completed=true、R1_enabled=false，故仅用于来源资格审计，没有复制其数值填入指定Ours。生产源码顶部同样保留原用户False设置，默认R1Settings=True不等于该次运行已启用；不能靠目录名称推断R1。见`ours_archive_eligibility.json`。
''')

    md('FAIRNESS_AND_LIMITATIONS.md', '''
# 公平性、理论适用范围与限制

固定双移动基座、双六关节臂、同一刚性载荷、抓取点与原weld没有改变。原任务0–36s、Circle、Disturbance/burst、MuJoCo 1ms、执行器/80Nm原硬安全、正式Physical Observer与12D Internal、3mm/2°尺度均保留。全部既有受版本控制输入在运行前后SHA256一致。

对比方法目录没有导入或调用Primary、H1、RBF-V3或旧LF控制器。原pregrasp、任务发生器、名义臂动力学、F/T补偿和纯评价几何被按原定义复用；导入这些工厂所在模块会加载其Python定义，但没有构造Primary/RBF实例或执行其控制输出。数学控制目录的AST依赖列表另存`controller_dependency_audit.json`。原Physical评价函数从既有控制文件导入，仅调用其纯测量/投影部分，不参与驱动力矩生成。

Liu不是完整载荷轨迹规划器。本实现提供独立名义运动、6D本地wrench、期望接触wrench、邻居信息和25Hz运动修正，再经过1kHz独立速度伺服。额外伺服带宽、微分IK以及关节误差在两臂坐标下的比较，均超出原理想关节速度证明。原论文确有六维实物实验，本轮障碍不能归因于“Liu只控制Fx/二维”。

Zeng保留实际与期望分布式观测、抓取偏移、operation/internal关系、完整自适应阻抗、刚度更新、虚拟能量罐、交叉耦合、原单范数RBF控制和参数更新。实际/期望信息只向根提供，没有把真实未来轨迹直接广播给follower；source32机械内部信号不能用正式评价投影冒名替换。原不确定项已包含机器人与对象动力学，故没有另加一次payload/gravity前馈。

实质差异包括：一般三维相对旋转采用SE(3)复合；RPY状态与角速度/物理力矩作功率共轭转换；固定1ms数值更新与有限投影边界；能量罐增加共享离散注能预算；RBF保持2401节点但在24D使用确定性Halton中心；机器人维数/驱动接口仍不完整。这些只能命名为adapted implementation，不能借用原定理声明当前六维闭链稳定。

印刷能量罐反例验证的是h_min不变性条件缺口，不等于证明所有轨迹失稳；静止观测器例验证严格有限时间所需增益条件缺口，不等于否定有运动时的估计效果。额外离散预算守住罐边界，也不自动证明与真实受约束机器人耦合后的离散无源性。

当前MuJoCo约束有数值软化，不能将solref直接解释成对象有限机械K，也不能断言所有实物刚性对象都没有有限等效柔性。若后续要拟合数值柔性或改用机械接触模型，应作为有实质模型/控制差异的新研究条件另行命名；本轮没有这样做。当前结论是严格定义下的模型适配障碍，不是算法性能排名。

控制/通信成本：两方法没有真实闭环，所以正式成本为N/A。仅按裸double+uint64时间戳估算：Liu每链路6double+时间戳=56B，两向100Hz约11200B/s；Zeng一向24个观测量+12个参考量+时间戳=296B，1kHz约296000B/s；不含网络头、同步开销或进程通信。这是接口预算，不是实测网络负载。250ms接口没有跨臂消息，实测为0；其记录的control_wall_s仅计臂模型评估/速度伺服代码段，不含全部Observer、偏置评估、日志和安全，不能当成完整实时控制耗时。

未进行种子选择、扰动修改、无限扫参、参数后验调整、失败重启拼接或正式结果挑选。没有修改已冻结Ours，也没有为了补齐对比表运行不合格方法。
''')

    md('REPORT_zh.md', f'''
# P7-C0 已发表控制基线适配与资格审查

**本轮完成两篇全文控制审查、分别建目录的公式实现、{len(b['tests'])}项独立测试和原模型短接口审计。两方法的固定闭链物理适配均存在未解决问题，Phase C未获准入，Phase D未启动。当前不是已完成的正式性能比较。**

| 交付 | 状态 |
|---|---|
| Liu六维运动修正/通信/名义计划/独立速度伺服 | 已编写并作独立核查；真实K缺失 |
| Zeng分布式观测/抓取估计/阻抗/罐/RBF/控制更新 | 完整数学信号链已编写并核查；Ko及动基座执行适配缺失 |
| Phase B | {len(b['tests'])}/{len(b['tests'])}通过，包含对原式边界反例的验证 |
| 原机器人接口 | 从零8.5s预抓取后250ms速度伺服，无硬安全触发；{support_samples}/250样本仍有支撑台接触 |
| 原任务/模型/冻结控制源 | 保持，输入散列一致 |
| 论文控制器方法短窗/正式36s | 0次；没有用替代控制器补足结果 |

## 与论文方案的主要差别

Liu保留原(9)的六维本地F/T、期望wrench和邻居修正；(8)/(10)印刷符号不一致，采用与(7)/(9)/(10)/(11)和物理响应一致的方向。f⁻¹位移采用局部6×6微分IK，输出在25Hz更新，经新1kHz名义臂速度伺服变成力矩。独立名义规划使用原期望轨迹及静态标定，不借用Primary。**未给刚性weld配经验K，也没有声称这一新增伺服仍享有原速度系统证明。**

Zeng保留两个分布式观测器、内部wrench自适应阻抗、完整虚拟罐和原RBF单范数自适应控制，不简化成固定阻抗+普通RBF。三维旋转/广义力转换、1ms离散化、投影边界、24D RBF中心和额外离散罐预算是明示适配。**源(32)的Ko/应变映射和原全驱动约化动力学到被动动基座的执行映射尚未解决；当前不能宣称已完成真实Zeng实现。**

同一几何/速度状态的13个接口探针显示接触反力随输入变化，而不是由位移单独决定；当前未得到源定义的有限机械刚度。Tz瞬时响应还在Observer和离线weld诊断中均出现反号，实际六轴执行方向未全部通过资格。印刷Zeng罐许可在mu=.6的一组边界状态下给出负罐导数，代码保留原式反例并测试显式离散预算修正。该问题不被扩大成对原论文所有结论的否定。

## 资格与数值的用途

原接口窗口最大τ={m['torque_peak_Nm']:.6f}Nm，未饱和；最小臂Jacobian奇异值约.134929。微小跟踪误差和12D Internal图仅说明这250ms的接口行为，不能当作论文方法性能。Circle和Disturbance没有在不合格控制上强行启动；不存在可用于宣称Ours优越性的正式比较。

Ours现有归档R1实际关闭，不能作为指定“Primary + Local Full-Band + R1”组；本轮未改其开关、参数或生产源码，也未重复36s。算法失败时间、任务完成率和正式性能均为N/A，失败分类为“模型假设适配障碍/算法适配尚未完成”。

## 文件导航

- [Liu逐式映射](LIU_FORMULA_TO_CODE.md)、[Zeng逐式映射](ZENG_FORMULA_TO_CODE.md)
- [前提兼容性](ASSUMPTION_COMPATIBILITY.md)、[测量方向与时序](SENSOR_FRAME_AND_SIGN_AUDIT.md)、[公共接口](BASELINE_INTERFACE_SPEC.md)
- [候选与冻结记录](PARAMETER_TUNING_RECORD.md)、[资格结果](QUALIFICATION_RESULTS.md)
- [正式比较状态](CLOSED_LOOP_COMPARISON.md)、[公平性与限制](FAIRNESS_AND_LIMITATIONS.md)、[复现](REPRODUCE.md)

可机读状态见`qualification_gate.json`；图片见`phase_b_math.png`和`interface_hold.png`。所有源、输入、参数、控制时序与关键状态保存在本目录及源码快照，散列见`source_hashes.json`/`artifact_hashes.json`。

后续必要工作是先给出在原模型下成立的机械wrench映射和Zeng动基座约化执行方案，再进行少量原hold/Circle/Disturbance真实方法短窗；在此之前不能启动正式36秒或填写性能排名。
''')

    md('REPRODUCE.md', '''
# 复现

工作目录：`/home/yinwz4/vscode_project/dual_arm_stable_grasp`。Python环境：`mujoco_warp_rl`；本次Python3.11.14、MuJoCo3.11.0，精确依赖版本另存`environment_versions.json`。不需要viewer/GPU或额外联网下载。

```bash
cd /home/yinwz4/vscode_project/dual_arm_stable_grasp
export PYTHONDONTWRITEBYTECODE=1
conda run -n mujoco_warp_rl python -m developsuit.published_baselines.test_equations
conda run -n mujoco_warp_rl python -m developsuit.published_baselines.plant_interface
conda run -n mujoco_warp_rl python -m developsuit.published_baselines.finalize
conda run -n mujoco_warp_rl python -m developsuit.published_baselines.qualification
```

本机亦可用`/home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python`替代`conda run -n mujoco_warp_rl python`。命令重建本资格目录的最终测试文件，重跑前如需保留当前证据应复制本结果目录；不会改生产源码或旧results。

第一步执行独立数学检查，第二步只执行8500步原预抓取+250步速度接口诊断，不是论文控制器运行；同时离线生成完整时域名义计划，但没有积分任何36秒任务。第三步在scratch重建本次初态作零物理积分的方向诊断，再汇总结果与打包源码；该离线重建不属于控制状态重放，诊断weld真值没有反馈给控制器。第四步只打印资格状态；`--request-phase-d`明确返回拒绝与原因，没有绕过资格门的正式入口。

全文抽取可用`pdftotext -layout <本地PDF> <txt>`重建。两个原PDF留在项目根目录，身份和SHA256保存于输入清单；`papers/`保留完整提取和关键页光栅图便于公式复核。

## 状态和传感器时序

每次物理审计都从零运行原pregrasp；不加载历史trajectory/checkpoint，不使用未来实际轨迹。`fresh_initial_state.npz`仅是本次8.5s状态的记录，包含mjSTATE_INTEGRATION和qacc_warmstart/eq_active等；本次没有调用恢复接口。预抓取完整q/dq/τ/EEF/对象状态保存在`fresh_pregrasp_timeseries.npz`。

`interface_hold_timeseries.npz`逐1ms保存全q/dq/qacc、真实payload/desired pose及六维误差、raw F/T、缓存Observer及fresh评价Observer、12D Physical Internal、P_I、局部接触、静态预载、τ/rate、命令、Jacobian最小奇异值、weld/support状态和代码段计时。raw_sensor形状(N,2,6)，每臂按[F,T]；raw_sensor_time除首步外为当前时刻-1ms，nominal_compensation_time/evaluation_sensor_time为当前时刻。原raw缓存与fresh评价副本严格分开，评价不回流控制。

`same_state_wrench_probe.npz`为13个副本forward探针，零物理步，不是重放的控制实验。`generated_task_schedule.npz`/`generated_physical_burst.npz`由本次anchor和原函数现场生成；完整原schedule未改。`liu_nominal_motion_plan.npz`是预先定义的名义计划，不是未来真实物理状态；FK审计仅使用名义动力学模型，无物理积分。

## 版本与核验

`input_manifest_before.json`保存原HEAD、Python路径、运行前受保护文件/PDF和Phase A文档SHA256；`source_hashes.json`保存最终新增源码/参数。`reproduction_sources.tar.gz`封存本轮新增源码及原运行依赖源码、配置、XML、STL，不包含历史结果作为控制输入。原PDF以项目根目录文件为准并核验散列。`artifact_hashes.json`覆盖本目录交付件，清单自身除外。

壁钟耗时会随机器负载变化；NPZ压缩容器时间戳也可能变化，比较物理数组内容和输入散列，不要求所有压缩文件逐字节相同。原状态全部保持时，物理数组应可重复；跨MuJoCo/Pinocchio/数值库版本不承诺逐位一致。

本轮没有真实论文控制器输出日志，因为两方法尚未准入；不以零数组冒充未发生的实验。资格门明确记录这一缺失。
''')

    import scipy
    import mujoco
    import pinocchio
    import sys
    write_json(OUT/'environment_versions.json', dict(python=sys.version, numpy=np.__version__,
                scipy=scipy.__version__, mujoco=mujoco.__version__, pinocchio=pinocchio.__version__))
    all_sources = set()
    for top in ('developsuit', 'demo', 'configs'):
        for p in (ROOT/top).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts and p.suffix.lower() in ('.py', '.json', '.xml', '.stl'):
                all_sources.add(p)
    source_hashes = {str(p.relative_to(ROOT)): sha(p) for p in sorted(all_sources)}
    write_json(OUT/'source_hashes.json', dict(original_head=manifest['git_head'],
                working_tree='new published_baselines package; existing tracked files unchanged', files=source_hashes))
    with tarfile.open(OUT/'reproduction_sources.tar.gz', 'w:gz') as tar:
        for p in sorted(all_sources):
            tar.add(p, arcname=str(p.relative_to(ROOT)), recursive=False)
    artifacts = {str(p.relative_to(OUT)): sha(p) for p in sorted(OUT.rglob('*'))
                 if p.is_file() and p.name != 'artifact_hashes.json'}
    write_json(OUT/'artifact_hashes.json', artifacts)
    print(json.dumps(dict(component_tests=len(b['tests']), frozen_inputs_unchanged=True,
                          phase_D_allowed=False, method_rollouts=0, artifact_files=len(artifacts)), indent=2))


if __name__ == '__main__':
    main()
