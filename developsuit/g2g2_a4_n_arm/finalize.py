"""Finalize method documentation, source/input protection and data delivery audit."""
import ast,copy,gzip,json,os,pickle,platform,sys
from pathlib import Path
import numpy as np
import mujoco,pinocchio
from .common import *
from .audit import math_checks

def main():
 cfg=config();snap=OUT/'source_snapshot';before=read(OUT/'SOURCE_HASHES_BEFORE.json');after={p:sha(WORKSPACE/p) if (WORKSPACE/p).exists() else None for p in before}
 external={p:dict(before=v,after=after[p]) for p,v in before.items() if not p.startswith('developsuit/g2g2_a4_n_arm/') and after[p]!=v}
 inputs=read(OUT/'INPUT_HASHES_BEFORE.json');input_diff={p:dict(before=v,after=sha(WORKSPACE/p)) for p,v in inputs.items() if sha(WORKSPACE/p)!=v}
 inherited={}
 for folder in ('developsuit','demo','configs'):
  for p in (G1/'source_snapshot'/folder).rglob('*'):
   if not p.is_file() or '__pycache__' in p.parts:continue
   rel=p.relative_to(G1/'source_snapshot');target=snap/rel
   if not target.exists() or sha(target)!=sha(p):inherited[str(rel)]=dict(expected=sha(p),actual=sha(target) if target.exists() else None)
 write(OUT/'SOURCE_HASHES_AFTER.json',after);write(OUT/'INPUT_HASHES_AFTER.json',{p:sha(WORKSPACE/p) for p in inputs})
 write(OUT/'SOURCE_PROTECTION.json',dict(passed=not input_diff and not inherited,protected_workspace_source_count=len(before),workspace_external_changes=external,
  historical_input_differences=input_diff,upstream_G2G1_snapshot_differences=inherited,writes_scoped_to=['developsuit/g2g2_a4_n_arm/','results/g2g2_a4_four_configuration_generalization_v1/'],
  unrelated_changes_not_restored=True,old_control_not_rerun=True))
 write(OUT/'SOURCE_SNAPSHOT_SHA256.json',{str(p.relative_to(snap)):sha(p) for p in snap.rglob('*') if p.is_file() and '__pycache__' not in p.parts})
 write(OUT/'GEOMETRY_SCOPE_RESOLUTION.json',dict(formal_cases=list(FORMAL_CASES),additional_archived_baseline='N3_SYMMETRIC',
  reason='historical N3O120 and requested N3COM120 are distinct because payload COM is eccentric',
  no_angle_scan=True,no_control_parameter_change=True,formal_N3_fresh_IK_state=True,archived_N3_state_reused_exactly=True,
  formal_physical_steps=sum(read(OUT/k/'SUMMARY.json')['physical_steps'] for k in FORMAL_CASES),additional_physical_steps=read(OUT/'N3_SYMMETRIC/SUMMARY.json')['physical_steps']))
 test=math_checks();write(OUT/'FINAL_MATH_AUDIT.json',test)
 required=['REPORT_zh.md','A4_CONTROLLER_IMPLEMENTATION.md','A4_PARAMETER_FREEZE.md','N2_140_A4_FULL_TASK.md','N3_SYMMETRIC_A4_FULL_TASK.md','N3_ASYMMETRIC_A4_FULL_TASK.md','N4_SYMMETRIC_A4_FULL_TASK.md','OLD_VS_A4_COMPARISON.md','PHYSICAL_COMMON_INTERNAL.md','TORQUE_AND_EXECUTION_COST.md','GATE_RESULTS.json','FROZEN_CONFIG.json','SOURCE_PROTECTION.md','REPRODUCE.md']
 (OUT/'A4_CONTROLLER_IMPLEMENTATION.md').write_text('''# A4控制律及实际实现

实现变体：`A4_LINEAR_POWER_DUAL_G1_LOCAL_EEF_PD_1KHZ`。

旧消融A4实际使用RAW_RESIDUAL、gF=1.65、本臂COM/log jet的100Hz缓存及局部反馈；它没有完整实现这次上传的严格线性、功率对偶、无gF的公式。本轮保留其已经冻结的名义M/D/线性K和P/D数值，明确修改力端口及执行接口，不将旧实现直接更名冒充新公式。

每臂ξ=[world平移偏移, left SO(3)旋转向量]，R_ref=Exp(theta)R_nom、p_ref=p_nom+x。变化速度的几何Jacobian为Jξ=diag(I,J_left(theta))。r=正式本臂Observer接触wrench−Primary期望接触wrench，均为world轴、该臂EEF点、[Fx,Fy,Fz,Mx,My,Mz]。在每个RK4子步直接计算 `xdd=M⁻¹(−Jξᵀr−Dxd−Kx)`，当前完成测量残差ZOH，不使用旧gF、非线性势、状态限位、高通或力输入插值。M/D/K全为严格正定对角阵；原经验状态界只监测。

名义EEF的位姿/速度/加速度由原Primary刚性抓持几何生成，含COM到EEF的角速度、角加速度和向心加速度运输。相对实际旋转Q_act=R_act R_nomᵀ、theta_act=Log(Q_act)，theta_dot_act=J_left(theta_act)⁻¹(omega_act−Q_act omega_nom)，平移actual/velocity为实际−名义。本臂1kHz计算 ξdd_cmd=ξdd+KD(ξdot−ξdot_act)+KP(ξ−ξ_act)。

`compose_local`同时计算Exp、J_left、J_left_dot、旋转后的nominal角速度/角加速度及交叉项，得到完整参考及controlled EEF加速度。执行增量定义为 `delta_A4=controlled_acc−nominal_rigid_EEF_acc`；最终 `Aexec=APrimary+delta_A4`。因此完整名义前馈不会重复叠加。非零名义速度/加速度、完美跟踪且零柔顺状态时的增量=0，由FINAL_MATH_AUDIT验证；移动参考旋转/加速度有限差分和功率对偶也经过非积分验证。

原Primary及各臂名义惯性执行、阻尼Jacobian逆(.03)、RBF提议/更新和力矩映射保留。A4 self-inertia增量、Primary self inertia、静态载荷分配、Primary操作力矩、RBF和nominal bias逐项保存并重构最终请求。不会把完整EEF命令再次叠加Primary。A4实际P/D位于明确的本臂虚拟位姿参数坐标，再以真实SO(3)Jacobian映射到Physical EEF加速度；不是不经几何处理的四元数相减。

运行时不保留REF1接收器，不调用旧Secondary sample/receive；无Secondary Relative状态交换、模态加速度反馈、Common投影、共享REF1、额外Internal JᵀF、LF QP。原Primary每10ms交换一次本臂运动，每臂1ms读取自身状态并执行A4。原Helmert在Primary诊断中出现及模型生成器离线矩阵输出，不进入A4控制。

RAW保存old_REF1_delta、old_Common_projection_delta、internal_JTF_torque、LF_torque，全部为零；同时A4各臂实际P/D和执行增量非零、Common执行分量允许非零。真实参与以最终命令/力矩重构和各臂更新证明，不能仅靠配置名称证明。

所有闭环结论来自实际MuJoCo数据；没有使用理论稳定性推导代替物理验证，没有声称全局理论稳定性或硬件安全认证。
''')
 (OUT/'A4_PARAMETER_FREEZE.md').write_text('# A4统一参数冻结\n\n控制数值在第一次物理积分前写入FROZEN_CONFIG.json。来自最新B0/A4冻档 `results/ablation_b0_b3_v1/configs/FROZEN_PARAMETERS.json` 的M/D/线性K及局部P/D标度；没有为构型分别选择或优化。\n\n```json\n'+json.dumps(cfg['A4'],ensure_ascii=False,indent=2)+'\n```\n\ngF明确为1，线性恢复力Kξ，无非线性势；A4没有上传公式以外的额外1.65倍率。KP=1.8(2π2.5)²，KD=1.8·2(2π2.5)，六轴共用此已有标度。原80Nm请求硬拒绝、actuator control range、joint range、finite、weld、solver、近饱和保护始终保留；位置/速度/加速度/jerk参考界为MONITOR_ONLY，Governor和200ms接受年龄拒绝关闭。\n\n原三组及补充历史基线机械/Primary状态精确复制；新严格COM120因历史几何定义不符，从同型模型/既有IK求得新闭链状态，零速度、新Primary/RBF初态直接进入8.5s，无准备物理步。各组A4 ξ/ξdot均从零开始。差异属于几何/初态，不改变控制参数。具体来源见各INPUT_PROVENANCE.json和GEOMETRY_SCOPE_RESOLUTION.json。FROZEN_CONFIG的最初通用归档初态说明，对COM120由上述具体来源记录补充限定，冻结数值没有修改。\n')
 (OUT/'SOURCE_PROTECTION.md').write_text(f'''# 源码和归档保护

仅写入新命名空间developsuit/g2g2_a4_n_arm/及results/g2g2_a4_four_configuration_generalization_v1/。原G2-G1、B7R2、A4/B0消融及生产源码保持只读；未执行git reset/clean/stash/commit或结束其它实验进程。

起始保护源码数={len(before)}；运行期其它工作区源码差异={len(external)}，只记录、不恢复。复用的原模型/状态/任务输入哈希差异={len(input_diff)}。本轮执行从G2-G1已用源码的独立副本导入，既有Primary/Observer/运动学/动力学模块的快照哈希差异={len(inherited)}。SOURCE_PROTECTION.json保存逐项证据。

原样复制每个历史完整MjData，实际qpos/qvel/qacc/warmstart/ctrl/eq_active/sensors/外力与归档逐项一致才进入正式任务。严格COM120采用明确的新IK初态，单独标注；没有强行移植旧闭链状态。参考数学检查加强为非零名义加速度的零增量测试，属于无物理积分的验证增强，未改变控制律。

快照、运行脚本、参数、输入来源、工作区起始diff和源码SHA256均已保存。原控制器只作代码/历史数据读取，没有重跑旧控制器基线。所有实际积分均为本轮冻结A4。
''')
 env=read(OUT/'ENVIRONMENT.json');env.update(mujoco=mujoco.__version__,numpy=np.__version__,pinocchio=pinocchio.__version__,platform=platform.platform(),simulator='native MuJoCo mj_step in mujoco_warp_rl',thread_limits=dict(OPENBLAS_NUM_THREADS=1,OMP_NUM_THREADS=1,MKL_NUM_THREADS=1));write(OUT/'ENVIRONMENT.json',env)
 (OUT/'REPRODUCE.md').write_text(f'''# 复现

环境：mujoco_warp_rl；MuJoCo={mujoco.__version__}，NumPy={np.__version__}，Pinocchio={pinocchio.__version__}，完整依赖见PIP_FREEZE.txt。种子20261012，正式输入逐字节复制G2-G1/B7R2对应TASK_SCHEDULE.npz，未替换为旧A4消融白噪声任务。

从本轮执行源码快照和保存的合法初态复现正式四构型：

```bash
cd {snap}
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
 /home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python -B \\
 -m developsuit.g2g2_a4_n_arm.reproduce --output /tmp/g2g2_a4_reproduce
```

新目录必须不存在。默认四组为N2_140、N3_COM120、N3_ASYMMETRIC、N4_SYMMETRIC；添加`--include-historical-baseline`复现额外保留的原O120三臂基线A4。该补充不是参数/角度扫描，用来同时满足历史状态复用与严格COM角度的不同定义。各组独立进程，单线程BLAS/OMP，一组失败不取消其它组。

模型model.xml原样保存；ARCHIVED_INITIAL.pkl.gz是源完整状态，INITIAL.pkl.gz是保留相同机械/Primary历史但初始化A4节点后的状态。N3_COM120的源状态由同一模型工厂和IK构造，不来自旧档，明确标注新机械/控制初态。无需重跑预抓持或旧控制器。

每组RAW.npz是无损1kHz完整时序，STEP_LEDGER.npz逐步记录真实mj_step的起止时间，CONTACT_PAIRS.pkl.gz保存接触信息，TERMINAL.pkl.gz保存完整MuJoCo/控制器/采集/通信状态。若失败保存FIRST_FAILURE、LAST_VALID、FAILED_CANDIDATE与前200ms；参考经验超限或任务容差超限不停止真实物理任务，80Nm保护始终硬拒绝。

生成原目录报告（只读分析，不积分）：

```bash
/home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python -B -m developsuit.g2g2_a4_n_arm.reports
```

副本新目录需要设置G2G2_OUT指向副本；报告会读取项目内未修改的历史数据作对照。复现器使用已保存模型/状态/任务，不重新求IK，避免初态偏移。所有1ms/100Hz表述均为仿真逻辑时序，不是主机硬实时认证。
''')
 counts={};numeric=[]
 for label in CASES:
  folder=OUT/label;summary=read(folder/'SUMMARY.json')
  with np.load(folder/'RAW.npz') as z:
   count=len(z['time']);assert count==summary['samples']==summary['physical_steps'];assert all(len(z[k])==count for k in z.files)
   assert z['formal_contact_completed'].shape==(count,len(CASES[label]),6)
   assert np.isfinite(z['applied_torque']).all() and np.max(abs(z['applied_torque']))<80
   assert not np.any(z['old_REF1_delta']) and not np.any(z['old_Common_projection_delta'])
  counts[label]=count
  with gzip.open(folder/'INITIAL.pkl.gz','rb') as stream:state=pickle.load(stream)
  for node in state['state']['hf_nodes']:
   assert np.array_equal(node.M,cfg['A4']['M']) and np.array_equal(node.D,cfg['A4']['D']) and np.array_equal(node.K,cfg['A4']['K'])
  assert state['config']['A4']==cfg['A4'];numeric.append(True)
 for p in (WORKSPACE/'developsuit/g2g2_a4_n_arm').glob('*.py'):ast.parse(p.read_text())
 for name in required:assert (OUT/name).is_file(),name
 for p in OUT.rglob('*.json'):json.loads(p.read_text())
 assert not input_diff and not inherited
 write(OUT/'DELIVERY_VALIDATION.json',dict(passed=True,required_documents=len(required),raw_rows=counts,uniform_A4_parameters=all(numeric),
  old_Secondary_execution_zero=True,all_archived_inputs_unchanged=True,original_control_snapshot_unchanged=True,formal_physical_steps=sum(counts[k] for k in FORMAL_CASES),supplementary_steps=counts['N3_SYMMETRIC']))
 print(counts,flush=True)
if __name__=='__main__':main()
