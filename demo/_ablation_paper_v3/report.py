"""Data-driven Chinese conclusions and exact reproduction instructions."""
from .common import *

def report(out,rows,changes,interactions):
 by={(r['phase'],r['method']):r for r in rows['main']}
 cross=read(out/'audit/B0_CROSS_EXPERIMENT_AUDIT.json');coverage=read(out/'audit/SAMPLE_COVERAGE_AUDIT.json')
 status='\n'.join(f"- {g}：真实物理步 {r.get('total_native_steps',r['status']['physical_steps'])}/36000，预抓取 {r.get('pregrasp_samples',0)}，闭链 {r.get('closed_loop_samples',0)}，阶段样本 {r.get('windows')}，完成={r['status']['completed']}。" for g,r in coverage.items())
 conclusions=[]
 for phase in WINDOWS:
  conclusions.append(f'### {phase}')
  for method,reference in [('B0','B1'),('B2','B1'),('B3','B1'),('B0','B3')]:
   a=[r for r in changes if r['phase']==phase and r['method']==method and r['reference']==reference]
   if all(r['change_percent'] is not None for r in a):
    lookup={r['metric']:r['change_percent'] for r in a}
    conclusions.append(f"- {method} 相对 {reference}：Internal Force RMS {lookup['internal_force_rms_N']:+.4f}%，Internal Moment RMS {lookup['internal_moment_rms_Nm']:+.4f}%，Position RMS {lookup['position_rms_mm']:+.4f}%，Orientation RMS {lookup['orientation_rms_deg']:+.4f}%，Torque-rate RMS {lookup['torque_rate_rms_Nm_s']:+.4f}%。")
   else:conclusions.append(f'- {method} 相对 {reference}：完整窗口不可用，不外推。')
  for r in interactions:
   if r['phase']==phase and r['interaction_mean_square'] is not None:
    conclusions.append(f"- {r['component']} 均方交互：{r['interaction_mean_square']:+.8f} {r['unit']}，相对B1均方成本 {r['relative_to_B1_mean_square_percent']:+.4f}%，解释：{r['interpretation']}。")
  if all((phase,g) in by and by[phase,g].get('complete_window') for g in GROUPS):
   p=by[phase,'B1'];b2=by[phase,'B2'];b3=by[phase,'B3'];b0=by[phase,'B0']
   conclusions.append(f"- B2仅保留力驱动参考前馈，Force/Moment RMS为 {b2['internal_force_rms_N']:.6f} N / {b2['internal_moment_rms_Nm']:.6f} N·m；其跟踪位置RMS为 {b2['position_rms_mm']:.6f} mm，Primary-only为 {p['position_rms_mm']:.6f} mm。不能将B2表述为完整独立导纳跟踪闭环。")
   best={k:min(GROUPS,key=lambda g:by[phase,g][k]) for k in ('internal_force_rms_N','internal_moment_rms_Nm','position_rms_mm','orientation_rms_deg','torque_rate_rms_Nm_s')}
   conclusions.append('- 各指标本次最小值配置：'+str(best)+'。')
 imbalance=[]
 for phase in WINDOWS:
  for g in GROUPS:
   a=[r for r in rows['per_arm'] if r['phase']==phase and r['method']==g]
   if a:imbalance.append(f"- {phase}/{g}：Arm1/Arm2 Force RMS {a[0]['force_rms_N']:.6f}/{a[1]['force_rms_N']:.6f} N；Moment RMS {a[0]['moment_rms_Nm']:.6f}/{a[1]['moment_rms_Nm']:.6f} N·m。")
 safety='\n'.join(f"- {r['phase']}/{r['method']}：位置>3 mm {r['position_3mm_exceeded_s']:.3f} s，姿态>2° {r['orientation_2deg_exceeded_s']:.3f} s；请求/实际80 Nm超限样本 {r['requested_80Nm_exceeded_samples']}/{r['applied_80Nm_exceeded_samples']}；weld={r['weld_active_all']}，finite={r['finite_all']}，warning最大计数={r['warning_count_max']}。" for r in rows['safety'])
 source_record=read(out/'configs/source_hashes.json')
 observed=[name for name,digest in source_record['existing_sources'].items() if not original_runtime_source(name) and not name.startswith('demo/_ablation_paper_v3/') and name!='demo/run_ablation_b0_b3_paper_v3.py' and (not (ROOT/name).is_file() or sha(ROOT/name)!=digest)]
 if observed:
  workspace_note='运行期间观察到不参与本实验的工作区源码变化：'+', '.join('`'+p+'`' for p in observed)+'。本任务未修改或回退这些文件；前后文件、哈希与diff保存在`audit/workspace_differences/`。验收检查实际参与的原运行依赖，并完整校验执行用source_snapshot内所有文件及历史结果。'
  if (out/'logs/TESTS_FIRST_PASS.log').exists():workspace_note+='首次验收将整个活动工作区一概视为冻结，因无关文件变化导致一项测试失败；这是验收范围修正，不涉及控制器、轨迹或数值处理规则变更。首次日志保留于`logs/TESTS_FIRST_PASS.log`。'
 else:workspace_note='未观察到与本实验无关的既有工作区源码变化；实际运行依赖、完整冻结执行快照与历史结果均另做严格SHA256校验。'
 text=f'''# B0–B3 G2–G5 正式消融实验 V3

实验：`{EXPERIMENT}`。使用Python环境mujoco_warp_rl。四组均从0 s执行真实预抓取和闭链任务，绝不读取历史FULL作为结果。数值认证还取决于最终`audit/DATA_INTEGRITY.json`，不以文件生成代替资格检查。

## 实际完成状态

{status}

## 正式8行主表

{(out/'ablation_phase_metrics.md').read_text()}

## 机制贡献、条件效应及性能—成本权衡

{chr(10).join(conclusions)}

负的相对变化表示指标下降；正值表示上升。Force和Moment分别计算，不把N和N·m相加。交互在RMS平方空间定义B0²−B2²−B3²+B1²，单位分别N²及(N·m)²；负值表示对越小越好均方成本的有利非加性作用，正值相反。该观察不等于稳定性证明。B0相对B3是EEF P/D存在时力驱动参考的条件效应；B2相对B1是EEF P/D关闭时的条件效应。

## 每臂Internal与预载

{chr(10).join(imbalance)}

期望预载独立保存于RAW `desired_preload_body`；辅助CSV分别记录预载Force与Moment RMS。本轮正式Internal为实际Observer投影，不扣除预载，也不把所有实际Internal直接解释为有害作用。

## 跨实验B0硬资格

逐样本核查通过={cross.get('passed')}；比较闭链公共字段 {cross.get('compared_fields')} 项，并比较全部预抓取公共字段、完整任务参考和8.5 s初始化状态。全部比较字段逐位一致={cross.get('all_compared_fields_bitwise_equal')}；闭链数值最大绝对差={cross.get('max_abs_across_numeric_fields')}。一般数值比较预先采用绝对容差1e-10，逐字段最大差、RMS和位置全部保存在`audit/B0_CROSS_EXPERIMENT_AUDIT.json`。任务调度中预抓取期间未定义的期望位姿NaN只在两侧位置和内容一致时作为相同参考编码，不作为真实状态非有限值，也不进入17–25/26–32 s统计。

模型、Primary/A4/RBF/Observer核心源码与5.3归档逐字节一致；主demo仅移除三个未使用导入，其余AST保持一致，原始哈希及差异资格单独记录。监测器使用5.3归档原白名单；当前工作区后来增加的RBF abort-budget白名单未沿用。两边调用的物理控制方程、实际执行限制和模型约束均保持原样。B0实际力矩由本轮MuJoCo actuator_force单独读回，与历史参考tau_applied逐样本核查。

## 扰动及评价定义

直接复用5.3原`filtered_white_noise`：二阶因果Butterworth SOS，1000Hz采样、10Hz截止；平移理论稳态STD=10mm，旋转STD=0.004/0.004/0.005rad，seed20261025；2000点独立warmup，原冲激响应能量标定，±3σ裁剪后乘0.5s首尾五次包络。本轮不进行额外有限序列STD校准。真实有限阶段STD/RMS/峰值见`disturbance/DISTURBANCE_STATISTICS.csv`，不能声称所有实际输入或基座响应STD都等于10mm。

完整36000点mount参考在正式积分前生成，四组读取同一份数组；只在[26,32)施加。物理接口沿用原mount弹簧平衡位置广义力协议。没有旧正弦或burst叠加。初始化seed20261027。本地1kHz、Primary跨臂100Hz；Primary reaching保留3Hz。

正式Contact Observer仅使用原本臂F/T、惯性补偿及原局部测量代理。F_contact与F_I_phys按原冻结实现存于载荷旋转坐标轴、各EEF参考点；G的力矩臂为同坐标轴的EEF−实际载荷COM。保留原1ms已完成测量反馈和current-state几何语义，不改控制器或投影时序。独立后处理从EEF、COM与旋转重建G，再计算I−Gᵀ(GGᵀ)⁻¹G，逐样本检查重构、零空间、幂等、对称和秩，数值容差与最大残差见`audit/PHYSICAL_INTERNAL_AUDIT.json`。

位置RMS、Peak、误差时序及位置阈值统计统一使用载荷COM；向量误差为实际COM减期望COM。实际和期望body位姿分别以各自姿态旋转同一个固定body→COM偏移。该位置评价修正不改变接触wrench参考点、抓持映射或测量时序。

Force/Moment RMS按n=2归一化，因此恰为旧stacked RMS/√2；姿态采用SO(3)短弧角。力矩率来自实际actuator_force完整序列1ms后向差分，17.000/26.000 s分别保留16.999/25.999 s真实前拍，不置零、不去峰。主表为全部12个关节通道的均方聚合。执行成本表保存每关节及总体RMS、峰值和入口跳变。

## 真实监测与数值审计

{safety}

MONITOR_ONLY只将原白名单raise替换成事件记录；NaN/Inf、BADQPOS/BADQVEL/BADQACC/BADCTRL、异常时间推进及不可恢复数值失败仍终止并保留有效前缀。完整36s不能解释为实物硬安全认证。每组完整事件、请求/实际力矩、关节范围与原solver审计位于`full/B*_full36/limit_*.json/csv`及raw对应状态。未降低噪声、改变种子、修改窗口或增益来获得更好结果。

## 正式图及可复算性

`fig_ablation_internal.pdf/png`为Circle阶段的力/力矩并排柱状图；`fig_ablation_position_tracking.pdf/png`为17–21 s位置误差曲线，显示时间平移为0–4 s，无平滑、参考线或删峰。坐标量采用式(74)–(75)的论文符号，配置标签为B0–B3；两图采用Times New Roman、70 mm宽度，PDF为矢量，PNG为1200 dpi。真实柱高、曲线数组、峰值和数据哈希存于`figures_data/`及`audit/FIGURE_DATA_AUDIT.json`，自动测试与主表和RAW核对。

## 工作区并行变化说明

{workspace_note}

## 适用范围

本轮一个固定随机种子、每配置一次，支持本工况的确定性双因素数值比较，不提供统计显著性或跨种子鲁棒性结论。Force与Moment可能不同向变化；跟踪收益与力矩率成本必须分别说明。仅有仿真，沿用原加速度与局部抓持旋转测量代理；未证明实物闭环稳定性、安全性或普遍性能最优。正文不以加权JI为主要证据。
'''
 (out/'ABLATION_RESULT_SUMMARY_ZH.md').write_text(text)
 command='python -B demo/run_ablation_b0_b3_paper_v3.py'
 (out/'REPRODUCE.md').write_text(f'''# Reproduce paper V3

```bash
cd {ROOT}
conda activate mujoco_warp_rl
{command} --output results/ablation_b0_b3_g2g5_paper_v3_replay
python -B demo/ablation/report.py --data results/ablation_b0_b3_g2g5_paper_v3_replay --output results/ablation_v3_report_replay
python -B demo/ablation/plot.py --data results/ablation_b0_b3_g2g5_paper_v3_replay --output results/ablation_v3_figures_replay
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OPENBLAS_NUM_THREADS=1 python -B -m pytest tests/demo/test_ablation_b0_b3_paper_v3.py -q -p no:cacheprovider
{command} --validate-only
```

默认输出`results/ablation_b0_b3_g2g5_paper_v3`已保存本轮真实数据。新FULL复现必须指定新的空`--output`，避免覆盖本轮或历史结果。默认入口依次执行四组从0s FULL、独立重算、两图生成、自动测试及最终数据审计。`--prepare-only`只冻结源码、参数和共同扰动并做无积分结构检查；`--run-prepared`只接受尚无RAW运行的已准备目录。

旧3Hz入口已归档到`archive/demo_retired_20261030/demo/demo_ablation_b0_b3.py`。新入口调用相同`demo/_ablation_b/experiment.py::_run_one`及原`attach_a4(group=...)`，只包装配置、记录和5.3原白名单监测；控制器算法文件未修改。未执行额外短窗控制实验。

`--postprocess-only`重算、绘图、测试和完整核验，不积分。两个单独后处理/绘图脚本只读既有RAW并写入新目录，通过导入隔离禁止加载仿真器和控制运行模块；所有论文数值与曲线只读raw/B*/closed_loop.npz。每组预抓取另存在raw/B*/pregrasp_timeseries.npz，结合全局索引和step_ledger.npz恢复36000步。原runner的完整原格式输出在full/及phase/，任务phase_id可从各组task_schedule.npz按global_index恢复。raw附加记录真实actuator_force、原requested、控制器状态和力矩重构分量，未在记录前裁剪。

控制源码快照在source_snapshot，SHA在SOURCE_SNAPSHOT_SHA256.json；实际新编排程序最终版本在pipeline_snapshot及audit/PIPELINE_SOURCE_HASHES.json。冻结MONITOR_ONLY源码单独存于frozen_policy，哈希等于5.3归档。环境、冻结参数、原数据及历史只读哈希、共享扰动SHA都保留。最终交付文件清单及读取/哈希核查见DELIVERY_MANIFEST.json和audit/DATA_INTEGRITY.json。
''')
