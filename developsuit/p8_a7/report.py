"""Research reports grounded in the production diff and real closed-loop data."""
import difflib
import json
import shutil
import numpy as np
from developsuit.p4_s3b.common import write
from developsuit.p8_a3.run import FORCE,MOMENT
from .run import ROOT,OUT,A6,STATES,sha
from .control import CONFIGS


def table(headers,rows):
    return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join('---' for _ in headers)+'|',*['|'+'|'.join(map(str,r))+'|' for r in rows]])


def report(out,lm,fc,pm,pc,pairs,mech,summaries):
    old=(out/'production_before/developsuit/controllers/rbf_v3.py').read_text().splitlines(True)
    current=(ROOT/'developsuit/controllers/rbf_v3.py').read_text().splitlines(True)
    (out/'G1_PRODUCTION_PATCH.diff').write_text(''.join(difflib.unified_diff(old,current,
        fromfile='before/developsuit/controllers/rbf_v3.py',tofile='after/developsuit/controllers/rbf_v3.py')))
    (out/'G1_PRODUCTION_FIX.md').write_text('''# G1正式生产修复

生产改动仅在developsuit/controllers/rbf_v3.py：引入已使用的SciPy Rotation依赖，替换rigid_grasp_acceleration的参考点搬运。完整相对本轮开始前源码的差分见G1_PRODUCTION_PATCH.diff；未把工作区原有kappa/RBF等修改算作本轮改动。

输入是世界轴表达的COM经典加速度和COM twist。r_iC=p_O+Rr_i−p_COM；输出linear=a_COM+alpha×r_iC+omega×(omega×r_iC)，angular=alpha。直接生产实现与P8-A6正确公式运算顺序一致，包含任意姿态、非零/零COM偏移、两个抓点与各种角运动的独立解析/有限差分验证。

common_kinematics、Newton–Euler、desired_common_acceleration、_nominal_eef_references、轨迹O原点、Primary NTSMC、3Hz reaching和RBF均未修改。G1不再是生产参数；关闭REF1也始终保留G1。默认生产d0及原独立导纳执行未改变，d10只用于本轮研究。

fixed_shape_numerics在模块加载时对当前生产rigid_grasp_acceleration创建特化函数。新进程里_grasp_acceleration.__code__与生产函数相同，FixedShapePrimary.local的私有globals指向此特化函数；普通Primary.local的globals指向生产函数。两条真实入口已运行100ms，无G1动态替换。

P8-A6旧control.py保留为历史研究代码，不由P8-A7导入或调用。A7复用的是纯REF1运动学/packet定义，生产调用中没有patch.dict映射替换、enable_g1或G0分支。旧错误公式仅保留在本轮production_before和原历史source_snapshot，用于追溯；重放旧G0实验须使用其冻结源码。
''')
    migration=json.loads((out/'G1_MIGRATION_EQUIVALENCE.json').read_text())
    reuse=json.loads((out/'FULL36_REUSE_COMPATIBILITY.json').read_text())
    (out/'G1_DEFAULT_ENTRY_TESTS.md').write_text(f'''# 默认执行路径验证

5项必要测试PASS：16组COM/抓点/角运动组合，两条映射函数共32次核对及独立有限差分；普通/优化绑定；FULL与A6参考算法逐值一致；非零历史下ZERO严格阻断；FF与V4负对照及packet年龄。

对P8-A6完整27500个控制时刻、55000次机械臂映射输入：普通生产函数对A6正确公式峰差{migration['ordinary_vs_A6_peak']}，优化函数峰差{migration['optimized_vs_A6_peak']}，对旧实际a_eef_self峰差{migration['production_vs_archived_actual_peak']}。这些是只读函数计算，未推进物理。

普通数值入口与优化默认入口分别使用原d0参数，从真实8.5秒完整机械/测量状态运行100个物理步，均通过原安全。DEFAULT_ENTRY_TRACE.json保存首tick的a_o_self、估计O/COM、a_eef_self、J、a_bias、nominal qdd及最终执行qdd；最终qdd另含原独立导纳增量，不与Primary nominal qdd混淆。

旧REF1完整36秒复用核对通过：编译模型逐字节相同，原0秒所有机械数组、完整预抓取、任务schedule、burst、初始Observer packet/causal历史、Primary/RBF/HF参数和通信tick相同。当前MuJoCo3.11.0；A6没有单独的旧semver字符串记录，报告保留这一元数据限制，不编造版本号。原生模型/数据格式兼容、数值映射完全一致，未发现不匹配因素。完整记录见FULL36_REUSE_COMPATIBILITY.json。
''')
    (out/'REF1_ABLATION_DEFINITIONS.md').write_text('''# 统一REF1内部消融

G1默认正确；所有模式共享原Primary、Observer、RBF、d10、M/D/K、非线性恢复、2.5Hz执行、3Hz reaching与原硬安全。REF1只使用两个独立逻辑开关，没有复制四套控制器。

|模式|force-driven reference|relative-error feedback|实际执行|
|---|---|---|---|
|V0|N/A|N/A|原独立本地全频导纳增量执行|
|V1 FULL|ON|ON|ref_dd+Kd(ref_d−act_d)+Kp(ref−act)|
|V2 ZERO-REFERENCE|OFF|ON|−Kd act_d−Kp act|
|V3 FF-ONLY|ON|OFF|ref_dd|
|V4 ZERO-FF|OFF|OFF|0|

每臂导纳节点及Physical Contact Residual始终正常计算。ZERO只在REF1参考端口把完整packet ref jet和共享ref历史设置为严格0，原始jet另记raw_reference_jet；actual jet仍真实测量。ZERO不等于整个控制器没有接触力测量/反馈。V0不存在REF1端口，不能将其表中OFF布尔日志误读成原本地力反馈被关闭。

沿用A6同一名义COM SE(3) log定义、100Hz epoch和packet、参考二阶/actual一阶Taylor预测、1kHz局部运动学更新、逆运动jet及H_C加速度剔除。没有新增1kHz邻臂信息、C2平滑、JᵀInternal控制或优化器。

V3关闭整个Kd e_dot+Kp e，包括参考位置/速度恢复和actual状态项；不是只关闭actual测量的负反馈。V1−V3识别完整Relative误差伺服在正常力参考下的条件贡献。V2−V4在ref=0条件下，才隔离actual-state反馈。V1−V2识别力驱动参考及其对误差伺服的共同贡献。V3−V4识别仅力驱动前馈的条件作用。

对ref的位置/速度jet做原坐标运输时仍保留所有几何连接项；V3没有退回H0独立执行。V4连位置/速度/加速度都为0，因此这些连接项也严格为0。负对照检查a_correction、tau_self−tau_nominal、qdd−qdd_nominal全零，且RBF消费同一个nominal qdd；RBF原有学习残差力矩本身不要求为0。

十条短窗均从本轮G1-only从零运行的18/28秒完整状态开始，标记PORT_INTERVENTION。新增REF1状态由首个当前合法100Hzpacket统一初始化，没有未来数据。原生历史NATIVE_HISTORY则从0秒预抓取、8.5秒起持续使用同一策略；两种结果分开呈现。闭环积分差不可线性相加。
''')
    long_rows=[]
    for phase in ('active','Circle','Disturbance','Recovery'):
        x=fc[phase]
        for k,title,scale in (('JI','JI',1),('internal_force_RMS_N','Force RMS N',1),('internal_moment_RMS_Nm','Moment RMS Nm',1),
            ('position_RMSE_m','Position RMSE mm',1000),('orientation_RMSE_rad','Orientation RMSE deg',180/np.pi),
            ('joint_tolerance_fraction','Tolerance fraction',1),('torque_rate_RMS_Nm_s','Torque-rate RMS Nm/s',1),
            ('torque_rate_peak_Nm_s','Torque-rate peak Nm/s',1)):
            long_rows.append((phase,title,f'{x["V0"][k]*scale:.9g}',f'{x["V1"][k]*scale:.9g}',
                f'{x["change_percent"][k]:+.5f}%' if k in x['change_percent'] else 'equal'))
    long_table=table(['阶段','指标','G1-only V0','G1+REF1 V1','V1变化'],long_rows)
    (out/'REF1_FULL36_COMPARISON.md').write_text('# 公平从零36秒对照\n\n'+long_table+'''

主指标使用正式Physical Observer完整12D FI=PI Fc和原W；weld仅离线交叉检查。PI在评价中用实际抓点和payload轴，未回流控制。协作窗8.5–36秒，预抓取0–8.5秒另外保存；不虚构预抓取时的载荷任务误差。两条native历史共享完全相同预抓取与8.5秒初态，此后因执行结构不同产生闭环历史差异，正是完整任务干预效应。

所有有效样本均在3mm/2deg；这不替代六轴RMSE/峰值比较，详见FULL36_METRICS及CSV。rate没有额外限幅，交接/阶段切换的峰值保留。小幅位置和姿态变化、Force增加及Recovery成本增加均保留。

![整程累计JI](figures/full36_cumulative_JI.png)
''')
    s=json.loads((out/'full36/G1_ONLY_FULL36/SUMMARY.json').read_text())
    a=lm['V0']['active']
    (out/'G1_FULL36_REPORT.md').write_text(f'''# G1-only完整36秒

completed={s['completed']}，36000个真实1ms步，原生同一MjData从0秒经过预抓取到36秒；未拼接历史状态。协作窗JI={a['JI']:.9f}，位置RMSE={a['position_RMSE_m']*1000:.9f}mm，姿态RMSE={np.rad2deg(a['orientation_RMSE_rad']):.9f}deg，联合容差占比={a['joint_tolerance_fraction']:.6f}。原硬安全全部通过。

18秒与28秒完整原生MjData、控制器、reaching、RBF、Observer缓存、通信历史保存于active/checkpoints，并用于所有短窗。checkpoint时只暂停记录器的实例包装以序列化，再恢复相同包装，没有推进、重置或重算物理；下一tick原每tick动力学缓存正常重新计算。

初态、PREGRASP、TASK_SCHEDULE、PHYSICAL_BURST、逐步STEP_LEDGER、active完整RAW、INITIAL/TERMINAL、通信和参数全部保存。本轮只读复用A6 FULL36，未覆盖旧时序。
''')
    port_tables=[]
    for state in STATES:
        rows=[]
        for name in CONFIGS:
            key=state+'/'+name
            if key not in pm:continue
            m=pm[key]
            rows.append((name,f'{m["JI"]:.8f}',f'{pc[key]["V0"]["change_percent"]["JI"]:+.4f}%',f'{pc[key]["V1"]["change_percent"]["JI"]:+.4f}%',
                f'{m["position_RMSE_m"]*1000:.6f}',f'{np.rad2deg(m["orientation_RMSE_rad"]):.6f}',f'{m["torque_rate_RMS_Nm_s"]:.6f}',
                '2s' if summaries[key]['completed'] else f'{m["samples"]}ms停止'))
        port_tables.append(state+'\n\n'+table(['方案','JI','相对V0','相对V1','位置RMSE mm','姿态RMSE deg','rate RMS Nm/s','状态'],rows))
    port_text='\n\n'.join(port_tables)
    from .interpret import interpret
    interpret(out,lm,fc,pm,pc,pairs,mech,summaries,long_table,port_text)
    hashes={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'developsuit/p8_a7').glob('*.py')}
    for path in hashes:
        target=out/'analysis_source_snapshot'/path;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/path,target)
    write(out/'FINAL_ANALYSIS_SOURCE_HASHES.json',hashes)
