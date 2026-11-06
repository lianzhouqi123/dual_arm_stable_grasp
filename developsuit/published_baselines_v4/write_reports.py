"""P7-C4 reviewable reports, generated only in the new result tree."""
import json
from .shared_audit import OUT


def write(name,text):(OUT/name).write_text(text.strip()+'\n')
def table(headers,rows):return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|']+['|'+'|'.join(map(str,r))+'|' for r in rows])


def main():
    summary=json.loads((OUT/'shared_audit/BRANCH_SUMMARY.json').read_text())
    pairs=json.loads((OUT/'shared_audit/MATCHED_COMPARISONS.json').read_text())
    short=[r for r in summary if r['method']=='Carriero' and r['scope']=='short']
    chen=[r for r in summary if r['method']=='Chen']
    ct=table(['初态','分支','时长s','位置RMSE mm','姿态RMSE°','Internal力RMS N','Internal矩RMS Nm','JI','实际τ峰Nm'],
        [[r['state'],r['variant'],r['duration_s'],*[f'{r[k]:.6f}' for k in ['position_RMSE_mm','orientation_RMSE_deg','Internal_force_RMS_N','Internal_moment_RMS_Nm','JI','torque_peak_Nm']]] for r in short])
    ht=table(['初态','分支','位置RMSE mm','Internal力RMS N','Internal矩RMS Nm','JI','每臂刷新','交接后τ-rate RMS Nm/s'],
        [[r['state'],r['variant'],*[f'{r[k]:.6f}' for k in ['position_RMSE_mm','Internal_force_RMS_N','Internal_moment_RMS_Nm','JI']],r['arm1_torque_refresh_events'],f"{r['torque_rate_excluding_run_handover_RMS_Nm_s']:.4f}"] for r in chen])
    write('REPORT_zh.md','''
# P7-C4：针对性修正与真实闭环验证

**Carriero恢复短窗资格，并完成原0–17秒连续执行；最终为CARRIERO-SHORT-WINDOW-READY＋CARRIERO-PERFORMANCE-LIMITED。Chen仅验证事件开放诊断中的Internal物理作用，最终为CHEN-ADAPTATION-LIMITED＋CHEN-SOURCE-UNRESOLVED。没有运行36秒，没有运行Ours或Liu。**

Carriero只采用一套新速度PI伺服，保留C3原C1柔顺参数、分布式估计、一般null(G)和式19；没有加入低通、速度/力矩裁剪或额外Common/Internal控制器。S1/S2的NEW-OFF和NEW-ON均先250ms、再从自身完整状态续行至1s，所有分支安全且悬空。ON相对OFF的同1s Internal力RMS分别下降28.79%/8.09%，矩RMS下降4.36%/4.96%，JI下降9.11%/9.77%；位置RMSE增加32.51%/22.67%。原6–11ms快速力矩放大未再出现，四支峰值均低于10Nm，但不能以此声称原论文连续理论已推广。

通过短窗后，从原0秒运行共同预抓取，8.5秒起由独立Carriero接管，安全到10.5秒，再由自身原生状态续行到17秒。8.5–17秒位置RMSE2.8523mm、峰3.2865mm，姿态RMSE0.00966°、峰0.01180°，τ峰9.7373Nm；3mm/2°联合比例32.62%，末1秒位置RMSE3.0489mm，未通过完整任务精度。14.5–17秒平台支持力为0。没有独立连续Circle/Disturbance证据，S2仅为来自历史机械初态的Circle短窗。

Chen完整印刷DOB反例由独立代码逐样本复现，末抽样fhat=−2.0811074009；原式9/21/22及文字的符号与Internal处理不能唯一自洽，本轮没有选择DOB修正候选。保留式51整臂向量事件，未凭Fig9/Table3发明逐关节规则。仅一套原C3参数，S1/S2各运行native/open/open-motion-only，均50ms后原实例续至250ms，无安全异常。native每臂1次刷新，open每臂125次；每支通信仍为250个192B双向包，与事件次数分开。

开放门的Internal相对开放门motion-only，实际τ峰差S1/S2为0.00912/0.02897Nm，正式12D Internal分量峰差0.02179/0.03386（分轴单位N/Nm，不作混单位范数）；证明微小但非零的物理通道作用。它不是原生事件完整控制器资格。open相对native位置RMSE增加20.67%/12.61%，JI增加22.59%/16.60%；交接后τ-rate RMS从native的0变为约23.84/23.22Nm/s，未形成一致有益改善。Chen停止，不做1s或连续任务。

## 必须回答的问题

|Carriero问题|回答|
|---|---|
|1 新伺服消除差分力矩放大？|是，代码无参考速度差分/参考加速度路径，四短窗及0–17s未再快速放大；不能将其他刚性闭链风险视作已消除|
|2 新OFF独立稳定执行？|S1/S2各1s有限、悬空、安全，真实关节速度/EEF误差及基座补偿记录；Circle姿态误差仍偏大|
|3 ON可运行250ms及1s？|两初态均完成，checkpoint真实续行，无状态移植或裁剪|
|4 六维估计/修正正确？|11项回归及因果/功率测试通过，保留原上层，实际参考、dq与EEF响应完整记录|
|5 真实卸载？|同1s力/矩/加权JI均下降；S1前250ms力RMS反增18.18%，不能只挑有利窗口|
|6 是否增加其他成本？|位置误差增加，Circle姿态峰约4.93°；τ峰仍<10Nm，τ-rate没有同等级增大|
|7 继续完整任务？|值得保留为性能受限的适配基线，下一轮先检验从自身17s继续的Circle/扰动；本轮不36s、不调参|

|Chen问题|回答|
|---|---|
|1 DOB可由原定义唯一解决？|否；独立重现后确认源等效注入符号矛盾及式9的Internal项处理缺口，不能仅翻输出|
|2 修正候选与印刷版区别？|没有采用候选；全部物理分支为CHEN-PRINTED-DOB，未修改符号/增益|
|3 原生门为何抑制Internal？|计算的τI非零，但总held−computed范数仍小于包含Gamma的阈值，首次以后没有刷新|
|4 开放门验证物理作用？|是，仅诊断意义；与同开放门motion-only配对可测τ/真实Internal差异，未证明整体有益|
|5 原生事件可无改核心实现？|向量规则可实现并与C3输出一致；论文逐关节表格无法由该规则唯一推导，维持公开解释|
|6 完整六维趋稳可信？|尚无；DOB未数学资格、native Internal执行不足，S2误差增长；安全250ms不等于趋稳|
|7 更长连续任务？|不建议；停止此方向，不继续改阈值或关闭事件门冒充完整方法|

## 归档与边界

共11个主要真实分支（4个Carriero短窗、1个从零连续分支、6个Chen短窗），另8次10ms独立重放。所有终态原安全通过，8次重放逐位一致，250ms/10.5s共5个续行边界的机械状态与下一τ零误差。原始NPZ、native MjData/controller、源码副本、参数、通信、事件与图均完整保留。

入口时C3旧622项交付清单已有494项缺失，ZIP也无这些完整短窗；现存报告/指标、10ms重放、源码可读。本轮没有重建冒充旧raw，已登记缺口；入口现存777个历史文件全程哈希不变。C3旧OFF比较仅用标注为summary-only的保留指标，旧新下层不同，不能把差异全归于式19。

详见[下层设计](CARRIERO_LOWER_SERVO_DESIGN.md)、[ON/OFF配对](CARRIERO_ON_OFF_MATCHED_RESULTS.md)、[DOB原文一致性](CHEN_DOB_SOURCE_CONSISTENCY.md)、[事件门](CHEN_EVENT_GATE_AUDIT.md)、[开放门诊断](CHEN_EVENT_OPEN_DIAGNOSTIC.md)、[短窗](PHYSICAL_SHORT_WINDOW_RESULTS.md)、[连续资格](CONTINUOUS_QUALIFICATION.md)、[统一43行指标](COMPARISON_METRICS.csv)、[复现](REPRODUCE.md)。诊断不纳入正式文献性能排名。
''')
    write('IMPLEMENTATION_CHANGELOG.md','''
# 实际代码更改

所有新代码位于developsuit/published_baselines_v4/{carriero_2025,chen_2026}/；V3及旧结果只读。各真实分支source_at_run为当时完整源码，shared_audit/final_source为最终完整新版本，不只保存哈希。

Carriero：删除reference velocity→1ms差分acceleration→inverse dynamics路径及root acceleration差分；新增世界twist到6臂关节速度逆解、被动基座速度扣除、名义M加权PI速度伺服。保留式13/17/19、一般null(G)、原C1 KD/KP及重力测量处理、参考积分、SO(3)、原通信。增加250ms独立检查后原生续行，以及0–10.5–17s控制状态连续记录。

Chen：复制印刷DOB和全部原结构至新版本，新增单个force_refresh诊断开关；native计算不变，open每2ms刷新，motion-only仅在最终组合中省略Internal summand而仍计算其内部状态。新增原生事件判定/强制刷新独立flag、阈值计算前Gamma记录，奇数步flag不重复计数。未改DOB符号、参数或向量事件规则，未采用source-consistent候选。

首次物理积分前的修正均有development_revisions旧源/失败测试留档：Carriero OFF的SO(3)映射改用同刻重置后的名义参考，ON核心不变；孤立PI负载测试1s残差1.14e−6略超1e−6阈值，数学测试延长2s但增益不变。Chen从C1移植测试的10.5Nm硬编码改为本轮C3参数对应0.6Nm；这是测试口径错误，不是控制律修改。这些错误运行0个物理步，不算论文失败。

物理后仅增加分析、绘图、报告、独立重放和连续续行编排代码，执行kernel/参数未修改；11分支源核对通过。10.5–17续行模块的实际源码另存continuation_source_at_run，并明确不用于此前0–10.5。
''')
    write('CARRIERO_LOWER_SERVO_DESIGN.md','''
# 一种标准直接速度伺服

原式19全六维保留：xr_dot=xd_dot+KD^-1[KP(xd−xr)−QhatI]；QhatI=A(xr)^T hhatI，Vref=A(xr)xr_dot。局部rotvec的SO(3)左Jacobian使物理角速度/共轭力矩保持功率一致。一般null(G)决定、式13/17和KD/KP均与C3原C1相同。

本臂名义Pinocchio模型提供世界轴、同EEF点的Jq/Jbase，且base twist为根参考点世界[v,w]：

```
V_eef = Jq*dq + Jbase*vbase
dq_ref = solve(Jq, Vref − Jbase*vbase)
e_v = dq_ref − dq
I_tau[k+1] = I_tau[k] + .001*Mqq[k]*400*e_v[k]
tau = h_q + Mqq*40*e_v + I_tau[k+1]
```

Kv=40/s、Ki=400/s²，常M局部速度闭环特征s²+40s+400=(s+20)²；一套配置、零积分初值，未拷贝任何Ours/Liu控制状态。hq仅名义机器人臂和工具非线性/重力项，包含测得base速度影响，不包括载荷前馈、接触抵消或root加速度。未知承载及被动加速度由通用速度PI实际应对，不能称精确全耦合逆动力学。

Jq必须rank6且最小奇异值>=1e−5，直接求逆不降维，不设置经验刚度，不低通、不速度/力矩裁剪。原80Nm硬拒绝和执行器范围仍决定可执行性；servo_saturated全false表示本版本无主动裁剪，不能把硬拒绝算作饱和执行。未出现硬拒绝。

记录dq_ref/dq/error、Vref/实际twist、base drift、运动学逆解残差、M/h/PI分项、接触/估计/完整Internal。Jq*dq_ref+Jbase*vbase−Vref在短窗接近机器精度；它验证逆解，不等于实际速度完美跟踪。实际模型/测量混合相位和根加速度未知保持原状。

相对C3的实质差异是标准下层从加速度逆动力学改为速度PI，**没有修改论文柔顺结构**；原完美下层/有限弹性接触证明不自动适用。源码controller.velocity_kinematics、VelocityPI.output、Node.step；11项数学/接口回归通过。参数与源码在carriero/PARAMETER_AND_SOURCE_FREEZE.json。
''')
    write('CARRIERO_ON_OFF_MATCHED_RESULTS.md',f'''
# 新下层ON/OFF相同初态配对

OFF先行，两状态均250ms通过后各续至1s；再开启同一式19参数的ON，各250ms后从自身完整状态续行1s。250ms原生MjData/controller和旧阶段结果均保留，续行没有物理或控制状态重置。四组均双weld有效、平台支持力0、无裁剪、安全通过。

{ct}

同1s：S1/S2 ON的Internal力RMS分别−28.79%/−8.09%，矩RMS−4.36%/−4.96%，JI−9.11%/−9.77%；位置RMSE+32.51%/+22.67%。这说明作用没有被较低伺服带宽完全抹掉，但有任务精度成本。S1前250ms力RMS反而+18.18%，矩RMS−1.26%、JI−2.29%；所有窗口均输出，不能只报有利1s。S2 ON姿态峰4.93°，未达到2°。

C3原ON的6–11ms拒绝路径不存在于新控制代码，当前均实际1s、峰<10Nm，支持差分参考加速度是关键执行障碍的判断。不能把不同长度累计JI作新旧排名。旧C3-OFF的1s/250ms保留CSV对照单列OLD-LOWER，旧完整raw入口已缺，不能重新逐样本复核，也不把换下层的差异全归于柔顺。

![1s配对](shared_audit/figures/carriero_new_on_off_1s.png)

判定CARRIERO-SHORT-WINDOW-READY，后续从原0秒真实运行；未换第二套伺服、未扫描C2/C3。指标与初态相等验证在shared_audit/MATCHED_COMPARISONS.json；原始数据见carriero/short_windows/S*/NEW_ON|NEW_OFF/。
''')
    write('CHEN_DOB_SOURCE_CONSISTENCY.md','''
# 原文DOB一致性：不选择无唯一依据的修正候选

来源：主目录完整16页PDF，DOI10.1016/j.ins.2026.123607；原第6、9、13、14页渲染保存在chen/paper_audit，全文与原PDF仍位于只读C3来源目录，SHA见shared_audit/PAPER_SOURCE_INDEX.json。核对的是式9、21–24、26、30、46及变量定义，不仅是旧代码注释。

记h=Cbar*Xdot+Gbar，δ=fbar−fhat，U=λ1 sig^.5(S)+λ2 sig^1.2(S)+λ3hat sign(S)，S=Xdot−vσ。原式9：

```
Mbar*Xdd + h + fbar + tauI_actual = tau
vσ_dot = Mbar^-1(tau−h−fhat) + U                 [21]
S_dot = −Mbar^-1(δ+tauI_actual) − U
```

当Internal已另行去除或为0，便得到原式22的负号；在理想滑动S=0、Sdot=0时，sign等效注入满足varsigma=−Mbar^-1δ，而原紧接22的文字写正号。式26第一行又取正Mbar^-1δ，与22不一致。若21确实用总tau，22还漏了实际Internal项；换tau_motion或把Internal并入fbar均需要额外解释，不能当原定义已明示。

原式23的fhat=vd−λ4 Xdot，配印刷正非线性注入N(varsigma)，则

```
fhat_dot = λ4*Mbar^-1(δ+tauI_actual) + N(varsigma)
δ_dot = fbar_dot − λ4*Mbar^-1(δ+tauI_actual) − N(varsigma)
```

原式24只在去除Internal后相符，其收敛方向又依赖正/负等效注入选择。不能简单将最终fhat乘−1，因为46的+fhat本来与9的扰动方向一致。改变辅助变量定义、改变23注入、或改变第一观测器定义可产生不同修复，原文未唯一选择；本轮没有扫描符号/增益，也没有声称证明原论文全部算法失败。

独立重写完整标量plant+21+23+两自适应律+最终补偿：M=1,h=0,tauI=0,d=+1，vdot=tau−1，tau=−2v+fhat，dt=.0001，20000步。与旧保留NPZ的全部9类数组逐样本误差0；最后旧抽样fhat=−2.081107400874823、v=−1.039875156697202。旧数组每10步抽样且混合pre/post相位，真正2s更新后的fhat为−2.0843699830；本轮同时保存两时钟，不误报抽样末值为精确终态。

结论：CHEN-PRINTED-DOB严格保留；**CHEN-SOURCE-CONSISTENT-CANDIDATE未创建**，状态CHEN-SOURCE-UNRESOLVED。e2式38/39/43既有公开解释仍保留。本轮接口结构测试通过并不表示原固定时间DOB数学资格通过。

真实闭链不存在单独已知的源fbar输入，DOB真值误差填N/A。另提供DOB相对有效名义残差的RMS：以本地重构chart速度2ms离线差分形成r_total=tau_held−hbar−Mbar*xdd；它包含实际Internal、模型不匹配及差分误差，不能称原文真实外扰估计误差。没有用真实weld反力反馈控制。
''')
    write('CHEN_EVENT_GATE_AUDIT.md','''
# 原生事件与Internal执行链

完整式50先组合tau_computed=tau_motion+tau_internal，再式51判断并保持总tau。DOB、自适应、双环、Internal积分均每2ms更新，事件只控制真实τ刷新；奇数1ms物理步保持。peer为500Hz、1ms延迟因果包，独立于电机事件。

式51的i是机械臂索引，norm作用整臂六维，只有一个Gamma_i与触发时刻；按此每次该臂6关节共同刷新。Fig9与Table3列出不同关节次数，无法从式51唯一构造逐关节Gamma/阈值。原文叙述还与表中部分极值不符。本轮保持向量解释，不根据现象发明新规则。

从C3现存S1/S2各10ms原始重放重构motion、Internal、computed、held、applied及阈值，分项和、条件与实际保持代数误差近机器精度。旧完整250ms raw已在本轮入口缺失，旧matched JSON/事件统计只作保留摘要证据，不伪称重新逐样本验证。详情chen/C3_READ_ONLY_EVENT_GATE_AUDIT.json。

新C4两状态native完整250ms直接证据：Internal积分确实产生非零计算τI，峰S1 .005435Nm、S2 .017341Nm；阈值最小约.5463/.6000Nm，总held−computed误差未达到触发门槛。每臂125次计算/检查但仅首次1次刷新，因此后续Internal没有进入执行器。阈值使用**更新前Gamma**；旧日志Gamma是更新后值，重构时减dt*Gamma_dot恢复。

新完整执行链NPZ与JSON见chen/gate_reconstruction和NEW_FULL_WINDOW_EVENT_GATE_AUDIT.json。记录preGamma/threshold、native_event_condition_triggered、forced_open、actual event_triggered，区分“原判据会触发”和“诊断强制刷新”。125次刷新不等于peer250包，也不等于6×125个独立事件。

通信相位沿用C3：本地在t用旧状态计算控制，phat/vhat进行2ms Euler推进后发包，stamp=t、arrival=t+1ms，接收节点下一2ms计算时消费。包内是合法的一步内部预测，不是未来实测状态；日志phat/vhat记录本次计算前值。奇数物理步虽可收包更新age，但所保持τ仍使用上次计算的信息，不能用该age冒称τ使用了新包。
''')
    write('CHEN_EVENT_OPEN_DIAGNOSTIC.md',f'''
# 一次开放事件门的配对物理诊断

仅使用C3既有C3参数，无新增益、无DOB改号、无新事件解释。三标签：CHEN-NATIVE-EVENT；CHEN-EVENT-OPEN-DIAGNOSTIC（每2ms将计算总τ实际刷新）；CHEN-MOTION-ONLY-DIAGNOSTIC（同开放门，但最终不叠加τI；仍计算全部Internal状态）。后两者明确不是原论文完整方法。

S1/S2每支50ms通过后原实例续行250ms；6支均安全、悬空、weld有效，最高τ9.7452Nm。每支125次计算/检查/臂，native1次τ刷新/臂，开放门125次；双向250个192B包=48000B，age与事件分开记录。

{ht}

相同250ms开放门full相对开放门motion-only：S1实际τ分量峰差.009125Nm、Physical Internal分量峰差.021790；S2分别.028966Nm/.033862。力和力矩各有自身单位，不能将混合分量峰称为单一N指标。真实payload位置差峰18.5/58.1微米，说明控制作用可测而非只改变计算变量。

Internal增量的物理作用不等于显著有益：S1力RMS−.78%但矩RMS+.41%、JI+.81%；S2力RMS−5.43%、矩RMS−.45%、JI−1.00%。open对native整体JI反而+22.59%/+16.60%，位置RMSE+20.67%/+12.61%；交接后τ-rate RMS约23.84/23.22Nm/s，native为0。未根据不佳结果继续调阈值/翻DOB符号。

![真实作用与门](shared_audit/figures/chen_event_gate_and_real_internal_increment.png)

仅授予CHEN-EVENT-AUTHORITY-VERIFIED（诊断中可施加的部分证据），不表示原native机制已合格。DOB与原事件执行两道完整资格仍未过，最终CHEN-ADAPTATION-LIMITED，停止，不进入1s/从零连续。
''')
    write('PHYSICAL_SHORT_WINDOW_RESULTS.md',f'''
# 真实短窗统一结果

S1@16s、S2@19s为原C1已审计悬空机械状态，原生缓存恢复，前100ms与初态实际平台支持力/冲量0。控制器全部独立初始化；原snapshot ctrl只用于原测量链和评价首步torque-rate，未作为新控制补偿或积分初值。

{ct}

{ht}

模型、被动基座、grasp/weld、任务及扰动、原Physical Observer均不改；MuJoCo1ms（显式覆盖XML默认2ms），Carriero1ms计算/100Hz peer，Chen2ms计算/500Hz peer，均1ms通信延迟。只12臂电机驱动，原80Nm严格拒绝，无限幅续跑。没有Ours/Primary/H1/RBF或Liu算法补偿。

正式评价使用scratch刷新后的原Physical Observer、真实payload及完整12D Physical Internal。位置/姿态为3D范数RMS，另列六轴；力/矩RMS分别两臂6分量堆叠，峰同时提供单臂和堆叠。JI=0.5dtΣ||W FI12||²，矩权4.523821833545546。预载及静态operation偏差沿用原统一函数，不能把本地估计直接叫正式Internal。反馈先搬参考点与转对象轴后才比较。

43行CSV包含50/250ms、Carriero1s及连续阶段、明确标记的旧OFF摘要。相同初态/长度配对见MATCHED_COMPARISONS.json；不同长度JI不排名。τ-rate既列含首步交接，也列剔除真实run首交接后的成本。恢复时间与完整36s成功率为N/A。

所有原始时序和terminal/controller/source完整保存；8次10ms独立native重放逐位一致，11支终态安全和源码核对通过。在线缓存raw F/T/site/root通常为t−1ms，名义补偿t、fresh评价t，保留原相位；t记录的有效τ实际作用[t,t+1ms)。数值1kHz/500Hz并非硬实时承诺，真实测量+控制耗时见CSV，离线scratch评价/I/O不含其中。

![Chen三分支](shared_audit/figures/chen_native_open_motion_matched.png)
''')
    write('CONTINUOUS_QUALIFICATION.md','''
# Carriero从零连续资格；Chen停止

Carriero短窗资格先登记SHORT_WINDOW_READY_DECISION.json，再运行原0秒hold/align/close共8500个真实1ms步。共用预抓取为原IK/computed-torque准备流程；8.5秒weld启用后完全接管为Carriero+新速度PI，无Ours控制状态。0–10.5和10.5–17属于同一真实历程，原生checkpoint/controller继续，未从历史Ours机械状态重启。

|阶段|位置RMSE mm|位置峰mm|姿态RMSE°|Internal力RMS N|Internal矩RMS Nm|τ峰Nm|
|---|---|---|---|---|---|---|
|8.5–10.5|1.59079|3.09299|0.004212|0.29940|0.15179|9.73728|
|8.5–17|2.85232|3.28649|0.009659|0.75490|0.24781|9.73728|
|14.5–17|2.99545|3.05197|0.010339|0.43891|0.38082|9.16070|

表中正式全精度以CSV为准。17s末态安全，14.5–17平台支持力0；8.5–17联合3mm/2°比例32.62%，最后1秒比例0，位置偏差约3.05mm未消除，故PERFORMANCE-LIMITED。阶段完成与性能达标分开，不能称“正式任务通过”。

原始pregrasp8500步和独立控制8500步均保存；10.5s续行边界qpos和下一τ逐位重构一致，17s checkpoint可用于后续独立自身状态检验。没有本轮从零连续Circle或Disturbance，S2来自历史快照的短窗不能替代之。本轮按要求停止17，不36秒、不借此再调增益。

![从零到17s](shared_audit/figures/carriero_continuous_to17s.png)

继续决策：值得保留当前冻结实现，下一轮先评估自身17s之后运动/外扰；3mm/2°不足作为性能现象透明报告。Chen未得到DOB数学一致性与native Internal执行资格，未延长1s，也没有从零连续分支；开放事件诊断不可替代完整文献方法。
''')
    write('PARAMETER_AND_SOURCE_FREEZE.md','''
# 参数、源码及输入冻结

Carriero唯一新伺服Kv40/s、Ki400/s²，质量加权PI，零积分，禁止参考加速度/强低通/裁剪；上层精确保留C3原C1，包括KD/KP旋转尺度、k0、100Hz消息。没有额外C2/C3候选。参数及初始/物理前代码更正记录见carriero/PARAMETER_AND_SOURCE_FREEZE.json和development_revisions。

Chen唯一原C3参数：rate=.1、delta2=.1、其他C3值逐项相同；只预定义native/open/open-motion-only三个标签，不增加DOB候选或事件阈值。冻结JSON见chen/PARAMETER_AND_SOURCE_FREEZE.json。2ms计算、1ms积分、500Hz peer/1ms延迟都不变。

运行前每分支保存完整source_at_run与hash、参数；shared_audit/final_source保存最终完整V4代码，代码版本为旧git HEAD+明确新源码SHA，不把未提交文件当已提交版本。连续续行的编排源码额外封存，其执行kernel与最初相同。

受保护入口777文件包括现存V0–V3代码/结果、Ours/Liu、模型、原PDF、C3 ZIP。PROTECTED_FILES_HASH_AUDIT.json逐项核查本轮无变化；入口C3清单缺494项单列C3_PREEXISTING_AVAILABILITY.json，不掩盖既有缺口，不从缺失数据虚构性能。

新交付ARTIFACT_SHA256.json覆盖完整代码、报告、原始数据、pickle、图等（不含清单自身）。原模型/旧sensor/评价/schedule等依赖hash在FROZEN_SHARED_INPUTS与受保护清单，不进行旧归档写入或重新仿真Ours/Liu。
''')
    write('FAILURE_AND_SAFETY_RECORD.md','''
# 失败、安全与停止

11个主分支、8个10ms重放均无原硬安全拒绝，所有terminal独立通过有限性、weld、solver、80Nm/执行器规则。主要Carriero0–17秒也无请求或施加超限；所有请求/实际τ逐样本分列，没裁剪、没重启拼接。无安全事件不等于精度达标或DOB理论合格。

Carriero四短窗250ms续行至1s，连续10.5续行至17均保留旧阶段run_result和原生checkpoint；5个边界qpos/下一τ完全一致。保存完整失败结构接口，即使本轮没有拒绝，不将历史C3请求写入本轮actual。

物理前有两个测试移植/终止条件问题和一个OFF参考映射相位错误，已保存旧源码/log并更正：PI独立数学测试检查渐近值过早，延长数学测试；C1阈值测试改成固定C3期望；OFF映射使用当前名义参考。均0物理步、参数不变，不计文献失败。Carriero最终11 tests、Chen8结构tests＋native接口/门开关测试通过，但DOB数学源性质仍未通过。

停止理由：Carriero按本轮上限止17s，连续精度与Circle短窗仍受限，未宣称完整任务成功。Chen源推导未唯一自洽，原生事件抑制Internal增量，开放门成本/性能不一致改善，按一次诊断预算止250ms，不重复扫描或重设控制框架。

既有C3完整raw在入口缺失494项，ZIP亦不含；新证据完整保存并单独命名，不补写旧结果。所有现存历史777文件哈希不变。
''')
    write('REPRODUCE.md','''
# 复现

工作目录/home/yinwz4/vscode_project/dual_arm_stable_grasp；Python=/home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python。每条命令带PYTHONDONTWRITEBYTECODE=1；以下用$P7_PY保存解释器路径，勿覆盖系统HOME等变量。原结果目录存在时真实runner拒绝覆盖，重放也拒绝已有目标；完整复现请在独立工作副本/新输出根中进行，保留本归档。

```bash
P7_PY=/home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python
PYTHONDONTWRITEBYTECODE=1 "$P7_PY" -m developsuit.published_baselines_v4.shared_audit
PYTHONDONTWRITEBYTECODE=1 "$P7_PY" -m developsuit.published_baselines_v4.carriero_2025.test_interfaces
PYTHONDONTWRITEBYTECODE=1 "$P7_PY" -m developsuit.published_baselines_v4.chen_2026.source_audit
PYTHONDONTWRITEBYTECODE=1 "$P7_PY" -m developsuit.published_baselines_v4.chen_2026.test_equations
PYTHONDONTWRITEBYTECODE=1 "$P7_PY" -m developsuit.published_baselines_v4.chen_2026.test_event_open
PYTHONDONTWRITEBYTECODE=1 "$P7_PY" -m developsuit.published_baselines_v4.chen_2026.test_live_interface
```

Carriero先两状态OFF250ms再各resume1s；OFF通过后ON同样。下例S1，S2相同：

```bash
PYTHONDONTWRITEBYTECODE=1 "$P7_PY" -m developsuit.published_baselines_v4.carriero_2025.run short --state S1 --off
PYTHONDONTWRITEBYTECODE=1 "$P7_PY" -m developsuit.published_baselines_v4.carriero_2025.resume --state S1 --off
PYTHONDONTWRITEBYTECODE=1 "$P7_PY" -m developsuit.published_baselines_v4.carriero_2025.run short --state S1
PYTHONDONTWRITEBYTECODE=1 "$P7_PY" -m developsuit.published_baselines_v4.carriero_2025.resume --state S1
```

原0–10.5调用carriero_2025.run.branch(C1,'continuous',compliance=True,max_end=10.5)；检查真实结果后调用continue_continuous续至17。不得把CLI默认可调用范围当资格许可，严禁本轮36s。原0–8.5仅共同预抓取，8.5后完全独立Carriero，无旧Primary。

Chen每个S1/S2运行三mode：

```bash
PYTHONDONTWRITEBYTECODE=1 "$P7_PY" -m developsuit.published_baselines_v4.chen_2026.run_physical --state S1 --mode CHEN-NATIVE-EVENT
PYTHONDONTWRITEBYTECODE=1 "$P7_PY" -m developsuit.published_baselines_v4.chen_2026.run_physical --state S1 --mode CHEN-EVENT-OPEN-DIAGNOSTIC
PYTHONDONTWRITEBYTECODE=1 "$P7_PY" -m developsuit.published_baselines_v4.chen_2026.run_physical --state S1 --mode CHEN-MOTION-ONLY-DIAGNOSTIC
```

各原实例50ms原安全通过后继续250ms，保存50ms checkpoint；无DOB候选/无1s/无连续。真实物理实例串行，互不共用controller/MjData。

离线重算：模块analyze、plots、write_reports。verify_runs会额外执行8个独立10ms重放并查11终态，需物理槽空闲且新重放目录，不得在归档中反复覆盖。所有结果的源码副本/参数/时间序列/通信事件/native状态/阶段lineage均需随附。环境信息及最终source/输入/产物哈希在shared_audit。

正式指标只从实际接收后执行的pre-step行产生；首交接τ-rate另列，拒绝请求不混作applied。offline DOB有效残差不是已知真实fbar。旧C3完整短窗缺失不能通过重跑伪造旧raw，本轮native复制是新的C4证据。所有诊断不得进入正式论文排名。
''')
    # Separate method entry points without duplicating large raw data.
    write('carriero/REPORT_zh.md','见[总报告](../REPORT_zh.md)、[新下层](../CARRIERO_LOWER_SERVO_DESIGN.md)、[配对](../CARRIERO_ON_OFF_MATCHED_RESULTS.md)、[连续17秒](../CONTINUOUS_QUALIFICATION.md)。最终CARRIERO-SHORT-WINDOW-READY＋CARRIERO-PERFORMANCE-LIMITED；保留唯一伺服/C1配置，无36秒。')
    write('chen/REPORT_zh.md','见[总报告](../REPORT_zh.md)、[DOB源一致性](../CHEN_DOB_SOURCE_CONSISTENCY.md)、[事件门](../CHEN_EVENT_GATE_AUDIT.md)、[开放门诊断](../CHEN_EVENT_OPEN_DIAGNOSTIC.md)。最终CHEN-ADAPTATION-LIMITED＋CHEN-SOURCE-UNRESOLVED，诊断事件物理作用已验证；未采用DOB候选，不1秒/不连续。')
    print('C4 reports generated')


if __name__=='__main__':main()
