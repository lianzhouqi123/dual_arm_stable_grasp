# CoMLA 第五章 V-A / V-C 参数与实现溯源审查

审查日期：2026-11-09（Asia/Shanghai）；项目：`/home/yinwz4/vscode_project/dual_arm_stable_grasp`；环境：`mujoco_warp_rl`。

只读边界：读取源码、冻结快照、JSON、原始日志和本地参考PDF；未导入项目控制模块，未加载checkpoint，未调用MuJoCo、未积分、未重跑实验、未重算跟踪或力性能指标。仅新增本报告与配套JSON。时间戳/开关/静态宽度核对属于配置审查，不产生新的实验结果。

## 1. Executive Summary

当前生产CoMLA入口为 `demo/demo_local_fullband_admittance_full_demo.py`，正式执行是 `ExperimentRuntime` 初始化后由 `FastFullBandAdmittanceController.attach_a4(group="B0")` 接管；Primary为 `RBFV3Controller`，快速路径实际使用等价的 `FixedShapePrimary`；Secondary为 `PowerDualAdmittance` 与 `execute_local`；逐臂执行补偿为 `RBFV3LocalArm`。控制版本：`A4_LINEAR_POWER_DUAL_G1_LOCAL_EEF_PD_1KHZ_G2G5`。[E06](#e06)、[E07](#e07)、[E08](#e08)、[E09](#e09)、[E11](#e11)、[E27](#e27)

第五章三方法共同正式入口为 `demo/demo_ch5_3_comparative_studies.py`，通过冻结快照worker执行。CoMLA调用生产同一attach路径；Liu调用 **v2 `LiuAdapted`**；Carriero调用 **v4/carriero_2025 `CarrieroAdapted`**。早期equation-only Liu、历史普通速度P伺服、其他姓氏基线及Carriero旧CLIK执行均不能冒充本次版本。[E01](#e01)、[E02](#e02)、[E03](#e03)、[E04](#e04)、[E36](#e36)

**正式结果有两个候选，场景必须区分；控制参数不存在二义性。** 新复合任务报告明确指向C25；旧独立入口及README还保留历史默认目录，论文实际表III输入未在本仓库手稿中给出，故本报告不替写作项目决定采用哪套表。公共参数均适用于两套，通信与状态相位也逐套核验。
| 实验ID | 现存完整归档 | 启动记录与实际任务 | 完整性/对应关系 |
|---|---|---|---|
| C25_20261108 | `results/circle_with_noise_20261108/comparison` | 2026-11-08 22:43:45 +08:00；CLI显式`--scenario circle_with_noise`；0–25s，17–25s圆轨迹与噪声重叠 | 三方法各25000步、8500步预抓取、16500帧控制；383项冻结源码哈希全部通过 |
| C36_20261106 | `results/comparison` | 2026-11-06 16:52:58 +08:00；当时旧默认任务；0–36s，17–25s circle、26–32s扰动 | 三方法各36000步、8500步预抓取、27500帧控制；381项冻结源码哈希全部通过 |

两套 `Proposed_frozen_parameters.json`、`configs/LIU.json`、`configs/CARRIERO.json` 完全相同；核心控制文件哈希也一致。当前工作区核心控制路径与C25快照相同，但工作区已有用户未提交修改，不能用当前HEAD代替当时完整运行版本。归档的`experiment=...20261030`和`full/*_full36`是沿用名称，不表示实际运行日期或时长。[E31](#e31)、[E32](#e32)、[E33](#e33)

可立即填写：表I全部确定数值/矩阵、逐臂RBF学习率和关节增益、两基线主要增益、执行与通信周期。**需特别披露**：CoMLA 0ms与基线1ms传输不同；Liu修正25Hz；基线几何缓存滞后一步；正式比较80N·m仅监测且没有力矩/变化率裁剪；预检2ms不是实际1ms。原表提供的3Hz、0.03、M/D/K、444.1322、56.5487均核对正确。式(33)常刚度线性导纳与正式执行一致。

证据等级：**CONFIRMED**=正式冻结配置+实际计算路径/既有日志可闭合；**CODE_ONLY**=源码/设计说明存在但未证明是正式执行设置；**ARCHIVE_ONLY**=仅历史记录证明；**MISMATCH**=与给定论文记录、易误用元数据或常见错误表述冲突；**NOT_FOUND**=证据不足。数值确认与单位/生成历史确认分别标记；未把“有定义”当作“有效”。

## 2. Table I — CoMLA Parameters

以下六维向量均按 **[X,Y,Z,Rx,Ry,Rz]**；关节增益按 **[q1,…,q6]**。向量用于表示对角矩阵，`I₆`表示六维单位阵。NTSMC、M/D/K、本地EEF KP/KD两臂相同；**关节执行增益、RBF归一化、中心、宽度、学习率和投影半径两臂不同**。表中采用足够有效位，配套JSON保留冻结文件全精度。
| 论文参数（原顺序） | 实际值 | 单位 | 源码及论文机制 | 证据/状态 |
|---|---|---|---|---|
| Λ₁、Λ₂ | Λ₁=[1.36, 58.62068966, 58.62068966, 1.7, 1.7, 1.7]；Λ₂=[0.07241011604, 3.121125691, 3.121125691, 0.09051264505, 0.09051264505, 0.09051264505] | s⁻¹（两者） | NTSMC_LAMBDA_1/2 → controller.v3.lambda1/2；式20–24 | [E06](#e06)、[E09](#e09)、[E22](#e22)；CONFIRMED |
| ℓⱼ、α、εψ | [0.01, 0.01, 0.01, 0.1, 0.1, 0.1]；α=0.6；εψ=0.05 | ℓ前三m、后三rad；α/εψ无量纲 | NTSMC_ERROR_SCALE/ALPHA/EPSILON；式20–24 | [E06](#e06)、[E09](#e09)、[E22](#e22)；CONFIRMED |
| Kᵣ、Kₛ、ϕ | Kᵣ=[5, 29, 29, 2, 2, 2]；Kₛ=[0.005, 0.15, 0.15, 0.0025, 0.0025, 0.0025]；ϕ=[0.02, 0.05, 0.05, 0.06, 0.06, 0.06] | Kᵣ前三N·s/m、后三N·m·s/rad；Kₛ前三N、后三N·m；ϕ前三m/s、后三rad/s | NTSMC_KR/KS/PHI；到达项输出为广义力；式20–24 | [E06](#e06)、[E09](#e09)、[E22](#e22)；CONFIRMED |
| Kᵥ,ᵢ、Kᵦ,ᵢ | 臂1：Kᵥ=[0.0122777704, 0.004329335942, 0.002757412595, 0.001150856965, 0.0008384423461, 5.217618802e-05]；Kᵦ=[0.07731933409, 0.29798258, 0.05527777685, 0.01445823051, 0.02286968552, 0.005458108869]<br>臂2：Kᵥ=[0.01291702186, 0.001728306492, 0.004469084345, 0.001421839032, 0.0003916802302, 5.601825073e-05]；Kᵦ=[0.07514696683, 0.2516877843, 0.04308160775, 0.01288545702, 0.03079196432, 0.00172837243] | Kᵥ: N·m·s/rad；Kᵦ: N·m | JSON arms[].ks → config.kv（不是NTSMC_KS）；arms[].kb；式26–30 | [E09](#e09)、[E10](#e10)、[E25](#e25)；CONFIRMED |
| ϕq,ᵢ、κ | 臂1ϕq=[2.271833825, 5.403179557, 4.627905353, 5.106589914, 8.408011635, 7.337612003]<br>臂2ϕq=[2.043239876, 12.38458554, 2.660789707, 3.955908328, 16.77248713, 6.854544371]；κ=2 | ϕq:rad/s；κ:s⁻¹ | arms[].boundary_layer；virtual_reference_kappa；式26–30 | [E06](#e06)、[E09](#e09)、[E25](#e25)；CONFIRMED |
| Nᵢ,ᵦ、cᵢ,ᵦ,ₖ | 组序[M,C,B,G]：[64,96,96,64]；中心维度[6,12,12,9]；两臂独立冻结坐标见E25 | 基数/归一化中心均无量纲 | arms[].blocks.{M,C,B,G}.centers；式27–30；生成溯源边界见2.2 | [E09](#e09)、[E25](#e25)、[E26](#e26)；坐标/基数CONFIRMED；原始seed NOT_FOUND |
| σᵢ,ᵦ,ₖ | 逐中心、逐臂不同；σₖ=max(median(8个最近非自身中心距离),10⁻³)，范围见2.2 | 归一化特征距离，无量纲 | arms[].blocks.*.widths；高斯exp[-d²/(2σ²)] | [E09](#e09)、[E25](#e25)；CONFIRMED |
| γᵢ,ᵦ、σW | 臂1[M,C,B,G]=[0.008910179033, 0.01652517017, 0.01907908489, 0.01078217136]<br>臂2=[0.00819151594, 0.01380026568, 0.01620019171, 0.00966439704]；σW=0.001 | 源码尺度化自适应系数；σ源码称无量纲，独立SI约定未闭合 | arms[].gamma；sigma；实际−γψsᵀ−σγW；式29–30 | [E09](#e09)、[E10](#e10)、[E25](#e25)；数值CONFIRMED，独立SI NOT_FOUND |
| f_f | 3 | Hz（ω_f=2πf_f=18.84955592rad/s） | SELF_REACH_CUTOFF_HZ → reach_cutoff_hz；仅到达加速度低通 | [E06](#e06)、[E09](#e09)、[E22](#e22)；CONFIRMED |
| λJ | 0.03 | 未显式量纲归一化几何Jacobian的数值正则化参数 | SELF_JACOBIAN_DAMPING；Jᵀ(JJᵀ+λJ²I)⁻¹ | [E06](#e06)、[E09](#e09)、[E28](#e28)；CONFIRMED |
| diag(MH,ᵢ) | [27.08058514, 7.034066692, 2.227592805, 0.2700156761, 0.6466482043, 0.4238013815] | 前三kg；后三kg·m²（rad按SI无量纲） | HF_M → parameters.M；式33 | [E06](#e06)、[E07](#e07)、[E22](#e22)；CONFIRMED |
| diag(DH,ᵢ) | [893.2997571, 232.0308086, 73.48098652, 8.906932275, 21.33080511, 13.97981872] | 前三N·s/m；后三N·m·s/rad | HF_D → parameters.D；式33 | [E06](#e06)、[E07](#e07)、[E22](#e22)；CONFIRMED |
| diag(KH,ᵢ) | [26727.46623, 6942.345558, 2198.545976, 266.4947905, 638.2161963, 418.275198] | 前三N/m；后三N·m/rad | HF_LINEAR_K → parameters.k0；式33 | [E06](#e06)、[E07](#e07)、[E22](#e22)；CONFIRMED |
| KP,ᵢ、KD,ᵢ | KP=444.1321980490211 I₆；KD=56.548667764616276 I₆ | KP:s⁻²；KD:s⁻¹ | a4_local_admittance.LOCAL_KP/LOCAL_KD（实际执行）；式34–38 | [E07](#e07)、[E08](#e08)、[E22](#e22)；CONFIRMED |

表I既有值的逐项结论：`f_f=3Hz`、`λJ=0.03`全部一致；M、D、K逐项按四位小数舍入与题目给值相同；KP、KD按四位小数分别为444.1322与56.5487。不存在据论文反向设置代码的步骤。

### 2.1 式(33)、Primary和Secondary实际路径

`PowerDualAdmittance.rhs`实际为：

```text
Jξ(x)=diag(I₃,J_left(x_rot))
Fξ=−Jξ(x)ᵀ( F̂_contact,i − Fdesired,i )
M_H ẍ + D_H ẋ + K_H x = Fξ
Fdesired,i = static_contact_i + u_C / sqrt(2)
```

与用户给出的式(33)一致：**常M、D、K，线性恢复力Kx，功率对偶输入**。Jξ随旋转坐标变化不等于采用非线性恢复势。`HF_NONLINEAR_STIFFNESS_ENABLED=False`，`ke=0`，`gF=1`；不使用4Hz高通残差、软/硬势阱恢复、残差分频、状态裁剪或R1接管门控。历史`HF_RHO=0.60`、`HF_KE=9K`等定义未进入正式A4的rhs；旧`FilteredInputHF1`/`FastFullBandCore`不能用于说明正式式33。[E06](#e06)、[E07](#e07)、[E08](#e08)

Primary的误差函数实际为 `ψⱼ=ℓⱼ zⱼ/(|zⱼ|+εψ)^(1−α)`、`zⱼ=eⱼ/ℓⱼ`，因此ψ与e同单位，Λ₁、Λ₂均为s⁻¹。滑模面`s=ė+Λ₁e+Λ₂ψ`；`u_reach=−Kᵣs−Kₛsat(s/ϕ)`经共同惯量逆转为到达加速度。**Kᵣ不是直接的s⁻¹加速度反馈增益，Kₛ也不是m/s²**。Common模态采用`(v1+v2)/sqrt(2)`。静态接触为`pinv(G)[0,0,mg,0,0,0]`，动态接触为`u_C/sqrt(2)`；这是式25应核对的实际分配，未见额外期望Internal项。[E09](#e09)、[E08](#e08)

本地EEF P/D在相对名义位姿的平移/空间旋转向量坐标中计算；角速度用SO(3)左Jacobian转换，物理加速度包含compose_local的旋转运输与导数项。执行先合成`a_primary+local.correction`，再求同一阻尼Jacobian逆、左乘本臂`Mqq`；等价Secondary力矩增量为`Mqq Jλ# δa_eef`。`natural_hz=0`，没有再叠加旧REF1的2.5Hz位置/速度反馈。RBF输入使用**合成后的最终qdd_star**。[E07](#e07)、[E08](#e08)、[E28](#e28)

### 2.2 RBF网络（四组、两臂独立）
| 组b | 实际径向基输入/维度 | N / 最终特征维度 / 权重矩阵 | 补偿含义 |
|---|---|---|---|
| M | tanh归一化q，6维；另与归一化qdd_star(6)作Kronecker积 | 64 / 384 / 384×6 | 惯量相关加速度残差 |
| C | [归一化q,归一化dq]，12维 | 96 / 96 / 96×6 | 本臂速度相关残差 |
| B | [归一化q,基座坐标系下归一化六维基座twist]，12维 | 96 / 96 / 96×6 | 基座运动耦合残差 |
| G | [归一化q,基座坐标系下归一化重力向量]，9维 | 64 / 64 / 64×6 | 重力相关残差 |

每臂320个径向基、640维结构化回归特征、总权重640×6；不能写成“单一18维/128节点/统一宽1.5”的网络。整体原始变量并集为27维(q6,dq6,qdd6,base6,g3)，不是每组都输入27维。基座twist顺序为[线速度,角速度]；gravity是3维。各变量先按冻结`center/scale`进行`tanh((z−center)/scale)`归一化。每块高斯值再除以`1e−12+sum(raw)`。[E09](#e09)、[E10](#e10)、[E25](#e25)
| 臂 | 组 | 逐基宽度范围（无量纲） | γ实际值 | 权重Frobenius投影半径 |
|---|---|---|---|---|
| 1 | M | 0.2482397294 – 0.9937644331 | 0.008910179033 | 18.46159002 |
| 1 | C | 0.3652683796 – 1.823010343 | 0.01652517017 | 5.710763332 |
| 1 | B | 0.2288063754 – 2.507577612 | 0.01907908489 | 6.805213553 |
| 1 | G | 0.184999315 – 1.67125675 | 0.01078217136 | 6.6907556 |
| 2 | M | 0.1426437497 – 1.25661425 | 0.00819151594 | 18.75896444 |
| 2 | C | 0.3136224865 – 2.083327818 | 0.01380026568 | 12.30228759 |
| 2 | B | 0.1569527746 – 2.308907207 | 0.01620019171 | 12.16600942 |
| 2 | G | 0.2711263294 – 1.839680022 | 0.00966439704 | 8.355832222 |

全部8组冻结宽度与8近邻距离中位数/floor=0.001逐项一致（静态资产核对最大差0）。精确的中心、宽度和归一化常量已原样放入JSON的`rbf_frozen_configuration`及参数记录，不必全部放入论文表格。设计说明和源码存在“确定性k-means++后Lloyd迭代”（helper默认最多60轮、收敛阈值1e−10）及几何宽度函数；**原始生成seed、采样集与本冻结资产之间的完整关联NOT_FOUND**。旧`local_rbf_v2_basis_manifest.json`写的64个18维中心、seed=20260926、0.75×8近邻均值属于另一网络，不适用此处；helper默认seed=0也不能当成本次生成seed。[E09](#e09)、[E25](#e25)、[E26](#e26)

四组正式均启用：工厂构造独立`RBFV3LocalArm`，propose将四组预测求和后加入力矩，step逐tick调用update。初始全部W=0，无历史权重加载、无阶段重置；权重更新是显式Euler加Frobenius球投影，包含去外向导数及候选权重径向投影；不存在逐元素正负上下界。若gate关闭则权重导数为0、保留原W；当前A4路径通过数值检查后调用`gate=True`。正式RAW不记录每组投影触发计数，故不能宣称“投影从未触发”。[E09](#e09)、[E10](#e10)、[E11](#e11)、[E08](#e08)

实际更新律为`Ẇ_b=Proj[−γ_b ψ_b s_Eᵀ−σW γ_b W_b]`。γ两臂各组不同；不应把σW直接解释为各组统一0.001s⁻¹泄漏率。特征已无量纲且输出为N·m，代码没有完整定义γ/σW的独立SI缩放；正文可将其列为归一化自适应律系数，并保留原方程。`tau_abort`未由工厂传入，其默认无穷大；没有实际有限的RBF残差力矩裁剪。配置中的`ood_distance_threshold`、`gamma0`、`mu`和离线拟合误差是标定/诊断元数据，未被RBFBlock/在线update读取。[E09](#e09)、[E10](#e10)、[E25](#e25)

## 3. V-A Implementation Settings
| 实现参数 | 正式实际设置 | 证据/生效性 | 建议放置 |
|---|---|---|---|
| MuJoCo物理步长/积分器 | 1ms，Euler（integrator=0）；CPU MuJoCo 3.11.0 | 预抓取env显式opt.timestep=CONTROL_DT；RAW/step日志1ms；预检2ms为未覆盖值；CONFIRMED/MISMATCH；[E10](#e10)、[E03](#e03)、[E22](#e22) | V-A一句话 |
| 本地周期 | 1ms，1kHz；8.5s预抓取完成后接管 | 三方法RAW control_period_s与control_calls；CONFIRMED | V-A正文 |
| Primary跨臂交互 | 10ms，100Hz；同tick送达，无额外网络延迟 | _publish同步receive；正式通信事件；CONFIRMED；[E08](#e08) | V-A正文/V-C条件 |
| 邻臂平滑 | 5ms；cubic smoothstep 3s²−2s³；平移/twist插值、姿态最短弧SLERP | 每1ms sample已收到的目标包，平滑结束后保持；CONFIRMED；[E12](#e12) | V-A正文 |
| Primary低通 | 一阶指数递推；f=3Hz；ω=2πf；a=0.01867301403 | y_k=y_(k−1)+a(x_k−y_(k−1))；首样本初始化为输入；每臂独立；只滤共同到达加速度；CONFIRMED；[E09](#e09) | f表I，类型/实现正文或补充 |
| 六维导纳积分 | 每1ms经典RK4；当前完成残差在四级中ZOH，每级重算Jξ | 零初始x/v/a；无额外平滑残差、无裁剪；CONFIRMED；[E07](#e07) | V-A一句话 |
| 虚拟关节速度 | w₀=dq₀；之后w_k=(w_(k−1)+h qdd_star,k+h κ dq_k)/(1+hκ) | κ=2s⁻¹，隐式Euler；s_E=dq−w；最终qdd不被κ改写；CONFIRMED；[E09](#e09)、[E06](#e06) | κ表I；离散式补充 |
| 接触估计 | 局部腕F/T，扣远端子树名义惯性/重力，抓持相对旋转标定伪力偶，并搬运参考点；1kHz | 正式packet-local Observer，通常使用t−1ms完成包，本两正式RAW全部为1ms年龄；CONFIRMED；[E19](#e19)、[E10](#e10)、[E03](#e03) | V-A正文+传感代理披露 |
| 额外传感假设 | 局部刚体速度/加速度、抓持相对旋转来自仿真测量代理 | 不是仅编码器+腕F/T；因果差分通道存在，但实际远端惯性补偿用包内body acceleration代理；CONFIRMED；[E19](#e19)、[E10](#e10) | V-A正文一句话/补充 |
| 力矩与变化率 | 无力矩裁剪、无变化率限制；80N·m在V-C为监测阈值 | MONITOR_ONLY；12臂motor ctrl limit均False；无显式motor force cap；CONFIRMED；[E05](#e05)、[E21](#e21)、[E34](#e34) | 正文披露；守护细节补充 |
| 数值/状态保护 | 非有限值、积分时间复位/BADQPOS/BADQVEL/BADQACC/BADCTRL仍致命；指定weld/关节范围/一般警告等只记录 | 正式policy_source与limit_summary验证；不能照抄主演示硬停机说明；CONFIRMED；[E05](#e05) | 工程补充 |
| 关节范围 | 实际XML/运行元数据中12个臂关节jnt_limited=False | 不是±某角度的物理夹紧；不能用其他泛化场景ARM_LIMITS代替；CONFIRMED；[E34](#e34) | 工程补充 |
| 载荷名义参数 | mass=0.25kg；COM^O=[0.02,0,0.008]m；Primary名义惯量0.02I₃ kg·m² | 模型实际主惯量约[0.00667077,0.003629,0.00322156]kg·m²，与名义0.02I不同；CONFIRMED；[E22](#e22)、[E38](#e38) | V-A模型参数正文或模型表 |
| 任务/扰动 | 圆半径25mm，周期2s；10Hz因果二阶Butterworth基座参考扰动，平移目标STD10mm，转动[.004,.004,.005]rad，seed20261025 | 0.5s首尾平滑、3σ限幅；不是控制滤波器3Hz；C25/C36时间安排不同；CONFIRMED；[E06](#e06)、[E33](#e33) | V-A场景正文；种子/滤波SOS补充 |

表I只放控制律主要参数；通信/积分/滤波实现用一两句话说明。预抓取6500关节位置增益、阻尼比0.32、夹爪18/0.9、weld/solver细节、缓存、参考经验界、诊断门限留补充；勿把它们与CoMLA稳态控制增益混在同表。旧Primary `kp_common=[8,2000,2000,4,4,4]`和`kd_common=[5,29,29,2,2,2]`虽被初始化并临时用于父类PD计算，随后`u_P`被NTSMC effort覆盖、`u_D=0`，没有另外叠加一个Common PD；其中重力常量9.81仍参与静态支撑。[E09](#e09)、[E06](#e06)

生产主演示保留80N·m等硬停机；C25/C36比较worker在运行时装配MONITOR_ONLY变体。现存两套归档的三方法`threshold_events={}`、超过80N·m步数=0、数值失败为空，这仅说明这些记录未触发阈值，不能把监测逻辑描述成限幅器。未新算扭矩峰或性能结果。

## 4. Liu Baseline Parameters

文献为 **Distributed Motion Control of Multiple Mobile Manipulators for Reducing Interaction Wrench in Object Manipulation**，Wenhang Liu、Meng Ren、Kun Song、Gaoming Chen、Michael Yu Wang、Zhenhua Xiong。仓库PDF为 **arXiv:2406.05613v4，2025-04-07修订**（首版2024）。项目未记录期刊DOI；补查原始arXiv页面确认预印本DOI为 **10.48550/arXiv.2406.05613**，不能冒称期刊DOI。[作者原始预印本页面](https://arxiv.org/abs/2406.05613v4)；本地来源见附录。

正式类为`developsuit/published_baselines_v2/liu_adapted/controller.py::LiuAdapted`。上层按原式(9)/(11)将本地F/T误差映射成等效关节误差ξ，使用已收到的邻臂ξ计算速度修正；名义关节速度来自预先规划。实际计算：

```text
ξ_i = J_i^{-1} K_v^{-1}(h_ref,i − h_i)  # h为物体对机器人的作用力，先统一坐标和参考点
u_i = −k(ξ_i − β ξ_j,received)           # 双臂，每40ms更新/其余保持
qdot_cmd = qdot_plan + u_i
e_v = qdot_cmd − dq
I_tau ← I_tau + h M_nom (400 e_v)
tau = h_nom + M_nom (40 e_v) + I_tau
```

| 论文/报告符号 | 源码名称 | 实际值 | 单位 | 物理含义 | 证据位置/等级 |
|---|---|---|---|---|---|
| k | LiuConfig.k | 0.5 | s^-1 | Eq.(9)本地误差修正增益 | [E13](#e13)、[E14](#e14)；CONFIRMED |
| β | LiuConfig.beta | 0.2 | 1 | 邻臂关节等效误差权重 | [E13](#e13)、[E14](#e14)；CONFIRMED |
| Kᵥ（本项目虚拟刚度） | candidate.Kv | [500000, 200000, 200000, 100, 100, 100] | translation: N/m; rotation: N*m/rad | 将h_ref-h映射为EEF位移误差；不代表weld材料刚度 | [E02](#e02)、[E23](#e23)、[E13](#e13)、[E14](#e14)；CONFIRMED |
| kᵥ,servo | SERVO.kv | 40 | s^-1 | 速度PI比例增益，左乘本臂名义M | [E16](#e16)、[E13](#e13)；CONFIRMED |
| kᵢ,servo | SERVO.ki | 400 | s^-2 | 速度PI积分增益，积分状态单位N*m | [E16](#e16)、[E13](#e13)；CONFIRMED |
| T_corr | tick % 40 | 0.04 | s | 分布式关节修正更新并ZOH保持 | [E13](#e13)；CONFIRMED |
| T_IK | knots every 40 samples | 0.04 | s | 预规划IK节点间隔，三次样条输出1ms参考 | [E15](#e15)；CONFIRMED |
| T_local | DT | 0.001 | s | 本地测量、参考抽样、速度PI/力矩执行周期 | [E04](#e04)、[E13](#e13)；CONFIRMED |
| T_comm | CausalBus.period=10 | 0.01 | s | 跨臂xi消息发送周期 | [E13](#e13)、[E03](#e03)；CONFIRMED |
| τ_msg | CausalBus.delay=1 | 0.001 | s | 确定性传输延迟 | [E03](#e03)、[E13](#e13)；CONFIRMED |
| σmin,J | joint_error_from_wrench.min_singular | 1e-05 | numeric singular value; unscaled mixed-unit Jacobian | 精确J求解的奇异性门限 | [E14](#e14)、[E20](#e20)；CONFIRMED |

参数表中的servo与周期符号为本报告便于说明的记号，不冒充原论文符号。`Kv`前三轴是虚拟平移刚度、后三轴是虚拟转动刚度；并非CoMLA的关节阻尼Kᵥ,ᵢ。两臂上层参数/PI尺度一致，各自积分器独立从零开始。原始`LiuCorrection`/仅P的`VelocityServo`并未被正式make_controller实例化。

实际更新条件：本地F/T及ξ计算、名义参考采样、PI和力矩应用每1ms一次；邻臂ξ每10ms发送、1ms传输、接收后ZOH；修正标志每40ms一次。初始tick=0尚无peer，修正保持零；tick=40才首次使用peer。由于调度先receive再publish，在实际修正时刻使用的peer包年龄为10ms，随后修正又可保持39ms。**1ms传输延迟不等于1ms邻居数据年龄，更不等于40ms修正更新周期。** C25/C36事件日志及correction_update均确认该行为。

必要仿真适配：原法速度口由本臂名义M/h的速度PI转为12个臂关节力矩；移动基座为被动动力学、扰动经mount参考作用；将原`f⁻¹(位移)`解释为局部微分IK；保留原印刷式9的符号选择（源码声明式8/10存在符号不一致）。`Kv`采用原文实验刚度的数值尺度作**虚拟映射**，不声称rigid weld满足相同材料刚度/稳定性假设。名义轨迹用40ms IK节点、三次关节样条（端点速度约束为零），以1ms采样；名义期望接触wrench含任务加速度和重力，使用m=0.25kg与名义0.02I惯量。预先知道全段期望轨迹，不可写成完全无参考预览。[E13](#e13)、[E14](#e14)、[E15](#e15)、[E16](#e16)

未启用CoMLA Primary、A4、RBF、自适应控制、另一个本地导纳或force PI；没有额外在线低通/零相位滤波，三次样条属于名义参考生成。`qplan−q`仅日志诊断，不另加位置反馈。输出没有速度/力矩裁剪或抗饱和分支；奇异性检查为精确6×6逆的有效性保护，并非CoMLA的λJ=0.03阻尼。

## 5. Carriero Baseline Parameters

文献为 **Decentralized control of internal wrenches in a multi-manipulators object transportation task**，Graziano Carriero、Monica Sileo、Yiannis Karayiannidis、Francesco Pierri、Fabrizio Caccavale，**2025 European Control Conference (ECC)，705–710页**。本地PDF完整标题/作者一致；PDF正文未含DOI，另由作者机构原始书目确认 **10.23919/ECC65951.2025.11187074**。[Lund University原始出版记录](https://portal.research.lu.se/en/publications/decentralized-control-of-internal-wrenches-in-a-multi-manipulator/)。不是同年另一篇IROS decentralized admittance论文。

正式类为`developsuit/published_baselines_v4/carriero_2025/controller.py::CarrieroAdapted`，每臂`Node`执行原式13的N=2估计、式17 Internal投影、式19一阶分散导纳；速度下层是已冻结的v4直接twist/速度PI版本：

```text
h_own = F_contact − h_gravity_share
hhat_peer ← hhat_peer + h*k0*(peer_received.wrench − hhat_peer)
P_I = I − Gᵀ(GGᵀ)^{-1}G
hI_i = select_i P_I stack(h_own,hhat_peer)
Q = A(x_r)ᵀ hI_i
xrdot = xdot_d + KD^{-1}[KP(xd−xr)−Q]
Vref = A(xr) xrdot
qdot_cmd = Jq^{-1}(Vref−Jbase Vbase)
I_tau ← I_tau + h Mqq*400*(qdot_cmd−dq)
tau = hq + Mqq*40*(qdot_cmd−dq) + I_tau
xr ← xr + h xrdot
```

上式`xdot_d`即原文`ẋ_d`；实际源码`vd`来自样条的一阶导数，不使用参考加速度。
| 论文/报告符号 | 源码名称 | 实际值 | 单位 | 物理含义 | 证据位置/等级 |
|---|---|---|---|---|---|
| k₀ | parameters.k0 | 200 | s^-1 | N=2邻臂wrench一阶估计收敛速率 | [E24](#e24)、[E17](#e17)；CONFIRMED |
| K_D | parameters.KD | [600, 700, 1000, 29.04, 33.88, 48.4] | translation: N*s/m; rotation: N*m*s/rad | Eq.(19)一阶导纳的虚拟阻尼 | [E24](#e24)、[E17](#e17)；CONFIRMED |
| K_P | parameters.KP | [1700, 1500, 1500, 82.28, 72.6, 72.6] | translation: N/m; rotation: N*m/rad | Eq.(19)期望轨迹到柔顺参考的恢复增益 | [E24](#e24)、[E17](#e17)；CONFIRMED |
| kᵥ,servo | SERVO.kv_per_s | 40 | s^-1 | 独立速度PI比例增益 | [E18](#e18)、[E17](#e17)；CONFIRMED |
| kᵢ,servo | SERVO.ki_per_s2 | 400 | s^-2 | 独立速度PI积分增益 | [E18](#e18)、[E17](#e17)；CONFIRMED |
| m_o | parameters.mass_kg | 0.25 | kg | 减去名义载荷重力操作分量 | [E24](#e24)、[E17](#e17)；CONFIRMED |
| r_COM^O | parameters.com_object_m | [0.02, 0, 0.008] | m | 重力力矩补偿使用的COM偏移 | [E24](#e24)、[E17](#e17)；CONFIRMED |
| T_local | DT | 0.001 | s | 估计器、导纳显式Euler和速度PI周期 | [E17](#e17)、[E04](#e04)；CONFIRMED |
| T_comm | CausalBus.publish index%10 | 0.01 | s | 跨臂wrench/estimates消息周期 | [E17](#e17)；CONFIRMED |
| τ_msg | arrival=index+1 | 0.001 | s | 确定性传输延迟 | [E17](#e17)、[E03](#e03)；CONFIRMED |
| σmin,J | velocity_kinematics | 1e-05 | numeric singular value; unscaled mixed-unit Jacobian | 精确J速度解的奇异性监测门限 | [E17](#e17)、[E05](#e05)；CONFIRMED |

两臂使用相同KD/KP和PI增益，估计状态、导纳状态、积分力矩独立。**Carriero是无虚拟质量的一阶导纳**，不能借用CoMLA的MH或把KD/KP写成m/s²反馈。`k0=200s⁻¹`对应离散一步系数h*k0=0.2。`tracking_rad_s=20`只存在C1历史记录，正式candidate未传、Node未读取；SERVO中的20只是40/400所对应的常M名义特征方程`(s+20)²`解释，不是额外实际轨迹增益。[E17](#e17)、[E18](#e18)、[E24](#e24)

通信/状态条件：每1ms更新自身wrench、邻臂wrench估计、一阶导纳、速度PI和力矩；每10ms发送`wrench`及`estimates`，延迟1ms到达后ZOH。N=2实现只使用peer.wrench，包内estimates没有再进入估计器。初始邻臂估计为零，peer未到时保持。导纳和估计均**显式Euler**，不是CoMLA RK4；`xr`初始化为8.5s名义参考，PI积分从零。本地物体几何由本臂EEF加静态grasps重建，不读取当前邻臂真值；名义全轨迹通过CubicSpline形成姿态局部rotvec/位置参考，只求位置与速度，不求/用参考加速度。[E17](#e17)

必要适配：原文四台7DOF机械臂改为双臂6DOF与被动移动基座，原弹性接触改为本项目rigid weld；原仿真平移KD/KP数值保留，六维转动值以正式冻结candidate为准（其数值为平移值×0.22²，但未找到该长度尺度选择的完整生成记录，不冒称原文表I转动参数）。姿态使用空间局部旋转向量及功率对偶`AᵀhI`；一般Internal投影使用`I−Gᵀ(GGᵀ)⁻¹G`，源码明确说明替代原印刷式22对一般抓持偏置不保证属于null(G)的基。下层使用自身名义M/h及测得基座速度补偿，无测得基座加速度；不是原文理想低层跟踪假设的直接实验复现。[E17](#e17)、[E18](#e18)、[E24](#e24)

`gravity_measurement_compensation=True`等候选字段是声明性元数据：Node代码无条件扣名义重力；通信周期/时延/本地周期同样由源码10ticks/1tick/DT=0.001实现，修改那些JSON字段本身不会改变调度。正式`compliance=True`；无CoMLA Primary/A4/RBF，无额外高通/低通、速度/力矩裁剪、旧CLIK位置增益或加速度跟踪项。

## 6. Comparison Implementation Conditions
| 项目 | CoMLA（Proposed/B0） | Liu（v2适配） | Carriero（v4适配） |
|---|---|---|---|
| 物理步长/积分 | 1ms / Euler | 1ms / Euler | 1ms / Euler |
| 本地控制周期 | 1ms，Primary重算+本地A4+执行RBF | 1ms，参考/ξ/速度PI；分布式修正40ms | 1ms，估计/一阶导纳/速度PI |
| 通信更新周期 | 10ms（100Hz） | 10ms（100Hz） | 10ms（100Hz） |
| 消息实际传输延迟 | 0ms；同tick同步receive | 1ms；确定性因果包 | 1ms；确定性因果包 |
| 邻臂状态使用 | EEF pose/twist，5ms因果三次平滑+SLERP；包时间年龄0–9ms | ξ，接收后ZOH；包年龄1–10ms；修正时取10ms旧包并继续保持修正 | wrench/estimates包，接收后ZOH；包年龄1–10ms；每1ms更新邻臂估计 |
| 本地运动反馈更新 | q/dq当前态；scratch刷新当前几何/EEF/J/root | 每1ms读q/dq当前态；EEF/J/root几何取上一Euler缓存 | 每1ms读q/dq当前态；EEF/J/root几何取上一Euler缓存 |
| 接触反馈时间 | 每1ms，完成包t−1ms | 每1ms，完成包t−1ms | 每1ms，完成包t−1ms |
| 主要滤波机制 | Primary到达加速度3Hz一阶低通；邻臂5ms平滑；A4不滤残差 | 名义40ms IK节点+三次样条；未见在线低通 | wrench一阶估计k0=200；名义CubicSpline；未见额外在线低通 |
| 实际力矩/变化率限制 | 无裁剪/斜率限制；80N·m仅监测；12motor无ctrl limit | 同左 | 同左 |
| 控制执行 | 名义偏置+静态载荷/动态共同wrench+合成加速度惯性力矩+本地RBF | 自身名义M/h速度PI，40/400 | 自身名义M/h速度PI，40/400，基座速度补偿 |
| Secondary通信 | 无；旧REF1/Relative/Common执行投影关闭 | 不调用CoMLA Secondary | 不调用CoMLA Secondary |
| 正式入口 | 共同demo入口 --methods Proposed → run_b0 → attach_a4(B0) | 共同demo入口 --methods Liu → run_baseline(LIU) → LiuAdapted | 共同demo入口 --methods Carriero → run_baseline(CARRIERO) → CarrieroAdapted |

证据：[E02](#e02)、[E03](#e03)、[E04](#e04)、[E05](#e05)、[E08](#e08)、[E12](#e12)、[E13](#e13)、[E17](#e17)、[E34](#e34)；两套RAW及通信事件均CONFIRMED。C25每方法send/receive各3300次（两方向合计），C36各5500次，每方向相邻发送相差10ticks。初始尚无peer时基线日志年龄−1是哨兵值，不是负传输延迟。

关于运动相位：未改写对比方法。代码显示CoMLA执行前刷新scratch kinematics；基线`Measurements.local()`直接读主MjData。既有RAW核对：CoMLA本地EEF位置逐帧等于当前统一评价点；两基线除首帧外，本地EEF位置**逐项精确等于上一帧统一评价点**，两套归档都如此。q/dq仍为当前积分状态、twist为本臂Pinocchio结果，因此不宜把它简写为“基线所有状态统一延迟1ms”。应披露具体几何通道相位，不能与消息传输延迟混为一项。

共同条件是模型、预抓取、期望任务和冻结扰动；信息延迟/状态处理和各自下层不同。三方法均从0s物理预抓取，8.5s接管；不继承对方学习权重或积分状态。归档中统一评价Observer独立于控制器；离线`P_I`、真实COM/抓持几何与weld真值诊断不会反向进入CoMLA本地导纳。

## 7. Manuscript–Code Consistency Findings

只列实质性需披露/核对事项；没有修改代码、论文或历史结果。
| 编号/等级 | 发现 | 写作项目需要做什么 |
|---|---|---|
| F01 / MISMATCH | 两套完整正式场景存在，旧路径文字不完全同步 | 选用表III时固定归档ID；新复合任务用C25的17–25s重叠任务说明，旧分段用C36，不混表 |
| F02 / MISMATCH | 冻结预检timestep=0.002，但实际1ms | V-A填1ms；引用运行覆盖/时间戳，不照抄预检字段 |
| F03 / MISMATCH | 80N·m监测不等于饱和；无扭矩率限制 | V-C写MONITOR_ONLY；如现稿声称统一80N·m限幅/速率限制应更正 |
| F04 / MISMATCH | 通信周期相同，传输与平滑/修正条件不同 | 写清0ms与1ms；Liu25Hz；不能声称同等信息条件 |
| F05 / MISMATCH | 基线本地EEF/J/root几何缓存与CoMLA刷新相位不同 | V-C或实现补充据实披露，不能称全部反馈严格同时 |
| F06 / MISMATCH | RAW中三方法control_version统一写成CoMLA字符串 | 追溯以method/comparison_method、make_controller、METHOD_PROVENANCE、源哈希为准 |
| F07 / MISMATCH | 旧RBF设计文本为纯积分，实际κ=2隐式回注；旧128节点配置不生效 | 式26–30/表I采用实际结构，勿套用历史参数 |
| F08 / NOT_FOUND | 正式RBF资产已知，生成seed/数据版本关联不完整 | 表I给冻结资产/几何宽度规则；不编造生成seed；需补原始生成记录方可声称完全可再生成 |
| F09 / NOT_FOUND | 仓库无CoMLA手稿，无法逐字认证完整式20–38与自适应SI约定 | 按实际控制式核对手稿；γ/σW单位按论文的W/ψ归一化定义统一 |
| C01 / CONFIRMED | 给定式33与线性A4一致，既有M/D/K/KP/KD/3Hz/0.03正确 | 这些数值可立即填表，不需要重调控制器 |

补充边界：若式25写的是完整动态载荷wrench的通用Moore–Penrose最小范数分配，应重新核对：实际为**最小范数重力静态支撑+共同动态effort等分**。没有完整手稿，不能直接把两者认定为等价或不等价。3Hz滤波仅作用于Primary self-inertia分支的到达加速度，未滤总力矩、完整a_primary、接触期望或导纳输入；若现稿更宽泛地表述需收紧。

## 8. Paper-Ready Text

### V-A（可直接采用的实现段落）

仿真采用MuJoCo，物理积分与各机械臂本地控制周期均为1ms。CoMLA的共同运动控制使用100Hz末端位姿与速度信息交互，接收的邻臂状态在5ms内采用三次平滑过渡，姿态采用最短弧四元数插值。Primary自身惯量执行分支中的到达加速度经过截止频率为3Hz的一阶因果低通滤波；本地六维导纳由每1ms更新的本臂完整接触残差驱动，采用常M_H、D_H、K_H与四阶Runge–Kutta积分。导纳与本地末端P/D反馈通过SO(3)运动学组合成加速度修正，再与Primary加速度共同映射为关节惯性力矩，主要控制参数见表I。

局部接触广义力通过腕部F/T测量、远端子树名义惯性补偿和抓持旋转标定获得，控制使用上一1ms已完成测量包。仿真采集接口同时提供局部刚体加速度与抓持相对旋转测量代理。每臂RBF补偿由惯量、关节速度、基座速度和重力四组构成，径向基数分别为64、96、96和64；中心、宽度和归一化参数逐臂冻结，权重由零开始在线更新，采用泄漏及范数投影约束。

若V-A同时交代场景，须选择与表III实际归档一致的一句：**C25**：“复合运输任务在17–25s同时执行半径25mm、周期2s的圆轨迹与10Hz低通基座随机扰动，总时长25s。” **C36**：“总时长36s，17–25s执行圆轨迹，26–32s单独施加基座扰动。” 不能将两句拼成同一实验。

### V-C（参数与适配）

Liu对比采用其分布式关节速度修正控制，取k=0.5、β=0.2，虚拟刚度对角元为[5×10⁵,2×10⁵,2×10⁵,100,100,100]，前三项单位为N/m、后三项为N·m/rad。分布式修正每40ms更新，名义关节轨迹由预规划逆运动学节点的三次样条产生。Carriero对比采用接触广义力分布式估计、Internal投影与一阶局部导纳，取k₀=200s⁻¹，K_D=diag[600,700,1000,29.04,33.88,48.4]，K_P=diag[1700,1500,1500,82.28,72.6,72.6]；K_D、K_P前三项单位分别为N·s/m、N/m，后三项分别为N·m·s/rad、N·m/rad。两种方法均通过本臂名义动力学速度PI伺服生成关节力矩，比例与积分增益分别为40s⁻¹和400s⁻²。这些是针对本仿真平台的速度执行适配，不等同于对原文理想执行条件的直接复现。

三种方法的本地执行周期均为1ms，跨臂消息周期均为10ms；CoMLA消息在同一控制tick同步接收并使用5ms状态平滑，Liu和Carriero消息在发送1ms后到达并保持至下次接收。Liu的分布式修正另以25Hz更新，Carriero的wrench估计及局部导纳以1kHz更新。CoMLA在控制前刷新本地运动学几何，而两种对比适配使用上一Euler步保留的末端与基座几何缓存；各方法接触反馈均来自上一1ms完成包。因此，各方法具有共同物理任务与不同的具体信息处理条件。比较运行采用MONITOR_ONLY记录80N·m参考阈值，没有额外力矩或力矩变化率裁剪。

## 9. Evidence Appendix

### 9.1 配置覆盖链与默认值辨别
| 项目 | 实际覆盖链 | 应排除的默认/历史项 |
|---|---|---|
| 实验入口/场景 | 顶部EXPERIMENT_SCENARIO → CLI --scenario → configuration/scenario_plan → EXPERIMENT_CONFIGURATION → frozen worker → configure_runtime | 目录名、旧SIM_DURATION_S=36或文档命令不决定实际C25时长 |
| CoMLA NTSMC/LP/J | 生产演示顶部常量 → _configure setattr(frozen) → _v3_controller(V3Config) → FixedShapePrimary.local → fast.step | 不能只读V3Config类默认、其他common_ntsmc配置或旧PD文件 |
| CoMLA M/D/K | 演示HF_* → _hf_parameters覆盖HFParameters初始化值 → attach_a4复制每臂参数 → PowerDualAdmittance.rhs | HFParameters初始派生阻尼、旧HF_D=6806…注释、ke/rho均非当前执行 |
| 本地EEF P/D | a4_local_admittance.LOCAL_KP/KD → execute_local → fast.step合成加速度 | 演示镜像LOCAL_EEF_KP/KD与预检相等；不是旧REF1倍率1.8和natural_hz=2.5 |
| RBF | configs/rbf_v3_frozen_config → _configure校验并加kappa=2 → _phase_b_controllers → RBFV3LocalArm.features/propose/update | LocalArmResidualConfig默认kappa=0、旧128节点配置、V2基函数manifest不能替代 |
| Liu | pipeline.prepare固定Kv → configs/LIU.json → make_controller → LiuAdapted.Kv；LiuConfig.k/beta默认被实际equation9读取；SERVO另从v2.configuration导入 | 未采用L2/L3历史候选；旧LiuCorrection/VelocityServo非正式类 |
| Carriero | pipeline.prepare固定候选 → configs/CARRIERO.json → make_controller → CarrieroAdapted(Node,compliance=True)；v4.configuration.SERVO实际导入 | C1.tracking_rad_s未读取；C1仅相同参数记录，不是正式JSON读取源 |
| 限制策略 | EXPERIMENT_CONFIGURATION.limit_policy → ComparisonLimits → 动态policy_source函数 → 物理XML原约束 | 不能只引用未装配前Fast.step/hard_safety的raise语义 |
| 物理步长 | XML直接加载默认2ms → _StandalonePregraspEnv与_setup设CONTROL_DT=1ms → 每步ledger校验 → RAW1ms | 预检Proposed_frozen_parameters.timestep读的是第一项，不能当成最后生效值 |


### 9.2 运行证据与精确版本

本次审查当前HEAD为`677abc057247aba4469a436e85efdc34128eec99`，但工作区非干净。两套归档未给出可唯一复原工作区的Git commit，故以`SOURCE_SNAPSHOT_SHA256.json`逐文件SHA256为正式代码版本锚点。C25关键源码/配置与当前控制路径哈希一致；场景调度/记录管线与C36存在版本差异，核心控制文件和三套实际参数相同。源码冻结清单与全部条目校验结果放入JSON。

C25路径简写`A25=results/circle_with_noise_20261108/comparison`，C36简写`A36=results/comparison`。每方法对应证据：
| 文件（相对A25/A36） | 核验用途 | 证据等级 |
|---|---|---|
| `config/run_manifest.json`、`EXPERIMENT_CONFIGURATION.json` | 启动参数、时间、实际场景、方法列表、限制策略 | CONFIRMED |
| `SOURCE_SNAPSHOT_SHA256.json`、`source_snapshot/` | 源码精确身份及快照完整性 | CONFIRMED |
| `config/Proposed_frozen_parameters.json`、`configs/LIU.json`、`configs/CARRIERO.json` | 实际配置值；注意物理步长预检例外 | CONFIRMED / timestep字段MISMATCH |
| `config/METHOD_PROVENANCE.json` | Liu与Carriero核心源码及SHA256 | CONFIRMED |
| `audit/{Proposed,Liu,Carriero}_run_status.json` | complete、步数、控制调用、失败与监测摘要 | CONFIRMED |
| `raw/*_communication_events.json`、`raw/*_control_calls.json` | 实际发送/接收事件、时延与控制调用 | CONFIRMED |
| `raw/*_raw.npz`、`raw/*_step_ledger.npz` | 1ms时钟、反馈包年龄、修正周期和几何相位；未计算性能指标 | CONFIRMED |
| `config/*_plant_metadata.json`、`policy_source/{B0,LIU,CARRIERO}/`、`full/*_full36/limit_summary.json` | 实际限制模型、运行时装配代码和保护事件 | CONFIRMED |

相关旁证：`results/circle_with_noise_20261108/ablation/configs/FROZEN_PARAMETERS.json`中B0的M/D/K、EEF增益、NTSMC/RBF与比较一致；`generalization/inputs/FROZEN_CONFIG.json`同一M/D/K/EEF/NTSMC配置。但泛化使用新IK闭链初态、不同臂数及RBF模板复制，并保留80N·m硬停机，不能把其执行策略无条件写入V-C。只用这些文件核对参数，没有混入泛化性能。

### 9.3 源码定位索引

<a id="e01"></a>**E01** — 正式三方法入口与默认场景，L1–21：[results/circle_with_noise_20261108/comparison/source_snapshot/demo/demo_ch5_3_comparative_studies.py](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/source_snapshot/demo/demo_ch5_3_comparative_studies.py:1)。

<a id="e02"></a>**E02** — prepare候选参数、源码冻结、worker启动、CLI覆盖，L13–133：[results/circle_with_noise_20261108/comparison/source_snapshot/demo/_ch5_3/pipeline.py](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/source_snapshot/demo/_ch5_3/pipeline.py:13)。

<a id="e03"></a>**E03** — 预检冻结参数、实际worker与日志仪表，L19–322：[results/circle_with_noise_20261108/comparison/source_snapshot/demo/_ch5_3/recording.py](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/source_snapshot/demo/_ch5_3/recording.py:19)。

<a id="e04"></a>**E04** — make_controller、baseline/CoMLA实际调度、场景覆盖，L29–303：[results/circle_with_noise_20261108/comparison/source_snapshot/demo/_comparison/engine.py](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/source_snapshot/demo/_comparison/engine.py:29)。

<a id="e05"></a>**E05** — MONITOR_ONLY运行时AST保护转换，L20–219：[results/circle_with_noise_20261108/comparison/source_snapshot/demo/_comparison/limits.py](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/source_snapshot/demo/_comparison/limits.py:20)。

<a id="e06"></a>**E06** — 生产演示参数与_configure覆盖链，L35–398：[results/circle_with_noise_20261108/comparison/source_snapshot/demo/demo_local_fullband_admittance_full_demo.py](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/source_snapshot/demo/demo_local_fullband_admittance_full_demo.py:35)。

<a id="e07"></a>**E07** — 线性功率对偶导纳与本地EEF P/D，L13–95：[results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/controllers/a4_local_admittance.py](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/controllers/a4_local_admittance.py:13)。

<a id="e08"></a>**E08** — attach_a4与正式step，L305–667：[results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/controllers/local_fullband_admittance_fast.py](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/controllers/local_fullband_admittance_fast.py:305)。

<a id="e09"></a>**E09** — Primary NTSMC、RBF特征与在线更新，L779–1348：[results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/controllers/rbf_v3.py](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/controllers/rbf_v3.py:779)。

<a id="e10"></a>**E10** — 工厂、积分步覆盖、局部测量、RBF工厂，L404–1250：[results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/runtime/local_fullband_plant.py](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/runtime/local_fullband_plant.py:404)。

<a id="e11"></a>**E11** — ExperimentRuntime初始化实际控制器/Observer/平滑器，L27–62：[results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/runtime/local_fullband_runtime.py](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/runtime/local_fullband_runtime.py:27)。

<a id="e12"></a>**E12** — 三次平滑和四元数SLERP，L78–132：[results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/communication/comm100_interface.py](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/communication/comm100_interface.py:78)。

<a id="e13"></a>**E13** — 正式LiuAdapted计算路径，L12–64：[results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/published_baselines_v2/liu_adapted/controller.py](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/published_baselines_v2/liu_adapted/controller.py:12)。

<a id="e14"></a>**E14** — LiuConfig、原式9和力误差映射，L16–65：[results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/published_baselines/liu/controller.py](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/published_baselines/liu/controller.py:16)。

<a id="e15"></a>**E15** — 名义IK计划、三次插值、期望wrench，L19–59：[results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/published_baselines/liu/planning.py](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/published_baselines/liu/planning.py:19)。

<a id="e16"></a>**E16** — 正式Liu速度PI的SERVO，L5–15：[results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/published_baselines_v2/configuration.py](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/published_baselines_v2/configuration.py:5)。

<a id="e17"></a>**E17** — Carriero估计、投影、一阶导纳和速度PI，L15–201：[results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/published_baselines_v4/carriero_2025/controller.py](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/published_baselines_v4/carriero_2025/controller.py:15)。

<a id="e18"></a>**E18** — Carriero速度PI SERVO及历史C1元数据，L8–20：[results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/published_baselines_v4/carriero_2025/configuration.py](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/published_baselines_v4/carriero_2025/configuration.py:8)。

<a id="e19"></a>**E19** — 正式局部抓持旋转标定接触Observer，L75–143：[results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/p4_s3b/observer.py](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/p4_s3b/observer.py:75)。

<a id="e20"></a>**E20** — Liu精确Jacobian逆及奇异性门限，L83–89：[results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/published_baselines/spatial.py](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/published_baselines/spatial.py:83)。

<a id="e21"></a>**E21** — 实际共用模型、默认物理选项和无显式限幅motor，L1–555：[results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/assets/robots/mobile_robot.xml](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/assets/robots/mobile_robot.xml:1)。

<a id="e22"></a>**E22** — 正式CoMLA预检冻结配置（timestep字段为未覆盖模型值）：[results/circle_with_noise_20261108/comparison/config/Proposed_frozen_parameters.json](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/config/Proposed_frozen_parameters.json)。

<a id="e23"></a>**E23** — 正式加载的Liu候选参数：[results/circle_with_noise_20261108/comparison/configs/LIU.json](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/configs/LIU.json)。

<a id="e24"></a>**E24** — 正式加载的Carriero候选参数：[results/circle_with_noise_20261108/comparison/configs/CARRIERO.json](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/configs/CARRIERO.json)。

<a id="e25"></a>**E25** — 正式逐臂RBF中心、宽度、归一化、增益资产：[results/circle_with_noise_20261108/comparison/source_snapshot/configs/rbf_v3_frozen_config.json](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/source_snapshot/configs/rbf_v3_frozen_config.json)。

<a id="e26"></a>**E26** — RBF结构设计说明；部分参考/阶段字段已过时，L1–49：[results/circle_with_noise_20261108/comparison/source_snapshot/configs/v3_local_arm_residual_adaptation_v2.json](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/source_snapshot/configs/v3_local_arm_residual_adaptation_v2.json:1)。

<a id="e27"></a>**E27** — FixedShapePrimary等价数值特化，L32–72：[results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/controllers/fixed_shape_numerics.py](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/controllers/fixed_shape_numerics.py:32)。

<a id="e28"></a>**E28** — Primary/Secondary加速度到关节惯性力矩，L241–276：[results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/controllers/common_centered_eef_admittance_v1.py](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/controllers/common_centered_eef_admittance_v1.py:241)。

<a id="e29"></a>**E29** — 新复合任务报告默认数据目录，L19–19：[analysis/composite_metrics.py](/home/yinwz4/vscode_project/dual_arm_stable_grasp/analysis/composite_metrics.py:19)。

<a id="e30"></a>**E30** — 新复合任务正式论文输出说明，L1–32：[analysis/README_composite_evaluation.md](/home/yinwz4/vscode_project/dual_arm_stable_grasp/analysis/README_composite_evaluation.md:1)。

<a id="e31"></a>**E31** — 旧36秒正式运行启动记录：[results/comparison/config/run_manifest.json](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/comparison/config/run_manifest.json)。

<a id="e32"></a>**E32** — 新25秒正式运行启动记录：[results/circle_with_noise_20261108/comparison/config/run_manifest.json](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/config/run_manifest.json)。

<a id="e33"></a>**E33** — 新复合任务场景、限制策略、种子：[results/circle_with_noise_20261108/comparison/EXPERIMENT_CONFIGURATION.json](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/EXPERIMENT_CONFIGURATION.json)。

<a id="e34"></a>**E34** — 真实装配模型限制元数据：[results/circle_with_noise_20261108/comparison/config/Proposed_plant_metadata.json](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/config/Proposed_plant_metadata.json)。

<a id="e35"></a>**E35** — 泛化运行保留80Nm硬停机，区别于V-C，L121–144：[developsuit/g2g2_a4_n_arm/runtime.py](/home/yinwz4/vscode_project/dual_arm_stable_grasp/developsuit/g2g2_a4_n_arm/runtime.py:121)。

<a id="e36"></a>**E36** — 逐文件校验冻结快照后从该树导入，L14–60：[results/circle_with_noise_20261108/comparison/source_snapshot/demo/_ablation_b/runtime.py](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/source_snapshot/demo/_ablation_b/runtime.py:14)。

<a id="e37"></a>**E37** — _configure_for_run使用生产演示配置，L115–126：[results/circle_with_noise_20261108/comparison/source_snapshot/demo/_ablation_b/experiment.py](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/source_snapshot/demo/_ablation_b/experiment.py:115)。

<a id="e38"></a>**E38** — 静态载荷质量、COM与抓持几何：[results/circle_with_noise_20261108/comparison/source_snapshot/configs/rbf_v3_grasp_calibration.json](/home/yinwz4/vscode_project/dual_arm_stable_grasp/results/circle_with_noise_20261108/comparison/source_snapshot/configs/rbf_v3_grasp_calibration.json)。

重要细分位置：E06 L115–130为NTSMC/滤波/κ，L285–302为M/D/K转换，L345–398为覆盖；E09 L779–787为ψ，L837–887为惯量/到达广义力，L958–1028为Primary，L1085–1127为中心/宽度helper，L1131–1157为归一化高斯，L1202–1232为虚拟参考，L1251–1287为四组特征/力矩，L1289–1335为投影更新；E10 L1215–1250为RBF校验/工厂。E08 L450–469为接触期望/残差，L518–535为Primary+Secondary合成，L556–601为RBF/保护/更新，L657–666为已完成测量包收集；E17 Estimator/Node/VelocityPI为Carriero各模块。

### 9.4 本地文献、未闭合事项与机器文件

- `Decentralized_control_of_internal_wrenches_in_a_multi-manipulators_object_transportation_task.pdf`；SHA256 `bad28ab5fe1840c784b72c25048ccf9c8c6c499f7dbd4622627260862a10837d`。

- `Distributed Motion Control of Multiple Mobile Manipulators for Reducing Interaction.pdf`；SHA256 `26a4d47be4cfe08652c03ce4fed2c66979919333bb78c352334a44ebb774b6de`。

文献标题/作者/版本来自本地PDF；DOI是2026-11-09额外只读核对的书目信息，已在第4/5节链接原始来源。外部页面不用于反推任何实验参数，DOI不属于本地配置值。

仍需写作侧确认（无需重跑本项目）：最终表III使用C25还是C36；提供完整式20–38以核对分配/虚拟参考/滤波表述及γ/σW单位；如要求从seed重建RBF中心，需补当时生成记录。所有正式数值资产、周期、增益、导纳线性性质、实际执行条件已可直接引用。

机器文件：`COMLA_VA_VC_PARAMETERS_20261109.json`，包含全精度参数记录、单位证据、逐臂完整中心/宽度/归一化、版本、来源行号/JSON Pointer、两套实际时序审查、哈希校验和不一致项。
