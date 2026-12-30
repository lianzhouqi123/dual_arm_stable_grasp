# 论文 V-A 仿真配置补全稿

本文按 2026-11-10 更新的 `mypaper.pdf` 第 8–9 页补全 V-A 中式 (80)、式 (81) 和随机过程占位内容。任务与扰动设置依据 C25 冻结归档 `results/circle_with_noise_20261108/comparison` 及其源码快照，并与当前 25 s 入口核对；不采用历史 36 s 分段场景。配套 `PAPER_VA_SIMULATION_CONFIG_25S.json` 是参数清单，不是仿真入口直接读取的运行配置。

## 建议正文

仿真在 Python 3.11.14 环境 `mujoco_warp_rl` 中使用 MuJoCo 3.11.0 的 CPU 后端完成，不调用 Warp/GPU。场景包含两台独立移动操作机器人，每台搭载一条六自由度机械臂，并通过固定抓持约束共同搬运刚性载荷。载荷质量为 0.25 kg，载荷几何坐标系到质心的偏移为 \( {}^{O}\!p_{COM}=(0.02,0,0.008)^T\,\mathrm{m}\)；Primary 使用的名义载荷转动惯量为 \(I_{o,0}=0.02 I_3\,\mathrm{kg\,m^2}\)。该名义惯量用于控制器模型，不应与 MJCF 物理载荷的惯量混称。

每次实验从 \(t=0\) 开始连续积分至 \(t=25\,\mathrm{s}\)，共 25,000 个 1 ms 物理步。\(0\text{--}8.5\,\mathrm{s}\) 用于预抓取、对齐和闭爪；之后建立刚性抓持并运行闭环控制。载荷先抬升 0.10 m，并在 \(17\text{--}25\,\mathrm{s}\) 同时执行圆轨迹跟踪与基座随机参考扰动。正式评价按任务时钟 \(t=j\Delta t\) 取半开区间 \([17,25)\,\mathrm{s}\)，对应整数索引 \([17000,25000)\) 和 8,000 个采样点。令 \(t_c=17\,\mathrm{s}\)、\(R_c=0.025\,\mathrm{m}\)、\(T_c=2\,\mathrm{s}\)，\(p_{o,a}\) 与 \(R_{o,a}\) 分别为抓持闭合后载荷质心锚点位置和姿态，则复合运输阶段的期望载荷位姿为

\[
\begin{aligned}
\omega_c &= \frac{2\pi}{T_c}=\pi\;\mathrm{rad/s},\qquad \tau=t-t_c,\\
p_{o,d}(t) &= p_{o,a}
+\begin{bmatrix}0\\0\\0.10\end{bmatrix}
+\begin{bmatrix}
0\\
R_c\sin(\omega_c\tau)\\
R_c\bigl(\cos(\omega_c\tau)-1\bigr)
\end{bmatrix}\;\mathrm{m},\\
R_{o,d}(t)&=R_{o,a},\qquad 17\le t<25\;\mathrm{s}.
\end{aligned}
\tag{80}
\]

其中，圆轨迹位于世界系 \(YZ\) 平面，期望姿态保持为锚点姿态。式中位置为载荷质心位置；若控制器内部使用载荷 body-origin 位姿，应通过固定 MJCF 质心偏移换算：\(p_{o,d}^{COM}=p_{o,d}^{body}+R_{o,d}\,{}^{O}\!p_{COM}\)。锚点也按同一关系换算，因而恒定姿态下圆轨迹的位移增量保持不变。

令 \(i\in\{1,2\}\) 表示移动基座，采样间隔 \(\Delta t=0.001\,\mathrm{s}\)，局部扰动索引 \(k=j-17000\)。按模型六个 mount 关节的 \([X,Y,Z,R_x,R_y,R_z]\) 顺序排列基座平衡位置参考扰动：

\[
\begin{aligned}
\delta x^{\mathrm{ref}}_{b,i}[k]
&=\begin{bmatrix}\delta p^{\mathrm{ref}}_{b,i}[k]\\\delta\theta^{\mathrm{ref}}_{b,i}[k]\end{bmatrix}
=a[k]\,\operatorname{clip}_{[-3\sigma,3\sigma]}\!\left(v_i[k]\right),\\
v_i[k]&=H_{\mathrm{BW2},10\mathrm{Hz},1000\mathrm{Hz}}\!\left(\frac{\sigma}{\|h\|_2}\odot z_i[k]\right),\\
z_i[k]&\overset{\mathrm{i.i.d.}}{\sim}\mathcal N(0,I_6),\\
\sigma&=\begin{bmatrix}0.010&0.010&0.010&0.004&0.004&0.005\end{bmatrix}^{T},\\
a[k]&=r_k^3(10-15r_k+6r_k^2),\\
r_k&=\min\!\left(\operatorname{clip}_{[0,1]}\frac{k\Delta t}{0.5},\;
\operatorname{clip}_{[0,1]}\frac{(N-1-k)\Delta t}{0.5}\right),
\quad N=8000,\quad 0\le k<N,\\
\|h\|_2&=\left(\sum_{\ell=0}^{1999}h[\ell]^2\right)^{1/2}.
\end{aligned}
\tag{81}
\]

这里 \(H_{\mathrm{BW2},10\mathrm{Hz},1000\mathrm{Hz}}\) 是采样率 1 kHz、−3 dB 截止频率 10 Hz 的二阶因果 Butterworth 低通滤波器，\(h[\ell]\) 为其单位冲激响应；\(\odot\) 与限幅均逐分量计算。\(\sigma\) 的前三项单位为 m，后三项为 rad；转动分量为三个 mount 转动关节的参考增量。\(z_i[k]\) 为由固定种子 20261025 派生的独立标准高斯白噪声流，两个基座及六个轴彼此独立。滤波器使用 2,000 个独立预热样本初始化，并按滤波器冲激响应能量缩放输入，使 \(\sigma\) 表示限幅和首尾包络处理前的理论平稳输出标准差；有限时段的实际标准差不保证恰等于该值。式 (81) 的 0.5 s 五次包络在扰动开始和结束时平滑淡入、淡出。

式 (81) 表示基座弹簧平衡位置的参考增量，不是直接施加到基座状态的位移。该参考经原模型的基座弹簧刚度形成广义力：

\[
qfrc_{\mathrm{applied}}[d_{b,i}]
=K_{b,i}\,\delta x^{\mathrm{ref}}_{b,i},\qquad
K_{b,i}=\operatorname{diag}(50000,50000,70000,5000,5000,4000),
\]

前三个刚度分量单位为 N/m，后三个为 N\,m/rad。扰动只在 \([17,25)\,\mathrm{s}\) 注入，其余时刻该参考增量为零；实际基座运动是被动基座动力学对该输入的响应。

物理积分器为 Euler，实际步长为 1 ms；预抓取、局部控制和接触测量均按 1 kHz 更新。CoMLA Primary 邻臂状态每 10 ms 交换一次，收到的邻臂运动状态经 5 ms 因果平滑；六维导纳使用 1 ms 步长经典 RK4 积分。随机初始化种子为 20261027，扰动种子为 20261025。

## 配置核对

| 项目 | C25 实际设置 |
|---|---|
| 软件与运行后端 | Python 3.11.14，环境 `mujoco_warp_rl`；MuJoCo 3.11.0，CPU |
| 模型 | 双移动基座、双六自由度机械臂、固定抓持约束、偏心刚性载荷 |
| 仿真区间 | \([0,25]\) s，25,000 个 1 ms 物理步；从零开始运行 |
| 预抓取 / 闭环 | 0–8.5 s 预抓取；8.5 s 后闭环接管 |
| 正式任务 / 评价 | 17–25 s 圆轨迹与随机基座参考扰动重叠；8,000 点 |
| 物理积分 | Euler，1 ms；模型 Newton 求解器 100 次迭代、容差 \(10^{-8}\)、elliptic 接触锥、`impratio=100` |
| 载荷参数 | 质量 0.25 kg；COM 偏移 \((0.02,0,0.008)^T\) m；Primary 名义惯量 \(0.02I_3\) kg m² |
| 轨迹 | 世界系 YZ 平面圆，半径 25 mm、周期 2 s；抬升高度 100 mm；姿态固定 |
| 基座扰动 | 二阶因果 Butterworth，10 Hz 截止、1 kHz 采样；平移目标标准差 10 mm/轴，旋转 \((0.004,0.004,0.005)\) rad |
| 随机性 | 初始化种子 20261027；两基座六轴扰动种子 20261025，各自独立派生 |
| 多速率控制 | 本地 1 kHz；Primary 通信 100 Hz；邻臂运动状态平滑 5 ms；导纳 RK4，1 ms |

## 复现细节与核验依据

冻结环境还包括 NumPy 2.4.6 与 SciPy 1.17.1。数字滤波器由 `scipy.signal.butter(2, 10, fs=1000, output="sos")` 生成，使用 `sosfilt` 单向递推，其传递函数为

\[
H(z)=\frac{0.0009446918438401507+0.0018893836876803015z^{-1}
+0.0009446918438401507z^{-2}}
{1-1.911197067426073z^{-1}+0.9149758348014336z^{-2}}.
\]

取 2,000 点单位冲激响应得到 \(\|h\|_2=0.1489991045056353\)，所以白噪声输入标准差为 \((0.06711449732,0.06711449732,0.06711449732,0.02684579893,0.02684579893,0.03355724866)^T\)，前三项单位为 m、后三项为 rad。上述输入缩放不使用本次有限时段输出的样本标准差。

随机数发生器使用 NumPy `PCG64`：`SeedSequence(20261025).spawn(2)` 派生两个基座的种子；每个基座再 `.spawn(2)`，依次供预热、正式扰动使用。预热流的 spawn key 分别为 `(0,0)`、`(1,0)`，正式流分别为 `(0,1)`、`(1,1)`；每次生成形状为 `(样本数, 6)` 的标准正态数组。预热从零滤波状态开始，结束状态用于正式 8,000 点滤波。

任务时钟与原始记录时间戳要区分：式 (80)、(81) 按 `global_index × 0.001` 定义；归档 `task_schedule.npz` 的 `time` 字段为 `(global_index + 1) × 0.001`。因此索引 17000 的任务时刻为 17 s，其圆轨迹相位为零，schedule 时间标签则为 17.001 s；评价统一按整数索引取样。

| 内容 | 直接依据 |
|---|---|
| 软件环境 | [config/environment.json](../../../results/circle_with_noise_20261108/comparison/config/environment.json) |
| 25 s 时窗及种子 | [EXPERIMENT_CONFIGURATION.json](../../../results/circle_with_noise_20261108/comparison/EXPERIMENT_CONFIGURATION.json) |
| 圆轨迹、锚点与输入映射 | [冻结 local_fullband_plant.py](../../../results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/runtime/local_fullband_plant.py)，`_tracking_offsets`、`_build_task_schedule`、`_apply_frozen_plant_protocol` |
| 噪声缩放、预热及随机流 | [冻结 base_disturbance.py](../../../results/circle_with_noise_20261108/comparison/source_snapshot/developsuit/utils/base_disturbance.py)，`filtered_white_noise` |
| 滤波系数及实际输入统计 | [audit/disturbance_generation.json](../../../results/circle_with_noise_20261108/comparison/audit/disturbance_generation.json) |

2026-11-10 已在 `mujoco_warp_rl` 环境完成核验：按冻结生成器重建的白噪声、预热滤波状态、滤波结果及最终扰动，与归档两基座各 8,000 个六轴样本逐元素完全一致；式 (80) 的 COM 轨迹、固定姿态和时间索引与 B0、Liu、Carriero 三组 task schedule 一致（位置核验绝对容差 \(10^{-14}\,\mathrm m\)）。本次核验只生成参考信号并读取归档，未加载 MuJoCo 或执行物理积分。

## 写入论文时的说明

1. 为符合实际输入接口，式 (81) 的变量建议命名为“基座平衡位置参考扰动”；避免将 \(\delta x^{\mathrm{ref}}_{b,i}\) 写成实际基座位移或实际基座运动。
2. 10 mm 是滤波输出在限幅和包络前的理论平稳标准差；应避免称它为 8 s 有限扰动序列或实际基座响应的精确标准差。
3. 更新 PDF 表 I 与当前工作区的新控制参数相符，但与 2026-11-08 的 C25 冻结控制参数有差异。例如，当前 `diag(KH)` 为 `(21000,5500,1800,210,510,340)`，`KP=440I6`、`KD=70I6`；旧归档分别约为 `(26727.466,6942.346,2198.546,266.495,638.216,418.275)`、`444.132198I6`、`56.548668I6`。本稿补全的是共同的任务与扰动设置，不用旧审计参数替换新表 I；性能表与控制参数版本仍应对应同一次运行归档。

