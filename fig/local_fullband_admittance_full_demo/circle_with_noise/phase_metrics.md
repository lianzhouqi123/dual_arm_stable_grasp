# 分阶段跟踪与Physical Internal评价：circle_with_noise

运行状态：circle+基座扰动复合任务 25秒。

RMS采用1kHz等步长矩形积分：sqrt(Σ||向量||²·dt / (N·dt))，T=N·dt；不对三个轴再取平均。
样本由global_index对应的真实任务phase_id选取；下列区间为物理输入时刻的左闭右开区间。
姿态沿用原object_error：e_R=log(R_d R_oᵀ)的短弧SO(3)旋转向量，不是欧拉角之差。
Internal使用正式F_I_phys=P_I F_contact，每臂在自身EEF作用点、使用物体坐标轴，包含必要预载；Force与Moment分别统计，不合并单位，不使用本地残差。

## circle

计划窗口：[17.000, 25.000) s；实际8000/8000个样本，T=8.000s；状态：完整。

| 指标 | 数值 |
|---|---:|
| 载荷位置RMS E_p | 0.811073 mm（0.000811073335 m） |
| 载荷姿态RMS E_R | 0.683909 deg（0.0119364641 rad） |
| 载荷最大位置误差 | 2.186883 mm |
| 载荷最大姿态误差 | 1.306360 deg |

| 机械臂 | Internal Force RMS / N | Internal Moment RMS / N·m |
|---|---:|---:|
| arm1 | 3.27516832 | 0.997350588 |
| arm2 | 3.27516832 | 1.0243992 |

## 抓持接管阶段峰值（weld_hold，单独报告）

窗口：[8.500, 9.500) s；实际1000/1000个样本；状态：完整。

最大位置误差：0.948502 mm。
最大姿态误差：0.020556 deg。

焊接前的预抓取样本不进入这些跟踪或Internal指标；接管峰值不并入circle/disturbance RMS。
