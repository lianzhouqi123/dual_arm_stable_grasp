# Zeng adapted implementation

`controller.py`是本轮独立闭环实际调用的实现，顶层`../zeng.py`保留历史checkpoint兼容导入。

| 原公式或适配项 | 函数/状态 |
|---|---|
| 式(18)/(19)，实际参考点有限时间观测器及增益更新 | `LocalObservers.advance`，`state[:,0]`、`gains[:,0]`；仅node0有当前参考点测量 |
| 式(21)/(22)，期望x/v/a分布式观测及增益 | `LocalObservers.advance`，`state[:,1:4]`、`gains[:,1:4]`；follower仅因果peer包 |
| 抓取偏移及末端参考估计 | `ZengAdapted.step`的`refs`构造、各节点observer与自身EEF；无true G |
| 式(7)–(10)，operation/internal负载分配关系 | `ZengAdapted.step`：共同估计参考点Fi,r与因果`internal`；取代式(32)材料Ko构造 |
| 式(33)/(49)，完整虚拟阻抗、K/B、罐及许可 | `self.impedance[i]`，只读V1 `AdaptiveImpedance.step`；同一因果广义力用于阻抗与罐 |
| 式(55)/(56)交叉耦合跟踪参考 | `ZengAdapted.step`：`coupling_integral`、`s/sdot`、`qd/qdd`，显式本地根漂移适配 |
| 式(60)/(62)，RBF单范数控制及θ更新 | `PhysicalNeuralNorm.step`，2401节点、36D本地regressor、`theta`及精确冻结系数泄漏步 |
| SO(3)局部位姿与功率共轭 | `LocalChart`、`left_jacobian`；Q=AᵀF，不能把角速度当欧拉角导数 |
| 被动基座合法驱动与Z3固定惯量尺度 | `../actuation.py`离线分析；`../coordinate_profile.py`；在线只向实际12个臂motor输出 |

所有参数及实质差异均见本轮结果的`PARAMETER_FREEZE.md`、`ZENG_INTERNAL_SEMANTICS.md`和`ZENG_ACTUATION_FEASIBILITY.md`。三套候选实际到8.504/8.572/8.953秒，随后超限请求被原硬安全拒绝；不继续、不拼接，不据此宣称原论文算法失效或驱动结构根本不可实现。第三组的补充登记以及L1来源记录限制均明确披露。原理论并未在本六维、有限通信、受限驱动适配上重新证明。
