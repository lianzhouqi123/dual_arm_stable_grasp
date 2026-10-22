# 当前全频带demo的运行依赖与controllers整理

当前入口为 `demo/demo_local_fullband_admittance_full_demo.py`。它不依赖其他demo或analysis源码。

本轮实际删除 **20个旧控制器源码、36个控制器缓存文件**，保留当前快速模式及本地参考审计模式需要的 **10个控制器源码**。目录中保留的文件如下。

| controllers文件 | 实际用途 |
|---|---|
| `c2_interval_bounds.py` | 连续区间位置/速度保守认证 |
| `common_centered_eef_admittance_v1.py` | CommonCenteredBasis、零LF参考合成和末端增量执行 |
| `fixed_shape_numerics.py` | 固定维度数值特化 |
| `local_admittance_primitives.py` | 六维参数、非线性势能、SO(3)合成及C2多项式/极值 |
| `local_admittance_r1_reference.py` | 资格包、同步接管和恢复参考状态机 |
| `local_admittance_r1_settings.py` | R1逐运行配置及验证 |
| `local_fullband_admittance_fast.py` | 快速全频带导纳、R1执行和绘图采样 |
| `local_fullband_admittance_reference.py` | 本地导纳详细审计参考核心 |
| `rbf_v3.py` | Primary、物体/抓取估计、移动基座动力学接口和局部RBF |
| `tick_dynamics_cache.py` | 当前tick内严格匹配状态的动力学缓存 |

`common_centered_eef_admittance_v1.py`虽然来自旧实验，但当前仍使用其中的基坐标、参考合成和末端增量执行函数，不能整文件删除。`rbf_v3.py`已独立实现Primary/RBF需要的控制逻辑，不需要旧同名控制器文件作为依赖。

载荷估计器导出接口 `developsuit/estimators/payload_grasp_estimate.py` 原先仍引用旧 `deployable_common_pd.py`。现改为直接导出 `rbf_v3.py` 中的三个正式接口：`NominalPayloadGraspEstimator`、`PayloadGraspEstimate`、`grasp_blocks_from_points`。这三个定义及其帮助函数与原实现AST完全相同，避免为一个重复导出保留整套旧控制器。

## 删除的旧控制器

```text
adaptive_reduced_virtual_reference_regulator_v1.py
common_ntsmc.py
common_ntsmc_evaluation.py
deployable_common_pd.py
local_potential_gradient_tradeoff_regulator_v2.py
local_rbf_evaluation.py
local_rbf_residual.py
local_rbf_residual_v2.py
local_rbf_v2_evaluation.py
pinocchio_nominal_backend.py
potential_based_performance_compliance_regulator_v1.py
reach_bandlimited_self_inertia_v3.py
relative_compliance_layer.py
relative_internal_admittance_6d.py
structurally_corrected_virtual_reference_tradeoff_v4.py
v1_2_6d_evaluation.py
v1_2_qualification.py
v3_adaptive_arm_execution_v1.py
v3_local_arm_residual_adaptation_v2.py
virtual_reference_common_performance_tank_v5.py
```

## 其余必要输入

当前demo依赖的运行Python源码仍为27个：当前demo 1个、上述controllers 10个，以及runtime、通信、Observer和utils中的实际依赖。`developsuit/estimators`是保留的独立导出接口，不是当前demo的输入依赖。

静态输入为以下两个JSON、一个XML及XML引用的14个STL，完整demo运行保留集共44个文件：

```text
configs/rbf_v3_frozen_config.json
configs/rbf_v3_grasp_calibration.json
developsuit/assets/robots/mobile_robot.xml
developsuit/assets/robots/meshes/gripper/（XML引用的7个STL）
developsuit/assets/robots/meshes/rm_65_arm/（XML引用的7个STL）
```

`developsuit/runtime/local_fullband_plant.py`负责从零预抓取、任务轨迹和Primary/Observer工厂；`local_fullband_runtime.py`负责必要运行态及名义EEF参考。`developsuit/utils/local_fullband_task.py`负责现场物理burst生成和评价参数。旧LF标度JSON不再读取。

历史results、fig、tests和pycache不是运行输入；运行时会创建本次结果和图片目录。上面的保留范围面向当前demo；已删除旧控制器提供的其他历史实验API不再保留。

## 本轮验证

- 剩余29个项目Python源码全部编译、导入成功；没有对已删除控制器的悬空导入。
- 清理前快照与清理后均从零真实仿真36秒：36000物理步、27500闭环样本。
- 预抓取、任务/物理burst、闭环时序和终态共54个数组字段完全一致。
- R1/C2均启用时，快速和本地参考审计各对照500个真实tick；所有记录数组及R1事件与清理前一致。
- 清理后生成16张PNG和分阶段指标Markdown；没有改动当前demo、10个有效控制器、物理模型或参数。完整36秒验证使用headless，本轮未重跑viewer。

[验证与删除明细](../results/controller_cleanup_validation.json)。当次图片及指标位于 `fig/local_fullband_admittance_full_demo/controllers_cleanup_validation/`，数据位于同名results子目录。验证证据不是demo的运行输入。
