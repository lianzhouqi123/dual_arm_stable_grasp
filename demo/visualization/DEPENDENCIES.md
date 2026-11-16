# B0 / G2-G5 主 demo 依赖

主入口 `demo/demo_local_fullband_admittance_full_demo.py` 与 B0 共用生产控制路径；运行不依赖研究目录 g2g2/g2g4 或历史结果。

| 文件 | 当前职责 |
|---|---|
| `controllers/a4_local_admittance.py` | G2-G5 线性功率对偶 RK4、本地 SO(3) EEF P/D、B0–B3 因素门控及控制版本 |
| `controllers/local_fullband_admittance_fast.py` | `attach_a4`、当前运动学快照、Primary/Observer/RBF 调度、力矩执行和物理保护 |
| `controllers/local_admittance_primitives.py` | 导纳参数、SO(3) 左 Jacobian/导数和完整参考合成 |
| `controllers/common_centered_eef_admittance_v1.py` | 既有阻尼 Jacobian 逆、名义关节惯性执行及诊断坐标工具 |
| `controllers/rbf_v3.py`、`fixed_shape_numerics.py` | Primary NTSMC、名义动力学、物体/抓取估计、RBF 和固定维数值执行 |
| `controllers/tick_dynamics_cache.py` | 单 tick 内按完整当前状态匹配的 Pinocchio 缓存 |
| `runtime/local_fullband_runtime.py` | 正式运行态与刚性名义 EEF 参考 |
| `runtime/local_fullband_plant.py` | MuJoCo 场景、从零预抓取、Primary/Observer 工厂及物理协议 |
| `runtime/local_fullband_checkpoint.py` | 完整原生/动态历史保存与版本/组别校验；不插入 forward 或积分 |
| `p4_s3b/observer.py` 及 Observer/通信/utils 模块 | 正式因果接触测量、100 Hz Primary 包、任务生成、记录与离线评价 |

旧 R1/REF1 类仍为历史研究工具的导入兼容保留；B0 的正式执行不创建资格节点或 REF1 接收器，不调用 Secondary 通信、Relative 协调或 Common 投影。

静态输入为 `configs/rbf_v3_frozen_config.json`、`configs/rbf_v3_grasp_calibration.json`、`developsuit/assets/robots/mobile_robot.xml` 及其引用的机械臂、夹爪和底盘网格/材质。

虚拟参考界为 MONITOR_ONLY；原请求力矩、actuator/关节范围、weld、solver 与有限性保护仍执行。参数和使用方法见 [阶段运行说明](README.md) 与 [实验与论文入口](../../README.md)。表中 `controllers/`、`runtime/` 等路径均相对于仓库的 `developsuit/`。

清理后主 demo 不再导入未使用的 LifecycleRecovery、FilteredInputHF1、DEFAULT_R1_SETTINGS。保留的 R1Settings / RelativeReferenceSettings 用于既有参数序列化与兼容接口，不能按名称判断为未使用后删除。
