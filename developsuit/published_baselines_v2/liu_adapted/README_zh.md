# Liu adapted implementation

`controller.py`是本轮独立闭环实际调用的实现，顶层`../liu.py`保留历史checkpoint兼容导入。

| 论文或适配项 | 函数/状态 |
|---|---|
| 式(7)名义运动与运动修正分工 | `LiuAdapted.__init__`，只读V1 `liu/planning.build_nominal_plan`，`plan.at` |
| 式(8)–(11)的六维wrench误差及式(9)输出 | `LiuAdapted.step`，只读V1 `joint_error_from_wrench` / `equation9` |
| 虚拟Kv与作用反作用、作用点搬运 | `self.Kv`、`h/href/xi`、`move_wrench`；Kv不是weld材料刚度 |
| 分布式邻居/通信时延 | `self.bus`，100Hz不可写packet，1ms传输，25Hz更新`self.correction` |
| 1kHz低层速度执行适配 | `command`、`velocity_error`、`torque_integral`、名义机器人臂M/h；无载荷Primary |

参数在`../configuration.py`；模型、测量、安全和任务协议只复用原接口。输入是本地q/dq/J、名义臂动力学、本地六维F/T和已到达peer xi；输出为原12个机械臂motor力矩。论文理想速度和材料刚度定理不自动适用于本虚拟Kv/PI/被动基座实现。

首套候选从0秒独立连续到32秒，归类`VALID-CLOSED-LOOP / PERFORMANCE-LIMITED`。详细指标、通信、公式差异及复现见`results/p7_c1_published_baseline_physical_adaptation_v2/LIU_ADAPTATION.md`和`REPORT_zh.md`。
