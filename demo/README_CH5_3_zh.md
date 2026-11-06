# 第五章5.3正式三方法比较

环境为`mujoco_warp_rl`。生产控制器、Observer和模型不变；三组使用同一冻结扰动从0秒各执行36000个1ms物理步。

```bash
conda activate mujoco_warp_rl
python -B demo/demo_ch5_3_comparative_studies.py --methods Proposed Liu Carriero --headless \
  --out results/ch5_3_comparative_studies_20261030
```

非空输出目录会自动增加运行ID；不覆盖已有实验。全部输入/源码在启动前封存，worker执行封存入口。`--seed`只能确认已冻结的扰动seed=20261025；初始化seed=20261027。`--methods`可选子集，但缺失方法不会被填成零，完整三方法验收需要三个真实运行。

短接管检查不进入正式表：

```bash
python -B demo/demo_ch5_3_comparative_studies.py --duration 8.62 --out results/ch5_3_preflight_new
```

可以先`--prepare-only`封存，再用同一输出目录和`--resume-prepared`执行；只能对尚无轨迹的已准备目录运行。

纯后处理、出图和验证不推进物理仿真，入口会禁止`mj_step`：

```bash
python -B demo/demo_ch5_3_comparative_studies.py --out results/ch5_3_comparative_studies_20261030 --mode postprocess
python -B demo/demo_ch5_3_comparative_studies.py --out results/ch5_3_comparative_studies_20261030 --mode plot
python -B demo/demo_ch5_3_comparative_studies.py --out results/ch5_3_comparative_studies_20261030 --mode verify
CH5_3_OUT=results/ch5_3_comparative_studies_20261030 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python -B -m pytest tests/test_ch5_3_comparative_metrics.py -q -p no:cacheprovider
```

完全独立的复算器只依赖NumPy/SciPy，不导入控制器或MuJoCo：

```bash
python -B -m analysis.ch5_3_independent_metrics --out results/ch5_3_comparative_studies_20261030
python -B -m analysis.ch5_3_independent_metrics --out results/ch5_3_comparative_studies_20261030 --verify
python -B -m analysis.ch5_3_paper_figures --out results/ch5_3_comparative_studies_20261030
```

正式Force/Moment含每臂归一化；位置以COM为参考；torque-rate以真实actuator_force连续差分，含窗口前一帧。精确定义与控制器适配见输出audit/comparison_conditions.md和baseline_fidelity_and_adaptation.md。

当前生产G2–G5的Secondary Relative/REF1和Common投影关闭，Primary保留100Hz协调；入口不会为了任务文字重新开启旧机制。评价Observer独立于控制器，统一完成包协议，延迟与力矩参考点搬运显式记录。原历史字段保留作诊断，正式评价字段见RAW_SCHEMA。
