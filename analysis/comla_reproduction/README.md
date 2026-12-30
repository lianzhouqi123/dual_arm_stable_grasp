# CoMLA 3G-2 至 3H-4 数据复现

从项目根目录运行。入口会从零生成仿真数据。历史 `results/` 和 `codex_report/` 可以都不存在。日常运行仍使用项目的 demo。本目录只用于论文实验复现。

## 在本机运行

```bash
conda activate mujoco_warp_rl_v2611
python analysis/comla_reproduction/reproduce.py --check
python analysis/comla_reproduction/reproduce.py --phase 3g2
python analysis/comla_reproduction/reproduce.py --phase 3h4
```

默认写到 `results/comla_reproduction/<时间戳>/`，每次创建新目录。指定 `--out 路径` 时，路径必须尚不存在。可重复指定 `--phase`，共用依赖只生成一次。

```bash
# 只看清单，不启动仿真
python analysis/comla_reproduction/reproduce.py --all --full --plan
# 七个阶段的代表工况，共 26 组主轨迹，另含回放与局部扰动
python analysis/comla_reproduction/reproduce.py --all --workers 4
# 完整范围，共 222 组主轨迹，另含 16 组局部参数试验、回放及矩阵计算
python analysis/comla_reproduction/reproduce.py --all --full --workers 4
# 只读复查已有输出，将路径换成运行时打印的目录
python analysis/comla_reproduction/reproduce.py --verify results/comla_reproduction/某次运行目录
```

实测一条双臂 P0 轨迹约 622 MiB，G4 约 523 MiB。全量建议预留 200 GiB 以上。实际用量随工况变化。`--workers` 控制并发主任务数。局部差分还会用 Linux fork 创建独立子进程。耗时较长时可查看输出下的 `logs/`。每个工况的轨迹指纹通过后记入 `verified.json`。遇到错误会中止，保留当次文件供排查。重新运行需选新目录。

## 各阶段范围

|参数|默认范围|加 `--full`|
|---|---|---|
|3g2|双臂 P0、B3，扰动与零扰动配对|31 个标签 × B3、F11、P0、P05、P1、A0，另加 6 个 OFF|
|3g3|D2 与 G4，P0、P0_REF、L、R，均含零扰动|相同|
|3g4|G4 的 P0、REF、S，均含零扰动|相同|
|3h1|双臂 11 的 100、12000 窗口，数字储能和局部矩阵|5 个回放标签、23 个窗口、模态、见证方向、连续周期及局部参数试验|
|3h2|继承 3h1，两个窗口的逐步矩阵、细化及 30 步试验|7 个窗口，77 组逐步差分与 13 组细化|
|3h3|继承 3h2，26 组局部试验、矩阵重建及特征根符号检查|矩阵重建扩展到 7 个窗口|
|3h4|B1、P1 和各自的零扰动基线，143 个直接返回矩阵|含完整 3h1 至 3h3 依赖、14 个工作域工况、局部方向扰动、联合储能计算|

3H-4 的 P1 表示固定 P0 在该阶段扰动倍率 1 下的工况，与 3G-2 里名为 P1 的方案含义不同。3H 回放读取本次生成的 P0 轨迹，并在扰动分支前核对回放数组。3G-3 和 3G-4 沿用历史冻结决策，复查参考轨迹后运行候选方案。此流程没有重新进行参数搜索、预测预注册、原报告编排或探索性失败试验。

## 数据与验收

- `plan.json` 记录阶段、标签和软件版本。`kernel/jobs.json` 冻结双臂种子及阻尼、质量和摩擦倍率。`3h4/cases.py` 定义工作域尺度。
- 双臂和多臂基线在输出下的 `dual/` 与 `multi/`。动态反馈轨迹在 `3g2/`、`3g3/`、`3g4/`。3H 的回放、局部差分和主工况在各自阶段目录。随运行产生的 CSV、证书和紧凑矩阵在 `code/3h*/`。
- `expected.json` 存放历史状态、实际力矩、焊接约束力和抓持点坐标的 SHA-256。每条轨迹核对全部 16500 个闭环样本。双臂另含 8500 步预抓持。`diagnostics.json` 记录关键矩阵、局部轨迹与参数变体的指纹。运行结束写出 `diagnostics_verified.json`。检查针对指定数值数组，不涵盖每个输出文件或运行耗时。
- `summary.json` 中的 `JF_N` 为最后 8000 个样本上，扰动与配对零扰动的内力平移分量之差，按时间和机械臂平均平方范数后开方，单位 N。无对应零扰动时不会给出该值。
- `--verify` 会重新读取上述轨迹和诊断数组。跨 CPU、数值库或版本的浮点舍入差异也会触发严格指纹失败。请先核对软件版本，再做数值误差分析。

## 环境与版本

本机使用 Linux、Python 3.11。入口自动查找 `~/.local/share/comla/py311` 的 MuJoCo 3.11.0、Pinocchio 4.1.0 和 NumPy 2.4.6，以及 `~/.local/share/comla/flint-0.9.0` 的 python-flint。更换电脑时先准备原项目的 Python 环境和系统依赖，再按需安装固定版本。可使用独立目录避免改动原环境。

```bash
python -m pip install --target "$HOME/.local/share/comla/repro311" -r analysis/comla_reproduction/requirements.txt
python analysis/comla_reproduction/reproduce.py --deps "$HOME/.local/share/comla/repro311" --check
python analysis/comla_reproduction/reproduce.py --deps "$HOME/.local/share/comla/repro311" --phase 3h4
```

历史运行使用的 394 个源码与资源文件由 `frozen/SOURCE_SNAPSHOT_SHA256.json` 校验。387 个复用工程文件，7 个差异文件位于 `frozen/overlay/`。主项目基准提交为 `69c6036`。若以后修改共用源码导致校验失败，可在独立 Git worktree 检出包含本目录的整理版本运行。请勿为通过检查直接重写指纹。冻结元数据中保留的旧目录名只用于溯源。

建议将此目录和各阶段 Markdown 报告一起提交。若论文仍需复核未覆盖的历史工况或中间结果，请保留对应的原始数据归档，直至全量复现验收完成。
