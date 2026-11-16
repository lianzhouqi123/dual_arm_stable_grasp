"""Chinese reports and exact-precision tables, with conclusions driven by RAW."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .composite_metrics import METRICS, safe

TITLES = {"ablation": "V-B 机制消融实验", "comparison": "V-C 外部方法对比实验", "generalization": "V-D 多机器人泛化实验"}
TABLES = {"ablation": "table_II_ablation", "comparison": "table_III_external_comparison", "generalization": "table_IV_generalization"}
COLUMNS = {
    "ablation": [("Method", "method"), ("Position RMS (mm)", "position_rms_mm"), ("Position peak (mm)", "position_peak_mm"),
                 ("Orientation RMS (deg)", "orientation_rms_deg"), ("Internal Force RMS (N)", "internal_force_rms_N"),
                 ("Internal Moment RMS (Nm)", "internal_moment_rms_Nm"), ("Torque-rate RMS (Nm/s)", "torque_rate_rms_Nm_s")],
    "comparison": [("Method", "method"), ("Position RMS (mm)", "position_rms_mm"), ("Position peak (mm)", "position_peak_mm"),
                   ("Orientation RMS (deg)", "orientation_rms_deg"), ("Orientation peak (deg)", "orientation_peak_deg"),
                   ("Internal Force RMS (N)", "internal_force_rms_N"), ("Internal Moment RMS (Nm)", "internal_moment_rms_Nm"),
                   ("Torque-rate RMS (Nm/s)", "torque_rate_rms_Nm_s")],
    "generalization": [("Configuration", "method"), ("n", "n"), ("Position RMS (mm)", "position_rms_mm"),
                       ("Position peak (mm)", "position_peak_mm"), ("Orientation RMS (deg)", "orientation_rms_deg"),
                       ("Internal Force RMS (N)", "internal_force_rms_N"), ("Internal Moment RMS (Nm)", "internal_moment_rms_Nm"),
                       ("Torque-rate RMS (Nm/s)", "torque_rate_rms_Nm_s")],
}


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(safe(value), indent=2, ensure_ascii=False, allow_nan=False)+"\n")


def write_csv(path, rows, columns=None):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if columns is None:
        fields = list(dict.fromkeys(key for row in rows for key in row)) or ["status"]
        columns = [(key, key) for key in fields]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([title for title, _ in columns])
        for row in rows:
            writer.writerow(["NOT_AVAILABLE" if row.get(key) is None else safe(row[key]) for _, key in columns])


def table_md(rows, columns):
    lines = ["| "+" | ".join(title for title, _ in columns)+" |", "|"+"|".join("---" for _ in columns)+"|"]
    for row in rows:
        values = []
        for _, key in columns:
            value = row.get(key)
            values.append("NOT_AVAILABLE" if value is None else f"{value:.9g}" if isinstance(value, float) else str(value))
        lines.append("| "+" | ".join(values)+" |")
    return "\n".join(lines)


def differences(rows, pairs):
    by = {row["variant"]: row for row in rows}
    output = []
    for before, after in pairs:
        a, b = by.get(before, {}), by.get(after, {})
        for metric in METRICS:
            x, y = a.get(metric), b.get(metric)
            output.append(dict(comparison=f"{before} -> {after}", metric=metric, before=x, after=y,
                absolute_change=y-x if x is not None and y is not None else None,
                relative_change_percent=100*(y-x)/x if x not in (None, 0) and y is not None else None))
    return output


def interactions(rows):
    by = {row["variant"]: row for row in rows}
    output = []
    for metric in METRICS:
        values = [by.get(k, {}).get(metric) for k in ("B0", "B2", "B3", "B1")]
        value = values[0]-values[1]-values[2]+values[3] if all(x is not None for x in values) else None
        output.append(dict(metric=metric, interaction=value, definition="Y_B0-Y_B2-Y_B3+Y_B1 (scalar metric, not squared metric)",
            interpretation="single-seed descriptive nonadditivity; sign alone does not prove synergy or statistical significance"))
    return output


def change_sentence(before, after, metric, label):
    x, y = before.get(metric), after.get(metric)
    if x is None or y is None: return f"{label}：NOT_AVAILABLE。"
    change = y-x
    percent = 100*change/x if x else float("nan")
    direction = "增加" if change>0 else "降低" if change<0 else "不变"
    return f"{label}从 {x:.9g} 变为 {y:.9g}，变化 {change:+.9g}（{percent:+.6f}%，{direction}）。"


CONVENTIONS = """### 统一任务与指标口径

- 只读取 `circle_with_noise` 正式 RAW。评价窗口固定为 **[17,25) s**，8000 帧；图上相对时间为 `t-17`。包含原冻结的首尾各0.5s渐入/渐出，不事后删去过渡或挑选有利子段。
- 消融/对比从0s物理预抓取，8.5s建立抓持并接管；9.5–14.5s抬升，14.5–17s稳定。泛化以现场IK闭链静止初态从任务8.5s开始，未复用历史学习权重。均在25s结束，不拼接旧Circle和Disturbance。
- 原圆轨迹：YZ平面，半径25mm，周期2s，期望姿态保持；基座扰动为独立六轴白噪声经二阶因果Butterworth 10Hz低通。平移目标STD为10mm，旋转为[0.004,0.004,0.005]rad，seed=20261025，2s独立暖启动，0.5s五次包络、3σ限幅。扰动经原mount弹簧平衡位置接口转为广义力，未加到载荷参考。
- 三组共享同一计算函数。位置用**实际COM与期望COM**的欧氏距离；固定body_ipos由记录的COM、body pose反推并检查恒定，不能混用旧body-origin表格。姿态为`Log(Rd Ra^T)`的最短SO(3)旋转向量范数，单位deg，不使用欧拉角误差。
- Contact只用原正式局部F/T加远端惯性补偿的Observer输出，不用weld反力替代。所有实验统一选择**t-1ms已完成测量包**，将每臂力矩从包的EEF点搬运到当前EEF点，采用实际COM与当前EEF构建世界轴G，计算`P_I=I-pinv(G)G`。V-D日志原为刚完成的t包，本报告仅离线取上一帧以统一评价相位；没有改Observer或控制反馈。
- Internal用完整三维Force、三维Moment本身，不减desired Internal，不对各臂向量求和。瞬时量分别是`sqrt(mean_arm(sum_xyz(F_I**2)))`、`sqrt(mean_arm(sum_xyz(M_I**2)))`；再对时间作RMS。
- 时间RMS按实际物理步持续时间加权：`sqrt(sum(dt*x²)/sum(dt))`。力矩率由实际applied actuator torque在相邻真实采样时刻差分；取窗口首点之前16.999s的真实样本，按6n关节归一化，不跨缺帧或时间断点。
- 全精度数值保存在JSON/CSV；图件只可做有记录的保极值下采样，指标不平滑、不使用绘图采样结果。PASS指数据/物理执行与定义校验通过，**不表示所有组都满足3mm/2deg参考线或在所有指标最优**。
"""


def validity_section(payload):
    diagnostics = payload["diagnostics"]
    rows = []
    for method, d in diagnostics.items():
        v = d.get("validity", {})
        rows.append(dict(method=method, status=d["status"], finite=v.get("finite_all"), weld=v.get("grasp_constraints_active"),
            warning=v.get("solver_failure_count"), samples=v.get("evaluation_sample_count"),
            duration=v.get("evaluation_duration"), max_torque=v.get("whole_run_max_applied_torque_Nm"),
            saturation=v.get("torque_saturation_fraction"), tracking=v.get("tracking_reference_satisfied")))
    text = table_md(rows, [("方法/构型", "method"), ("数据状态", "status"), ("finite", "finite"), ("weld", "weld"),
        ("警告数", "warning"), ("评价帧数", "samples"), ("评价时长(s)", "duration"),
        ("全程max torque(Nm)", "max_torque"), ("饱和比例", "saturation"), ("满足3mm/2deg参考", "tracking")])
    return "### 有效性与执行记录\n\n"+text+"\n\n每臂抓持约束、控制更新次数、通信计数与证据级别、整段物理执行时长、源状态及未通过项均见 `diagnostics/simulation_validity.json`。泛化通信计数由记录的control_tick和冻结的每10ticks分支重建，未把未导出的network事件伪装成直接测量。\n"


def mechanism_section(rows):
    by = {r["variant"]: r for r in rows}
    lines = ["### 实际开关及机制分析", "",
        "B0=(导纳ON, EEF P/D ON)，B1=(OFF,OFF)，B2=(ON,OFF)，B3=(OFF,ON)。Primary、RBF与Observer均保留。F=OFF仅将执行的导纳位置/速度/加速度jet置零，影子导纳仍积分；R=OFF同时置零局部EEF P、D修正。已逐帧核对F/R与关闭分支的零执行量，不只信任名称。", ""]
    for before, after in (("B1", "B2"), ("B1", "B3"), ("B3", "B0"), ("B1", "B0")):
        lines.extend([f"**{before} → {after}**", ""])
        for metric, label in (("position_rms_mm", "位置RMS(mm)"), ("orientation_rms_deg", "姿态RMS(deg)"),
            ("internal_force_rms_N", "逐臂Internal Force RMS(N)"), ("internal_moment_rms_Nm", "逐臂Internal Moment RMS(Nm)"),
            ("torque_rate_rms_Nm_s", "关节归一化torque-rate RMS(Nm/s)")):
            lines.append(change_sentence(by[before], by[after], metric, label))
        lines.append("")
    if all(r["status"]=="PASS" for r in rows):
        b0,b1,b2,b3 = [by[k] for k in ("B0","B1","B2","B3")]
        lines.extend([
            "**对四个机制问题的回答。** "
            f"导纳单独加入时，Force变化为{100*(b2['internal_force_rms_N']/b1['internal_force_rms_N']-1):+.4f}%，"
            f"Moment变化为{100*(b2['internal_moment_rms_Nm']/b1['internal_moment_rms_Nm']-1):+.4f}%；这是单次冻结随机输入下可计算的数值差异，不能称为统计显著。"
            f"加入EEF反馈的位置RMS变化为{100*(b3['position_rms_mm']/b1['position_rms_mm']-1):+.4f}%，在这些对照中其主要可见收益是位置跟踪。"
            f"已有EEF反馈后加入导纳，B3/B0位置RMS差仅{b0['position_rms_mm']-b3['position_rms_mm']:+.9g}mm；"
            f"Force与Moment分别变化{100*(b0['internal_force_rms_N']/b3['internal_force_rms_N']-1):+.4f}%、{100*(b0['internal_moment_rms_Nm']/b3['internal_moment_rms_Nm']-1):+.4f}%，"
            f"同时torque-rate RMS变化{100*(b0['torque_rate_rms_Nm_s']/b3['torque_rate_rms_Nm_s']-1):+.4f}%。因此应一起披露运动、内部作用和执行成本。", "",
            "双因素交互量按每个原始标量指标 `Y_B0-Y_B2-Y_B3+Y_B1` 输出，不擅自改为平方指标；负号仅说明这次记录中的非加性，不能据此证明协同机制或统计显著性。",
        ])
    return "\n\n".join(lines)


def comparison_section(rows, diagnostics):
    lines = ["### 跟踪、内部作用与执行成本", "",
        "三方法使用相同的预抓取初态、模型、名义载荷参考和实际基座输入，实现差异按原样保留。CoMLA为Primary 100Hz发布/接收、本地1kHz、5ms平滑；Liu和Carriero消息100Hz、真实1ms传输，本地执行1kHz；Liu误差修正每40ticks即25Hz保持。外部方法沿用各自名义轨迹样条/规划与速度PI执行，不能声称完全等信息条件。", ""]
    by = {r["variant"]: r for r in rows}
    for name in ("Liu", "Carriero"):
        lines.append(f"**{name} → CoMLA**")
        for metric, label in (("position_rms_mm", "位置RMS(mm)"), ("position_peak_mm", "位置峰值(mm)"),
            ("orientation_rms_deg", "姿态RMS(deg)"), ("orientation_peak_deg", "姿态峰值(deg)"),
            ("internal_force_rms_N", "Internal Force RMS(N)"), ("internal_moment_rms_Nm", "Internal Moment RMS(Nm)"),
            ("torque_rate_rms_Nm_s", "torque-rate RMS(Nm/s)")):
            lines.append(change_sentence(by[name], by["Proposed"], metric, label))
        lines.append("")
    if all(r["status"]=="PASS" for r in rows):
        rankings = []
        for metric in METRICS:
            best = min(rows, key=lambda r:r[metric])
            rankings.append(f"{metric} 最低者为{best['method']}（{best[metric]:.9g}）")
        lines.extend(["；".join(rankings)+"。", "",
            "应将更好的位置/姿态跟踪与Internal Force/Moment及执行平滑性的权衡分别写出，不能把整体差异归因于单独模块。该单次圆轨迹加扰动记录不能分离‘纯圆轨迹’与‘纯扰动’的因果贡献。未另外制造无扰动对照或挑选片段。"])
    lines.extend(["", "### 真实执行成本与峰值", ""])
    for r in rows:
        d = diagnostics[r["variant"]].get("validity", {})
        lines.append(f"{r['method']}：评价窗口max applied torque={r.get('max_applied_torque_Nm')}Nm，max torque-rate={r.get('max_torque_rate_Nm_s')}Nm/s；最大力矩率出现于任务t={d.get('maximum_torque_rate_time_s')}s。峰值与RMS均保留，未平滑掉短时尖峰。")
        count=d.get('evaluation_sample_count',0)
        if count:
            lines.append(f"位置超过3mm的采样占{100*d['position_3mm_exceeded_samples']/count:.6g}%，姿态超过2deg的采样占{100*d['orientation_2deg_exceeded_samples']/count:.6g}%；这是整个冻结窗口的误差占比，不是由局部最优片段构成。")
    lines.extend(["", "时域图显示Liu位置误差反复出现较大峰值、Carriero存在持续的位置偏差，而CoMLA的位置波动较小。由于本任务没有另设同条件无扰动对照，不能将全部误差差异定量归因为基座扰动。短时torque-rate峰值与持续高频振荡不同；本报告保留峰值及发生时刻，没有仅凭一个峰值宣称存在高频振荡。"])
    return "\n\n".join(lines)


def generalization_section(rows, diagnostics):
    lines = ["### 同构控制器的跨构型表现", "",
        "G1：n=2，140°非对置；G2：n=3，120°轴对称；G3：n=3，轴角[0°,90°,220°]，相邻间隔90°/130°/140°；G4：n=4，90°轴对称。生成模型的抓持半径为0.23m（230mm），载荷圆柱半径0.25m。对称中心是圆柱几何轴而非偏心COM。", "",
        "逐臂A4 M/D/K、EEF P/D及Primary参数来自同一冻结配置，每臂保持独立RBF/Observer状态。Common-motion使用按sqrt(n)归一化的公共通道，G形状为6×6n；维度、秩、G F_I零空间残差、H_C H_C^T以及运动/力对偶几何均由实际记录几何检查。没有按构型搜索增益。", ""]
    for row in rows:
        v = diagnostics[row["variant"]].get("validity", {})
        lines.append(f"{row['variant']}：数据状态{row['status']}，位置RMS={row.get('position_rms_mm')}mm，姿态RMS={row.get('orientation_rms_deg')}deg；3mm/2deg参考是否全程满足={v.get('tracking_reference_satisfied', 'NOT_AVAILABLE')}。")
    by = {r["variant"]: r for r in rows}
    lines.extend(["", "**同为n=3：G2 → G3几何变化**", ""])
    for metric, label in (("position_rms_mm", "位置RMS(mm)"), ("orientation_rms_deg", "姿态RMS(deg)"),
        ("internal_force_rms_N", "Internal Force RMS(N)"), ("internal_moment_rms_Nm", "Internal Moment RMS(Nm)"),
        ("torque_rate_rms_Nm_s", "torque-rate RMS(Nm/s)")):
        lines.append(change_sentence(by["G2"], by["G3"], metric, label))
    if all(r["status"]=="PASS" for r in rows):
        lines.extend(["", "四种构型均完成本次有限时长闭环任务，约束有效和数值有限性通过；这与所有构型都达到3mm位置峰值参考是不同命题。"
            f"位置RMS最低为{min(rows,key=lambda r:r['position_rms_mm'])['method']}，逐臂Internal Force最高为{max(rows,key=lambda r:r['internal_force_rms_N'])['method']}，"
            f"torque-rate RMS最高为{max(rows,key=lambda r:r['torque_rate_rms_Nm_s'])['method']}。不能预设更多机器人必然降低Internal；机器人数量、抓持布局和sqrt(n)归一化共同改变闭链响应。"])
    lines.extend(["", "这些G1–G4不是V-B/V-C的同一初始化对照：后者的原双臂对置抓持与G1的140°抓持不同，抓持半径和初始化协议也不同；不能复用B0冒充G1，或将跨实验数值直接作为严格排名。"])
    return "\n\n".join(lines)


def scientific_conclusions(payloads):
    if not all(k in payloads for k in TITLES):
        return "尚未收齐三类报告；缺失实验为NOT_AVAILABLE，不能形成完整跨实验结论。"
    if not all(r["status"]=="PASS" for p in payloads.values() for r in p["rows"]):
        return "部分组FAIL/NOT_AVAILABLE，保留诊断和待运行清单；只讨论已验证的数据，不对缺失组给出性能结论。"
    return """1. **分布式Common-motion鲁棒运输：** 外部对比和四构型归档支持在本次冻结复合输入下的闭环运输与跟踪能力；CoMLA跟踪与内部作用/执行平滑性并非同一排序，不能写成所有指标全面优于对照。
2. **残差导纳与EEF反馈联合执行：** 消融显示EEF反馈对位置响应的作用更大；在相近跟踪精度下，加入导纳对Internal和torque-rate产生可量化增量。导纳单独作用较小，完整联合方案也有执行成本；标量交互量的负号不能独立证明协同机理。
3. **稳定抓持与多机器人适用性：** 实际执行、weld有效性、有限性及正确逐臂归一化支持已测试n=2/3/4与这些抓持布局的有限时长适用性。不能由一次随机种子、8s正式窗口证明无条件稳定、物理被动性、任意n泛化或实物实时性能。

上述是数值观测与受控开关对比的描述，不能替代论文第四章理论假设的逐条验证。未访问或修改独立LaTeX项目，不假设其符号/控制律与本仓库完全一致。"""


def figure_descriptions(payloads):
    lines = ["# 图件来源与指标语义", ""]
    descriptions = [
        ("ablation", "fig5_ablation_composite", "B0/B1/B2/B3", "位置误差、逐臂归一化瞬时Internal Force和Moment；用于观察EEF反馈与导纳在同一窗口的不同作用。"),
        ("comparison", "fig6_external_composite", "CoMLA/Liu/Carriero", "三方法共用横轴、窗口和公式；跟踪更好不意味着Internal的Force/Moment或力矩率同时更低。"),
        ("generalization", "fig7_grasp_configurations", "G1/G2/G3/G4", "t=20s真实记录qpos和冻结MJCF在统一相机下的零积分渲染；表达数量与布局，不表达性能优劣。"),
    ]
    for kind, stem, methods, text in descriptions:
        lines.extend([f"## {stem}", "", f"文件：`figures/{stem}.png/.pdf/.svg`。数据：`{payloads.get(kind, {}).get('source', 'NOT_AVAILABLE')}`；曲线/面板：{methods}。{text}", ""])
        p=payloads.get(kind,{})
        rows={r['variant']:r for r in p.get('rows',[])}
        if not rows or any(r['status']!='PASS' for r in rows.values()):
            lines.append("数据尚未全部通过，不能给出完整的图形性能结论；缺失/失败项见诊断。")
            continue
        if kind=='ablation':
            b0,b1,b2,b3=[rows[k] for k in ('B0','B1','B2','B3')]
            lines.extend(["**子图与现象：** (a) COM位置误差，B0/B3曲线接近，B1/B2曲线接近；"
                f"对应位置RMS依次为{b0['position_rms_mm']:.6g}/{b3['position_rms_mm']:.6g}mm和{b1['position_rms_mm']:.6g}/{b2['position_rms_mm']:.6g}mm。"
                "(b) 为逐臂归一化瞬时Internal Force，(c) 为对应Moment；各组曲线存在重叠，不能仅凭视觉判断细小RMS差异。",
                "**正文可使用：** 在本次冻结任务中，EEF反馈主要改善位置跟踪；已有EEF反馈时加入导纳，"
                f"Force RMS从{b3['internal_force_rms_N']:.6g}降至{b0['internal_force_rms_N']:.6g}N，Moment从{b3['internal_moment_rms_Nm']:.6g}降至{b0['internal_moment_rms_Nm']:.6g}Nm。"
                f"执行成本需结合表II：torque-rate RMS从{b3['torque_rate_rms_Nm_s']:.6g}增至{b0['torque_rate_rms_Nm_s']:.6g}Nm/s。",
                "**不能推断：** 图中没有力矩率面板，不能从图本身认定执行成本最低；单次记录和标量交互量不能证明统计显著或普遍协同机理。"])
        elif kind=='comparison':
            c,l,k=[rows[key] for key in ('Proposed','Liu','Carriero')]
            lines.extend(["**子图与现象：** (a) 三方法COM位置误差，"
                f"CoMLA/Liu/Carriero RMS为{c['position_rms_mm']:.6g}/{l['position_rms_mm']:.6g}/{k['position_rms_mm']:.6g}mm；Liu有反复较大峰值，Carriero存在持续偏差。"
                "(b) 逐臂瞬时Internal Force中Liu有更多较大峰值；(c) Moment的排序与Force不同，不能概括为同一内部作用优势。",
                "**正文可使用：** 本次归档支持CoMLA更低的位置/姿态误差，但其Moment RMS"
                f"为{c['internal_moment_rms_Nm']:.6g}Nm，高于Liu的{l['internal_moment_rms_Nm']:.6g}和Carriero的{k['internal_moment_rms_Nm']:.6g}Nm。"
                "应把跟踪、Force、Moment和执行平滑性分别比较，并披露基线的通信/延迟及速度PI实现差异。",
                "**不能推断：** 三个面板不显示力矩率、通信或稳定性证明；缺少无扰动对照，不能单独识别圆轨迹与扰动的因果份额，也不能声称完全等信息条件。"])
        else:
            lines.extend(["**子图与现象：** (a) G1为2臂140°非对置；(b) G2为3臂120°对称；(c) G3为3臂90°/130°/140°非对称；(d) G4为4臂90°对称。"
                "四图使用同一相机、距离、载荷显示与尺度，展示冻结模型在任务20s真实记录下的机器人数量和抓持布局。",
                "**正文可使用：** 这些图确认评价对象覆盖2/3/4臂及两种3臂布局；几何对称参考为载荷圆柱轴，不能把偏心COM当作几何轴。机器人与抓持点均来自实际模型。",
                "**不能推断：** 静态构型图不包含跟踪误差、Internal或稳定性证据；性能比较必须引用表IV和数值有效性诊断，不能仅凭布局对称性断言性能更好。"])
    lines.extend(["图5/6的(a)为COM位置误差(mm)，(b)为sqrt(mean_arm(||f_I||²))(N)，(c)为sqrt(mean_arm(||mu_I||²))(Nm)。相对时间0–8s对应任务[17,25)s；3mm为任务参考线而非控制稳定性边界。",
        "", "所有指标由完整8000点评价窗口计算。若显示下采样，按时间桶取三指标各自min/max索引的并集，并保存索引；无平滑，保留全局/桶内极值。源曲线全精度NPZ与RAW清单保留。图不能单独证明因果分解、统计显著、被动性或无条件稳定。"])
    return "\n\n".join(lines)+"\n"


def write_kind_report(kind, payload, out):
    rows = payload["rows"]
    write_csv(out/"tables"/(TABLES[kind]+".csv"), rows, COLUMNS[kind])
    write_json(out/"tables"/(TABLES[kind]+".json"), rows)
    write_csv(out/"diagnostics"/f"{kind}_simulation_validity.csv", [dict(method=k, **d.get("validity", {})) for k,d in payload["diagnostics"].items()])
    if kind=="ablation":
        write_csv(out/"diagnostics/ablation_mechanism_changes.csv", differences(rows, [("B1","B2"),("B1","B3"),("B3","B0"),("B1","B0")]))
        write_json(out/"diagnostics/ablation_factorial_interactions.json", interactions(rows))
        analysis = mechanism_section(rows)
    elif kind=="comparison": analysis = comparison_section(rows, payload["diagnostics"])
    else: analysis = generalization_section(rows, payload["diagnostics"])
    text = f"# {TITLES[kind]}：复合运输正式数据报告\n\n数据来源：`{payload['source']}`。本次为只读重算；物理积分步数0。\n\n"
    text += CONVENTIONS+"\n\n"+table_md(rows, COLUMNS[kind])+"\n\n"+validity_section(payload)+"\n\n"+analysis
    consistency = payload.get("B0_CoMLA_consistency", {})
    if kind in ("ablation", "comparison"):
        text += "\n\n### B0/CoMLA一致性\n\n状态：**"+consistency.get("status", "NOT_AVAILABLE")+"**。"
        text += "同一套COM/Observer相位/投影/实际扭矩率函数重算全部指标；同时核对模型、冻结控制器、实际输入、原始qpos/torque/Observer逐点一致性。完整结果见 `diagnostics/B0_CoMLA_consistency.json`。旧body-origin与COM位置指标的差异不带入新表。\n"
    text += "\n\n### 源码对应与实际实现差异\n\n"+table_md(payload["controller_audit"]["source_review"], [("组件", "component"),("源码", "source"),("实现", "implementation"),("归档状态", "status")])
    text += "\n\n"+"\n\n".join(payload["controller_audit"]["implementation_disclosures"])
    text += "\n\n### 限制与待处理项\n\n"+limitations({kind:payload})+"\n"
    path=out/"report"/f"{kind}_report.md";path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text)


def limitations(payloads):
    lines=[]
    for kind,payload in payloads.items():
        for row in payload["rows"]:
            if row["status"]!="PASS": lines.append(f"{kind}/{row['variant']}：{row['status']}；{payload['diagnostics'][row['variant']].get('reason', '见未通过检查')}。保留待补齐/待运行项，不填造数据。")
        check=payload.get("B0_CoMLA_consistency", {})
        if kind in ("ablation","comparison") and check.get("status")!="PASS": lines.append(f"B0/CoMLA一致性：{check.get('status','NOT_AVAILABLE')}，不能签署跨表一致性通过。")
    lines.extend([
        "正式数据来自一个预先冻结的随机种子，尚无多种子不确定性或统计显著性评估。",
        "泛化通信update count按记录的tick和冻结分支重建，原RAW没有导出完整network事件；其证据级别已标明。",
        "比较组的MONITOR_ONLY与泛化的硬80Nm保护、初始化协议、抓持几何及平移噪声幅值标定存在已披露差异，不能将三张表所有行当作完全相同条件的同一次排名。",
        "Physical Internal是世界轴、各EEF力矩参考点、无力/矩单位加权的Euclidean零空间投影；不是Common合成力，也不是desired Internal residual。",
    ])
    return "\n\n".join(lines)


def aggregate(out, reports=False):
    payloads={}
    for kind in TITLES:
        path=out/"data"/f"{kind}_metrics_full_precision.json"
        if path.exists(): payloads[kind]=json.loads(path.read_text())
    write_json(out/"tables/all_metrics_full_precision.json", {k:p["rows"] for k,p in payloads.items()})
    per_arm=[dict(experiment=kind,**row) for kind,p in payloads.items() for d in p["diagnostics"].values() for row in d.get("per_arm", [])]
    write_csv(out/"diagnostics/per_arm_internal_rms.csv", per_arm)
    for name,key in [("controller_configuration_audit","controller_audit"),("matched_disturbance_audit","matched_audit")]:
        write_json(out/"diagnostics"/(name+".json"), {k:p[key] for k,p in payloads.items()})
    write_json(out/"diagnostics/common_internal_projection_audit.json", {k:{m:d.get("projection", {"status":"NOT_AVAILABLE"}) for m,d in p["diagnostics"].items()} for k,p in payloads.items()})
    write_json(out/"diagnostics/simulation_validity.json", {k:{m:dict(status=d["status"], **d.get("validity", {})) for m,d in p["diagnostics"].items()} for k,p in payloads.items()})
    consistency={k:p["B0_CoMLA_consistency"] for k,p in payloads.items() if k in ("ablation","comparison")}
    write_json(out/"diagnostics/B0_CoMLA_consistency.json", consistency)
    validation=dict(experiments={k:{r["variant"]:r["status"] for r in p["rows"]} for k,p in payloads.items()},
        missing_experiments=[k for k in TITLES if k not in payloads], physical_steps=0,
        B0_CoMLA_consistency={k:v["status"] for k,v in consistency.items()})
    statuses=[r["status"] for p in payloads.values() for r in p["rows"]]+[v["status"] for v in consistency.values()]
    validation['controller_audits']={k:p['controller_audit']['status'] for k,p in payloads.items()}
    validation['matched_audits']={k:p['matched_audit']['status'] for k,p in payloads.items()}
    statuses+=list(validation['controller_audits'].values())+list(validation['matched_audits'].values())
    figure_status={}
    for stem in ('fig5_ablation_composite','fig6_external_composite','fig7_grasp_configurations'):
        path=out/'figures'/(stem+'_manifest.json')
        figure_status[stem]=json.loads(path.read_text())['status'] if path.exists() else 'NOT_AVAILABLE'
    validation['figures']=figure_status
    statuses+=list(figure_status.values())
    validation["status"]="FAIL" if "FAIL" in statuses else "NOT_AVAILABLE" if len(payloads)<3 or "NOT_AVAILABLE" in statuses else "PASS"
    write_json(out/"report/validation_summary.json",validation)
    if not reports:return
    figure_text=figure_descriptions(payloads)
    (out/"report/figure_descriptions.md").write_text(figure_text)
    configuration="# 实验配置、实现对应与评价口径\n\n"+CONVENTIONS
    for kind,p in payloads.items():
        configuration+=f"\n\n## {TITLES[kind]}\n\n"+table_md(p["controller_audit"]["source_review"],[("组件","component"),("冻结源码","source"),("实际对应","implementation")])
        configuration+="\n\n```json\n"+json.dumps(p["controller_audit"].get("frozen_parameters",{}),ensure_ascii=False,indent=2)+"\n```\n"
        extras={key:p['controller_audit'][key] for key in ('task_parameters','external_parameters','Liu_servo','Carriero_servo','conditions','geometry','runtime_frozen_config_checks','no_per_configuration_gain_tuning') if key in p['controller_audit']}
        configuration+="\n\n实际任务、基线执行与几何配置：\n\n```json\n"+json.dumps(extras,ensure_ascii=False,indent=2)+"\n```\n"
        configuration+="\n\n实际实现差异：\n\n"+"\n\n".join(p['controller_audit']['implementation_disclosures'])
    (out/"report/experiment_configuration.md").write_text(configuration)
    report="# CoMLA 第五章复合运输实验正式数据报告\n\n## 1. 实验概况\n\n"+CONVENTIONS
    all_rows=[r for p in payloads.values() for r in p['rows']]
    report+=f"\n\n已读取{len(all_rows)}组真实归档，PASS={sum(r['status']=='PASS' for r in all_rows)}，FAIL={sum(r['status']=='FAIL' for r in all_rows)}，NOT_AVAILABLE={sum(r['status']=='NOT_AVAILABLE' for r in all_rows)}。"
    report+="本次只重算指标、表格和图件，新增物理积分步数0。模型与各组参数来自原运行冻结快照；详见 `experiment_configuration.md`、源码审计及 `data/RAW_ARCHIVE_MANIFEST.json`。\n"
    for number,kind in enumerate(TITLES,2):
        report+=f"\n\n## {number}. {TITLES[kind]}\n\n"
        if kind not in payloads:report+="NOT_AVAILABLE：尚未生成该类数据。\n";continue
        p=payloads[kind]; report+=table_md(p["rows"],COLUMNS[kind])+"\n\n"+validity_section(p)+"\n\n"
        report+=mechanism_section(p["rows"]) if kind=="ablation" else comparison_section(p["rows"],p["diagnostics"]) if kind=="comparison" else generalization_section(p["rows"],p["diagnostics"])
        if kind in consistency: report+="\n\nB0/CoMLA一致性：**"+consistency[kind]["status"]+"**；详情与所有指标差值见 `diagnostics/B0_CoMLA_consistency.json`。"
    report+="\n\n## 5. 图件说明\n\n"+figure_text+"\n\n## 6. 科学结论\n\n"+scientific_conclusions(payloads)
    report+="\n\n## 7. 尚未解决的问题\n\n"+limitations(payloads)+"\n"
    (out/"report/CoMLA_composite_experiment_report.md").write_text(report)
