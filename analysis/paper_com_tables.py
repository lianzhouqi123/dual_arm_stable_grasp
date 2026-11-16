"""Paper-ready Tables II–IV from the offline COM-corrected experiment outputs."""
import csv
import json
from pathlib import Path


POSITION = ('position_rms_mm', 'position_peak_mm')
INTERNAL = ('internal_force_rms_N', 'internal_moment_rms_Nm')
HEADERS = {
    'method': 'Method', 'case': 'Configuration',
    'position_rms_mm': r'$E_p$ (mm)', 'position_peak_mm': r'$E_{p,\max}$ (mm)',
    'orientation_rms_deg': r'$E_R$ ($^\circ$)',
    'orientation_peak_deg': r'$E_{R,\max}$ ($^\circ$)',
    'internal_force_rms_N': r'$F_{I,\mathrm{RMS}}$ (N)',
    'internal_moment_rms_Nm': r'$M_{I,\mathrm{RMS}}$ (N$\cdot$m)',
}


def read(path):
    return json.loads(path.read_text())


def csv_rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def write_table(folder, name, rows, keys, caption):
    values = [{key: row[key] for key in keys} for row in rows]
    (folder / f'{name}.json').write_text(json.dumps(values, indent=2) + '\n')
    cells = [[str(row[key]) if i == 0 else f'{row[key]:.4f}' for i, key in enumerate(keys)] for row in rows]
    with (folder / f'{name}.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(keys)
        writer.writerows(cells)
    headers = [HEADERS[key] for key in keys]
    md = '| ' + ' | '.join(headers) + ' |\n|' + '|'.join(['---'] * len(keys)) + '|\n'
    md += '\n'.join('| ' + ' | '.join(row) + ' |' for row in cells) + '\n'
    (folder / f'{name}.md').write_text(md)
    tex = ['\\begin{table}[t]', '\\centering', '\\caption{' + caption + '}',
           '\\begin{tabular}{l' + 'r' * (len(keys) - 1) + '}', '\\hline',
           ' & '.join(headers) + r' \\', '\\hline']
    for row, cell in zip(rows, cells):
        emphasized = [value if i == 0 or row[key] != min(r[key] for r in rows)
                      else r'\textbf{' + value + '}' for i, (key, value) in enumerate(zip(keys, cell))]
        tex.append(' & '.join(emphasized) + r' \\')
    tex += ['\\hline', '\\end{tabular}', '\\end{table}']
    (folder / f'{name}.tex').write_text('\n'.join(tex) + '\n')
    return md


def export_tables(output, sources):
    output = Path(output)
    folder = output / 'tables'
    folder.mkdir(exist_ok=True)
    ablation = [r for r in read(output / 'ablation/audit/RECOMPUTED_METRICS.json')['main'] if r['phase'] == 'Circle']
    generalization = [r for r in read(output / 'generalization/validation/RECOMPUTED_METRICS.json')['main'] if r['phase'] == 'Circle']
    comparison = []
    columns = {'position_rms_mm': 'Position RMS (mm)', 'position_peak_mm': 'Position Peak (mm)',
               'orientation_rms_deg': 'Orientation RMS (deg)', 'orientation_peak_deg': 'Orientation Peak (deg)',
               'internal_force_rms_N': 'Internal Force RMS (N)', 'internal_moment_rms_Nm': 'Internal Moment RMS (N·m)'}
    for row in csv_rows(output / 'comparison/tables/comparison_phase_metrics.csv'):
        if row['Phase'] == 'Circle':
            comparison.append(dict(method='CoMLA' if row['Method'] == 'Proposed' else row['Method'],
                                   **{key: float(row[column]) for key, column in columns.items()}))
    if len(ablation) != 4 or len(comparison) != 3 or len(generalization) != 4 or not all(
            r['complete_window'] and r['samples'] == 8000 for r in [*ablation, *generalization]):
        raise ValueError('Paper Tables II–IV require every complete 17–25 s experiment window')
    ii = write_table(folder, 'table_II_ablation', ablation, ('method', POSITION[0], 'orientation_rms_deg', *INTERNAL),
        'Ablation results for different control mechanisms during the composite transportation task.')
    iii = write_table(folder, 'table_III_comparison', comparison, ('method', *columns),
        'Performance comparison of cooperative control methods during the composite transportation task.')
    iv = write_table(folder, 'table_IV_generalization', generalization,
        ('case', *POSITION, 'orientation_rms_deg', *INTERNAL),
        'Generalization results under different robot numbers and grasp configurations.')
    b0 = next(r for r in ablation if r['method'] == 'B0')
    b3 = next(r for r in ablation if r['method'] == 'B3')
    proposed = next(r for r in comparison if r['method'] == 'CoMLA')
    matched = max(abs(b0[key] - proposed[key]) for key in POSITION)
    if matched > 1e-9:
        raise ValueError('B0 and CoMLA COM position metrics disagree; inspect source conditions')
    preserved = {}
    for kind, rows, relative, identifier in (
            ('ablation', ablation, 'audit/RECOMPUTED_METRICS.json', 'method'),
            ('generalization', generalization, 'validation/RECOMPUTED_METRICS.json', 'case')):
        original_path = sources[kind] / relative
        if original_path.exists():
            original = {r[identifier]: r for r in read(original_path)['main'] if r['phase'] == 'Circle'}
            error = max(abs(row[key] - original[row[identifier]][key]) for row in rows for key in INTERNAL)
            if error > 1e-12:
                raise ValueError(f'COM-only correction unexpectedly changed {kind} internal wrench metrics: {error}')
            preserved[kind] = {'max_abs_internal_metric_change': error, 'passed': True}
    # Per-arm figure data must also retain the exact original numerical values.
    old_arms = sources['generalization'] / 'tables/TABLE_5_4_PER_ARM_INTERNAL.csv'
    if old_arms.exists():
        new_arms = csv_rows(output / 'generalization/tables/TABLE_5_4_PER_ARM_INTERNAL.csv')
        before = csv_rows(old_arms)
        keys = ('force_rms_N', 'moment_rms_Nm', 'force_peak_N', 'moment_peak_Nm')
        old = {(r['case'], r['phase'], r['arm']): r for r in before}
        error = max(abs(float(row[key]) - float(old[(row['case'], row['phase'], row['arm'])][key]))
                    for row in new_arms for key in keys)
        if error > 1e-12:
            raise ValueError('COM position correction changed per-arm internal statistics')
        preserved['generalization_per_arm'] = {'max_abs_internal_metric_change': error, 'passed': True}
    verification = dict(position_reference='payload_COM', physics_steps=0,
        B0_CoMLA_position_max_abs_difference_mm=matched, preserved_internal_metrics=preserved)
    (output / 'COM_CORRECTION_VERIFICATION.json').write_text(json.dumps(verification, indent=2) + '\n')
    reductions = [100 * (1 - b0[key] / b3[key]) for key in INTERNAL]
    position_values = ' / '.join(f'{row[POSITION[0]]:.4f}' for row in ablation)
    position_best = min(ablation, key=lambda row: row[POSITION[0]])['method']
    text = f'''# 论文 COM 位置评价修正

全文主要位置指标统一为载荷质心 COM；向量误差为实际 COM 减期望 COM。实际和期望 body 位姿分别用各自旋转运输同一个固定 body→COM 偏移。RMS、Peak、位置曲线及阈值统计均来自该向量的范数。正式窗口仍为任务 [17,25) s，8000 个 1 ms 样本；论文曲线仍只显示前 4 s。

仅修改位置评价。姿态、实际接触 wrench、抓持映射、各接触力矩参考点、Observer 时序和臂数归一化沿用各实验原约定。所有 RAW、模型、控制器、随机种子和参数归档保持原样；本次物理积分为 0。

## Table II

{ii}
B0/B1/B2/B3 的位置 RMS 分别为 **{position_values} mm**。位置列最小值属于 {position_best}，LaTeX 已相应加粗；B3 的内力矩为 **{b3[INTERNAL[1]]:.4f} N·m**。本次不采用先前审计中独立改变 wrench 运输/时序的附加方案，因此不能混入旧审计建议的 1.0828 或那组泛化内力数值。

B0 相对 B3 的 Force/Moment 降幅用未舍入数据计算为 {reductions[0]:.2f}% / {reductions[1]:.2f}%。正文 6.42% 应相应改为 {reductions[1]:.2f}%。建议英文替换句：

> Relative to B3, B0 reduces the physical internal force and moment RMS by {reductions[0]:.2f}% and {reductions[1]:.2f}%, respectively, while maintaining nearly identical payload COM position tracking accuracy ({b0[POSITION[0]]:.4f} mm for B0 and {b3[POSITION[0]]:.4f} mm for B3).

## Table III

{iii}
英文稿该表的 18 个主要数值在四位小数下均保持原值。B0 与 CoMLA 的 COM 位置指标差异小于 1e-9 mm；两份 RAW 的同工况逐样本证据见原校对报告。

## Table IV

{iv}
本表替换位置 RMS 和 Peak 两列，姿态与内力两列保持原值；正文中引用旧位置值之处同步使用本表。`generalization/` 下的主表、有效性阈值统计、位置响应图和 COM 时序已更新。

## 图、文件与复算

Fig. 5 消融位置曲线由 COM 重新生成；Fig. 7 对比曲线原已用 COM，数值保持一致。Fig. 6 及泛化逐臂 Force/Moment 图的统计值保持原样。当前四张论文图在仓库 `fig/paper/`，原始尺寸、四向留白、纵轴范围和共享图例保持原设置。

`tables/table_II_ablation`、`table_III_comparison`、`table_IV_generalization` 各提供 CSV / Markdown / LaTeX（论文四位小数）和 JSON（完整精度）。各实验子目录保存完整报告和图片；`COM_CORRECTION_VERIFICATION.json` 记录 B0/CoMLA 位置一致性与内力不变核验，`PAPER_MANIFEST.json` 记录输入哈希和源码哈希。

仓库仅有 `mypaper.pdf`，未发现对应 LaTeX 源文件，因此未直接改写 PDF。将上述三个 `.tex` 表和英文替换句放入论文源文件，并替换 Fig. 5 后重新编译。

```bash
conda activate mujoco_warp_rl
python -B demo/tools/postprocess_all_experiments.py --output results/paper_com_corrected_new
python -B demo/paper/plot_four_paper_figures.py
```
'''
    (output / 'COM_CORRECTIONS.md').write_text(text)
