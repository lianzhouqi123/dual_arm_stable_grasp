"""Regenerate manuscript figures/tables/reports from the three existing RAW datasets.

Only numerical evaluators are imported. No experiment runner, native checkpoint,
controller, model, or simulator is loaded. Input directories are never outputs.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sys

from .offline import no_physics
from .payload_com_metrics import POSITION_DEFINITION

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = {
    'ablation': ROOT / 'results/ablation_b0_b3_rounded_25s_20261109',
    'comparison': ROOT / 'results/comparison_rounded_25s_c0_20261109',
    'generalization': ROOT / 'results/generalization_rounded_25s_20261109',
}
TITLES = {'ablation': '消融实验', 'comparison': '三方法对比实验',
          'generalization': '泛化实验'}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False) + '\n')


def input_hashes(source):
    folders = ('raw', 'config', 'configs', 'disturbance', 'disturbances', 'audit', 'logs')
    files = {p for folder in folders for p in (source / folder).rglob('*')
             if p.is_file() and p.suffix in ('.npz', '.json')}
    files.update(p for p in source.glob('*.json') if p.is_file())
    # Reused scene panels are already rendered artifacts, never restored models.
    files.update(p for p in (source / 'figures').glob('*')
                 if p.is_file() and ('MUJOCO' in p.name or 'GRASP_CONFIGURATIONS' in p.name
                                     or p.name == 'RENDER_MANIFEST.json'))
    return {str(p.relative_to(source)): sha(p) for p in sorted(files)}


def reserve_output(out, inputs):
    out = Path(out).resolve()
    protected = [ROOT / p for p in ('demo', 'analysis', 'developsuit', 'configs',
                                    'tests', 'archive', '.git')]
    protected.extend(Path(p).resolve() for p in inputs)
    for p in protected:
        if out == p or out.is_relative_to(p) or p.is_relative_to(out):
            raise ValueError(f'Output overlaps input/source: {out} / {p}')
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f'Use a new empty output directory: {out}')
    out.mkdir(parents=True, exist_ok=True)
    return out


def require_raw(kind, source):
    if kind == 'ablation':
        files = [f'raw/{g}/closed_loop.npz' for g in ('B0', 'B1', 'B2', 'B3')]
    elif kind == 'comparison':
        files = [f'raw/{m}_raw.npz' for m in ('Proposed', 'Liu', 'Carriero')]
    else:
        from developsuit.ch5_4_generalization.configuration import CASES, raw_path
        files = [str(raw_path(source, case).relative_to(source)) for case in CASES]
    missing = [name for name in files if not (source / name).is_file()]
    if missing:
        raise FileNotFoundError(f'{kind} RAW missing in {source}: {missing}')


def ablation(source, out, mode):
    import numpy as np
    from demo._ablation_paper_v3.common import GROUPS, WINDOWS, configure_windows
    configuration = json.loads((source / 'EXPERIMENT_CONFIGURATION.json').read_text())
    configure_windows(configuration.get('scenario', 'legacy_36s'))
    from demo._ablation_paper_v3.evaluate import (
        load, internal_reconstruction, phase_metrics, relative, interactions,
        csvwrite, FIELDS, HEADERS, formatted, position_tracking)

    for folder in ('audit', 'figures_data'):
        (out / folder).mkdir(exist_ok=True)
    rows = {k: [] for k in ('main', 'per_arm', 'execution', 'safety')}
    diagnostics, curves = {}, {p: {} for p in WINDOWS}
    for group in GROUPS:
        z = load(source / 'raw' / group / 'closed_loop.npz')
        internal, diagnostics[group] = internal_reconstruction(z)
        values = phase_metrics(z, group, internal)
        for key in rows:
            rows[key].extend(values[key])
        tracking = position_tracking(z)
        position = tracking['error_norm_mm']
        write(out / 'audit' / f'{group}_COM_TRACKING.json', {
            'offset_body_m': tracking['offset_body_m'].tolist(),
            'reconstruction_max_m': tracking['reconstruction_max_m']})
        for phase, (lo, hi) in WINDOWS.items():
            mask = (z['global_index'] >= lo) & (z['global_index'] < hi)
            curves[phase].update({group + '_time': z['time'][mask],
                group + '_global_index': z['global_index'][mask],
                group + '_position_error_mm': position[mask],
                group + '_position_error_COM_world_m': tracking['error_world_m'][mask],
                group + '_actual_COM_world_m': tracking['actual_com_world'][mask],
                group + '_desired_COM_world_m': tracking['desired_com_world'][mask]})
        del z, internal
    rows['main'].sort(key=lambda r: (list(WINDOWS).index(r['phase']), list(GROUPS).index(r['method'])))
    csvwrite(out / 'ablation_phase_metrics.csv', [
        {k: r.get(k) if k in ('phase', 'method') or r['complete_window'] else None for k in FIELDS}
        for r in rows['main']], FIELDS)
    table = '| ' + ' | '.join(HEADERS) + ' |\n|' + '|'.join(['---'] * len(FIELDS)) + '|\n'
    table += '\n'.join('| ' + ' | '.join(formatted(r)) + ' |' for r in rows['main']) + '\n'
    (out / 'ablation_phase_metrics.md').write_text(table)
    from demo._ablation_paper_v3.common import write as numeric_write
    numeric_write(out / 'audit/RECOMPUTED_METRICS.json', rows)
    numeric_write(out / 'audit/PHYSICAL_INTERNAL_AUDIT.json', diagnostics)
    for key in ('per_arm', 'execution', 'safety'):
        csvwrite(out / f'ablation_{key}.csv', rows[key])
    changes, factorial = relative(rows['main']), interactions(rows['main'])
    csvwrite(out / 'ablation_relative_changes.csv', changes)
    csvwrite(out / 'ablation_factorial_interactions.csv', factorial)
    for phase, arrays in curves.items():
        np.savez_compressed(out / 'figures_data' / f'{phase.lower()}_position_timeseries.npz', **arrays)
    if mode != 'report':
        from demo._ablation_paper_v3.plots import plot
        plot(out)
    if mode != 'plot':
        lines = ['# 消融实验：已有RAW独立复算', '', f'输入：`{source}`。本次物理步数为0。', '', table,
            '位置 RMS、Peak、误差曲线与 3 mm 阈值统一使用载荷 COM；向量误差为实际 COM 减期望 COM。两侧位姿分别旋转同一个固定 body→COM 偏移。',
            'B0=F+R；B1=Primary-only；B2=仅F；B3=仅R。Force/Moment分别按臂数归一化；力矩率保留窗口前一实际样本。',
            '本次位置参考点修正保留原接触 wrench、抓持映射和测量时序，未重新定义各接触力矩。',
            '配置、种子和原运行资格以输入目录冻结记录为准；本报告不重新认证运行时源码或物理安全。', '',
            '## 相对变化（负值为降低）', '']
        lines.extend(f"- {r['phase']} / {r['method']} 相对 {r['reference']}，{r['metric']}：{r['change_percent']:+.4f}%"
                     for r in changes if r['change_percent'] is not None)
        lines.extend(['', '单种子、单次仿真；指标改善与稳定性证明分开评价。未改动历史数据或控制器。'])
        (out / 'REPORT_zh.md').write_text('\n'.join(lines) + '\n')


def comparison(source, out, mode):
    from .ch5_3_independent_metrics import postprocess
    postprocess(out, source=source)
    if mode != 'report':
        from .ch5_3_paper_figures import plot
        plot(out, source=source)
    if mode == 'plot':
        (out / 'REPORT_zh.md').unlink(missing_ok=True)


def generalization(source, out, mode):
    from developsuit.ch5_4_generalization.report import postprocess
    postprocess(out, source=source, draw=mode != 'report', reports=mode != 'plot')
    if mode != 'report':
        reused = []
        for p in sorted((source / 'figures').glob('*')):
            if p.is_file() and ('MUJOCO' in p.name or 'GRASP_CONFIGURATIONS' in p.name
                               or p.name == 'RENDER_MANIFEST.json'):
                shutil.copy2(p, out / 'figures' / p.name)
                reused.append({'source': str(p), 'output': 'figures/' + p.name, 'sha256': sha(p)})
        write(out / 'figures/REUSED_SCENES.json', {'scene_rendering': False, 'files': reused})


def generate(kind, source, out, mode='all'):
    source, out = Path(source).resolve(), Path(out).resolve()
    with no_physics():
        require_raw(kind, source)
        before = input_hashes(source)
        {'ablation': ablation, 'comparison': comparison,
         'generalization': generalization}[kind](source, out, mode)
        write(out / 'POSITION_EVALUATION.json', POSITION_DEFINITION)
        after = input_hashes(source)
        record = {'kind': kind, 'source': str(source), 'output': str(out), 'mode': mode,
                  'physics_steps': 0, 'input_files': before, 'input_unchanged': before == after,
                  'simulator_imported': 'mujoco' in sys.modules,
                  'position_reference': 'payload_COM',
                  'position_error_vector': 'actual_COM_world - desired_COM_world',
                  'wrench_convention_changed': False,
                  'offline_analysis': True}
        write(out / 'INPUT_PROVENANCE.json', record)
        if before != after:
            raise RuntimeError(f'Analysis changed its input: {source}')
        if mode != 'plot':
            report = out / 'REPORT_zh.md'
            if report.exists():
                report.write_text(f'> 本次为已有数据离线复算；输入 `{source}`，本次未运行物理仿真。'
                                  '下文运行状态描述均引用原数据；不重新认证当前工作区源码。\n\n' + report.read_text())
    return record


def main(kind=None, mode='all'):
    parser = argparse.ArgumentParser(description=__doc__)
    if kind is None:
        for name, default in DEFAULTS.items():
            parser.add_argument('--' + name + '-data', type=Path, default=default)
    else:
        parser.add_argument('--data', type=Path, default=DEFAULTS[kind], help='Existing experiment result directory')
    parser.add_argument('--output', type=Path, help='New empty output directory; never the input')
    args = parser.parse_args()
    sources = {k: getattr(args, k + '_data').resolve() for k in DEFAULTS} if kind is None else {kind: args.data.resolve()}
    # Validate every dataset before creating an output tree.
    with no_physics():
        for name, source in sources.items():
            require_raw(name, source)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out = reserve_output(args.output or ROOT / 'results' / ('paper_figures' if kind is None else f'{kind}_{mode}') / stamp,
                         [*sources.values(), *DEFAULTS.values()])
    records = {}
    for name, source in sources.items():
        destination = out / name if kind is None else out
        destination.mkdir(exist_ok=True)
        print(f'{TITLES[name]}: {source} -> {destination}', flush=True)
        records[name] = generate(name, source, destination, mode)
    if kind is None:
        from .paper_com_tables import export_tables
        export_tables(out, sources)
    # Record modules actually used by this analysis; do not make offline
    # reporting depend on unrelated experiment runners or render backends.
    code = {Path(module.__file__).resolve() for module in tuple(sys.modules.values())
            if getattr(module, '__file__', None)
            and str(module.__file__).endswith('.py')
            and Path(module.__file__).resolve().is_relative_to(ROOT)}
    write(out / 'PAPER_MANIFEST.json', {'physics_steps': 0, 'datasets': records,
          'python': sys.executable, 'analysis_source_sha256': {
              str(p.relative_to(ROOT)): sha(p) for p in sorted(code)}})
    links = '\n'.join(f"- {TITLES[name]}：[{name}]({name}/)" if kind is None else f'- {TITLES[name]}：当前目录'
                      for name in sources)
    (out / 'README.md').write_text('# 论文图表与报告\n\n已有RAW独立复算；本次物理步数0。输入SHA256前后保持一致。\n\n'
                                   + links + '\n\n位置 RMS、Peak、误差时序和阈值统计统一使用载荷 COM，向量误差为实际减期望；姿态和各实验原有接触 wrench/抓持映射/测量时序保持不变。归档中的旧 body-origin 位置表不可与本次 COM 表混用。\n'
                                   '泛化与其余两实验的扰动有限序列标定存在差异，不能拼作同工况跨实验排名。\n'
                                   '场景图直接复用原实验图片，不加载模型或checkpoint。\n')
    if kind is None:
        with (out / 'README.md').open('a') as stream:
            stream.write('\n论文四位小数表格（CSV/MD/LaTeX）见 `tables/`，逐项修改及英文替换句见 [COM_CORRECTIONS.md](COM_CORRECTIONS.md)。\n')
    print('OUTPUT', out, flush=True)


if __name__ == '__main__':
    main()
