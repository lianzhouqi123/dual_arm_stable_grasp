"""Regenerate the paper figures, including per-arm internal force and moment."""
from __future__ import annotations

# 输入数据目录（每项指定到一个完整 results/... 实验包）
ABLATION_DATA_DIR = 'results/ablation_b0_b3_rounded_25s_20261109'  # 消融实验数据目录
COMPARISON_DATA_DIR = 'results/comparison_rounded_25s_c0_20261109'  # 三方法对比实验数据目录
GENERALIZATION_DATA_DIR = 'results/generalization_rounded_25s_20261109'  # 泛化实验数据目录

# 统一输出目录（四张图和本次绘图清单均写入这里）
OUTPUT_DIR = 'fig/paper'  # 论文图统一输出目录

# margins_mm 按左、右、下、上排列，固定物理留白；legend_offset_mm 为图例锚点相对坐标轴顶部的距离。
# 消融位置图参数（对应 fig_ablation_position_tracking）
ABLATION_POSITION_CONFIG = {  # 消融位置图的尺寸、字体、曲线、坐标轴和图例
    'width_mm': 70, 'height_mm': 30, 'dpi': 1200, 'margins_mm': (7.5, 1.4, 6.8, 2.4),  # 尺寸/DPI/固定边距
    'colors': {'B0': '#2166AC', 'B1': '#999999', 'B2': '#E69F00', 'B3': '#009E73'},  # 四种消融方法颜色
    'font_family': 'Times New Roman', 'font_size': 7, 'axis_label_size': 7.5, 'tick_label_size': 7, 'axis_line_width': .65,  # 字体/字号/轴线
    'grid_alpha': .2, 'grid_line_width': .4, 'line_width': .8, 'dashed_groups': ('B2', 'B3'),  # 网格和曲线
    'x_limits': (0, 4), 'x_ticks': (0, 1, 2, 3, 4), 'y_limits': (0, 6), 'y_ticks': (0, 2, 4, 6),  # 坐标范围/显式刻度
    'axis_label': r'$\vert\!\vert p_{\mathrm{o}}-p_{\mathrm{o,d}}\vert\!\vert\;(\mathrm{mm})$', 'time_label': r'$t\;(\mathrm{s})$',  # 轴标签
    'legend_columns': 4, 'legend_offset_mm': -.616, 'legend_font_size': 6.4, 'legend_handle_length': 1.2, 'legend_handle_text_pad': .35, 'legend_column_spacing': .7,  # 图例
}

# 消融内力图参数（对应 fig_ablation_internal）
ABLATION_INTERNAL_CONFIG = {  # 消融内力图的尺寸、字体、柱形、坐标轴和网格
    'width_mm': 70, 'height_mm': 30, 'dpi': 1200, 'margins_mm': (8.4, 2.1, 4.18, 1.52), 'wspace': .40,  # 尺寸/DPI/固定边距/列间距
    'colors': {'B0': '#2166AC', 'B1': '#999999', 'B2': '#E69F00', 'B3': '#009E73'},  # 四种消融方法颜色
    'font_family': 'Times New Roman', 'font_size': 7, 'axis_label_size': 7.5, 'tick_label_size': 7, 'axis_line_width': .65,  # 字体/字号/轴线
    'grid_alpha': .2, 'grid_line_width': .4, 'bar_width': .62, 'bar_edge_color': 'white', 'bar_edge_width': .35,  # 网格和柱形
    'y_limits': {'Force': (2.5, 4.0), 'Moment': (.8, 1.2)}, 'y_ticks': {'Force': (2.5, 3.0, 3.5, 4.0), 'Moment': (.8, .9, 1.0, 1.1, 1.2)},  # 分面坐标
    'axis_labels': {'Force': r'$F_{\mathrm{I,RMS}}$ (N)', 'Moment': r'$M_{\mathrm{I,RMS}}$ (N·m)'},  # 两个纵轴标签
}

# 对比响应图参数（对应 fig_5_3_disturbance_response）
COMPARISON_RESPONSE_CONFIG = {  # 对比响应图的尺寸、字体、方法、曲线、坐标轴和图例
    'width_mm': 70, 'height_mm': 70, 'dpi': 1200, 'samples': 4000, 'margins_mm': (7.0, 1.75, 5.6, 4.8),  # 尺寸/DPI/样本窗/固定边距
    'subplot_gap_mm': 69.6 * .045 / (4 + 3 * .045),  # 保留原 80 mm 图的子图行间距
    'methods': ('Proposed', 'Liu', 'Carriero'), 'colors': {'Proposed': '#153e75', 'Liu': '#db781b', 'Carriero': '#287b50'}, 'labels': {'Proposed': 'CoMLA', 'Liu': 'Liu', 'Carriero': 'Carriero'},  # 方法/颜色/图例文字
    'font_family': 'Times New Roman', 'font_size': 6.2, 'axis_label_size': 5.5, 'tick_label_size': 6.0, 'legend_font_size': 6.2, 'axis_line_width': .55,  # 字体/字号/轴线
    'line_width': .7, 'line_alpha': .95, 'grid_alpha': .18, 'grid_line_width': .35, 'tick_length': 2, 'tick_width': .5, 'tick_pad': 1,  # 曲线/网格/刻度
    'metrics': (('position_mm', r'$\vert\!\vert p_{\mathrm{o}}-p_{\mathrm{o,d}}\vert\!\vert\;(\mathrm{mm})$'), ('orientation_deg', r'$\vert\!\vert \mathrm{Log}(R_{\mathrm{o,d}}R_{\mathrm{o}}^\mathrm{T})\vert\!\vert\;$' + '(°)'), ('force', r'$F_{\mathrm{I,RMS}}\;(\mathrm{N})$'), ('moment', r'$M_{\mathrm{I,RMS}}\;(\mathrm{N·m})$')),  # 四个响应纵轴
    'x_limits': (0, 4), 'x_ticks': (0, 1, 2, 3, 4), 'x_label': r'$t\;(\mathrm{s})$',  # 横轴
    'legend_columns': 3, 'legend_offset_mm': 69.6 * .01 / (4 + 3 * .045), 'legend_handle_length': 1.2, 'legend_column_spacing': .8,  # 图例
}

# 泛化逐臂内力/内力矩合并图参数（对应 FIG_5_4_PER_ARM_INTERNAL）
GENERALIZATION_INTERNAL_CONFIG = {  # 上下两子图共享横轴标签和顶部图例
    'width_mm': 70, 'height_mm': 50, 'dpi': 1200, 'margins_mm': (9.8, 1.05, 5.88, 6.37),  # 尺寸/DPI/固定边距
    'subplot_gap_mm': 3.0,  # 上下子图的固定毫米间距
    'font_family': 'Times New Roman', 'font_size': 7, 'axis_label_size': 6.5, 'tick_label_size': 6.4, 'legend_font_size': 6.2, 'axis_line_width': .65,  # 字体/字号/轴线
    'grid_alpha': .2, 'grid_line_width': .4, 'arm_colors': ('#1764a2', '#da771b', '#339769', '#9b54a2'),  # 网格/逐臂颜色
    'case_order': ('G1', 'G2', 'G3', 'G4'), 'expected_arms': {'G1': 2, 'G2': 3, 'G3': 3, 'G4': 4},  # 构型和臂数
    'bar_width': .15, 'bar_spacing': .025, 'bar_edge_color': 'white', 'bar_edge_width': .35,  # 柱形
    'y_limits_Nm': (0, 3), 'y_ticks_Nm': (0, 1, 2, 3), 'x_margin': .55, 'y_label': r'$M_{\mathrm{I,RMS}}$ (N·m)', 'x_label': 'Grasp configuration',  # 坐标轴
    'y_limits_N': (0, 6), 'y_ticks_N': (0, 2, 4, 6), 'force_y_label': r'$F_{\mathrm{I,RMS}}$ (N)',  # 上图内力纵轴
    'legend_columns': 4, 'legend_offset_mm': 5.145, 'legend_handle_length': 1.0, 'legend_handle_height': .65, 'legend_handle_text_pad': .3, 'legend_column_spacing': .75,  # 图例
    'tick_length': 2.5, 'tick_width': .6, 'tick_pad': 1.2, 'tick_direction': 'in',  # 刻度
}

# 输出文件名（PDF 和 PNG 各一份）
FIGURE_FILES = {  # 四张正式图的源文件名和目标文件名
    'ablation_position': 'fig_ablation_position_tracking',
    'ablation_internal': 'fig_ablation_internal',
    'comparison_response': 'fig_5_3_disturbance_response',
    'generalization_internal': 'FIG_5_4_PER_ARM_INTERNAL',
}

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile


for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_name, '1')
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _sha256(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _resolve(relative: str) -> Path:
    return (ROOT / relative).resolve()


def _layout(config: dict, *, rows: int = 1) -> tuple[tuple, float]:
    """Convert fixed millimetre margins/gaps to Matplotlib's relative units."""
    left, right, bottom, top = config['margins_mm']
    width, height = config['width_mm'], config['height_mm']
    gap = config.get('subplot_gap_mm', 0.)
    axis_height = (height - bottom - top - (rows - 1) * gap) / rows
    if width <= left + right or axis_height <= 0:
        raise ValueError('Figure dimensions must leave a positive plotting area')
    margins = (left / width, 1 - right / width, bottom / height, 1 - top / height)
    if rows > 1:
        margins += (gap / axis_height,)
    elif 'wspace' in config:
        margins += (config['wspace'],)
    legend_y = 1 + config.get('legend_offset_mm', 0.) / axis_height
    return margins, legend_y


def _copy_figure(staging: Path, output: Path, name: str, subdirectory: str = '') -> dict:
    source_folder = staging / subdirectory
    copied = {}
    for extension in ('pdf', 'png'):
        source = source_folder / f'{name}.{extension}'
        if not source.is_file():
            raise FileNotFoundError(source)
        destination = output / source.name
        shutil.copy2(source, destination)
        copied[extension] = {
            'path': str(destination.relative_to(ROOT)),
            'bytes': destination.stat().st_size,
            'sha256': _sha256(destination),
        }
    return copied


def _configure_ablation() -> None:
    from demo._ablation_paper_v3 import plots

    plots.INTERNAL_WIDTH_MM = ABLATION_INTERNAL_CONFIG['width_mm']
    plots.POSITION_WIDTH_MM = ABLATION_POSITION_CONFIG['width_mm']
    plots.FIGURE_WIDTH_MM = ABLATION_POSITION_CONFIG['width_mm']
    plots.FIGURE_DPI = ABLATION_POSITION_CONFIG['dpi']
    plots.INTERNAL_HEIGHT_MM = ABLATION_INTERNAL_CONFIG['height_mm']
    plots.POSITION_HEIGHT_MM = ABLATION_POSITION_CONFIG['height_mm']
    plots.INTERNAL_MARGINS, _ = _layout(ABLATION_INTERNAL_CONFIG)
    plots.POSITION_MARGINS, plots.POSITION_LEGEND_Y = _layout(ABLATION_POSITION_CONFIG)
    plots.PLOT_COLORS = ABLATION_POSITION_CONFIG['colors'].copy()
    plots.PLOT_FONT_FAMILY = ABLATION_POSITION_CONFIG['font_family']
    plots.PLOT_FONT_SIZE = ABLATION_POSITION_CONFIG['font_size']
    plots.PLOT_AXIS_LABEL_SIZE = ABLATION_POSITION_CONFIG['axis_label_size']
    plots.PLOT_TICK_LABEL_SIZE = ABLATION_POSITION_CONFIG['tick_label_size']
    plots.PLOT_AXIS_LINE_WIDTH = ABLATION_POSITION_CONFIG['axis_line_width']
    plots.POSITION_LINE_WIDTH = ABLATION_POSITION_CONFIG['line_width']
    plots.POSITION_DASHED_GROUPS = ABLATION_POSITION_CONFIG['dashed_groups']
    plots.POSITION_X_LIMITS = ABLATION_POSITION_CONFIG['x_limits']
    plots.POSITION_X_TICKS = ABLATION_POSITION_CONFIG['x_ticks']
    plots.POSITION_Y_LIMITS = ABLATION_POSITION_CONFIG['y_limits']
    plots.POSITION_Y_TICKS = ABLATION_POSITION_CONFIG['y_ticks']
    plots.POSITION_AXIS_LABEL = ABLATION_POSITION_CONFIG['axis_label']
    plots.POSITION_TIME_LABEL = ABLATION_POSITION_CONFIG['time_label']
    plots.POSITION_GRID_ALPHA = ABLATION_POSITION_CONFIG['grid_alpha']
    plots.POSITION_GRID_LINE_WIDTH = ABLATION_POSITION_CONFIG['grid_line_width']
    plots.POSITION_LEGEND_COLUMNS = ABLATION_POSITION_CONFIG['legend_columns']
    plots.POSITION_LEGEND_FONT_SIZE = ABLATION_POSITION_CONFIG['legend_font_size']
    plots.POSITION_LEGEND_HANDLE_LENGTH = ABLATION_POSITION_CONFIG['legend_handle_length']
    plots.POSITION_LEGEND_HANDLE_TEXT_PAD = ABLATION_POSITION_CONFIG['legend_handle_text_pad']
    plots.POSITION_LEGEND_COLUMN_SPACING = ABLATION_POSITION_CONFIG['legend_column_spacing']
    plots.INTERNAL_Y_LIMITS = ABLATION_INTERNAL_CONFIG['y_limits']
    plots.INTERNAL_Y_TICKS = ABLATION_INTERNAL_CONFIG['y_ticks']
    plots.INTERNAL_AXIS_LABELS = ABLATION_INTERNAL_CONFIG['axis_labels']
    plots.INTERNAL_BAR_WIDTH = ABLATION_INTERNAL_CONFIG['bar_width']
    plots.INTERNAL_BAR_EDGE_COLOR = ABLATION_INTERNAL_CONFIG['bar_edge_color']
    plots.INTERNAL_BAR_EDGE_WIDTH = ABLATION_INTERNAL_CONFIG['bar_edge_width']
    plots.INTERNAL_GRID_ALPHA = ABLATION_INTERNAL_CONFIG['grid_alpha']
    plots.INTERNAL_GRID_LINE_WIDTH = ABLATION_INTERNAL_CONFIG['grid_line_width']


def _configure_comparison() -> None:
    from analysis import ch5_3_paper_figures as plots

    plots.FIGURE_WIDTH_MM = COMPARISON_RESPONSE_CONFIG['width_mm']
    plots.RESPONSE_HEIGHT_MM = COMPARISON_RESPONSE_CONFIG['height_mm']
    plots.RESPONSE_DPI = COMPARISON_RESPONSE_CONFIG['dpi']
    plots.RESPONSE_SAMPLES = COMPARISON_RESPONSE_CONFIG['samples']
    plots.RESPONSE_MARGINS, plots.RESPONSE_LEGEND_Y = _layout(COMPARISON_RESPONSE_CONFIG, rows=4)
    plots.RESPONSE_METHODS = COMPARISON_RESPONSE_CONFIG['methods']
    plots.RESPONSE_COLORS = COMPARISON_RESPONSE_CONFIG['colors'].copy()
    plots.RESPONSE_METHOD_LABELS = COMPARISON_RESPONSE_CONFIG['labels'].copy()
    plots.RESPONSE_FONT_FAMILY = COMPARISON_RESPONSE_CONFIG['font_family']
    plots.RESPONSE_FONT_SIZE = COMPARISON_RESPONSE_CONFIG['font_size']
    plots.RESPONSE_AXIS_LABEL_SIZE = COMPARISON_RESPONSE_CONFIG['axis_label_size']
    plots.RESPONSE_TICK_LABEL_SIZE = COMPARISON_RESPONSE_CONFIG['tick_label_size']
    plots.RESPONSE_LEGEND_FONT_SIZE = COMPARISON_RESPONSE_CONFIG['legend_font_size']
    plots.RESPONSE_AXIS_LINE_WIDTH = COMPARISON_RESPONSE_CONFIG['axis_line_width']
    plots.RESPONSE_LINE_WIDTH = COMPARISON_RESPONSE_CONFIG['line_width']
    plots.RESPONSE_LINE_ALPHA = COMPARISON_RESPONSE_CONFIG['line_alpha']
    plots.RESPONSE_GRID_ALPHA = COMPARISON_RESPONSE_CONFIG['grid_alpha']
    plots.RESPONSE_GRID_LINE_WIDTH = COMPARISON_RESPONSE_CONFIG['grid_line_width']
    plots.RESPONSE_TICK_LENGTH = COMPARISON_RESPONSE_CONFIG['tick_length']
    plots.RESPONSE_TICK_WIDTH = COMPARISON_RESPONSE_CONFIG['tick_width']
    plots.RESPONSE_TICK_PAD = COMPARISON_RESPONSE_CONFIG['tick_pad']
    plots.RESPONSE_METRICS = COMPARISON_RESPONSE_CONFIG['metrics']
    plots.RESPONSE_X_LIMITS = COMPARISON_RESPONSE_CONFIG['x_limits']
    plots.RESPONSE_X_TICKS = COMPARISON_RESPONSE_CONFIG['x_ticks']
    plots.RESPONSE_X_LABEL = COMPARISON_RESPONSE_CONFIG['x_label']
    plots.RESPONSE_LEGEND_COLUMNS = COMPARISON_RESPONSE_CONFIG['legend_columns']
    plots.RESPONSE_LEGEND_HANDLE_LENGTH = COMPARISON_RESPONSE_CONFIG['legend_handle_length']
    plots.RESPONSE_LEGEND_COLUMN_SPACING = COMPARISON_RESPONSE_CONFIG['legend_column_spacing']


def _configure_generalization() -> None:
    from demo.generalization import plot_per_arm_internal_moment as plots

    plots.FIGURE_WIDTH_MM = GENERALIZATION_INTERNAL_CONFIG['width_mm']
    plots.FIGURE_HEIGHT_MM = GENERALIZATION_INTERNAL_CONFIG['height_mm']
    plots.FIGURE_DPI = GENERALIZATION_INTERNAL_CONFIG['dpi']
    plots.Y_LIMITS_NM = GENERALIZATION_INTERNAL_CONFIG['y_limits_Nm']
    plots.Y_TICKS_NM = GENERALIZATION_INTERNAL_CONFIG['y_ticks_Nm']
    margins, plots.LEGEND_Y = _layout(GENERALIZATION_INTERNAL_CONFIG, rows=2)
    plots.MARGINS = margins[:4]
    plots.SUBPLOT_HSPACE = margins[4]
    plots.PLOT_FONT_FAMILY = GENERALIZATION_INTERNAL_CONFIG['font_family']
    plots.PLOT_FONT_SIZE = GENERALIZATION_INTERNAL_CONFIG['font_size']
    plots.PLOT_AXIS_LABEL_SIZE = GENERALIZATION_INTERNAL_CONFIG['axis_label_size']
    plots.PLOT_TICK_LABEL_SIZE = GENERALIZATION_INTERNAL_CONFIG['tick_label_size']
    plots.PLOT_LEGEND_FONT_SIZE = GENERALIZATION_INTERNAL_CONFIG['legend_font_size']
    plots.PLOT_AXIS_LINE_WIDTH = GENERALIZATION_INTERNAL_CONFIG['axis_line_width']
    plots.PLOT_GRID_ALPHA = GENERALIZATION_INTERNAL_CONFIG['grid_alpha']
    plots.PLOT_GRID_LINE_WIDTH = GENERALIZATION_INTERNAL_CONFIG['grid_line_width']
    plots.ARM_COLORS = GENERALIZATION_INTERNAL_CONFIG['arm_colors']
    plots.CASE_ORDER = GENERALIZATION_INTERNAL_CONFIG['case_order']
    plots.EXPECTED_ARMS = GENERALIZATION_INTERNAL_CONFIG['expected_arms'].copy()
    plots.BAR_WIDTH = GENERALIZATION_INTERNAL_CONFIG['bar_width']
    plots.BAR_SPACING = GENERALIZATION_INTERNAL_CONFIG['bar_spacing']
    plots.BAR_EDGE_COLOR = GENERALIZATION_INTERNAL_CONFIG['bar_edge_color']
    plots.BAR_EDGE_WIDTH = GENERALIZATION_INTERNAL_CONFIG['bar_edge_width']
    plots.Y_LABEL = GENERALIZATION_INTERNAL_CONFIG['y_label']
    plots.X_LABEL = GENERALIZATION_INTERNAL_CONFIG['x_label']
    plots.LEGEND_COLUMNS = GENERALIZATION_INTERNAL_CONFIG['legend_columns']
    plots.LEGEND_HANDLE_LENGTH = GENERALIZATION_INTERNAL_CONFIG['legend_handle_length']
    plots.LEGEND_HANDLE_HEIGHT = GENERALIZATION_INTERNAL_CONFIG['legend_handle_height']
    plots.LEGEND_HANDLE_TEXT_PAD = GENERALIZATION_INTERNAL_CONFIG['legend_handle_text_pad']
    plots.LEGEND_COLUMN_SPACING = GENERALIZATION_INTERNAL_CONFIG['legend_column_spacing']
    plots.TICK_LENGTH = GENERALIZATION_INTERNAL_CONFIG['tick_length']
    plots.TICK_WIDTH = GENERALIZATION_INTERNAL_CONFIG['tick_width']
    plots.TICK_PAD = GENERALIZATION_INTERNAL_CONFIG['tick_pad']
    plots.PLOT_TICK_DIRECTION = GENERALIZATION_INTERNAL_CONFIG['tick_direction']
    plots.X_MARGIN = GENERALIZATION_INTERNAL_CONFIG['x_margin']


def _check_separate_output(output: Path, sources: list[Path]) -> None:
    for source in sources:
        if output == source or output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError(f'Output overlaps input package: {output} / {source}')


def main() -> None:
    sources = {
        'ablation': _resolve(ABLATION_DATA_DIR),
        'comparison': _resolve(COMPARISON_DATA_DIR),
        'generalization': _resolve(GENERALIZATION_DATA_DIR),
    }
    output = _resolve(OUTPUT_DIR)
    _check_separate_output(output, list(sources.values()))
    output.mkdir(parents=True, exist_ok=True)

    from analysis.paper_results import generate
    from analysis.payload_com_metrics import POSITION_DEFINITION
    from demo.generalization.plot_per_arm_internal_moment import draw_force_moment, read_circle_forces, read_circle_moments

    manifest = {
        'output_dir': str(output),
        'physics_steps': 0,
        'offline_plotting': True,
        'position_evaluation': POSITION_DEFINITION,
        'inputs': {name: str(path) for name, path in sources.items()},
        'config': {
            'ablation_position': ABLATION_POSITION_CONFIG,
            'ablation_internal': ABLATION_INTERNAL_CONFIG,
            'comparison_response': COMPARISON_RESPONSE_CONFIG,
            'generalization_internal': GENERALIZATION_INTERNAL_CONFIG,
        },
        'figures': {},
        'provenance': {},
    }

    with tempfile.TemporaryDirectory(prefix='paper_figures_') as temporary:
        staging_root = Path(temporary)

        _configure_ablation()
        ablation_staging = staging_root / 'ablation'
        ablation_staging.mkdir(parents=True)
        manifest['provenance']['ablation'] = generate(
            'ablation', sources['ablation'], ablation_staging, mode='plot')
        for key in ('ablation_position', 'ablation_internal'):
            manifest['figures'][key] = _copy_figure(
                ablation_staging, output, FIGURE_FILES[key])

        _configure_comparison()
        comparison_staging = staging_root / 'comparison'
        comparison_staging.mkdir(parents=True)
        manifest['provenance']['comparison'] = generate(
            'comparison', sources['comparison'], comparison_staging, mode='plot')
        manifest['figures']['comparison_response'] = _copy_figure(
            comparison_staging, output, FIGURE_FILES['comparison_response'], 'figures')

        _configure_generalization()
        generalization_staging = staging_root / 'generalization'
        table = sources['generalization'] / 'tables/TABLE_5_4_PER_ARM_INTERNAL.csv'
        table_from_raw = not table.is_file()
        if table_from_raw:
            generalization_staging.mkdir(parents=True)
            manifest['provenance']['generalization'] = generate(
                'generalization', sources['generalization'], generalization_staging, mode='report')
            table = generalization_staging / 'tables/TABLE_5_4_PER_ARM_INTERNAL.csv'
        draw_force_moment(read_circle_forces(table), read_circle_moments(table),
                          generalization_staging, table,
                          figure_name=FIGURE_FILES['generalization_internal'],
                          force_y_label=GENERALIZATION_INTERNAL_CONFIG['force_y_label'],
                          force_y_limits=GENERALIZATION_INTERNAL_CONFIG['y_limits_N'],
                          force_y_ticks=GENERALIZATION_INTERNAL_CONFIG['y_ticks_N'])
        manifest['figures']['generalization_internal'] = _copy_figure(
            generalization_staging, output, FIGURE_FILES['generalization_internal'])
        manifest['source_table_sha256'] = _sha256(table)
        manifest['generalization_table_from_raw'] = table_from_raw

    manifest['target_files'] = sorted(
        Path(artifact['path']).name for figure in manifest['figures'].values()
        for artifact in figure.values())
    (output / 'PAPER_FIGURES_MANIFEST.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
        encoding='utf-8',
    )
    print(f'{len(FIGURE_FILES)} paper figures written to {output}', flush=True)


if __name__ == '__main__':
    main()
