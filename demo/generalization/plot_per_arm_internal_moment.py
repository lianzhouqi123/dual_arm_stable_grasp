"""Plot per-arm physical internal moment RMS, with a shared force/moment renderer."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[2]
TABLE_NAME = 'TABLE_5_4_PER_ARM_INTERNAL.csv'
OUTPUT_NAME = 'generalization_per_arm_internal_moment'
FIGURE_NAME = 'FIG_5_4_PER_ARM_INTERNAL_MOMENT'
COMBINED_FIGURE_NAME = 'FIG_5_4_PER_ARM_INTERNAL'
CASE_ORDER = ('G1', 'G2', 'G3', 'G4')
EXPECTED_ARMS = {'G1': 2, 'G2': 3, 'G3': 3, 'G4': 4}
ARM_COLORS = ('#1764a2', '#da771b', '#339769', '#9b54a2')
FIGURE_WIDTH_MM = 70
FIGURE_HEIGHT_MM = 49
FIGURE_DPI = 1200
Y_LIMITS_NM = (0, 3)
Y_TICKS_NM = (0, 1, 2, 3)
LEGEND_Y = 1.14
MARGINS = (.14, .985, .12, .87)
SUBPLOT_HSPACE = .2
PLOT_FONT_FAMILY = 'Times New Roman'
PLOT_FONT_SIZE = 7
PLOT_AXIS_LABEL_SIZE = 6.5
PLOT_TICK_LABEL_SIZE = 6.4
PLOT_LEGEND_FONT_SIZE = 6.2
PLOT_AXIS_LINE_WIDTH = .65
PLOT_TICK_DIRECTION = 'in'
PLOT_GRID_ALPHA = .2
PLOT_GRID_LINE_WIDTH = .4
BAR_WIDTH = .15
BAR_SPACING = .025
BAR_EDGE_COLOR = 'white'
BAR_EDGE_WIDTH = .35
ARM_COLORS = ('#1764a2', '#da771b', '#339769', '#9b54a2')
CASE_ORDER = ('G1', 'G2', 'G3', 'G4')
EXPECTED_ARMS = {'G1': 2, 'G2': 3, 'G3': 3, 'G4': 4}
Y_LABEL = r'$M_{\mathrm{I,RMS}}$ (N·m)'
X_LABEL = 'Grasp configuration'
LEGEND_COLUMNS = 4
LEGEND_HANDLE_LENGTH = 1.0
LEGEND_HANDLE_HEIGHT = .65
LEGEND_HANDLE_TEXT_PAD = .3
LEGEND_COLUMN_SPACING = .75
TICK_LENGTH = 2.5
TICK_WIDTH = .6
TICK_PAD = 1.2
X_MARGIN = .55

TIMES_FONT_PATHS = (
    '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf',
    '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Italic.ttf',
    '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf',
    '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold_Italic.ttf',
)
for _font_path in TIMES_FONT_PATHS:
    if Path(_font_path).is_file():
        font_manager.fontManager.addfont(_font_path)
TIMES_NEW_ROMAN = 'Times New Roman'


def latest_table() -> Path:
    candidates = list(ROOT.glob(f'results/generalization*/tables/{TABLE_NAME}'))
    if not candidates:
        raise FileNotFoundError(f'No {TABLE_NAME} found under results/generalization*')
    return max(candidates, key=lambda path: path.stat().st_mtime).resolve()


def sha256(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _read_circle_metric(path: Path, metric: str) -> dict[str, dict[int, float]]:
    with path.open(newline='', encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    selected = [row for row in rows if row.get('phase') == 'Circle']
    data: dict[str, dict[int, float]] = {case: {} for case in CASE_ORDER}
    for row in selected:
        case = row.get('case', '')
        if case not in data:
            raise ValueError(f'Unexpected case in {path}: {case!r}')
        if row.get('complete_window', '').strip().lower() != 'true':
            raise ValueError(f'{case} Arm {row.get("arm")} has an incomplete Circle window')
        arm = int(row['arm'])
        if arm in data[case]:
            raise ValueError(f'Duplicate Circle row for {case} Arm {arm}')
        value = float(row[metric])
        if not np.isfinite(value) or value < 0:
            raise ValueError(f'Invalid {metric} for {case} Arm {arm}: {value}')
        data[case][arm] = value

    for case, count in EXPECTED_ARMS.items():
        expected = set(range(1, count + 1))
        actual = set(data[case])
        if actual != expected:
            raise ValueError(f'{case} arm rows differ: expected {sorted(expected)}, got {sorted(actual)}')
    if not selected:
        raise ValueError(f'No Circle-phase rows found in {path}')
    return data


def read_circle_moments(path: Path) -> dict[str, dict[int, float]]:
    return _read_circle_metric(path, 'moment_rms_Nm')


def read_circle_forces(path: Path) -> dict[str, dict[int, float]]:
    return _read_circle_metric(path, 'force_rms_N')


def _apply_style() -> None:
    plt.rcParams.update({
        'font.family': PLOT_FONT_FAMILY,
        'font.size': PLOT_FONT_SIZE,
        'axes.labelsize': PLOT_AXIS_LABEL_SIZE,
        'xtick.labelsize': PLOT_TICK_LABEL_SIZE,
        'ytick.labelsize': PLOT_TICK_LABEL_SIZE,
        'legend.fontsize': PLOT_LEGEND_FONT_SIZE,
        'axes.linewidth': PLOT_AXIS_LINE_WIDTH,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'xtick.direction': PLOT_TICK_DIRECTION,
        'ytick.direction': PLOT_TICK_DIRECTION,
        'mathtext.fontset': 'custom',
        'mathtext.rm': TIMES_NEW_ROMAN,
        'mathtext.it': f'{TIMES_NEW_ROMAN}:italic',
        'mathtext.bf': f'{TIMES_NEW_ROMAN}:bold',
        'mathtext.sf': TIMES_NEW_ROMAN,
        'mathtext.cal': f'{TIMES_NEW_ROMAN}:italic',
        'mathtext.fallback': None,
    })


def _draw_legend(ax) -> None:
    legend = [Patch(facecolor=ARM_COLORS[arm - 1], label=f'Arm {arm}')
              for arm in range(1, max(EXPECTED_ARMS.values()) + 1)]
    ax.legend(handles=legend, ncol=LEGEND_COLUMNS, loc='upper center',
              bbox_to_anchor=(.5, LEGEND_Y), frameon=False,
              handlelength=LEGEND_HANDLE_LENGTH, handleheight=LEGEND_HANDLE_HEIGHT,
              handletextpad=LEGEND_HANDLE_TEXT_PAD,
              columnspacing=LEGEND_COLUMN_SPACING, borderaxespad=0)


def _draw_panel(ax, data, metric, label, limits, ticks, *, show_xlabel=True):
    x = np.arange(len(CASE_ORDER), dtype=float)
    manifest = []
    for case_index, case in enumerate(CASE_ORDER):
        count = EXPECTED_ARMS[case]
        offsets = (np.arange(count) - (count - 1) / 2) * (BAR_WIDTH + BAR_SPACING)
        for arm, offset in enumerate(offsets, start=1):
            value = data[case][arm]
            ax.bar(x[case_index] + offset, value, width=BAR_WIDTH,
                   color=ARM_COLORS[arm - 1], edgecolor=BAR_EDGE_COLOR,
                   linewidth=BAR_EDGE_WIDTH,
                   zorder=3)
            manifest.append(dict(case=case, arm=arm, **{metric: value}))

    ax.set_ylabel(label, labelpad=2)
    if show_xlabel:
        ax.set_xlabel(X_LABEL, labelpad=2)
    ax.set_xticks(x, CASE_ORDER)
    ax.set_ylim(*limits)
    ax.set_yticks(ticks)
    ax.set_xlim(-X_MARGIN, len(CASE_ORDER) - 1 + X_MARGIN)
    ax.grid(axis='y', alpha=PLOT_GRID_ALPHA, linewidth=PLOT_GRID_LINE_WIDTH, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=TICK_LENGTH, width=TICK_WIDTH, pad=TICK_PAD,
                   labelbottom=show_xlabel)
    ax.spines['bottom'].set_zorder(10)
    ax.xaxis.set_zorder(10)
    ax.spines[['top', 'right']].set_visible(False)
    return manifest


def _save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f'{name}.pdf')
    fig.savefig(out / f'{name}.png', dpi=FIGURE_DPI)
    plt.close(fig)


def draw(data: dict[str, dict[int, float]], out: Path, source: Path, *,
         metric: str = 'moment_rms_Nm', figure_name: str | None = None,
         y_label: str | None = None, y_limits: tuple | None = None,
         y_ticks: tuple | None = None) -> None:
    if metric not in ('moment_rms_Nm', 'force_rms_N'):
        raise ValueError(f'Unsupported per-arm metric: {metric}')
    is_force = metric == 'force_rms_N'
    name = figure_name or ('FIG_5_4_PER_ARM_INTERNAL_FORCE' if is_force else FIGURE_NAME)
    label = y_label if y_label is not None else (r'$F_{\mathrm{I,RMS}}$ (N)' if is_force else Y_LABEL)
    limits = y_limits if y_limits is not None else ((0, 6) if is_force else Y_LIMITS_NM)
    ticks = y_ticks if y_ticks is not None else ((0, 2, 4, 6) if is_force else Y_TICKS_NM)
    _apply_style()
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH_MM / 25.4, FIGURE_HEIGHT_MM / 25.4))
    _draw_legend(ax)
    manifest = _draw_panel(ax, data, metric, label, limits, ticks)
    left, right, bottom, top = MARGINS
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top)
    _save(fig, out, name)

    audit = dict(
        source_csv=str(source),
        source_csv_sha256=sha256(source),
        phase='Circle',
        metric=metric,
        case_order=list(CASE_ORDER),
        expected_arms=EXPECTED_ARMS,
        values=manifest,
        figure_width_mm=FIGURE_WIDTH_MM,
        figure_height_mm=FIGURE_HEIGHT_MM,
        png_dpi=FIGURE_DPI,
        **{f'y_limits_{"N" if is_force else "Nm"}': list(limits),
           f'y_ticks_{"N" if is_force else "Nm"}': list(ticks)},
        pdf='vector text and bars',
        absent_arms='omitted; no zero-valued bars inserted',
    )
    (out / f'{name}_AUDIT.json').write_text(
        json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
        encoding='utf-8',
    )


def draw_force_moment(forces: dict[str, dict[int, float]],
                      moments: dict[str, dict[int, float]],
                      out: Path, source: Path, *,
                      figure_name: str = COMBINED_FIGURE_NAME,
                      force_y_label: str = r'$F_{\mathrm{I,RMS}}$ (N)',
                      force_y_limits: tuple = (0, 6),
                      force_y_ticks: tuple = (0, 2, 4, 6)) -> None:
    _apply_style()
    fig, axes = plt.subplots(2, 1, sharex=True,
                             figsize=(FIGURE_WIDTH_MM / 25.4, FIGURE_HEIGHT_MM / 25.4))
    _draw_legend(axes[0])
    force_values = _draw_panel(axes[0], forces, 'force_rms_N', force_y_label,
                               force_y_limits, force_y_ticks, show_xlabel=False)
    moment_values = _draw_panel(axes[1], moments, 'moment_rms_Nm', Y_LABEL,
                                Y_LIMITS_NM, Y_TICKS_NM)
    left, right, bottom, top = MARGINS
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top,
                         hspace=SUBPLOT_HSPACE)
    _save(fig, out, figure_name)
    audit = dict(
        source_csv=str(source), source_csv_sha256=sha256(source), phase='Circle',
        panels=[dict(metric='force_rms_N', values=force_values,
                     y_limits_N=list(force_y_limits), y_ticks_N=list(force_y_ticks)),
                dict(metric='moment_rms_Nm', values=moment_values,
                     y_limits_Nm=list(Y_LIMITS_NM), y_ticks_Nm=list(Y_TICKS_NM))],
        case_order=list(CASE_ORDER), expected_arms=EXPECTED_ARMS,
        figure_width_mm=FIGURE_WIDTH_MM, figure_height_mm=FIGURE_HEIGHT_MM,
        png_dpi=FIGURE_DPI, shared_legend=True, shared_xlabel=True,
        pdf='vector text and bars',
        absent_arms='omitted; no zero-valued bars inserted',
    )
    (out / f'{figure_name}_AUDIT.json').write_text(
        json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
        encoding='utf-8',
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=None,
                        help='Generalization package containing tables/TABLE_5_4_PER_ARM_INTERNAL.csv')
    parser.add_argument('--output', type=Path, default=ROOT / 'results' / OUTPUT_NAME,
                        help='Output directory for PDF, PNG, and audit JSON')
    args = parser.parse_args()

    source = (args.data / 'tables' / TABLE_NAME).resolve() if args.data else latest_table()
    if not source.is_file():
        raise FileNotFoundError(source)
    package = source.parent.parent.resolve()
    output = args.output.resolve()
    if output == package or output.is_relative_to(package) or package.is_relative_to(output):
        raise ValueError('Output must be separate from the source experiment package')
    data = read_circle_moments(source)
    draw(data, output, source)
    print(f'Figure written to {output / (FIGURE_NAME + ".png")}', flush=True)


if __name__ == '__main__':
    main()
