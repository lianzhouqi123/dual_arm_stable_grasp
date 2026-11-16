"""Publication figures for the circle-phase ablation results."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from .common import *
from .evaluate import load


DISPLAY_GROUPS = {group: group for group in GROUPS}
FIGURE_WIDTH_MM = 70
FIGURE_DPI = 1200
INTERNAL_WIDTH_MM = 70
POSITION_WIDTH_MM = 70
INTERNAL_HEIGHT_MM = 38
POSITION_HEIGHT_MM = 40
INTERNAL_MARGINS = (.12, .97, .11, .96, .40)
POSITION_MARGINS = (.12, .98, .17, .94)
PLOT_COLORS = COLORS
PLOT_FONT_FAMILY = 'Times New Roman'
PLOT_FONT_SIZE = 7
PLOT_AXIS_LABEL_SIZE = 7.5
PLOT_TICK_LABEL_SIZE = 7
PLOT_AXIS_LINE_WIDTH = .65
GRID_ALPHA = .2
GRID_LINE_WIDTH = .4
INTERNAL_Y_LIMITS = {'Force': (2.5, 4.0), 'Moment': (.8, 1.2)}
INTERNAL_Y_TICKS = {'Force': (2.5, 3.0, 3.5, 4.0), 'Moment': (.8, .9, 1.0, 1.1, 1.2)}
INTERNAL_AXIS_LABELS = {'Force': r'$F_{\mathrm{I,RMS}}$ (N)', 'Moment': r'$M_{\mathrm{I,RMS}}$ (N·m)'}
INTERNAL_BAR_WIDTH = .62
INTERNAL_BAR_EDGE_COLOR = 'white'
INTERNAL_BAR_EDGE_WIDTH = .35
INTERNAL_GRID_ALPHA = .2
INTERNAL_GRID_LINE_WIDTH = .4
POSITION_LINE_WIDTH = .8
POSITION_DASHED_GROUPS = ('B2', 'B3')
POSITION_X_LIMITS = (0, 4)
POSITION_X_TICKS = (0, 1, 2, 3, 4)
POSITION_Y_SCALE = 1.08
POSITION_Y_MINIMUM = .1
POSITION_Y_LIMITS = None
POSITION_Y_TICKS = None
POSITION_AXIS_LABEL = r'$\vert\!\vert p_{\mathrm{o}}-p_{\mathrm{o,d}}\vert\!\vert\;(\mathrm{mm})$'
POSITION_TIME_LABEL = r'$t\;(\mathrm{s})$'
POSITION_GRID_ALPHA = .2
POSITION_GRID_LINE_WIDTH = .4
POSITION_LEGEND_COLUMNS = 4
POSITION_LEGEND_Y = .98
POSITION_LEGEND_FONT_SIZE = 6.4
POSITION_LEGEND_HANDLE_LENGTH = 1.2
POSITION_LEGEND_HANDLE_TEXT_PAD = .35
POSITION_LEGEND_COLUMN_SPACING = .7
_TIMES_FONT_PATH = next((path for path in (
 '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf',
 '/usr/share/fonts/truetype/msttcorefonts/times.ttf',
 ) if Path(path).is_file()), None)
_TIMES_ITALIC_PATH = next((path for path in (
 '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Italic.ttf',
 '/usr/share/fonts/truetype/msttcorefonts/timesi.ttf',
 ) if Path(path).is_file()), None)
_TIMES_BOLD_PATH = next((path for path in (
 '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf',
 '/usr/share/fonts/truetype/msttcorefonts/timesbd.ttf',
 ) if Path(path).is_file()), None)
if _TIMES_FONT_PATH:
 font_manager.fontManager.addfont(_TIMES_FONT_PATH)
if _TIMES_ITALIC_PATH:
 font_manager.fontManager.addfont(_TIMES_ITALIC_PATH)
if _TIMES_BOLD_PATH:
 font_manager.fontManager.addfont(_TIMES_BOLD_PATH)
TIMES_NEW_ROMAN = (font_manager.FontProperties(fname=_TIMES_FONT_PATH).get_name()
                   if _TIMES_FONT_PATH else 'Times New Roman')
TIMES_MATH = {
 'mathtext.fontset': 'custom',
 'mathtext.rm': TIMES_NEW_ROMAN,
 'mathtext.it': f'{TIMES_NEW_ROMAN}:italic',
 'mathtext.bf': f'{TIMES_NEW_ROMAN}:bold',
 'mathtext.sf': TIMES_NEW_ROMAN,
 'mathtext.cal': f'{TIMES_NEW_ROMAN}:italic',
 'mathtext.fallback': None,
}


def _save(fig, out, name):
 for ext in ('pdf', 'png'):
  fig.savefig(out / f'{name}.{ext}', dpi=FIGURE_DPI)
 plt.close(fig)


def plot(out):
 out = Path(out)
 rows = read(out / 'audit/RECOMPUTED_METRICS.json')['main']
 plt.rcParams.update({
  'font.family': PLOT_FONT_FAMILY, 'font.size': PLOT_FONT_SIZE,
 **TIMES_MATH,
  'axes.labelsize': PLOT_AXIS_LABEL_SIZE,
  'xtick.labelsize': PLOT_TICK_LABEL_SIZE, 'ytick.labelsize': PLOT_TICK_LABEL_SIZE,
  'axes.linewidth': PLOT_AXIS_LINE_WIDTH, 'lines.linewidth': POSITION_LINE_WIDTH,
  'pdf.fonttype': 42, 'ps.fonttype': 42, 'path.simplify': False,
  'xtick.direction': 'in', 'ytick.direction': 'in',
 })

 circle = {row['method']: row for row in rows if row['phase'] == 'Circle'}
 bar_manifest = []
 fig, axes = plt.subplots(1, 2, figsize=(INTERNAL_WIDTH_MM / 25.4, INTERNAL_HEIGHT_MM / 25.4))
 for ax, component, key, unit in (
  (axes[0], 'Force', 'internal_force_rms_N', 'N'),
  (axes[1], 'Moment', 'internal_moment_rms_Nm', 'N·m'),
 ):
  values = [circle[group].get(key) if circle[group]['complete_window'] else np.nan
            for group in GROUPS]
  bars = ax.bar([DISPLAY_GROUPS[group] for group in GROUPS], values,
                color=[PLOT_COLORS[group] for group in GROUPS],
                width=INTERNAL_BAR_WIDTH, edgecolor=INTERNAL_BAR_EDGE_COLOR,
                linewidth=INTERNAL_BAR_EDGE_WIDTH)
  ax.set_ylim(*INTERNAL_Y_LIMITS[component])
  ax.set_yticks(INTERNAL_Y_TICKS[component])
  ax.set_ylabel(INTERNAL_AXIS_LABELS[component], labelpad=1)
  ax.spines[['top', 'right']].set_visible(False)
  ax.grid(axis='y', alpha=INTERNAL_GRID_ALPHA, linewidth=INTERNAL_GRID_LINE_WIDTH)
  ax.set_axisbelow(True)
  ax.tick_params(length=2.5, width=.6, pad=1.2)
  bar_manifest.append(dict(
   phase='Circle', component=component, unit=unit,
   methods=[DISPLAY_GROUPS[group] for group in GROUPS],
   source_methods=list(GROUPS), heights=[float(bar.get_height()) for bar in bars],
   y_limits=list(INTERNAL_Y_LIMITS[component]),
  ))
 left, right, bottom, top, wspace = INTERNAL_MARGINS
 fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top, wspace=wspace)
 _save(fig, out, 'fig_ablation_internal')

 data_path = out / 'figures_data/circle_position_timeseries.npz'
 z = load(data_path)
 fig, ax = plt.subplots(figsize=(POSITION_WIDTH_MM / 25.4, POSITION_HEIGHT_MM / 25.4))
 curve_manifest = []
 visible_peaks = []
 for group in GROUPS:
  indices = z[group + '_global_index']
  error = z[group + '_position_error_mm']
  mask = (indices >= 17000) & (indices < 21000)
  visible_time = (indices[mask] - 17000) * .001
  visible_error = error[mask]
  line, = ax.plot(visible_time, visible_error, color=PLOT_COLORS[group],
                  label=DISPLAY_GROUPS[group], lw=POSITION_LINE_WIDTH,
                  ls='--' if group in POSITION_DASHED_GROUPS else '-')
  curve_manifest.append(dict(
   phase='Circle', method=DISPLAY_GROUPS[group], source_method=group,
   samples=len(visible_time), time_start_s=17., time_end_s=21.,
   display_time_start_s=float(visible_time[0]) if len(visible_time) else None,
   display_time_end_s=float(visible_time[-1]) if len(visible_time) else None,
   peak_mm=float(np.max(visible_error)) if len(visible_error) else None,
   data_sha256=sha(data_path), unsmoothed=True, offset_s=-17.,
   linestyle=line.get_linestyle(),
  ))
  if len(visible_error):
   visible_peaks.append(float(np.max(visible_error)))
 peak = max(visible_peaks, default=0.)
 ax.set(xlim=POSITION_X_LIMITS,
        ylim=POSITION_Y_LIMITS if POSITION_Y_LIMITS is not None else (0, max(POSITION_Y_MINIMUM, peak * POSITION_Y_SCALE)),
        xticks=POSITION_X_TICKS)
 if POSITION_Y_TICKS is not None:
  ax.set_yticks(POSITION_Y_TICKS)
 ax.set_ylabel(POSITION_AXIS_LABEL, labelpad=1)
 ax.set_xlabel(POSITION_TIME_LABEL, labelpad=1)
 ax.spines[['top', 'right', 'bottom', 'left']].set_visible(True)
 ax.grid(alpha=POSITION_GRID_ALPHA, linewidth=POSITION_GRID_LINE_WIDTH)
 ax.set_axisbelow(True)
 ax.tick_params(length=2.5, width=.6, pad=1.2)
 ax.legend(ncol=POSITION_LEGEND_COLUMNS, loc='upper center',
           bbox_to_anchor=(.5, POSITION_LEGEND_Y), frameon=False,
           fontsize=POSITION_LEGEND_FONT_SIZE,
           handlelength=POSITION_LEGEND_HANDLE_LENGTH,
           handletextpad=POSITION_LEGEND_HANDLE_TEXT_PAD,
           columnspacing=POSITION_LEGEND_COLUMN_SPACING, borderaxespad=0)
 left, right, bottom, top = POSITION_MARGINS
 fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top)
 _save(fig, out, 'fig_ablation_position_tracking')

 write(out / 'audit/FIGURE_DATA_AUDIT.json', dict(
  bars=bar_manifest, curves=curve_manifest, colors=PLOT_COLORS,
  group_order=[DISPLAY_GROUPS[group] for group in GROUPS],
  source_group_order=list(GROUPS), png_dpi=FIGURE_DPI,
  figure_width_mm=FIGURE_WIDTH_MM,
  internal_height_mm=INTERNAL_HEIGHT_MM, position_height_mm=POSITION_HEIGHT_MM,
  position_source_window_s=[17., 21.], position_display_window_s=[0., 4.],
  pdf='vector bars, lines and text',
  internal_caption='Circle-phase physical internal force and moment RMS for the four ablation configurations.',
 ))
 print(f'Circle-phase ablation figures generated as vector PDF and {FIGURE_DPI} dpi PNG', flush=True)
