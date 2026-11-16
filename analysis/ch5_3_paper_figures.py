"""Paper figures from the new formal CSV and raw data; no embedded scores."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from analysis.ch5_3_independent_metrics import (METHODS,PHASES,METRICS,csv_rows,load,derived,write,input_hashes,configure_phases)

STYLE={'Proposed':('#153e75','o'),'Liu':('#db781b','s'),'Carriero':('#287b50','^')}
METHOD_LABELS={'Proposed':'CoMLA','Liu':'Liu','Carriero':'Carriero'}
CAPTION='Tracking–internal-wrench trade-offs of the compared control methods under stochastic base disturbances.'
FIGURE_WIDTH_MM=70
RESPONSE_HEIGHT_MM=80
RESPONSE_DPI=1200
RESPONSE_SAMPLES=4000
RESPONSE_MARGINS=(.10,.975,.07,.94,.045)
RESPONSE_COLORS={method:STYLE[method][0] for method in METHODS}
RESPONSE_METHOD_LABELS=METHOD_LABELS.copy()
RESPONSE_METHODS=METHODS
RESPONSE_FONT_FAMILY='Times New Roman'
RESPONSE_FONT_SIZE=6.2
RESPONSE_AXIS_LABEL_SIZE=5.5
RESPONSE_TICK_LABEL_SIZE=6.0
RESPONSE_LEGEND_FONT_SIZE=6.2
RESPONSE_LINE_WIDTH=.7
RESPONSE_LINE_ALPHA=.95
RESPONSE_AXIS_LINE_WIDTH=.55
RESPONSE_GRID_ALPHA=.18
RESPONSE_GRID_LINE_WIDTH=.35
RESPONSE_TICK_LENGTH=2
RESPONSE_TICK_WIDTH=.5
RESPONSE_TICK_PAD=1
RESPONSE_METRICS=(('position_mm',r'$\vert\!\vert p_{\mathrm{o}}-p_{\mathrm{o,d}}\vert\!\vert\;(\mathrm{mm})$'),
                  ('orientation_deg',r'$\vert\!\vert \mathrm{Log}(R_{\mathrm{o,d}}R_{\mathrm{o}}^\mathrm{T})\vert\!\vert\;$'+'(°)'),
                  ('force',r'$F_{\mathrm{I,RMS}}\;(\mathrm{N})$'),
                  ('moment',r'$M_{\mathrm{I,RMS}}\;(\mathrm{N·m})$'))
RESPONSE_X_LIMITS=(0,4)
RESPONSE_X_TICKS=(0,1,2,3,4)
RESPONSE_X_LABEL=r'$t\;(\mathrm{s})$'
RESPONSE_LEGEND_COLUMNS=3
RESPONSE_LEGEND_Y=1.01
RESPONSE_LEGEND_HANDLE_LENGTH=1.2
RESPONSE_LEGEND_COLUMN_SPACING=.8
TIMES_FONT_PATH='/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf'
TIMES_FONT_VARIANTS=(
    TIMES_FONT_PATH,
    '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Italic.ttf',
    '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf',
    '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold_Italic.ttf',
)
for _font_path in TIMES_FONT_VARIANTS:
    if Path(_font_path).is_file():font_manager.fontManager.addfont(_font_path)
TIMES_FAMILY=(font_manager.FontProperties(fname=TIMES_FONT_PATH).get_name()
              if Path(TIMES_FONT_PATH).is_file() else 'Times New Roman')
TIMES_MATH={
    'mathtext.fontset':'custom',
    'mathtext.rm':TIMES_FAMILY,
    'mathtext.it':f'{TIMES_FAMILY}:italic',
    'mathtext.bf':f'{TIMES_FAMILY}:bold',
    'mathtext.sf':TIMES_FAMILY,
    'mathtext.cal':f'{TIMES_FAMILY}:italic',
    'mathtext.fallback':None,
}

def save(fig,folder,name):
    fig.savefig(folder/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(folder/(name+'.png'),dpi=RESPONSE_DPI,bbox_inches='tight')
    plt.close(fig)

def render_disturbance_response(folder,phases,data):
    phase='Disturbance' if 'Disturbance' in phases else next(iter(phases))
    lo,hi=phases[phase];stop=lo+RESPONSE_SAMPLES
    if stop>hi:raise ValueError(f'{phase} window is shorter than four seconds')
    response_counts={}
    with plt.rc_context({'font.family':RESPONSE_FONT_FAMILY,'font.size':RESPONSE_FONT_SIZE,
            **TIMES_MATH,
            'axes.labelsize':RESPONSE_AXIS_LABEL_SIZE,
            'xtick.labelsize':RESPONSE_TICK_LABEL_SIZE,
            'ytick.labelsize':RESPONSE_TICK_LABEL_SIZE,
            'legend.fontsize':RESPONSE_LEGEND_FONT_SIZE,
            'lines.linewidth':RESPONSE_LINE_WIDTH,
            'axes.linewidth':RESPONSE_AXIS_LINE_WIDTH,
            'pdf.fonttype':42,'ps.fonttype':42,'xtick.direction':'in','ytick.direction':'in'}):
        fig,axs=plt.subplots(4,1,figsize=(FIGURE_WIDTH_MM/25.4,RESPONSE_HEIGHT_MM/25.4),sharex=True)
        metrics=RESPONSE_METRICS
        expected=np.arange(lo,stop)
        for method in RESPONSE_METHODS:
            if method not in data:continue
            z,d=data[method];idx=z['global_index'];mask=(idx>=lo)&(idx<stop)
            if not np.array_equal(idx[mask],expected):
                raise ValueError(f'{method} does not have a complete four-second {phase} window')
            response_counts[method]=int(mask.sum())
            t=(idx[mask]-lo)*.001
            for ax,(key,_) in zip(axs,metrics):
                ax.plot(t,d[key][mask],color=RESPONSE_COLORS[method],
                        label=RESPONSE_METHOD_LABELS[method],alpha=RESPONSE_LINE_ALPHA)
        for ax,(_,label) in zip(axs,metrics):
            ax.set_ylabel(label,labelpad=.4,fontsize=RESPONSE_AXIS_LABEL_SIZE)
            ax.set_ylim(bottom=0)
            ax.grid(alpha=RESPONSE_GRID_ALPHA,linewidth=RESPONSE_GRID_LINE_WIDTH)
            ax.spines[['top','right','bottom','left']].set_visible(True)
            ax.tick_params(length=RESPONSE_TICK_LENGTH,width=RESPONSE_TICK_WIDTH,
                           pad=RESPONSE_TICK_PAD)
        axs[0].legend(ncol=RESPONSE_LEGEND_COLUMNS,loc='lower center',
                      bbox_to_anchor=(.5,RESPONSE_LEGEND_Y),frameon=False,
                      handlelength=RESPONSE_LEGEND_HANDLE_LENGTH,
                      columnspacing=RESPONSE_LEGEND_COLUMN_SPACING,
                      handletextpad=.35,borderaxespad=0)
        axs[-1].set(xlabel=RESPONSE_X_LABEL,xlim=RESPONSE_X_LIMITS,
                    xticks=RESPONSE_X_TICKS)
        left,right,bottom,top,hspace=RESPONSE_MARGINS
        fig.subplots_adjust(left=left,right=right,bottom=bottom,top=top,hspace=hspace)
        folder.mkdir(parents=True,exist_ok=True)
        fig.savefig(folder/'fig_5_3_disturbance_response.pdf',dpi=RESPONSE_DPI)
        fig.savefig(folder/'fig_5_3_disturbance_response.png',dpi=RESPONSE_DPI)
        plt.close(fig)
    return dict(phase=phase,response_samples=min(response_counts.values()) if response_counts else 0,
        response_samples_per_method=response_counts,response_window_ticks=[lo,stop],
        response_window_s=[lo*.001,stop*.001],response_display_window_s=[0.,4.],
        response_metrics=[key for key,_ in metrics],response_smoothing=False,
        response_width_mm=FIGURE_WIDTH_MM,response_height_mm=RESPONSE_HEIGHT_MM,
        response_png_dpi=RESPONSE_DPI)

def plot_disturbance_response(out,*,source=None):
    """Regenerate only the compact four-row disturbance response figure."""
    out=Path(out);source=Path(source) if source is not None else out
    phases=configure_phases(source);before=input_hashes(source);data={}
    for method in METHODS:
        path=source/f'raw/{method}_raw.npz'
        if path.exists():
            z=load(path);data[method]=(z,derived(z))
    folder=out/'figures';folder.mkdir(parents=True,exist_ok=True)
    response=render_disturbance_response(folder,phases,data)
    figure_data=folder/'figure_data.json'
    payload=json.loads(figure_data.read_text()) if figure_data.exists() else {}
    payload.update(response,smoothing=False,caption=CAPTION,raw_plot_dt_s=.001,png_dpi=RESPONSE_DPI)
    write(figure_data,payload)
    (folder/'CAPTIONS.md').write_text(
        'Fig. 5.3(a). '+CAPTION+'\n\n'
        'Fig. 5.3(b). Position, orientation, physical internal force and physical internal moment norms during the first four seconds of the selected phase. Curves use raw 1 kHz samples; the displayed time is shifted to 0–4 s.\n\n'
        'Supplement: payload position/orientation time histories and normalized applied-torque execution costs.\n')
    after=input_hashes(source)
    write(out/'audit/PLOT_INPUT_INTEGRITY.json',dict(passed=before==after,physics_steps=0,
        response_only=True,source=str(source)))
    if before!=after:raise RuntimeError('Plotting modified input data')

def plot(out, *, source=None):
    out=Path(out);source=Path(source) if source is not None else out;phases=configure_phases(source);before=input_hashes(source);folder=out/'figures';folder.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':TIMES_FAMILY,'font.size':10,'axes.labelsize':10,
        'axes.titlesize':10,'legend.fontsize':9,'lines.linewidth':1.0,'axes.linewidth':.7,
        **TIMES_MATH,'pdf.fonttype':42,'ps.fonttype':42,
        'xtick.direction':'in','ytick.direction':'in'})
    rows=csv_rows(out/'tables/comparison_phase_metrics.csv');table={(r['Phase'],r['Method']):r for r in rows}
    fig,axs=plt.subplots(1,2,figsize=(9.2,3.6),layout='constrained');coordinates={'force':{},'moment':{}}
    for ax,key,metric,title in zip(axs,('force','moment'),METRICS[4:6],('(a) Internal force','(b) Internal moment')):
        for method in RESPONSE_METHODS:
            row=table[('Disturbance' if 'Disturbance' in phases else 'Circle',method)]
            if row[metric]=='N/A':continue
            color,marker=STYLE[method];x=float(row[METRICS[0]]);y=float(row[metric])
            points=ax.scatter([x],[y],s=65,c=color,marker=marker,label=method,zorder=3,edgecolors='white',linewidths=.6)
            coordinates[key][method]=np.asarray(points.get_offsets())[0].tolist()
        ax.set(xlabel='Payload Position RMS (mm)',ylabel='Physical Internal '+('Force RMS (N)' if key=='force' else 'Moment RMS (N·m)'),title=title)
        ax.set_xlim(left=0);ax.set_ylim(bottom=0);ax.margins(.18);ax.grid(alpha=.2,linewidth=.5)
    axs[0].legend(loc='best',frameon=False)
    save(fig,folder,'fig_5_3_tracking_internal_tradeoff')
    data={}
    for method in METHODS:
        path=source/f'raw/{method}_raw.npz'
        if not path.exists():continue
        z=load(path);data[method]=(z,derived(z))
    response_info=render_disturbance_response(folder,phases,data)
    fig,axs=plt.subplots(2,2,figsize=(10,5.8),layout='constrained')
    for col,(phase,(lo,hi)) in enumerate(phases.items()):
        for method,(z,d) in data.items():
            idx=z['global_index'];mask=(idx>=lo)&(idx<hi)
            for ax,y in zip(axs[:,col],(d['position_mm'],d['orientation_deg'])):
                ax.plot(idx[mask]*.001,y[mask],color=STYLE[method][0],label=method,linewidth=.8)
        axs[0,col].set_title(phase)
        axs[0,col].set_ylabel('Position Error Norm (mm)');axs[1,col].set_ylabel('Orientation Error Norm (deg)')
        axs[1,col].set_xlabel('Time (s)')
        for ax in axs[:,col]:ax.grid(alpha=.2,linewidth=.5);ax.set_ylim(bottom=0)
    axs[0,0].legend(frameon=False,ncol=3,fontsize=8)
    save(fig,folder,'fig_5_3_payload_tracking_supplement')
    execution=csv_rows(out/'tables/comparison_execution_metrics.csv')
    ex={(r['Phase'],r['Method']):r for r in execution}
    fig,axs=plt.subplots(1,3,figsize=(11,3.6),layout='constrained')
    for ax,key,label in zip(axs,('torque_rate_RMS_Nm_s','applied_torque_RMS_Nm','applied_torque_peak_Nm'),
                            ('Applied Torque-rate RMS (N·m/s)','Applied Torque RMS (N·m)','Applied Torque Peak (N·m)')):
        for j,method in enumerate(METHODS):
            values=[float(ex[(phase,method)][key]) if (phase,method) in ex else np.nan for phase in phases]
            ax.bar(np.arange(len(phases))+(j-1)*.23,values,.23,color=STYLE[method][0],label=method)
        ax.set_xticks(np.arange(len(phases)),list(phases));ax.set_ylabel(label);ax.set_ylim(bottom=0);ax.grid(axis='y',alpha=.2,linewidth=.5)
    axs[0].legend(frameon=False,fontsize=8)
    save(fig,folder,'fig_5_3_execution_cost_supplement')
    after=input_hashes(source)
    write(folder/'figure_data.json',dict(tradeoff=coordinates,**response_info,smoothing=False,
        caption=CAPTION,raw_plot_dt_s=.001,png_dpi=RESPONSE_DPI,input_SHA256_preserved=before==after))
    (folder/'CAPTIONS.md').write_text('Fig. 5.3(a). '+CAPTION+'\n\nFig. 5.3(b). Position, orientation, physical internal force and physical internal moment norms during the first four seconds of the selected phase. Curves use raw 1 kHz samples; displayed time is shifted to 0–4 s. Internal force/moment use the root mean square across the two arms.\n\nSupplement: payload position/orientation time histories and normalized applied-torque execution costs.\n')
    write(out/'audit/PLOT_INPUT_INTEGRITY.json',dict(passed=before==after,physics_steps=0))
    if before!=after:raise RuntimeError('Plotting modified input data')

if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--out',type=Path,required=True)
    plot(p.parse_args().out)
