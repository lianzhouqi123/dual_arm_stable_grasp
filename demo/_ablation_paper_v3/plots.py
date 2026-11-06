"""Two publication figures; consume only current RAW-derived data, no physics."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import *
from .evaluate import load


def plot(out):
 rows=read(out/'audit/RECOMPUTED_METRICS.json')['main']
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.linewidth':.8,'lines.linewidth':1.,'pdf.fonttype':42,'ps.fonttype':42,'path.simplify':False})
 fig,axes=plt.subplots(2,2,figsize=(9,6.8));bar_manifest=[]
 for i,(phase,component,key,unit) in enumerate([(p,c,k,u) for p in WINDOWS for c,k,u in [('Force','internal_force_rms_N','N'),('Moment','internal_moment_rms_Nm','N·m')]]):
  ax=axes.flat[i]; by={r['method']:r for r in rows if r['phase']==phase}
  heights=[by[g].get(key) if by[g]['complete_window'] else np.nan for g in GROUPS]
  bars=ax.bar(list(GROUPS),heights,color=list(COLORS.values()),width=.65,edgecolor='white',linewidth=.5)
  for bar,value in zip(bars,heights):
   if np.isfinite(value):ax.annotate(f'{value:.3f}',(bar.get_x()+bar.get_width()/2,value),xytext=(0,4),textcoords='offset points',ha='center',fontsize=8)
  upper=max([v for v in heights if np.isfinite(v)] or [1.])*1.22
  ax.set(ylim=(0,upper),ylabel=f'Internal {component.lower()} RMS ({unit})',title=f'({"abcd"[i]}) {phase} — Internal {component} RMS')
  ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
  bar_manifest.append(dict(phase=phase,component=component,unit=unit,methods=list(GROUPS),heights=[float(b.get_height()) for b in bars],zero_baseline=ax.get_ylim()[0]))
 fig.tight_layout(pad=1.7)
 for ext in ('pdf','png'):fig.savefig(out/f'fig_ablation_internal.{ext}',dpi=300,bbox_inches='tight')
 plt.close(fig)
 fig,axes=plt.subplots(2,1,figsize=(10,6.5));curve_manifest=[]
 for i,(phase,ax) in enumerate(zip(WINDOWS,axes)):
  z=load(out/'figures_data'/f'{phase.lower()}_position_timeseries.npz')
  for g in GROUPS:
   t=z[g+'_time'];y=z[g+'_position_error_mm'];line,=ax.plot(t,y,color=COLORS[g],label=g,lw=.9,ls='--' if g in ('B2','B3') else '-')
   curve_manifest.append(dict(phase=phase,method=g,samples=len(t),peak_mm=float(np.max(line.get_ydata())) if len(t) else None,
    data_sha256=sha(out/'figures_data'/f'{phase.lower()}_position_timeseries.npz'),unsmoothed=True,offset=0,linestyle=line.get_linestyle()))
  lo,hi=WINDOWS[phase];upper=max(float(np.max(z[g+'_position_error_mm'])) for g in GROUPS)*1.15
  if 3.<=upper:
   ax.axhline(3.,color='#555555',ls='--',lw=.8)
   ax.text(.99,3.05,'3 mm reference',transform=ax.get_yaxis_transform(),ha='right',va='bottom',fontsize=8,color='#555555')
  else:
   ax.text(.99,.96,'3 mm reference (above range)',transform=ax.transAxes,ha='right',va='top',fontsize=8,color='#555555')
  ax.set(xlim=(lo*.001,hi*.001),ylim=(0,upper),ylabel='Position error (mm)',xlabel='Time (s)',title=f'({"ab"[i]}) {phase}')
  ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.2)
 axes[0].legend(ncol=4,loc='upper left',fontsize=8)
 fig.tight_layout(pad=1.7)
 for ext in ('pdf','png'):fig.savefig(out/f'fig_ablation_position_tracking.{ext}',dpi=300,bbox_inches='tight')
 plt.close(fig)
 write(out/'audit/FIGURE_DATA_AUDIT.json',dict(bars=bar_manifest,curves=curve_manifest,
  colors=COLORS,group_order=list(GROUPS),png_dpi=300,pdf='vector bars, lines and text',
  internal_caption='Comparison of physical internal force and moment RMS values among the four ablation configurations during circular tracking and stochastic disturbance.'))
 print('Two paper figures generated as vector PDF and 300 dpi PNG',flush=True)
