"""Paper figures from the new formal CSV and raw data; no embedded scores."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analysis.ch5_3_independent_metrics import (METHODS,PHASES,METRICS,csv_rows,load,derived,write,input_hashes)

STYLE={'Proposed':('#153e75','o'),'Liu':('#db781b','s'),'Carriero':('#287b50','^')}
CAPTION='Tracking–internal-wrench trade-offs of the compared control methods under stochastic base disturbances.'

def save(fig,folder,name):
    fig.savefig(folder/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(folder/(name+'.png'),dpi=400,bbox_inches='tight')
    plt.close(fig)

def plot(out, *, source=None):
    out=Path(out);source=Path(source) if source is not None else out;before=input_hashes(source);folder=out/'figures';folder.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'axes.labelsize':10,
        'axes.titlesize':10,'legend.fontsize':9,'lines.linewidth':1.0,'axes.linewidth':.7,
        'pdf.fonttype':42,'ps.fonttype':42,'xtick.direction':'in','ytick.direction':'in'})
    rows=csv_rows(out/'tables/comparison_phase_metrics.csv');table={(r['Phase'],r['Method']):r for r in rows}
    fig,axs=plt.subplots(1,2,figsize=(9.2,3.6),layout='constrained');coordinates={'force':{},'moment':{}}
    for ax,key,metric,title in zip(axs,('force','moment'),METRICS[4:6],('(a) Internal force','(b) Internal moment')):
        for method in METHODS:
            row=table[('Disturbance',method)]
            if row[metric]=='N/A':continue
            color,marker=STYLE[method];x=float(row[METRICS[0]]);y=float(row[metric])
            points=ax.scatter([x],[y],s=65,c=color,marker=marker,label=method,zorder=3,edgecolors='white',linewidths=.6)
            coordinates[key][method]=np.asarray(points.get_offsets())[0].tolist()
        ax.set(xlabel='Payload Position RMS (mm)',ylabel='Physical Internal '+('Force RMS (N)' if key=='force' else 'Moment RMS (N·m)'),title=title)
        ax.set_xlim(left=0);ax.set_ylim(bottom=0);ax.margins(.18);ax.grid(alpha=.2,linewidth=.5)
    axs[0].legend(loc='best',frameon=False)
    save(fig,folder,'fig_5_3_tracking_internal_tradeoff')
    fig,axs=plt.subplots(3,1,figsize=(9.2,7.0),sharex=True,layout='constrained');data={};response_counts={}
    for method in METHODS:
        path=source/f'raw/{method}_raw.npz'
        if not path.exists():continue
        z=load(path);d=derived(z);data[method]=(z,d)
        idx=z['global_index'];mask=(idx>=26000)&(idx<32000)
        response_counts[method]=int(mask.sum())
        for ax,y in zip(axs,(d['position_mm'],d['force'],d['moment'])):
            ax.plot(idx[mask]*.001,y[mask],color=STYLE[method][0],label=method,linewidth=.8,alpha=.9)
    labels=['Payload Position Error\nNorm (mm)','Physical Internal Force\nNorm (N)','Physical Internal Moment\nNorm (N·m)']
    for ax,label,letter in zip(axs,labels,('(a)','(b)','(c)')):
        ax.set_ylabel(label);ax.set_title(letter,loc='left',pad=4)
        ax.set_ylim(bottom=0);ax.grid(alpha=.2,linewidth=.5)
    axs[0].legend(ncol=3,loc='upper left',frameon=False)
    axs[-1].set(xlabel='Time (s)',xlim=(26,32))
    save(fig,folder,'fig_5_3_disturbance_response')
    fig,axs=plt.subplots(2,2,figsize=(10,5.8),layout='constrained')
    for col,(phase,(lo,hi)) in enumerate(PHASES.items()):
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
            values=[float(ex[(phase,method)][key]) if (phase,method) in ex else np.nan for phase in PHASES]
            ax.bar(np.arange(2)+(j-1)*.23,values,.23,color=STYLE[method][0],label=method)
        ax.set_xticks(np.arange(2),list(PHASES));ax.set_ylabel(label);ax.set_ylim(bottom=0);ax.grid(axis='y',alpha=.2,linewidth=.5)
    axs[0].legend(frameon=False,fontsize=8)
    save(fig,folder,'fig_5_3_execution_cost_supplement')
    after=input_hashes(source)
    write(folder/'figure_data.json',dict(tradeoff=coordinates,response_samples=min(response_counts.values()) if response_counts else 0,
        response_samples_per_method=response_counts,smoothing=False,
        caption=CAPTION,raw_plot_dt_s=.001,png_dpi=400,input_SHA256_preserved=before==after))
    (folder/'CAPTIONS.md').write_text('Fig. 5.3(a). '+CAPTION+'\n\nFig. 5.3(b). Payload tracking and physical internal-wrench responses under stochastic base disturbances. Curves show raw 1 kHz data; instantaneous force/moment use the root mean square across the two arms.\n\nSupplement: payload position/orientation time histories and normalized applied-torque execution costs.\n')
    write(out/'audit/PLOT_INPUT_INTEGRITY.json',dict(passed=before==after,physics_steps=0))
    if before!=after:raise RuntimeError('Plotting modified input data')

if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--out',type=Path,required=True)
    plot(p.parse_args().out)
