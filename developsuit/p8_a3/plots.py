"""Standalone scientific figures from archived raw data; no simulation."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .run import STATES, CONFIGS, W, DT


def make_plots(out):
    out=Path(out);dest=out/'figures';dest.mkdir(exist_ok=True)
    colors={'B0':'#2873b5','H0':'#d06b20'}
    fig,axes=plt.subplots(2,2,figsize=(12,7.6),constrained_layout=True)
    fig2,ax2=plt.subplots(2,2,figsize=(12,7.6),constrained_layout=True)
    for col,state in enumerate(STATES):
        for config in CONFIGS:
            on=dict(np.load(out/'causal'/state/f'{config}_ON'/'RAW.npz'))
            off=dict(np.load(out/'causal'/state/f'{config}_OFF'/'RAW.npz'))
            ion=.5*DT*(on['F_I_weld']*W)**2
            ioff=.5*DT*(off['F_I_weld']*W)**2
            denom=np.cumsum(np.sum(ioff,axis=1))
            benefit=100*np.cumsum(np.sum(ioff-ion,axis=1))/denom
            time_ms=np.arange(len(benefit))
            axes[0,col].plot(time_ms,benefit,label=config,color=colors[config])
            dji=100*np.sum(ion-ioff,axis=0)/np.sum(ioff)
            x=np.arange(12)+(-.19 if config=='B0' else .19)
            axes[1,col].bar(x,dji,width=.36,label=config,color=colors[config])
            port=on['audit_delta_tau_total']
            norm=np.linalg.norm(port.reshape(len(port),12),axis=1)
            ax2[0,col].plot(time_ms,norm,label=config,color=colors[config],lw=1)
            dp=(on['audit_primary_P']-off['audit_primary_P']+
                on['audit_tau_self_off']-off['audit_tau_self_off'])
            proj=np.sum(dp*port,axis=(1,2))/np.maximum(norm,1e-30)
            ax2[1,col].plot(time_ms,proj,label=config,color=colors[config],lw=1)
        title='Circle, 18 s' if col==0 else 'Disturbance, 28 s'
        axes[0,col].set_title(title);ax2[0,col].set_title(title)
        axes[0,col].set_ylabel('Cumulative 12D JI reduction (%)')
        axes[0,col].set_xlabel('Elapsed control time (ms)')
        axes[1,col].set_ylabel('Component cost change / full OFF JI (%)')
        axes[1,col].set_xticks(np.arange(12))
        axes[1,col].set_xticklabels([f'{a}:{v}' for a in ('L','R') for v in ('Fx','Fy','Fz','Tx','Ty','Tz')],rotation=50)
        ax2[0,col].set_ylabel('Same-state port torque, 12D norm (Nm)')
        ax2[1,col].set_ylabel('P + nominal self response along port (Nm)')
        for row in range(2):
            for group in (axes,ax2):
                group[row,col].axhline(0,color='#777777',lw=.6)
                group[row,col].grid(alpha=.2,axis='y')
                group[row,col].legend(frameon=False)
            ax2[row,col].set_xlabel('Elapsed control time (ms)')
    fig.suptitle('Matched ON/OFF physical Internal response (500 ms; frozen control)')
    fig2.suptitle('Shadow request authority and causal Primary response (correlation only)')
    for f,name in ((fig,'causal_response'),(fig2,'execution_and_primary')):
        f.savefig(dest/f'{name}.png',dpi=180)
        f.savefig(dest/f'{name}.pdf')
        plt.close(f)
