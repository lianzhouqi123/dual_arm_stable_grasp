"""Scientific figures for the actual finite joint experiment."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from developsuit.p8_a3.run import W
from .run import STATES


def plots(out,results,native,held):
    folder=out/'figures';folder.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':9,'axes.grid':True,'grid.alpha':.2})
    def save(fig,name):
        fig.tight_layout();fig.savefig(folder/(name+'.png'),dpi=150);fig.savefig(folder/(name+'.pdf'));plt.close(fig)
    labels=list(results);idx=np.arange(len(labels))
    fig,axes=plt.subplots(2,1,figsize=(11,6))
    axes[0].bar(labels,[results[n]['L'] for n in labels],color=['C0' if n.startswith('C') and int(n[1:])<9 else 'C1' for n in labels])
    axes[0].axhline(1,color='black',ls='--',lw=.8);axes[0].set_ylabel('Equal-scene normalized JI objective L')
    for state,label,color,shift in zip(STATES,('Circle','Disturbance'),('C0','C1'),(-.18,.18)):
        axes[1].bar(idx+shift,[100*(results[n]['states'][state]['ratio']-1) for n in labels],width=.36,label=label,color=color)
    axes[1].set_xticks(idx,labels);axes[1].set_ylabel('Full-12D JI change vs C0 [%]');axes[1].legend();save(fig,'joint_objective')
    factor=json.loads((out/'ROUND1_FACTORIAL.json').read_text())
    if factor.get('complete'):
        terms=list(factor['effects']);x=np.arange(len(terms));fig,ax=plt.subplots(figsize=(11,4))
        for shift,label,color in ((-.25,'L','black'),(0,'circle_18s','C0'),(.25,'disturbance_28s','C1')):
            ax.bar(x+shift,[100*factor['effects'][t][label]['effect_high_minus_low'] for t in terms],width=.25,label=label,color=color)
        ax.set_xticks(x,terms);ax.set_ylabel('Factorial contrast effect [percentage points]');ax.axhline(0,color='gray',lw=.7);ax.legend();save(fig,'factorial_effects')
    fig,axes=plt.subplots(2,2,figsize=(11,6))
    for j,state in enumerate(STATES):
        b=results['C0']['states'][state]['metrics']
        for k,(key,title) in enumerate((('internal_force_RMS_N','Internal force RMS'),('internal_moment_RMS_Nm','Internal moment RMS'))):
            axes[k,j].bar(labels,[100*(results[n]['states'][state]['metrics'][key]/b[key]-1) for n in labels])
            axes[k,j].set_ylabel(title+' change [%]');axes[k,j].tick_params(axis='x',rotation=45)
        axes[0,j].set_title(state)
    save(fig,'force_moment_changes')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,state in zip(axes,STATES):
        b=results['C0']['states'][state]['mechanism']['relative_reference_rotation_RMS_rad']
        for name,v in results.items():
            p=v['states'][state];ax.scatter(p['mechanism']['relative_reference_rotation_RMS_rad']/b,p['ratio'],s=30)
            ax.annotate(name,(p['mechanism']['relative_reference_rotation_RMS_rad']/b,p['ratio']),fontsize=7,xytext=(2,2),textcoords='offset points')
        ax.set(title=state,xlabel='Relative rotational reference RMS / C0',ylabel='Physical full12D JI / C0')
    save(fig,'reference_vs_physical_JI')
    for data,title,name in ((native,'Nominal disturbance','full36_cumulative_JI'),(held,'Held-out sine amplitude x1.25','heldout_cumulative_JI')):
        if not data:continue
        fig,ax=plt.subplots(figsize=(11,3.7))
        for method,z in data.items():
            ax.plot(z['time'],np.cumsum(.0005*np.sum((z['F_I_est']*W)**2,axis=1)),label=method,lw=1)
        ax.set(title=title,xlabel='Original task time [s]',ylabel='Cumulative full-12D Observer JI');ax.legend();save(fig,name)
    if native:
        fig,axes=plt.subplots(3,2,figsize=(11,8))
        for method,z in native.items():
            for k in range(6):
                ax=axes[k%3,k//3];ax.plot(z['time'],z['object_error'][:,k]*(1000 if k<3 else 180/np.pi),label=method,lw=.8)
                ax.set_ylabel('xyz'[k%3]+(' [mm]' if k<3 else ' [deg]'));ax.set_xlabel('Task time [s]')
        axes[0,0].legend();save(fig,'native_six_axis_tracking')
