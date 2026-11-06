"""Standalone scientific figures, with all five modes and native histories."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from developsuit.p8_a3.run import W
from .run import STATES
from .control import CONFIGS


def plots(out,long,ports):
    folder=out/'figures';folder.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':9,'axes.grid':True,'grid.alpha':.2})
    colors=dict(zip(CONFIGS,('black','C0','C1','C2','C3')))
    names={'V0':'G1-only native','V1':'FULL native (A6)','V2_NATIVE':'ZERO-reference native'}
    native_colors={'V0':'black','V1':'C0','V2_NATIVE':'C1'}
    def save(fig,name):
        fig.tight_layout();fig.savefig(folder/(name+'.png'),dpi=150);fig.savefig(folder/(name+'.pdf'));plt.close(fig)
    def phase(ax):
        for a,b,col in ((17,25,'C0'),(26,32,'C1'),(32,36,'C2')):ax.axvspan(a,b,color=col,alpha=.04)
    fig,ax=plt.subplots(figsize=(11,3.8))
    for name,z in long.items():
        if not len(z.get('time',[])):continue
        cost=np.cumsum(.0005*np.sum((z['F_I_est']*W)**2,axis=1))
        ax.plot(z['time'],cost,label=names[name],color=native_colors[name],lw=1)
    phase(ax);ax.legend();ax.set(xlabel='Original task time [s]',ylabel='Cumulative full-12D Observer JI');save(fig,'full36_cumulative_JI')
    fig,axes=plt.subplots(1,2,figsize=(11,3.6))
    for ax,state in zip(axes,STATES):
        for name in CONFIGS:
            z=ports.get(state+'/'+name)
            if z is None or not len(z.get('time',[])):continue
            ax.plot(z['time'],np.cumsum(.0005*np.sum((z['F_I_est']*W)**2,axis=1)),label=name,color=colors[name])
        ax.set(title=state,xlabel='Task time [s]',ylabel='Cumulative full-12D Observer JI');ax.legend()
    save(fig,'port_cumulative_JI')
    fig,axes=plt.subplots(2,2,figsize=(11,6))
    for j,state in enumerate(STATES):
        h=ports.get(state+'/V0')
        if h is None:continue
        base_JI=.0005*np.sum((h['F_I_est']*W)**2);base_rate=np.sqrt(np.mean(h['torque_rate_actual']**2))
        js=[];rates=[]
        for name in CONFIGS:
            z=ports[state+'/'+name]
            js.append(100*(.0005*np.sum((z['F_I_est']*W)**2)/base_JI-1))
            rates.append(100*(np.sqrt(np.mean(z['torque_rate_actual']**2))/base_rate-1))
        axes[0,j].bar(list(CONFIGS),js,color=[colors[n] for n in CONFIGS]);axes[1,j].bar(list(CONFIGS),rates,color=[colors[n] for n in CONFIGS])
        axes[0,j].set(title=state,ylabel='JI change vs V0 [%]');axes[1,j].set_ylabel('Torque-rate RMS change [%]')
        for ax in axes[:,j]:ax.axhline(0,color='gray',lw=.7)
    save(fig,'port_JI_and_cost_changes')
    fig,axes=plt.subplots(3,2,figsize=(11,8))
    for name,z in long.items():
        if not len(z.get('time',[])):continue
        for k in range(6):
            ax=axes[k%3,k//3];ax.plot(z['time'],z['object_error'][:,k]*(1000 if k<3 else 180/np.pi),label=names[name],color=native_colors[name],lw=.8)
            ax.set_ylabel('xyz'[k%3]+(' [mm]' if k<3 else ' [deg]'));ax.set_xlabel('Task time [s]')
    for ax in axes.flat:phase(ax)
    axes[0,0].legend();save(fig,'native_payload_six_axis_error')
    fig,axes=plt.subplots(3,2,figsize=(11,8))
    for j,state in enumerate(STATES):
        for name in ('V1','V2','V3','V4'):
            z=ports[state+'/'+name];t=z['time']
            axes[0,j].plot(t,1000*np.linalg.norm(z['exec_REF_relative_reference_jet'][:,0,3:],axis=1),label=name,color=colors[name])
            axes[1,j].plot(t,np.linalg.norm(z['exec_REF_relative_feedback'][:,3:],axis=1),color=colors[name])
            tau=z['exec_tau_self']-z['exec_nominal_self']
            axes[2,j].plot(t,np.sqrt(np.mean(tau*tau,axis=(1,2))),color=colors[name])
        axes[0,j].set_title(state);axes[0,j].legend()
        for ax,label in zip(axes[:,j],('Relative rotational reference [mrad]','Relative angular feedback [rad/s²]','Interface self torque RMS [Nm]')):ax.set_ylabel(label);ax.set_xlabel('Task time [s]')
    save(fig,'reference_feedback_execution')
    fig,axes=plt.subplots(2,1,figsize=(11,6))
    for name,z in long.items():
        axes[0].plot(z['time'],np.sqrt(np.mean(z['tau_actual']**2,axis=1)),label=names[name],color=native_colors[name],lw=.8)
        axes[1].plot(z['time'],np.sqrt(np.mean(z['torque_rate_actual']**2,axis=1)),color=native_colors[name],lw=.8)
    axes[0].set_ylabel('Joint torque RMS [Nm]');axes[1].set_ylabel('Joint torque-rate RMS [Nm/s]')
    axes[1].set_yscale('symlog',linthresh=10);axes[0].legend()
    for ax in axes:phase(ax);ax.set_xlabel('Task time [s]')
    save(fig,'native_torque_and_rate')
