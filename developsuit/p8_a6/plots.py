"""Compact scientific figures, PNG plus standalone PDF."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from developsuit.p8_a3.run import W,FORCE,MOMENT
from .run import STATES,CONFIGS


def plots(out,arrays):
    folder=out/'figures';folder.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':9,'axes.grid':True,'grid.alpha':.2})
    colors=dict(zip(CONFIGS,('black','C1','C0','C2')))
    def save(fig,name):
        fig.tight_layout();fig.savefig(folder/(name+'.png'),dpi=160);fig.savefig(folder/(name+'.pdf'));plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,3.6))
    for ax,state in zip(axes,STATES):
        for name in CONFIGS:
            z=arrays[state+'/'+name]
            if not len(z.get('time',[])):continue
            cost=np.cumsum(.0005*np.sum((z['F_I_est']*W)**2,axis=1))
            ax.plot(z['time'],cost,label=name,color=colors[name])
        ax.set(title=state,xlabel='Task time [s]',ylabel='Cumulative full-12D Observer JI');ax.legend()
    save(fig,'cumulative_JI')
    fig,axes=plt.subplots(3,2,figsize=(11,8))
    for j,state in enumerate(STATES):
        for name in CONFIGS:
            z=arrays[state+'/'+name];t=z.get('time',[])
            if not len(t):continue
            fi=z['F_I_est'];axes[0,j].plot(t,np.sqrt(np.mean(fi[:,FORCE]**2,axis=1)),label=name,color=colors[name])
            axes[1,j].plot(t,np.sqrt(np.mean(fi[:,MOMENT]**2,axis=1)),color=colors[name])
            axes[2,j].plot(t,np.sqrt(np.mean(z['torque_rate_actual']**2,axis=1)),color=colors[name])
        axes[0,j].set_title(state);axes[0,j].legend()
        for ax,label in zip(axes[:,j],('Internal force RMS [N]','Internal moment RMS [Nm]','Joint torque-rate RMS [Nm/s]')):ax.set_ylabel(label);ax.set_xlabel('Task time [s]')
    save(fig,'internal_and_execution_cost')
    for state in STATES:
        fig,axes=plt.subplots(3,2,figsize=(11,7))
        for name in CONFIGS:
            z=arrays[state+'/'+name];t=z.get('time',[])
            if not len(t):continue
            for k,ax in enumerate(axes.T.flat):
                value=z['object_error'][:,k]*(1000 if k<3 else 180/np.pi)
                ax.plot(t,value,label=name,color=colors[name]);ax.set_ylabel(('xyz'[k%3])+(' [mm]' if k<3 else ' [deg]'));ax.set_xlabel('Task time [s]')
        axes[0,0].legend();fig.suptitle(state+' — six-axis payload error');save(fig,state+'_pose_error')
    fig,axes=plt.subplots(4,2,figsize=(11,9))
    for j,state in enumerate(STATES):
        for name in CONFIGS:
            z=arrays[state+'/'+name];t=z.get('time',[])
            if not len(t):continue
            for k,key in enumerate(('exec_P','exec_tau_self','exec_admittance_tau_self','exec_rbf_tau_E')):
                axes[k,j].plot(t,np.sqrt(np.mean(z[key]**2,axis=(1,2))),label=name,color=colors[name])
        axes[0,j].set_title(state);axes[0,j].legend()
        for ax,label in zip(axes[:,j],('Primary wrench torque','Executed self inertia','Admittance/interface torque','RBF torque')):ax.set_ylabel(label+' RMS [Nm]');ax.set_xlabel('Task time [s]')
    save(fig,'torque_components')
    fig,axes=plt.subplots(3,2,figsize=(11,7))
    for j,state in enumerate(STATES):
        for name in ('H0','G1'):
            z=arrays[state+'/'+name];t=z.get('time',[])
            if not len(t):continue
            for k in range(3):axes[k,j].plot(t,z['exec_mapping_error_executed'][:,0,k],label=name,color=colors[name])
        axes[0,j].set_title(state);axes[0,j].legend()
        for k,ax in enumerate(axes[:,j]):ax.set_ylabel('COM→EEF '+ 'xyz'[k]+' error [m/s²]');ax.set_xlabel('Task time [s]')
    save(fig,'COM_mapping_error')
