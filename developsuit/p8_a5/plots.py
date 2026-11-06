"""The requested scientific time curves from physical runs only."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .run import CONFIGS,STATES
from developsuit.p8_a3.run import W,FORCE,MOMENT

COLORS=dict(zip(CONFIGS,('#333333','#2878b5','#75b5dc','#d06b20','#2a9855','#9755a5','#c84b4b')))


def save(fig,folder,name):
    fig.savefig(folder/(name+'.png'),dpi=160);fig.savefig(folder/(name+'.pdf'));plt.close(fig)


def plots(out,arrays,values,summaries):
    dest=out/'figures';dest.mkdir(exist_ok=True)
    fig,ax=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
    for col,state in enumerate(STATES):
        for n in CONFIGS:
            z=arrays[state+'/'+n]
            if not len(z.get('time',[])):continue
            ji=np.cumsum(.0005*np.sum((z['F_I_weld']*W)**2,axis=1))
            ax[col].plot(np.arange(len(ji))*.001,ji,label=n,color=COLORS[n])
        ax[col].set_title(state);ax[col].set_xlabel('Time in window (s)');ax[col].set_ylabel('Cumulative full12D JI');ax[col].grid(alpha=.2);ax[col].legend(ncol=2,frameon=False)
    save(fig,dest,'cumulative_JI')
    for state in STATES:
        fig,ax=plt.subplots(2,3,figsize=(13,6.5),constrained_layout=True)
        for n in CONFIGS:
            z=arrays[state+'/'+n]
            if not len(z.get('time',[])):continue
            for k,a in enumerate(ax.flat):
                scale=1e3 if k<3 else 180/np.pi
                a.plot(np.arange(len(z['time']))*.001,z['object_error'][:,k]*scale,color=COLORS[n],label=n,lw=1)
                a.set_ylabel(('xyz'[k]+' error (mm)') if k<3 else ('r'+'xyz'[k-3]+' error (deg)'));a.grid(alpha=.2)
        ax[0,0].legend(ncol=2,frameon=False);fig.suptitle(state+' payload six-dimensional tracking')
        save(fig,dest,state+'_pose_error')
    for kind,signals in (
        ('internal_force_moment',('force','moment')),
        ('requested_applied_torque',('requested','applied')),
        ('A_admittance_execution',('virtual_a','execution_a')),
        ('D_common_relative',('raw_common','remaining_common')),
        ('E_reaching_disagreement',('filtered','disagreement'))):
        fig,ax=plt.subplots(2,2,figsize=(12,7),constrained_layout=True)
        chosen=list(CONFIGS) if kind.startswith(('internal','requested')) else ['H0','A1','A2'] if kind.startswith('A_') else ['D1'] if kind.startswith('D_') else ['H0','E1','E2']
        for col,state in enumerate(STATES):
            for n in chosen:
                z=arrays[state+'/'+n];N=len(z.get('time',[]))
                if not N:continue
                t=np.arange(N)*.001
                if kind=='internal_force_moment':data=(np.linalg.norm(z['F_I_weld'][:,FORCE],axis=1),np.linalg.norm(z['F_I_weld'][:,MOMENT],axis=1));labels=('Force 6D norm (N)','Moment 6D norm (Nm)')
                elif kind=='requested_applied_torque':data=(np.max(abs(z['tau_requested']),axis=1),np.max(abs(z['tau_actual']),axis=1));labels=('Requested peak component (Nm)','Applied peak component (Nm)')
                elif kind=='A_admittance_execution':data=(np.linalg.norm(z['hf_acceleration'][:,:,3:].reshape(N,-1),axis=1),np.linalg.norm(z['exec_reference_acceleration_correction'][:,:,3:].reshape(N,-1),axis=1));labels=('Virtual angular a (rad/s2)','Execution angular correction (rad/s2)')
                elif kind=='D_common_relative':data=(np.linalg.norm(z['exec_D_raw_jet'][:, :,0,3:].mean(axis=1),axis=1),np.linalg.norm(z['exec_D_relative_jet'][:,:,0,3:].mean(axis=1),axis=1));labels=('Raw Common rotation log (rad)','Remaining current Common log (rad)')
                else:
                    data=(np.linalg.norm(z['exec_reaching_used_body'][:,:,3:].reshape(N,-1),axis=1),np.linalg.norm(z['exec_reaching_disagreement_after'][:,3:],axis=1));labels=('Used reaching at shared COM (rad/s2)','Executed disagreement (rad/s2)')
                    if n=='E1':
                        ax[0,col].plot(t,np.linalg.norm(z['exec_reaching_body'][:,:,3:].reshape(N,-1),axis=1),color=COLORS[n],ls='--',lw=.8,label='E1 before')
                        ax[1,col].plot(t,np.linalg.norm(z['exec_reaching_disagreement_before'][:,3:],axis=1),color=COLORS[n],ls='--',lw=.8,label='E1 before')
                for row in range(2):ax[row,col].plot(t,data[row],label=n,color=COLORS[n],lw=1);ax[row,col].set_ylabel(labels[row]);ax[row,col].grid(alpha=.2);ax[row,col].set_xlabel('Time (s)')
            ax[0,col].set_title(state);ax[0,col].legend(ncol=2,frameon=False)
        save(fig,dest,kind)
    fig,ax=plt.subplots(4,2,figsize=(12,11),constrained_layout=True)
    for col,state in enumerate(STATES):
        for n in CONFIGS:
            z=arrays[state+'/'+n];N=len(z.get('time',[]))
            if not N:continue
            for row,(key,label) in enumerate((('exec_P','Primary NTSMC operation'),('exec_nominal_self','Nominal self inertia'),
                                              ('exec_admittance_tau_self','Admittance inertia increment'),('exec_rbf_tau_E','RBF execution'))):
                signal=np.linalg.norm(z[key].reshape(N,12),axis=1)
                ax[row,col].plot(np.arange(N)*.001,signal,color=COLORS[n],label=n,lw=.8)
                ax[row,col].set_ylabel(label+' 12D norm (Nm)');ax[row,col].grid(alpha=.2)
        ax[0,col].set_title(state);ax[0,col].legend(ncol=4,frameon=False,fontsize=8)
        ax[-1,col].set_xlabel('Time (s)')
    save(fig,dest,'execution_components')
