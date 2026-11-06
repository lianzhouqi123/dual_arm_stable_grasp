"""Publication-independent diagnostic figures from real recorded physics."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .shared_audit import OUT


def finish(fig,path):
    for ax in fig.axes:ax.grid(alpha=.25)
    fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)


def main():
    figures=OUT/'shared_audit/figures';figures.mkdir(exist_ok=True)
    fig,axes=plt.subplots(4,2,figsize=(12,12),sharex=True)
    for col,state in enumerate(['S1','S2']):
        for variant,label in [('NEW_OFF','OFF: same new lower'),('NEW_ON','ON: Eq19 + new lower')]:
            z=dict(np.load(OUT/'carriero/short_windows'/state/variant/'trajectory.npz'));t=(z['time']-z['time'][0])*1000;f=z['F_I_phys'].reshape(-1,2,6)
            axes[0,col].plot(t,np.linalg.norm(z['object_error'][:,:3],axis=1)*1000,label=label)
            axes[1,col].plot(t,np.linalg.norm(f[:,:,:3].reshape(-1,6),axis=1))
            axes[2,col].plot(t,np.linalg.norm(f[:,:,3:].reshape(-1,6),axis=1))
            axes[3,col].plot(t,abs(z['tau_applied']).max(axis=1))
        axes[0,col].set_title(state+': same initial mechanics, 1000 real1ms steps');axes[0,col].legend(fontsize=8)
        axes[0,col].axhline(3,color='grey',ls='--');axes[3,col].set_xlabel('Elapsed physical time [ms]')
    for row,label in enumerate(['Position error [mm]','Physical Internal force norm [N]','Physical Internal moment norm [Nm]','Applied joint torque peak [Nm]']):axes[row,0].set_ylabel(label)
    finish(fig,figures/'carriero_new_on_off_1s.png')
    z=dict(np.load(OUT/'carriero/continuous/from_zero/NEW_ON/trajectory.npz'));pre=dict(np.load(OUT/'carriero/continuous/from_zero/NEW_ON/pregrasp.npz'))
    t=z['time'];fig,axes=plt.subplots(5,1,figsize=(11,12),sharex=True);f=z['F_I_phys'].reshape(-1,2,6)
    axes[0].plot(pre['time'],pre['object_pose'][:,2],color='C0',alpha=.7,label='original pregrasp')
    axes[0].plot(t,z['object_pose'][:,2],label='actual payload');axes[0].plot(t,z['desired_pose'][:,2],'--',label='unchanged task')
    axes[0].set_ylabel('Payload z [m]');axes[0].legend()
    axes[1].plot(t,np.linalg.norm(z['object_error'][:,:3],axis=1)*1000);axes[1].axhline(3,color='grey',ls='--');axes[1].set_ylabel('Position error [mm]')
    axes[2].plot(t,np.linalg.norm(f[:,:,:3].reshape(-1,6),axis=1),label='force [N]');axes[2].plot(t,np.linalg.norm(f[:,:,3:].reshape(-1,6),axis=1),label='moment [Nm]');axes[2].legend();axes[2].set_ylabel('Physical Internal')
    axes[3].plot(t,abs(z['tau_applied']).max(axis=1));axes[3].set_ylabel('Applied torque peak [Nm]')
    axes[4].plot(t,z['support_normal_N']);axes[4].set_ylabel('Support normal [N]');axes[4].set_xlabel('Original task time [s]')
    for ax in axes:
        ax.axvline(8.5,color='black',ls=':');ax.axvline(10.5,color='grey',ls=':');ax.set_xlim(0,17)
    axes[0].set_title('Carriero: original0s pregrasp, independent control8.5s to17s; no resets')
    finish(fig,figures/'carriero_continuous_to17s.png')
    fig,axes=plt.subplots(4,2,figsize=(12,12),sharex=True)
    for col,state in enumerate(['S1','S2']):
        for variant,label in [('CHEN-NATIVE-EVENT','native event'),('CHEN-EVENT-OPEN-DIAGNOSTIC','open diagnostic'),('CHEN-MOTION-ONLY-DIAGNOSTIC','open motion-only')]:
            z=dict(np.load(OUT/'chen/short_windows/C3'/f'{state}_{variant}'/'closed_loop.npz'));t=(z['time']-z['time'][0])*1000;f=z['F_I_phys'].reshape(-1,2,6)
            axes[0,col].plot(t,np.linalg.norm(z['object_error'][:,:3],axis=1)*1000,label=label)
            axes[1,col].plot(t,np.linalg.norm(f[:,:,:3].reshape(-1,6),axis=1))
            axes[2,col].plot(t,np.rad2deg(np.linalg.norm(z['object_error'][:,3:],axis=1)))
            axes[3,col].plot(t,np.linalg.norm(z['applied_rate'],axis=1))
        axes[0,col].set_title(state+': printed DOB, unchanged C3 parameters');axes[0,col].legend(fontsize=8)
        axes[3,col].set_xlabel('Elapsed physical time [ms]');axes[3,col].set_yscale('symlog',linthresh=.1)
    for row,label in enumerate(['Payload position error [mm]','Physical Internal force norm [N]','Payload orientation error [deg]','Applied torque-rate norm [Nm/s]']):axes[row,0].set_ylabel(label)
    finish(fig,figures/'chen_native_open_motion_matched.png')
    fig,axes=plt.subplots(3,2,figsize=(12,9),sharex=True)
    for col,state in enumerate(['S1','S2']):
        path=OUT/'chen/short_windows/C3';n=dict(np.load(path/f'{state}_CHEN-NATIVE-EVENT/closed_loop.npz'))
        a=dict(np.load(path/f'{state}_CHEN-EVENT-OPEN-DIAGNOSTIC/closed_loop.npz'));b=dict(np.load(path/f'{state}_CHEN-MOTION-ONLY-DIAGNOSTIC/closed_loop.npz'));t=(n['time']-n['time'][0])*1000
        norm=lambda x:np.linalg.norm(x,axis=1)
        axes[0,col].plot(t,n['event_threshold'][:,0],label='native pre-update threshold')
        axes[0,col].plot(t,norm(n['previous_held'][:,0]-n['tau_request'][:,0]),label='native ||held-request||')
        axes[0,col].plot(t,norm(n['tau_internal'][:,0]),label='native computed ||tauI||');axes[0,col].legend(fontsize=7)
        axes[0,col].set_yscale('symlog',linthresh=.01)
        axes[1,col].plot(t,norm(a['tau_applied']-b['tau_applied']),label='open - open motion-only')
        axes[1,col].set_ylabel('Applied torque difference [Nm]')
        delta=(a['F_I_phys']-b['F_I_phys']).reshape(-1,2,6)
        axes[2,col].plot(t,norm(delta[:,:,:3].reshape(-1,6)),label='force difference [N]')
        axes[2,col].plot(t,norm(delta[:,:,3:].reshape(-1,6)),label='moment difference [Nm]');axes[2,col].legend(fontsize=8)
        axes[2,col].set_xlabel('Elapsed physical time [ms]');axes[0,col].set_title(state)
    axes[0,0].set_ylabel('Native trigger quantities [Nm]');axes[2,0].set_ylabel('Physical Internal difference')
    finish(fig,figures/'chen_event_gate_and_real_internal_increment.png')
    print('4 diagnostic figures generated')


if __name__=='__main__':main()
