import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import OUT


def save(fig,path):
    for ax in fig.axes:ax.grid(alpha=.25)
    fig.tight_layout();fig.savefig(path,dpi=150,bbox_inches='tight');plt.close(fig)


def main():
    folder=OUT/'figures';folder.mkdir(exist_ok=True)
    data={(s,m):dict(np.load(OUT/f'short_windows/{s}/{m}/trajectory.npz')) for s in ['S1','S2'] for m in ['C0','C1','C3']}
    labels={'C0':'C0 CLIK+PID','C1':'C1 Internal','C3':'C3 printed Eq22 DIAGNOSTIC'}
    fig,axes=plt.subplots(2,2,figsize=(13,7),sharex=True)
    for col,s in enumerate(['S1','S2']):
        for m in ['C0','C1','C3']:
            z=data[s,m];t=np.arange(len(z['time']))*.001
            axes[0,col].plot(t,np.linalg.norm(z['object_error'][:,:3],axis=1)*1000,label=labels[m])
            axes[1,col].plot(t,np.rad2deg(np.linalg.norm(z['object_error'][:,3:],axis=1)))
        axes[0,col].set_title(s+' same suspended mechanical state');axes[0,col].legend(fontsize=8)
        axes[0,col].set_ylabel('Payload position error [mm]');axes[1,col].set_ylabel('Orientation error [deg]');axes[1,col].set_xlabel('Elapsed time [s]')
    save(fig,folder/'01_payload_errors.png')
    for number,s in enumerate(['S1','S2'],2):
        fig,axes=plt.subplots(4,3,figsize=(15,12),sharex=True)
        for j,ax in enumerate(axes.ravel()):
            for m in ['C0','C1','C3']:
                z=data[s,m];ax.plot(np.arange(len(z['time']))*.001,z['F_I_phys'][:,j],label=labels[m],lw=.9)
            ax.set_ylabel(f'Arm{j//6+1} '+['Fx [N]','Fy [N]','Fz [N]','Tx [Nm]','Ty [Nm]','Tz [Nm]'][j%6])
            if j>=9:ax.set_xlabel('Elapsed time [s]')
        axes[0,0].legend(fontsize=7);fig.suptitle(s+': complete12D formal Physical Internal (C3 is source diagnostic)',y=1.01)
        save(fig,folder/f'{number:02d}_{s}_complete12D_Internal.png')
    fig,axes=plt.subplots(3,2,figsize=(13,10),sharex=True)
    for col,s in enumerate(['S1','S2']):
        for m in ['C1','C3']:
            z=data[s,m];t=np.arange(len(z['time']))*.001
            axes[0,col].plot(t,np.linalg.norm(z['external_displacement'],axis=1)*1000,label=labels[m])
            axes[1,col].plot(t,np.linalg.norm(z['internal_displacement'],axis=2).max(axis=1)*1000)
            axes[2,col].plot(t,np.rad2deg(np.linalg.norm(z['internal_rotation_displacement'],axis=2).max(axis=1)))
        axes[0,col].set_title(s);axes[0,col].legend(fontsize=7)
        axes[0,col].set_ylabel('External reference offset [mm]');axes[1,col].set_ylabel('Internal EEF offset peak [mm]');axes[2,col].set_ylabel('Internal EEF rotation peak [deg]');axes[2,col].set_xlabel('Elapsed time [s]')
    save(fig,folder/'04_impedance_reference_states.png')
    fig,axes=plt.subplots(3,2,figsize=(13,10),sharex=True)
    for col,s in enumerate(['S1','S2']):
        for m in ['C0','C1','C3']:
            z=data[s,m];t=np.arange(len(z['time']))*.001
            axes[0,col].plot(t,abs(z['tau_applied']).max(axis=1),label=labels[m])
            axes[1,col].plot(t,np.sqrt(np.mean(z['applied_rate']**2,axis=1)))
            axes[2,col].plot(t,abs(z['clik_ddq']).max(axis=(1,2)))
        axes[0,col].set_title(s);axes[0,col].legend(fontsize=7)
        axes[0,col].set_ylabel('Applied joint |torque| peak [Nm]');axes[1,col].set_ylabel('12joint torque-rate RMS [Nm/s]');axes[1,col].set_yscale('symlog',linthresh=1.)
        axes[2,col].set_ylabel('CLIK |qdd reference| peak [rad/s2]');axes[2,col].set_xlabel('Elapsed time [s]')
    save(fig,folder/'05_actual_torque_rate_and_CLIK_acceleration.png')
    fig,axes=plt.subplots(2,2,figsize=(13,7),sharex=True)
    for col,s in enumerate(['S1','S2']):
        for m in ['C0','C1','C3']:
            z=data[s,m];t=np.arange(len(z['time']))*.001
            axes[0,col].plot(t,abs(z['pid_tau_integral']).max(axis=(1,2)),label=labels[m])
            axes[1,col].plot(t,z['payload_common_wrench_world'][:,2])
        axes[0,col].set_title(s);axes[0,col].legend(fontsize=7);axes[0,col].set_ylabel('PID integral torque peak [Nm]')
        axes[1,col].axhline(.25*9.81,ls='--',color='black',lw=.8,label='weight');axes[1,col].set_ylabel('Actual contact Common Fz [N]');axes[1,col].set_xlabel('Elapsed time [s]')
    save(fig,folder/'06_PID_integral_and_actual_load.png')
    print('Six figures generated; C3 explicitly diagnostic')


if __name__=='__main__':main()
