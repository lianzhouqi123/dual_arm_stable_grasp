"""Standalone scientific plots from the recorded physical runs only."""
from __future__ import annotations
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import OUT, ARCHIVE


def main():
    destination=OUT/'figures';destination.mkdir(exist_ok=True)
    ours=np.load(ARCHIVE/'closed_loop_timeseries.npz')
    liu=np.load(OUT/'closed_loop/L1_paper_scale/closed_loop.npz')
    fig,axes=plt.subplots(4,1,figsize=(11,10),sharex=True)
    for z,name,color in [(ours,'Ours-no-R1 archive','tab:blue'),(liu,'Liu L1 independent','tab:orange')]:
        mask=z['time']<32-1e-8;t=z['time'][mask];e=z['object_error'][mask];fi=z['F_I_phys'][mask].reshape(-1,2,6)
        axes[0].plot(t,np.linalg.norm(e[:,:3],axis=1)*1000,label=name,color=color,lw=.8)
        axes[1].plot(t,np.rad2deg(np.linalg.norm(e[:,3:],axis=1)),label=name,color=color,lw=.8)
        axes[2].plot(t,np.linalg.norm(fi[:,:,:3],axis=(1,2)),label=name,color=color,lw=.7)
        axes[3].plot(t,np.linalg.norm(fi[:,:,3:],axis=(1,2)),label=name,color=color,lw=.7)
    axes[0].axhline(3,color='gray',ls='--');axes[1].axhline(2,color='gray',ls='--')
    labels=['Position error norm (mm)','Orientation error norm (deg)','12D Internal force part (N)','12D Internal moment part (Nm)']
    for ax,label in zip(axes,labels):
        ax.set_ylabel(label);ax.axvspan(17,25,color='green',alpha=.05);ax.axvspan(26,32,color='red',alpha=.05);ax.grid(alpha=.2)
    axes[0].legend();axes[-1].set_xlabel('Original physical task time (s)');axes[-1].set_xlim(8.5,32)
    fig.suptitle('Matched qualification windows; no new formal 36 s comparison');fig.tight_layout()
    fig.savefig(destination/'tracking_internal_matched.png',dpi=160);plt.close(fig)

    fig,axes=plt.subplots(3,1,figsize=(11,8),sharex=True)
    axes[0].plot(liu['time'],liu['liu_correction'].reshape(-1,12),lw=.65)
    axes[0].set_ylabel('Liu correction (rad/s)')
    axes[1].plot(liu['time'],np.sqrt(np.mean(liu['servo_velocity_error']**2,axis=(1,2))),lw=.7)
    axes[1].set_ylabel('Velocity servo RMS (rad/s)')
    axes[2].plot(liu['time'],liu['communication_age_s']*1000,lw=.4)
    axes[2].set_ylabel('Received packet age (ms)');axes[2].set_xlabel('Task time (s)')
    for ax in axes:ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(destination/'liu_correction_servo_communication.png',dpi=160);plt.close(fig)

    fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True)
    axes[0].plot(liu['time'],liu['support_normal_N'],label='actual platform normal force')
    axes[0].plot(liu['time'],liu['payload_common_wrench_world'][:,2],label='arms total contact Fz',lw=.7)
    axes[0].axhline(.25*9.81,color='gray',ls='--',label='nominal weight 2.4525 N')
    axes[0].set_ylabel('Force (N)');axes[0].legend()
    axes[1].plot(liu['time'],liu['object_pose'][:,2],label='actual')
    axes[1].plot(liu['time'],liu['desired_pose'][:,2],ls='--',label='desired')
    axes[1].set_ylabel('Payload z (m)');axes[1].legend()
    axes[2].plot(liu['time'],liu['tau_applied'],lw=.5);axes[2].set_ylabel('Applied joint torque (Nm)')
    axes[2].set_xlabel('Task time (s)')
    for ax in axes:ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(destination/'liu_real_load_transfer_torque.png',dpi=160);plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True)
    for row,state in enumerate(('S1','S2')):
        for col,kind in enumerate(('L','Z')):
            z=np.load(OUT/'probes'/f'{state}_{kind}_zero.npz')
            for case,style in [('Tz_plus','-'),('Tz_minus','--')]:
                a=np.load(OUT/'probes'/f'{state}_{kind}_{case}.npz')
                y=((a['F_I_world'][:,5]-a['F_I_world'][:,11])-(z['F_I_world'][:,5]-z['F_I_world'][:,11]))/2
                axes[row,col].plot((a['time']-a['time'][0])*1000,y,style,label=case)
            axes[row,col].set_title(f'{state}: {"velocity interface" if kind=="L" else "torque interface"}')
            axes[row,col].set_ylabel('Matched Internal Tz delta (Nm)');axes[row,col].grid(alpha=.2)
            for x in (10,50,250):axes[row,col].axvline(x,color='gray',lw=.5,ls=':')
            axes[row,col].legend()
    for ax in axes[-1]:ax.set_xlabel('Physical time after snapshot (ms)')
    fig.tight_layout();fig.savefig(destination/'stage_A_matched_Tz.png',dpi=160);plt.close(fig)

    fig,axes=plt.subplots(3,3,figsize=(13,9))
    for col,name in enumerate(('Z1_paper','Z2_sampled_bandwidth','Z3_inertia_coordinates')):
        folder=OUT/'closed_loop'/name;z=np.load(folder/'closed_loop.npz');r=json.loads((folder/'run_result.json').read_text())
        t=(z['time']-8.5)*1000
        axes[0,col].plot(t,np.max(abs(z['tau_applied']),axis=1),label='applied peak')
        axes[0,col].axhline(80,color='red',ls='--',label='hard bound')
        rejected=float(np.max(abs(np.array(r['failure']['proposed_tau']))))
        axes[0,col].text(.02,.95,f'rejected next request: {rejected:.2f} Nm',transform=axes[0,col].transAxes,va='top',fontsize=8)
        axes[0,col].set_title(name);axes[0,col].set_ylabel('Joint torque (Nm)')
        axes[1,col].plot(t,z['zeng_tank']);axes[1,col].axhline(1,color='gray',ls=':');axes[1,col].axhline(10,color='gray',ls=':')
        axes[1,col].set_ylabel('Virtual tank energy');axes[1,col].set_ylim(.5,10.5)
        axes[2,col].plot(t,np.linalg.norm(z['F_I_phys'].reshape(-1,2,6)[:,:,:3],axis=(1,2)),label='Physical force')
        axes[2,col].set_ylabel('Physical Internal force (N)');axes[2,col].set_xlabel('Elapsed after 8.5 s takeover (ms)')
    for ax in axes.flat:ax.grid(alpha=.2)
    fig.suptitle('Zeng: all three physical attempts retained; no continuation after safety stop')
    fig.tight_layout();fig.savefig(destination/'zeng_all_safety_terminated_attempts.png',dpi=160);plt.close(fig)


if __name__=='__main__':main()
