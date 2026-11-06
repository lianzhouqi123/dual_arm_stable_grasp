"""Recorded-trajectory scientific figures, with explicit unrun-stage labels."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from developsuit.controllers.local_admittance_primitives import quintic
from .common import *


def generate(raw,gates):
    folder=OUT/'figures';folder.mkdir(exist_ok=True)
    plt.rcParams.update({'figure.dpi':130,'font.size':9,'axes.grid':True})
    selected=raw.get('T1_FULL_CONTROL',raw.get('transition17',raw.get('short',{})))
    def new(title,shape=(1,1),size=(11,4)):
        fig,axs=plt.subplots(*shape,figsize=size,squeeze=False);fig.suptitle(title);return fig,axs
    def save(fig,index,name):fig.tight_layout();fig.savefig(folder/f'{index:02d}_{name}.png');plt.close(fig)
    def missing(ax,text='NOT RUN / NOT REACHED: prerequisite qualification stopped'):
        ax.text(.5,.5,text,ha='center',va='center',transform=ax.transAxes,wrap=True);ax.set_axis_off()
    p=hf_parameters();old=load(OUT/'ORIGINAL_FAILURE_REPLAY.npz');same=load(OUT/'GOVERNOR_SAME_STATE_REPLAY.npz')
    s=np.linspace(0,1,1501);oldc=old['original_coefficients'];newc=quintic(*same['previous_local'][0],*same['local'][0],DT)[:,1]
    speed=lambda c:np.polynomial.polynomial.polyval(s,np.arange(1,6)*c[1:])/DT
    for index,overlay in ((1,False),(2,True)):
        fig,axs=new('17.080s: exact Arm1 REF1 Y quintic speed')
        ax=axs[0,0];ax.plot(s*DT*1000,speed(oldc)*1000,label='original: rejected')
        if overlay:ax.plot(s*DT*1000,speed(newc)*1000,label='governed: accepted')
        ax.axhline(p.velocity[1]*1000,color='k',ls='--',label='unchanged limit');ax.set(xlabel='within 1ms interval [ms]',ylabel='virtual reference speed [mm/s]');ax.legend()
        save(fig,index,'failure_speed' if not overlay else 'same_state_governed_speed')
    z=selected;t=z.get('task_time',np.array([]));mask=t>=17-1e-9
    fig,axs=new('Raw and governed Relative modal reference',(2,1),(11,6))
    for mode,ax in enumerate(axs.ravel()):
        if mask.any():
            ax.plot(t[mask],z['raw_modal_reference'][mask,0,mode]);ax.plot(t[mask],z['governed_modal_reference'][mask,0,mode],'--')
            ax.set(xlabel='task time [s]',ylabel=f'mode{mode+1} positions / rotations')
        else:missing(ax)
    save(fig,3,'modal_reference')
    fig,axs=new('Receiver agreement and packet epochs',(2,1),(11,6))
    for name,r in raw.items():
        axs[0,0].plot(r['task_time'],r['modal_receiver_disagreement'],label=name)
        axs[1,0].plot(r['task_time'],r['packet_age_s']*1000,label=name)
    for ax in axs.ravel():ax.legend(fontsize=7);ax.set(xlabel='task time [s]')
    axs[0,0].set_ylabel('max modal disagreement');axs[1,0].set_ylabel('packet age [ms]')
    save(fig,4,'receiver_and_packets')
    fig,axs=new('Governed EEF virtual-reference jets',(3,3),(13,9))
    for arm in range(3):
        for jet in range(3):
            ax=axs[arm,jet]
            if mask.any():ax.plot(t[mask],z['REF1_local_reference_jet'][mask,arm,jet]);ax.set(xlabel='task time [s]',ylabel=f'arm{arm+1} '+('position','velocity','acceleration')[jet])
            else:missing(ax)
    save(fig,5,'EEF_reference_jets')
    fig,axs=new('Governor activation and common scalar progress',(2,1),(11,6))
    if len(t):
        axs[0,0].step(t,z['governor_active'][:,0],where='post');axs[1,0].plot(t,z['governor_progress'][:,0])
    for ax in axs.ravel():ax.set(xlabel='task time [s]')
    axs[0,0].set_ylabel('active');axs[1,0].set_ylabel('lambda')
    save(fig,6,'activation_progress')
    fig,axs=new('Reference refresh-age budget (not a pure phase delay)')
    for name,r in raw.items():axs[0,0].plot(r['task_time'],r['governor_refresh_age_s'][:,0]*1000,label=name)
    axs[0,0].axhline(200,color='k',ls='--',label='pre-frozen 200ms budget');axs[0,0].legend();axs[0,0].set(xlabel='task time [s]',ylabel='exact-target refresh age [ms]')
    save(fig,7,'reference_age')
    fig,axs=new('LEGACY_EEF complete and stitched Common residual')
    for name,r in raw.items():
        axs[0,0].plot(r['task_time'],np.max(abs(r['actual_stitched_EEF_Common']),axis=1),label=name+' stitched')
    axs[0,0].legend(fontsize=7);axs[0,0].set(xlabel='task time [s]',ylabel='max absolute acceleration residual')
    save(fig,8,'EEF_Common_residual')
    fig,axs=new('Executed REF1 correction and RBF torque',(2,1),(11,6))
    if mask.any():
        axs[0,0].plot(t[mask],z['correction'][mask].reshape(mask.sum(),-1));axs[1,0].plot(t[mask],z['RBF_torque'][mask].reshape(mask.sum(),-1))
    for ax in axs.ravel():ax.set(xlabel='task time [s]')
    axs[0,0].set_ylabel('EEF acceleration correction');axs[1,0].set_ylabel('RBF torque [N m]')
    save(fig,9,'REF1_RBF_execution')
    for event,index in ((17.,10),(25.,11)):
        fig,axs=new(f'{event:g}s transition: actual physical coverage',(2,1),(11,6))
        use=(t>=event-1e-9)&(t<event+.501)
        if use.any():
            axs[0,0].plot(t[use],z['object_error'][use,:3]*1000);axs[0,0].set_ylabel('position error [mm]')
            axs[1,0].plot(t[use],np.rad2deg(z['object_error'][use,3:]));axs[1,0].set_ylabel('rotation error [deg]');axs[1,0].set_xlabel('task time [s]')
        else:
            for ax in axs.ravel():missing(ax)
        save(fig,index,f'transition_{event:g}s')
    fig,axs=new('Cooperative payload path: recorded prefix only',(1,2),(12,5))
    if len(t):
        axs[0,0].plot(z['desired_payload_pose'][:,1],z['desired_payload_pose'][:,2],label='desired');axs[0,0].plot(z['payload_pose'][:,1],z['payload_pose'][:,2],label='actual');axs[0,0].legend();axs[0,0].set(xlabel='y [m]',ylabel='z [m]')
        axs[0,1].plot(t,np.linalg.norm(z['object_error'][:,:3],axis=1)*1000);axs[0,1].set(xlabel='task time [s]',ylabel='position norm error [mm]')
    save(fig,12,'payload_trajectory')
    fig,axs=new('Physical Common error: Observer / independent weld truth',(2,1),(11,6))
    for ax,slc,unit in ((axs[0,0],slice(0,3),'N'),(axs[1,0],slice(3,6),'N m')):
        if len(t):ax.plot(t,z['Physical_Common_error'][:,slc]);ax.plot(t,z['Physical_Common_truth_error'][:,slc],'--');ax.set(xlabel='task time [s]',ylabel=unit)
    save(fig,13,'physical_Common')
    fig,axs=new('Independent physical Internal Force / Moment per arm',(3,2),(12,8))
    for arm in range(3):
        for col,slc in enumerate((slice(0,3),slice(3,6))):
            if len(t):axs[arm,col].plot(t,z['Physical_Internal_truth18'][:,arm,slc]);axs[arm,col].set(xlabel='task time [s]',ylabel=f'arm{arm+1} '+('N' if col==0 else 'N m'))
    save(fig,14,'physical_Internal')
    fig,axs=new('Actual torque and torque-rate',(3,2),(12,8))
    for arm in range(3):
        for col,key in enumerate(('applied_torque','torque_rate')):
            if len(t):axs[arm,col].plot(t,z[key][:,arm]);axs[arm,col].set(xlabel='task time [s]',ylabel=f'arm{arm+1} '+('N m' if col==0 else 'N m/s'))
    save(fig,15,'torque_and_rate')
    fig,axs=new('T0 / T1 whole-Secondary comparison')
    if all(name in raw for name in ('T0_PRIMARY_ONLY','T1_FULL_CONTROL')):
        for name in ('T0_PRIMARY_ONLY','T1_FULL_CONTROL'):
            r=raw[name];F=r['Physical_Internal_truth18']*np.array([1,1,1,WEIGHT,WEIGHT,WEIGHT]);axs[0,0].plot(r['task_time'],.5*DT*np.cumsum(np.sum(F**2,axis=(1,2))),label=name)
        axs[0,0].legend()
    else:missing(axs[0,0],'NOT RUN: full T1 prerequisite incomplete; no matched Secondary benefit estimate')
    save(fig,16,'matched_comparison')
    fig,axs=new('All emitted virtual-reference intervals and physical safety',(3,1),(11,8))
    for name,r in raw.items():
        if r['reference_interval_position'].size:
            axs[0,0].plot(r['task_time'],np.max(r['reference_interval_position']/p.displacement,axis=(1,2)),label=name)
            axs[1,0].plot(r['task_time'],np.max(r['reference_interval_velocity']/p.velocity,axis=(1,2)),label=name)
        axs[2,0].plot(r['task_time'],r['warning_count'],label=name)
    for ax in axs.ravel():ax.legend(fontsize=7);ax.set(xlabel='task time [s]')
    axs[0,0].axhline(1,color='k',ls='--');axs[1,0].axhline(1,color='k',ls='--');axs[2,0].set_ylabel('solver warnings')
    save(fig,17,'safety_constraints')
    fig,axs=new('Fixed-goal convergence: generic n, asymmetric kinematics',(2,1),(11,6))
    data=load(OUT/'OFFLINE_REFERENCE_PROGRESS.npz')
    for n in (2,3,4):
        tt=data[f'n{n}_tick'];e=np.linalg.norm((data[f'n{n}_raw'][:,0]-data[f'n{n}_governed'][:,0]).reshape(len(tt),-1),axis=1)
        axs[0,0].plot(tt,e,label=f'n={n}');axs[1,0].plot(tt,data[f'n{n}_progress'],label=f'n={n}')
    for ax in axs.ravel():ax.legend();ax.set(xlabel='1ms software ticks')
    axs[0,0].set_ylabel('reference position error');axs[1,0].set_ylabel('lambda')
    save(fig,18,'offline_convergence')
    if (OUT/'REAL_REJECTION_CAUSAL_AUDIT.json').exists():
        info=read('REAL_REJECTION_CAUSAL_AUDIT.json');options=info['four_fixed_diagnostic_options'];fig,axs=new('17.187s rejection: four fixed diagnostic options (no physics)')
        names=list(options);values=[(options[name]['position_ratio']-1)*1e6 for name in names]
        axs[0,0].bar(names,values)
        if min(values)>0:axs[0,0].set_yscale('log')
        axs[0,0].set(ylabel='position limit exceedance [parts per million]');axs[0,0].tick_params(axis='x',rotation=15)
        save(fig,19,'new_position_infeasibility')
