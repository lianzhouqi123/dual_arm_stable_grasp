"""Saved scientific evidence and explicit NOT_RUN panels; never integrates."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import *


def run():
    folder=OUT/'figures';folder.mkdir(exist_ok=True);manifest=[]
    plt.rcParams.update({'font.size':9,'axes.grid':True,'grid.alpha':.25})
    static=load(OUT/'N3_STATIC_500MS.npz');short=load(OUT/'N3_SHORT_2S.npz')
    def save(fig,name,source,status='ACTUAL_SAVED_DATA'):
        fig.tight_layout();fig.savefig(folder/(name+'.png'),dpi=160);fig.savefig(folder/(name+'.pdf'));plt.close(fig)
        manifest.append(dict(file='figures/'+name+'.png',source=source,status=status))
    def unavailable(num,name,title):
        fig,ax=plt.subplots(figsize=(10,3));ax.axis('off')
        ax.text(.5,.74,title,ha='center',fontsize=15)
        ax.text(.5,.4,'NOT_RUN\nG5 mixed-contact Moment qualification failed\nNo task samples, no T0/T1 effect estimate',ha='center',va='center',fontsize=13,color='firebrick')
        save(fig,f'{num:02d}_{name}','GATE_RESULTS.json','NOT_RUN_INFORMATION_PANEL')
    fig,axes=plt.subplots(1,3,figsize=(14,5))
    for i,ax in enumerate(axes):
        ax.axis('off');ax.set_title(f'Independent robot {i+1}')
        text='Owned F/T + acceleration/rotation proxies\nG2A Observer; complete contact residual\nOriginal nonlinear HF (C13)\nTransition interface at declared boundaries\n100 Hz serialized reference/actual packets\nH3: two 6D Relative modes\nFinite COM-to-EEF transport\nLEGACY_EEF mean removal once\nPrimary + REF1 once -> original J# / M / RBF'
        ax.text(.5,.55,text,ha='center',va='center',linespacing=1.8,bbox=dict(boxstyle='round',facecolor=f'C{i}',alpha=.12))
    save(fig,'01_three_arm_architecture','frozen source + GATE_RESULTS.json','ARCHITECTURE')
    fig,axes=plt.subplots(2,3,figsize=(12,6));t=short['task_time']
    for j in range(3):
        axes[0,j].plot(t,short['desired_payload_pose'][:,j]*1000,label='desired')
        axes[0,j].plot(t,short['payload_pose'][:,j]*1000,label='actual');axes[0,j].set_ylabel('xyz'[j]+' [mm]')
        axes[1,j].plot(t,short['desired_payload_twist'][:,j]*1000);axes[1,j].set_ylabel('desired velocity [mm/s]')
    for ax in axes.flat:ax.set_xlabel('Probe task time [s]')
    axes[0,0].legend();save(fig,'02_primary_common_reference','N3_SHORT_2S.npz; low-speed probe, NOT full Circle')
    fig,axes=plt.subplots(2,2,figsize=(12,6))
    for mode in range(2):
        for j,sl,scale,unit in ((0,slice(0,3),1e6,'um'),(1,slice(3,6),1e3,'mrad')):
            axes[mode,j].plot(t,np.linalg.norm(short['modal_reference'][:,0,mode,sl],axis=1)*scale,label='reference')
            axes[mode,j].plot(t,np.linalg.norm(short['modal_actual'][:,0,mode,sl],axis=1)*scale,label='actual')
            axes[mode,j].set_ylabel(f'Mode{mode+1} norm [{unit}]');axes[mode,j].legend();axes[mode,j].set_xlabel('Probe task time [s]')
    save(fig,'03_two_independent_relative_modes','N3_SHORT_2S.npz; mode coordinates, not physical wrench')
    fig,axes=plt.subplots(2,3,figsize=(12,6))
    for arm in range(3):
        for j,sl,unit in ((0,slice(0,3),'m/s2'),(1,slice(3,6),'rad/s2')):
            axes[j,arm].plot(static['time'],np.linalg.norm(static['raw_EEF_correction'][:,arm,sl],axis=1),label='before EEF projection',lw=.7)
            axes[j,arm].plot(static['time'],np.linalg.norm(static['correction'][:,arm,sl],axis=1),label='owned applied correction',lw=.7)
            axes[j,arm].set_ylabel(f'Arm{arm+1} norm [{unit}]');axes[j,arm].set_xlabel('Physical time [s]')
    axes[0,0].legend(fontsize=7);save(fig,'04_EEF_before_after_projection','N3_STATIC_500MS.npz')
    fig,axes=plt.subplots(2,1,figsize=(11,6))
    for i,sl,unit in ((0,slice(0,3),'m/s2'),(1,slice(3,6),'rad/s2')):
        for key,label in (('full_coordinated_EEF_Common','full aligned18D'),('actual_stitched_EEF_Common','stitched3 owned outputs')):
            axes[i].semilogy(short['time'],np.maximum(np.max(abs(short[key][:,sl]),axis=1),1e-20),label=label,lw=.7)
        axes[i].axhline(1e-10,color='r',ls='--');axes[i].set_ylabel(f'component max [{unit}]');axes[i].legend();axes[i].set_xlabel('Physical time [s]')
    save(fig,'05_coordinated_and_owned_EEF_Common','N3_SHORT_2S.npz; measured software output stitching')
    comm=load(OUT/'static/COMMUNICATION.npz');fig,axes=plt.subplots(2,1,figsize=(12,6))
    for arm in range(3):
        for kind,marker in ((1,'|'),(2,'.')):
            mask=(comm['receiver']==arm)&(comm['kind']==kind)
            axes[0].scatter(comm['time_s'][mask],np.full(mask.sum(),arm)+.12*(kind-1),s=12,marker=marker,label=f'recv{arm+1} kind{kind}')
    axes[0].set_ylabel('receiver');axes[0].legend(ncol=3,fontsize=7)
    axes[1].plot(static['time'],static['packet_age_s']*1000);axes[1].set_ylabel('REF1 packet age [ms]')
    for ax in axes:ax.set_xlabel('Physical time [s]')
    save(fig,'06_actual_three_party_100Hz','static/COMMUNICATION.npz + N3_STATIC_500MS.npz')
    fig,axes=plt.subplots(2,3,figsize=(12,6))
    for arm in range(3):
        for j,sl,unit in ((0,slice(0,3),'N'),(1,slice(3,6),'Nm')):
            axes[j,arm].plot(short['time'],np.linalg.norm(short['formal_contact_feedback_used'][:,arm,sl],axis=1),label='feedback contact',lw=.7)
            axes[j,arm].plot(short['time'],np.linalg.norm(short['residual'][:,arm,sl],axis=1),label='complete residual',lw=.7)
            axes[j,arm].set_ylabel(f'Arm{arm+1} norm [{unit}]');axes[j,arm].set_xlabel('Physical time [s]')
    axes[0,0].legend(fontsize=7);save(fig,'07_contact_and_complete_residual','N3_SHORT_2S.npz; feedback sample1ms old')
    fig,axes=plt.subplots(2,3,figsize=(12,6))
    for arm in range(3):
        for j,sl,scale,unit in ((0,slice(0,3),1e6,'um'),(1,slice(3,6),1e3,'mrad')):
            for key,label in (('hf_raw_jet','raw HF ODE'),('hf_interface_reference_jet','emitted transition interface')):
                axes[j,arm].plot(static['time'],np.linalg.norm(static[key][:,arm,0,sl],axis=1)*scale,label=label,lw=.7)
            axes[j,arm].axvspan(0,.2,color='C1',alpha=.1);axes[j,arm].set_ylabel(f'Arm{arm+1} [{unit}]');axes[j,arm].set_xlabel('Physical time [s]')
    axes[0,0].legend(fontsize=7);save(fig,'08_original_HF_and_transition_reference','N3_STATIC_500MS.npz; original ODE replay max delta0')
    fig,axes=plt.subplots(3,1,figsize=(12,7))
    for arm,ax in enumerate(axes):
        ax.plot(short['time'],short['applied_torque'][:,arm],lw=.7);ax.set_ylabel(f'Arm{arm+1} torque [Nm]');ax.set_xlabel('Physical time [s]')
    save(fig,'09_unique_owned_joint_torques','N3_SHORT_2S.npz; actual actuator_force')
    fig,axes=plt.subplots(3,1,figsize=(12,8))
    axes[0].plot(static['time'],static['Physical_Common'][:,2],label='formal total contact Fz')
    axes[0].axhline(.25*9.81,color='k',ls='--',label='payload gravity2.4525N');axes[0].set_ylabel('total Fz [N]');axes[0].legend()
    axes[1].plot(static['time'],np.linalg.norm(static['object_error'][:,:3],axis=1)*1000);axes[1].set_ylabel('position error [mm]')
    axes[2].plot(static['time'],np.linalg.norm(static['payload_qfrc_applied'],axis=1),label='payload external generalized force')
    axes[2].plot(static['time'],static['support_contact_count'],label='external support contacts');axes[2].legend();axes[2].set_ylabel('zero support diagnostics')
    for ax in axes:ax.set_xlabel('Physical time [s]')
    save(fig,'10_actual_autonomous_static_load','N3_STATIC_500MS.npz; Force validated, mixed Moment has separate failed scope')
    fig=plt.figure(figsize=(8,6));ax=fig.add_subplot(111,projection='3d')
    anchor=short['desired_payload_pose'][0,:3]
    for key,label in (('desired_payload_pose','desired low-speed path'),('payload_pose','actual payload')):
        delta=(short[key][:,:3]-anchor)*1000;ax.plot(*delta.T,label=label)
    ax.set_xlabel('x [mm]');ax.set_ylabel('y [mm]');ax.set_zlabel('z [mm]');ax.legend()
    save(fig,'11_actual_two_second_motion','N3_SHORT_2S.npz; no full-task claim')
    unavailable(12,'full_task_payload_trajectory','Complete N3 grasp-phase task')
    unavailable(13,'Circle_tracking','Original Circle17–25s')
    unavailable(14,'Disturbance_response','Original disturbance26–32s')
    unavailable(15,'Recovery_error','Original Recovery32–36s')
    fig,axes=plt.subplots(2,3,figsize=(12,6))
    for arm in range(3):
        for j,sl,unit in ((0,slice(0,3),'N'),(1,slice(3,6),'Nm')):
            axes[j,arm].plot(short['time'],np.linalg.norm(short['Physical_Internal18'][:,arm,sl],axis=1),lw=.7)
            axes[j,arm].set_ylabel(f'Arm{arm+1} Internal norm [{unit}]');axes[j,arm].set_xlabel('Physical time [s]')
    save(fig,'16_no_contact_short_Internal_estimates','N3_SHORT_2S.npz;18D wrench vector, not12D Relative state')
    fig,axes=plt.subplots(2,1,figsize=(12,6))
    axes[0].plot(short['time'],short['Physical_Common_error'][:,:3],lw=.7);axes[0].set_ylabel('Physical Common Force error [N]')
    axes[1].plot(short['time'],short['Physical_Common_error'][:,3:],lw=.7);axes[1].set_ylabel('Physical Common Moment error [Nm]')
    for ax in axes:ax.set_xlabel('Physical time [s]')
    save(fig,'17_short_Physical_Common_error','N3_SHORT_2S.npz; canonical local0 Primary desired COM wrench')
    fig,axes=plt.subplots(2,2,figsize=(12,6))
    for arm in range(3):axes[0,0].plot(short['time'],np.sqrt(np.mean(short['torque_rate'][:,arm]**2,axis=1)),label=f'Arm{arm+1}',lw=.7)
    axes[0,0].set_ylabel('torque-rate component RMS [Nm/s]');axes[0,0].legend()
    axes[0,1].plot(short['time'],short['weld_active']);axes[0,1].set_ylabel('active grasp welds')
    axes[1,0].plot(short['time'],short['warning_count']);axes[1,0].set_ylabel('solver warning count')
    axes[1,1].plot(short['time'],np.max(abs(short['weld_constraint_residual']),axis=(1,2)));axes[1,1].set_ylabel('raw weld residual component max')
    for ax in axes.flat:ax.set_xlabel('Physical time [s]')
    save(fig,'18_torque_rate_and_solver_weld_safety','N3_SHORT_2S.npz; residual axis units retained in raw arrays')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,label in zip(axes,('STATIC','SHORT')):
        a=load(OUT/(label+'_REFERENCE_AUDIT.npz'));p=hf_parameters();e=a['realized_interval_extrema']
        ax.plot(a['task_time'],np.max(e[:,:,0]/p.displacement,axis=(1,2)),label='position ratio')
        ax.plot(a['task_time'],np.max(e[:,:,1]/p.velocity,axis=(1,2)),label='velocity ratio')
        ax.axhline(1,color='r',ls='--');ax.set_title(label+' actual intervals');ax.set_xlabel('Probe task time [s]');ax.set_ylabel('original limit ratio');ax.legend()
    save(fig,'19_realized_continuous_reference_bounds','STATIC/SHORT_REFERENCE_AUDIT.npz; every interval retained')
    unavailable(20,'T0_vs_T1_not_tested','N3 Primary-only versus full REF1 task')
    mixed=load(OUT/'STATIC_TOTAL_CONTACT_AUDIT.npz');fig,axes=plt.subplots(2,1,figsize=(12,7))
    axes[0].plot(mixed['time'],mixed['collision_count'].sum(axis=1),marker='o');axes[0].set_ylabel('actual finger/payload contacts')
    actual=np.max(abs(mixed['formal_minus_total'][:,:,3:]),axis=(1,2));pred=np.max(abs(mixed['predicted_mixed_contact_moment_bias']),axis=(1,2))
    axes[1].plot(mixed['time'],actual,'o-',label='formal Moment - total physical Moment')
    axes[1].plot(mixed['time'],pred,'x--',label='predicted (B-I) collision Moment');axes[1].set_ylabel('Moment component max [Nm]');axes[1].legend()
    for ax in axes:ax.set_xlabel('Original static probe sample time [s]')
    fig.suptitle('OFFLINE frozen-state reconstruction; no new physics; weld-only is incomplete during contacts')
    save(fig,'21_mixed_contact_Moment_failure','STATIC_TOTAL_CONTACT_AUDIT.npz; reconstructed counterexample, not exact original cached replay')
    write(OUT/'PLOT_MANIFEST.json',manifest);print(len(manifest),'figure families,5 explicit NOT_RUN panels',flush=True)


if __name__=='__main__':run()
