"""Numerical structure figures; blocked physical windows shown as unavailable."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from .common import *


def run():
    figdir=OUT/'figures';figdir.mkdir(exist_ok=True);manifest=[]
    plt.rcParams.update({'font.size':9,'savefig.dpi':160})
    def save(fig,name,source,status='NUMERICAL_ONLY'):
        fig.savefig(figdir/name);plt.close(fig);manifest.append(dict(file='figures/'+name,source=source,status=status))
    fig,ax=plt.subplots(figsize=(14,7),layout='constrained');ax.set_xlim(0,14);ax.set_ylim(0,7);ax.axis('off')
    boxes=[(0.2,4.6,2.4,1.1,'Local F/T + proxies\nG2A Observer per arm'),(3.1,4.6,2.5,1.1,'Owned +100Hz cached peers\nSO3 object fusion / Primary'),
        (6.2,4.6,2.4,1.1,'Desired contact + residual\nLocal6D HF each1ms'),(3.1,1.8,2.5,1.1,'Serialized100Hz round\n3 independent receivers'),
        (6.2,1.8,2.4,1.1,'Helmert H3: two6D modes\nSame REF1 P/D gains'),(9.1,1.8,2.5,1.1,'Zero Common at COM\nGeometric mapping to EEF'),
        (9.1,4.6,2.5,1.1,'Primary + REF1 once\nJ# / nominal inertia / RBF'),(11.8,4.6,2.0,1.1,'18 arm torque ports\nPhysical gate CLOSED')]
    for x,y,w,h,text in boxes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.06',facecolor='#eef3fb',edgecolor='#405778'));ax.text(x+w/2,y+h/2,text,ha='center',va='center')
    for start,end in [((2.6,5.15),(3.1,5.15)),((5.6,5.15),(6.2,5.15)),((8.6,5.15),(9.1,5.15)),((11.6,5.15),(11.8,5.15)),
                      ((7.4,4.6),(4.4,2.9)),((5.6,2.35),(6.2,2.35)),((8.6,2.35),(9.1,2.35)),((10.35,2.9),(10.35,4.6))]:
        ax.annotate('',xy=end,xytext=start,arrowprops=dict(arrowstyle='->',lw=1.5,color='#405778'))
    ax.text(7,.5,'Research candidate only: B1 n=2 behavior equivalence fails for the required COM projection.\nNo physical integration or support withdrawal was performed.',ha='center',color='#a23030',fontsize=12)
    save(fig,'01_control_architecture.png','source + GATE_RESULTS.json')
    a=load(OUT/'N3_PRIMARY_MAPPING.npz');fig,axs=plt.subplots(2,1,figsize=(10,7),layout='constrained',sharex=True)
    err=a['mapped']-a['expected']
    for i in range(3):
        axs[0].plot(np.max(abs(err[:,i,:3]),axis=1),'o-',label=f'Arm{i+1}')
        axs[1].plot(np.max(abs(err[:,i,3:]),axis=1),'o-',label=f'Arm{i+1}')
    axs[0].set_ylabel('COM -> EEF translation accel error m/s2');axs[1].set_ylabel('Angular accel error rad/s2');axs[0].legend();axs[1].set_xlabel('Frozen kinematic case')
    save(fig,'02_primary_rigid_transport.png','N3_PRIMARY_MAPPING.npz')
    fig,axs=plt.subplots(2,1,figsize=(10,7),layout='constrained',sharex=True)
    for expected,reconstructed,label in [('operation_expected','operation_reconstructed','operation'),('gravity_expected','gravity_reconstructed','gravity')]:
        d=a[reconstructed]-a[expected]
        axs[0].plot(np.max(abs(d[:,:3]),axis=1),'o-',label=label);axs[1].plot(np.max(abs(d[:,3:]),axis=1),'o-',label=label)
    axs[0].set_ylabel('Force reconstruction error N');axs[1].set_ylabel('Moment reconstruction error Nm');axs[0].legend();axs[1].set_xlabel('Frozen kinematic case')
    save(fig,'03_grasp_allocation_error.png','N3_PRIMARY_MAPPING.npz')
    comm=load(OUT/'N3_COMMUNICATION_TIMELINE.npz');t=comm['tick']*.001
    fig,axs=plt.subplots(2,2,figsize=(12,7),layout='constrained',sharex=True)
    for mode in range(2):
        for col,(part,scale,unit) in enumerate([(slice(0,3),1000,'mm'),(slice(3,6),1000,'mrad')]):
            ax=axs[mode,col]
            ref=comm['modal_ref'][:,0,0,mode,part]*scale;actual=comm['modal_actual'][:,0,0,mode,part]*scale
            ax.plot(t,np.linalg.norm(ref,axis=1),label='reference');ax.plot(t,np.linalg.norm(actual,axis=1),label='predicted actual')
            ax.set_ylabel(f'Mode{mode+1} norm {unit}');ax.grid(alpha=.2)
    axs[0,0].legend();fig.supxlabel('Logical coordination time s (software test, no plant)')
    save(fig,'04_two_relative_modes.png','N3_COMMUNICATION_TIMELINE.npz')
    fig,axs=plt.subplots(2,1,figsize=(11,7),layout='constrained',sharex=True)
    e=comm['modal_ref'][:,0,:2]-comm['modal_actual'][:,0]
    for mode in range(2):
        axs[0].plot(t,1000*np.linalg.norm(e[:,0,mode,:3],axis=1),label=f'Mode{mode+1} translation')
        axs[1].plot(t,1000*np.linalg.norm(e[:,0,mode,3:],axis=1),label=f'Mode{mode+1} rotation')
    axs[0].set_ylabel('Position error mm');axs[1].set_ylabel('Rotation error mrad');axs[0].legend();axs[1].legend();axs[1].set_xlabel('Logical coordination time s')
    save(fig,'05_REF1_reference_actual_error.png','N3_COMMUNICATION_TIMELINE.npz')
    old=load(OUT/'N2_COMMON_COUNTEREXAMPLE.npz');new=load(OUT/'N3_RELATIVE_MODE_TESTS.npz');fig,axs=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    axs[0].bar(np.arange(3)-.18,old['COM_mean'][:3],.36,label='original n2 EEF-mean rule')
    axs[0].bar(np.arange(3)+.18,np.max(abs(new['COM_mean'][:,:3]),axis=0),.36,label='candidate n3 COM rule')
    axs[0].set_xticks(range(3),['x','y','z']);axs[0].set_ylabel('Recovered COM translation acceleration m/s2');axs[0].legend(fontsize=7)
    axs[1].bar(range(12),np.max(abs(new['COM_mean']),axis=1));axs[1].set_ylabel('Candidate modal Common residual (floating precision)');axs[1].set_xlabel('Frozen reference case')
    fig.suptitle('Zero mean EEF acceleration does not imply zero Common motion at payload COM')
    save(fig,'06_Common_projection_counterexample.png','N2_COMMON_COUNTEREXAMPLE.npz + N3_RELATIVE_MODE_TESTS.npz')
    fig,axs=plt.subplots(2,1,figsize=(12,6),layout='constrained',sharex=True)
    deliveries=comm['remote_deliveries']
    for sender in range(3):
        rows=deliveries[(deliveries[:,1]==sender)&(deliveries[:,3]==2)]
        axs[0].scatter(rows[:,0]*.001,rows[:,2]+sender*.12,s=8,label=f'sender{sender}')
    for i in range(3):axs[1].plot(t,comm['age_s'][:,i]*1000,label=f'receiver{i}')
    axs[0].set_ylabel('Receiving robot ID');axs[0].legend(ncol=3);axs[1].set_ylabel('Packet age ms');axs[1].set_xlabel('Logical time s');axs[1].set_yticks([0,3,6,9])
    save(fig,'07_three_party_100Hz_timeline.png','N3_COMMUNICATION_TIMELINE.npz')
    ob=load(OUT/'N3_OBSERVER_OUTPUTS.npz');fig,axs=plt.subplots(2,1,figsize=(12,7),layout='constrained',sharex=True)
    for arm in range(3):
        axs[0].plot(np.linalg.norm(ob['estimate'][:,arm,:3],axis=1),lw=.65,label=f'Arm{arm+1}')
        axs[1].plot(np.linalg.norm(ob['estimate'][:,arm,3:],axis=1),lw=.65,label=f'Arm{arm+1}')
    axs[0].set_ylabel('Contact force norm N');axs[1].set_ylabel('Contact moment norm Nm');axs[0].legend();axs[1].set_xlabel('Original G2A physical sample index (replay only, not G2B closed-loop)')
    save(fig,'08_G2A_Observer_replay.png','N3_OBSERVER_OUTPUTS.npz')
    ex=load(OUT/'N3_EXECUTION_RECONSTRUCTION.npz');fig,ax=plt.subplots(figsize=(12,5),layout='constrained')
    for i,torque in enumerate(ex['torque_requested'].reshape(3,6)):ax.bar(np.arange(6)+(i-1)*.24,torque,.24,label=f'Arm{i+1}')
    ax.set_xticks(range(6),[f'Joint{k+1}' for k in range(6)]);ax.set_ylabel('Computed frozen-state torque Nm (not applied)');ax.legend()
    save(fig,'09_unified_frozen_execution_torque.png','N3_EXECUTION_RECONSTRUCTION.npz')
    for name,title in [('10_short_loop_payload_tracking.png','Payload tracking'),('11_short_loop_Physical_Internal.png','Physical Internal Force / Moment'),('12_short_loop_weld_and_safety.png','Weld and physical safety time histories')]:
        fig,ax=plt.subplots(figsize=(10,4),layout='constrained');ax.axis('off')
        ax.text(.5,.7,title,ha='center',fontsize=18);ax.text(.5,.42,'NOT RUN: mandatory B1 n=2 regression failed.\nNo500ms autonomous hold, no2s movement, no physical time series.',ha='center',va='center',fontsize=13,color='#a23030')
        ax.text(.5,.15,'No zero-valued substitute, fabricated RMS, or archived G2A trajectory is used here.',ha='center',fontsize=10)
        save(fig,name,'GATE_RESULTS.json',status='NOT_RUN_INFORMATION_PANEL')
    matched=json.loads((OUT/'N2_MATCHED_REPLAY.json').read_text());keys=['object_pose','primary_effort','desired_contact','residual','hf_x','relative_reference','REF1_correction','joint_acceleration','torque_requested']
    fig,ax=plt.subplots(figsize=(12,6),layout='constrained')
    for offset,policy,label in [(-.18,'legacy_eef','generic legacy-compatible control'),(.18,'com','required COM candidate')]:
        peaks=[max(stage[policy]['errors'][k] for stage in matched['results'].values()) for k in keys]
        ax.bar(np.arange(len(keys))+offset,np.maximum(peaks,1e-18),.36,label=label)
    ax.set_yscale('log');ax.axhline(1e-9,color='red',ls='--',label='predefined absolute boundary tolerance1e-9')
    ax.set_xticks(range(len(keys)),keys,rotation=25,ha='right');ax.set_ylabel('Per-boundary max absolute difference (each own units)');ax.legend(fontsize=8)
    save(fig,'13_n2_matched_boundary_differences.png','N2_MATCHED_REPLAY.json')
    write(OUT/'PLOT_MANIFEST.json',manifest);print('13figures saved, three explicitly NOT_RUN information panels',flush=True)


if __name__=='__main__':run()
