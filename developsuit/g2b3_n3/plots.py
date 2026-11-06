"""Scientific plots of recorded samples; missing stages are explicitly marked."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .common import OUT,read,load,make_state
from .model import targets,CATEGORIES,make_original


def generate(raw,gates):
    folder=OUT/'figures';folder.mkdir(exist_ok=True)
    plt.rcParams.update({'figure.dpi':130,'axes.grid':True,'font.size':9})
    selected=raw.get('T1_FULL_CONTROL',raw.get('short',raw.get('static',raw.get('observer_takeover',{}))))

    def new(title,shape=(1,1),size=(10,4)):
        fig,axes=plt.subplots(*shape,figsize=size,squeeze=False);fig.suptitle(title)
        return fig,axes

    def save(fig,name):
        fig.tight_layout();fig.savefig(folder/(name+'.png'));plt.close(fig)

    def missing(ax,text='NOT RUN: prerequisite/safety gate stopped this stage'):
        ax.text(.5,.5,text,ha='center',va='center',transform=ax.transAxes,wrap=True)
        ax.set_axis_off()

    # Plot actual compiled mesh vertices at the certified grasp. Rendering
    # buffers are identical; color denotes collision participation only.
    fig,axes=new('Compiled gripper meshes: collision masks only',(1,2),(12,5))
    for col,(m,d,label) in enumerate(((*make_original(),'original: 21 collision geoms'),(*make_state(),'weld-only: same mesh, masks 0/0'))):
        ax=axes[0,col]
        for name in targets():
            gid=m.geom(name).id;mid=m.geom_dataid[gid];adr=m.mesh_vertadr[mid];count=m.mesh_vertnum[mid]
            vertices=m.mesh_vert[adr:adr+count];world=vertices@d.geom_xmat[gid].reshape(3,3).T+d.geom_xpos[gid]
            ax.scatter(world[::max(1,len(world)//250),0],world[::max(1,len(world)//250),1],s=1,
                color='tab:red' if m.geom_contype[gid] or m.geom_conaffinity[gid] else 'tab:green')
        ax.set(title=label,xlabel='world x [m]',ylabel='world y [m]');ax.set_aspect('equal')
    save(fig,'01_gripper_collision_geometry')

    fig,axes=new('Native contact pairs by category',(2,1),(11,6))
    for name,z in raw.items():
        if not len(z.get('time',[])):continue
        axes[0,0].plot(z['time'],z['contact_category_count'][:,0],label=name+' base-ground')
        axes[1,0].plot(z['time'],z['contact_category_count'][:,2:6].sum(axis=1),label=name+' payload/gripper')
    for ax in axes.ravel():ax.legend(fontsize=7);ax.set(xlabel='physical time [s]',ylabel='contact points')
    save(fig,'02_native_contact_timeline')

    fig,axes=new('Weld reactions and autonomous payload support',(2,1),(11,6))
    z=raw.get('static',{})
    if len(z.get('time',[])):
        axes[0,0].plot(z['time'],z['Physical_Common_truth'][:,2],label='sum weld Fz')
        axes[0,0].axhline(.25*9.81,color='k',ls='--',label='payload weight');axes[0,0].legend()
        axes[1,0].plot(z['time'],z['weld_constraint_residual'].reshape(len(z['time']),-1))
        axes[1,0].set(xlabel='physical time [s]',ylabel='weld residual')
    else:
        for ax in axes.ravel():missing(ax)
    save(fig,'03_weld_and_load_support')

    for part,slc,unit,index in [('Force',slice(0,3),'N',4),('Moment',slice(3,6),'N m',5)]:
        fig,axes=new('Observer '+part+' error: native same-solve comparison',(3,1),(11,7))
        for arm,ax in enumerate(axes.ravel()):
            for name,z in raw.items():
                if not len(z.get('time',[])):continue
                ax.plot(z['time'],np.linalg.norm(z['observer_weld_error'][:,arm,slc],axis=1),label=name)
            ax.set(xlabel='physical time [s]',ylabel=f'arm{arm+1} norm [{unit}]');ax.legend(fontsize=6)
        save(fig,f'{index:02d}_observer_{part.lower()}_error')

    fig,axes=new('First 100 ms: formal Observer and independent weld truth',(3,2),(12,8))
    z=raw.get('observer_takeover',{})
    for arm in range(3):
        for col,slc in enumerate((slice(0,3),slice(3,6))):
            ax=axes[arm,col]
            if len(z.get('time',[])):
                ax.plot(z['time']*1000,z['formal_contact_completed'][:,arm,slc]);ax.plot(z['time']*1000,z['ground_contact_crosscheck'][:,arm,slc],'--',alpha=.7)
                ax.set(xlabel='sample time [ms]',ylabel=f'arm{arm+1} '+('force [N]' if col==0 else 'moment [N m]'))
            else:missing(ax)
    save(fig,'06_takeover_100ms_measurement')

    for label,index in [('static',7),('short',8)]:
        z=raw.get(label,{})
        fig,axes=new(label+' payload tracking',(2,1),(11,6))
        if len(z.get('time',[])):
            axes[0,0].plot(z['time'],z['object_error'][:,:3]*1000);axes[0,0].set(ylabel='position error [mm]')
            axes[1,0].plot(z['time'],np.rad2deg(z['object_error'][:,3:]));axes[1,0].set(ylabel='rotation error [deg]',xlabel='physical time [s]')
        else:
            for ax in axes.ravel():missing(ax)
        save(fig,f'{index:02d}_{label}_tracking')

    z=selected
    fig,axes=new('Two independent six-dimensional Relative motion modes',(2,1),(11,6))
    for mode,ax in enumerate(axes.ravel()):
        if len(z.get('time',[])):
            ax.plot(z['task_time'],z['modal_error'][:,0,mode]);ax.set(xlabel='task time [s]',ylabel=f'mode{mode+1} position/rotation')
        else:missing(ax)
    save(fig,'09_relative_modes')

    fig,axes=new('LEGACY_EEF executed Common acceleration residual')
    ax=axes[0,0]
    for name,z in raw.items():
        if len(z.get('time',[])):ax.plot(z['task_time'],np.max(abs(z['actual_stitched_EEF_Common']),axis=1),label=name)
    ax.set(xlabel='task time [s]',ylabel='max absolute component');ax.legend(fontsize=7)
    save(fig,'10_ref1_EEF_Common')

    fig,axes=new('Three-way communication: 100 Hz epochs, 1 ms execution',(2,1),(11,6))
    for name,z in raw.items():
        if not len(z.get('time',[])):continue
        use=slice(0,min(100,len(z['time'])))
        axes[0,0].plot(z['tick'][use],z['communication_deliveries'][use],'.-',label=name)
        ages=z['packet_age_s'][use]
        axes[1,0].plot(z['tick'][use],(np.max(ages,axis=1) if ages.ndim>1 else ages)*1000,label=name)
    axes[0,0].set(ylabel='remote deliveries/tick');axes[1,0].set(xlabel='control tick',ylabel='packet age [ms]')
    for ax in axes.ravel():ax.legend(fontsize=6)
    save(fig,'11_communication_100Hz')

    from .common import hf_parameters
    p=hf_parameters();fig,axes=new('Continuous emitted virtual-reference interval limits',(2,1),(11,6))
    for name,z in raw.items():
        if not len(z.get('time',[])) or not z['reference_interval_velocity'].size:continue
        axes[0,0].plot(z['task_time'],np.max(z['reference_interval_position']/p.displacement,axis=(1,2)),label=name)
        axes[1,0].plot(z['task_time'],np.max(z['reference_interval_velocity']/p.velocity,axis=(1,2)),label=name)
    failure=gates.get('first_failure')
    if failure and 'REFERENCE_' in failure['error']:
        path=OUT/failure['segment']/'FIRST_FAILURE_PROPOSAL.npz'
        proposal=load(path)
        for ax,key,limit in ((axes[0,0],'reference_interval_position',p.displacement),(axes[1,0],'reference_interval_velocity',p.velocity)):
            ax.scatter([failure['task_time']],[np.max(proposal[key]/limit)],c='red',marker='x',label='rejected before apply')
    for ax in axes.ravel():ax.axhline(1,color='k',ls='--');ax.legend(fontsize=7);ax.set(xlabel='task time [s]',ylabel='limit ratio')
    save(fig,'12_reference_continuity')

    fig,axes=new('Cooperative task payload path: executed prefix only',(1,2),(12,5))
    task=raw.get('T1_FULL_CONTROL',{})
    if len(task.get('time',[])):
        axes[0,0].plot(task['desired_payload_pose'][:,1],task['desired_payload_pose'][:,2],label='desired')
        axes[0,0].plot(task['payload_pose'][:,1],task['payload_pose'][:,2],label='actual');axes[0,0].set(xlabel='world y [m]',ylabel='world z [m]');axes[0,0].legend()
        axes[0,1].plot(task['task_time'],np.linalg.norm(task['object_error'][:,:3],axis=1)*1e3)
        axes[0,1].axhline(3,color='k',ls='--');axes[0,1].set(xlabel='task time [s]',ylabel='position norm error [mm]')
    else:
        for ax in axes.ravel():missing(ax)
    save(fig,'13_cooperative_task_payload')

    fig,axes=new('Circle / Disturbance / Recovery: actual executed coverage',(1,3),(13,4))
    for ax,(phase,(lo,hi)) in zip(axes.ravel(),{'Circle':(17,25),'Disturbance':(26,32),'Recovery':(32,36)}.items()):
        mask=(task.get('task_time',np.array([]))>=lo)&(task.get('task_time',np.array([]))<hi)
        if mask.any():ax.plot(task['task_time'][mask],np.linalg.norm(task['object_error'][mask,:3],axis=1)*1e3);ax.set(title=phase,xlabel='task time [s]',ylabel='error [mm]')
        else:missing(ax,phase+' NOT REACHED')
    save(fig,'14_task_phase_errors')

    z=selected
    fig,axes=new('Physical Common wrench error: formal vs independent truth',(2,1),(11,6))
    for ax,slc,label in ((axes[0,0],slice(0,3),'force [N]'),(axes[1,0],slice(3,6),'moment [N m]')):
        if len(z.get('time',[])):
            ax.plot(z['task_time'],z['Physical_Common_error'][:,slc]);ax.plot(z['task_time'],z['Physical_Common_truth_error'][:,slc],'--');ax.set(xlabel='task time [s]',ylabel=label)
        else:missing(ax)
    save(fig,'15_physical_Common')

    fig,axes=new('Independent physical Internal per arm (18D projection)',(3,2),(12,8))
    for arm in range(3):
        for col,slc in enumerate((slice(0,3),slice(3,6))):
            ax=axes[arm,col]
            if len(z.get('time',[])):
                ax.plot(z['task_time'],z['Physical_Internal_truth18'][:,arm,slc]);ax.set(xlabel='task time [s]',ylabel=f'arm{arm+1} '+('force [N]' if col==0 else 'moment [N m]'))
            else:missing(ax)
    save(fig,'16_physical_Internal_per_arm')

    fig,axes=new('Whole Secondary effect: matched T0 / T1 required')
    ax=axes[0,0]
    if 'T0_PRIMARY_ONLY' in raw and 'T1_FULL_CONTROL' in raw:
        for name in ('T0_PRIMARY_ONLY','T1_FULL_CONTROL'):
            z=raw[name];weighted=z['Physical_Internal_truth18']*np.array([1,1,1,4.523821833545546,4.523821833545546,4.523821833545546])
            ax.plot(z['task_time'],.0005*np.cumsum(np.sum(weighted**2,axis=(1,2))),label=name)
        ax.legend();ax.set(xlabel='task time [s]',ylabel='cumulative JI18')
    else:missing(ax,'No complete matched T0/T1: Secondary benefit is not established')
    save(fig,'17_Secondary_effect')

    z=selected
    fig,axes=new('Actual actuator torque and torque rate',(3,2),(12,8))
    for arm in range(3):
        for col,key in enumerate(('applied_torque','torque_rate')):
            ax=axes[arm,col]
            if len(z.get('time',[])):
                ax.plot(z['task_time'],z[key][:,arm]);ax.set(xlabel='task time [s]',ylabel=f'arm{arm+1} '+('N m' if col==0 else 'N m/s'))
            else:missing(ax)
    save(fig,'18_torque_and_rate')

    fig,axes=new('Recorded safety and constraint status',(2,1),(11,6))
    for name,z in raw.items():
        if not len(z.get('time',[])):continue
        axes[0,0].plot(z['task_time'],z['warning_count'],label=name+' warnings')
        axes[1,0].plot(z['task_time'],np.max(abs(z['weld_constraint_residual']),axis=(1,2)),label=name+' weld residual')
    for ax in axes.ravel():ax.legend(fontsize=7);ax.set(xlabel='task time [s]')
    save(fig,'19_safety_constraints')
