"""Standalone scientific figures; numerical gates never consume pixels."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import *


def main():
    folder=OUT/'figures';folder.mkdir(exist_ok=True);manifest=[]
    plt.rcParams.update({'font.size':9,'savefig.dpi':160})
    def save(fig,name,source):
        fig.savefig(folder/name);plt.close(fig);manifest.append(dict(file='figures/'+name,source=source))
    a=load(OUT/'G1_REPLAY_COMPARISON.npz')
    fig,axs=plt.subplots(3,1,figsize=(9,8),sharex=True,layout='constrained')
    for axis,ax in enumerate(axs):
        for kind,label,style in [('existing_kernel_estimate','legacy', 'o-'),('physical_weld_reference','physical oracle','x--')]:
            ax.plot(a['v1_time']*1000,a['v1_'+kind][:,0,axis+3]*1000,style,label=label)
        ax.set_ylabel(AXES[axis+3]+' mNm');ax.grid(alpha=.25)
    axs[0].legend();axs[-1].set_xlabel('G1-v1 archived time ms');fig.suptitle('Exact reproduction: arm1 torque sign reversal (no new physics)')
    save(fig,'01_G1_arm1_moment_sign.png','G1_REPLAY_COMPARISON.npz')
    raw=load(OUT/'FORMAL_OBSERVER_REPLAY.npz');delta=raw['formal_replay']-raw['oracle_at_eef'];index=np.arange(len(delta))
    for offset,title,name,unit in [(0,'Force','02_three_arm_force_errors.png','N'),(3,'Moment','03_three_arm_moment_errors.png','Nm')]:
        fig,axs=plt.subplots(3,3,figsize=(13,8),sharex=True,layout='constrained')
        for arm in range(3):
            for axis in range(3):
                ax=axs[arm,axis];ax.plot(index,delta[:,arm,axis+offset],lw=.6)
                ax.set_title(f'Arm{arm+1} {AXES[axis+offset]} error {unit}');ax.grid(alpha=.25)
        for ax in axs[-1]:ax.set_xlabel('Archive sample index (independent trials)')
        fig.suptitle(f'{title}: formal measurement minus independent physical weld oracle')
        save(fig,name,'FORMAL_OBSERVER_REPLAY.npz')
    odd=load(OUT/'ODD_RESPONSES.npz')
    fig,axs=plt.subplots(3,6,figsize=(19,8),layout='constrained',sharex=True)
    for arm in range(3):
        for axis in range(6):
            ax=axs[arm,axis]
            for sign,color in [(1,'tab:blue'),(-1,'tab:orange')]:
                probe=load(OUT/'cases'/f'yaw0_{AXES[axis]}_{"pos" if sign>0 else "neg"}'/'EVALUATED.npz')
                ax.plot(np.arange(150),probe['oracle_at_eef'][:,arm,axis],color=color,label='oracle +/-' if sign==1 else None,lw=1.3)
                ax.plot(np.arange(150),probe['formal_replay'][:,arm,axis],color='black',ls='--',lw=.7,label='formal' if sign==1 else None)
            ax.set_title(f'Arm{arm+1} {AXES[axis]} ({"N" if axis<3 else "Nm"})');ax.grid(alpha=.2)
    axs[0,0].legend(fontsize=7);fig.supxlabel('Time in each independent probe ms');fig.suptitle('Physical per-arm redistribution: all six positive/negative payload-COM probes')
    save(fig,'04_six_axis_positive_negative.png','cases/yaw0_*/EVALUATED.npz')
    inv=json.loads((OUT/'FRAME_INVARIANCE.json').read_text());recs=inv['records']
    variants=('original','payload_q_minus','eef_site_gauge_arm2','swapped_sites','permuted_registry')
    ys=[(yaw,v) for yaw in (0,37,112) for v in variants]
    fig,axs=plt.subplots(1,2,figsize=(12,9),layout='constrained',sharey=True)
    for ax,key,title in zip(axs,['old_map_error','native_map_error'],['Legacy matrix-only map','Current native-quaternion map']):
        Z=np.array([[next(r[key] for r in recs if r['yaw_deg']==yaw and r['variant']==v and r['arm']==arm) for arm in range(3)] for yaw,v in ys])
        im=ax.imshow(Z,aspect='auto',vmin=0,vmax=1,cmap='magma');ax.set_title(title);ax.set_xticks(range(3),['Arm1','Arm2','Arm3'])
    axs[0].set_yticks(range(len(ys)),[f'{yaw}deg {v}' for yaw,v in ys]);fig.colorbar(im,ax=list(axs),label='Max matrix entry error vs actual solver Jacobian')
    save(fig,'05_pose_gauge_mapping.png','FRAME_INVARIANCE.json')
    t=load(OUT/'REFERENCE_TRANSPORT_RAW.npz')
    fig,axs=plt.subplots(2,1,figsize=(10,7),layout='constrained',sharex=True)
    for offset,ax,unit in [(0,axs[0],'N'),(3,axs[1],'Nm')]:
        ax.semilogy(np.maximum(np.max(abs(t['error'][:,offset:offset+3]),axis=1),1e-17),label='S -> G -> EEF')
        ax.semilogy(np.maximum(np.max(abs(t['COM_transport_error'][:,offset:offset+3]),axis=1),1e-17),label='EEF -> COM',alpha=.7)
        ax.set_ylabel('Peak axis error '+unit);ax.grid(alpha=.2);ax.legend()
    axs[-1].set_xlabel('Offline synthetic case (120 orientations x13 inputs)');fig.suptitle('Independent force lever-arm and pure-couple transport; plot floor1e-17')
    save(fig,'06_reference_transport_errors.png','REFERENCE_TRANSPORT_RAW.npz')
    exact=load(OUT/'EXACT_DISTAL_DIAGNOSTIC.npz');fig,axs=plt.subplots(1,3,figsize=(14,5),layout='constrained',sharey=True)
    for arm,ax in enumerate(axs):
        for kind,style in [('legacy','o-'),('exact','s--'),('formal_replay','x:')]:
            val=raw[kind] if kind=='formal_replay' else exact[kind]
            nrmse=np.sqrt(np.mean((val[:,arm]-raw['oracle_at_eef'][:,arm])**2,axis=0))/np.sqrt(np.mean(raw['oracle_at_eef'][:,arm]**2,axis=0))
            ax.semilogy(range(6),np.maximum(nrmse,1e-16),style,label=kind)
        ax.set_xticks(range(6),AXES);ax.set_title(f'Arm{arm+1}');ax.grid(alpha=.2)
    axs[0].set_ylabel('Axis nRMSE (dimensionless)');axs[-1].legend();fig.suptitle('Exact-state diagnostic and formal causal replay, separate from legacy')
    save(fig,'07_exact_vs_formal.png','EXACT_DISTAL_DIAGNOSTIC.npz + FORMAL_OBSERVER_REPLAY.npz')
    c=load(OUT/'cases/yaw0_Ty_pos/EVALUATED.npz');fig,axs=plt.subplots(2,3,figsize=(13,7),layout='constrained',sharex=True)
    for axis,ax in enumerate(axs.flat):
        for key,label,style in [('required_contact_COM_integrated','independent Newton-Euler','-'),('common_truth','weld physical sum','--'),('common','formal Common',':')]:
            ax.plot(c['time']*1000,c[key][:,axis],style,label=label)
        ax.set_title(AXES[axis]+' '+('N' if axis<3 else 'Nm'));ax.grid(alpha=.2)
    axs[0,0].legend(fontsize=7);fig.supxlabel('Time in Ty+ probe ms');fig.suptitle('Payload Common at COM: actual impulse balance, weld oracle, measurement')
    save(fig,'08_payload_Common.png','cases/yaw0_Ty_pos/EVALUATED.npz')
    ci=load(OUT/'COMMON_INTERNAL_RECONSTRUCTION.npz');err=ci['internal']-ci['internal_truth']
    fig,axs=plt.subplots(3,1,figsize=(11,9),layout='constrained')
    for offset,ax,unit in [(0,axs[0],'N'),(3,axs[1],'Nm')]:
        peak=np.max(abs(err[:,:,offset:offset+3]),axis=0).reshape(-1)
        ax.bar(range(9),peak);ax.set_xticks(range(9),[f'A{arm+1}{AXES[i+offset]}' for arm in range(3) for i in range(3)]);ax.set_ylabel('Internal error '+unit)
    for key in ('GP','G_internal','projection_symmetry','projection_idempotence'):
        value=np.max(abs(ci[key]).reshape(len(ci['time']),-1),axis=1)
        axs[2].semilogy(np.maximum(value,1e-18),label=key,lw=.7)
    axs[2].legend(ncol=2);axs[2].set_xlabel('Archive sample index');fig.suptitle('Physical-input Internal errors (top) and algebraic projection checks (bottom)')
    save(fig,'09_Internal_physics_and_algebra.png','COMMON_INTERNAL_RECONSTRUCTION.npz')
    n=load(OUT/'N2_REGRESSION_RAW.npz');fig,axs=plt.subplots(2,1,figsize=(10,7),layout='constrained')
    for offset,ax,unit in [(0,axs[0],'N'),(3,axs[1],'Nm')]:
        for arm in range(2):ax.plot(np.max(abs(n['current'][:,arm,offset:offset+3]-n['registered'][:,arm,offset:offset+3]),axis=1),'o-',label=f'Arm{arm+1}')
        ax.legend();ax.grid(alpha=.2);ax.set_ylabel('Production vs registered delta '+unit)
    axs[-1].set_xlabel('Existing-state / quaternion-gauge case');fig.suptitle('n=2 regression: current production versus isolated N-arm extension')
    save(fig,'10_n2_regression.png','N2_REGRESSION_RAW.npz')
    write(OUT/'PLOT_MANIFEST.json',manifest);print('Saved10 scientific figures',flush=True)


if __name__=='__main__':main()
