"""Evidence plots; historical, applied and mathematical data kept explicit."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import *

def run():
    folder=OUT/'figures';folder.mkdir(exist_ok=True);plt.rcParams.update({'figure.dpi':140,'font.size':9,'axes.grid':True})
    def new(title,rows=1,cols=1,size=(11,4)):
        fig,axs=plt.subplots(rows,cols,figsize=size,squeeze=False);fig.suptitle(title);return fig,axs
    def save(fig,name):fig.tight_layout();fig.savefig(folder/name);plt.close(fig)
    power=load(OUT/'POWER_DUAL_TESTS.npz');geom=load(OUT/'COM_DERIVATIVE_TESTS.npz');same=read('S0_S3_SAME_STATE_RESULTS.json')
    fig,axs=new('MATHEMATICAL PROBE: power duality and frozen-primary virtual velocity',1,2,(12,4))
    axs[0,0].semilogy(np.maximum(abs(power['power_error']),1e-18));axs[0,0].set(xlabel='case',ylabel='power identity error [W]')
    axs[0,1].semilogy(np.maximum(geom['acceleration_error'],1e-18));axs[0,1].set(xlabel='case',ylabel='COM acceleration finite-difference error [native SI]')
    save(fig,'01_power_and_geometry_qualification.png')
    fig,axs=new('SAME FROZEN STATE: S0-S3 requested torque differences, no plant integration',size=(12,4))
    labels=list(same['results']);width=.22
    for j,group in enumerate(('S1','S2','S3')):
        values=[same['results'][k]['differences'][group]['torque_component_delta_peak_Nm'] for k in labels]
        axs[0,0].bar(np.arange(3)+(j-1)*width,values,width,label=group)
    axs[0,0].set(xticks=range(3),xticklabels=labels,ylabel='peak component delta vs S0 [Nm]');axs[0,0].legend();save(fig,'02_S0_S3_same_state_torque.png')
    replay=load(OUT/'FIXED_INPUT_CAUSAL_REPLAY.npz');fig,axs=new('CONTROLLER-ONLY COUNTERFACTUAL: shared recorded residual input, not physical feedback',2,1,(11,6));ms=np.arange(60)
    for group in ('S0','S2'):
        axs[0,0].plot(ms,replay[group+'_HF'][:,0,0,3:]*1000,label=group)
    axs[0,0].set_ylabel('arm1 virtual rotation [mrad]')
    axs[1,0].plot(ms,(replay['S2_HF'][:,0,0,3:]-replay['S0_HF'][:,0,0,3:])*1e6);axs[1,0].set(xlabel='controller clock [ms]',ylabel='POWER_DUAL - RAW rotation [urad]')
    save(fig,'03_fixed_input_controller_evolution.png')
    z=load(OUT/'N2_S3_STATIC_CORRECTED/RAW.npz');t=z['task_time'];audit=read('REJECTION_AUDIT.json')
    fig,axs=new('ACTUAL N2 S3:14 applied steps; original archived S0 prefix overlaid',1,2,(12,4))
    with np.load(A8/'full36/OPTIMIZED_FULL36/active/RAW.npz') as old:legacy=old['object_error'][:14].copy()
    axs[0,0].plot(t,np.linalg.norm(z['object_error'][:,:3],axis=1)*1000,label='S3 applied, pre-step phase');axs[0,0].plot(t,np.linalg.norm(legacy[:,:3],axis=1)*1000,'--',label='S0 archived');axs[0,0].set(xlabel='task time [s]',ylabel='payload position error [mm]');axs[0,0].legend()
    axs[0,1].plot(t,np.linalg.norm(z['object_error'][:,3:],axis=1)*180/np.pi);axs[0,1].set(xlabel='task time [s]',ylabel='S3 orientation error [deg]');save(fig,'04_actual_N2_payload_prefix.png')
    cert=load(OUT/'REFERENCE_FAILURE_CERTIFICATES.npz');s=np.linspace(0,1,1001);limit=hf_parameters().velocity[2]
    fig,axs=new('EXACT RECONSTRUCTION: rejected8.514s HF Z curves; not physical EEF velocity',1,2,(12,4))
    for col,index in enumerate((0,2)):
        c=cert['coefficients'][index,:,2];v=np.polynomial.polynomial.polyval(s,np.arange(1,6)*c[1:])/DT
        axs[0,col].plot(s,v*1000);axs[0,col].axhline(-limit*1000,color='red',ls='--');axs[0,col].set(xlabel='normalized1ms interval',ylabel=f'arm{col+1} HF Z velocity [mm/s]')
    save(fig,'05_rejected_HF_continuous_velocity.png')
    fig,axs=new('EXACT ENDPOINT NECESSARY CONDITION: no speed-bounded C1 bridge for these endpoints')
    gaps=[abs(cert['last'][i,0,2]-cert['first'][i,0,2])*1e6 for i in (0,2)]
    axs[0,0].bar([0,1],gaps,label='required HF position step');axs[0,0].axhline(limit*DT*1e6,color='red',ls='--',label='v_max x1ms')
    axs[0,0].set(xticks=[0,1],xticklabels=['arm1','arm2'],ylabel='HF Z step [um]');axs[0,0].legend();save(fig,'06_fixed_endpoint_speed_necessity.png')
    fig,axs=new('EXACT RECONSTRUCTION: HF fails while REF1 curves satisfy frozen bounds',1,2,(12,4))
    labels=[f"arm{r['arm']} {r['channel']}" for r in audit['certificates']]
    for col,key in enumerate(('position_ratio','velocity_ratio')):
        axs[0,col].bar(np.arange(4),[r[key] for r in audit['certificates']]);axs[0,col].axhline(1,color='red',ls='--');axs[0,col].set(xticks=range(4),xticklabels=labels,ylabel=key)
    save(fig,'07_HF_REF1_separate_certificates.png')
    fig,axs=new('ACTUAL N2 S3: actuator torque and torque-rate before rejection',2,2,(12,7))
    for arm in range(2):
        axs[arm,0].plot(t,z['applied_torque'][:,arm]);axs[arm,0].set(xlabel='task time [s]',ylabel=f'arm{arm+1} torque [Nm]')
        axs[arm,1].plot(t,z['torque_rate'][:,arm]);axs[arm,1].set(xlabel='task time [s]',ylabel=f'arm{arm+1} torque-rate [Nm/s]')
    save(fig,'08_actual_N2_torque_cost.png')
    fig,axs=new('ACTUAL N2 S3: completed-sample physical diagnostics,14 steps only',2,1,(11,6))
    axs[0,0].plot(t,z['Physical_Common_error']);axs[0,0].set_ylabel('Common error [N / Nm]')
    axs[1,0].plot(t,np.linalg.norm(z['Physical_Internal'][:,:,:3],axis=2));axs[1,0].set(xlabel='task time [s]',ylabel='Internal force norm per arm [N]');save(fig,'09_actual_N2_Common_Internal.png')
    fig,axs=new('ACTUAL N2 S3: logged endpoint generalized drive',1,2,(12,4))
    for arm in range(2):
        diff=z['HF_generalized_drive'][:,arm,3:]-z['HF_raw_spatial_drive'][:,arm,3:]
        axs[0,arm].plot(t,diff);axs[0,arm].set(xlabel='task time [s]',ylabel=f'arm{arm+1} generalized moment correction [Nm]')
    save(fig,'10_actual_power_dual_moment_correction.png')
    fig,axs=new('ARCHIVED S0 vs actual S3: same8.514s HF interval certificate')
    old=audit['original_S0_archived_same_tick']['baseline_HF_velocity_ratios_same_tick'];candidate_ratios=[audit['certificates'][i]['velocity_ratio'] for i in (0,2)]
    axs[0,0].bar(np.array([0,1])-.16,old,.32,label='S0 archived reconstruction');axs[0,0].bar(np.array([0,1])+.16,candidate_ratios,.32,label='S3 rejected reconstruction');axs[0,0].axhline(1,color='red',ls='--');axs[0,0].set(xticks=[0,1],xticklabels=['arm1 HF','arm2 HF'],ylabel='continuous virtual speed / frozen limit');axs[0,0].legend();save(fig,'11_inherited_HF_interval_conflict.png')
    g=read('GATE_RESULTS.json');fig,axs=new('B7 actual gates: N2 qualification stopped; all N3 physical stages NOT_RUN',size=(12,4))
    labels=list(g['gates']);statuses=[v['status'] for v in g['gates'].values()];colors=['#26764c' if s=='PASS' else '#b6322c' if s=='FAIL' else '#888888' for s in statuses]
    axs[0,0].bar(np.arange(12),np.ones(12),color=colors);axs[0,0].set(xticks=range(12),xticklabels=labels,yticks=[])
    for i,status in enumerate(statuses):axs[0,0].text(i,.5,status,rotation=90,ha='center',va='center',color='white')
    save(fig,'12_final_gate_scope.png')
    write(OUT/'FIGURE_MANIFEST.json',dict(count=len(list(folder.glob('*.png'))),files=sorted(p.name for p in folder.glob('*.png')),
        source='all figure titles separate applied data, historical data, exact reference reconstruction and controller-only counterfactuals'))
