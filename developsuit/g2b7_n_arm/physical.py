"""Actual1ms steps, original actuation, full transactional rejection evidence."""
import ast
import gzip
import inspect
import pickle
import textwrap
import time
from unittest.mock import patch
from developsuit.g2b2_n3.physical import capture as old_capture,FIELDS,body_pose
from developsuit.g2b4_n3.runtime import snapshot as old_snapshot
from developsuit.g2a_n3.measurement import NArmWrenchEstimator
from developsuit.g2a_n3.oracles import weld_oracle
from developsuit.g2b_n3.primary import decompose_contacts
from developsuit.p4_s3b.recording import ArrayRecorder
from .common import *
from .runtime import Runtime,n2_from_archive

def generic_capture():
    source=textwrap.dedent(inspect.getsource(old_capture));tree=ast.parse(source)
    class Shape(ast.NodeTransformer):
        def visit_Call(self,node):
            if isinstance(node.func,ast.Attribute) and node.func.attr=='reshape' and len(node.args)==2 and ast.unparse(node.args[0])=='3' and ast.unparse(node.args[1])=='6':node.args[0]=ast.parse('rt.n',mode='eval').body
            return self.generic_visit(node)
    tree=ast.fix_missing_locations(Shape().visit(tree));space=dict(old_capture.__globals__)
    exec(compile(tree,__file__+':capture','exec'),space);return space['capture']
capture_base=generic_capture()

def snapshot(rt,path,metadata=None):
    old_snapshot(rt,path,dict(group=rt.group,bound=rt.bound,phase=rt.phase,detail=metadata))
def restore(path):
    with gzip.open(path,'rb') as stream:saved=pickle.load(stream)
    info=saved['metadata'];original=saved['data'];m=original.model;d=mujoco.MjData(m);mujoco.mj_copyData(d,m,original)
    rt=Runtime(m,d,N2_XML if len(saved['calibration']['grasps'])==2 else N3_XML,saved['calibration'],
        tick=saved['state']['tick'],previous=saved['state']['previous'],primary_config=saved['state']['controller'],
        transition_enabled=len(saved['calibration']['grasps'])==3,group=info['group'],bound=info['bound'])
    for key,value in saved['state'].items():setattr(rt,key,copy.deepcopy(value))
    rt.acquisition=copy.deepcopy(saved['acquisition']);rt.observer.estimate_count=saved['observer_count'];rt.phase=info['phase'];return rt

def capture(rt,row,q,v,observer):
    z=capture_base(rt,row,q,v,observer);z['Physical_Internal']=z.pop('Physical_Internal18')
    truth=weld_oracle(rt.model,rt.data,rt.entries);parts=decompose_contacts(truth['at_eef'],z['G'])
    z.update(Physical_Internal_truth=parts['Internal'],Physical_Common_truth=parts['Common'],
        Physical_Common_truth_error=parts['Common']-z['Common_desired_primary_canonical'],
        native_qacc=rt.data.qacc.copy(),native_qacc_warmstart=rt.data.qacc_warmstart.copy(),native_sensor=rt.data.sensordata.copy(),native_ctrl=rt.data.ctrl.copy(),
        native_qfrc_constraint=rt.data.qfrc_constraint.copy(),native_nefc=rt.data.nefc,native_ncon=rt.data.ncon,
        **rt.diagnostics())
    ref=row['REF1'];w=2*np.pi*2.5;expected=ref['relative_reference_jet'][2]+1.8*2*w*ref['relative_error_jet'][1]+1.8*w*w*ref['relative_error_jet'][0]
    z.update(reference_command_reconstruction_error=ref['relative_command']-expected,
        relative_position_feedback=ref['relative_position_feedback'],relative_velocity_feedback=ref['relative_velocity_feedback'])
    return z

def metrics(z,n):
    if not len(z.get('time',[])):return dict(samples=0)
    error=z['object_error'];fi=z['Physical_Internal'];ce=z['Physical_Common_error'];W=np.tile([1.,1,1,4.523821833545546,4.523821833545546,4.523821833545546],n)
    return dict(samples=len(error),n=n,Internal_dimension=6*n,Internal_kernel_dimension=6*n-6,
        position_RMSE_m=float(np.sqrt(np.mean(np.sum(error[:,:3]**2,axis=1)))),position_peak_m=float(np.max(np.linalg.norm(error[:,:3],axis=1))),
        orientation_RMSE_rad=float(np.sqrt(np.mean(np.sum(error[:,3:]**2,axis=1)))),orientation_peak_rad=float(np.max(np.linalg.norm(error[:,3:],axis=1))),
        JI_full=float(.5*DT*np.sum((fi.reshape(-1,6*n)*W)**2)),Internal_force_RMS_per_arm=np.sqrt(np.mean(np.sum(fi[:,:,:3]**2,axis=2),axis=0)),
        Internal_moment_RMS_per_arm=np.sqrt(np.mean(np.sum(fi[:,:,3:]**2,axis=2),axis=0)),
        Common_force_error_RMS_N=float(np.sqrt(np.mean(np.sum(ce[:,:3]**2,axis=1)))),Common_moment_error_RMS_Nm=float(np.sqrt(np.mean(np.sum(ce[:,3:]**2,axis=1)))),
        Common_stitched_force_error_RMS_N=float(np.sqrt(np.mean(np.sum(z['Physical_Common_error_stitched'][:,:3]**2,axis=1)))),
        Common_stitched_moment_error_RMS_Nm=float(np.sqrt(np.mean(np.sum(z['Physical_Common_error_stitched'][:,3:]**2,axis=1)))),
        torque_RMS_Nm=float(np.sqrt(np.mean(z['applied_torque']**2))),torque_rate_RMS_Nm_s=float(np.sqrt(np.mean(z['torque_rate']**2))),
        torque_peak_Nm=float(np.max(abs(z['applied_torque']))),torque_rate_peak_Nm_s=float(np.max(abs(z['torque_rate']))),
        reference_interval_passed=bool(z['reference_bounds_valid'].all()),receiver_reference_difference=float(np.max(z['receiver_reference_agreement'])),
        EEF_Common_peak=float(np.max(abs(z['actual_stitched_EEF_Common']))),all_finite=bool(z['post_finite'].all()),all_weld_active=bool(z['weld_active'].all()),
        solver_warning_count=int(np.max(z['warning_count'])),Observer_weld_force_RMS=float(np.sqrt(np.mean(z['observer_weld_error'][:,:,:3]**2))),
        Observer_weld_moment_RMS=float(np.sqrt(np.mean(z['observer_weld_error'][:,:,3:]**2))),
        packet_age_peak_s=float(np.max(z['packet_age_s'])),communication_deliveries=int(np.sum(z['communication_deliveries'])),
        reference_acceleration_RMS=float(np.sqrt(np.mean(z['modal_reference'][:,2]**2))),
        local_update_counts=z['local_RBF_update_counts'][-1]-z['local_RBF_update_counts'][0]+1,
        full_tick_wall_mean_s=float(np.mean(z['python_full_tick_s'])),hard_realtime_claim=False)

def segment(rt,label,schedule,start,stop):
    rt.authorize();folder=OUT/label;folder.mkdir(exist_ok=False);snapshot(rt,folder/'INITIAL.pkl.gz')
    arrays=ArrayRecorder(stop-start);ledger=[];contacts=[];steps=0;failure=None;last_applied=None;near=0
    observer=NArmWrenchEstimator(rt.model,rt.entries);source=mujoco.mj_step;begin=time.perf_counter()
    def advance(m,d,*a,**kw):
        nonlocal steps
        assert m is rt.model and d is rt.data and not a and not kw
        before=float(d.time);source(m,d);steps+=1;ledger.append((before,float(d.time)))
    with patch.object(mujoco,'mj_step',advance):
        for index in range(start,stop):
            task_time=index*DT;pre_steps=steps;proposal=None;q=rt.data.qpos.copy();v=rt.data.qvel.copy();wall=time.perf_counter()
            owned=pickle.dumps(rt.owned(),protocol=5);native=rt.data.__getstate__();pre_payload=body_pose(rt)
            try:
                desired=[schedule[k][index] for k in ('desired_pose','desired_twist','desired_acceleration')]
                proposal=rt.compute(*desired,task_time=task_time);proposal.update(desired_payload_pose=desired[0],desired_payload_twist=desired[1],desired_payload_acceleration=desired[2])
                rt.apply(proposal,schedule['mount_reference'][index])
                row=capture(rt,proposal,q,v,observer)
                from developsuit.runtime import local_fullband_plant as f
                row['object_error_post']=row['object_error'].copy();row['object_error']=f._pose_error(desired[0],pre_payload)
                row['pre_payload_pose']=pre_payload;row['python_full_tick_s']=time.perf_counter()-wall;arrays.append(row);last_applied=proposal
                contacts.append([dict(geom1=int(c.geom[0]),geom2=int(c.geom[1]),position=c.pos.copy(),frame=c.frame.copy(),dist=float(c.dist)) for c in rt.data.contact])
                if steps!=pre_steps+1 or abs(ledger[-1][1]-ledger[-1][0]-DT)>1e-9:raise RuntimeError('physical1ms cadence')
                if not row['post_finite'] or row['warning_count'] or not row['weld_active'].all():raise RuntimeError('finite/weld/solver failure')
                if not np.array_equal(row['applied_torque'],row['requested_torque']):raise RuntimeError('torque request/applied mismatch')
                if row['payload_qfrc_applied'].any() or row['payload_xfrc_applied'].any():raise RuntimeError('ideal external payload support force')
                if rt.n==3 and row['support_contact_count']:raise RuntimeError('N3 undeclared payload support contact')
                if np.linalg.norm(row['object_error_post'][:3])>.003 or np.linalg.norm(row['object_error_post'][3:])>np.deg2rad(2):raise RuntimeError('payload3mm/2deg tolerance')
                if np.max(abs(row['Physical_Internal'][:,:3]))>50 or np.max(abs(row['Physical_Internal'][:,3:]))>5:raise RuntimeError('Internal severe physical gate')
                if np.max(abs(row['reference_command_reconstruction_error']))>1e-9 or row['receiver_reference_agreement']>1e-12 or np.max(abs(row['actual_stitched_EEF_Common']))>1e-10:raise RuntimeError('reference/PD/distributed execution consistency')
                near=near+1 if np.max(abs(row['applied_torque']))>=78.4 else 0
                if near>=20:raise RuntimeError('persistent torque saturation')
                if steps%100==0:print(label,steps,'/',stop-start,'task',task_time,flush=True)
            except Exception as exc:
                failure=dict(task_time=task_time,index=index-start,global_index=index,native_time=float(rt.data.time),error=repr(exc),physical_step_taken=steps>pre_steps,
                    owned_rollback_exact=owned==pickle.dumps(rt.owned(),protocol=5),native_rollback_exact=native==rt.data.__getstate__())
                snapshot(rt,folder/'FIRST_FAILURE.pkl.gz',failure)
                if proposal is not None:np.savez_compressed(folder/'FIRST_FAILURE_PROPOSAL.npz',**{k:v for k,v in proposal.items() if isinstance(v,(np.ndarray,int,float,bool))})
                if last_applied is not None:np.savez_compressed(folder/'LAST_APPLIED_PROPOSAL.npz',**{k:v for k,v in last_applied.items() if isinstance(v,(np.ndarray,int,float,bool))})
                write(folder/'FAILURE.json',failure);break
    arrays.save(folder/'RAW.npz');np.savez_compressed(folder/'STEP_LEDGER.npz',times=np.array(ledger));snapshot(rt,folder/'TERMINAL.pkl.gz',failure)
    with gzip.open(folder/'CONTACT_PAIRS.pkl.gz','wb') as stream:pickle.dump(contacts,stream,protocol=5)
    summary=dict(label=label,n=rt.n,group=rt.group,bound=rt.bound,requested_steps=stop-start,physical_steps=steps,samples=arrays.used,
        completed=failure is None and steps==stop-start,failure=failure,wall_s=time.perf_counter()-begin)
    write(folder/'SUMMARY.json',summary);write(folder/'METRICS.json',metrics(arrays.values(),rt.n));print(summary,flush=True);return summary

def n2_static(corrected=False):
    require(1,2,3,4,5)
    freeze_baseline_costs()
    source={str(p.relative_to(ROOT)):sha(p) for p in Path(__file__).parent.glob('*.py')}
    if not corrected:
        assert not (OUT/'FROZEN_BEFORE_PHYSICS.json').exists(),'never re-freeze a running or rejected method'
        write(OUT/'FROZEN_BEFORE_PHYSICS.json',dict(source=source,config=sha(OUT/'FROZEN_CONFIG.json'),gates=sha(OUT/'PREREGISTERED_GATES.json')))
    else:
        assert read('HARNESS_SCOPE_CORRECTION.json')['control_or_bound_change']==False
        previous=read('FROZEN_BEFORE_PHYSICS.json')
        for name,value in previous['source'].items():
            if Path(name).name in ('ports.py','geometry.py','relative.py','runtime.py','common.py'):assert sha(ROOT/name)==value
        assert sha(OUT/'FROZEN_CONFIG.json')==previous['config'] and sha(OUT/'PREREGISTERED_GATES.json')==previous['gates']
        write(OUT/'CORRECTED_HARNESS_BEFORE_PHYSICS.json',dict(source=source,control_and_limits_still_frozen=True))
    from developsuit.g2br0.common import configured as n2_configured
    with n2_configured():
        rt,schedule,_=n2_from_archive();np.savez_compressed(OUT/'N2_TASK_SCHEDULE.npz',**schedule)
        return segment(rt,'N2_S3_STATIC_CORRECTED' if corrected else 'N2_S3_STATIC',schedule,8500,9000)
def n2_short():
    base='N2_S3_STATIC_CORRECTED' if (OUT/'N2_S3_STATIC_CORRECTED').exists() else 'N2_S3_STATIC'
    assert read(base+'/SUMMARY.json')['completed']
    from developsuit.g2br0.common import configured as n2_configured
    with n2_configured():
        rt=restore(OUT/base/'TERMINAL.pkl.gz');rt.phase='n2_short';return segment(rt,'N2_S3_SHORT',load(OUT/'N2_TASK_SCHEDULE.npz'),9000,11000)

def freeze_baseline_costs():
    path=A8/'full36/OPTIMIZED_FULL36/active/RAW.npz';rows={}
    with np.load(path) as z:
        for name,section in [('static',slice(0,500)),('short',slice(500,2500)),('full',slice(0,27500))]:
            error=z['object_error'][section];fi=z['F_I_est'][section];ce=z['Common_est'][section]-z['Common_desired'][section]
            W=np.tile([1,1,1,4.523821833545546,4.523821833545546,4.523821833545546],2)
            rows[name]=dict(samples=len(error),position_RMSE_m=float(np.sqrt(np.mean(np.sum(error[:,:3]**2,axis=1)))),
                orientation_RMSE_rad=float(np.sqrt(np.mean(np.sum(error[:,3:]**2,axis=1)))),JI_full=float(.5*DT*np.sum((fi.reshape(-1,12)*W)**2)),
                Common_stitched_force_error_RMS_N=float(np.sqrt(np.mean(np.sum(ce[:,:3]**2,axis=1)))),Common_stitched_moment_error_RMS_Nm=float(np.sqrt(np.mean(np.sum(ce[:,3:]**2,axis=1)))),
                torque_RMS_Nm=float(np.sqrt(np.mean(z['tau_actual'][section]**2))),torque_rate_RMS_Nm_s=float(np.sqrt(np.mean(z['torque_rate_actual'][section]**2))))
    write(OUT/'FROZEN_N2_BASELINE_COSTS.json',dict(source=str(path),source_sha256=sha(path),windows=rows,
        Common_target='same stitched desired-contact allocation; norms invariant under common rotation',scope='only original task/mount reference and identical time windows; not three-arm cost criteria'))

def cost_gate(label,window):
    current=read(label+'/METRICS.json');base=read('FROZEN_N2_BASELINE_COSTS.json')['windows'][window];pre=read('PREREGISTERED_GATES.json')
    limits=dict(position_RMSE_m=(pre['full_tracking_RMSE_ratio_max'],5e-6),orientation_RMSE_rad=(pre['full_tracking_RMSE_ratio_max'],np.deg2rad(.01)),
        JI_full=(pre['n2_short_JI_ratio_max'],1e-6),Common_stitched_force_error_RMS_N=(pre['full_Common_ratio_max'] if window=='full' else pre['n2_short_Common_ratio_max'],.001),
        Common_stitched_moment_error_RMS_Nm=(pre['full_Common_ratio_max'] if window=='full' else pre['n2_short_Common_ratio_max'],.0001),torque_RMS_Nm=(pre['torque_RMS_ratio_max'],.001),torque_rate_RMS_Nm_s=(pre['torque_rate_RMS_ratio_max'],.001))
    ratios={k:current[k]/max(base[k],floor) for k,(threshold,floor) in limits.items()};passed=all(ratios[k]<=threshold for k,(threshold,floor) in limits.items())
    write(OUT/(label+'/COST_COMPARISON.json'),dict(passed=passed,ratios=ratios,limits=limits,window=window,scope='same archived task prefix, no claim of new matched S0 physical rollout'))
    return passed

def n2_full():
    require(1,2,3,4,5)
    base='N2_S3_STATIC_CORRECTED' if (OUT/'N2_S3_STATIC_CORRECTED').exists() else 'N2_S3_STATIC'
    assert read(base+'/SUMMARY.json')['completed'] and read('N2_S3_SHORT/SUMMARY.json')['completed']
    assert read('N2_S3_SHORT/COST_COMPARISON.json')['passed']
    from developsuit.g2br0.common import configured as n2_configured
    from developsuit.p4_s3b.runtime_tools import prepare as original_prepare
    from developsuit.p8_a8.control import JointAdapter,JointParameters
    ledger=[];step=mujoco.mj_step
    def record(m,d,*a,**kw):
        before=float(d.time);step(m,d,*a,**kw);ledger.append((before,float(d.time)))
    with n2_configured(),patch.object(mujoco,'mj_step',record):old,env,context=original_prepare()
    np.savez_compressed(OUT/'N2_FROM_ZERO_PREGRASP_LEDGER.npz',times=np.array(ledger))
    JointAdapter(old,JointParameters(1.65,1.8,1.8))
    m=old.model;d=mujoco.MjData(m);mujoco.mj_copyData(d,m,old.data)
    rt=Runtime(m,d,N2_XML,old.calibration,tick=old.offset,previous=old.previous,primary_config=old.controller,transition_enabled=False,group='S3')
    rt.inherit_n2(old);rt.phase='n2_full'
    schedule=load(OUT/'N2_TASK_SCHEDULE.npz')
    result=segment(rt,'N2_S3_FULL36',schedule,8500,36000)
    passed=result['completed'] and cost_gate('N2_S3_FULL36','full');gate(6,passed,'N2_S3_FULL36 summary+cost; actual from-zero pregrasp ledger')
    return result

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('n2_static','n2_static_corrected','n2_short','n2_full'));args=parser.parse_args()
    result={'n2_static':n2_static,'n2_static_corrected':lambda:n2_static(True),'n2_short':n2_short,'n2_full':n2_full}[args.stage]()
    if not result['completed']:gate(6,False,result)
