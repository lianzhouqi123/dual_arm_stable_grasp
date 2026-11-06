"""Actual P8-A8 research path versus generic n2 LEGACY, no integration."""
from developsuit.g2br0.common import configured as n2_configured,fixture as old_fixture
from developsuit.g2br0.audit import proposal
from developsuit.p8_a8.control import JointAdapter,JointParameters
from developsuit.g2b_n3.matched import trace_generic
from .common import *
from .runtime import Runtime


def old_trace(rt):
    outputs=[];estimates=[];original=rt.controller.local
    def controller(*args,**kwargs):
        result=original(*args,**kwargs);outputs.append(copy.deepcopy(result));estimates.append(copy.deepcopy(kwargs['estimate']));return result
    adapter=JointAdapter(rt,JointParameters(1.65,1.8,1.8),rt._saved_relative,'ORIGINAL_C13')
    with patch.object(rt.controller,'local',controller):row=proposal(rt,adapter)
    rt._saved_relative=copy.deepcopy(adapter.relative.state())
    p=np.array([o['v3_probe']['a_eef_self'] for o in outputs])
    trace=dict(object_pose=np.array([e.object_pose_est for e in estimates]),object_twist=np.array([e.object_twist_est for e in estimates]),
        object_COM=np.array([e.payload_COM_est for e in estimates]),G=np.array([e.G_est for e in estimates]),
        primary_effort=np.array([o['u_P'] for o in outputs]),static_contact=np.array([o['static_contact'] for o in outputs]),
        desired_contact=row['exec_desired_contact'],contacts=row['F_contact_est_world'],residual=row['hf_residual'],
        hf_x=row['hf_x'],hf_v=row['hf_v'],hf_acceleration=row['hf_acceleration'],hf_force=row['hf_force'],
        relative_reference=row['exec_REF_relative_reference_jet'],relative_actual=row['exec_REF_relative_actual_jet'],relative_error=row['exec_REF_relative_error_jet'],
        relative_command=row['exec_REF_relative_command'],REF1_raw=row['exec_REF_preprojection_correction'],REF1_correction=row['exec_reference_acceleration_correction'],
        primary_acceleration=p,final_eef_acceleration=p+row['exec_reference_acceleration_correction'],joint_acceleration=row['exec_qdd_star'],
        torque_requested=row['tau_actual'],reach_filtered=row['exec_reaching_filtered'])
    for k,v in row.items():
        if k.startswith(('arm0_rbf_','arm1_rbf_')):trace[k]=v
    trace['measurement_time']=row['observer_sample_time'];trace['peer_tick']=row['peer_tick']
    return trace


def run():
    arrays={};results={}
    def forbidden(*args,**kwargs):raise AssertionError('N3 physical integration forbidden during n2 qualification')
    with n2_configured():
        for stage,sec in (('Circle',18),('Disturbance',28)):
            path=A9/f'full36/C0_REPLAY_FULL36/active/checkpoints/{sec}s.pkl.gz'
            old,_,saved=old_fixture(path);old._saved_relative=copy.deepcopy(saved['relative'])
            m=copy.copy(old.model);d=mujoco.MjData(m);mujoco.mj_copyData(d,m,old.data)
            candidate=Runtime(m,d,BR/'frozen_p8a8_model.xml',copy.deepcopy(old.calibration),tick=old.offset,previous=old.previous,
                primary_config=old.controller,transition_enabled=False)
            candidate.inherit_n2(old)
            for offset in (0,1):
                desired=[np.asarray(old.schedule[k][8500+old.offset]) for k in ('desired_pose','desired_twist','desired_acceleration')]
                with patch.object(mujoco,'mj_step',forbidden):r=candidate.compute(*desired)
                new=trace_generic(candidate,r);new['REF1_raw']=r['REF1']['preprojection_correction']
                new['measurement_time']=r['measurement_time'];new['peer_tick']=np.array([candidate.smoothers[i,1-i]._target_packet.tick for i in range(2)])
                # Generic trace keeps the same integral and update-counter names
                # as the original G2-B trace rather than this extra row prefix.
                new.update({f'arm{i}_rbf_integral_qdot_r':candidate.locals[i].reference.qdot_r.copy() for i in range(2)})
                reference=old_trace(old)
                errors={k:float(np.max(abs(np.asarray(v,float)-np.asarray(new[k],float)))) for k,v in reference.items()}
                key=f'{stage}_tick{offset}';results[key]=dict(passed=all(v<=1e-9 for v in errors.values()),errors=errors,max_error=max(errors.values()),
                    source=str(path),source_sha256=sha(path),full_native_histories=True,physical_steps=0,
                    phase='real saved communication epoch' if offset==0 else 'same frozen plant, software next1ms clock with original resulting controller/packet history')
                arrays.update({key+'_old_'+k:np.asarray(v) for k,v in reference.items()});arrays.update({key+'_generic_'+k:np.asarray(new[k]) for k in reference})
                # Advance only the identical software clock after the suppressed
                # original physical hook; no q/dq or sensor cache is forged.
                old.data.time+=DT
                # Original step performs a necessary forward before its
                # suppressed integration. Both next proposals must consume
                # that identical native cache, not merely identical q/dq.
                mujoco.mj_copyData(d,m,old.data)
                candidate.acquisition.last_packets=None
                from developsuit.g2a_n3.measurement import RegisteredPacket
                from dataclasses import fields
                packets=[]
                for p in old.measurement_adapter.last_packets:
                    values={field.name:getattr(p,field.name) for field in fields(RegisteredPacket) if hasattr(p,field.name)}
                    values.update(rotation_gripper_from_payload=p.grasp_relative_rotation.rotation_gripper_from_payload,
                        native_relative_quaternion=p.grasp_relative_rotation.quaternion_payload_from_gripper,robot_is_site1=True)
                    packets.append(RegisteredPacket(**values))
                candidate.acquisition.last_packets=tuple(packets)
            print(stage,'matched max',max(v['max_error'] for k,v in results.items() if k.startswith(stage)),flush=True)
    np.savez_compressed(OUT/'N2_MATCHED_REGRESSION.npz',**arrays)
    # Independently recheck all archived144 fields; no old reports overwritten.
    with np.load(BR/'FULL_LEGACY_36S.npz') as actual,np.load(A8/'full36/OPTIMIZED_FULL36/active/RAW.npz') as reference:
        archive={k:float(np.max(abs(actual[k].astype(float)-reference[k].astype(float)))) for k in reference.files}
    passed=all(r['passed'] for r in results.values()) and all(v==0 for v in archive.values())
    write(OUT/'N2_REGRESSION_RESULTS.json',dict(N2_LEGACY_EQUIVALENCE_PASS=passed,results=results,archive144_errors=archive,
        actual_original_archive_fields=len(archive),new_physical_steps=0))
    print('N2_LEGACY_EQUIVALENCE_PASS',passed,flush=True)


if __name__=='__main__':run()
