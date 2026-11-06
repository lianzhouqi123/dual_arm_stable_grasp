"""Read-only n=2 production parity on genuine saved dynamic states."""
import copy
from dataclasses import replace
from .common import *
from .measurement import NArmAcquisition,NArmWrenchEstimator
from .oracles import weld_oracle
from developsuit.runtime import local_fullband_checkpoint as checkpoint
from developsuit.p4_s3b.observer import GraspRotationMeasurementAdapter,LocalGraspCalibratedWrenchEstimator


def main():
    xml=ROOT/'developsuit/assets/robots/mobile_robot.xml'
    stages=ROOT/'results/local_fullband_admittance_full_demo/stage_start_states'
    current=json.loads((stages/'LATEST.json').read_text())['state_set']
    study=ROOT/'results/hf_linear_mdk_white_noise10hz_tuning_v1'
    sources=[stages/current/'circle.pkl.gz',stages/current/'disturbance.pkl.gz',
        study/'baseline/B0/TERMINAL.pkl.gz',study/'round2/R2_D075/TERMINAL.pkl.gz']
    records=[];arrays=[]
    for source in sources:
        native=checkpoint.load(source)['native']
        for gauge in (1,-1):
            m=copy.copy(native.model);d=mujoco.MjData(m);mujoco.mj_copyData(d,m,native)
            if gauge<0:
                adr=m.joint('transport_object_freejoint').qposadr[0];d.qpos[adr+3:adr+7]*=-1
            mujoco.mj_forward(m,d) # frozen-state evaluation, no integration
            entries=registry(m,count=2)
            current_adapter=GraspRotationMeasurementAdapter(xml)
            current_observer=LocalGraspCalibratedWrenchEstimator(xml)
            current_packets=current_adapter.collect_local_measurement_packets(m,d)
            old=current_observer.estimate(current_packets)
            adapter=NArmAcquisition(m,entries);observer=NArmWrenchEstimator(m,entries)
            packets=adapter.collect(m,d);new=observer.estimate(packets);truth=weld_oracle(m,d,entries)['at_eef']
            packet_error=max(np.max(abs(getattr(a,k)-getattr(b,k))) for a,b in zip(current_packets,packets)
                for k in ('sensor_wrench','sensor_rotation_world','sensor_position_world','eef_position_world','body_positions_world',
                    'body_rotations_world','body_velocities_world','body_accelerations_world','joint_position','joint_velocity',
                    'joint_acceleration_causal','base_pose_world','base_twist_world','base_acceleration_causal','local_joint_position','local_joint_velocity'))
            record=dict(source=str(source),source_sha256=sha(source),time_s=float(d.time),gauge=gauge,
                packet_field_peak_delta=float(packet_error),current_vs_registered_peak=float(np.max(abs(new-old))),
                current_vs_physical_force_peak=float(np.max(abs(old[:,:3]-truth[:,:3]))),
                current_vs_physical_moment_peak=float(np.max(abs(old[:,3:]-truth[:,3:]))),
                passed=bool(packet_error==0 and np.max(abs(new-old))<=1e-11))
            records.append(record);arrays.append(dict(current=old,registered=new,truth=truth,raw_FT=[p.sensor_wrench for p in packets],
                qpos=d.qpos.copy(),qvel=d.qvel.copy(),time_s=float(d.time),gauge=gauge))
    tests={}
    def rejects(name,fn):
        try:fn();tests[name]=False
        except (ValueError,TypeError):tests[name]=True
    m,d=make_state();entries=registry(m);acq=NArmAcquisition(m,entries);obs=NArmWrenchEstimator(m,entries);p=acq.collect(m,d)
    rejects('third_arm_cannot_be_omitted',lambda:obs.estimate(p[:2]))
    rejects('duplicate_arm_cannot_replace_third',lambda:obs.estimate((p[0],p[1],p[1])))
    rejects('foreign_distal_subtree',lambda:obs.estimate_arm(replace(p[0],body_ids=p[1].body_ids)))
    rejects('unregistered_owner',lambda:obs.estimate_arm(replace(p[0],arm=3)))
    rejects('future_sample_not_available',lambda:replace(p[0],timestamp=1.,sample_available_time=.999))
    rejects('invalid_local_quaternion_lift',lambda:replace(p[0],native_relative_quaternion=np.array([0,1.,0,0])))
    rejects('asynchronous_batch_rejected',lambda:obs.estimate((p[0],p[1],replace(p[2],timestamp=.001,sample_available_time=.001))))
    tests['measurement_arrays_readonly']=all(not a.flags.writeable for packet in p for a in vars(packet).values() if isinstance(a,np.ndarray))
    tests['observer_has_no_model_or_data']=not any(isinstance(v,(mujoco.MjModel,mujoco.MjData)) for v in vars(obs).values())
    tests['uses_current_full_distal_tree']=all(np.array_equal(p[i].body_ids,entries[i]['distal']) for i in range(3))
    tests['sample_owner_three_instances']=set(packet.arm for packet in p)=={0,1,2}
    tests['reverse_packet_order_preserves_robot_outputs']=np.array_equal(obs.estimate(p[::-1]),obs.estimate(p))
    fixed=obs.estimate(p)
    d.efc_force[:]*=-37;d.qfrc_constraint[:]=123.;d.cfrc_int[:]=456.;d.xpos[m.body('transport_object').id]=[90,80,70]
    tests['mutating_oracle_and_payload_state_cannot_change_fixed_packet_result']=np.array_equal(fixed,obs.estimate(p))
    np.savez_compressed(OUT/'N2_REGRESSION_RAW.npz',**{k:np.asarray([r[k] for r in arrays]) for k in arrays[0]},arm_id=np.arange(2),axes=AXES,frame='world',reference='EEF')
    write(OUT/'N2_REGRESSION.json',dict(passed=all(r['passed'] for r in records) and all(tests.values()),records=records,
        interface_tests=tests,new_physical_steps=0,current_n2_production_files_modified=False,
        current_math='LocalGraspCalibratedWrenchEstimator; legacy matrix-only NominalWrenchEstimator is not production baseline'))
    print('n2 cases',len(records),'output delta peak',max(r['current_vs_registered_peak'] for r in records),'interface tests',tests,flush=True)


if __name__=='__main__':main()
