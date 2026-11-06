"""Finite legal poses, solver quaternion gauges, site order and offline transport."""
from dataclasses import replace
from scipy.spatial.transform import Rotation
from .common import *
from .measurement import NArmAcquisition,NArmWrenchEstimator,torque_map
from .oracles import weld_oracle,payload_balance,native_B
from developsuit.p4_s3b.observer import calibrated_contact_from_measurement
from developsuit.utils.eef_contact_wrench_observer import site_weld_torque_multiplier_to_physical_map_world


def main():
    records=[];raw=[];base={};templates=None;static_integrations=0
    applied=np.array([.08,-.06,.04,.004,.006,-.003])
    for yaw in (0,37,112):
        R=Rotation.from_euler('z',yaw,degrees=True).as_matrix()
        ext=np.r_[R@applied[:3],R@applied[3:]]
        for variant in ('original','payload_q_minus','eef_site_gauge_arm2','swapped_sites','permuted_registry'):
            m,d=make_state(yaw);entries=registry(m);support=d.qfrc_applied.copy()
            if variant=='payload_q_minus':
                a=m.joint('transport_object_freejoint').qposadr[0];d.qpos[a+3:a+7]*=-1
            elif variant=='eef_site_gauge_arm2':m.site_quat[entries[1]['robot_site']]*=-1
            elif variant=='swapped_sites':
                for e in entries:
                    eq=e['equality'];a,b=int(m.eq_obj1id[eq]),int(m.eq_obj2id[eq]);m.eq_obj1id[eq],m.eq_obj2id[eq]=b,a
            elif variant=='permuted_registry':entries=registry(m,order=[2,0,1])
            mujoco.mj_forward(m,d)
            payload=m.body('transport_object').id;d.qfrc_applied[:]=support
            mujoco.mj_applyFT(m,d,ext[:3],ext[3:],d.xipos[payload],payload,d.qfrc_applied)
            mujoco.mj_forward(m,d)
            acq=NArmAcquisition(m,entries);packets=acq.collect(m,d)
            est=NArmWrenchEstimator(m,entries).estimate(packets);oracle=weld_oracle(m,d,entries)
            bal=payload_balance(m,d,d.qvel,support,ext)
            G=__import__('developsuit.g1_n3.grasp_math',fromlist=['grasp_matrix']).grasp_matrix(
                np.array([p.eef_position_world for p in packets]),d.xipos[payload])
            momenterr=np.max(abs(est[:,3:]-oracle['at_eef'][:,3:]))
            physical_order=[2,0,1] if variant=='permuted_registry' else [0,1,2]
            reordered=est[np.argsort(physical_order)];ground=oracle['at_eef'][np.argsort(physical_order)]
            if variant=='original':base[yaw]=(reordered.copy(),ground.copy())
            samepose=np.max(abs(reordered-base[yaw][0]))
            transformed=np.concatenate((base[0][0][:,:3]@R.T,base[0][0][:,3:]@R.T),axis=1)
            equiv=np.max(abs(reordered-transformed))
            for p,r in zip(packets,entries):
                legacy=site_weld_torque_multiplier_to_physical_map_world(p.weld_robot_rotation_world,
                    p.weld_robot_rotation_world@p.rotation_gripper_from_payload,p.weld_torque_scale)
                record=dict(yaw_deg=yaw,variant=variant,arm=p.arm,physical_robot=physical_order[p.arm],
                    native_q=p.native_relative_quaternion,legacy_map=legacy,candidate_map=torque_map(p),
                    native_map_error=float(np.max(abs(torque_map(p)-native_B(m,d,r['equality']).T))),
                    old_map_error=float(np.max(abs(legacy-native_B(m,d,r['equality']).T))))
                records.append(record)
            raw.append(dict(yaw_deg=yaw,variant=variant,estimated=est,oracle=oracle['at_eef'],raw_FT=[p.sensor_wrench for p in packets],
                lambda_=oracle['multipliers'],native_q=[p.native_relative_quaternion for p in packets],
                physics_J_error=oracle['map_J_error'],same_pose_output_error=samepose,global_yaw_equivariance_error=equiv,
                force_error=np.max(abs(est[:,:3]-oracle['at_eef'][:,:3])),moment_error=momenterr,
                balance_error=G@oracle['at_eef'].reshape(-1)-bal['required_contact_COM'],
                weld_gap=[d.site_xpos[r['payload_site']]-d.site_xpos[r['robot_site']] for r in entries]))
            if yaw==0 and variant=='original':templates=packets
    write(OUT/'FRAME_INVARIANCE.json',dict(records=records,physical_states=raw,physics_integrations=static_integrations,
        note='site order / quaternion gauge modify independent in-memory clones only; frozen XML and inertias unchanged',
        finite_pose_pass=bool(max(x['force_error'] for x in raw)<1e-10 and max(x['moment_error'] for x in raw)<1e-10
            and max(x['same_pose_output_error'] for x in raw)<1e-9 and max(x['global_yaw_equivariance_error'] for x in raw)<1e-9
            and max(np.max(abs(x['physics_J_error'])) for x in raw)<1e-10)))
    np.savez_compressed(OUT/'FRAME_INVARIANCE_RAW.npz',**{k:np.asarray([r[k] for r in raw]) for k in raw[0]},arm_id=np.arange(3),axes=AXES,frame='world',reference='EEF')
    # General finite rotations, including q/-q; do not label these artificial
    # local-contact geometries as reachable or physically rolled-out states.
    rng=np.random.default_rng(20261028);math_records=[];transport=[]
    for trial in range(120):
        rg,rp,rs=[Rotation.random(random_state=rng) for _ in range(3)]
        qg=rg.as_quat()[[3,0,1,2]];qp=rp.as_quat()[[3,0,1,2]]
        if trial%2:qg=-qg
        q=product(qp*np.array([1,-1,-1,-1]),qg)
        B=np.column_stack([.5*product(product(qp*np.array([1,-1,-1,-1]),np.r_[0.,np.eye(3)[j]]),qg)[1:] for j in range(3)])
        p=replace(templates[trial%3],weld_robot_rotation_world=rg.as_matrix(),rotation_gripper_from_payload=rg.as_matrix().T@rp.as_matrix(),
            native_relative_quaternion=q,robot_is_site1=True,weld_torque_scale=1.,sensor_rotation_world=rs.as_matrix(),
            sensor_position_world=rng.normal(size=3)*.2,eef_position_world=rng.normal(size=3)*.2,weld_robot_position_world=rng.normal(size=3)*.2)
        lam,w1,w2=rng.normal(size=(3,3));step=1e-7
        def advance(quat,w,t):
            d=Rotation.from_rotvec(t*w).as_quat()[[3,0,1,2]];return product(d,quat)
        def rel(t):return product(advance(qp,w2,t)*np.array([1,-1,-1,-1]),advance(qg,w1,t))
        derivative=(rel(step)[1:]-rel(-step)[1:])/(2*step)
        math_records.append(dict(trial=trial,map_error=np.max(abs(B.T-torque_map(p))),
            power_error=abs(lam@(B@(w1-w2))-((B.T@lam)@w1-(B.T@lam)@w2)),
            derivative_error=np.max(abs(derivative-B@(w1-w2))),
            gauge_error=np.max(abs(torque_map(replace(p,native_relative_quaternion=-q))@(-lam)-torque_map(p)@lam))))
        for axis,sign in [(i,s) for i in range(6) for s in (1,-1)]+[(6,1)]:
            desired=sign*np.eye(6)[axis] if axis<6 else rng.normal(size=6)
            inertia=rng.normal(size=6)
            # Independent explicit cross-product construction at G -> sensor.
            F=desired[:3];mG=desired[3:]+np.cross(p.eef_position_world-p.weld_robot_position_world,F)
            pseudo=np.r_[F,np.linalg.solve(B.T,mG)]
            inertialG=np.r_[inertia[:3],inertia[3:]+np.cross(p.eef_position_world-p.weld_robot_position_world,inertia[:3])]
            cut=pseudo+inertialG
            sensor=np.r_[cut[:3],cut[3:]+np.cross(p.weld_robot_position_world-p.sensor_position_world,cut[:3])]
            rawsensor=np.r_[rs.as_matrix().T@sensor[:3],rs.as_matrix().T@sensor[3:]]
            observed=calibrated_contact_from_measurement(replace(p,sensor_wrench=rawsensor),inertia,torque_map(p))
            # EEF -> payload COM/reference B, explicit direct formula.
            target=rng.normal(size=3)
            shifted=np.r_[observed[:3],observed[3:]+np.cross(p.eef_position_world-target,observed[:3])]
            truth=np.r_[F,desired[3:]+np.cross(p.eef_position_world-target,F)]
            transport.append(dict(trial=trial,owner=p.arm,axis=axis,sign=sign,error=observed-desired,COM_transport_error=shifted-truth))
    write(OUT/'QUATERNION_AND_TRANSPORT.json',dict(math=math_records,transport=transport,offline_only=True,
        passed=bool(max(r['map_error'] for r in math_records)<1e-12 and max(r['power_error'] for r in math_records)<1e-12
            and max(r['derivative_error'] for r in math_records)<2e-8 and max(r['gauge_error'] for r in math_records)<1e-12
            and max(np.max(abs(r['error'])) for r in transport)<1e-10 and max(np.max(abs(r['COM_transport_error'])) for r in transport)<1e-10)))
    np.savez_compressed(OUT/'REFERENCE_TRANSPORT_RAW.npz',**{k:np.asarray([r[k] for r in transport]) for k in transport[0]})
    print('Finite legal poses:',len(raw),'offline rotations:',len(math_records),'transport cases:',len(transport),flush=True)


if __name__=='__main__':main()
