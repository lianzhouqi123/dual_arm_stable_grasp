"""Physical interface and local rigid-recursion checks used by Stage B."""
from dataclasses import replace
import mujoco
import numpy as np
from developsuit.runtime import local_fullband_plant as f
from developsuit.runtime.local_observer_kinematics import LocalCausalReconstruction
from developsuit.utils.eef_contact_wrench_observer import transport_wrench_world


def check(env):
    observer=f.NominalWrenchEstimator(f.XML_DEFAULT)
    adapter=f.LocalMeasurementAdapter(f.XML_DEFAULT)
    packets=adapter.collect_local_measurement_packets(env.model,env.data)
    rows=[]
    for p in packets:
        # Inject independent physical EEF wrench channels. Inverting the fixed
        # sensor map accounts for intended reference-point/axis mixing.
        baseline=observer.estimate_arm(p)
        rotation=p.sensor_rotation_world
        tm=f.site_weld_torque_multiplier_to_physical_map_world(rotation,p.eef_rotation_world,p.weld_torque_scale)
        changes=[]
        for axis in range(6):
            target=np.eye(6)[axis]
            before_map=np.r_[target[:3],np.linalg.solve(tm,target[3:])]
            at_sensor=transport_wrench_world(before_map,p.eef_position_world,p.sensor_position_world)
            raw=np.r_[rotation.T@at_sensor[:3],rotation.T@at_sensor[3:]]
            changes.append(observer.estimate_arm(replace(p,sensor_wrench=p.sensor_wrench+raw))-baseline)
        jac=np.array(changes).T
        rec=LocalCausalReconstruction(adapter.model,adapter.root_ids[p.arm],adapter.subtree_ids[p.arm])
        stationary=replace(p,local_joint_velocity=np.zeros_like(p.local_joint_velocity),
            base_twist_world=np.zeros(6))
        stationary_acc=rec.reconstruct(stationary).body_accelerations_world
        gravity_error=float(np.max(abs(stationary_acc-np.r_[np.zeros(3),-env.model.opt.gravity])))
        # Evaluate the SAME recursion with independent acceleration truth, solely
        # to separate recursion/frame errors from backward-difference errors.
        body=adapter.root_ids[p.arm];acc=np.zeros(6);vel=np.zeros(6)
        mujoco.mj_objectAcceleration(env.model,env.data,mujoco.mjtObj.mjOBJ_BODY,body,acc,0)
        mujoco.mj_objectVelocity(env.model,env.data,mujoco.mjtObj.mjOBJ_BODY,body,vel,0)
        radius=env.data.xpos[body]-env.data.xipos[body]
        origin_acc=acc[3:]+np.cross(acc[:3],radius)+np.cross(vel[:3],np.cross(vel[:3],radius))+env.model.opt.gravity
        base_acc=np.r_[origin_acc,acc[:3]]
        ddq=env.data.qacc[env.model.jnt_dofadr[adapter.local_joint_ids[p.arm]]]
        rec=LocalCausalReconstruction(adapter.model,adapter.root_ids[p.arm],adapter.subtree_ids[p.arm])
        rec.previous=(p.local_joint_velocity-ddq*.001,p.base_twist_world-base_acc*.001,p.timestamp-.001)
        truth_acc=rec.reconstruct(p).body_accelerations_world
        recursion_error=float(np.max(abs(truth_acc-p.body_accelerations_world)))
        alien=replace(p,arm=1-p.arm)
        rejected=False
        try:observer.estimate_arm(alien)
        except ValueError:rejected=True
        rows.append(dict(arm=p.arm,physical_wrench_injection_error=float(np.max(abs(jac-np.eye(6)))),
            stationary_gravity_acceleration_error=gravity_error,
            acceleration_truth_driven_local_recursion_error=recursion_error,
            foreign_arm_subtree_rejected=rejected,
            packet_arrays_immutable=all(not value.flags.writeable for value in vars(p).values() if isinstance(value,np.ndarray)),
            isolated_model_body_count=rec.model.nbody,isolated_model_equality_count=rec.model.neq,
            isolated_model_geom_count=rec.model.ngeom,isolated_model_actuator_count=rec.model.nu))
    # Reference point transport must preserve virtual power for a rigid twist.
    wrench=np.array([2.,-3.,4.,.2,-.4,.7]);a=np.array([.4,-.2,.7]);b=np.array([-.3,.6,.1])
    omega=np.array([.4,.2,-.1]);va=np.array([.3,-.2,.1]);vb=va+np.cross(omega,b-a)
    moved=transport_wrench_world(wrench,a,b)
    power_error=float(abs(wrench@np.r_[va,omega]-moved@np.r_[vb,omega]))
    passed=power_error<1e-12 and all(r['physical_wrench_injection_error']<1e-10 and r['stationary_gravity_acceleration_error']<1e-10 and r['acceleration_truth_driven_local_recursion_error']<1e-8 and r['foreign_arm_subtree_rejected'] and r['packet_arrays_immutable'] for r in rows)
    return dict(passed=passed,records=rows,virtual_power_transport_error=power_error,
        physical_basis_cross_axis_target=.05,physical_basis_measured_max=max(r['physical_wrench_injection_error'] for r in rows),
        acceleration_truth_used='offline contract check only, never formal A1 reconstruction')
