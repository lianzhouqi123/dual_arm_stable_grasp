"""N-dimensional normalization/allocation; original NTSMC/dynamics primitives."""
from types import SimpleNamespace
from developsuit.controllers import rbf_v3 as old
from developsuit.controllers.fixed_shape_numerics import _specialize
from .common import *


def blocks(com,positions):
    result=np.tile(np.eye(6),(len(positions),1,1))
    for i,p in enumerate(positions):result[i,3:,:3]=old.skew(p-com)
    return result


def decompose_contacts(contacts,G):
    """Original Euclidean physical wrench definition, not a motion-mode map."""
    contacts=np.asarray(contacts);G=np.asarray(G)
    if contacts.ndim!=2 or contacts.shape[1]!=6 or G.shape!=(6,contacts.size):raise ValueError('matching n-arm physical wrench/G required')
    PI=np.eye(contacts.size)-G.T@np.linalg.solve(G@G.T,G)
    flat=contacts.reshape(-1)
    return dict(projector=PI,Internal=(PI@flat).reshape(contacts.shape),Common=G@flat)


def common_kinematics(estimate,object_omega=None):
    pose=np.asarray(estimate.object_pose_est);R=old.quat2mat(pose[3:]);grasps=estimate.grasp_transforms;n=len(grasps)
    radii=pose[:3]+(R@grasps[:,:3].T).T-estimate.payload_COM_est
    motion=[];derivatives=[]
    for r in radii:
        B=np.eye(6);B[:3,3:]=-old.skew(r);motion.append(B)
        D=np.zeros((6,6))
        if object_omega is not None:D[:3,3:]=-old.skew(np.cross(object_omega,r))
        derivatives.append(D)
    H=np.tile(np.eye(6),(1,n))/np.sqrt(n)
    T=H@np.vstack(motion);Td=H@np.vstack(derivatives)
    return T,Td,float(np.max(abs(estimate.G_est@H.T-T.T)))


object_command=_specialize(old.object_inertia_command,common_kinematics=common_kinematics)


def desired_acceleration(pose,twist,acc,grasps):
    R=old.quat2mat(pose[3:]);omega,alpha=twist[3:],acc[3:];values=[]
    for grasp in grasps:
        r=R@grasp[:3];values.append(np.r_[acc[:3]+np.cross(alpha,r)+np.cross(omega,np.cross(omega,r)),alpha])
    return np.sum(values,axis=0)/np.sqrt(len(grasps))


def nominal_references(pose,twist,acc,grasps):
    poses=old.DeployableCommonPD.desired_eef_poses(pose,grasps);R=old.quat2mat(pose[3:]);vel=[];ac=[]
    for g in grasps:
        r=R@g[:3]
        vel.append(np.r_[twist[:3]+np.cross(twist[3:],r),twist[3:]])
        ac.append(np.r_[acc[:3]+np.cross(acc[3:],r)+np.cross(twist[3:],np.cross(twist[3:],r)),acc[3:]])
    return poses,np.asarray(vel),np.asarray(ac)


class ObjectEstimator:
    def __init__(self,mass,com,grasps):
        self.mass=float(mass);self.com=np.asarray(com).copy();self.grasps=np.asarray(grasps).copy();self.n=len(self.grasps)
        if self.grasps.shape!=(self.n,7) or self.n<2:raise ValueError('invalid n-arm grasp prior')

    def estimate(self,poses,twists,timestamp):
        poses=np.asarray(poses);twists=np.asarray(twists)
        if poses.shape!=(self.n,7) or twists.shape!=(self.n,6):raise ValueError('one local/communicated EEF per instance required')
        candidates=np.array([old._compose_pose(poses[i],old._inverse_pose(self.grasps[i])) for i in range(self.n)])
        # Existing helper already implements hemisphere-aligned normalized S3
        # chordal mean for arbitrary rows; no unconstrained quaternion averaging.
        pose=old.NominalPayloadGraspEstimator._mean_pose(candidates)
        R=old.quat2mat(pose[3:]);com=pose[:3]+R@self.com;positions=pose[:3]+(R@self.grasps[:,:3].T).T
        b=blocks(com,positions)
        return SimpleNamespace(payload_mass_est=self.mass,payload_COM_est=com,grasp_transforms=self.grasps.copy(),
            G_est=np.hstack(b),grasp_blocks_est=b,object_pose_est=pose,object_twist_est=np.mean(twists,axis=0),
            timestamp=timestamp,validity=bool(np.isfinite(candidates).all()),object_candidates=candidates)


class Primary:
    def __init__(self,pd_config,v3_config,n):
        self.config=pd_config;self.v3=v3_config;self.n=n;self.H=helmert(n)
        self.reach_filter_state_by_arm={};self.tick=0
        self.reach_filter_alpha=1-np.exp(-2*np.pi*v3_config.reach_cutoff_hz*v3_config.control_dt)

    def local(self,*,arm,desired_object_pose,desired_object_twist,desired_object_acceleration,
              paired_eef_poses_world,paired_eef_twists_world,estimate,own_jacobian,own_bias_nominal,arm_evaluation):
        n=self.n;root=np.sqrt(n);poses=np.asarray(paired_eef_poses_world);twists=np.asarray(paired_eef_twists_world)
        desired=self.desired_eef_poses(desired_object_pose,estimate.grasp_transforms)
        errors=np.array([old._pose_error(desired[i],poses[i]) for i in range(n)])
        nominal_pose,nominal_twist,_=nominal_references(np.asarray(desired_object_pose),np.asarray(desired_object_twist),np.zeros(6),estimate.grasp_transforms)
        errorC=np.sum(errors,axis=0)/root;VC=np.sum(twists,axis=0)/root;Vtilde=VC-np.sum(nominal_twist,axis=0)/root
        cfg=self.v3;error=-errorC;velocity=Vtilde
        psi=old.regularized_terminal_map(error,alpha=cfg.alpha,epsilon=cfg.epsilon,error_scale=cfg.error_scale)
        jpsi=old.terminal_jacobian(error,cfg.alpha,cfg.epsilon,cfg.error_scale)
        sliding=velocity+cfg.lambda1*error+cfg.lambda2*psi
        reaching=-cfg.kr*sliding-cfg.ks*np.clip(sliding/cfg.phi,-1,1)
        target=desired_acceleration(np.asarray(desired_object_pose),np.asarray(desired_object_twist),
            np.asarray(desired_object_acceleration),estimate.grasp_transforms)
        equivalent=target-(cfg.lambda1+cfg.lambda2*jpsi)*velocity
        command=object_command(estimate,VC,equivalent,reaching,cfg.body_inertia)
        raw=np.asarray(command['delta_a_C_reach']);previous=self.reach_filter_state_by_arm.get(arm)
        filtered=raw.copy() if previous is None else previous+self.reach_filter_alpha*(raw-previous)
        self.reach_filter_state_by_arm[arm]=filtered.copy()
        aCself=equivalent+filtered
        aOself=np.linalg.solve(command['T_C'],aCself-command['T_C_dot']@command['V_o'])
        aEEF=old.rigid_grasp_acceleration(estimate,aOself,command['V_o'],arm)
        terms=old.self_inertia_terms(arm_evaluation,aEEF,True,cfg.jacobian_damping)
        weight=np.array([0,0,estimate.payload_mass_est*self.config.gravity_magnitude,0,0,0.])
        static=(np.linalg.pinv(estimate.G_est,rcond=1e-12)@weight).reshape(n,6)
        tauStatic=np.asarray(own_jacobian).T@static[arm];effort=command['u_C_desired']
        tauContact=np.asarray(own_jacobian).T@(effort/root)
        return dict(common_error=errorC,relative_error=self.H.T@errors,common_twist_error=Vtilde,
            relative_twist_error=self.H.T@twists,u_P=effort,u_D=np.zeros(6),u_C=effort,u_R=np.zeros((n-1,6)),
            static_contact=static[arm],operation_contact=effort/root,desired_contact=static[arm]+effort/root,
            static_contacts=static,tau_static=tauStatic+terms['tau_self'],tau_static_payload=tauStatic,tau_self=terms['tau_self'],
            tau_contact_desired=tauContact,tau_feedback=tauContact,
            tau_nominal=np.asarray(own_bias_nominal)+tauStatic+terms['tau_self']+tauContact,
            v3_probe=dict(e_C=error,V_tilde_C=velocity,psi=psi,Jpsi=jpsi,s_C=sliding,a_C_desired=target,a_C_eq=equivalent,
                u_reach=reaching,V_C=VC,**command,delta_a_C_reach_filtered=filtered,a_C_self=aCself,
                a_eef_self=aEEF,a_bias=terms['a_bias'],qdd_star=terms['qdd_star'],tau_self=terms['tau_self'],
                tau_static_payload=tauStatic,tau_contact_desired=tauContact,
                task_accel_reconstruction_residual=terms['task_accel_reconstruction_residual']))

    desired_eef_poses=staticmethod(old.DeployableCommonPD.desired_eef_poses)

    def finish_tick(self):self.tick+=1


def radial_preload(grasps,com,rotation,amplitude=0.):
    # G1's tested inward radial direction about reference O (not eccentric COM).
    directions=-np.asarray(grasps)[:,:3].copy();directions[:,2]=0
    directions/=np.linalg.norm(directions,axis=1)[:,None]
    return np.c_[amplitude*(np.asarray(rotation)@directions.T).T,np.zeros((len(grasps),3))]
