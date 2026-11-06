"""C7 Equation-Consistent Adapted Baseline; only External differs from C6."""
import copy
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.linalg import null_space
from developsuit.caccavale_2008.controller import external_acceleration as printed_external_acceleration

DT=.001
MODES={'C0':(False,False),'C1':(False,True),'C2':(True,False),'C3':(True,True)}


def rot(pose):return Rotation.from_quat(np.asarray(pose)[[4,5,6,3]]).as_matrix()


def pose(p,R):
    q=Rotation.from_matrix(R).as_quat();return np.r_[p,q[[3,0,1,2]]]


def skew(r):
    x,y,z=r;return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])


def rotate6(R,v):return np.r_[R@v[:3],R@v[3:]]


def cross6(w,v):return np.r_[np.cross(w,v[:3]),np.cross(w,v[3:])]


def quaternion_error(Rd,Rr):
    q=Rotation.from_matrix(Rr.T@Rd).as_quat()
    if q[3]<0:q=-q
    return float(q[3]),Rr@q[:3],q[:3]


def spring(pd,Rd,pr,Rr,Kp,Ko):
    """Exact Eq14-18, Kp/Ko in the co-oriented stiffness axes at equilibrium."""
    dp=pd-pr;eta,eps,eps_r=quaternion_error(Rd,Rr)
    Kp=np.diag(Kp) if np.ndim(Kp)==1 else np.asarray(Kp)
    Ko=np.diag(Ko) if np.ndim(Ko)==1 else np.asarray(Ko)
    Kpprime=.5*(Rd@Kp@Rd.T+Rr@Kp@Rr.T)
    f=Kpprime@dp
    mu_p=.5*skew(dp)@Rd@Kp@Rd.T@dp
    E=eta*np.eye(3)-skew(eps)
    mu_o=2*E.T@Rr@Ko@Rr.T@eps
    return np.r_[f,mu_p+mu_o],dict(Vp=float(.5*dp@Kpprime@dp),Vo=float(2*eps_r@Ko@eps_r),
        eta=eta,epsilon_world=eps,moment_from_translation=mu_p,moment_from_rotation=mu_o)


def grasp(points,origin):
    blocks=[]
    for p in points:
        g=np.eye(6);g[3:,:3]=skew(p-origin);blocks.append(g)
    return np.hstack(blocks)


def split_wrench(W,h):
    """Eq3,5,6 with the explicitly disclosed Euclidean nullspace choice."""
    inverse=W.T@np.linalg.solve(W@W.T,np.eye(6))
    V=null_space(W);P=V@V.T
    op=inverse@(W@h);internal=P@h
    return W@h,op,internal,V,P,inverse


def rigid(p,R,v,a,r,Roffset=None):
    """Eq7 with r from payload COM to EEF; constant frame offsets retained."""
    rho=R@r;pp=p+rho;vv=v.copy();aa=a.copy()
    vv[:3]+=np.cross(v[3:],rho)
    aa[:3]+=np.cross(a[3:],rho)+np.cross(v[3:],np.cross(v[3:],rho))
    return dict(p=pp,R=R if Roffset is None else R@Roffset,v=vv,a=aa)


def com_plan(target,com):
    po,v,a=target;R=rot(po)
    return rigid(po[:3],R,np.asarray(v).copy(),np.asarray(a).copy(),com)


class MotionState:
    def __init__(self,p,R,v):self.p=np.asarray(p).copy();self.R=np.asarray(R).copy();self.v=np.asarray(v).copy()
    def advance(self,a):
        self.p+=DT*self.v[:3]+.5*DT**2*a[:3]
        self.R=Rotation.from_rotvec(DT*self.v[3:]+.5*DT**2*a[3:]).as_matrix()@self.R
        self.v+=DT*a
    def values(self,a):return dict(p=self.p.copy(),R=self.R.copy(),v=self.v.copy(),a=np.asarray(a).copy())


def external_acceleration(state,desired,common,parameters):
    """One equation-consistent mode; C6 numerical realization unchanged.

    he remains robot-on-object at COM; DeltaV remains desired-reference.
    Continuous-source and implicit-D executed accelerations are both logged.
    No claim is made about the authors' unavailable experimental software.
    """
    equation=parameters.get('external_equation_mode','printed')
    if equation=='printed':
        return printed_external_acceleration(state,desired,common,parameters)
    if equation!='derived_consistent':raise ValueError('Unrecognized external equation mode')
    R=state.R;v=rotate6(R.T,state.v);vd=rotate6(R.T,desired['v'])
    dotvd=rotate6(R.T,desired['a'])-cross6(v[3:],vd)
    M=np.asarray(parameters['object_mass_matrix']);A=np.diag(parameters['alpha'])
    D=np.diag(parameters['D_external']);effective=(A-np.eye(6))@M
    elastic,spring_terms=spring(desired['p'],desired['R'],state.p,R,parameters['Kp_external'],parameters['Ko_external'])
    h=rotate6(R.T,common);g=np.r_[-parameters['mass_kg']*R.T@np.array([0.,0.,-9.81]),np.zeros(3)]
    C=np.zeros((6,6));C[:3,:3]=parameters['mass_kg']*skew(v[3:]);C[3:,3:]=skew(v[3:])@M[3:,3:]
    er=rotate6(R.T,elastic)
    # Unique D/T elimination: plus C v, plus g and plus elastic in acceleration.
    right=-h+C@v+g+A@M@dotvd+D@vd
    raw_body=np.linalg.solve(effective,right-D@v+er)
    body=np.linalg.solve(effective+DT*D,right-D@v+er)
    a=rotate6(R,body+cross6(v[3:],v))
    residual=effective@body+D@(v+DT*body)-er-right
    return a,dict(external_body_velocity=v,external_body_desired_velocity=vd,external_body_acceleration=body,
        external_raw_continuous_body_acceleration=raw_body,external_elastic=elastic,
        external_gravity_body=g,external_Cv_body=C@v,external_common_body=h,external_equation_residual=residual,
        external_potential=np.array([spring_terms['Vp'],spring_terms['Vo']]))


def internal_acceleration(state,desired,hI,parameters):
    R=state.R;v=rotate6(R.T,state.v);vd=rotate6(R.T,desired['v'])
    dotvd=rotate6(R.T,desired['a'])-cross6(v[3:],vd)
    M=np.diag(parameters['M_internal']);D=np.diag(parameters['D_internal'])
    elastic,terms=spring(desired['p'],desired['R'],state.p,R,parameters['Kp_internal'],parameters['Ko_internal'])
    er=rotate6(R.T,elastic);h=rotate6(R.T,hI)
    correction=np.linalg.solve(M+DT*D,D@(vd-v)+er-h)
    body=dotvd+correction
    raw=dotvd+np.linalg.solve(M,D@(vd-v)+er-h)
    a=rotate6(R,body+cross6(v[3:],v))
    delta_next=vd+DT*dotvd-(v+DT*body)
    residual=M@(dotvd-body)+D@delta_next+er-h
    return a,dict(internal_body_acceleration=body,internal_raw_continuous_body_acceleration=raw,
        internal_elastic=elastic,internal_equation_residual=residual,
        internal_potential=np.array([terms['Vp'],terms['Vo']]))


class JointPID:
    def __init__(self,parameters):self.parameters=parameters;self.integral=np.zeros(6)
    def step(self,qr,dqr,q,dq):
        ep=qr-q;ev=dqr-dq;self.integral+=DT*ep
        tp=np.asarray(self.parameters['PID_P'])*ep
        tv=np.asarray(self.parameters['PID_D'])*ev
        ti=np.asarray(self.parameters['PID_I'])*self.integral
        return tp+tv+ti,dict(pid_position_error=ep,pid_velocity_error=ev,pid_integral_position=self.integral.copy(),
            pid_tau_position=tp,pid_tau_velocity=tv,pid_tau_integral=ti)


def clik_acceleration(evaluation,target,root_twist,root_acceleration,parameters):
    J=evaluation.jacobian_q;singular=np.linalg.svd(J,compute_uv=False)
    if singular[-1]<1e-5:raise RuntimeError('CLIK reference Jacobian rank/singularity gate')
    eta,eps,unused=quaternion_error(target['R'],rot(evaluation.eef_pose_world))
    error=np.r_[target['p']-evaluation.eef_pose_world[:3],eps]
    gainp=np.r_[np.full(3,parameters['clik_kPp']),np.full(3,parameters['clik_kPo'])]
    gainv=np.r_[np.full(3,parameters['clik_kVp']),np.full(3,parameters['clik_kVo'])]
    target_a=target['a']+gainv*(target['v']-evaluation.eef_twist_world)+gainp*error
    root_effect=np.r_[root_acceleration[:3]-np.cross(root_twist[3:],root_twist[:3]),root_acceleration[3:]]
    bias=evaluation.frame_bias_acceleration+evaluation.jacobian_base@root_effect
    qdd=np.linalg.solve(J,target_a-bias)
    return qdd,dict(clik_task_error=error,clik_target_acceleration=target_a,
        clik_geometric_bias=bias,clik_base_effect=root_effect,clik_Jq=J,clik_Jbase=evaluation.jacobian_base,
        clik_second_order_residual=J@qdd+bias-target_a,clik_min_sigma=float(singular[-1]),
        clik_reference_eef_pose=evaluation.eef_pose_world,clik_reference_eef_twist=evaluation.eef_twist_world)


class CaccavaleAdapted:
    def __getstate__(self):
        state=self.__dict__.copy();state['models']=None
        return state
    def __init__(self,parameters,mode,local,grasps,models,target):
        self.parameters=copy.deepcopy(parameters);self.mode=mode;self.models=models;self.grasps=np.array(grasps)
        self.qr=local['q'].copy();self.dqr=local['dq'].copy();self.previous_root=None
        self.pid=[JointPID(parameters) for i in range(2)]
        self.ext=MotionState(**{k:com_plan(target,np.asarray(parameters['com_object_m']))[k] for k in ['p','R','v']})
        self.ins=[]
        for i in range(2):
            # Virtual stiffness frames are co-oriented with object; physical
            # EEF orientations keep their original constant grasp offsets.
            R=self.ext.R;rr=np.asarray(grasps[i,:3])-parameters['com_object_m']
            d=rigid(self.ext.p,R,self.ext.v,np.zeros(6),rr)
            self.ins.append(MotionState(d['p'],R,d['v']))
        self.reads=[]
    def geometry(self,local):
        Rs=[rot(local['poses'][i])@rot(self.grasps[i]).T for i in range(2)]
        R=Rotation.from_matrix(Rs).mean().as_matrix()
        origins=[local['poses'][i,:3]-Rs[i]@self.grasps[i,:3] for i in range(2)]
        center=np.mean(origins,axis=0)+R@np.asarray(self.parameters['com_object_m'])
        return grasp(local['poses'][:,:3],center),center,R
    def step(self,time,index,local,target):
        ext_on,int_on=MODES[self.mode];p=self.parameters
        W,center,Rest=self.geometry(local)
        common,op,hI,V,P,inverse=split_wrench(W,local['contact'].ravel())
        desired=com_plan(target,np.asarray(p['com_object_m']));extra={}
        if ext_on:
            ea,ed=external_acceleration(self.ext,desired,common,p);external=self.ext.values(ea);extra.update(ed)
        else:
            self.ext=MotionState(desired['p'],desired['R'],desired['v']);external=desired
            _,ed=external_acceleration(self.ext,desired,np.zeros(6),p)
            extra.update({k:np.zeros_like(v) for k,v in ed.items()})
        if self.previous_root is None:root_acc=np.zeros((2,6))
        else:root_acc=(local['root_twists']-self.previous_root)/DT
        self.previous_root=local['root_twists'].copy()
        taus=[];logs=[]
        for i in range(2):
            nominal=rigid(external['p'],external['R'],external['v'],external['a'],self.grasps[i,:3]-p['com_object_m'])
            if int_on:
                ia,idata=internal_acceleration(self.ins[i],nominal,hI.reshape(2,6)[i],p)
                reference=self.ins[i].values(ia)
            else:
                self.ins[i]=MotionState(nominal['p'],nominal['R'],nominal['v']);reference=nominal
                _,idata=internal_acceleration(self.ins[i],nominal,np.zeros(6),p)
                idata={k:np.zeros_like(v) for k,v in idata.items()}
            physical_reference={**reference,'R':reference['R']@rot(self.grasps[i])}
            ev=self.models[i].evaluate(local['root_poses'][i],local['root_twists'][i],self.qr[i],self.dqr[i])
            qdd,kin=clik_acceleration(ev,physical_reference,local['root_twists'][i],root_acc[i],p)
            tau,pid=self.pid[i].step(self.qr[i],self.dqr[i],local['q'][i],local['dq'][i]);taus.append(tau)
            logs.append(dict(**idata,**kin,**pid,clik_q=self.qr[i].copy(),clik_dq=self.dqr[i].copy(),clik_ddq=qdd,
                nominal_eef_pose=pose(nominal['p'],nominal['R']@rot(self.grasps[i])),
                internal_reference_pose=pose(physical_reference['p'],physical_reference['R']),
                internal_reference_twist=reference['v'],internal_reference_acceleration=reference['a'],
                internal_displacement=reference['p']-nominal['p'],
                internal_rotation_displacement=Rotation.from_matrix(reference['R']@nominal['R'].T).as_rotvec()))
            # Output corresponds to state at t; all states then advance to t+dt.
            self.qr[i]+=DT*self.dqr[i]+.5*DT**2*qdd;self.dqr[i]+=DT*qdd
            if int_on:self.ins[i].advance(reference['a'])
        if ext_on:self.ext.advance(external['a'])
        extra.update({k:np.array([x[k] for x in logs]) for k in logs[0]})
        extra.update(controller_W=W,controller_V=V,controller_P=P,controller_W_inverse=inverse,
            controller_internal=hI.reshape(2,6),controller_internal_coordinates=V.T@local['contact'].ravel(),
            controller_operation=op,controller_common=common,controller_object_COM_estimate=center,
            external_reference_pose=pose(external['p'],external['R']),external_reference_twist=external['v'],
            external_reference_acceleration=external['a'],external_desired_COM_pose=pose(desired['p'],desired['R']),
            external_displacement=external['p']-desired['p'],external_rotation_displacement=Rotation.from_matrix(external['R']@desired['R'].T).as_rotvec(),
            base_acceleration_estimate=root_acc,centralized_sensor_time=float(time)-DT,
            central_contact_refresh_index=index,PID_refresh_index=np.array([index,index]),
            mode_code=np.array([ext_on,int_on],dtype=int))
        return np.array(taus),extra
