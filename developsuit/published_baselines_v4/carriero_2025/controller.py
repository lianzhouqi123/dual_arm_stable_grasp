"""P7-C4: unchanged Eq13/17/19 with a direct twist/velocity PI servo.

Equation (22)'s printed basis is not null(G) for general grasp offsets. We use
the general nullspace definition explicitly required by (8),(10),(17).
"""
from __future__ import annotations
import copy
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline
from .configuration import SERVO

DT=.001

def rotation(pose):
    return Rotation.from_quat(np.asarray(pose)[[4,5,6,3]]).as_matrix()

def skew(r):
    x,y,z=r
    return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])

def left_jacobian(p):
    t=np.linalg.norm(p); S=skew(p)
    if t<1e-7: return np.eye(3)+S/2+S@S/6
    return np.eye(3)+(1-np.cos(t))/t**2*S+(t-np.sin(t))/t**3*S@S

class Chart:
    """Spatial local rotation vector, omega=J_l(phi) phi_dot."""
    def __init__(self,pose): self.anchor=rotation(pose)
    def encode(self,pose):
        phi=Rotation.from_matrix(rotation(pose)@self.anchor.T).as_rotvec()
        if np.linalg.norm(phi)>np.pi-.01: raise RuntimeError('SO3 chart boundary')
        return np.r_[pose[:3],phi]
    def decode(self,x):
        q=Rotation.from_matrix(Rotation.from_rotvec(x[3:]).as_matrix()@self.anchor).as_quat()
        return np.r_[x[:3],q[[3,0,1,2]]]
    @staticmethod
    def mapping(x):
        A=np.eye(6); A[3:,3:]=left_jacobian(x[3:]); return A
    @staticmethod
    def mapping_dot(x,dx):
        eps=1e-5/max(1.,np.linalg.norm(dx))
        return (Chart.mapping(x+eps*dx)-Chart.mapping(x-eps*dx))/(2*eps)

def grasp_blocks(points,origin):
    result=[]
    for p in points:
        g=np.eye(6); g[3:,:3]=skew(p-origin); result.append(g)
    return np.hstack(result)

def internal_projector(G):
    # Equivalent to V V^dagger for any full-rank basis V of null(G).
    return np.eye(G.shape[1])-G.T@np.linalg.solve(G@G.T,G)

def reconstruct_geometry(own_pose,own_index,grasps):
    R=rotation(own_pose)@rotation(grasps[own_index]).T
    origin=own_pose[:3]-R@grasps[own_index,:3]
    points=np.array([origin+R@g[:3] for g in grasps])
    return origin,R,points,grasp_blocks(points,origin)

class CausalBus:
    """100 Hz, paired immutable packets, 1 ms transport, then ZOH."""
    def __init__(self): self.pending=[]; self.latest=[None,None]; self.events=[]
    def deliver(self,tick):
        keep=[]
        for arrival,sender,packet in self.pending:
            if arrival<=tick: self.latest[1-sender]=packet
            else: keep.append((arrival,sender,packet))
        self.pending=keep
    def publish(self,tick,stamp,payloads):
        if tick%10: return
        for sender,payload in enumerate(payloads):
            packet=copy.deepcopy(payload); packet['stamp']=float(stamp)
            packet['tick']=tick
            size=sum(np.asarray(v).nbytes for v in payload.values())+24
            self.pending.append((tick+1,sender,packet))
            self.events.append(dict(sender=sender,receiver=1-sender,tick=tick,
                stamp=float(stamp),arrival_tick=tick+1,payload_bytes=size))
    def peer(self,i): return self.latest[i]
    def age(self,i,t): return -1. if self.peer(i) is None else t-self.peer(i)['stamp']

class Estimator:
    """N=2 specialization of Eq13: owner source is its own measurement."""
    def __init__(self,k0=200.): self.k0=k0; self.neighbor=np.zeros(6)
    def step(self,peer):
        if peer is not None:
            self.neighbor+=DT*self.k0*(peer['wrench']-self.neighbor)
        return self.neighbor.copy()

class Reference:
    """Same frozen sampled poses; derivatives of their planned interpolation."""
    def __init__(self,schedule,grasps,charts):
        t=np.arange(len(schedule['desired_pose']))*DT
        valid=np.linalg.norm(schedule['desired_pose'][:,3:],axis=1)>.5
        t=t[valid]; planned=schedule['desired_pose'][valid]
        self.splines=[]
        for i in range(2):
            rows=[]
            for po in planned:
                R=rotation(po); q=Rotation.from_matrix(R@rotation(grasps[i])).as_quat()
                rows.append(charts[i].encode(np.r_[po[:3]+R@grasps[i,:3],q[[3,0,1,2]]]))
            self.splines.append(CubicSpline(t,np.array(rows),axis=0))
    def at(self,i,time):
        s=self.splines[i]
        # No desired/reference acceleration is evaluated by this controller.
        return s(time),s(time,1)

def velocity_kinematics(Jq,Jbase,root_twist,reference_twist):
    """Consistent local Pinocchio world-aligned twist, linear then angular."""
    singular=np.linalg.svd(Jq,compute_uv=False)
    if singular[-1]<1e-5:raise RuntimeError('arm geometric Jacobian singular')
    drift=Jbase@root_twist
    command=np.linalg.solve(Jq,reference_twist-drift)
    return command,drift,singular

class VelocityPI:
    def __init__(self):self.integral_torque=np.zeros(6)
    def output(self,command,actual,mass,nonlinear):
        error=command-actual
        self.integral_torque+=DT*mass@(SERVO['ki_per_s2']*error)
        proportional=mass@(SERVO['kv_per_s']*error)
        return nonlinear+proportional+self.integral_torque,dict(error=error.copy(),
            integral=self.integral_torque.copy(),proportional=proportional.copy(),nonlinear=nonlinear.copy())

class Node:
    def __init__(self,i,parameters,own_pose,grasps,reference,chart):
        self.i=i; self.p=parameters; self.grasps=grasps; self.reference=reference; self.chart=chart
        self.estimator=Estimator(parameters['k0'])
        self.xr=chart.encode(own_pose);self.servo=VelocityPI()
    def step(self,time,own,peer,compliance=True):
        origin,R,points,G=reconstruct_geometry(own['pose'],self.i,self.grasps)
        P=internal_projector(G)
        # The source simulation compensates object weight in F/T measurement.
        # Its minimum-norm static operation component is annihilated by P.
        gravity=np.r_[0.,0.,self.p['mass_kg']*9.81,np.zeros(3)]
        gravity[3:]=np.cross(R@np.array(self.p['com_object_m']),gravity[:3])
        h_gravity=G.T@np.linalg.solve(G@G.T,gravity)
        hown=own['contact']-h_gravity[6*self.i:6*self.i+6]
        estimated=self.estimator.step(peer)
        stack=np.zeros((2,6));stack[self.i]=hown;stack[1-self.i]=estimated
        hI=(P@stack.ravel()).reshape(2,6)[self.i]
        xd,vd=self.reference.at(self.i,time)
        Aref=self.chart.mapping(self.xr)
        # Power-conjugate generalized wrench, not Euler/angular-velocity mixing.
        Q=Aref.T@hI
        KD=np.array(self.p['KD']); KP=np.array(self.p['KP'])
        if compliance:
            vr=vd+(KP*(xd-self.xr)-Q)/KD
        else:
            self.xr=xd.copy();vr=vd.copy()
            Aref=self.chart.mapping(self.xr)
        x=self.chart.encode(own['pose']); A=self.chart.mapping(x)
        dx=np.linalg.solve(A,own['twist'])
        ev=own['evaluation']
        Vref=Aref@vr
        command,drift,singular=velocity_kinematics(ev.jacobian_q,ev.jacobian_base,own['root_twist'],Vref)
        tau,terms=self.servo.output(command,own['dq'],ev.mass_qq,ev.nonlinear_q)
        extra=dict(carriero_internal=hI,carriero_internal_generalized=Q,
            carriero_estimated_peer=estimated,carriero_own_source=hown,
            carriero_local_geometry=points,carriero_local_grasp=G,
            carriero_reference_pose=self.chart.decode(self.xr),carriero_reference_chart=self.xr.copy(),
            carriero_nominal_chart=xd,carriero_reference_velocity=vr,carriero_reference_twist=Vref,
            carriero_compliance_delta=self.xr-xd,carriero_actual_chart=x,carriero_actual_velocity=dx,
            carriero_reference_error=self.xr-x,
            servo_velocity_command=command,servo_velocity_actual=own['dq'],servo_velocity_error=terms['error'],
            servo_integral_torque=terms['integral'],servo_tau_proportional=terms['proportional'],servo_tau_bias=terms['nonlinear'],
            servo_base_twist=own['root_twist'],servo_base_drift=drift,
            servo_kinematic_reconstruction=ev.jacobian_q@command+drift,
            servo_kinematic_residual=ev.jacobian_q@command+drift-Vref,
            servo_measurement_identity=ev.jacobian_q@own['dq']+drift-own['twist'],
            servo_twist_error=Vref-own['twist'],servo_saturated=np.zeros(6,dtype=bool),
            carriero_jacobian_sigma=singular,
            carriero_power_error=float(Q@vr-hI@(Aref@vr)))
        if compliance: self.xr+=DT*vr
        return tau,extra,dict(wrench=hown.copy(),estimates=estimated.copy())

class CarrieroAdapted:
    def __init__(self,parameters,schedule,local,grasps,compliance=True,start_time=8.5):
        self.parameters=copy.deepcopy(parameters);self.compliance=compliance; self.bus=CausalBus()
        self.charts=[Chart(local['poses'][i]) for i in range(2)]
        self.reference=Reference(schedule,grasps,self.charts)
        self.nodes=[Node(i,parameters,local['poses'][i],grasps,self.reference,self.charts[i]) for i in range(2)]
        # Matched ON/OFF have identical nominal initial references; no Ours
        # adaptive state, holding torque, or hidden servo integral is copied.
        for i,node in enumerate(self.nodes): node.xr=self.reference.at(i,start_time)[0].copy()
    def step(self,time,index,local):
        self.bus.deliver(index); taus=[]; extras=[];payload=[]
        for i,node in enumerate(self.nodes):
            # No node ever receives the other arm's current measurement.
            own=dict(pose=local['poses'][i],twist=local['twists'][i],contact=local['contact'][i],
                J=local['jacobians'][i],root_pose=local['root_poses'][i],
                root_twist=local['root_twists'][i],evaluation=local['evaluations'][i],dq=local['dq'][i])
            t,e,p=node.step(time,own,self.bus.peer(i),self.compliance)
            taus.append(t);extras.append(e);payload.append(p)
        self.bus.publish(index,time,payload)
        extra={key:np.array([e[key] for e in extras]) for key in extras[0]}
        extra['communication_age_s']=np.array([self.bus.age(i,time) for i in range(2)])
        # Synchronous cross-arm data below are diagnostic outputs only.
        extra['carriero_estimator_error_diagnostic']=np.array([
            extras[i]['carriero_estimated_peer']-extras[1-i]['carriero_own_source'] for i in range(2)])
        return np.array(taus),extra
