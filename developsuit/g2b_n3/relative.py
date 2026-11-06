"""Generic orthonormal Relative modes; explicit legacy projection diagnostic."""
import numpy as np
from developsuit.controllers.relative_admittance_reference import motion_jets,to_common,from_common,actual_departure
from developsuit.controllers.local_admittance_primitives import compose_local
from .common import helmert,DT
from .network import Message,AlignedRound


def owned_message(arm,tick,timestamp,node,pose,twist,nominal_pose,nominal_twist,grasp,com,R,omega,alpha):
    T,_=motion_jets(R,omega,alpha,grasp[:3]-com)
    ref=to_common(node.x,node.v,node.acceleration,T)
    actual=actual_departure(pose,twist,nominal_pose,nominal_twist,T)
    return Message(arm,tick//10,tick,timestamp,2,np.r_[np.asarray(ref).ravel(),actual.ravel()])


class CoordinatedReference:
    def __init__(self,grasps,com,settings,projection='com'):
        self.grasps=np.asarray(grasps);self.com=np.asarray(com);self.n=len(grasps)
        self.H=helmert(self.n);self.settings=settings;self.omega=2*np.pi*settings.natural_hz
        self.round=AlignedRound(self.n);self.projection=projection
        if projection not in ('com','legacy_eef'):raise ValueError('explicit projection required')

    def receive(self,wire,tick):self.round.receive(wire,tick)

    def sample(self,tick,nominal_poses,nominal_twists,nominal_acc,R,omega,alpha):
        epoch,messages=self.round.sample(tick);age=(tick-epoch)*DT
        refs=np.asarray([m.values[:18].reshape(3,6) for m in messages]);actuals=np.asarray([m.values[18:].reshape(2,6) for m in messages])
        # Fixed Helmert columns exactly fix n2 and n3 normalization and signs.
        r=np.einsum('ia,ijk->jak',self.H,refs);a=np.einsum('ia,ijk->jak',self.H,actuals)
        ref=np.array([r[0]+age*r[1]+.5*age**2*r[2],r[1]+age*r[2],r[2]])
        actual=np.array([a[0]+age*a[1],a[1]])
        error=ref[:2]-actual
        vp=self.settings.velocity_gain_multiplier*(2*self.omega)*error[1]
        pp=self.settings.position_gain_multiplier*self.omega**2*error[0]
        feedback=vp+pp;command=ref[2]+feedback
        owned_ref=np.einsum('ia,jak->ijk',self.H,ref)
        controlled=ref.copy();controlled[2]+=feedback
        owned_command=np.einsum('ia,jak->ijk',self.H,controlled)
        references=[];raw=[];relative_control_xva=[]
        for i in range(self.n):
            _,inverse=motion_jets(R,omega,alpha,self.grasps[i,:3]-self.com)
            xva=from_common(*owned_ref[i],inverse)
            references.append(compose_local(nominal_poses[i],nominal_twists[i],nominal_acc[i],*xva))
            command_xva=from_common(*owned_command[i],inverse);relative_control_xva.append(command_xva)
            composed=compose_local(nominal_poses[i],nominal_twists[i],nominal_acc[i],*command_xva)
            raw.append(composed[2]-nominal_acc[i])
        raw=np.asarray(raw)
        # Correct policy already excludes Common before geometric EEF mapping.
        # Legacy mode exists ONLY as a matched negative/compatibility diagnostic.
        correction=raw if self.projection=='com' else raw-raw.mean(axis=0)
        return dict(pose=np.asarray([x[0] for x in references]),twist=np.asarray([x[1] for x in references]),
            acceleration=np.asarray([x[2] for x in references]),correction=correction,
            relative_reference_jet=ref,relative_actual_jet=actual,relative_error_jet=error,
            relative_feedforward=ref[2].copy(),relative_position_feedback=pp,relative_velocity_feedback=vp,
            relative_feedback=feedback,relative_command=command,preprojection_correction=raw,age_s=age,
            COM_reference_owned=owned_ref,COM_command_owned=owned_command,COM_acceleration_correction=self.H@command,
            COM_acceleration_mean=np.mean(self.H@command,axis=0),command_xva=np.asarray(relative_control_xva))
