"""One n-arm reference/acceleration interface with explicit coordinate mode."""
import numpy as np
from developsuit.g2b_n3.relative import CoordinatedReference,owned_message as old_message
from developsuit.g2b_n3.network import Message
from developsuit.controllers.relative_admittance_reference import motion_jets,from_common
from developsuit.controllers.local_admittance_primitives import compose_local
from .geometry import to_world_com,from_world_com,actual_world_com
from .common import DT

def owned_message(arm,tick,timestamp,node,pose,twist,nominal_pose,nominal_twist,grasp,com,R,omega,alpha):
    if getattr(node,'relative_coordinate_mode','SE3_LOG')=='SE3_LOG':return old_message(arm,tick,timestamp,node,pose,twist,nominal_pose,nominal_twist,grasp,com,R,omega,alpha)
    rbody=grasp[:3]-com;ref=to_world_com(np.array([node.x,node.v,node.acceleration]),R,omega,alpha,rbody)
    actual=actual_world_com(pose,twist,nominal_pose,nominal_twist,R,omega,alpha,rbody)
    return Message(arm,tick//10,tick,timestamp,2,np.r_[ref.ravel(),actual.ravel()])

class InterfaceReference(CoordinatedReference):
    def __init__(self,*args,coordinate='SE3_LOG',**kw):
        super().__init__(*args,projection='legacy_eef',**kw);self.coordinate=coordinate
    def map_one(self,jet,arm,R,omega,alpha):
        radius=self.grasps[arm,:3]-self.com
        if self.coordinate=='PAPER_WORLD_COM':return from_world_com(jet,R,omega,alpha,radius)
        _,inverse=motion_jets(R,omega,alpha,radius);return np.array(from_common(*jet,inverse))
    def map_local(self,modal,R,omega,alpha):
        owned=np.einsum('ia,jak->ijk',self.H,modal)
        return np.array([self.map_one(j,i,R,omega,alpha) for i,j in enumerate(owned)])
    def sample(self,*args,**kwargs):
        result=self._sample(*args,**kwargs);self.last_reference=result['relative_reference_jet'].copy();self.last_command=result['relative_command'].copy();return result
    def _sample(self,tick,nominal_poses,nominal_twists,nominal_acc,R,omega,alpha):
        if self.coordinate=='SE3_LOG':return super().sample(tick,nominal_poses,nominal_twists,nominal_acc,R,omega,alpha)
        epoch,messages=self.round.sample(tick);age=(tick-epoch)*DT
        refs=np.array([m.values[:18].reshape(3,6) for m in messages]);actuals=np.array([m.values[18:].reshape(2,6) for m in messages])
        r=np.einsum('ia,ijk->jak',self.H,refs);a=np.einsum('ia,ijk->jak',self.H,actuals)
        ref=np.array([r[0]+age*r[1]+.5*age**2*r[2],r[1]+age*r[2],r[2]]);actual=np.array([a[0]+age*a[1],a[1]])
        error=ref[:2]-actual;vp=self.settings.velocity_gain_multiplier*(2*self.omega)*error[1]
        pp=self.settings.position_gain_multiplier*self.omega**2*error[0];feedback=vp+pp;command=ref[2]+feedback
        owned=np.einsum('ia,jak->ijk',self.H,ref);controlled=ref.copy();controlled[2]+=feedback
        owned_control=np.einsum('ia,jak->ijk',self.H,controlled);references=[];raw=[];command_xva=[]
        for i in range(self.n):
            jet=self.map_one(owned[i],i,R,omega,alpha);references.append(compose_local(nominal_poses[i],nominal_twists[i],nominal_acc[i],*jet))
            jet=self.map_one(owned_control[i],i,R,omega,alpha);command_xva.append(jet)
            raw.append(compose_local(nominal_poses[i],nominal_twists[i],nominal_acc[i],*jet)[2]-nominal_acc[i])
        raw=np.array(raw);correction=raw-raw.mean(axis=0)
        return dict(pose=np.array([v[0] for v in references]),twist=np.array([v[1] for v in references]),acceleration=np.array([v[2] for v in references]),
            correction=correction,relative_reference_jet=ref,relative_actual_jet=actual,relative_error_jet=error,
            relative_feedforward=ref[2].copy(),relative_position_feedback=pp,relative_velocity_feedback=vp,relative_feedback=feedback,relative_command=command,
            preprojection_correction=raw,age_s=age,COM_reference_owned=owned,COM_command_owned=owned_control,
            COM_acceleration_correction=self.H@command,COM_acceleration_mean=np.mean(self.H@command,axis=0),command_xva=np.array(command_xva))
