"""One REF1 implementation with two independent, logged port switches."""
import numpy as np
from developsuit.p8_a6.reference import RelativeReference as PacketReference,SQRT2
from developsuit.p8_a5.kinematics import motion_jets,from_common
from developsuit.controllers.local_admittance_primitives import compose_local


class RelativeReference(PacketReference):
    def __init__(self,grasps,com,hz=2.5,*,use_force_driven_relative_reference=True,use_actual_relative_error_feedback=True):
        super().__init__(grasps,com,hz)
        self.use_force_driven_relative_reference=bool(use_force_driven_relative_reference)
        self.use_actual_relative_error_feedback=bool(use_actual_relative_error_feedback)

    def receive(self,*args,**kwargs):
        super().receive(*args,**kwargs)
        self.packet['raw_ref']=self.packet['ref'].copy()
        if not self.use_force_driven_relative_reference:
            self.packet['ref']=np.zeros_like(self.packet['ref'])
            self.ref=np.zeros_like(self.ref)

    def sample(self,tick,nominal_poses,nominal_twists,nominal_acc,R,omega,alpha):
        if self.epoch is None or not 0<=tick-self.epoch<10:raise RuntimeError('missing/future/stale relative packet')
        age=(tick-self.epoch)*.001
        z,v,a=self.ref
        ref=np.asarray([z+age*v+.5*age**2*a,v+age*a,a])
        actual=np.asarray([self.actual[0]+age*self.actual[1],self.actual[1]])
        error=ref[:2]-actual
        feedback=2*self.omega*error[1]+self.omega**2*error[0]
        if not self.use_actual_relative_error_feedback:feedback=np.zeros(6)
        references=[];raw=[]
        for arm,sign in enumerate((1.,-1.)):
            _,Ti=motion_jets(R,omega,alpha,self.grasps[arm,:3]-self.com)
            xva=from_common(*(sign*ref/SQRT2),Ti)
            references.append(compose_local(nominal_poses[arm],nominal_twists[arm],nominal_acc[arm],*xva))
            controlled=ref.copy();controlled[2]+=feedback
            cxva=from_common(*(sign*controlled/SQRT2),Ti)
            controlled_reference=compose_local(nominal_poses[arm],nominal_twists[arm],nominal_acc[arm],*cxva)
            raw.append(controlled_reference[2]-nominal_acc[arm])
        raw=np.asarray(raw);correction=raw-raw.mean(axis=0)
        return dict(pose=np.asarray([r[0] for r in references]),twist=np.asarray([r[1] for r in references]),
            acceleration=np.asarray([r[2] for r in references]),correction=correction,
            relative_reference_jet=ref,relative_actual_jet=actual,relative_error_jet=error,
            relative_feedforward=ref[2].copy(),relative_feedback=feedback,relative_command=ref[2]+feedback,
            preprojection_correction=raw,age_s=age,
            use_force_driven_relative_reference=self.use_force_driven_relative_reference,
            use_actual_relative_error_feedback=self.use_actual_relative_error_feedback)

    def state(self):
        return dict(super().state(),use_force_driven_relative_reference=self.use_force_driven_relative_reference,
                    use_actual_relative_error_feedback=self.use_actual_relative_error_feedback)
