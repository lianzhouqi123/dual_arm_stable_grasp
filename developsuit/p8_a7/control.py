"""Experimental REF1 port switches; G1 comes solely from production code."""
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from developsuit.controllers import local_fullband_admittance_fast as fast
from developsuit.controllers import fixed_shape_numerics as numeric
from developsuit.controllers.common_centered_eef_admittance_v1 import execute_incremental_arm_reference
from developsuit.p8_a5.control import ArchitectureAdapter
from .reference import RelativeReference

CONFIGS={
    'V0':dict(label='G1-only',unified=False,use_force_driven_relative_reference=False,use_actual_relative_error_feedback=False),
    'V1':dict(label='G1+REF1-FULL',unified=True,use_force_driven_relative_reference=True,use_actual_relative_error_feedback=True),
    'V2':dict(label='G1+REF1-ZERO-REFERENCE',unified=True,use_force_driven_relative_reference=False,use_actual_relative_error_feedback=True),
    'V3':dict(label='G1+REF1-FEEDFORWARD-ONLY',unified=True,use_force_driven_relative_reference=True,use_actual_relative_error_feedback=False),
    'V4':dict(label='G1+REF1-ZERO-FF',unified=True,use_force_driven_relative_reference=False,use_actual_relative_error_feedback=False),
}


class AblationAdapter(ArchitectureAdapter):
    def __init__(self,rt,name):
        super().__init__(rt,name);self.spec=CONFIGS[name];self.unified=self.spec['unified']
        self.relative=RelativeReference(self.grasps,self.com,rt._natural_hz,
            **{k:self.spec[k] for k in ('use_force_driven_relative_reference','use_actual_relative_error_feedback')})

    def reset(self):
        super().reset();self.details=[None,None];self.relative_sample=None

    def __enter__(self):
        super().__enter__();added=[]
        original_primary=self.rt.controller.local
        def primary(**kwargs):
            result=original_primary(**kwargs);p=result['v3_probe'];arm=kwargs['arm'];estimate=kwargs['estimate']
            ac=np.linalg.solve(p['T_C'],p['a_C_self']-p['T_C_dot']@p['V_o'])
            rc=estimate.payload_COM_est-estimate.object_pose_est[:3]
            old_error=np.r_[np.cross(ac[3:],rc)+np.cross(p['V_o'][3:],np.cross(p['V_o'][3:],rc)),np.zeros(3)]
            self.details[arm]=dict(**{k:np.asarray(p[k]).copy() for k in
                ('e_C','V_tilde_C','a_C_desired','a_C_eq','a_C_self','a_C_star','a_o_star','V_o','T_C','T_C_dot','W_o_desired','a_bias')},
                a_o_self=ac,mapping_error_original=old_error,mapping_error_executed=np.zeros(6),
                actual_pose=np.asarray(kwargs['paired_eef_poses_world'][arm]).copy(),actual_twist=np.asarray(kwargs['paired_eef_twists_world'][arm]).copy(),
                object_pose_est=estimate.object_pose_est.copy(),payload_COM_est=estimate.payload_COM_est.copy(),
                relative_nominal_error=result['relative_error'].copy())
            return result
        added.append(patch.object(self.rt.controller,'local',primary))
        if self.unified:
            original_zero=numeric.zero_reference
            def zero(*args,**kwargs):
                result=original_zero(*args,**kwargs);poses,twists,acc=map(np.asarray,args[:3])
                if self.rt.offset%10==0:
                    self.relative.receive(self.rt.offset,poses,twists,self.rt.hf_nodes,
                        np.asarray([d['actual_pose'] for d in self.details]),np.asarray([d['actual_twist'] for d in self.details]),
                        self.R,self.omega,self.alpha)
                    self.network.append(dict(tick=self.rt.offset,time=float(self.rt.data.time),
                        reference_jet=self.relative.packet['ref'].copy(),raw_reference_jet=self.relative.packet['raw_ref'].copy(),
                        actual_jet=self.relative.packet['actual'].copy(),
                        use_force_driven_relative_reference=self.relative.use_force_driven_relative_reference,
                        use_actual_relative_error_feedback=self.relative.use_actual_relative_error_feedback))
                self.relative_sample=self.relative.sample(self.rt.offset,poses,twists,acc,self.R,self.omega,self.alpha)
                result.update({k:self.relative_sample[k].copy() for k in ('pose','twist','acceleration')});return result
            def local(pose,twist,acceleration,x,v,a):
                arm=len(self.executions)
                return tuple(self.relative_sample[k][arm].copy() for k in ('pose','twist','acceleration'))
            def execute(*args,**kwargs):
                arm=len(self.executions);correction=self.relative_sample['correction'][arm]
                target=np.asarray(args[6])+correction
                result=execute_incremental_arm_reference(*args[:3],*args[:3],target,*args[7:],natural_hz=0.,jacobian_damping=kwargs['jacobian_damping'])
                delta_pose=np.r_[np.asarray(args[3])[:3]-np.asarray(args[0])[:3],
                    (Rotation.from_quat(np.asarray(args[3])[[4,5,6,3]])*Rotation.from_quat(np.asarray(args[0])[[4,5,6,3]]).inv()).as_rotvec()]
                result.update(delta_pose=delta_pose,delta_velocity=np.asarray(args[4])-args[1],delta_acceleration=np.asarray(args[5])-args[2],reference_acceleration_correction=correction.copy())
                self.executions.append(dict(**{k:np.asarray(v).copy() for k,v in result.items()},
                    reaching_delta_a=np.zeros(6),reaching_delta_tau=np.zeros(6),reaching_used_body=self.primary[arm]['reaching_body'].copy(),
                    mass=np.asarray(args[7]).copy(),J=np.asarray(args[8]).copy()))
                return result
            added.extend((patch.object(numeric,'zero_reference',zero),patch.object(numeric,'local_reference',local),
                          patch.object(fast,'execute_incremental_arm_reference',execute)))
        for p in added:p.start()
        self.patches.extend(added);return self

    def arrays(self):
        out=super().arrays()
        for key in self.details[0]:out[key]=np.asarray([d[key] for d in self.details])
        out['mapping_error_common']=out['mapping_error_original'].sum(axis=0)/np.sqrt(2)
        out['mapping_error_relative']=(out['mapping_error_original'][0]-out['mapping_error_original'][1])/np.sqrt(2)
        out['REF_enabled']=self.unified
        if self.unified:
            out.update({'REF_'+k:np.asarray(v).copy() for k,v in self.relative_sample.items() if k not in ('pose','twist','acceleration')})
            out['coord_epoch']=self.relative.epoch;out['coord_age_s']=(self.rt.offset-1-self.relative.epoch)*.001
        else:out['coord_age_s']=-1.
        return out

    def state(self):return dict(config=self.name,spec=self.spec,relative=self.relative.state(),production_G1=True)

    def suspend(self):
        for p in reversed(self.patches):p.stop()

    def resume(self):
        for p in self.patches:p.start()
