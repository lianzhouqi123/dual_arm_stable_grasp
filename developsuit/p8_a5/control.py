"""One adapter for six single-factor candidates; no alternate controller copy."""
from __future__ import annotations
import copy
import inspect
from unittest.mock import patch
import numpy as np
from developsuit.controllers import local_fullband_admittance_fast as fast
from developsuit.controllers import fixed_shape_numerics as numeric
from developsuit.controllers.rbf_v3 import rigid_grasp_acceleration
from developsuit.runtime.local_fullband_runtime import frozen as f
from .kinematics import (CommonPredictor,motion_jets,to_common,from_common,
                         acceleration_to_shared,acceleration_from_shared)


class ArchitectureAdapter:
    def __init__(self,rt,name):
        self.rt,self.name=rt,name;self.patches=[];self.data={};self.primary=[None,None]
        self.evaluations=[None,None];self.own_estimates=[None,None];self.executions=[]
        self.network=[];self.motion_messages=[];self.common=CommonPredictor()
        self.e_epoch=None;self.e_own=None;self.e_mean=None
        self.com=np.asarray(rt.calibration['com']);self.grasps=np.asarray(rt.calibration['grasps'])

    def reset(self):
        self.data={};self.primary=[None,None];self.evaluations=[None,None]
        self.own_estimates=[None,None];self.executions=[];self.proposals=[None,None]
        self.accepted_request=None
        index=f.TAKEOVER_INDEX+self.rt.offset
        p=self.rt.schedule['desired_pose'][index]
        self.R=f.quat2mat(p[3:]);self.pCOM=p[:3]+self.R@self.com
        self.omega=self.rt.schedule['desired_twist'][index,3:]
        self.alpha=self.rt.schedule['desired_acceleration'][index,3:]

    def __enter__(self):
        rt=self.rt
        original_observe=rt.wrench_estimator.estimate
        def observe(packets):
            result=original_observe(packets);self.data['contact']=result.copy();return result
        original_primary=rt.controller.local
        def primary(**kwargs):
            result=original_primary(**kwargs);arm=kwargs['arm'];p=result['v3_probe']
            J=kwargs['own_jacobian'];estimate=kwargs['estimate'];self.own_estimates[arm]=estimate
            self.evaluations[arm]=kwargs['arm_evaluation']
            reaching_eef=rigid_grasp_acceleration(estimate,np.linalg.solve(p['T_C'],p['delta_a_C_reach_filtered']),np.zeros(6),arm)
            point=np.asarray(kwargs['paired_eef_poses_world'][arm,:3]).copy()
            body=acceleration_to_shared(reaching_eef,point,self.R,self.pCOM)
            self.primary[arm]=dict(bias=np.asarray(kwargs['own_bias_nominal']).copy(),
                static_combined=result['tau_static'].copy(),static_payload=result['tau_static_payload'].copy(),
                nominal_self=p['tau_self'].copy(),nominal_qdd=p['qdd_star'].copy(),
                P=J.T@(result['u_P']/f.SQRT2),D=J.T@(result['u_D']/f.SQRT2),
                desired_contact=(result['static_contact']+result['u_P']/f.SQRT2).copy(),
                a_eef_self=p['a_eef_self'].copy(),reaching_filtered=p['delta_a_C_reach_filtered'].copy(),
                reaching_raw=p['delta_a_C_reach'].copy(),reaching_raw_effort=p['u_reach'].copy(),
                reaching_eef=reaching_eef,reaching_body=body,eef_point=point,s_C=p['s_C'].copy())
            if self.name=='E1' and arm==1 and rt.offset%10==0:
                self.e_own=np.asarray([q['reaching_body'] for q in self.primary]);self.e_mean=self.e_own.mean(axis=0)
                self.e_epoch=rt.offset
                self.network.append(dict(tick=rt.offset,time=float(rt.data.time),kind='E1',
                    body=self.e_own.copy(),mean=self.e_mean.copy(),R=self.R.copy(),point=self.pCOM.copy()))
            return result
        original_execute=fast.execute_incremental_arm_reference
        def execute(*args,**kwargs):
            arm=len(self.executions);p=self.primary[arm]
            actual=list(args);reach_delta=np.zeros(6);used_body=p['reaching_body'].copy()
            if self.name=='E1':
                if self.e_epoch is None:raise RuntimeError('no E1 epoch')
                used_body=p['reaching_body']-self.e_own[arm]+self.e_mean
                used_eef=acceleration_from_shared(used_body,p['eef_point'],self.R,self.pCOM)
                reach_delta=used_eef-p['reaching_eef'];actual[6]=np.asarray(args[6])+reach_delta
            result=original_execute(*actual,**kwargs)
            J=np.asarray(args[8]);M=np.asarray(args[7]);lam=kwargs['jacobian_damping']
            # Read-only linear contribution, not a shadow controller proposal.
            reaching_tau=M@(J.T@np.linalg.solve(J@J.T+lam**2*np.eye(6),reach_delta))
            self.executions.append(dict(**{k:np.asarray(v).copy() for k,v in result.items()},
                reaching_delta_a=reach_delta,reaching_delta_tau=reaching_tau,reaching_used_body=used_body,
                mass=M.copy(),J=J.copy()))
            return result
        self.patches.extend((patch.object(rt.wrench_estimator,'estimate',observe),
                             patch.object(rt.controller,'local',primary),
                             patch.object(fast,'execute_incremental_arm_reference',execute)))
        for arm,node in enumerate(rt.locals):
            original=node.propose
            def propose(*,_arm=arm,_original=original,**kwargs):
                if not np.array_equal(kwargs['qddot_star'],self.executions[_arm]['qdd_star']):
                    raise RuntimeError('RBF did not consume actual modified qdd_star')
                result=_original(**kwargs)
                self.proposals[_arm]={k:np.asarray(result[k]).copy() for k in ('tau_E','tau_Ks','tau_B','delta_hat','s_E','qdot_r')}
                return result
            self.patches.append(patch.object(node,'propose',propose))
        original_publish=rt._publish
        def publish(poses,twists):
            result=original_publish(poses,twists)
            self.motion_messages.append(dict(tick=rt.offset,time=float(rt.data.time),poses=poses.copy(),twists=twists.copy()))
            return result
        self.patches.append(patch.object(rt,'_publish',publish))
        original_protocol=f._apply_frozen_plant_protocol
        def protocol(*args,**kwargs):
            frame=inspect.currentframe().f_back
            self.accepted_request=frame.f_locals['applied'].copy();del frame
            return original_protocol(*args,**kwargs)
        self.patches.append(patch.object(f,'_apply_frozen_plant_protocol',protocol))
        if self.name=='D1':
            original_zero=numeric.zero_reference;original_local=numeric.local_reference
            def zero(*args,**kwargs):
                result=original_zero(*args,**kwargs);self.nominal_poses=np.asarray(args[0])
                if rt.offset%10==0:
                    jets=[]
                    for arm,node in enumerate(rt.hf_nodes):
                        T,_=motion_jets(self.R,self.omega,self.alpha,self.grasps[arm,:3]-self.com)
                        jets.append(to_common(node.x,node.v,node.acceleration,T))
                    packet=np.asarray(jets) # arm, derivative order, dimension
                    mean=packet.mean(axis=0)
                    self.common.receive(rt.offset,*mean)
                    self.network.append(dict(tick=rt.offset,time=float(rt.data.time),kind='D1',
                        jet=packet,mean=mean,R=self.R.copy(),point=self.pCOM.copy()))
                self.data['D_common_jet']=np.asarray(self.common.sample(rt.offset))
                return result
            def local(pose,twist,acceleration,x,v,a):
                distances=np.linalg.norm(self.nominal_poses[:,:3]-np.asarray(pose)[:3],axis=1)
                arm=int(np.argmin(distances))
                if distances[arm]>1e-10:raise RuntimeError('D1 nominal EEF owner mismatch')
                T,Ti=motion_jets(self.R,self.omega,self.alpha,self.grasps[arm,:3]-self.com)
                raw=np.asarray(to_common(x,v,a,T));relative=raw-self.data['D_common_jet']
                projected=from_common(*relative,Ti)
                self.data.setdefault('D_raw_jet',np.zeros((2,3,6)))[arm]=raw
                self.data.setdefault('D_relative_jet',np.zeros((2,3,6)))[arm]=relative
                self.data.setdefault('D_executed_xva',np.zeros((2,3,6)))[arm]=projected
                return original_local(pose,twist,acceleration,*projected)
            self.patches.extend((patch.object(numeric,'zero_reference',zero),patch.object(numeric,'local_reference',local)))
        for p in self.patches:p.start()
        return self

    def __exit__(self,*args):
        for p in reversed(self.patches):p.stop()

    def arrays(self):
        def ps(key):return np.asarray([p[key] for p in self.primary])
        def es(key):return np.asarray([e[key] for e in self.executions])
        def rs(key):return np.asarray([r[key] for r in self.proposals])
        out={k:ps(k) for k in ('bias','static_combined','static_payload','nominal_self','nominal_qdd','P','D',
            'desired_contact','a_eef_self','reaching_filtered','reaching_raw','reaching_raw_effort','reaching_eef','reaching_body','s_C')}
        out.update({k:es(k) for k in ('delta_pose','delta_velocity','delta_acceleration','reference_acceleration_correction',
            'a_eef_self','qdd_star','tau_self','task_accel_reconstruction_residual','reaching_delta_a','reaching_delta_tau','reaching_used_body','mass','J')})
        out.update({'rbf_'+k:rs(k) for k in self.proposals[0]})
        out['nominal_a_eef_self']=ps('a_eef_self')
        out['admittance_tau_self']=out['tau_self']-out['nominal_self']-out['reaching_delta_tau']
        out['requested']=self.accepted_request.copy()
        reconstruction=(out['bias']+(out['static_combined']-out['nominal_self']+out['tau_self'])+out['P']+out['D']+np.zeros((2,6)))+out['rbf_tau_E']
        out['torque_closure']=reconstruction.reshape(12)-out['requested']
        out['reaching_disagreement_before']=out['reaching_body'][0]-out['reaching_body'][1]
        out['reaching_disagreement_after']=out['reaching_used_body'][0]-out['reaching_used_body'][1]
        out['coord_epoch']=self.e_epoch if self.name=='E1' else self.common.epoch if self.name=='D1' else -1
        out['coord_age_s']=(self.rt.offset-1-out['coord_epoch'])*.001 if self.name in ('D1','E1') else -1.
        # Runtime offset has advanced by one after the successful native step.
        out.update({k:v for k,v in self.data.items() if k.startswith('D_')})
        return out

    def state(self):
        return dict(config=self.name,D_epoch=self.common.epoch,D_coefficients=self.common.coefficients,
                    E_epoch=self.e_epoch,E_own=self.e_own,E_mean=self.e_mean)
