"""Offline common projection and packet-boundary diagnostics."""
import numpy as np
from scipy.spatial.transform import Rotation
from developsuit.p4_s3b.common import write
from developsuit.controllers.local_admittance_primitives import compose_local
from developsuit.p8_a5.kinematics import motion_jets,to_common
from .run import STATES


def reference_diagnostics(out,arrays):
    results={}
    for state in STATES:
        z=arrays[state+'/H0'];nom=z['nominal_eef_pose'][0];actual=z['actual_eef_pose'][0]
        nv=z['nominal_eef_twist'][0];na=z['nominal_eef_acceleration'][0]
        def errors(target):
            values=[]
            for arm in range(2):
                a=target[arm];b=actual[arm]
                values.append(np.r_[a[:3]-b[:3],(Rotation.from_quat(a[[4,5,6,3]])*Rotation.from_quat(b[[4,5,6,3]]).inv()).as_rotvec()])
            return np.asarray(values)
        base=errors(nom);cases={}
        raw=np.asarray(z['hf_applied_reference_pose'][0])
        def project(target):
            delta=errors(target)-base
            return dict(per_arm_error_increment=delta,Common_error_increment=delta.sum(axis=0)/np.sqrt(2),Relative_error_increment=(delta[0]-delta[1])/np.sqrt(2))
        cases['actual_admittance_reference']=project(raw)
        for label,x in (('ideal_antisymmetric_translation',np.array([.0002,-.0001,.0003,0,0,0])),
                        ('ideal_antisymmetric_rotation',np.array([0,0,0,.001,-.002,.0005]))):
            target=np.asarray([compose_local(nom[i],nv[i],na[i],s*x,np.zeros(6),np.zeros(6))[0] for i,s in enumerate((1.,-1.))])
            cases[label]=project(target)
        # Full H0 reference-increment split over the actual 2s data.
        dp=z['exec_delta_pose'];dv=z['exec_delta_velocity'];da=z['exec_delta_acceleration']
        results[state]=dict(initial_state_projection=cases,
            reference_increment_common_axis_RMS={k:np.sqrt(np.mean(((v[:,0]+v[:,1])/np.sqrt(2))**2,axis=0)) for k,v in (('pose',dp),('velocity',dv),('acceleration',da))},
            reference_increment_relative_axis_RMS={k:np.sqrt(np.mean(((v[:,0]-v[:,1])/np.sqrt(2))**2,axis=0)) for k,v in (('pose',dp),('velocity',dv),('acceleration',da))},
            REF_packet_boundaries={})
        for name in ('REF1','G1+REF1'):
            q=arrays[state+'/'+name]
            if not len(q.get('time',[])):continue
            tick=q['global_index']-8500;idx=np.flatnonzero((tick%10==0)&(np.arange(len(tick))>0))
            # Difference from the previous packet's next-tick Taylor prediction
            # measures the actual discrete re-anchoring jump, not task motion.
            previous=q['exec_REF_relative_reference_jet'][idx-1]
            expected=previous.copy();expected[:,0]+=previous[:,1]*.001+.5*previous[:,2]*.001**2
            expected[:,1]+=previous[:,2]*.001
            jump=q['exec_REF_relative_reference_jet'][idx]-expected
            results[state]['REF_packet_boundaries'][name]=dict(count=len(idx),
                relative_reference_jet_jump_axis_RMS=np.sqrt(np.mean(jump**2,axis=0)),
                relative_reference_jet_jump_axis_peak=np.max(abs(jump),axis=0),
                sync_torque_rate_RMS_Nm_s=float(np.sqrt(np.mean(q['torque_rate_actual'][idx]**2))),
                nonsync_torque_rate_RMS_Nm_s=float(np.sqrt(np.mean(q['torque_rate_actual'][tick%10!=0]**2))))
    write(out/'REFERENCE_COMMON_RELATIVE_DIAGNOSTICS.json',results)
