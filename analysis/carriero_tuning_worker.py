"""Fresh-process simulation wrapper: scalar parameters and read-only diagnostics."""
from __future__ import annotations

import argparse
import copy
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from .composite_reports import write_json


class ConstantPlan:
    def at(self,time):return np.zeros((2,6)),np.zeros((2,6)),np.zeros((2,6))


def interface_probes(output):
    """Numerical interface counterfactuals, never experimental performance data."""
    import mujoco
    from developsuit.published_baselines_v2.communication import CausalBus as LiuBus
    from developsuit.published_baselines_v4.carriero_2025.controller import CausalBus as CarrieroBus,CarrieroAdapted
    from developsuit.published_baselines_v2.liu_adapted.controller import LiuAdapted
    from developsuit.communication.comm100_interface import MinimalEEFPacket,CausalEEFPacketSmoother
    from .carriero_tuning import candidate_plan
    checks={};details={}
    def forbidden(*args,**kw):raise AssertionError('Interface probe cannot advance physics')
    with patch.object(mujoco,'mj_step',forbidden),patch.object(mujoco,'mj_step1',forbidden),patch.object(mujoco,'mj_step2',forbidden):
        for name,cls in [('Liu',LiuBus),('Carriero',CarrieroBus)]:
            bus=cls();payload=[dict(xi=np.arange(6.),wrench=np.arange(6.)) for _ in range(2)]
            bus.publish(0,8.5,payload);payload[0]['xi'][:]=999;payload[0]['wrench'][:]=999
            receive=getattr(bus,'receive',getattr(bus,'deliver',None))
            receive(0);checks[name+'_no_same_tick_delivery']=bus.peer(1) is None
            receive(1);checks[name+'_packet_owns_copy']=np.array_equal(bus.peer(1)['xi'],np.arange(6.))
            for tick in range(1,10):bus.publish(tick,8.5+tick*.001,payload)
            checks[name+'_no_1kHz_publish']=len(bus.events)==2
            checks[name+'_1ms_latency']=abs(bus.age(1,8.501)-.001)<1e-10
        smoother=CausalEEFPacketSmoother(5);pose=np.array([0,0,0,1.,0,0,0]);twist=np.zeros(6)
        smoother.receive(MinimalEEFPacket(0,0,8.5,1,pose,twist),0)
        moved=pose.copy();moved[0]=1
        smoother.receive(MinimalEEFPacket(1,10,8.510,1,moved,twist),10)
        checks['CoMLA_causal_5ms_transition']=smoother.sample(10).eef_pose_world[0]==0 and smoother.sample(15).eef_pose_world[0]==1
        try:smoother.receive(MinimalEEFPacket(2,30,8.530,1,pose,twist),20)
        except ValueError:checks['CoMLA_reject_future_packet']=True
        else:checks['CoMLA_reject_future_packet']=False
        grasps=np.array([[.22,0,0,1.,0,0,0],[-.22,0,0,1.,0,0,0]])
        local=dict(poses=grasps.copy(),twists=np.zeros((2,6)),jacobians=np.tile(np.eye(6),(2,1,1)),
            q=np.zeros((2,6)),dq=np.zeros((2,6)),mass=np.tile(np.eye(6),(2,1,1)),bias=np.zeros((2,6)),
            root_poses=np.tile(pose,(2,1)),root_twists=np.zeros((2,6)),contact=np.ones((2,6)))
        local['evaluations']=[SimpleNamespace(jacobian_q=np.eye(6),jacobian_base=np.eye(6),mass_qq=np.eye(6),nonlinear_q=np.zeros(6)) for _ in range(2)]
        schedule=dict(desired_pose=np.tile(pose,(8600,1)),desired_acceleration=np.zeros((8600,6)))
        carriero=CarrieroAdapted(candidate_plan()[0]['upper'],schedule,local,grasps)
        liu=LiuAdapted.__new__(LiuAdapted)
        liu.p={};liu.Kv=np.array([5e5,2e5,2e5,100,100,100]);liu.plan=ConstantPlan();liu.calibration=dict(grasps=grasps)
        liu.schedule=schedule;liu.bus=LiuBus();liu.correction=np.zeros((2,6));liu.torque_integral=np.zeros((2,6))
        liu.start=8.5;liu.initial_q=np.zeros((2,6));liu.integrated_command=np.zeros((2,6));liu.steps=0
        for name,ctl in [('Liu',liu),('Carriero',carriero)]:
            for tick in range(3):ctl.step(8.5+tick*.001,8500+tick,local)
            a,b=copy.deepcopy(ctl),copy.deepcopy(ctl);changed=copy.deepcopy(local)
            for key in ('poses','twists','contact','dq','mass','bias','root_twists'):
                changed[key][1]+=0.01
            # Same own measurement, plan and delivered peer cache. Changing the
            # other arm's live inputs cannot affect arm0 before a new message.
            ta,_=a.step(8.503,8503,local);tb,_=b.step(8.503,8503,changed)
            error=float(np.max(abs(ta[0]-tb[0])))
            details[name+'_instantaneous_peer_counterfactual_torque_error']=error
            checks[name+'_no_live_peer_feedthrough']=error==0.
    value=dict(status='PASS' if all(checks.values()) else 'FAIL',checks=checks,details=details,physical_steps=0,
        scope='Synthetic local input unit probes only; never used as closed-loop performance results.')
    write_json(output,value)
    return value


def worker(source,method):
    # This loader must run before importing any developsuit module.
    from demo._ch5_3.recording import backend,worker as original_worker
    run=backend(source)
    from developsuit.published_baselines_v4.carriero_2025 import controller as carriero
    from developsuit.controllers import fixed_shape_numerics as numeric
    from developsuit.communication.comm100_interface import CausalEEFPacketSmoother
    import json
    candidate=json.loads((source/'config/STUDY_EFFECTIVE_PARAMETERS.json').read_text())
    audit=dict(method=method,candidate=candidate['id'],upper=candidate['upper'],servo=candidate['servo'],
        PI_calls=0,PI_equation_max_error=0.,upper_calls=0,upper_equation_max_error=0.,
        CoMLA_primary_calls=0,CoMLA_peer_view_mismatch_count=0,CoMLA_future_packet_count=0,
        core_law_modified=False,source_files_modified=False)
    original_pi=carriero.VelocityPI.output;original_node=carriero.Node.step
    def measured_pi(self,command,actual,mass,nonlinear):
        before=self.integral_torque.copy();error=command-actual
        expected_integral=before+.001*mass@(candidate['servo']['ki_per_s2']*error)
        expected_tau=nonlinear+mass@(candidate['servo']['kv_per_s']*error)+expected_integral
        value=original_pi(self,command,actual,mass,nonlinear)
        residual=max(float(np.max(abs(self.integral_torque-expected_integral))),float(np.max(abs(value[0]-expected_tau))))
        audit['PI_calls']+=1;audit['PI_equation_max_error']=max(audit['PI_equation_max_error'],residual)
        if residual>1e-9:raise AssertionError('Effective velocity PI gains do not match frozen candidate')
        return value
    def measured_node(self,*args,**kw):
        value=original_node(self,*args,**kw);extra=value[1]
        expected=(extra['carriero_nominal_chart']-extra['carriero_reference_chart'])*np.asarray(candidate['upper']['KP'])-extra['carriero_internal_generalized']
        # Recover the nominal derivative, never from future physical data.
        vd=self.reference.at(self.i,args[0] if args else kw['time'])[1]
        expected=vd+expected/np.asarray(candidate['upper']['KD'])
        residual=float(np.max(abs(expected-extra['carriero_reference_velocity'])))
        audit['upper_calls']+=1;audit['upper_equation_max_error']=max(audit['upper_equation_max_error'],residual)
        if residual>1e-10:raise AssertionError('Upper admittance gains do not match frozen candidate')
        return value
    views={};original_sample=CausalEEFPacketSmoother.sample;original_local=numeric.FixedShapePrimary.local
    def sample(self,tick):
        view=original_sample(self,tick)
        views[1-self._target_packet.sender_arm]=view
        if view.target_packet_tick>tick:audit['CoMLA_future_packet_count']+=1
        return view
    def primary(self,*args,**kwargs):
        arm=kwargs['arm'];view=views[arm]
        okay=np.array_equal(kwargs['paired_eef_poses_world'][1-arm],view.eef_pose_world) and np.array_equal(kwargs['paired_eef_twists_world'][1-arm],view.eef_twist_world)
        audit['CoMLA_primary_calls']+=1
        if not okay:audit['CoMLA_peer_view_mismatch_count']+=1;raise AssertionError('Primary bypassed cached peer view')
        return original_local(self,*args,**kwargs)
    status=None
    try:
        with ExitStack() as stack:
            if method=='Carriero':
                stack.enter_context(patch.dict(carriero.SERVO,candidate['servo']))
                stack.enter_context(patch.object(carriero.VelocityPI,'output',measured_pi))
                stack.enter_context(patch.object(carriero.Node,'step',measured_node))
                write_json(source/'audit/Carriero_effective_runtime_gains.json',dict(parameters=candidate,effective_SERVO=carriero.SERVO))
            if method=='Proposed':
                stack.enter_context(patch.object(CausalEEFPacketSmoother,'sample',sample))
                stack.enter_context(patch.object(numeric.FixedShapePrimary,'local',primary))
            status=original_worker(source,method)
    finally:
        good=(status is not None and status.get('status')=='complete')
        if method=='Carriero':good &= audit['PI_calls']==audit['upper_calls']==33000
        if method=='Proposed':good &= audit['CoMLA_primary_calls']==33000 and audit['CoMLA_peer_view_mismatch_count']==audit['CoMLA_future_packet_count']==0
        audit['status']='PASS' if good else 'FAIL'
        write_json(source/'audit'/f'{method}_runtime_law_and_information_audit.json',audit)
    return 0 if audit['status']=='PASS' else 2


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--probe',type=Path);p.add_argument('--data',type=Path);p.add_argument('--method',choices=('Proposed','Liu','Carriero'))
    a=p.parse_args()
    if a.probe:return 0 if interface_probes(a.probe)['status']=='PASS' else 2
    return worker(a.data.resolve(),a.method)


if __name__=='__main__':raise SystemExit(main())
