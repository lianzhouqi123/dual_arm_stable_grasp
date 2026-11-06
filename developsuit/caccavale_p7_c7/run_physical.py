"""Matched real MuJoCo windows, one formula and the frozen C6 execution chain."""
import json,time,traceback
import mujoco
import numpy as np
from .common import *
from .controller import CaccavaleAdapted,rot,rotate6,cross6,com_plan
from .check_candidate import dynamic_state
from developsuit.caccavale_2008.run_short import checkpoint
from developsuit.published_baselines_v2.common import load_data,clone_setup,Measurements,hard_safety,apply,pack


class Session:
    def __init__(self,state,mode='C3'):
        self.state=state;self.mode=mode;self.p=parameters();self.folder=OUT/'short_windows'/state/(mode+'-DERIVED')
        assert not self.folder.exists(),'Do not overwrite a physical branch'
        self.folder.mkdir(parents=True)
        self.m=mujoco.MjModel.from_xml_path(str(plant.XML_DEFAULT));self.m.opt.timestep=DT
        source=C6/f'short_windows/{state}/{mode}/initial_mjdata.pkl.gz'
        self.d=load_data(source,self.m)
        cached={k:np.asarray(getattr(self.d,k)).copy() for k in ['qpos','qvel','qacc','ctrl','qacc_warmstart','sensordata','site_xpos','site_xmat','eq_active']}
        self.s=clone_setup(self.m,self.d);assert all(np.array_equal(getattr(self.d,k),v) for k,v in cached.items())
        self.previous=self.d.ctrl[self.s['arm_actuators']].copy();hard_safety(self.s,self.previous)
        self.io=Measurements(self.s);local=self.io.local();self.schedule=dict(np.load(C6/'task_schedule.npz'))
        self.start=int(round(self.d.time/DT));target=tuple(self.schedule[k][self.start] for k in ['desired_pose','desired_twist','desired_acceleration'])
        grasps=np.asarray(json.loads((ROOT/'configs/rbf_v3_grasp_calibration.json').read_text())['grasp_pose_object'])
        self.c=CaccavaleAdapted(self.p,mode,local,grasps,self.io.bias.arms,target)
        self.rows=[];self.attempts=[];self.failure=None;self.stages=[];self.clock=time.perf_counter()
        self.freeze=json.loads((OUT/'SOURCE_AND_PARAMETER_FREEZE.json').read_text())
        for rel,h in self.freeze['source'].items():assert sha(ROOT/rel)==h
        checkpoint(self.folder,'initial',self.s,self.c,self.io,self.previous)
        write_json(self.folder/'INITIALIZATION_AUDIT.json',dict(native_C6_source=str(source.relative_to(ROOT)),source_sha256=sha(source),
            native_caches_unchanged=True,controller_dynamic_state=dynamic_state(self.c),
            old_controller_internal_state_used=False,old_previous_control_used_only_for_sensor_causality_and_rate=True,
            PID_zero_integral=True,all_C6_initialization_rules_unchanged=True,
            sensor_phase='raw cached t-1ms; nominal correction t; independent formal scratch t',
            parameters=self.p))
        write_json(self.folder/'command.json',dict(module='developsuit.caccavale_p7_c7.run_physical',state=state,mode=mode+'-DERIVED',
            equation_mode='derived_consistent',python='/home/yinwz4/anaconda3/envs/mujoco_warp_rl/bin/python',created_at=now(),
            core_source_sha256=sha(CODE/'controller.py'),parameters_frozen_record_sha256=sha(OUT/'SOURCE_AND_PARAMETER_FREEZE.json'),
            physical_dt_s=DT,all_safety_and_execution_interfaces_frozen=True))

    def diagnostics(self,extra,target):
        # Reconstruct the already-computed output. These quantities never go
        # back into a controller; there is no extra Common feedback path.
        R=rot(extra['external_reference_pose']);p=self.p;M=np.array(p['object_mass_matrix']);A=np.diag(p['alpha']);D=np.diag(p['D_external'])
        N=(A-np.eye(6))@M+DT*D
        v=extra['external_body_velocity'];u=extra['external_body_desired_velocity']
        desired=com_plan(target,np.asarray(p['com_object_m']))
        b=rotate6(R.T,desired['a'])-cross6(v[3:],u)
        h=extra['external_common_body'];g=extra['external_gravity_body'];cv=extra['external_Cv_body'];s=rotate6(R.T,extra['external_elastic'])
        components=np.stack([np.linalg.solve(N,s),np.linalg.solve(N,g-h),np.linalg.solve(N,cv),
            np.linalg.solve(N,A@M@b),np.linalg.solve(N,D@(u-v))])
        error=float(abs(components.sum(axis=0)-extra['external_body_acceleration']).max());assert error<1e-9
        return dict(external_equation_mode_code=1,external_acceleration_components_body=components,
            external_acceleration_component_sum_error=error,external_elastic_restoring_quadratic=float(s@components[0]),
            external_elastic_acceleration_world=rotate6(R,components[0]),
            external_coordinate_connection_world=rotate6(R,cross6(v[3:],v)),
            external_body_desired_derivative=b)

    def advance_to(self,completed_ms):
        if self.failure:return
        for index in range(self.start+len(self.rows),self.start+completed_ms):
            try:
                began=time.perf_counter();local=self.io.local()
                target=tuple(self.schedule[k][index] for k in ['desired_pose','desired_twist','desired_acceleration'])
                tau,extra=self.c.step(float(self.d.time),index,local,target);elapsed=time.perf_counter()-began
                row=self.io.evaluation_row(index,self.schedule,self.previous,tau,elapsed,local);row.update(extra)
                row.update(self.diagnostics(extra,target))
                row.update(tau_requested=tau.ravel().copy(),last_applied_tau=self.previous.copy(),request_accepted=True,
                    raw_sensor_time=float(self.d.time)-DT,compensation_time=float(self.d.time),evaluation_time=float(self.d.time))
                try:apply(self.s,self.schedule,index,tau)
                except Exception as ex:
                    row['request_accepted']=False;row['tau_applied']=self.previous.copy();self.attempts.append(row)
                    self.failure=dict(time_s=float(self.d.time),global_index=index,kind='ORIGINAL_HARD_SAFETY_REJECTION',reason=str(ex),
                        requested_tau=tau,last_applied_tau=self.previous,requested_components=extra,request_not_applied=True);break
                self.attempts.append(row);self.rows.append(row);mujoco.mj_step(self.m,self.d);self.previous=tau.ravel().copy()
                n=len(self.rows)
                if n in [10,50,250,1000]:
                    hard_safety(self.s,self.previous);checkpoint(self.folder,f'checkpoint_{n}ms',self.s,self.c,self.io,self.previous)
                    event=dict(completed_ms=n,time_s=float(self.d.time),recorded_at=now(),same_live_controller_plant_Observer=True,
                        max_requested_tau_to_date_Nm=float(max(abs(r['tau_requested']).max() for r in self.rows)))
                    self.stages.append(event);print(self.state,self.mode+'-DERIVED',event,flush=True)
            except Exception as ex:
                self.failure=dict(time_s=float(self.d.time),global_index=index,kind='NUMERICAL_OR_IMPLEMENTATION_FAILURE',reason=str(ex),traceback=traceback.format_exc());break

    def gate250(self):
        good=self.failure is None and len(self.rows)==250
        finite=all(np.isfinite(v).all() for r in self.rows for v in r.values() if np.asarray(v).dtype.kind in 'fci')
        minimum=min(r['external_elastic_restoring_quadratic'] for r in self.rows) if self.rows else None
        return dict(passed=good and finite and minimum>=-1e-12,completed_steps=len(self.rows),all_logged_states_finite=finite,
            failure=self.failure,minimum_restoring_positive_form=minimum,
            direction_basis='real-state elastic contribution is N^-1 s; s.T N^-1 s >=0, combined with passed six-axis independent source tests',
            not_a_new_tracking_tolerance_safety_limit=True)

    def save(self):
        if self.rows:
            np.savez_compressed(self.folder/'trajectory.npz',**pack(self.rows))
            if len(self.rows)==250:np.savez_compressed(self.folder/'trajectory_first250ms.npz',**pack(self.rows))
        if self.attempts:np.savez_compressed(self.folder/'attempted_control_ticks.npz',**pack(self.attempts))
        checkpoint(self.folder,'terminal',self.s,self.c,self.io,self.previous)
        try:hard_safety(self.s,self.previous);safe=True
        except Exception as ex:
            safe=False
            if self.failure is None:self.failure=dict(time_s=float(self.d.time),reason=str(ex),kind='TERMINAL_ORIGINAL_SAFETY_FAILURE')
        result=dict(state=self.state,mode=self.mode+'-DERIVED',equation_mode='derived_consistent',accepted_steps=len(self.rows),attempted_steps=len(self.attempts),
            initial_time_s=self.start*DT,terminal_time_s=float(self.d.time),duration_s=len(self.rows)*DT,
            stages=self.stages,failure=self.failure,terminal_original_safety_pass=safe,
            wall_s=time.perf_counter()-self.clock,parameters_unchanged_from_C6_except_equation_flag=True,
            no_resets_or_state_reload_across_stages=True,central_full_wrench_reads=len(self.attempts),
            wrench_memory_sample_bytes=sum(r['contact_control_world'].nbytes for r in self.attempts),
            actual_network_packet_traffic=None,old_controllers_not_rerun=True,full36_run=False)
        write_json(self.folder/'run_result.json',result);write_json(self.folder/'safety_events.json',[] if self.failure is None else [self.failure])
        return result


def main():
    assert json.loads((OUT/'EQ22_MATH_TESTS.json').read_text())['passed']
    assert json.loads((OUT/'CANDIDATE_CODE_AND_REUSE_QUALIFICATION.json').read_text())['passed']
    assert not (OUT/'PHYSICAL_RUN_START.json').exists(),'Do not repeat an already-started physical protocol'
    write_json(OUT/'PHYSICAL_RUN_START.json',dict(started_at=now(),one_candidate=True,protocol_sha256=sha(OUT/'EXPERIMENT_PROTOCOL_FROZEN.json')))
    sessions=[];results=[]
    for state in ['S1','S2']:
        x=Session(state);sessions.append(x);x.advance_to(250);x.save()
    gates={x.state:x.gate250() for x in sessions};passed=all(g['passed'] for g in gates.values())
    write_json(OUT/'EXTENSION_1S_DECISION.json',dict(recorded_at=now(),both250ms_passed=passed,gates=gates,
        decided_before_any1s_extension=True,no_controller_or_physical_reset=True))
    if passed:
        for x in sessions:
            x.advance_to(1000);results.append(x.save())
    else:results=[x.save() for x in sessions]
    if all(x.failure is None and len(x.rows)==1000 for x in sessions):
        x=Session('S1','C2');x.advance_to(250);results.append(x.save())
    write_json(OUT/'REAL_BRANCH_RESULTS.json',dict(completed_at=now(),branches=results,
        main_candidate_count=1,physics_steps=sum(r['accepted_steps'] for r in results),
        no_gain_search=True,no_from_zero_task=True,no36s=True))
    verify();print('Physical protocol finished',[(r['state'],r['mode'],r['accepted_steps'],r['failure']) for r in results],flush=True)


if __name__=='__main__':main()
