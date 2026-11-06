"""Phase C code-vs-paper and unchanged full execution-chain checks."""
import gzip,json,pickle
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from developsuit.caccavale_2008 import controller as old
from developsuit.published_baselines_v2.common import load_data,clone_setup,Measurements,platform_support
from . import controller as new
from .math_tests import terms,solve,B
from .common import *


def dynamic_state(c):
    state=lambda x:dict(p=x.p,R=x.R,v=x.v)
    return dict(qr=c.qr,dqr=c.dqr,previous_root=c.previous_root,pid=[p.integral for p in c.pid],
        external=state(c.ext),internal=[state(x) for x in c.ins],grasps=c.grasps,mode=c.mode,reads=c.reads)


def same_state(a,b):
    return json.dumps(safe(dynamic_state(a)),sort_keys=True)==json.dumps(safe(dynamic_state(b)),sort_keys=True)


def main():
    assert json.loads((OUT/'EQ22_MATH_TESTS.json').read_text())['passed']
    p=parameters();original=json.loads((C6/'PARAMETERS_FROZEN_BEFORE_PHYSICS.json').read_text())['adapted']
    assert {k:v for k,v in p.items() if k!='external_equation_mode'}==original
    rng=np.random.default_rng(72009);numeric=[]
    for j in range(20):
        R=Rotation.from_rotvec(rng.normal(0,.3,3)).as_matrix();Rd=Rotation.from_rotvec(rng.normal(0,.03,3)).as_matrix()@R
        pr=rng.normal(0,.1,3);pd=pr+rng.normal(0,.002,3);v=rng.normal(0,.1,6);u=rng.normal(0,.1,6);a=rng.normal(0,.2,6);h=rng.normal(0,.5,6)
        t=terms(R,pr,pd,Rd,v,u,a,h,p)
        raw,_=solve(t,'derived_consistent');implicit,aw=solve(t,'derived_consistent',True)
        aw_new,e=new.external_acceleration(new.MotionState(pr,R,v),dict(p=pd,R=Rd,v=u,a=a),h,p)
        errors=dict(raw=float(abs(raw-e['external_raw_continuous_body_acceleration']).max()),
            implicit=float(abs(implicit-e['external_body_acceleration']).max()),world=float(abs(aw-aw_new).max()))
        assert max(errors.values())<1e-9
        numeric.append(dict(case=j,passed=True,errors=errors))
    schedule=dict(np.load(C6/'task_schedule.npz'));grasps=np.asarray(json.loads((ROOT/'configs/rbf_v3_grasp_calibration.json').read_text())['grasp_pose_object'])
    model=mujoco.MjModel.from_xml_path(str(plant.XML_DEFAULT));model.opt.timestep=DT
    parity=[];initials=[]
    for state in ['S1','S2']:
        basefolder=C6/f'short_windows/{state}/C3'
        d=load_data(basefolder/'initial_mjdata.pkl.gz',model);setup=clone_setup(model,d);io=Measurements(setup);local=io.local()
        start=int(round(d.time/DT));target=tuple(schedule[k][start] for k in ['desired_pose','desired_twist','desired_acceleration'])
        with gzip.open(basefolder/'initial_controller.pkl.gz','rb') as f:old_initial=pickle.load(f)
        c=new.CaccavaleAdapted(p,'C3',local,grasps,io.bias.arms,target)
        assert same_state(c,old_initial)
        mechanical={}
        for mode in ['C0','C1','C3']:
            md=load_data(C6/f'short_windows/{state}/{mode}/initial_mjdata.pkl.gz',model)
            same={k:bool(np.array_equal(getattr(d,k),getattr(md,k))) for k in ['qpos','qvel','qacc','act','ctrl','qacc_warmstart','sensordata','site_xpos','site_xmat','eq_active']}
            assert all(same.values());mechanical[mode]=same
            c0=old.CaccavaleAdapted(original,mode,local,grasps,io.bias.arms,target)
            c1=new.CaccavaleAdapted(parameters('printed'),mode,local,grasps,io.bias.arms,target)
            tau0,e0=c0.step(float(d.time),start,local,target);tau1,e1=c1.step(float(d.time),start,local,target)
            exact={k:bool(np.array_equal(v,e1[k])) for k,v in e0.items()};assert all(exact.values()) and np.array_equal(tau0,tau1) and same_state(c0,c1)
            historical=dict(np.load(C6/f'short_windows/{state}/{mode}/trajectory.npz'))
            old_first={k:bool(np.array_equal(v,historical[k][0])) for k,v in e0.items()}
            assert all(old_first.values()) and np.array_equal(tau0.ravel(),historical['tau_requested'][0])
            parity.append(dict(state=state,mode=mode,tau_bitwise_equal=True,all_extras_bitwise_equal=exact,
                old_C6_first_row_exact=old_first,dynamic_state_after_one_tick_equal=True,physics_steps_executed=0))
        initials.append(dict(state=state,all_C6_initial_mechanical_states_bitwise_equal=mechanical,
            C7_derived_dynamic_initial_state_equals_C6_C3=True,actual_support=platform_support(setup),time_s=float(d.time)))
    result=dict(passed=True,completed_at=now(),continuous_and_implicit_kernel_checks=numeric,printed_full_chain_parity=parity,
        historical_reuse_initial_audit=initials,all_existing_parameter_fields_exact=True,
        actual_controller_created_after_math_gate=True,no_physics_advanced=True,
        candidate_count=1,posture_error_Internal_CLIK_PID_grasp_source_AST_identical=True)
    write_json(OUT/'CANDIDATE_CODE_AND_REUSE_QUALIFICATION.json',result)
    write_json(OUT/'EXPERIMENT_PROTOCOL_FROZEN.json',dict(created_at=now(),main_branches=['S1/C3-DERIVED','S2/C3-DERIVED'],
        first_stage_ms=250,monitor_ms=[10,50,250],extend_both_to1000ms_only_after_both250ms_safe_and_reference_direction_audit=True,
        extension='same live native/controller/Observer instances; each has own cached state; stages are checkpoints, not resets',
        optional_isolation_branch='S1/C2-DERIVED250ms after main cases, for External-alone vs historical C0; no gain change',
        gains_frozen=True,one_formula_candidate=True,no_C0_C1_or_printed_physics_reruns=True,
        old_C6_results_reused_only_at_same_start_and_duration=True,
        historical_1s_controls_available=False,never_compare1s_JI_against250ms_JI=True,
        no_from_zero_continuous_task=True,no36s=True))
    verify();print('Phase C: candidate matches independent math; full printed/C0/C1 chains and initial states unchanged')


if __name__=='__main__':main()
