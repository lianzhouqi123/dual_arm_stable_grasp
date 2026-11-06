"""Same native states/histories, full n2 algorithm-boundary matched comparison.

No mj_step is executed: the old step's integration hook is replaced by a
counted no-op after all original torque/RBF computations. No shadow torque
is physically applied. Three independent variants restore the same history.
"""
import copy
from unittest.mock import patch
import mujoco
from developsuit.runtime import local_fullband_checkpoint as checkpoint
from .common import *
from .runtime import Runtime


def legacy_fixture(path):
    cfg=frozen_config();p=cfg['HF'];state=checkpoint.load(path)
    overrides=dict(HF_NONLINEAR_STIFFNESS_ENABLED=True,HF_M=tuple(p['M']),HF_D=tuple(p['D']),
        HF_K0=tuple(p['k0']),HF_KE=tuple(p['ke']),HF_DISPLACEMENT_M_RAD=tuple(p['displacement']),HF_VELOCITY_M_S_RAD_S=tuple(p['velocity']),
        ADMITTANCE_FORCE_FEEDBACK_GAIN_MULTIPLIER=cfg['gF'],REF1_POSITION_GAIN_MULTIPLIER=cfg['kP'],REF1_VELOCITY_GAIN_MULTIPLIER=cfg['kD'])
    with patch.multiple(demo,**overrides):
        params,cal,rbf,well=demo._configure();schedule,_=demo._build_schedule(state['anchor_pose'])
        env=demo.frozen._StandalonePregraspEnv(demo.XML_PATH,enable_viewer=False,mismatch=None)
        rt=demo.ExperimentRuntime(demo.frozen._setup(demo.XML_PATH,existing_env=env),schedule,cal,rbf,state['common_history']['previous'])
        demo._attach_fullband(rt,params,well,fast_mode=True,relative_reference_settings=demo._ref1_settings(),force_feedback_gain_multiplier=cfg['gF'])
        checkpoint.restore(rt,state,smoothing_ticks=5)
    return rt,env,state


def trace_generic(rt,row):
    o=row['primary_outputs'];probes=[r['v3_probe'] for r in o];r=row['REF1']
    trace=dict(object_pose=np.array([e.object_pose_est for e in row['object_estimates']]),
        object_twist=np.array([e.object_twist_est for e in row['object_estimates']]),
        object_COM=np.array([e.payload_COM_est for e in row['object_estimates']]),G=np.array([e.G_est for e in row['object_estimates']]),
        primary_effort=np.array([x['u_P'] for x in o]),static_contact=np.array([x['static_contact'] for x in o]),
        desired_contact=row['desired_contact'],contacts=row['contacts'],residual=row['residual'],
        hf_x=row['hf_x'],hf_v=row['hf_v'],hf_acceleration=row['hf_acceleration'],hf_force=row['hf_force'],
        relative_reference=r['relative_reference_jet'].reshape(3,-1),relative_actual=r['relative_actual_jet'].reshape(2,-1),
        relative_error=r['relative_error_jet'].reshape(2,-1),relative_command=r['relative_command'].reshape(-1),
        REF1_correction=row['correction'],primary_acceleration=row['primary_acceleration'],final_eef_acceleration=row['final_eef_acceleration'],
        joint_acceleration=row['joint_acceleration'],nominal_bias=row['nominal_bias'],static_torque=row['static_torque'],tau_P=row['tau_P'],tau_D=row['tau_D'],
        torque_requested=row['torque_requested'],reach_filtered=np.array([p['delta_a_C_reach_filtered'] for p in probes]))
    add_local_trace(trace,rt.locals,row['rbf_proposals'])
    return trace


def add_local_trace(trace,locals_,proposals):
    for arm,(node,p) in enumerate(zip(locals_,proposals)):
        for field in ('psi','s_E','qdot_r','tau_E'):
            trace[f'arm{arm}_rbf_{field}']=np.asarray(p[field]).copy()
        for block in ('M','C','B','G'):
            trace[f'arm{arm}_rbf_feature_{block}']=p['blocks'][block].copy()
            trace[f'arm{arm}_rbf_weight_{block}']=node.weights[block].copy()
        trace[f'arm{arm}_rbf_update_count']=np.array(node.update_count)


def trace_legacy(rt):
    captured=dict(outputs=[],estimates=[],proposals=[None,None]);controller=rt.controller.local;observer=rt.wrench_estimator.estimate
    def local(*args,**kwargs):
        result=controller(*args,**kwargs);captured['outputs'].append(copy.deepcopy(result));captured['estimates'].append(copy.deepcopy(kwargs['estimate']));return result
    def contacts(packets):
        v=observer(packets);captured['contacts']=v.copy();return v
    wrappers=[]
    for arm,node in enumerate(rt.locals):
        original=node.propose
        def proposer(*args,_arm=arm,_original=original,**kwargs):
            value=_original(*args,**kwargs);captured['proposals'][_arm]=copy.deepcopy(value);return value
        wrappers.append(proposer)
    count=0
    def no_physics(*args,**kwargs):
        nonlocal count
        count+=1
    with patch.object(rt.controller,'local',local),patch.object(rt.wrench_estimator,'estimate',contacts),\
            patch.object(rt.locals[0],'propose',wrappers[0]),patch.object(rt.locals[1],'propose',wrappers[1]),\
            patch.object(mujoco,'mj_step',no_physics):
        before=rt.data.qpos.copy();row=rt.step()
    assert count==1 and np.array_equal(before,rt.data.qpos)
    o=captured['outputs'];est=captured['estimates'];primary=np.array([x['v3_probe']['a_eef_self'] for x in o])
    trace=dict(object_pose=np.array([e.object_pose_est for e in est]),object_twist=np.array([e.object_twist_est for e in est]),
        object_COM=np.array([e.payload_COM_est for e in est]),G=np.array([e.G_est for e in est]),
        primary_effort=np.array([x['u_P'] for x in o]),static_contact=np.array([x['static_contact'] for x in o]),
        desired_contact=np.array([x['static_contact']+x['u_P']/np.sqrt(2) for x in o]),contacts=captured['contacts'],
        residual=row['hf_residual'],hf_x=row['hf_x'],hf_v=row['hf_v'],hf_acceleration=row['hf_acceleration'],hf_force=row['hf_force'],
        relative_reference=row['ref1_relative_reference_jet'],relative_actual=row['ref1_relative_actual_jet'],relative_error=row['ref1_relative_error_jet'],
        relative_command=row['ref1_relative_command'],REF1_correction=row['ref1_correction'],primary_acceleration=primary,
        final_eef_acceleration=primary+row['ref1_correction'],joint_acceleration=row['qdd_star'],
        torque_requested=row['tau_applied'],reach_filtered=np.array([x['v3_probe']['delta_a_C_reach_filtered'] for x in o]))
    # Reconstruct original pre-RBF torque components, retaining exact original
    # expression and replacement order, from recorded boundaries.
    qdd=row['qdd_star'];mass=[]
    for i,backend in enumerate(rt.bias.arms):
        root=rt.bias.root_ids[i]
        ev=backend.evaluate(np.r_[rt.data.xpos[root],rt.data.xquat[root]],demo.frozen._body_twist_world(rt.model,rt.data,root),
            rt.data.qpos[rt.bias.qpos[i]],rt.data.qvel[rt.bias.dofs[i]])
        mass.append(ev.mass_qq)
    trace['static_torque']=np.concatenate([o[i]['tau_static']-o[i]['v3_probe']['tau_self']+mass[i]@qdd[i] for i in range(2)])
    # Individual bias/contact terms are separately checked in generic runtime;
    # original final sum is the authoritative matched torque boundary.
    add_local_trace(trace,rt.locals,captured['proposals'])
    return trace,count


def run():
    stages=demo.STAGE_STATE_DIRECTORY;state_set=json.loads((stages/'LATEST.json').read_text())['state_set']
    arrays={};results={};sources={};sourcecfg=None
    for stage in ('circle','disturbance'):
        path=stages/state_set/(stage+'.pkl.gz');rt,env,state=legacy_fixture(path)
        try:
            candidates={}
            for policy in ('legacy_eef','com'):
                m=copy.copy(rt.model);d=mujoco.MjData(m);mujoco.mj_copyData(d,m,rt.data)
                candidate=Runtime(m,d,demo.XML_PATH,copy.deepcopy(rt.calibration),projection=policy,tick=rt.offset,previous=rt.previous,primary_config=rt.controller)
                candidate.inherit_n2(rt);candidates[policy]=candidate
            index=8500+rt.offset
            desired=[np.asarray(rt.schedule[key][index]) for key in ('desired_pose','desired_twist','desired_acceleration')]
            generic={}
            for policy,c in candidates.items():
                row=c.compute(*desired);generic[policy]=trace_generic(c,row)
            reference,noops=trace_legacy(rt);stage_result={}
            for policy,trace in generic.items():
                errors={k:float(np.max(abs(np.asarray(trace[k])-np.asarray(v)))) for k,v in reference.items()}
                stage_result[policy]=dict(errors=errors,passed=all(e<=1e-9 for e in errors.values()),
                    actual_physical_steps=0,suppressed_legacy_integration_calls=noops)
                arrays.update({stage+'_'+policy+'_'+key:np.asarray(v) for key,v in trace.items()})
            arrays.update({stage+'_original_'+key:np.asarray(v) for key,v in reference.items()})
            results[stage]=stage_result;sources[stage]=dict(path=str(path),sha256=sha(path),global_index=state['global_index'],parameters_before=state['parameters'])
            sourcecfg=dict(PD=vars(rt.controller.config),V3=vars(rt.controller.v3),RBF_source=str(demo.RBF_CONFIG_PATH))
            print(stage,'legacy-compatible max',max(stage_result['legacy_eef']['errors'].values()),
                'COM policy max',max(stage_result['com']['errors'].values()),flush=True)
        finally:env.close()
    np.savez_compressed(OUT/'N2_MATCHED_REPLAY.npz',**arrays)
    write(OUT/'N2_MATCHED_REPLAY.json',dict(results=results,sources=sources,config=sourcecfg,physical_steps=0,
        matched_before_any_state_mutation=True,legacy_compatible_is_diagnostic_not_candidate=True,
        required_COM_candidate_pass=all(r['com']['passed'] for r in results.values()),
        legacy_compatible_pass=all(r['legacy_eef']['passed'] for r in results.values())))


if __name__=='__main__':run()
