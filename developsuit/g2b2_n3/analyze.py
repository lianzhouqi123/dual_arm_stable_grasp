"""Independent replay of HF dynamics and every realized reference interval."""
from developsuit.controllers.local_admittance_primitives import quintic,bridge_extrema
from .common import *
from .transition import fast_bounds
from .evaluate import metrics
from developsuit.g2b_n3.relative import CoordinatedReference
from developsuit.g2b_n3.network import Message
from developsuit.controllers.relative_admittance_reference import RelativeReferenceSettings,motion_jets,to_common,from_common


def replay_and_bounds(label,folder):
    z=load(folder/'RAW.npz')
    with gzip.open(folder/'INITIAL.pkl.gz','rb') as stream:initial=pickle.load(stream)
    nodes=[copy.deepcopy(n.node if hasattr(n,'node') else n) for n in initial['state']['hf_nodes']]
    replay=[];bounds=[];raw_bounds=[];p=hf_parameters()
    for k in range(len(z['time'])):
        current=[];certs=[];rawcerts=[]
        for arm,node in enumerate(nodes):
            node.context=dict(tick=int(z['tick'][k]),raw_sensor_time=z['time'][k]-z['measurement_feedback_age'][k,arm],
                nominal_compensation_time=z['time'][k]-z['measurement_feedback_age'][k,arm],desired=z['desired_contact'][k,arm],
                contact=z['formal_contact_feedback_used'][k,arm])
            node.observe(int(z['tick'][k]),z['residual'][k,arm],True)
            current.append([node.x.copy(),node.v.copy(),node.acceleration.copy()])
            for first,second in ((z['hf_previous_reference_jet'][k,arm],z['hf_interface_reference_jet'][k,arm]),
                (z['previous_REF1_local_reference_jet'][k,arm],z['REF1_local_reference_jet'][k,arm])):
                coeff=quintic(*first,*second,DT);bp,bv=fast_bounds(coeff,DT)
                if np.any(bp>p.displacement) or np.any(bv>p.velocity):bp,bv=bridge_extrema(coeff,DT)
                certs.append([bp,bv])
            coeff=quintic(*z['hf_raw_previous_jet'][k,arm],*z['hf_raw_jet'][k,arm],DT)
            bp,bv=fast_bounds(coeff,DT)
            if np.any(bp>p.displacement) or np.any(bv>p.velocity):bp,bv=bridge_extrema(coeff,DT)
            rawcerts.append([bp,bv])
        replay.append(current);bounds.append(certs);raw_bounds.append(rawcerts)
    replay=np.asarray(replay);bounds=np.asarray(bounds);raw_bounds=np.asarray(raw_bounds)
    error=replay-z['hf_raw_jet'];outside=~z['transition_active'].any(axis=1)
    outside_error=float(np.max(abs(z['hf_interface_reference_jet'][outside]-z['hf_raw_jet'][outside]))) if outside.any() else 0.
    arrays=dict(time=z['time'],task_time=z['task_time'],tick=z['tick'],HF_raw_original_replay=replay,
        HF_raw_recorded=z['hf_raw_jet'],HF_interface=z['hf_interface_reference_jet'],REF1_reference=z['REF1_local_reference_jet'],
        realized_interval_extrema=bounds,raw_HF_interval_extrema=raw_bounds,transition_active=z['transition_active'],
        interface_minus_raw=z['hf_interface_reference_jet']-z['hf_raw_jet'])
    np.savez_compressed(OUT/(label+'_REFERENCE_AUDIT.npz'),**arrays)
    result=dict(samples=len(z['time']),replayed_HF_core_max_error=float(np.max(abs(error))),normal_window_interface_error=outside_error,
        actual_position_ratio=float(np.max(bounds[:,:,0]/p.displacement)),actual_velocity_ratio=float(np.max(bounds[:,:,1]/p.velocity)),
        raw_HF_same_trace_position_ratio=float(np.max(raw_bounds[:,:,0]/p.displacement)),raw_HF_same_trace_velocity_ratio=float(np.max(raw_bounds[:,:,1]/p.velocity)),
        realized_event_windows=sorted(set(float(e) for e in EVENTS if np.any((z['task_time']>=e-1e-9)&(z['task_time']<e+TRANSITION_DURATION-1e-9)))),
        maximum_reference_change_per_jet=np.max(abs(arrays['interface_minus_raw']),axis=(0,1)),physical_steps=0,
        meaning='same recorded force/desired input HF replay; comparison of raw and emitted reference on this actual trace, not a counterfactual plant rollout')
    result['passed']=bool(result['replayed_HF_core_max_error']<=1e-12 and outside_error==0 and result['actual_position_ratio']<=1+1e-10 and result['actual_velocity_ratio']<=1+1e-10)
    write(OUT/(label+'_REFERENCE_AUDIT.json'),result)
    return result


def raw_REF1_frozen_input(label,folder):
    z=load(folder/'RAW.npz');cal=json.loads((OUT/'FROZEN_N3_CALIBRATION.json').read_text())
    grasps=np.asarray(cal['grasps']);com=np.asarray(cal['com']);H=helmert(3)
    coord=CoordinatedReference(grasps,com,RelativeReferenceSettings(position_gain_multiplier=1.8,velocity_gain_multiplier=1.8),projection='legacy_eef')
    jets=[];bounds=[];p=hf_parameters()
    # The probe only reconstructs force-driven reference x/v/a. Actual P/D
    # values never enter these reference jets; they affect correction instead.
    for k in range(len(z['time'])):
        R=f.quat2mat(z['desired_payload_pose'][k,3:]);omega=z['desired_payload_twist'][k,3:];alpha=z['desired_payload_acceleration'][k,3:]
        tick=int(z['tick'][k])
        if tick%10==0:
            actual=np.einsum('ia,jak->ijk',H,z['modal_actual'][k])
            for i in range(3):
                T,_=motion_jets(R,omega,alpha,grasps[i,:3]-com)
                ref=to_common(*z['hf_raw_jet'][k,i],T)
                coord.receive(Message(i,tick//10,tick,z['time'][k],2,np.r_[np.asarray(ref).ravel(),actual[i].ravel()]).encode(),tick)
        out=coord.sample(tick,z['nominal_pose'][k],z['nominal_twist'][k],z['nominal_acceleration'][k],R,omega,alpha)
        local=[]
        for i,jet in enumerate(out['COM_reference_owned']):
            _,inverse=motion_jets(R,omega,alpha,grasps[i,:3]-com);local.append(from_common(*jet,inverse))
        local=np.array(local);previous=np.zeros_like(local) if not jets else jets[-1]
        ext=[]
        for arm in range(3):
            c=quintic(*previous[arm],*local[arm],DT);bp,bv=fast_bounds(c,DT)
            if np.any(bp>p.displacement) or np.any(bv>p.velocity):bp,bv=bridge_extrema(c,DT)
            ext.append([bp,bv])
        jets.append(local);bounds.append(ext)
    bounds=np.asarray(bounds)
    result=dict(position_ratio=float(np.max(bounds[:,:,0]/p.displacement)),velocity_ratio=float(np.max(bounds[:,:,1]/p.velocity)),
        meaning='offline100Hz REF1 reference reconstruction on recorded raw HF input jets; no applied counterfactual plant, no performance inference',new_physics=0)
    np.savez_compressed(OUT/(label+'_RAW_REF1_FROZEN_INPUT.npz'),time=z['time'],local_reference=np.asarray(jets),interval_extrema=bounds)
    write(OUT/(label+'_RAW_REF1_FROZEN_INPUT.json'),result)
    return result


def run():
    physical={};references={}
    for label,folder in (('STATIC',OUT/'static'),('SHORT',OUT/'short')):
        if not (folder/'RAW.npz').exists():continue
        references[label]=replay_and_bounds(label,folder);physical[label]=metrics(load(folder/'RAW.npz'))
        if label=='STATIC':references[label]['raw_REF1_frozen_input_probe']=raw_REF1_frozen_input(label,folder)
    # Preserve every interval, including the initial handoff; no discard mask.
    existing=load(OUT/'N3_REFERENCE_CONTINUITY.npz')
    for label in references:
        existing.update({label+'_'+k:v for k,v in load(OUT/(label+'_REFERENCE_AUDIT.npz')).items()})
    np.savez_compressed(OUT/'N3_REFERENCE_CONTINUITY.npz',**existing)
    write(OUT/'REFERENCE_PHYSICAL_AUDIT.json',dict(results=references,all_recorded_intervals_retained=True,new_physics_steps=0))
    write(OUT/'N3_TASK_METRICS.json',dict(status='NOT_RUN',scope='GRASP_PHASE_TASK_VALIDATION planned, not executed',
        reason='G5 mixed-contact physical Moment measurement outside original observer qualification; stop before task',
        T0_primary_only=None,T1_full_control=None,no_36s_claim=True,no_REF1_benefit_claim=True,
        static_and_short_completed_metrics=physical))
    write(OUT/'N3_PHYSICAL_INTERNAL_METRICS.json',dict(status='SHORT_WINDOWS_ONLY, NO TASK COMPARISON',
        formal_observer_estimate_metrics=physical,weight_force=1.,weight_moment=WEIGHT,
        definition='JI18=.5*.001*sum(Force^2 + WEIGHT^2*Moment^2) at ownEEF, full18D Euclidean nullspace projection of6x18 G about actualCOM',
        validity='static moment-derived metrics include mixed-contact observer bias; force and autonomous load balance separately validated; short no-contact probes consistent. Do not certify static full18D moment metrics as truth.',
        Primary_only_comparison=None,secondary_benefit=None,scope='no comparison against old n2 JI208.622338'))
    gates=json.loads((OUT/'GATE_RESULTS.json').read_text())
    gates.update(physical_steps=2500,static_integrations=500,short_integrations=2000,task_integrations=0,
        new_physical_integrations_after_mixed_contact_discovery=0,from_zero_pregrasp_certified=False,
        N2_LEGACY_EQUIVALENCE_PASS=True,N3_primary_kinematics_pass=True,N3_relative_EEF_projection_pass=True,
        autonomous_load_observed=True,smooth_motion_observed=True,full_task_executed=False,
        mixed_contact_observer_qualified=False,REF1_independent_benefit_assessed=False,
        reference_scope='all actual500ms+2s virtual reference intervals + offline transition probes, not a long-task certificate',
        overall_qualified=False,next_task_allowed=False)
    gates['gates']['G11'].update(status='NOT_TESTED',passed=False,evidence='no matched T0/T1 task, no inferred Internal benefit')
    write(OUT/'GATE_RESULTS.json',gates)
    print({label:v['passed'] for label,v in references.items()},'no new physics; G5 failure preserved',flush=True)


if __name__=='__main__':run()
