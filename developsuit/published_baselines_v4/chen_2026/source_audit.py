"""Independent paper-based scalar DOB reproduction and read-only C3 gate audit."""
import json,hashlib
from pathlib import Path
import numpy as np
from .configuration import OUT,ROOT,HISTORICAL

def dump(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def sg(x,p):return (1. if x>0 else (-1. if x<0 else 0.))*abs(x)**p

def reproduce():
    # Rewritten independently from paper9/21/23/26/30, not the V3 helper.
    M=1.;disturbance=1.;dt=.0001;v=vs=vd=0.;l3=l5=.1
    history=[]
    for k in range(20000):
        estimate=vd-.1*v
        tau=-2*v+estimate
        S=v-vs
        injection=l3*(1. if S>0 else (-1. if S<0 else 0.))
        assumed_acceleration=(tau-estimate)/M
        vsdot=assumed_acceleration+.1*sg(S,.5)+.1*sg(S,1.2)+injection
        vddot=.1*assumed_acceleration+.1*sg(injection,.5)+.1*sg(injection,1.2)+l5*(1. if injection>0 else (-1. if injection<0 else 0.))
        gain3dot=2*abs(S)-.1*l3**.5-.1*l3**1.2
        gain5dot=2*abs(injection)-.1*l5**.5-.1*l5**1.2
        v+=dt*(tau-disturbance)/M;vs+=dt*vsdot;vd+=dt*vddot
        l3+=dt*gain3dot;l5+=dt*gain5dot
        history.append([k*dt,(k+1)*dt,v,estimate,vs,vd,S,injection,l3,l5,tau])
    a=np.asarray(history)
    np.savez_compressed(OUT/'CHEN_PRINTED_DOB_independent_scalar.npz',legacy_label_time=a[:,0],physical_state_time=a[:,1],v=a[:,2],fhat_used_before_update=a[:,3],vsigma=a[:,4],vd=a[:,5],Ssigma=a[:,6],varsigma=a[:,7],lambda3=a[:,8],lambda5=a[:,9],tau=a[:,10])
    old=np.load(HISTORICAL/'DOB_printed_complete_scalar.npz')
    names={'v':2,'fhat':3,'vsigma':4,'vd':5,'Ssigma':6,'varsigma':7,'lambda3':8,'lambda5':9,'tau':10}
    errors={k:float(np.max(abs(a[::10,i]-old[k]))) for k,i in names.items()}
    assert max(errors.values())<1e-11
    # User's -2.081 number is the last decimated sample, not the final 20k tick.
    legacy_final=float(a[::10,3][-1]);true_final_est=float(vd-.1*v)
    rng=np.random.default_rng(20261022);residual=[];contradiction=[]
    for _ in range(20):
        mass=float(rng.uniform(.1,2));tau=float(rng.normal());h=float(rng.normal());f=float(rng.normal());fh=float(rng.normal());ss=float(rng.normal());g=.2
        U=.1*sg(ss,.5)+.1*sg(ss,1.2)+g*np.sign(ss)
        actual_vdot=(tau-h-f)/mass;vs_dot=(tau-h-fh)/mass+U
        expected=-(f-fh)/mass-U
        residual.append(abs(actual_vdot-vs_dot-expected))
        delta=f-fh
        # At sliding U includes only sign term; varsigma=-delta/M.
        contradiction.append(abs(-delta/mass-delta/mass))
    result=dict(label='CHEN-PRINTED-DOB',independent_implementation=True,
        old_scalar_file_sha256=hashlib.sha256((HISTORICAL/'DOB_printed_complete_scalar.npz').read_bytes()).hexdigest(),
        dt_s=dt,steps=20000,legacy_last_fhat=legacy_final,legacy_expected_fhat=-2.081107400874823,
        full_final_postupdate_fhat=true_final_est,legacy_last_velocity=float(a[::10,2][-1]),
        old_sample_phase='legacy label k*dt, v/vsigma/vd/gains postupdate; fhat/S/tau preupdate; independently retained both clocks',
        replay_max_error=errors,Eq9_21_to22_derivative_max_error=max(residual),
        source_equivalent_injection_required='varsigma=-Mbar^-1*(f-fhat), assuming internal separately removed/zero',
        source_printed_equivalent_injection='varsigma=+Mbar^-1*(f-fhat)',
        implemented_variable_definitions_match_printed=True,implemented_compensation_sign_matches46=True,
        source_conflicts=['22-minus versus following equivalent-injection plus',
                          '26 first line replaces22 with plus Mbar^-1 delta',
                          '21 uses total tau from9 but22 omits the separate actual internal torque; may require a different input or lumping interpretation',
                          '38/39/43 velocity error conflict remains independently documented'],
        unique_source_consistent_candidate=False,selected_candidate=None,
        classification='CHEN-SOURCE-UNRESOLVED',
        explanation='A simultaneous change of auxiliary-injection definition or Eq23 nonlinear terms can construct repairs, but paper does not uniquely select which printed definition/equation is intended. No signs or gains scanned or changed.')
    dump(OUT/'DOB_SOURCE_CONSISTENCY.json',result);return result

def gate(a,p):
    calc=a['local_calculated'][:,0].astype(bool);inds=np.flatnonzero(calc)
    motion=a['tau_motion'][inds];internal=a['tau_internal'][inds];computed=a['tau_request'][inds];previous=a['previous_held'][inds]
    ze=previous-computed;S=a['S2'][inds]
    # event_Gamma is postupdate in historical logging. Recover old Gamma by
    # subtracting exactly the logged Euler derivative and dt.
    oldgamma=a['event_Gamma'][inds]-.002*a['event_Gamma_derivative'][inds]
    threshold=p['delta1']*np.linalg.norm(S,axis=2)+p['delta2']+oldgamma/p['gamma1']
    err=np.linalg.norm(ze,axis=2);condition=p['gamma1']*(threshold-err)
    component_error=float(np.max(abs(motion+internal-computed)))
    cond_error=float(np.max(abs(condition-a['event_condition'][inds])))
    assert component_error<1e-11 and cond_error<1e-11
    reconstruction=dict(calculation_samples=len(inds),sum_components_error_Nm=component_error,
        event_condition_reconstruction_error=cond_error,computed_Internal_tau_peak_Nm=float(np.max(abs(internal))),
        computed_Internal_vector_peak_Nm=float(np.max(np.linalg.norm(internal,axis=2))),
        threshold_min_Nm=float(threshold.min()),threshold_max_Nm=float(threshold.max()),
        computed_hold_error_norm_peak_Nm=float(err.max()),
        unrefreshed_calculation_samples=int(np.sum(~a['event_triggered'][inds])),
        actual_held_applied_error_Nm=float(np.max(abs(a['tau_held'].reshape(-1,12)-a['tau_applied']))))
    return reconstruction,dict(calculation_tick=a['global_index'][inds],motion=motion,internal=internal,computed=computed,
        previous_held=previous,computed_hold_error=ze,old_Gamma=oldgamma,threshold=threshold,error_norm=err,condition=condition)

def old_gate():
    p=json.loads((HISTORICAL/'parameter_candidates_frozen.json').read_text())['candidates'][2]
    results=[]
    for state in ['S1','S2']:
        path=HISTORICAL/'replay_audit'/f'{state}_C3_native_replay_10ms.npz';a=dict(np.load(path))
        result,arrays=gate(a,p)
        result.update(state=state,read_only_source=str(path.relative_to(ROOT)),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            actual_available_duration_s=.01,old_full_250ms_raw_available=False)
        np.savez_compressed(OUT/f'{state}_C3_available10ms_gate_reconstruction.npz',**arrays)
        results.append(result)
    pairs=json.loads((HISTORICAL/'matched_component_results.json').read_text())
    comm=json.loads((HISTORICAL/'communication_and_event_statistics.json').read_text())
    fullsummaries=[x for x in comm if x['candidate']=='C3' and x['variant']=='full']
    components=[x for x in pairs['component_pairs'] if x['variant']=='motion_only']
    result=dict(available_prefix_reconstruction=results,
        historical250ms_evidence_type='retained summary JSON and metrics; full original short_windows raw missing before C4; not independently rechecked per sample',
        historical250ms_summary_component_pairs=components,historical250ms_summary_full_events=fullsummaries,
        no_old_raw_recreated=True,no_old_files_changed=True,
        conclusion='Available10ms direct data confirm nonzero calculated Internal with ZOH. Prior250ms summary reports zero full-vs-motion applied increment. New C4 native replication will provide direct full250ms data.')
    dump(OUT/'C3_READ_ONLY_EVENT_GATE_AUDIT.json',result);return result

def main():
    OUT.mkdir(parents=True,exist_ok=True);dob=reproduce();g=old_gate()
    print(json.dumps(dict(fhat=dob['legacy_last_fhat'],max_scalar_reproduction_error=max(dob['replay_max_error'].values()),status=dob['classification'],old_available_prefixes=len(g['available_prefix_reconstruction']))))

if __name__=='__main__':main()
