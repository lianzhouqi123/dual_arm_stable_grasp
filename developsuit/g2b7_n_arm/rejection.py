"""Independent exact-root and endpoint displacement audit after actual rejection."""
import gzip
import pickle
from developsuit.controllers.local_admittance_primitives import quintic,bridge_extrema
from .common import *

def run():
    folder=OUT/'N2_S3_STATIC_CORRECTED';z=load(folder/'FIRST_FAILURE_PROPOSAL.npz');last=load(folder/'RAW.npz');p=hf_parameters()
    coefficients=[];firsts=[];lasts=[];positions=[];velocities=[];rows=[]
    for arm in range(2):
        for channel,k0,k1 in [('HF','hf_previous_reference_jet','hf_interface_reference_jet'),('REF1','previous_REF1_local_reference_jet','REF1_local_reference_jet')]:
            a=z[k0][arm];b=z[k1][arm];c=quintic(*a,*b,DT);pos,vel=bridge_extrema(c,DT)
            position_limit=p.displacement if channel=='HF' else output_bounds().displacement
            gap_ratio=abs(b[0]-a[0])/(DT*p.velocity);axis=int(np.argmax(vel/p.velocity))
            poly=np.arange(1,6)*c[1:,axis]/DT;roots=np.polynomial.polynomial.polyroots(np.polynomial.polynomial.polyder(poly))
            where=[0.,1.]+[float(r.real) for r in roots if abs(r.imag)<1e-9 and 0<r.real<1]
            peak=max(where,key=lambda s:abs(np.polynomial.polynomial.polyval(s,poly)))
            rows.append(dict(arm=arm+1,channel=channel,position_ratio=float(np.max(pos/position_limit)),velocity_ratio=float(np.max(vel/p.velocity)),
                worst_axis=axis,axis_name=('X','Y','Z','rho_X','rho_Y','rho_Z')[axis],velocity_peak=float(vel[axis]),velocity_limit=float(p.velocity[axis]),
                peak_normalized_time=peak,endpoint_velocity_ratios=abs(np.array([a[1,axis],b[1,axis]]))/p.velocity[axis],
                displacement_necessary_ratio=gap_ratio,all_C1_speed_bounded_connections_excluded_for_these_fixed_endpoints=bool(np.any(gap_ratio>1+1e-10))))
            coefficients.append(c);firsts.append(a);lasts.append(b);positions.append(pos);velocities.append(vel)
    with np.load(A8/'full36/OPTIMIZED_FULL36/active/RAW.npz') as baseline:
        old_ratios=[]
        for arm in range(2):
            a=np.array([baseline[key][13,arm] for key in ('hf_x','hf_v','hf_acceleration')]);b=np.array([baseline[key][14,arm] for key in ('hf_x','hf_v','hf_acceleration')])
            _,v=bridge_extrema(quintic(*a,*b,DT),DT);old_ratios.append(float(np.max(v/p.velocity)))
        old_pos=baseline['object_error'][:14];old_tau=baseline['tau_actual'][:14].reshape(-1,2,6)
        original_prefix=dict(position_RMSE_m=float(np.sqrt(np.mean(np.sum(old_pos[:,:3]**2,axis=1)))),
            new_old_applied_torque_peak_difference_Nm=float(np.max(abs(last['applied_torque']-old_tau))),
            new_old_payload_error_peak_difference=float(np.max(abs(last['object_error']-old_pos))),
            baseline_HF_velocity_ratios_same_tick=old_ratios)
    with gzip.open(folder/'FIRST_FAILURE.pkl.gz','rb') as stream:saved=pickle.load(stream)
    native={attr:np.array_equal(getattr(saved['data'],attr),last[key][-1]) for attr,key in
        [('qpos','post_qpos'),('qvel','post_qvel'),('qacc','native_qacc'),('qacc_warmstart','native_qacc_warmstart'),('sensordata','native_sensor'),('ctrl','native_ctrl')]}
    hf_equal=all(np.array_equal(np.array([node.x,node.v,node.acceleration]),last['hf_interface_reference_jet'][-1,i]) for i,node in enumerate(saved['state']['hf_nodes']))
    failure=read('N2_S3_STATIC_CORRECTED/FAILURE.json')
    result=dict(failure=failure,certificates=rows,original_S0_archived_same_tick=original_prefix,
        failed_channel='HF output continuous virtual reference, not REF1',
        physical_instability_proved=False,power_dual_or_world_COM_is_cause_of_failure_proved=False,
        inherited_HF_endpoint_clipping_does_not_enforce_continuous_speed=True,
        necessary_condition='for fixed1ms endpoints |x1-x0|>vmax*dt excludes every C1 interpolant obeying that scalar speed bound; does not exclude another output-reference generator or physical robot motion',
        native_last_applied_fields_equal=native,HF_committed_state_matches_last_applied=hf_equal,
        rejected_candidate_applied=False,physical_steps_after_this_rejection=0,
        first_validation_harness_attempt_steps=1,corrected_attempt_steps=14,total_new_physical_steps=15,
        continuous_certificate_scope='additional outer interval qualification active in B7 for both conceptual S0/S3; original P8A8 core C2 remainsOFF, old archived performance not reclassified')
    np.savez_compressed(OUT/'REFERENCE_FAILURE_CERTIFICATES.npz',first=firsts,last=lasts,coefficients=coefficients,position_extrema=positions,velocity_extrema=velocities,
        provenance=np.asarray('EXACT_RECONSTRUCTION of rejected virtual-reference curves, not physical velocity'))
    write(OUT/'REJECTION_AUDIT.json',result);return result

if __name__=='__main__':print(run(),flush=True)
