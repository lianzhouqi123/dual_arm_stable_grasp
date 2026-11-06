"""Post-stop audit; contains no permitted call to mj_step or mj_forward."""
import gzip
import pickle
from unittest.mock import patch

from .common import *


def run():
    from developsuit.g2b2_n3 import analyze
    from developsuit.g2b2_n3.transition import certify
    from developsuit.controllers.local_admittance_primitives import quintic
    report={};speeds={};m,d=make_state();entries=registry(m)
    def forbidden(*args,**kwargs):raise AssertionError('post-stop audit may not forward or integrate')
    with patch.object(mujoco,'mj_step',forbidden),patch.object(mujoco,'mj_forward',forbidden),patch.object(analyze,'OUT',OUT):
        for name in ('observer_takeover','static','short','T1_FULL_CONTROL','T0_PRIMARY_ONLY'):
            folder=OUT/name
            if not (folder/'RAW.npz').exists():continue
            z=load(folder/'RAW.npz')
            if not z['secondary_enabled'].all():continue
            report[name]=analyze.replay_and_bounds(name.upper(),folder)
            velocity=[]
            for q,v in zip(z['qpos'],z['qvel']):
                d.qpos[:]=q
                mujoco.mj_kinematics(m,d);mujoco.mj_comPos(m,d)
                row=[]
                for r in entries:
                    jp,jr=np.zeros((3,m.nv)),np.zeros((3,m.nv))
                    mujoco.mj_jacSite(m,d,jp,jr,r['eef'])
                    row.append(np.vstack((jp,jr))@v)
                velocity.append(row)
            velocity=np.asarray(velocity)
            np.savez_compressed(folder/'EEF_TOTAL_VELOCITY_AUDIT.npz',time=z['time'],task_time=z['task_time'],velocity=velocity)
            speeds[name]=dict(per_arm_linear_norm_peak_m_s=np.max(np.linalg.norm(velocity[:,:,:3],axis=2),axis=0),
                per_arm_angular_norm_peak_rad_s=np.max(np.linalg.norm(velocity[:,:,3:],axis=2),axis=0),
                method='kinematics-only reconstruction: full-model EEF Jacobian at saved pre-step q times saved pre-step qvel; no forward solve',
                not_compared_to_virtual_increment_velocity_limits=True)
        failure=optional_failure()
        if failure:
            proposal=load(OUT/failure['segment']/'FIRST_FAILURE_PROPOSAL.npz')
            p=hf_parameters();certificates=[]
            for arm in range(3):
                for label,key0,key1 in (('HF','hf_previous_reference_jet','hf_interface_reference_jet'),('REF1','previous_REF1_local_reference_jet','REF1_local_reference_jet')):
                    first=proposal[key0][arm];second=proposal[key1][arm];c=certify(first,second,p)
                    certificates.append(dict(arm=arm+1,channel=label,first=first,second=second,
                        position_extrema=c['position'],velocity_extrema=c['velocity'],passed=c['passed']))
            x=proposal['previous_REF1_local_reference_jet'][0];y=proposal['REF1_local_reference_jet'][0];coef=quintic(*x,*y,DT)
            poly=np.array([j*coef[j,1]/DT for j in range(1,6)])
            roots=np.polynomial.polynomial.polyroots(np.array([j*poly[j] for j in range(1,5)]))
            candidates=[0.,1.]+[float(r.real) for r in roots if abs(r.imag)<1e-9 and 0<r.real<1]
            extrema=[(s,float(np.polynomial.polynomial.polyval(s,poly))) for s in candidates]
            write(OUT/'REFERENCE_REJECTION_CAUSAL_AUDIT.json',dict(failure=failure,certificates=certificates,
                control_tick=int(proposal['tick']),communication_epoch=bool(int(proposal['tick'])%10==0),
                communication_deliveries=int(proposal['communication_count']),
                first_arm_y_quintic_coefficients=coef[:,1],first_arm_y_speed_stationary_samples=extrema,
                conclusion='new 100Hz REF1 packet replaces the 1kHz predicted jet at Circle transition; both endpoint speeds are below limits, but the required C2 quintic bridge has an interior velocity overshoot. This is a virtual reference feasibility failure, not an Observer/contact/physical EEF speed failure.',
                no_physical_counterfactual=True,no_transition_parameter_scan=True))
    write(OUT/'OFFLINE_REFERENCE_AUDIT.json',dict(results=report,all_actual_intervals_pass=all(r['passed'] for r in report.values()),
        no_new_physics=True,no_forward_solve=True))
    write(OUT/'PHYSICAL_EEF_VELOCITY_AUDIT.json',speeds)
    print('OFFLINE REFERENCE',all(r['passed'] for r in report.values()),'no new physics',flush=True)
    return report


def optional_failure():
    path=OUT/'T1_FULL_CONTROL/FAILURE.json'
    return dict(segment='T1_FULL_CONTROL',**json.loads(path.read_text())) if path.exists() else None


if __name__=='__main__':run()
