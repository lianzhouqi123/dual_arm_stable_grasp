"""Native-state interface tests; no physical integration/mj_step performed."""
import copy,json
import mujoco
import numpy as np
from .configuration import OUT,ROOT,PARAMETERS
from .controller import ChenAdapted
from .geometry import coupled_dynamics,object_dynamics,A,Adot
from .run_physical import calibration,dump,HISTORICAL
from developsuit.published_baselines_v2.common import plant,DT,load_data,clone_setup,Measurements,hard_safety

def main():
    results=[]
    for state in ['S1','S2']:
        m=mujoco.MjModel.from_xml_path(str(plant.XML_DEFAULT));m.opt.timestep=DT
        d=load_data(HISTORICAL/f'{state}_full_mjdata.pkl.gz',m);s=clone_setup(m,d)
        before=d.qpos.copy();io=Measurements(s);local=io.local();sched=dict(np.load(HISTORICAL/'diagnostic_task_schedule.npz'))
        p=PARAMETERS;cal=calibration();c=ChenAdapted(p,sched,cal,local)
        tick=int(round(d.time/DT));t=float(d.time)
        tau,e=c.step(t,tick,local)
        # Current neighbor input mutation cannot influence own controller until
        # a packet generated from it arrives at the declared causal boundary.
        altered=copy.deepcopy(local)
        for key in ('poses','twists','q','dq','mass','bias','jacobians','contact'):
            if key in ('mass','jacobians'):altered[key][1]*=1.01
            elif key=='poses':altered[key][1,:3]+=.003
            else:altered[key][1]+=np.ones_like(altered[key][1])*.01
        a=ChenAdapted(p,sched,cal,local);ta,ea=a.step(t,tick,altered)
        error=float(np.max(abs(tau[:6]-ta[:6])));assert error==0
        # Direct desired reference mutation is permitted for root0 only. The
        # follower's same-time output must be completely unaffected.
        changed={k:v.copy() for k,v in sched.items()};changed['desired_pose'][tick,:3]+=.01
        b=ChenAdapted(p,changed,cal,local);tb,eb=b.step(t,tick,local)
        follower_error=float(np.max(abs(tau[6:]-tb[6:])));assert follower_error==0
        # 1ms odd physical tick must retain the full previous input/state.
        hold=copy.deepcopy(c);tau2,e2=hold.step(t+DT,tick+1,altered)
        assert np.array_equal(tau,tau2) and not e2['local_calculated'].any() and not e2['event_triggered'].any()
        assert len(hold.bus.events)==2
        recon=float(np.max(abs(e['tau_request']-(e['tau_equivalent']+e['tau_robust']+e['tau_disturbance']+e['tau_internal']))))
        assert recon<1e-11
        curvature_errors=[]
        for i in range(2):
            dyn,_=coupled_dynamics(i,local,cal['grasps'][i],cal['raw_payload'],None,.002)
            mo,ho=object_dynamics(dyn['x'],dyn['dx'],cal['raw_payload'])
            mapping=dyn['wrench_map'];xdd=np.array([.1,-.2,.3,-.4,.5,-.6])
            # Exact coordinate transform identity, not merely the initial
            # low-velocity state: enforce a nonzero angular chart velocity.
            xx=dyn['x'].copy();vv=np.array([.02,-.03,.01,.3,-.2,.4])
            direct=.5*mapping@(mo@(A(xx)@xdd+Adot(xx,vv)@vv)+ho)
            split=(.5*mapping@mo@A(xx))@xdd+.5*mapping@(ho+mo@Adot(xx,vv)@vv)
            err=float(np.max(abs(direct-split)));assert err<1e-12
            expected=.5*mapping@(ho+mo@Adot(dyn['x'],dyn['dx'])@dyn['dx'])
            assert np.max(abs(dyn['payload_bias']-expected))<1e-12
            curvature_errors.append(err)
        try:hard_safety(s,np.r_[80.,np.zeros(11)])
        except RuntimeError as ex:assert str(ex)=='joint torque bound reached'
        else:raise AssertionError('original 80 Nm reject not enforced')
        assert np.array_equal(d.qpos,before)
        np.savez_compressed(OUT/f'{state}_initial_coupled_interface.npz',Mbar=e['Mbar'],B=e['mapping_B'],
                            tau_request=e['tau_request'],tau_equivalent=e['tau_equivalent'],
                            arm_bias=e['nominal_arm_bias'],arm_curvature=e['nominal_arm_curvature'],payload_bias=e['nominal_payload_bias'])
        results.append(dict(state=state,time_s=t,root_current_peer_mutation_error=error,
            follower_direct_desired_mutation_error=follower_error,torque_reconstruction_error=recon,
            object_chart_acceleration_transform_errors=curvature_errors,
            odd_tick_holds=True,hard80_rejects=True,native_state_not_advanced=True,
            arm_J_sigma_min=e['arm_J_sigma_min'].tolist(),Mbar_sigma_min=e['Mbar_sigma_min'].tolist(),
            initial_request_peak_Nm=float(np.max(abs(tau)))))
    dump(OUT/'live_interface_tests.json',dict(passed=True,physical_steps=0,tests=results,
        original_DOB_stability_claim_passed=False,phase_C_automatic_permission=False))
    print(json.dumps(results))

if __name__=='__main__':main()
