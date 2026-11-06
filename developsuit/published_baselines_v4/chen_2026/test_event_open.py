"""Native vs diagnostic switch, source-consistent phase and isolated authority."""
import copy,json
import numpy as np
from .configuration import OUT,PARAMETERS,freeze
from .controller import Node
from .source_audit import gate
from developsuit.published_baselines_v3.chen_2026.controller import Node as HistoricalNode


def main():
    freeze();p=PARAMETERS;initial=np.array([0.,0.,0.,1.,0.,0.,0.])
    dyn=dict(x=np.zeros(6),dx=np.zeros(6),pose=initial,eef_point=np.zeros(3),wrench_map=np.eye(6),
        hbar=np.zeros(6),Mbar=np.eye(6),B=np.eye(6),J=np.eye(6),arm_bias=np.zeros(6),arm_curvature=np.zeros(6),payload_bias=np.zeros(6),
        drift=np.zeros(6),drift_dot=np.zeros(6),jdot=np.zeros((6,6)),sigma_min=1.,Mbar_sigma_min=1.)
    leader=(np.zeros(6),np.zeros(6))
    native=Node(0,p,initial);old=HistoricalNode(0,p,initial);opened=Node(0,p,initial,force_refresh=True)
    for i in range(3):
        for n in (native,old,opened):n.internal_integral=np.ones(6)*(.001*i)
        a,ea,_=native.calculate(i*2,i*.002,dyn,np.zeros(6),None,leader)
        b,eb,_=old.calculate(i*2,i*.002,dyn,np.zeros(6),None,leader)
        o,eo,_=opened.calculate(i*2,i*.002,dyn,np.zeros(6),None,leader)
        np.testing.assert_array_equal(a,b)
        for name in ['phat','vhat','e1I','e2I','phi1','phi2','zeta','internal_integral','vsigma','vd','lambda3','lambda5']:
            np.testing.assert_array_equal(getattr(native,name),getattr(old,name))
        np.testing.assert_allclose(eo['tau_held'],eo['tau_request'],atol=1e-14)
        assert abs(ea['event_condition']-p['gamma1']*(ea['event_threshold']-np.linalg.norm(ea['previous_held']-ea['tau_request'])))<1e-14
        if i:
            assert not ea['event_triggered'] and eo['event_triggered'] and eo['event_forced_only']
            assert not np.array_equal(a,o)
    result=dict(passed=True,native_output_and_internal_states_exactly_match_C3=True,
        one_switch_opens_only_execution_gate=True,computed_internal_unchanged_at_matched_initial_state=True,
        threshold_logs_preupdate_Gamma=True,force_refresh_not_source_consistency_qualification=True,
        synthetic_only=True,physical_steps=0)
    (OUT/'interface_tests.json').write_text(json.dumps(result,indent=2)+'\n');print(result)


if __name__=='__main__':main()
