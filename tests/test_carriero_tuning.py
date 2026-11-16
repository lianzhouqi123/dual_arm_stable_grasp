import numpy as np

from analysis.carriero_tuning import candidate_plan,selection


def row(name,position=2.,angle=1.,force=4.,moment=2.,rate=50.,status='PASS'):
    return dict(candidate=name,status=status,position_peak_mm=position,orientation_peak_deg=angle,
        internal_force_rms_N=force,internal_moment_rms_Nm=moment,torque_rate_rms_Nm_s=rate)


def test_five_prescribed_physical_gain_groups():
    plan=candidate_plan();assert len(plan)==5
    assert plan[0]['servo']['kv_per_s']==40 and plan[0]['servo']['ki_per_s2']==400
    for c in plan:
        assert c['servo']['kv_per_s']==2*c['wn_rad_s'] and c['servo']['ki_per_s2']==c['wn_rad_s']**2
        assert c['upper']['k0']==200 and c['upper']['communication_period_s']==.01
    np.testing.assert_allclose(plan[3]['upper']['KP'],4*np.array(plan[0]['upper']['KP']))
    np.testing.assert_allclose(plan[3]['upper']['KD'],2*np.array(plan[0]['upper']['KD']))


def test_thresholds_have_priority_over_cost_or_method_name():
    rows=[row('C0',position=4),row('C1',force=1,moment=.5,rate=1,angle=2.01),row('C2',position=3,angle=2),row('C3',rate=40)]
    s=selection(rows);assert s['selected']=='C3' and s['targets_met_on_selection_sequence']
    assert next(r for r in s['ranking'] if r['candidate']=='C2')['meets_targets']


def test_no_eligible_candidate_is_reported_truthfully_with_fixed_fallback():
    s=selection([row('C0',position=4),row('C1',position=3.1,rate=100),row('C2',position=2,angle=3)])
    assert s['selected']=='C1' and not s['targets_met_on_selection_sequence']


def test_failed_numerics_cannot_win_selection():
    s=selection([row('C0',position=4),row('C1',position=.1,angle=.1,rate=.1,status='FAIL')])
    assert s['selected']=='C0' and len(s['ranking'])==1
