"""Reconstruct the rejected C request from its saved causal prefix, no physics.

The terminal native state is the actual pre-application rejection state. Only
the controller memory touched by the rejected proposal is restored from the
accepted prefix. The identical extra-bound rejection must recur before ctrl.
"""
import copy
from unittest.mock import patch
import mujoco
import numpy as np
from developsuit.p4_s3b.runtime_tools import load_fixture,save_fixture
from developsuit.p8_a3 import run as a3
from .baseline import OUT,STATES,load,write
from .primary_causal import ReachHistoryPort,NAME


def run(out=OUT):
    results={}
    for state in STATES:
        folder=out/'branches'/state/NAME
        if not folder.exists():continue
        import json
        summary=json.loads((folder/'SUMMARY.json').read_text())
        if summary['passed']:continue
        initial,context=load_fixture(folder/'INITIAL.pkl.gz')
        rt,_=load_fixture(folder/'TERMINAL.pkl.gz')
        z=load(folder/'RAW.npz');n=len(z['time'])
        # No learning update was executed for the rejected proposal.
        for arm,node in enumerate(rt.locals):
            assert node.update_count==initial.locals[arm].update_count+n
            node.reference._qdot_r=z['audit_rbf_qdot_r_on'][-1,arm].copy()
        rt.controller.reach_filter_state_by_arm={a:z['reaching_filtered'][-1,a].copy() for a in range(2)}
        rt.controller.tick=initial.controller.tick+n
        rt.hf_nodes=copy.deepcopy(initial.hf_nodes)
        for i in range(n):
            for arm,node in enumerate(rt.hf_nodes):node.observe(int(z['feedback_control_tick'][i]),z['hf_residual'][i,arm],True)
        for arm,node in enumerate(rt.hf_nodes):
            for name,key in (('x','hf_x'),('v','hf_v'),('acceleration','hf_acceleration')):
                assert np.array_equal(getattr(node,name),z[key][-1,arm])
        rt.wrench_estimator.estimate_count=n
        assert rt.offset==initial.offset+n
        assert np.array_equal(rt.data.ctrl[rt.setup['arm_actuators']],z['ctrl_actual'][-1])
        saved_ctrl=rt.data.ctrl.copy();saved_time=float(rt.data.time)
        save_fixture(rt,context,folder/'RECONSTRUCTED_PRE_REJECTION.pkl.gz')
        off=load(out/'branches'/state/'OFF/RAW.npz')
        coordinator=dict(initial_offset=initial.offset,reference_index=off['global_index'],reference_reach=off['reaching_filtered'],
            previous_extra=z['C_extra_tau_total'][-1].copy(),events=[])
        def forbidden(*args,**kwargs):raise AssertionError('Rejected shadow cannot forward/integrate physics')
        with ReachHistoryPort(rt,coordinator) as port,a3.ExecutionAudit(rt,port='ON',check_purity=True) as audit:
            with patch.object(mujoco,'mj_step',forbidden),patch.object(mujoco,'mj_forward',forbidden):
                try:rt.step()
                except RuntimeError as exc:
                    assert 'C frozen extra' in str(exc)
                else:raise AssertionError('Identical rejection did not recur')
        actual=coordinator['events'][0];original=summary['C_extra_events'][0]
        error=float(np.max(abs(np.asarray(actual['extra'])-np.asarray(original['extra']))))
        assert error<1e-12
        assert float(rt.data.time)==saved_time and np.array_equal(rt.data.ctrl,saved_ctrl)
        np.savez_compressed(folder/'REJECTED_TICK_RECONSTRUCTION.npz',**audit.row,
            rejected_extra_tau=actual['extra'],rejected_extra_rate=actual['rate'],
            rejected_extra_tau_self=np.asarray([p['self_torque'] for p in port.extra]),
            rejected_extra_tau_RBF=np.asarray([p['RBF_torque'] for p in port.extra]),
            normal_reaching=np.asarray([p['normal_reach'] for p in port.primary]),
            used_reaching=np.asarray([p['used_reach'] for p in port.primary]),
            applied_ctrl_unchanged=rt.data.ctrl[rt.setup['arm_actuators']].copy(),time=saved_time)
        results[state]=dict(passed=True,rejection_extra_peak_replay_error_Nm=error,
            raw_prefix_samples=n,physical_steps=0,ctrl_unchanged=True,actual_rejected_request_saved=True,
            state_provenance='Actual terminal native mechanics; controller pre-proposal memory restored from accepted raw prefix; shadow exactly reproduces recorded rejection',
            caveat='Reconstructed rejected request is separately labelled; it was never applied.')
    write(out/'C_REJECTION_REPLAY.json',results)
    print('Rejected C request independently reconstructed; zero physics steps.',flush=True)


if __name__=='__main__':
    import argparse
    from pathlib import Path
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=OUT);run(parser.parse_args().out)
