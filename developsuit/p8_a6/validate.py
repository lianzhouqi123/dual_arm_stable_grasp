"""Final read-only numerical validation; no mj_forward/mj_step calls."""
import gzip
import json
import pickle
from pathlib import Path
import numpy as np
from developsuit.p4_s3b.common import write,safe
from developsuit.p8_a3.run import W,csv_write
from .run import OUT,ROOT,STATES,CONFIGS,sha
from .analyze import load


def check_arrays(z,geometry,relative,requested_steps,grasps):
    n=len(z['time']);assert n==requested_steps
    np.testing.assert_array_equal(z['global_index'],np.arange(z['global_index'][0],z['global_index'][0]+n))
    assert np.max(abs(np.diff(z['time'])-.001))<1e-10
    assert np.all(z['post_state_finite']) and np.all(z['weld_active']) and not np.any(z['warning_count'])
    for key in ('tau_actual','ctrl_actual','qfrc_actuator_actual'):np.testing.assert_array_equal(z['tau_requested'],z[key])
    assert np.max(abs(z['tau_actual']))<80
    assert np.max(abs(z['exec_torque_closure']))<1e-11
    np.testing.assert_allclose(np.einsum('tij,tj->ti',z['P_I'],z['F_contact_est_body']),z['F_I_est'],atol=1e-11,rtol=0)
    np.testing.assert_allclose(np.einsum('tij,tj->ti',z['P_I'],z['F_contact_weld_body']),z['F_I_weld'],atol=1e-11,rtol=0)
    assert np.max(z['observer_sample_time']-z['observer_use_time'])<=1e-8
    assert np.max(z['measurement_available_time']-z['observer_use_time'])<=1e-8
    assert np.all((z['global_index'][:,None]-8500-z['peer_tick'])>=0)
    np.testing.assert_allclose(z['exec_J']@z['exec_qdd_star'][...,None]+z['exec_a_bias'][...,None]-z['exec_a_eef_self'][...,None],
        z['exec_task_accel_reconstruction_residual'][...,None],atol=1e-11,rtol=0)
    np.testing.assert_allclose((z['exec_mass']@z['exec_qdd_star'][...,None])[...,0],z['exec_tau_self'],atol=1e-11,rtol=0)
    # Independently reconstruct original-vs-corrected nominal EEF accelerations
    # from the declared COM state, using only already recorded scientific data.
    from scipy.spatial.transform import Rotation
    g=np.asarray(grasps)
    residual=[]
    for arm in range(2):
        pose=z['exec_object_pose_est'][:,arm]
        R=Rotation.from_quat(pose[:,[4,5,6,3]])
        r=R.apply(np.tile(g[arm,:3],(n,1)))
        if geometry:r+=pose[:,:3]-z['exec_payload_COM_est'][:,arm]
        ac=z['exec_a_o_self'][:,arm];omega=z['exec_V_o'][:,arm,3:]
        expected=np.c_[ac[:,:3]+np.cross(ac[:,3:],r)+np.cross(omega,np.cross(omega,r)),ac[:,3:]]
        residual.append(np.max(abs(expected-z['exec_nominal_a_eef_self'][:,arm])))
    assert max(residual)<1e-10
    if relative:
        assert np.max(abs(z['exec_reference_acceleration_correction'].sum(axis=1)))<1e-12
        assert z['exec_coord_age_s'].min()>=0 and z['exec_coord_age_s'].max()<=.00900000001
        assert np.max(abs((z['global_index']-8500)-z['exec_coord_epoch']-z['exec_coord_age_s']/.001))<1e-10
    else:
        omega=2*np.pi*2.5
        np.testing.assert_allclose(z['exec_reference_acceleration_correction'],
            z['exec_delta_acceleration']+2*omega*z['exec_delta_velocity']+omega**2*z['exec_delta_pose'],atol=1e-12,rtol=0)
    return dict(samples=n,JI=float(.0005*np.sum((z['F_I_est']*W)**2)),torque_peak=float(np.max(abs(z['tau_actual']))),
        nominal_mapping_reconstruction_peak=float(max(residual)),torque_closure_peak=float(np.max(abs(z['exec_torque_closure']))),
        Observer_vs_weld_internal_axis_peak=np.max(abs(z['F_I_est']-z['F_I_weld']),axis=0))


def validate(out=OUT):
    out=Path(out);records={};summaries=json.loads((out/'RUN_SUMMARIES.json').read_text())
    with gzip.open(out/'branches/circle_18s/H0/INITIAL.pkl.gz','rb') as stream:grasps=pickle.load(stream)['context']['calibration']['grasps']
    expected=json.loads((out/'PHYSICAL_INTERNAL_METRICS.json').read_text())['branches']
    for state in STATES:
        fingerprints=set();reference=None
        for name,spec in CONFIGS.items():
            key=state+'/'+name;folder=out/'branches'/state/name;s=summaries[key]
            assert s['completed'] and s['physical_steps']==2000 and s['failure'] is None
            fingerprints.add(s['initial_untreated_fingerprint'])
            params=json.loads((folder/'PARAMETERS.json').read_text())
            assert params['reaching_hz']==3 and params['execution_hz']==2.5 and params['kappa']==[2,2]
            assert not params['R1'] and not params['C2']
            if reference is None:reference=params['parameters']
            else:assert params['parameters']==reference
            z=load(folder/'RAW.npz');records[key]=check_arrays(z,spec['geometry'],spec['unified'],2000,grasps)
            assert abs(records[key]['JI']-expected[key]['JI'])<1e-10
            comm=load(folder/'COMMUNICATION.npz');assert len(comm['tick'])==200 and np.all(np.diff(comm['tick'])==10)
            if spec['unified']:
                packets=load(folder/'COORDINATION.npz')
                np.testing.assert_array_equal(packets['tick'],comm['tick'])
                np.testing.assert_array_equal(packets['reference_jet'].shape,(200,2,3,6))
            if name=='H0':assert json.loads((folder/'H0_EXACT_REPLAY.json').read_text())['passed']
        assert len(fingerprints)==1
    same=json.loads((out/'SAME_STATE_COMPARISON.json').read_text())
    for state,r in same.items():
        assert r['physical_steps']==0 and r['REF1_non_equivalent']
        for name in CONFIGS:
            for key in ('P','e_C','reaching_filtered'):assert r['comparisons'][name][key]['peak']==0
        for e in r['equivalence']:assert np.max(abs(np.asarray(e['anchored_total_delta'])))<1e-11
    full=out/'full36';s=json.loads((full/'SUMMARY.json').read_text());assert s['completed'] and s['physical_steps']==36000 and s['failure'] is None
    z=load(full/'RAW.npz');records['full36/G1+REF1']=check_arrays(z,True,True,27500,grasps)
    ledger=load(full/'STEP_LEDGER.npz')
    np.testing.assert_array_equal(ledger['physical_step'],np.arange(1,36001))
    np.testing.assert_allclose(ledger['start_time_s'],np.arange(36000)*.001,atol=1e-8,rtol=0)
    np.testing.assert_allclose(ledger['end_time_s'],np.arange(1,36001)*.001,atol=1e-8,rtol=0)
    assert len(load(full/'PREGRASP.npz')['time'])==8500
    with gzip.open(full/'INITIAL_ACTIVE.pkl.gz','rb') as stream:initial=pickle.load(stream)
    assert not initial['state']['controller'].reach_filter_state_by_arm
    for node in initial['state']['hf_nodes']:assert not np.any(node.x) and not np.any(node.v)
    from developsuit.p8_a3.run import parameter_values
    assert safe([parameter_values(node.parameters) for node in initial['state']['hf_nodes']])==reference
    for node in initial['state']['locals']:
        assert node.reference.qdot_r is None
        assert all(not np.any(w) for w in node.weights.values())
    for label in ('COORDINATION','COMMUNICATION'):
        packets=load(full/f'{label}.npz');np.testing.assert_array_equal(packets['tick'],np.arange(0,27500,10))
    source=json.loads((out/'SOURCE_AND_PARAMETER_RECORD.json').read_text())
    assert all(sha(ROOT/k)==v for k,v in source['production_hashes'].items())
    for file in ('control.py','mapping.py','reference.py','tests.py','run.py'):
        name='developsuit/p8_a6/'+file
        assert sha(ROOT/name)==source['hashes'][name]
    fullsources=json.loads((full/'SOURCE_HASHES.json').read_text())
    assert sha(ROOT/'developsuit/p8_a6/full36.py')==fullsources['developsuit/p8_a6/full36.py']
    assert json.loads((out/'CODE_TESTS.json').read_text())['passed']
    assert json.loads((out/'MAPPING_NUMERICAL_TESTS.json').read_text())['passed']
    result=dict(passed=True,matched_branches=8,matched_physical_steps=16000,continuous_from_zero_steps=36000,
        total_real_physical_steps=52000,physical_steps_during_validation=0,production_unchanged=True,
        matched_control_source_unchanged=True,H0_full2000_sample_replay_exact=True,
        actual_qdd_RBF_checked_by_live_adapter=True,records=records)
    write(out/'VALIDATION.json',result)
    # One compact manifest of this study's new raw artifacts, no history scan.
    write(out/'RAW_ARTIFACTS.json',{str(p.relative_to(out)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in out.rglob('*') if p.suffix in ('.npz','.gz') and 'source_snapshot' not in str(p)})
    tests=json.loads((out/'MAPPING_NUMERICAL_TESTS.json').read_text());rows=[]
    for t in tests['cases']:
        row=dict(case=t['case'],arm=t['arm'])
        for key in ('COM_analytic_axis_error','current_COM_input_axis_error','current_origin_input_axis_error','corrected_axis_error'):
            row.update({key+'_'+axis:abs(value) for axis,value in zip('xyz',t[key])})
        for key in ('velocity_axis_error','acceleration_axis_error'):
            row.update({'FD_h3e_4_'+key+'_'+axis:abs(value) for axis,value in zip('xyz',t['finite_difference'][1][key])})
        rows.append(row)
    csv_write(out/'MAPPING_ABSOLUTE_AXIS_ERRORS.csv',rows)
    print('PASS: 8 matched 2s branches + one continuous from-zero36s; 52000 real steps; Observer12D JI, COM mapping, finite relative execution, original safety, H0 exact replay and production source. Validation advanced no physics.')
    return result

if __name__=='__main__':validate()
