"""Read-only validation of actual gains, histories and physical performance."""
import argparse
import gzip
import json
import pickle
from pathlib import Path
import numpy as np
from developsuit.p4_s3b.common import write,demo,f,safe
from developsuit.p8_a3.run import parameter_values
from developsuit.p8_a6.validate import check_arrays
from developsuit.p8_a6.analyze import load
from .run import ROOT,OUT,A7,A6,STATES,ROUND1,sha


def saved(path):
    with gzip.open(path,'rb') as stream:return pickle.load(stream)


def gains(z,theta):
    n=len(z['time']);t=np.asarray(theta);omega=2*np.pi*2.5
    np.testing.assert_array_equal(z['exec_joint_parameters'],np.tile(t,(n,1)))
    np.testing.assert_array_equal(z['exec_lifecycle_gamma'],np.ones((n,2)))
    residual=z['hf_residual'];before=-residual
    np.testing.assert_array_equal(z['exec_force_input_before_multiplier'],before)
    np.testing.assert_allclose(z['exec_force_input_after_multiplier'],t[0]*before,atol=1e-12,rtol=1e-14)
    np.testing.assert_array_equal(z['exec_force_input_after_multiplier'],z['hf_force'])
    np.testing.assert_array_equal(residual,z['F_contact_est_world']-z['exec_desired_contact'])
    e=z['exec_REF_relative_error_jet'];pos=t[1]*(omega**2)*e[:,0];vel=t[2]*(2*omega)*e[:,1]
    np.testing.assert_array_equal(pos,z['exec_REF_relative_position_feedback'])
    np.testing.assert_array_equal(vel,z['exec_REF_relative_velocity_feedback'])
    np.testing.assert_array_equal(vel+pos,z['exec_REF_relative_feedback'])
    np.testing.assert_array_equal(z['exec_REF_relative_command'],z['exec_REF_relative_feedforward']+(vel+pos))


def validate(out=OUT):
    out=Path(out);demo._configure();source=json.loads((out/'SOURCE_AND_PARAMETER_RECORD.json').read_text())
    assert all(sha(ROOT/p)==h for p,h in source['hashes'].items()),'frozen source changed'
    assert json.loads((out/'CODE_TESTS.json').read_text())['passed']
    assert json.loads((out/'C0_REPLAY_EQUIVALENCE.json').read_text())['passed']
    assert json.loads((out/'SAME_STATE_PARAMETER_ORTHOGONALITY.json').read_text())
    base=out/'full36/C0_REPLAY_FULL36';initial=saved(base/'active/INITIAL.pkl.gz')
    g=initial['context']['calibration']['grasps'];params=safe([parameter_values(n.parameters) for n in initial['state']['hf_nodes']])
    records={};fingerprints={s:set() for s in STATES};reference_fingerprints={s:set() for s in STATES};short_steps=0
    full_center=load(base/'active/RAW.npz')
    for round_name,number in (('round1',9),('round2',6)):
        summaries=json.loads((out/round_name/'RUN_SUMMARIES.json').read_text());cfg=json.loads((out/round_name/'CONFIGS.json').read_text())
        assert len(cfg)==number and len(summaries)==number*2
        for key,s in summaries.items():
            assert s['completed'] and s['physical_steps']==2000 and s['failure'] is None
            short_steps+=s['physical_steps'];state,name=key.split('/');folder=out/round_name/'branches'/key
            p=json.loads((folder/'PARAMETERS.json').read_text())
            assert p['parameters']==params and p['reaching_hz']==3 and p['execution_hz']==2.5 and p['kappa']==[2,2]
            assert not p['R1'] and not p['C2']
            theta=cfg[name];z=load(folder/'RAW.npz');gains(z,theta)
            records[round_name+'/'+key]=check_arrays(z,True,True,2000,g)
            fingerprints[state].add(s['untreated_fingerprint']);reference_fingerprints[state].add(s['reference_history_fingerprint'])
            a=saved(folder/'INITIAL.pkl.gz');original=saved(base/'active/checkpoints'/f'{STATES[state]}s.pkl.gz')
            for arm in range(2):
                x=a['state']['hf_nodes'][arm].core;y=original['state']['hf_nodes'][arm].core
                for field in ('x','v','acceleration','last_input'):np.testing.assert_array_equal(getattr(x,field),getattr(y,field))
            for field in ('epoch','ref','actual'):
                np.testing.assert_array_equal(a['adapter_state']['relative'][field],original['adapter_state']['relative'][field])
            comm=load(folder/'COMMUNICATION.npz');packet=load(folder/'COORDINATION.npz')
            assert len(comm['tick'])==200 and np.all(np.diff(comm['tick'])==10)
            np.testing.assert_array_equal(comm['tick'],packet['tick'])
            if name=='C0':
                index=STATES[state]*1000-8500
                for field in ('qpos','qvel_full','F_I_est','tau_actual','hf_x','hf_v','hf_acceleration','exec_qdd_star'):
                    np.testing.assert_array_equal(z[field],full_center[field][index:index+2000])
    assert short_steps==60000 and all(len(x)==1 for x in fingerprints.values()) and all(len(x)==1 for x in reference_fingerprints.values())
    native_steps=0;models=[];schedules={};native_data={}
    expected={'C0_REPLAY_FULL36':([1,1,1],True),'OPTIMIZED_FULL36':([1.65,1.8,1.8],True),
              'HELDOUT_G1_ONLY':([1,1,1],False),'HELDOUT_C0':([1,1,1],True),'HELDOUT_OPTIMIZED':([1.65,1.8,1.8],True)}
    for label,(theta,ref) in expected.items():
        folder=out/'full36'/label;s=json.loads((folder/'SUMMARY.json').read_text())
        assert s['completed'] and s['physical_steps']==36000 and s['failure'] is None;native_steps+=s['physical_steps']
        z=load(folder/'active/RAW.npz');native_data[label]=z
        if ref:gains(z,theta)
        records[label]=check_arrays(z,True,ref,27500,g)
        ledger=load(folder/'STEP_LEDGER.npz');np.testing.assert_array_equal(ledger['physical_step'],np.arange(1,36001))
        np.testing.assert_allclose(ledger['end_time_s'],np.arange(1,36001)*.001,atol=1e-8,rtol=0)
        zero=saved(folder/'INITIAL_ZERO_NATIVE.pkl.gz')['data'];models.append(zero.model.__getstate__())
        origin=saved(base/'INITIAL_ZERO_NATIVE.pkl.gz')['data']
        for field in ('qpos','qvel','ctrl','act','eq_active','qacc_warmstart'):np.testing.assert_array_equal(getattr(zero,field),getattr(origin,field))
        schedules[label]=load(folder/'TASK_SCHEDULE.npz')
        ini=saved(folder/'active/INITIAL.pkl.gz')
        assert safe([parameter_values(n.parameters) for n in ini['state']['hf_nodes']])==params
        comm=load(folder/'active/COMMUNICATION.npz');np.testing.assert_array_equal(comm['tick'],np.arange(0,27500,10))
    assert all(m==models[0] for m in models)
    original_schedule=schedules['C0_REPLAY_FULL36'];anchor=initial['context']['initial']['anchor_pose']
    sine=f._build_task_schedule(anchor,demo.TRAJECTORY_TYPE)['mount_reference']
    for label,s in schedules.items():
        for field in ('desired_pose','desired_twist','desired_acceleration'):assert np.array_equal(s[field],original_schedule[field],equal_nan=True)
        expected_mount=original_schedule['mount_reference']+(.25*sine if label.startswith('HELDOUT') else 0)
        np.testing.assert_array_equal(s['mount_reference'],expected_mount)
    for label,original in (('HELDOUT_C0','C0_REPLAY_FULL36'),('HELDOUT_OPTIMIZED','OPTIMIZED_FULL36')):
        for field in ('qpos','qvel_full','tau_actual','F_I_est'):
            np.testing.assert_array_equal(native_data[label][field][:17500],native_data[original][field][:17500])
    assert short_steps+native_steps==240000
    selection=json.loads((out/'FROZEN_SELECTION.json').read_text());assert selection['config']=='C13' and selection['theta']==[1.65,1.8,1.8]
    old_manifest=json.loads((A7/'RAW_ARTIFACT_MANIFEST.json').read_text())
    for path in ('full36/G1_ONLY_FULL36/active/RAW.npz','full36/G1_ONLY_FULL36/INITIAL_ZERO_NATIVE.pkl.gz'):
        assert sha(A7/path)==old_manifest[path]['sha256']
    result=dict(passed=True,real_physical_steps=240000,short_steps=short_steps,native_steps=native_steps,
        physical_steps_during_validation=0,matched_C0_REF1_history=True,REF1_prediction_history_restored=True,
        no_parameter_state_reset=True,actual_multipliers_verified=True,all_gammas_original_1=True,
        heldout_preregistered_sine125_only=True,heldout_pre26_scientific_arrays_exact=True,
        production_and_prior_research_sources_unchanged=True,records=records)
    write(out/'VALIDATION.json',result)
    print('PASS: 30 matched2s branches +5 continuous36s runs =240000 real physical steps; actual force/P/D multipliers, preserved C0/REF1 histories, clocks, full12D Observer JI, original safety and held-out sine125 condition. No physics advanced.')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=OUT);validate(p.parse_args().out)
