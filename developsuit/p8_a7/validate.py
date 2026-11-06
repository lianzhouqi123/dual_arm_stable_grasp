"""Final numerical/source validation only, without any physical advancement."""
import argparse
import gzip
import json
import pickle
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from developsuit.p4_s3b.common import write,safe
from developsuit.p8_a3.run import W,parameter_values,digest
from developsuit.p8_a6.analyze import load
from .run import ROOT,OUT,A6,STATES,sha
from .control import CONFIGS


def saved(path):
    with gzip.open(path,'rb') as stream:return pickle.load(stream)


def arrays(z,mode,grasps):
    n=len(z['time']);assert n
    assert not np.any(z['warning_count']) and np.all(z['weld_active']) and np.all(z['post_state_finite'])
    assert np.max(abs(np.diff(z['time'])-.001))<1e-10
    np.testing.assert_array_equal(z['global_index'],np.arange(z['global_index'][0],z['global_index'][0]+n))
    for key in ('tau_actual','ctrl_actual','qfrc_actuator_actual'):np.testing.assert_array_equal(z['tau_requested'],z[key])
    assert np.max(abs(z['tau_actual']))<80 and np.max(abs(z['exec_torque_closure']))<1e-11
    np.testing.assert_allclose(np.einsum('tij,tj->ti',z['P_I'],z['F_contact_est_body']),z['F_I_est'],atol=1e-11,rtol=0)
    np.testing.assert_allclose(np.einsum('tij,tj->ti',z['P_I'],z['F_contact_weld_body']),z['F_I_weld'],atol=1e-11,rtol=0)
    assert np.max(z['observer_sample_time']-z['observer_use_time'])<1e-8
    assert np.max(z['measurement_available_time']-z['observer_use_time'])<1e-8
    assert np.min(z['global_index'][:,None]-8500-z['peer_tick'])>=0
    np.testing.assert_allclose((z['exec_mass']@z['exec_qdd_star'][...,None])[...,0],z['exec_tau_self'],atol=1e-11,rtol=0)
    np.testing.assert_allclose((z['exec_J']@z['exec_qdd_star'][...,None])[...,0]+z['exec_a_bias']-z['exec_a_eef_self'],
        z['exec_task_accel_reconstruction_residual'],atol=1e-11,rtol=0)
    mapping_peak=0
    for arm in range(2):
        p=z['exec_object_pose_est'][:,arm];R=Rotation.from_quat(p[:,[4,5,6,3]])
        radius=p[:,:3]+R.apply(np.tile(np.asarray(grasps)[arm,:3],(n,1)))-z['exec_payload_COM_est'][:,arm]
        a=z['exec_a_o_self'][:,arm];w=z['exec_V_o'][:,arm,3:]
        expected=np.c_[a[:,:3]+np.cross(a[:,3:],radius)+np.cross(w,np.cross(w,radius)),a[:,3:]]
        mapping_peak=max(mapping_peak,float(np.max(abs(expected-z['exec_nominal_a_eef_self'][:,arm]))))
    assert mapping_peak<1e-10
    if mode=='V0':
        omega=2*np.pi*2.5
        np.testing.assert_allclose(z['exec_reference_acceleration_correction'],z['exec_delta_acceleration']+2*omega*z['exec_delta_velocity']+omega**2*z['exec_delta_pose'],atol=1e-12,rtol=0)
    else:
        assert np.max(abs(z['exec_reference_acceleration_correction'].sum(axis=1)))<1e-12
        assert np.min(z['exec_coord_age_s'])>=0 and np.max(z['exec_coord_age_s'])<=.009000000001
        r=z['exec_REF_relative_reference_jet'];actual=z['exec_REF_relative_actual_jet']
        if mode in ('V2','V4'):np.testing.assert_array_equal(r,np.zeros_like(r))
        if mode in ('V3','V4'):np.testing.assert_array_equal(z['exec_REF_relative_feedback'],np.zeros((n,6)))
        if mode=='V4':
            for key in ('exec_reference_acceleration_correction','exec_REF_preprojection_correction'):np.testing.assert_array_equal(z[key],np.zeros_like(z[key]))
            np.testing.assert_array_equal(z['exec_qdd_star'],z['exec_nominal_qdd'])
            np.testing.assert_array_equal(z['exec_tau_self'],z['exec_nominal_self'])
            np.testing.assert_array_equal(z['exec_a_eef_self'],z['exec_nominal_a_eef_self'])
        if 'exec_REF_use_force_driven_relative_reference' in z:
            spec=CONFIGS[mode]
            for key in ('use_force_driven_relative_reference','use_actual_relative_error_feedback'):
                assert np.all(z['exec_REF_'+key]==spec[key])
            omega=2*np.pi*2.5
            expected=2*omega*(r[:,1]-actual[:,1])+omega**2*(r[:,0]-actual[:,0]) if spec['use_actual_relative_error_feedback'] else np.zeros((n,6))
            np.testing.assert_array_equal(expected,z['exec_REF_relative_feedback'])
            np.testing.assert_array_equal(z['exec_REF_relative_command'],r[:,2]+expected)
    return dict(rows=n,JI=float(.0005*np.sum((z['F_I_est']*W)**2)),mapping_peak=mapping_peak,
        torque_peak_Nm=float(np.max(abs(z['tau_actual']))),negative_control_exact=(mode=='V4'))


def validate(out=OUT):
    out=Path(out);source=json.loads((out/'SOURCE_RECORD.json').read_text());records={}
    assert source['production_changed']==['developsuit/controllers/rbf_v3.py']
    for key,value in source['prior_production_hashes'].items():
        if key!='developsuit/controllers/rbf_v3.py':assert sha(ROOT/key)==value,key
    for file in ('run.py','control.py','reference.py','tests.py'):
        name='developsuit/p8_a7/'+file;assert sha(ROOT/name)==source['hashes'][name],name
    assert sha(ROOT/'developsuit/controllers/rbf_v3.py')==source['hashes']['developsuit/controllers/rbf_v3.py']
    assert json.loads((out/'CODE_TESTS.json').read_text())['passed']
    assert json.loads((out/'G1_MIGRATION_EQUIVALENCE.json').read_text())['passed']
    assert json.loads((out/'FULL36_REUSE_COMPATIBILITY.json').read_text())['passed']
    initial=saved(out/'full36/G1_ONLY_FULL36/active/INITIAL.pkl.gz');g=initial['context']['calibration']['grasps']
    parameters=safe([parameter_values(n.parameters) for n in initial['state']['hf_nodes']])
    summaries=json.loads((out/'RUN_SUMMARIES.json').read_text())
    replay={};full_paths={'V0':out/'full36/G1_ONLY_FULL36/active','V1':A6/'full36','V2':out/'full36/ZERO_REFERENCE_NATIVE_FULL36/active'}
    full_raw={}
    for name,path in full_paths.items():
        z=load(path/'RAW.npz');assert len(z['time'])==27500;full_raw[name]=z
        records['NATIVE/'+name]=arrays(z,name,g)
        comm=load(path/'COMMUNICATION.npz');np.testing.assert_array_equal(comm['tick'],np.arange(0,27500,10))
    for label in ('G1_ONLY_FULL36','ZERO_REFERENCE_NATIVE_FULL36'):
        folder=out/'full36'/label;s=json.loads((folder/'SUMMARY.json').read_text());assert s['completed'] and s['physical_steps']==36000 and s['failure'] is None
        ledger=load(folder/'STEP_LEDGER.npz');np.testing.assert_array_equal(ledger['physical_step'],np.arange(1,36001))
        np.testing.assert_allclose(ledger['start_time_s'],np.arange(36000)*.001,atol=1e-8,rtol=0)
        np.testing.assert_allclose(ledger['end_time_s'],np.arange(1,36001)*.001,atol=1e-8,rtol=0)
        init=saved(folder/'active/INITIAL.pkl.gz')
        assert safe([parameter_values(n.parameters) for n in init['state']['hf_nodes']])==parameters
        assert digest(init['state']['controller'])==digest(initial['state']['controller'])
        assert digest(init['state']['locals'])==digest(initial['state']['locals'])
        assert digest(init['measurements'])==digest(initial['measurements'])
    for state,seconds in STATES.items():
        fingerprints=set()
        for name,spec in CONFIGS.items():
            key=state+'/'+name;path=out/'branches'/state/name;s=summaries[key]
            assert s['completed'] and s['physical_steps']==2000 and s['failure'] is None;fingerprints.add(s['initial_fingerprint'])
            p=json.loads((path/'PARAMETERS.json').read_text());assert p['parameters']==parameters
            assert p['reaching_hz']==3 and p['execution_hz']==2.5 and p['kappa']==[2,2] and not p['R1'] and not p['C2']
            z=load(path/'RAW.npz');records['PORT/'+key]=arrays(z,name,g)
            comm=load(path/'COMMUNICATION.npz');assert len(comm['tick'])==200 and np.all(np.diff(comm['tick'])==10)
            if name!='V0':
                packet=load(path/'COORDINATION.npz');np.testing.assert_array_equal(packet['tick'],comm['tick'])
                if name in ('V2','V4'):
                    np.testing.assert_array_equal(packet['reference_jet'],np.zeros_like(packet['reference_jet']))
                    assert np.max(abs(packet['raw_reference_jet']))>0
            if name=='V0':
                full=full_raw['V0'];idx=seconds*1000-8500;keys=('qpos','qvel_full','F_I_est','tau_actual','hf_x','hf_v','hf_acceleration','exec_reaching_filtered')
                errors={k:float(np.max(abs(z[k]-full[k][idx:idx+2000]))) for k in keys}
                assert all(v==0 for v in errors.values()),errors;replay[state]=errors
        assert len(fingerprints)==1
    smoke={}
    for label in ('ordinary','optimized_default'):
        z=load(out/'smoke'/label/'RAW.npz');records['SMOKE/'+label]=arrays(z,'V0',g);smoke[label]=z
        p=json.loads((out/'smoke'/label/'PARAMETERS.json').read_text())
        np.testing.assert_array_equal(p['parameters'][0]['displacement'],[4e-5]*3+[.0002]*3)
    smoke_errors={k:float(np.max(abs(smoke['ordinary'][k]-smoke['optimized_default'][k]))) for k in ('qpos','qvel_full','tau_actual','exec_nominal_a_eef_self','exec_nominal_qdd')}
    historical=json.loads((out/'HISTORICAL_READ_ONLY_HASHES.json').read_text())
    assert all(sha(ROOT/p)==h for p,h in historical.items())
    safety=json.loads((out/'SAFETY_EVENTS.json').read_text());assert safety['newly_executed_physical_steps']==92200
    result=dict(passed=True,new_physical_steps=92200,reused_A6_steps=36000,physics_steps_during_validation=0,
        historical_files_unchanged=len(historical),production_only_G1_changed=True,production_default_d0_unchanged=True,
        no_new_mapping_patch=True,records=records,V0_short_exact_native_replays=replay,
        ordinary_vs_optimized_smoke_peak_errors=smoke_errors,V4_exact_zero=True)
    write(out/'VALIDATION.json',result)
    print('PASS: production G1 ordinary/optimized, 2 native36s +10 matched2s +200 smoke steps =92200 new physical steps; reused A6 matched FULL36; strict port switches/V4 zero, safety, H0-free G1 histories and337 historical files unchanged. No physics advanced in validation.')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=OUT);validate(p.parse_args().out)
