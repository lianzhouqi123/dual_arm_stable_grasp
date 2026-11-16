"""Independent formula checks plus all six tools on the real immutable archive."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from analysis.composite_metrics import (DEFAULT_DATA, ROOT, instant_internal, weighted_rms,
    torque_rates, pose_errors, project_internal, analyze_run, Inputs, METRICS, sha)
from analysis.composite_figures import extrema_indices


def test_per_arm_normalization_does_not_cancel_internal_vectors():
    for n in (2,3,4):
        w=np.tile([3.,4.,0.,0.,0.,2.],(7,n,1))
        w[:,1]*=-1
        force,moment=instant_internal(w)
        np.testing.assert_allclose(force,5.)
        np.testing.assert_allclose(moment,2.)
        assert weighted_rms(force,np.full(7,.001))==5.


def test_weighted_rms_actual_intervals_and_no_rate_across_gaps():
    assert np.isclose(weighted_rms([3.,4.],[.001,.002]),np.sqrt(41/3))
    rate,valid=torque_rates(np.tile([0.,.001,.003,.004],(12,1)).T,
                           np.array([0.,.001,.003,.004]),np.array([0,1,3,4]))
    assert np.isnan(rate[0]).all() and np.isnan(rate[2]).all()
    np.testing.assert_array_equal(valid,[True,False,True])
    np.testing.assert_allclose(rate[[1,3]],1.)


def test_COM_reference_and_SO3_sign_invariance():
    actual=np.array([[0.,0.,0.,np.sqrt(.5),0.,0.,np.sqrt(.5)]])
    desired=np.array([[0.,0.,0.,1.,0.,0.,0.]])
    position,angle,_,audit=pose_errors(actual,desired,np.array([[0.,.02,0.]]))
    np.testing.assert_allclose(position,np.sqrt(2)*20)
    np.testing.assert_allclose(angle,90)
    actual[:,3:]*=-1
    _,same,_,_=pose_errors(actual,desired,np.array([[0.,.02,0.]]))
    np.testing.assert_allclose(same,angle)
    assert audit['COM_reconstruction_max_m']<1e-14


def test_projection_and_common_dual_map_for_different_arm_counts():
    for n in (2,3,4):
        rng=np.random.default_rng(n)
        points=rng.normal(size=(11,n,3));com=rng.normal(size=(11,3));contact=rng.normal(size=(11,n,6))
        fi,audit=project_internal(points,com,contact,chunk=3)
        assert fi.shape==(11,n,6) and audit['status']=='PASS'
        assert audit['common_H_Ht_error']<1e-14 and audit['common_dual_geometry_error']<1e-14


def test_extrema_downsampling_preserves_each_signal_peak():
    data=np.random.default_rng(1).normal(size=(8000,3))
    data[3876,0]=300.;data[279,1]=-400.;data[7329,2]=500.
    index=extrema_indices(data,600)
    assert len(index)<=600 and np.all(np.diff(index)>0)
    np.testing.assert_array_equal(np.max(data[index],axis=0),np.max(data,axis=0))
    np.testing.assert_array_equal(np.min(data[index],axis=0),np.min(data,axis=0))


def test_missing_archive_is_not_zero_or_success(tmp_path):
    r=analyze_run('ablation','B0',tmp_path,Inputs())
    assert r.row['status']=='NOT_AVAILABLE'
    assert all(r.row[k] is None for k in METRICS)


@pytest.mark.parametrize('relative', ['demo/_experiment_scenarios.py',
                                     'demo/_shared/experiment_scenarios.py'])
def test_source_review_accepts_original_and_reorganized_scenario_paths(tmp_path, relative):
    from analysis.composite_audit import source_review
    current = ROOT/'demo/_shared/experiment_scenarios.py'
    frozen = tmp_path/'source_snapshot'/relative
    frozen.parent.mkdir(parents=True)
    frozen.write_bytes(current.read_bytes())
    (tmp_path/'SOURCE_SNAPSHOT_SHA256.json').write_text(json.dumps({relative: sha(frozen)}))
    scenario = next(row for row in source_review(tmp_path, Inputs()) if row['component']=='Scenario')
    assert scenario['status']=='PASS'
    assert scenario['source']==relative
    assert scenario['original_frozen_manifest_matches']
    assert scenario['current_workspace_matches_frozen']


@pytest.mark.skipif(not (DEFAULT_DATA/'RUN_SUMMARY.json').exists(),reason='Real composite archive not present')
def test_all_six_scripts_and_independent_real_metrics(tmp_path):
    out=tmp_path/'paper'
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    scripts={(kind,mode): ROOT/f'demo/{kind}/{mode}_composite.py'
             for kind in ('ablation','comparison','generalization') for mode in ('plot','report')}
    assert len(scripts)==6 and all(path.is_file() for path in scripts.values())
    controls=[ROOT/'developsuit/controllers/a4_local_admittance.py',ROOT/'developsuit/controllers/rbf_v3.py',ROOT/'developsuit/p4_s3b/observer.py']
    before={p:sha(p) for p in controls}
    for mode in ('plot','report'):
        for kind in ('ablation','comparison','generalization'):
            result=subprocess.run([sys.executable,'-B',str(scripts[kind,mode]),'--data',str(DEFAULT_DATA/kind),
                '--output',str(out),'--strict'],cwd=ROOT,env=env,capture_output=True,text=True,timeout=150)
            assert result.returncode==0,result.stdout+result.stderr+'\n'+((out/'diagnostics/grasp_render.log').read_text() if (out/'diagnostics/grasp_render.log').exists() else '')
    assert before=={p:sha(p) for p in controls}
    manifest=json.loads((out/'manifest.json').read_text())
    assert len(manifest['tasks'])==6 and all(t['status']=='PASS' and t['physical_steps']==0 for t in manifest['tasks'].values())
    for name,digest in manifest['artifact_hashes'].items():assert sha(out/name)==digest
    for kind,table,count in [('ablation','table_II_ablation',4),('comparison','table_III_external_comparison',3),('generalization','table_IV_generalization',4)]:
        with (out/'tables'/f'{table}.csv').open() as stream:assert len(list(csv.DictReader(stream)))==count
    ablation=json.loads((out/'tables/table_II_ablation.json').read_text())[0]
    comparison=json.loads((out/'tables/table_III_external_comparison.json').read_text())[0]
    for key in METRICS:assert ablation[key]==comparison[key]
    validation=json.loads((out/'report/validation_summary.json').read_text())
    assert validation['status']=='PASS' and validation['physical_steps']==0
    # Independent RAW calculation: alternate full-row-rank projection formula,
    # fixed model COM offset, original applied torque, actual time differences.
    for kind,variant in [('comparison','Proposed'),('generalization','G4')]:
        if kind=='comparison':
            raw_path=DEFAULT_DATA/kind/'raw/Proposed_raw.npz'
            with np.load(raw_path) as z:
                ticks=z['global_index'].astype(int);mask=(ticks>=17000)&(ticks<25000)
                actual=z['payload_pose_actual'];desired=z['payload_pose_desired'];com=z['eval_payload_COM_world']
                points=z['eval_eef_points_world'];contact=z['eval_contact_world_sample'].copy();sample=z['eval_measurement_eef_points_world']
                tau=z['applied_joint_torque'];t=z['time'];dt=z['post_native_time']-t
            table='table_III_external_comparison';n=2
        else:
            raw_path=DEFAULT_DATA/kind/'raw/G4_N4_SYMMETRIC_RAW.npz'
            with np.load(raw_path) as z:
                ticks=z['task_tick'].astype(int);mask=(ticks>=17000)&(ticks<25000)
                actual=np.c_[z['payload_pos'],z['payload_quat']];desired=np.c_[z['payload_pos_des'],z['payload_quat_des']]
                com=z['payload_COM_world'];points=z['eef_pose_world'][...,:3]
                prior=np.maximum(np.arange(len(ticks))-1,0)
                contact=z['physical_contact_wrench'][prior].copy();sample=z['eef_from_packet'][prior]
                tau=z['applied_torque'].reshape(len(ticks),-1);t=z['native_time'];dt=z['native_time_after']-t
            table='table_IV_generalization';n=4
        contact[...,3:]+=np.cross(sample-points,contact[...,:3])
        selected=np.flatnonzero(mask);G=np.tile(np.eye(6),(len(selected),1,n))
        for arm in range(n):
            r=points[mask,arm]-com[mask]
            for k,(i,j,axis,sign) in enumerate([(0,1,2,-1),(0,2,1,1),(1,0,2,1),(1,2,0,-1),(2,0,1,-1),(2,1,0,1)]):
                G[:,3+i,6*arm+j]=sign*r[:,axis]
        flat=contact[mask].reshape(-1,6*n)
        internal=(flat-(G.swapaxes(1,2)@np.linalg.solve(G@G.swapaxes(1,2),(G@flat[...,None])))[...,0]).reshape(-1,n,6)
        ep=np.linalg.norm(desired[:,:3]+Rotation.from_quat(desired[:,[4,5,6,3]]).apply(np.tile([.02,0,.008],(len(ticks),1)))-com,axis=1)*1000
        rate=(tau[selected]-tau[selected-1])/(t[selected]-t[selected-1])[:,None]
        expected=dict(position_rms_mm=np.sqrt(np.average(ep[mask]**2,weights=dt[mask])),
            internal_force_rms_N=np.sqrt(np.average(np.mean(np.sum(internal[...,:3]**2,axis=2),axis=1),weights=dt[mask])),
            internal_moment_rms_Nm=np.sqrt(np.average(np.mean(np.sum(internal[...,3:]**2,axis=2),axis=1),weights=dt[mask])),
            torque_rate_rms_Nm_s=np.sqrt(np.average(np.mean(rate**2,axis=1),weights=dt[mask])))
        rows=json.loads((out/'tables'/f'{table}.json').read_text());row=next(r for r in rows if r['variant']==variant)
        for key,value in expected.items():np.testing.assert_allclose(row[key],value,rtol=1e-9,atol=1e-9)
