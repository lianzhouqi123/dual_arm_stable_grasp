"""Focused numerical, frozen-interface and delivered-data tests."""
import csv
import os
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.signal import sosfilt
from scipy.spatial.transform import Rotation
from PIL import Image
from .configuration import *
from .disturbance import generate
from .evaluate import orientation_error,reconstruct_grasp,recompute_internal,metrics,load,COLUMNS,printable

OUT=Path(os.environ.get('CH5_4_TEST_OUT',str(DEFAULT_OUT)))
if (OUT/'CONFIG_FROZEN.json').exists():
    _scenario=read(OUT/'CONFIG_FROZEN.json')['scenario']
    WINDOWS=scenario_windows(_scenario)
    EXPECTED_COUNT=scenario_plan(_scenario)['stop_tick']-START
    from . import evaluate as _evaluate_module
    _evaluate_module.WINDOWS=WINDOWS
else:
    EXPECTED_COUNT=STOP-START

def test_seed_replay_and_shared_prefix():
    a=generate(2);b=generate(4);c=generate(4)
    for key in b: np.testing.assert_array_equal(b[key],c[key])
    np.testing.assert_array_equal(a['injected'],b['injected'][:,:2])
    assert not np.array_equal(b['injected'][:,0],b['injected'][:,1])
    assert not np.array_equal(b['raw_white'][:,:,0],b['raw_white'][:,:,1])

def test_original_generator_raw_and_rotation_compatibility():
    from developsuit.utils.base_disturbance import filtered_white_noise
    a=filtered_white_noise(seed=SEED,dt=DT,count=6000,std_m_rad=[.01,.01,.01,.004,.004,.005],cutoff_hz=10.)
    b=generate(2)
    np.testing.assert_array_equal(a['raw_white'],b['raw_white'])
    np.testing.assert_array_equal(a['injected'][:,:,3:],b['injected'][:,:,3:])

def test_filter_reconstruction_translation_calibration():
    z=generate(4)
    for i in range(4):
        filt,_=sosfilt(z['filter_sos'],z['raw_input'][:,i],axis=0,zi=z['initial_filter_state'][i])
        np.testing.assert_array_equal(filt,z['filtered_before_calibration'][:,i])
        np.testing.assert_array_equal(filt*z['calibration'][i],z['filtered'][:,i])
    np.testing.assert_allclose(z['filtered'][:,:,:3].std(axis=0),.01,rtol=0,atol=1e-14)
    assert np.max(abs(z['injected'][:,:,:3]))<=.03
    assert np.all(z['injected'][[0,-1]]==0)

def test_SO3_quaternion_sign_and_large_rotation():
    q=Rotation.from_euler('zyx',[[130,60,-70],[0,0,0]],degrees=True).as_quat()[:,[3,0,1,2]]
    ident=np.tile([1.,0,0,0],(2,1))
    expected=Rotation.from_quat(q[:,[1,2,3,0]]).magnitude()
    np.testing.assert_allclose(orientation_error(q,ident),expected,atol=1e-14)
    np.testing.assert_allclose(orientation_error(q,-q),0.,atol=1e-14)

def test_projection_reference_point_transport_and_dimension():
    from developsuit.g2b_n3.primary import blocks,decompose_contacts
    for n in (2,3,4):
        points=np.random.default_rng(n).normal(size=(n,3));com=np.array([.2,-.3,.5])
        G=reconstruct_grasp(points[None],com[None])[0]
        np.testing.assert_array_equal(G,np.hstack(blocks(com,points)))
        contacts=np.random.default_rng(n+1).normal(size=(n,6)); parts=decompose_contacts(contacts,G)
        assert parts['Internal'].size==6*n
        np.testing.assert_allclose(G@parts['Internal'].ravel(),0,atol=1e-12)
        np.testing.assert_allclose(parts['projector']@parts['projector'],parts['projector'],atol=1e-12)
        force=contacts[:,:3].sum(axis=0)
        moment=(contacts[:,3:]+np.cross(points-com,contacts[:,:3])).sum(axis=0)
        np.testing.assert_allclose(G@contacts.ravel(),np.r_[force,moment],atol=1e-12)

def test_force_moment_normalization_and_actual_torque_rate():
    # Synthetic 8 s/6 s windows with known per-arm norm, common request deliberately unrelated.
    for n in (2,3,4):
        tick=np.arange(16999,32000);N=len(tick);q=np.tile([1.,0,0,0],(N,1))
        tau=np.broadcast_to((np.arange(N)*DT)[:,None,None],(N,n,6)).copy()
        raw=dict(task_tick=tick,payload_pos=np.zeros((N,3)),payload_pos_des=np.zeros((N,3)),payload_quat=q,payload_quat_des=q,
            applied_torque=tau,requested_torque=tau*10,desired_internal_wrench=np.zeros((N,n,6)),
            finite=np.ones(N,dtype=bool),weld_active=np.ones((N,n),dtype=bool),weld_constraint_rows=np.full((N,n),6),
            weld_constraint_residual=np.zeros((N,n,6)),solver_warning_count=np.zeros(N),requested_hard_limit=np.zeros(N,dtype=bool),
            applied_saturation=np.zeros((N,n,6),dtype=bool),reference_monitor_exceeded=np.zeros((N,4),dtype=bool),
            disturbance_applied_reference=np.zeros((N,n,6)),base_mount_qpos=np.zeros((N,n,6)))
        fi=np.broadcast_to([3.,4.,0.,0.,0.,2.],(N,n,6)).copy(); result=metrics(raw,'G1' if n==2 else 'G2' if n==3 else 'G4',fi)
        for row in result['main']:
            assert row['internal_force_rms_N']==5 and row['internal_moment_rms_Nm']==2
            np.testing.assert_allclose(row['torque_rate_rms_Nm_s'],1.,atol=1e-12)
        assert [r['samples'] for r in result['main']]==[hi-lo for lo,hi in WINDOWS.values()]

def test_all_four_frozen_models_initialize_without_step():
    import mujoco
    from .run import load_runtime
    with patch.object(mujoco,'mj_step',side_effect=AssertionError('initialization must not step')):
        for case in CASES:
            rt,archive,angles=load_runtime(OUT,case)
            assert np.array_equal(rt.data.qpos,archive['data'].qpos)
            assert rt.controller.v3.reach_cutoff_hz==3. and rt.cfg['A4']['gF']==1.
            assert not hasattr(rt,'ref')
            for node in rt.hf_nodes:
                for key in ('M','D','K'):np.testing.assert_array_equal(getattr(node,key),rt.cfg['A4'][key])
            np.testing.assert_array_equal(rt.KP,rt.cfg['A4']['local_KP'])
            np.testing.assert_array_equal(rt.KD,rt.cfg['A4']['local_KD'])
            if case=='G2': np.testing.assert_allclose(angles,[0,120,240],atol=1e-8)

def test_all_four_models_use_visual_omni_chassis_and_keep_physics_proxies():
    import mujoco
    if not all((HISTORY/label/'model.xml').exists() for label,_,_ in CASES.values()):
        return
    for case,(label,_,n) in CASES.items():
        model=mujoco.MjModel.from_xml_path(str(OUT/'inputs'/label/'model.xml'))
        baseline=mujoco.MjModel.from_xml_path(str(HISTORY/label/'model.xml'))
        assert model.nq==baseline.nq and model.nv==baseline.nv and model.nu==baseline.nu
        np.testing.assert_array_equal(model.body_mass,baseline.body_mass)
        np.testing.assert_array_equal(model.body_inertia,baseline.body_inertia)
        assert model.ngeom==baseline.ngeom+n
        assert np.count_nonzero(model.geom_contype)==np.count_nonzero(baseline.geom_contype)
        assert np.count_nonzero(model.geom_conaffinity)==np.count_nonzero(baseline.geom_conaffinity)
        for geom_id in range(baseline.ngeom):
            name=baseline.geom(geom_id).name
            if not name: continue
            current=model.geom(name)
            np.testing.assert_array_equal(current.contype,baseline.geom(geom_id).contype)
            np.testing.assert_array_equal(current.conaffinity,baseline.geom(geom_id).conaffinity)
        for index in range(n):
            suffix='' if index==0 else f'_{index+1}'
            proxy=model.geom(f'arm_root_cube{suffix}')
            visual=model.geom(f'omni_chassis_visual{suffix}')
            assert proxy.rgba[3]==0 and proxy.contype==1 and proxy.conaffinity==1
            assert visual.type==mujoco.mjtGeom.mjGEOM_MESH
            assert visual.contype==0 and visual.conaffinity==0

def test_grasp_sites_are_inset_from_the_payload_cylinder_axis():
    import mujoco
    for case,(label,_,n) in CASES.items():
        model=mujoco.MjModel.from_xml_path(str(OUT/'inputs'/label/'model.xml'))
        payload_geom=model.geom('transport_object_geom').id
        axis=model.geom_pos[payload_geom,:2]
        radius=model.geom_size[payload_geom,0]
        site_ids=[model.site(f'grasp_on_object_{i+1}').id for i in range(n)]
        grasp_radii=np.linalg.norm(model.site_pos[site_ids,:2]-axis,axis=1)
        np.testing.assert_allclose(grasp_radii,GRASP_RADIUS_M,rtol=0,atol=1e-12)
        np.testing.assert_allclose(model.site_pos[site_ids[0],:2],axis+[GRASP_RADIUS_M,0.],rtol=0,atol=1e-12)
        assert np.all(grasp_radii < radius)
        if case in AXIS_SYMMETRIC_GRASP_ANGLES_DEG:
            expected=np.asarray(AXIS_SYMMETRIC_GRASP_ANGLES_DEG[case])%360
            actual=np.rad2deg(np.arctan2(model.site_pos[site_ids,1]-axis[1],model.site_pos[site_ids,0]-axis[0]))%360
            np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-10)

def test_axis_symmetric_grasp_frames_match_payload_and_robot_eeFs():
    import gzip
    import pickle
    for case,angles in AXIS_SYMMETRIC_GRASP_ANGLES_DEG.items():
        label=CASES[case][0];n=CASES[case][2]
        with gzip.open(OUT/'inputs'/label/'ARCHIVED_INITIAL.pkl.gz','rb') as stream:
            archive=pickle.load(stream)
        model=archive['data'].model;data=archive['data']
        geom=model.geom('transport_object_geom')
        payload=model.body('transport_object').id
        np.testing.assert_allclose(model.body_ipos[payload],[0.02,0.0,0.008],rtol=0,atol=1e-12)
        points=np.array([model.site(f'grasp_on_object_{i+1}').pos[:2] for i in range(n)])
        center=geom.pos[:2]
        actual=np.rad2deg(np.arctan2(points[:,1]-center[1],points[:,0]-center[0]))%360
        np.testing.assert_allclose(actual,angles,rtol=0,atol=1e-10)
        np.testing.assert_allclose(np.linalg.norm(points-center,axis=1),GRASP_RADIUS_M,rtol=0,atol=1e-12)
        for i in range(n):
            suffix='' if i==0 else f'_{i+1}'
            eef=model.site(f'end_effector_left{suffix}').id
            grasp=model.site(f'grasp_on_object_{i+1}').id
            np.testing.assert_allclose(data.site_xpos[eef],data.site_xpos[grasp],rtol=0,atol=1e-8)
            np.testing.assert_allclose(data.site_xmat[eef],data.site_xmat[grasp],rtol=0,atol=1e-8)

def test_delivered_raw_windows_and_independent_internal():
    for case,(_,_,n) in CASES.items():
        raw=load(raw_path(OUT,case));fi,diag=recompute_internal(raw)
        assert len(raw['time'])==EXPECTED_COUNT
        for lo,hi in WINDOWS.values(): assert np.sum((raw['task_tick']>=lo)&(raw['task_tick']<hi))==hi-lo
        assert fi.shape==(EXPECTED_COUNT,n,6) and diag['minimum_rank']==6
        assert diag['nullspace_residual']<1e-8 and diag['saved_internal_error']<1e-9
        np.testing.assert_allclose(np.diff(raw['applied_torque'],axis=0)/DT,raw['applied_torque_rate'][1:],atol=1e-9)

def test_three_paper_formats_and_raw_match():
    with (OUT/'tables/TABLE_5_4_GENERALIZATION.csv').open(newline='') as f: lines=list(csv.reader(f))
    expected=[]
    for case in CASES: expected.extend(printable(r) for r in metrics(load(raw_path(OUT,case)),case)['main'])
    assert lines[0]==COLUMNS and lines[1:]==expected and len(expected)==len(CASES)*len(WINDOWS)
    md=[s.strip('|').split('|') for s in (OUT/'tables/TABLE_5_4_GENERALIZATION.md').read_text().splitlines() if s.startswith('|')][2:]
    tex=[s.removesuffix(' \\\\').split(' & ') for s in (OUT/'tables/TABLE_5_4_GENERALIZATION.tex').read_text().splitlines() if s.startswith(tuple(v[1]+' &' for v in CASES.values()))]
    assert md==tex==expected

def test_four_actual_scene_images_and_correspondence():
    manifest=read(OUT/'figures/RENDER_MANIFEST.json');assert manifest['all_four_rendered']
    for case,(_,_,n) in CASES.items():
        row=manifest['cases'][case];assert row['n']==n and row['task_tick']==20000 and row['physical_steps']==0
        assert row['raw_sha256']==sha(raw_path(OUT,case))
        bbox=row['foreground_bbox_px'];assert bbox[0]>15 and bbox[1]>15 and bbox[2]<1585 and bbox[3]<1185
        with Image.open(OUT/row['file']) as im: assert im.size==(1600,1200) and np.asarray(im).std()>10
    with Image.open(OUT/'figures/FIG_5_4_FOUR_GRASP_CONFIGURATIONS.png') as im: assert im.width>=3000

def test_historical_archives_and_sources_preserved():
    hashes=read(OUT/'SOURCE_HASHES.json')
    for rel,digest in {**hashes['protected_before'],**hashes['historical_inputs']}.items():
        if rel.startswith('developsuit/ch5_4_generalization/') or rel=='demo/demo_ch5_4_generalization.py': continue
        if unrelated_experiment_source(rel): continue
        assert sha(ROOT/rel)==digest or frozen_source_semantically_equal(rel,ROOT/rel,OUT/'source_snapshot'/rel),rel
