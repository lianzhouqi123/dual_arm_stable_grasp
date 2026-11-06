"""Verify delivered evidence and gate honesty, not qualify a closed-loop run."""
import ast
import hashlib
import json
from pathlib import Path
import numpy as np
from developsuit.p4_s3.qualify import ROOT,OUT,_write


def load(name):return json.loads((OUT/name).read_text())


def main():
    a=load('STAGE_A_ACCURACY.json');b=load('CONTROL_CHAIN_FIREWALL.json')
    o=load('OBSERVER_INFORMATION_ISOLATION.json');c=load('PHYSICAL_CONTRACT_CHECKS.json')
    status=load('QUALIFICATION_STATUS.json');timeline=load('MEASUREMENT_TIMELINE.json')
    assert b['strict_full_control_chain_passed'] and o['strict_comm100_observer_passed']
    for arm in b['records'].values():
        for row in arm.values():
            assert row['physical_steps']==0 and row['observer_packet_change']==0 and row['final_own_torque_change']==0
            assert all(v==0 for v in row['control_state_changes'].values())
    for row in b['historical_A0_reproduction'].values():
        assert row['physical_steps']==0 and row['observer_change']>.3 and row['own_next_torque_change']>.01
    assert c['passed'] and c['physical_basis_measured_max']<.05
    assert abs(b['fixture_time_s']-8.501)<1e-8 and b['frozen_tick']==1
    assert timeline['acquisition_after_completed_step'] and timeline['integrator']==0
    for p in timeline['packets']:
        assert abs(p['available_time_s']-p['sample_time_s']-.001)<1e-8
        assert abs(p['age_at_control_s']-.001)<1e-8
    assert status['classification']=='P4S3-MEASUREMENT-FAIL'
    assert not a['passed']['A1'] and not a['passed']['A2']
    assert status['short_closed_loop']==status['matched_36s']=='NOT_RUN'
    circle=a['groups']['circle']
    for arm in (0,1):
        assert circle['A2']['identifiable'][arm][3]
        assert circle['A2']['nRMSE'][arm][3]>.03
        assert circle['OFFLINE_ORACLE_TORQUE_MAP']['nRMSE'][arm][3]<.03
    z=np.load(OUT/'STAGE_A_FROZEN_RAW.npz')
    samples=0
    for name,(start,end) in a['windows'].items():
        time=z[name+'_time'];assert len(time)==end-start
        assert np.max(abs(time-np.arange(start,end)*.001))<1e-10
        for group in ('A0','A1','A2','truth'):
            values=z[name+'_'+group]
            assert values.shape==(end-start,2,6) and np.isfinite(values).all()
        # Verify the actual denominator from raw arrays; no silent floors.
        truth=z[name+'_truth']
        for group in ('A0','A1','A2'):
            error=z[name+'_'+group]-truth
            denominator=np.sqrt(np.mean(truth**2,axis=0))
            normalized=np.sqrt(np.mean(error**2,axis=0))/denominator
            assert np.allclose(normalized,a['groups'][name][group]['nRMSE'],rtol=1e-12,atol=1e-14)
        samples+=len(time)
    assert samples==1250
    source=Path(a['source']);assert hashlib.sha256(source.read_bytes()).hexdigest()==a['source_sha256']
    assert load('FROZEN_CONFIGURATION_AUDIT.json')['all_match']
    for name,item in load('FROZEN_CONFIGURATION_AUDIT.json')['protected'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==item['current_sha256']
    from developsuit.runtime import local_fullband_plant as f
    formal=f.NominalWrenchEstimator(f.XML_DEFAULT)
    assert not hasattr(formal,'model') and not hasattr(formal,'data')
    assert all(local.arm==arm and len(local.body_ids)==len(local.mass)==len(local.principal_inertia)
        for arm,local in enumerate(formal.local_models))
    schema=load('PACKET_SCHEMA.json')
    assert 'object_site_rotation_world' not in schema['fields']
    assert all(arm['body_channels'] for arm in schema['arm_channels'])
    ids=[{b['body_id'] for b in arm['body_channels']} for arm in schema['arm_channels']]
    assert ids[0].isdisjoint(ids[1])
    # Dynamic ownership checks are paired with a source-level ban on solver
    # access inside the formal Observer and local rigid reconstruction.
    tree=ast.parse((ROOT/'developsuit/runtime/local_fullband_plant.py').read_text())
    observer=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='NominalWrenchEstimator')
    forbidden={'mj_forward','mj_step','mj_copyData','efc_force','efc_J','qfrc_constraint','cfrc_ext','cfrc_int','ctrl','plant_data'}
    used={n.attr for n in ast.walk(observer) if isinstance(n,ast.Attribute)}|{n.id for n in ast.walk(observer) if isinstance(n,ast.Name)}
    assert not used.intersection(forbidden),used.intersection(forbidden)
    kinematics=ast.parse((ROOT/'developsuit/runtime/local_observer_kinematics.py').read_text())
    used={n.attr for n in ast.walk(kinematics) if isinstance(n,ast.Attribute)}
    assert not used.intersection({'mj_forward','mj_step','efc_force','cfrc_ext','cfrc_int'})
    _write(OUT/'DELIVERY_VERIFICATION.json',dict(passed=True,
        scope='evidence consistency, physical contracts and tested information isolation; NOT 36s closed-loop qualification',
        classification=status['classification'],frozen_samples=samples,source_hash_verified=True,
        normalization_recomputed_from_raw=True,frozen_configuration_unchanged=True,
        formal_observer_forbidden_access=[],stage_C='NOT_RUN',stage_D='NOT_RUN'))
    command_path=OUT/'COMMANDS_AND_RESULTS.json'
    if command_path.exists():
        commands=load('COMMANDS_AND_RESULTS.json')
        commands['final_delivery_verification']=dict(command='conda run --no-capture-output -n mujoco_warp_rl python -m developsuit.p4_s3.verify',exit_code=0,result='PASS: evidence consistency, not closed-loop qualification',log='VERIFY.log')
        _write(command_path,commands)
    files={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.rglob('*')
        if p.is_file() and p.name not in ('ARTIFACT_SHA256.json','VERIFY.log') and '__pycache__' not in p.parts}
    _write(OUT/'ARTIFACT_SHA256.json',files)
    print(json.dumps(load('DELIVERY_VERIFICATION.json'),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
