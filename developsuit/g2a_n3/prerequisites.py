"""Read-only historical reproduction must precede new candidate qualification."""
import datetime
import csv
import platform
import sys
from .common import *


def prepare():
    OUT.mkdir(exist_ok=False,parents=True)
    hashes={}
    for p in sorted(ROOT.rglob('*')):
        if not p.is_file() or '.git' in p.relative_to(ROOT).parts:continue
        rel=str(p.relative_to(ROOT))
        if rel.startswith(('results/g2a_n3_physical_observer_qualification_v1/','developsuit/g2a_n3/')):continue
        hashes[rel]=sha(p)
    write(OUT/'PROTECTED_FILES_HASHES.json',dict(before=hashes,count=len(hashes),scope='all existing project files including archives; new isolated G2-A code/output excluded'))
    write(OUT/'EXPERIMENT_MANIFEST.json',dict(name='G2A_N3_PHYSICAL_OBSERVER_QUALIFICATION_V1',
        created=datetime.datetime.now().astimezone().isoformat(),python=sys.version,executable=sys.executable,
        mujoco=mujoco.__version__,numpy=np.__version__,platform=platform.platform(),
        primary_model=str(XML),legacy_reproduction_model=str(G1_OLD/'scene_n3_triangle.xml'),
        no_primary=True,no_learning=True,no_admittance_tuning=True,no_36s=True,dt_s=DT,
        prior_changes=['G1 v2 elbow-up supersedes v1 for current qualification; both replayed',
            'P4-S3B production native quaternion lift and actual weld-reference calibration already implemented',
            'production uses local acceleration and grasp-relative-rotation sensor proxies, not wrist FT alone',
            'production chassis/REF1/G1 COM-radius fix and white-noise modes kept unchanged; no control executed']))
    print('Protected files frozen:',len(hashes),flush=True)


def replay():
    from developsuit.g1_n3.audit import offline_observer_audit
    arrays={};summary={}
    for tag,source in [('v1',G1_OLD),('v2',G1_CURRENT)]:
        m=mujoco.MjModel.from_xml_path(str(source/'scene_n3_triangle.xml'))
        raw=load(source/'SHORT_PHYSICS_RAW.npz');actual=offline_observer_audit(m,raw)
        old=json.loads((source/'OFFLINE_OBSERVER_PORTABILITY_AUDIT.json').read_text())
        initial=load(source/'INITIAL_STATE.npz')
        weld_config=json.loads((source/'WELD_CONFIGURATION.json').read_text())
        grasp_config=json.loads((source/'GRASP_SITE_TRANSFORMS.json').read_text())
        assert np.array_equal(initial['qpos'],raw['qpos'][0]) and np.array_equal(initial['qvel'],raw['qvel'][0])
        frozen=mujoco.MjData(m);frozen.qpos[:]=initial['qpos'];mujoco.mj_kinematics(m,frozen)
        for r,grasp in zip(weld_config,grasp_config):
            arm=r['robot']-1;eq=m.equality(names(arm)['weld']).id;site=m.site(names(arm)['grasp']).id
            assert int(m.eq_obj1id[eq])==r['site1'] and int(m.eq_obj2id[eq])==r['site2']
            assert np.allclose(frozen.site_xpos[site],grasp['point_world'],rtol=0,atol=1e-12)
        max_delta=max(np.max(abs(np.asarray(a[k])-np.asarray(b[k]))) for a,b in zip(actual['records'],old['records'])
            for k in ('raw_sensor','existing_kernel_estimate','physical_weld_reference'))
        assert max_delta<1e-12 and actual['reversed_moment_arms']==[1],'historical evidence did not reproduce'
        summary[tag]=dict(source=str(source),reproduced=True,max_record_delta=max_delta,
            initial_weld_grasp_metadata_checked=True,
            metadata_sha256={f:sha(source/f) for f in ('INITIAL_STATE.npz','SHORT_PHYSICS_RAW.npz','WELD_CONFIGURATION.json','GRASP_SITE_TRANSFORMS.json','OFFLINE_OBSERVER_PORTABILITY_AUDIT.json')},
            force_max_errors=actual['force_max_errors_n'],moment_max_errors=actual['moment_max_errors_nm'],
            flipped_moment_max_errors=actual['flipped_moment_max_errors_nm'],records=actual['records'])
        for key in ('raw_sensor','existing_kernel_estimate','physical_weld_reference'):
            arrays[tag+'_'+key]=np.array([r[key] for r in actual['records']]).reshape(7,3,6)
        arrays[tag+'_time']=np.array([r['time_s'] for r in actual['records']]).reshape(7,3)[:,0]
        print(tag,'historical max delta',max_delta,'moment errors',actual['moment_max_errors_nm'],flush=True)
    np.savez_compressed(OUT/'G1_REPLAY_COMPARISON.npz',**arrays,arm_id=np.arange(3),frame='world',reference='EEF',direction='robot_on_payload',axes=AXES)
    write(OUT/'G1_REPLAY_COMPARISON.json',summary)
    with (OUT/'G1_SIGN_PER_AXIS.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['source','time_s','robot_1based','axis','raw_sensor_component_in_sensor_axes',
            'legacy_estimate_world_at_EEF','physical_oracle_world_at_EEF','axis_error','physical_unit'])
        for source,result in summary.items():
            for row in result['records']:
                for axis,name in enumerate(AXES):
                    observed=row['existing_kernel_estimate'][axis];truth=row['physical_weld_reference'][axis]
                    writer.writerow([source,row['time_s'],row['robot'],name,row['raw_sensor'][axis],observed,truth,observed-truth,'N' if axis<3 else 'Nm'])


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('prepare','replay'));a=p.parse_args()
    (prepare if a.stage=='prepare' else replay)()
