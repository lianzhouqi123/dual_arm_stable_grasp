"""Experiment identity, immutable provenance and independent output namespace."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HISTORY = ROOT/'results/g2g5_primary_kinematic_snapshot_fix_and_a4_regression_v1'
DEFAULT_OUT = ROOT/'results/ch5_4_a4_generalization_10hz10mm_grasp23mm_axis_v2'
EXPERIMENT = 'CH5_4_A4_GENERALIZATION_10HZ10MM_GRASP23MM_AXIS_V2'
GRASP_INSET_M = 0.02
GRASP_RADIUS_M = 0.23
CASES = {'G1': ('N2_140', 'N2-140', 2), 'G2': ('N3_COM120', 'N3-Axis120', 3),
         'G3': ('N3_ASYMMETRIC', 'N3-Asymmetric', 3), 'G4': ('N4_SYMMETRIC', 'N4-Symmetric', 4)}
# Symmetry is defined about the payload cylinder axis, whose geometric center
# differs from the payload COM because of the attached auxiliary mass.
AXIS_SYMMETRIC_GRASP_ANGLES_DEG = {'G2': (0.0, 120.0, 240.0),
                                    'G4': (0.0, 90.0, 180.0, 270.0)}
DT = .001
START, STOP = 8500, 36000
WINDOWS = {'Circle': (17000, 25000), 'Disturbance': (26000, 32000)}
SEED = 20261025

def safe(x):
    if isinstance(x, dict): return {str(k): safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [safe(v) for v in x]
    if isinstance(x, np.ndarray): return safe(x.tolist())
    if isinstance(x, np.generic): return safe(x.item())
    if isinstance(x, Path): return str(x)
    if isinstance(x, float) and not np.isfinite(x): return None
    return x

def write(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(safe(obj), indent=2, ensure_ascii=False, allow_nan=False)+'\n')

def read(path): return json.loads(Path(path).read_text())
def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def frozen_source_semantically_equal(relative, current, snapshot):
    if sha(current) == sha(snapshot): return True
    if relative == 'developsuit/assets/robots/mobile_robot.xml':
        import xml.etree.ElementTree as ET
        def canonical(path):
            root = ET.parse(path).getroot()
            support = root.find(".//geom[@name='fixed_transport_support']")
            if support is not None and support.get('rgba') in ('0.35 0.35 0.35 0', '0.35 0.35 0.35 1'):
                support.set('rgba', '0.35 0.35 0.35 VISUAL_ALPHA')
            return ET.tostring(root, encoding='unicode')
        return canonical(current) == canonical(snapshot)
    if relative == 'developsuit/p4_s3b/common.py':
        import ast
        def canonical(path):
            tree = ast.parse(path.read_text())
            tree.body = [node for node in tree.body if not (
                isinstance(node, ast.ImportFrom) and node.module == 'developsuit.p4_s3.accuracy')]
            return ast.dump(tree, include_attributes=False)
        return canonical(current) == canonical(snapshot)
    return False

def unrelated_experiment_source(relative):
    return relative.startswith('demo/_ablation_paper_v3/') or relative in {
        'demo/run_ablation_b0_b3_paper_v3.py', 'demo/postprocess_ablation_b0_b3_paper_v3.py',
        'demo/plot_ablation_b0_b3_paper_v3.py'}

def raw_path(out, case): return out/'raw'/f'{case}_{CASES[case][0]}_RAW.npz'
def resolve_case(value):
    for k, v in CASES.items():
        if value in (k, v[0]): return k
    raise ValueError(value)

def protect_output(out):
    out = Path(out).resolve()
    for name in ('developsuit','demo','configs','archive'):
        p = ROOT/name
        if out == p or out.is_relative_to(p) or p.is_relative_to(out): raise ValueError('Output overlaps source')
    for p in (ROOT/'results').glob('g2g*'):
        if out == p or out.is_relative_to(p) or p.is_relative_to(out): raise ValueError('Output overlaps history')
    return out

def prepare(out):
    from .disturbance import generate
    out = protect_output(out)
    if (out/'CONFIG_FROZEN.json').exists():
        assert read(out/'CONFIG_FROZEN.json')['experiment'] == EXPERIMENT
        old=read(out/'SOURCE_HASHES.json')
        for name,digest in {**old['protected_before'],**old['historical_inputs']}.items():
            if name.startswith('developsuit/ch5_4_generalization/') or name=='demo/demo_ch5_4_generalization.py': continue
            if sha(ROOT/name)!=digest: raise RuntimeError('Frozen source/input changed: '+name)
        return
    if out.exists() and any(out.iterdir()): raise FileExistsError(out)
    for name in ('raw','disturbances','tables','figures','logs','validation','inputs','source_snapshot'):
        (out/name).mkdir(parents=True, exist_ok=True)
    cfg = read(HISTORY/'FROZEN_CONFIG.json')
    frozen = dict(experiment=EXPERIMENT, control_scheme='G2G5_PRIMARY_KINEMATIC_SNAPSHOT_FIX + A4_LINEAR_POWER_DUAL_G1_LOCAL_EEF_PD_1KHZ',
        frozen_controller=cfg, cases=CASES, start_tick=START, stop_tick=STOP, dt_s=DT, windows=WINDOWS,
        phase_assignment='left-closed right-open integer task tick; state before step, applied torque over [t,t+dt)',
        disturbance=dict(name='Filtered Stochastic Base Disturbances', seed=SEED, cutoff_Hz=10., filter_order=2,
            filter='causal scipy.signal.butter SOS; fs=1000Hz', target_translation_std_m=[.01]*3,
            rotation_std_rad=[.004,.004,.005], ramp_s=.5, clip_sigma=3., warmup_samples=2000,
            calibration='translation only: multiply stationary warm-started 6000-sample filtered phase by .01/population_std before clip/envelope',
            provenance='current 5.3 comparison/demo generator; existing comparison archive is labelled development; no complete formal 5.3 freeze asserted',
            differences_from_existing_generator=['extend SeedSequence.spawn(2) to spawn(n), preserves first two raw streams',
                'offline realized translation std calibration before clipping; rotational impulse-energy calibration unchanged'],
            seed_tree='SeedSequence(20261025).spawn(n); robot.spawn(2): warmup,phase; matrix [sample,XYZRxRyRz] independent IID entries',
            interface='original mount spring equilibrium: qfrc_applied[mount_dofs] = stiffness * reference',
            old_disturbances='all original mount references zeroed at all times; new input only [26,32); no sine or burst'),
        torque_aggregation='sqrt(mean across samples and all 6*n actual arm actuator channels)); rate uses previous actual sample',
        physical_internal='world axes; moments about individual EEF; G block [[I,0],[skew(EEF-COM),I]]; original Euclidean full-row-rank projector',
        grasp_geometry=dict(payload_cylinder_radius_m=.25, grasp_radius_m=GRASP_RADIUS_M,
                            inward_offset_m=GRASP_INSET_M, reference='payload cylinder axis in body XY',
                            axis_symmetric_cases=AXIS_SYMMETRIC_GRASP_ANGLES_DEG,
                            symmetry_center='transport_object_geom local center; not payload COM',
                            initial_state='model, weld, calibration, and measurement packet rebuilt with zero preparation steps'),
        tracking_reference_thresholds=dict(position_m=.003, orientation_deg=2), no_controller_tuning=True)
    write(out/'CONFIG_FROZEN.json', frozen)
    shutil.copy2(HISTORY/'FROZEN_CONFIG.json', out/'inputs/FROZEN_CONFIG.json')
    protected = {}
    # Preserve every existing source/config file, and hashes of historical official data.
    sources = [p for base in ('developsuit','demo','configs') for p in (ROOT/base).rglob('*')
               if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc']
    for p in sources:
        rel = p.relative_to(ROOT); protected[str(rel)] = sha(p)
        if p.suffix in ('.py','.json','.xml'):
            dest=out/'source_snapshot'/rel; dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,dest)
    inputs = {}
    from .grasp_scene import build_case
    for case,(label,_,n) in CASES.items():
        dst=out/'inputs'/label; dst.mkdir()
        source=HISTORY/label
        geometry=build_case(source,dst,n=n,
                            axis_angles_deg=AXIS_SYMMETRIC_GRASP_ANGLES_DEG.get(case))
        schedule=source/'TASK_SCHEDULE.npz'; shutil.copy2(schedule,dst/'TASK_SCHEDULE.npz')
        provenance=dict(initial='rebuilt from frozen archive with no physics preparation steps',
                        model='frozen model with payload grasp sites inset to 0.23 m from the payload cylinder axis',
                        schedule=str(schedule), parent_result=str(source),
                        grasp_geometry=geometry, grasp_radius_m=GRASP_RADIUS_M,
                        source_model_sha256=sha(source/'model.xml'),
                        source_archive_sha256=sha(source/'ARCHIVED_INITIAL.pkl.gz'),
                        model_sha256=sha(dst/'model.xml'), archive_sha256=sha(dst/'ARCHIVED_INITIAL.pkl.gz'),
                        schedule_sha256=sha(schedule), physical_preparation_steps=0)
        write(dst/'INPUT_PROVENANCE.json',provenance)
        for name in ('ARCHIVED_INITIAL.pkl.gz','model.xml','TASK_SCHEDULE.npz','INPUT_PROVENANCE.json'):
            inputs[f'{label}/{name}']=sha(dst/name)
        z=generate(n); np.savez_compressed(out/'disturbances'/f'{case}_DISTURBANCE.npz',**z)
    import xml.etree.ElementTree as ET
    assets={}
    for label,_,_ in CASES.values():
        xml=ET.parse(out/'inputs'/label/'model.xml').getroot(); meshdir=Path(xml.find('compiler').attrib['meshdir'])
        for mesh in xml.findall('./asset/mesh'):
            p=meshdir/mesh.attrib['file']; assets[str(p.relative_to(ROOT))]=sha(p)
        for texture in xml.findall('./asset/texture'):
            file=texture.get('file')
            if file:
                p=meshdir/file; assets[str(p.relative_to(ROOT))]=sha(p)
    write(out/'SOURCE_HASHES.json', dict(protected_before=protected, generated_inputs=inputs,
        historical_inputs={str((HISTORY/label/name).relative_to(ROOT)):sha(HISTORY/label/name)
                           for label,_,_ in CASES.values() for name in ('ARCHIVED_INITIAL.pkl.gz','model.xml','TASK_SCHEDULE.npz')},
        referenced_model_assets=assets,
        frozen_control_sha256=sha(out/'inputs/FROZEN_CONFIG.json'),
        model_sha256={c:sha(out/'inputs'/v[0]/'model.xml') for c,v in CASES.items()}))
    write(out/'RANDOM_SEEDS.json',dict(experiment_seed=SEED, initialization_seed=cfg['seed'],
        streams={c:dict(robot_phase_spawn_keys=generate(v[2])['phase_stream_spawn_keys'],
            sha256=sha(out/'disturbances'/f'{c}_DISTURBANCE.npz')) for c,v in CASES.items()}))
    versions={}
    for name in ('numpy','scipy','mujoco','pin','matplotlib','Pillow','pytest'):
        try: versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: pass
    write(out/'ENVIRONMENT.json',dict(python=sys.version, executable=sys.executable, environment=Path(sys.prefix).name, shell_conda_default_env=os.environ.get('CONDA_DEFAULT_ENV'),
        platform=platform.platform(), versions=versions, timezone='Asia/Shanghai',
        created_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        thread_env={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')},
        workspace_initial_status=subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True)))
    (out/'PIP_FREEZE.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
