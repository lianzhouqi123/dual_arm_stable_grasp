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
from demo._shared.experiment_scenarios import LEGACY,scenario_plan,mount_schedule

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
GRASP_ANGLES_DEG = {'G1': (0.0, 140.0), 'G3': (0.0, 90.0, 220.0),
                    **AXIS_SYMMETRIC_GRASP_ANGLES_DEG}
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

def scenario_windows(scenario):
    """Normalize legacy and 25 s phase names for offline evaluation."""
    plan = scenario_plan(scenario)
    if scenario == LEGACY:
        return {'Circle': tuple(plan['phase_windows']['Circle']),
                'Disturbance': tuple(plan['phase_windows']['Disturbance'])}
    return {'Circle': tuple(plan['phase_windows']['CircleWithNoise'])}

def standalone_controller_config():
    """Current A4/Primary freeze, independent of archived result files."""
    from demo import demo_local_fullband_admittance_full_demo as d
    from developsuit.runtime import local_fullband_plant as f
    c=f._v3_controller()
    return dict(
        A4=dict(M=list(d.HF_M), D=list(d.HF_D), K=list(d.HF_LINEAR_K), gF=1., nonlinear=False,
                local_KP=list(d.LOCAL_EEF_KP), local_KD=list(d.LOCAL_EEF_KD)),
        primary_PD={k:(v.tolist() if hasattr(v,'tolist') else v) for k,v in vars(c.config).items()},
        primary_NTSMC={k:(v.tolist() if hasattr(v,'tolist') else v) for k,v in vars(c.v3).items()},
        monitor_limits=dict(position=[4e-4]*3+[2e-3]*3,
                            velocity=[.00502654824574367]*3+[.025132741228718346]*3,
                            acceleration=[2.]*3+[20.]*3, jerk=[5000.]*3+[50000.]*3),
        dt=.001, communication_hz=100, local_hz=1000, seed=SEED)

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
        'demo/run_ablation_b0_b3_paper_v3.py', 'demo/ablation/report.py',
        'demo/ablation/plot.py'}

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

def prepare(out, cases=None, scenario=LEGACY):
    from .disturbance import generate
    plan=scenario_plan(scenario)
    noise_lo,noise_hi=plan['disturbance_window_ticks']
    noise_args=dict(count=noise_hi-noise_lo,start_s=noise_lo*DT)
    cases=list(CASES) if cases is None else list(cases)
    out = protect_output(out)
    if (out/'CONFIG_FROZEN.json').exists():
        raise FileExistsError('Use a new output directory: '+str(out))
    if out.exists() and any(out.iterdir()): raise FileExistsError(out)
    for name in ('raw','disturbances','tables','figures','logs','validation','inputs','source_snapshot'):
        (out/name).mkdir(parents=True, exist_ok=True)
    cfg = standalone_controller_config()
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
    frozen['standalone_inputs'] = True
    frozen['selected_cases'] = cases
    frozen.update(plan)
    frozen['windows']=plan['phase_windows']
    frozen['disturbance']['calibration']=f'translation only: multiply stationary warm-started {noise_hi-noise_lo}-sample filtered phase by .01/population_std before clip/envelope'
    frozen['disturbance']['old_disturbances']=f'all original mount references zeroed; noise only [{noise_lo*DT:g},{noise_hi*DT:g}); no sine or burst'
    write(out/'CONFIG_FROZEN.json', frozen)
    write(out/'inputs/FROZEN_CONFIG.json', cfg)
    protected = {}
    # Preserve every existing source/config file, and hashes of historical official data.
    sources = [p for base in ('developsuit','demo','configs') for p in (ROOT/base).rglob('*')
               if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc']
    for p in sources:
        rel = p.relative_to(ROOT); protected[str(rel)] = sha(p)
        if p.suffix in ('.py','.json','.xml'):
            dest=out/'source_snapshot'/rel; dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,dest)
    inputs = {}
    from .grasp_scene import build_standalone_case
    from demo import demo_local_fullband_admittance_full_demo as task_demo
    import gzip,pickle
    for case in cases:
        label,_,n=CASES[case]
        dst=out/'inputs'/label; dst.mkdir()
        geometry=build_standalone_case(dst,n=n,angles_deg=GRASP_ANGLES_DEG[case])
        with gzip.open(dst/'ARCHIVED_INITIAL.pkl.gz','rb') as stream: archive=pickle.load(stream)
        data=archive['data']; qa=data.model.joint('transport_object_freejoint').qposadr[0]
        anchor=data.qpos[qa:qa+7].copy()
        if scenario==LEGACY:
            schedule_data,_=task_demo._build_schedule(anchor)
        else:
            schedule_data=task_demo.frozen._build_task_schedule(anchor,'circle')
        schedule_data={k:v[:plan['stop_tick']].copy() for k,v in schedule_data.items()}
        z=generate(n,**noise_args)
        schedule_data['mount_reference']=mount_schedule(z,plan,n)
        schedule=dst/'TASK_SCHEDULE.npz'
        np.savez_compressed(schedule,**schedule_data)
        provenance=dict(initial='generated locally with no historical result dependency',
                        model='current baseline model with generated grasp geometry',
                        schedule=str(schedule), parent_result=None,standalone=True,scenario=scenario,
                        grasp_geometry=geometry, grasp_radius_m=GRASP_RADIUS_M,
                        source_model_sha256=sha(dst/'model.xml'),
                        source_archive_sha256=sha(dst/'ARCHIVED_INITIAL.pkl.gz'),
                        schedule_sha256=sha(schedule), physical_preparation_steps=0)
        write(dst/'INPUT_PROVENANCE.json',provenance)
        for name in ('ARCHIVED_INITIAL.pkl.gz','model.xml','TASK_SCHEDULE.npz','INPUT_PROVENANCE.json'):
            inputs[f'{label}/{name}']=sha(dst/name)
        np.savez_compressed(out/'disturbances'/f'{case}_DISTURBANCE.npz',**z)
    import xml.etree.ElementTree as ET
    assets={}
    for case in cases:
        label=CASES[case][0]
        xml=ET.parse(out/'inputs'/label/'model.xml').getroot(); meshdir=Path(xml.find('compiler').attrib['meshdir'])
        for mesh in xml.findall('./asset/mesh'):
            p=meshdir/mesh.attrib['file']; assets[str(p.relative_to(ROOT))]=sha(p)
        for texture in xml.findall('./asset/texture'):
            file=texture.get('file')
            if file:
                p=meshdir/file; assets[str(p.relative_to(ROOT))]=sha(p)
    write(out/'SOURCE_HASHES.json', dict(protected_before=protected, generated_inputs=inputs,
        historical_inputs={},
        referenced_model_assets=assets,
        frozen_control_sha256=sha(out/'inputs/FROZEN_CONFIG.json'),
        model_sha256={c:sha(out/'inputs'/CASES[c][0]/'model.xml') for c in cases}))
    write(out/'RANDOM_SEEDS.json',dict(experiment_seed=SEED, initialization_seed=cfg['seed'],
        streams={c:dict(robot_phase_spawn_keys=generate(CASES[c][2],**noise_args)['phase_stream_spawn_keys'],
            sha256=sha(out/'disturbances'/f'{c}_DISTURBANCE.npz')) for c in cases}))
    versions={}
    for name in ('numpy','scipy','mujoco','pin','matplotlib','Pillow','pytest'):
        try: versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: pass
    git_status=subprocess.run(['git','status','--porcelain'],cwd=ROOT,text=True,capture_output=True)
    write(out/'ENVIRONMENT.json',dict(python=sys.version, executable=sys.executable, environment=Path(sys.prefix).name, shell_conda_default_env=os.environ.get('CONDA_DEFAULT_ENV'),
        platform=platform.platform(), versions=versions, timezone='Asia/Shanghai',
        created_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        thread_env={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')},
        workspace_initial_status=git_status.stdout if git_status.returncode==0 else None))
    (out/'PIP_FREEZE.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
