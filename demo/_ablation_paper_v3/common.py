"""Standard-library provenance, frozen task definition and safe paths."""
from pathlib import Path
import hashlib,json,os,sys,shutil,subprocess
import ast
import xml.etree.ElementTree as ET
from datetime import datetime
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/ablation_b0_b3_g2g5_paper_v3'
REFERENCE=ROOT/'results/comparison_b0_published_runs/20261029_noise10hz_sigma10mm_monitor_full36'
EXPERIMENT='ABLATION_B0_B3_G2G5_PAPER_V3'
GROUPS={'B0':(True,True),'B1':(False,False),'B2':(True,False),'B3':(False,True)}
WINDOWS={'Circle':(17000,25000),'Disturbance':(26000,32000)}
COLORS={'B0':'#2166AC','B1':'#999999','B2':'#E69F00','B3':'#009E73'}
CONTROL_FILES=['demo/demo_local_fullband_admittance_full_demo.py','demo/_ablation_b/experiment.py',
 'developsuit/controllers/a4_local_admittance.py','developsuit/controllers/local_fullband_admittance_fast.py',
 'developsuit/controllers/local_admittance_primitives.py','developsuit/controllers/fixed_shape_numerics.py',
 'developsuit/controllers/rbf_v3.py','developsuit/runtime/local_fullband_plant.py','developsuit/runtime/local_fullband_runtime.py',
 'developsuit/p4_s3b/observer.py','developsuit/utils/eef_contact_wrench_observer.py','developsuit/utils/base_disturbance.py',
 'developsuit/assets/robots/mobile_robot.xml']

def configure_windows(scenario):
 # Evaluators import this mapping; retain their references when reconfiguring.
 WINDOWS.clear()
 WINDOWS.update({'Circle': (17000, 25000)} if scenario == 'circle_with_noise' else {
     'Circle': (17000, 25000), 'Disturbance': (26000, 32000)})
 return WINDOWS

def read(p):return json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def safe(x):
 if isinstance(x,dict):return {str(k):safe(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [safe(v) for v in x]
 if isinstance(x,Path):return str(x)
 if hasattr(x,'tolist'):return safe(x.tolist())
 if hasattr(x,'item'):return safe(x.item())
 if isinstance(x,float) and (x!=x or abs(x)==float('inf')):return None
 return x

def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(safe(x),indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def pathcheck(out):
 out=Path(out).resolve()
 protected=[ROOT/x for x in ('demo','developsuit','configs','archive')]+[REFERENCE,ROOT/'results/ablation_b0_b3_g2g5',ROOT/'results/ablation_b0_b3_v1',ROOT/'results/ch5_4_a4_generalization_10hz10mm_v1']
 for p in protected:
  if out==p or out.is_relative_to(p) or p.is_relative_to(out):raise ValueError('Output overlaps source/history: '+str(p))
 return out

def source_semantics_equal(current, reference, relative):
 if sha(current)==sha(reference):return True
 if relative=='developsuit/assets/robots/mobile_robot.xml':
  def canonical(path):
   root=ET.parse(path).getroot()
   geom=root.find(".//geom[@name='fixed_transport_support']")
   if geom is not None and geom.get('rgba')=='0.35 0.35 0.35 0':
    geom.set('rgba','0.35 0.35 0.35 1')
   return ET.tostring(root,encoding='unicode')
  return canonical(current)==canonical(reference)
 if relative=='developsuit/p4_s3b/common.py':
  def canonical(path):
   tree=ast.parse(path.read_text())
   tree.body=[node for node in tree.body if not (
    isinstance(node,ast.ImportFrom) and node.module=='developsuit.p4_s3.accuracy')]
   return ast.dump(tree,include_attributes=False)
  return canonical(current)==canonical(reference)
 if relative=='demo/demo_local_fullband_admittance_full_demo.py':
  unused={'LifecycleRecovery','FilteredInputHF1','DEFAULT_R1_SETTINGS'}
  def canonical(path):
   tree=ast.parse(path.read_text())
   class Normalize(ast.NodeTransformer):
    def visit_If(self,node):
     node=self.generic_visit(node)
     test=node.test
     debug=(isinstance(test,ast.Compare) and isinstance(test.left,ast.Name) and test.left.id=='index' and
      len(test.ops)==1 and isinstance(test.ops[0],ast.Eq) and len(test.comparators)==1 and
      isinstance(test.comparators[0],ast.Constant) and test.comparators[0].value==9500 and
      len(node.body)==1 and isinstance(node.body[0],ast.Assign) and
      all(isinstance(t,ast.Name) and t.id=='aaa' for t in node.body[0].targets))
     return None if debug else node
    def visit_ImportFrom(self,node):
     node.names=[a for a in node.names if a.name not in unused]
     return node if node.names else None
   tree=Normalize().visit(tree)
   return ast.dump(tree,include_attributes=False)
  return canonical(current)==canonical(reference)
 return False

def controller_source_equal(current, reference):
 return source_semantics_equal(current,reference,current.relative_to(ROOT).as_posix())

def prepare(out,scenario='legacy_36s'):
 from demo._shared.experiment_scenarios import scenario_plan
 plan=scenario_plan(scenario)
 out=pathcheck(out)
 if out.exists() and any(out.iterdir()):raise FileExistsError('Use a new output: '+str(out))
 for p in ('raw','disturbance','configs','audit','figures_data','logs','full','source_snapshot','frozen_policy'):(out/p).mkdir(parents=True,exist_ok=True)
 cfg=dict(experiment=EXPERIMENT, white_noise_cutoff_hz=10.,
          white_noise_seed=20261025, initialization_seed=20261027,
          white_noise_translation_std_mm=10., white_noise_rotation_std_rad=[.004,.004,.005],
          white_noise_ramp_s=.5, white_noise_clip_sigma=3.,
          limit_policy=dict(mode='MONITOR_ONLY', torque_reference_Nm=80.),
          dt_s=.001, duration_s=36., from_zero=True, historical_trajectory_reuse=False)
 cfg.update(plan)
 sources={str(p.relative_to(ROOT)):sha(p) for directory in ('developsuit','demo','configs') for p in (ROOT/directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'}
 for directory in ('developsuit','demo','configs','tests'):
  if not (ROOT/directory).exists():continue
  shutil.copytree(ROOT/directory,out/'source_snapshot'/directory,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
 write(out/'SOURCE_SNAPSHOT_SHA256.json',{str(p.relative_to(out/'source_snapshot')):sha(p) for p in (out/'source_snapshot').rglob('*') if p.is_file()})
 shutil.copy2(ROOT/'demo/_comparison/limits.py',out/'frozen_policy/comparison_limits.py')
 protected={}
 comparison={}
 write(out/'configs/source_hashes.json',dict(existing_sources=sources,historical_results=protected,reference_control_comparison=comparison,
  monitor_policy_sha256=sha(out/'frozen_policy/comparison_limits.py'),reference=None,standalone_inputs=True))
 write(out/'configs/frozen_configuration.json',dict(experiment=EXPERIMENT,groups=GROUPS,windows=plan['phase_windows'],physics_dt=.001,local_control_dt=.001,primary_communication_dt=.010,
  simulation_duration=plan['duration_s'],scenario=scenario,from_zero=True,baseline_reuse=False,task=cfg,
  disturbance_definition='EXACT original 5.3 causal 2nd order Butterworth, impulse-energy stationary calibration, 2000-sample independent warmup, no extra finite-realization calibration',
  monitor_policy='Current comparison MONITOR_ONLY whitelist; numerical failures remain fatal',
  monitor_policy_sha256=sha(out/'frozen_policy/comparison_limits.py'),
  reference=None,metric_normalization='per-arm sqrt(mean across samples and arms of squared 3D force/moment norms)',
  torque_rate='actual actuator_force finite difference; include pre-window previous sample',
  physical_internal='frozen current-state G, previous completed causal Observer packet, payload rotation axes; moments at individual EEF; no new timing or projection law'))
 write(out/'EXPERIMENT_CONFIGURATION.json',cfg)
 write(out/'configs/environment.json',dict(python=sys.version,executable=sys.executable,environment=Path(sys.prefix).name,
  created_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),timezone='Asia/Shanghai',
  thread_env={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')}))
 (out/'configs/PIP_FREEZE.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))


def original_runtime_source(path):
 return path.startswith(('developsuit/','configs/','demo/_ablation_b/','demo/_comparison/')) or path in ('demo/demo_local_fullband_admittance_full_demo.py')
