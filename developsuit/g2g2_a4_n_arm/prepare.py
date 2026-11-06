import json,shutil,subprocess,sys
from .common import *

def main():
 OUT.mkdir(parents=True,exist_ok=False)
 # Reuse the exact source tree used for G2-G1 Primary/Observer/physics.
 snap=OUT/'source_snapshot';old=G1/'source_snapshot'
 for folder in ('developsuit','demo','configs','results'):
  shutil.copytree(old/folder,snap/folder,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
 shutil.copytree(WORKSPACE/'developsuit/g2g2_a4_n_arm',snap/'developsuit/g2g2_a4_n_arm',dirs_exist_ok=True)
 protected={str(p.relative_to(WORKSPACE)):sha(p) for base in ('developsuit','demo','configs') for p in (WORKSPACE/base).rglob('*') if p.is_file() and '__pycache__' not in p.parts}
 write(OUT/'SOURCE_HASHES_BEFORE.json',protected)
 (OUT/'WORKSPACE_DIFF_BEFORE.patch').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=WORKSPACE))
 write(OUT/'WORKSPACE_BEFORE.json',dict(status=subprocess.check_output(['git','status','--porcelain=v1'],cwd=WORKSPACE,text=True)))
 params_path=WORKSPACE/'results/ablation_b0_b3_v1/configs/FROZEN_PARAMETERS.json';params=read(params_path)
 frozen=read(B7R2/'FROZEN_CONFIG.json');omega=2*np.pi*params['REF1_NATURAL_HZ']
 cfg=dict(experiment='G2G2_A4_FOUR_CONFIGURATION_PHYSICAL_GENERALIZATION_V1',variant='A4_LINEAR_POWER_DUAL_G1_LOCAL_EEF_PD_1KHZ',
  A4=dict(M=params['HF_M'],D=params['HF_D'],K=params['HF_LINEAR_K'],gF=1.,nonlinear=False,
   local_KP=[params['REF1_POSITION_GAIN_MULTIPLIER']*omega**2]*6,local_KD=[params['REF1_VELOCITY_GAIN_MULTIPLIER']*2*omega]*6,
   integrator='RK4 with current completed residual ZOH; J_xi recomputed at every stage',state_clipping=False,
   source=str(params_path),source_sha256=sha(params_path),theory_change_from_legacy='raw residual/gF1.65/COM-chart100Hz cache replaced by power-dual/gF1/direct localEEF1kHz'),
  primary_PD=frozen['primary_PD'],primary_NTSMC=frozen['primary_NTSMC'],RBF_config_sha256=frozen['RBF_config_sha256'],
  primary_source='G2-G1 immutable source snapshot; same Primary/RBF/Observer/physical execution primitives',
  communication_hz=100,communication_ticks=10,local_hz=1000,dt=.001,reference_constraint_policy='MONITOR_ONLY',
  secondary_relative_enabled=False,secondary_Common_projection=False,internal_JTF=False,LF_QP=False,governor=False,accepted_age_gate=False,
  joint_torque_limit_Nm=80.,near_saturation_Nm=78.4,near_saturation_ticks=20,seed=20261012,
  secondary_initialization='fresh zero xi/velocity at8.5s, endpoint acceleration computed by new law; all archived Primary/RBF/communication/acquisition state retained',
  physical_initialization='exact archived MjData, no IK or settling or physics before official window',
  monitor_limits=dict(position=params['HF_DISPLACEMENT_M_RAD'],velocity=params['HF_VELOCITY_M_S_RAD_S'],acceleration=[2]*3+[20]*3,jerk=[5000]*3+[50000]*3),
  no_tuning=True,task_window_s=[8.5,36.],requested_steps_per_case=27500,Internal_improvement_threshold=None,
  N3_SYMMETRIC_geometry_policy='exact B7R2 successful model/state retained; original azimuths are O-based120deg, actual COM azimuths0,123.811261,236.188739; exact COM120 not claimed')
 write(OUT/'FROZEN_CONFIG.json',cfg);write(OUT/'LEGACY_A4_PARAMETERS.json',params)
 inputs={}
 for label in CASES:
  dest=OUT/label;dest.mkdir()
  if label=='N3_SYMMETRIC':
   initial=B7R2/'N3_SECONDARY_FULL36/INITIAL.pkl.gz';xml=WORKSPACE/'results/g2b3_n3_weld_only_contact_and_task_validation_v1/scene_n3_triangle_weld_only.xml';schedule=WORKSPACE/'results/g2b3_n3_weld_only_contact_and_task_validation_v1/TASK_SCHEDULE.npz'
  else:
   initial=G1/label/'FULL_TASK/INITIAL.pkl.gz';xml=G1/label/'model.xml';schedule=G1/label/'TASK_SCHEDULE.npz'
  for src,name in ((initial,'ARCHIVED_INITIAL.pkl.gz'),(xml,'model.xml'),(schedule,'TASK_SCHEDULE.npz')):
   shutil.copy2(src,dest/name);inputs[str(src.relative_to(WORKSPACE))]=sha(src)
  write(dest/'INPUT_PROVENANCE.json',dict(initial=str(initial),model=str(xml),schedule=str(schedule),initial_sha256=sha(initial),model_sha256=sha(xml),schedule_sha256=sha(schedule)))
 write(OUT/'INPUT_HASHES_BEFORE.json',inputs)
 write(OUT/'ENVIRONMENT.json',dict(python=sys.version,executable=sys.executable,environment='mujoco_warp_rl',client_date='2026-10-28',timezone='Asia/Shanghai'))
 (OUT/'PIP_FREEZE.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
 print(OUT,flush=True)
if __name__=='__main__':main()
