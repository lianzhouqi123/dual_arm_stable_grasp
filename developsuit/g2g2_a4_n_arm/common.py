import hashlib,json,os
from pathlib import Path
import numpy as np
WORKSPACE=Path(os.environ.get('G2G2_WORKSPACE','/home/yinwz4/vscode_project/dual_arm_stable_grasp')).resolve()
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(os.environ.get('G2G2_OUT',WORKSPACE/'results/g2g2_a4_four_configuration_generalization_v1')).resolve()
DT=.001
CASES={'N2_140':[0,140],'N3_SYMMETRIC':[0,120,240],'N3_ASYMMETRIC':[0,90,220],'N4_SYMMETRIC':[0,90,180,270]}
CASES['N3_COM120']=[0,120,240]
FORMAL_CASES=('N2_140','N3_COM120','N3_ASYMMETRIC','N4_SYMMETRIC')
G1=WORKSPACE/'results/g2g1_n_arm_grasp_generalization_v1'
B7R2=WORKSPACE/'results/g2b7r2_nonblocking_reference_full_rollout_v1'
def safe(x):
 if isinstance(x,dict):return {str(k):safe(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [safe(v) for v in x]
 if isinstance(x,np.ndarray):return safe(x.tolist())
 if isinstance(x,np.generic):return safe(x.item())
 if isinstance(x,Path):return str(x)
 return x
def write(path,x):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(safe(x),indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def read(path):return json.loads(Path(path).read_text())
def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def config():return read(OUT/'FROZEN_CONFIG.json')
