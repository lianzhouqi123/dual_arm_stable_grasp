"""P4-S3b output and read-only reuse of frozen project definitions."""
from pathlib import Path
import hashlib
import os
import json
import numpy as np
from developsuit.runtime import local_fullband_plant as f
from demo import demo_local_fullband_admittance_full_demo as demo
from developsuit.p4_s3.accuracy import metrics, WINDOWS, SOURCE

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(os.environ.get('P4S3B_RESULT_ROOT',str(ROOT/'results/p4_s3b_local_grasp_rotation_torque_calibration_v1'))).resolve()
DT=.001
WEIGHT=4.523821833545546


def safe(v):
    if isinstance(v,np.ndarray):return safe(v.tolist())
    if isinstance(v,np.generic):return safe(v.item())
    if isinstance(v,Path):return str(v)
    if isinstance(v,dict):return {str(k):safe(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [safe(x) for x in v]
    if isinstance(v,float) and not np.isfinite(v):return None
    return v


def write(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(safe(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(name):return json.loads((OUT/name).read_text())
def rms(x,axis=None):return np.sqrt(np.mean(np.asarray(x)**2,axis=axis))
