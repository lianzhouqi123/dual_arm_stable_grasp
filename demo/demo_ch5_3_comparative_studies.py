#!/usr/bin/env python3
"""Run Proposed/Liu/Carriero from zero and save independent experiment data."""
import os
import sys
from pathlib import Path

# circle_with_noise：17–25 s 同时跟踪circle并施加滤波白噪声，25 s结束。
# legacy_36s：原circle与disturbance分开的36 s场景。
EXPERIMENT_SCENARIO = "circle_with_noise"

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ.setdefault('MUJOCO_GL', 'egl')
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demo._ch5_3.pipeline import main

if __name__ == '__main__':
    main(default_scenario=EXPERIMENT_SCENARIO)
