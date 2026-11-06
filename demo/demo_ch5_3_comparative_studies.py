#!/usr/bin/env python3
"""Chapter 5.3: frozen from-zero trials and step-free independent analysis."""
import os
import sys
from pathlib import Path

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ.setdefault('MUJOCO_GL', 'egl')
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demo._ch5_3.pipeline import main

if __name__ == '__main__':
    main()
