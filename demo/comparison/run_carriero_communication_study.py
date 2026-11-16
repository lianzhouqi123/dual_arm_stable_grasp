#!/usr/bin/env python3
"""Audit low-rate communication and run a prespecified five-configuration study."""
import os
import sys
from pathlib import Path

for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

if __name__=='__main__':
    from analysis.carriero_tuning import main
    raise SystemExit(main())
