"""Offline generalization report; read existing RAW and write a new directory."""
import os
import sys
from pathlib import Path

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.paper_results import main

if __name__ == '__main__':
    main('generalization', 'report')
