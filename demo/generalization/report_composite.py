#!/usr/bin/env python3
"""Standalone composite generalization report; reads original RAW without rerunning experiments."""
import os
import sys
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.composite_pipeline import main

if __name__ == "__main__":
    raise SystemExit(main("generalization", "report"))
