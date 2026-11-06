"""Enforce numerical-only analysis without importing a simulator to disable it."""
from contextlib import contextmanager, ExitStack
import importlib.abc
import sys
from unittest.mock import patch


class _NoSimulation(importlib.abc.MetaPathFinder):
    prefixes = ('mujoco', 'mujoco_warp', 'pinocchio',
                'developsuit.controllers', 'developsuit.runtime',
                'demo._comparison.engine', 'demo._ch5_3.recording',
                'demo._ablation_b.runtime')

    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == p or fullname.startswith(p + '.') for p in self.prefixes):
            raise ImportError(f'Numerical-only analysis cannot import {fullname}')
        return None


@contextmanager
def no_physics():
    """Block simulation imports; also forbid steps in an existing run process."""
    finder = _NoSimulation()
    sys.meta_path.insert(0, finder)
    try:
        with ExitStack() as stack:
            if 'mujoco' in sys.modules:
                stack.enter_context(patch.object(sys.modules['mujoco'], 'mj_step',
                    side_effect=AssertionError('OFFLINE_ANALYSIS_CANNOT_STEP')))
            yield
    finally:
        sys.meta_path.remove(finder)
