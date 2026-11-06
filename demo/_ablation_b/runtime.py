"""Load a verified G2-G5 source snapshot.

Fresh processes keep native modules and checkpoint classes tied to one source
tree. Historical data retain their original controller and report semantics.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from .paths import ROOT, read_json, sha


def verify_snapshot(snapshot: Path) -> dict:
    manifest = snapshot.parent / "SOURCE_SNAPSHOT_SHA256.json"
    expected = read_json(manifest)
    changed = [name for name, digest in expected.items()
               if not (snapshot / name).is_file() or sha(snapshot / name) != digest]
    if changed:
        raise RuntimeError(f"Frozen B runtime differs from its manifest: {changed}")
    return expected


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    parent, _, child = name.rpartition(".")
    if parent in sys.modules:
        setattr(sys.modules[parent], child, module)
    return module


_backend = None


def backend(snapshot: Path):
    global _backend
    if _backend is not None:
        if snapshot is not None and snapshot.resolve() != _backend.ROOT:
            raise RuntimeError("Cannot mix two B runtimes in one Python process.")
        return _backend
    snapshot = snapshot.resolve()
    verify_snapshot(snapshot)
    # Reusing native/controller modules from another checkout would defeat the
    # source hash checks. Public entrypoints call this before such imports.
    if any(name == "developsuit" or name.startswith("developsuit.") for name in sys.modules):
        raise RuntimeError("Run the B entrypoint in a fresh Python process.")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(snapshot))
    _module("demo.demo_local_fullband_admittance_full_demo",
            snapshot / "demo/demo_local_fullband_admittance_full_demo.py")
    _module("demo._ablation_b.experiment", snapshot / "demo/_ablation_b/experiment.py")
    run = _module("demo._ablation_b._current_backend", snapshot / "demo/_ablation_b/runner.py")
    run.WORKSPACE = ROOT
    _backend = run
    return run

