"""Independent report/plot entrypoint backend; shared metrics, immutable RAW."""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import json
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo

import numpy as np

from .offline import no_physics
from .composite_metrics import ROOT, DEFAULT_DATA, VARIANTS, Inputs, analyze_run, safe, sha
from .composite_audit import controller_audit, matched_audit, b0_comla_consistency
from .composite_reports import write_json, write_kind_report, aggregate

DEFAULT_OUTPUT=ROOT/"results/paper_composite_experiments_20261109"
OWNER="CoMLA composite offline report/plot v1"


def reserve_output(output, sources):
    output=Path(output).resolve()
    for path in [ROOT/name for name in ("demo","analysis","developsuit","configs","tests","archive",".git")]+[Path(s).resolve() for s in sources]:
        if output==path or output.is_relative_to(path) or path.is_relative_to(output):
            raise ValueError(f"Output overlaps a source/archive: {output} / {path}")
    if output.exists() and any(output.iterdir()):
        manifest=output/"manifest.json"
        if not manifest.exists() or json.loads(manifest.read_text()).get("producer")!=OWNER:
            raise FileExistsError("Use an empty output or a package produced by these six tools: "+str(output))
    output.mkdir(parents=True,exist_ok=True)
    return output


def preserve_json(path,value):
    """Report and plot independently recompute; reject numerical disagreement."""
    value=safe(value)
    if path.exists():
        old=json.loads(path.read_text())
        if old!=value:
            raise ValueError("Existing derived results differ; use a new output directory: "+str(path))
    else:write_json(path,value)


def preserve_npz(path,curves):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        with np.load(path,allow_pickle=False) as old:
            if set(old.files)!=set(curves) or any(not np.array_equal(old[k],v,equal_nan=True) for k,v in curves.items()):
                raise ValueError("Report/plot curve mismatch: "+str(path))
    else:np.savez_compressed(path,**curves)


def source_versions(out):
    paths=sorted((ROOT/"analysis").glob("composite_*.py"))+[ROOT/"analysis/offline.py"]
    paths += [ROOT/f"demo/{kind}/{mode}_composite.py"
              for kind in ("ablation", "comparison", "generalization")
              for mode in ("plot", "report")]
    paths += [ROOT/f"demo/{kind}/README.md"
              for kind in ("ablation", "comparison", "generalization")]
    paths += [ROOT/"analysis/README_composite_evaluation.md"]
    hashes={str(p.relative_to(ROOT)):sha(p) for p in paths}
    for path in paths:
        target=out/"data/analysis_source_snapshot"/path.relative_to(ROOT)
        if target.exists() and sha(target)!=sha(path):
            raise ValueError("Analysis source version changed; use a new output directory")
        if not target.exists():target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    shutil.copy2(ROOT/"analysis/README_composite_evaluation.md",out/"REPRODUCE.md")
    return hashes


def build_payload(kind,source,peer,inputs):
    results=[analyze_run(kind,variant,source,inputs) for variant in VARIANTS[kind]]
    payload=dict(experiment=kind,source=str(source),rows=[r.row for r in results],
        diagnostics={r.row["variant"]:r.diagnostics for r in results},
        metric_definition="COM / SO3 / causal t-1ms official Observer at current EEF / Euclidean PI / time-weighted per-arm RMS / actual torque differences",
        evaluation_window_s=[17.,25.],relative_time_origin_s=17.,physical_steps=0,
        controller_audit=controller_audit(kind,source,results,inputs),
        matched_audit=matched_audit(results,inputs),
        B0_CoMLA_consistency=b0_comla_consistency(kind,source,results,peer,inputs))
    return results,payload


def run(kind,mode,source,out,peer,max_points=4000,strict=False):
    out=reserve_output(out,[source,peer])
    with (out/".pipeline.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        versions=source_versions(out)
        manifest_path=out/"manifest.json"
        manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else dict(producer=OWNER,tasks={},physical_steps=0)
        # Mark ownership before a later failure; no unowned directory is overwritten.
        write_json(manifest_path,manifest)
        inputs=Inputs()
        with no_physics():
            results,payload=build_payload(kind,source,peer,inputs)
            for result in results:
                if result.curves:
                    preserve_npz(out/"data/timeseries"/f"{kind}_{result.row['variant']}_full_precision.npz",result.curves)
            preserve_json(out/"data"/f"{kind}_metrics_full_precision.json",payload)
            figure_manifest=None
            if mode=="report":write_kind_report(kind,payload,out)
            else:
                from .composite_figures import time_figure,grasp_figure
                figure_manifest=grasp_figure(source,out) if kind=="generalization" else time_figure(kind,results,out,max_points)
                # A render uses native asset reads in its isolated process. Protect
                # those exact files as part of the same provenance contract.
                for name,digest in figure_manifest.get("input_hashes",{}).items():
                    if sha(inputs.track(Path(name)))!=digest:raise RuntimeError("Renderer input hash mismatch: "+name)
            aggregate(out,reports=mode=="report")
        protected=inputs.verify()
        statuses=[r.row["status"] for r in results]
        statuses+=[payload["matched_audit"]["status"],payload['controller_audit']['status']]
        if kind in ("ablation","comparison"):statuses+=[payload["B0_CoMLA_consistency"]["status"]]
        if figure_manifest:statuses.append(figure_manifest["status"])
        task_status="FAIL" if "FAIL" in statuses else "NOT_AVAILABLE" if "NOT_AVAILABLE" in statuses else "PASS"
        task_key=kind+"_"+mode
        task=dict(status=task_status,source=str(source),peer_source=str(peer) if kind!="generalization" else None,
            physical_steps=0,created_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            raw_variants={r.row["variant"]:r.row["status"] for r in results},input_hashes=protected,
            analysis_source_hashes=versions,inputs_unchanged=True)
        if figure_manifest:task["figure_manifest"]=figure_manifest
        manifest["tasks"][task_key]=task
        manifest["raw_archives"]={key:str(value) for p in [out/"data"/f"{k}_metrics_full_precision.json" for k in VARIANTS] if p.exists()
            for key,value in [(json.loads(p.read_text())["experiment"],json.loads(p.read_text())["source"])]}
        manifest["artifact_hashes"]={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob("*"))
            if p.is_file() and p.name not in ("manifest.json",".pipeline.lock")}
        write_json(manifest_path,manifest)
        raw_list={}
        for item in manifest["tasks"].values():
            for name,digest in item["input_hashes"].items():
                if name.endswith(".npz") and "/raw/" in name:
                    raw_list[name]=dict(sha256=digest,storage="original immutable archive; full recorded time series retained there, not replaced by display downsampling")
        write_json(out/"data/RAW_ARCHIVE_MANIFEST.json",raw_list)
        # Include the final archive manifest in the package's checksum set.
        manifest["artifact_hashes"]["data/RAW_ARCHIVE_MANIFEST.json"]=sha(out/"data/RAW_ARCHIVE_MANIFEST.json")
        write_json(manifest_path,manifest)
        print(f"{kind} {mode}: {task_status}; physical steps=0; output={out}",flush=True)
        return 2 if strict and task_status!="PASS" else 0


def main(kind,mode):
    parser=argparse.ArgumentParser(description=f"Generate only the composite {kind} {mode}; no simulation is run.")
    parser.add_argument("--data",type=Path,default=DEFAULT_DATA/kind,help="Original experiment directory, read-only")
    parser.add_argument("--output",type=Path,default=DEFAULT_OUTPUT,help="Shared package directory; all six tools may write their own artifacts here")
    parser.add_argument("--peer-data",type=Path,help="For B0/CoMLA consistency; defaults to sibling comparison/ablation directory")
    parser.add_argument("--max-points",type=int,default=4000,help="Plot-only extrema-preserving point limit; 0 uses all samples")
    parser.add_argument("--strict",action="store_true",help="Return a nonzero code after writing diagnostics if FAIL/NOT_AVAILABLE")
    args=parser.parse_args()
    source=args.data.resolve()
    peer=args.peer_data.resolve() if args.peer_data else source.parent/("comparison" if kind=="ablation" else "ablation")
    return run(kind,mode,source,args.output.resolve(),peer,args.max_points,args.strict)
