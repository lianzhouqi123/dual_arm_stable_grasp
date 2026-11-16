"""Publication figures from the exact shared, unsmoothed numerical series."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from .composite_reports import write_json

STYLES = {"B0": ("#2166AC", "-"), "B1": ("#555555", "--"),
          "B2": ("#E69F00", "-."), "B3": ("#009E73", ":"),
          "Proposed": ("#2166AC", "-"), "Liu": ("#D55E00", "--"), "Carriero": ("#CC79A7", "-.")}


def extrema_indices(series, max_points):
    """Union of each channel's bucket minima/maxima; no smoothing or interpolation."""
    values = np.asarray(series)
    if values.ndim==1: values=values[:, None]
    count = len(values)
    if max_points<=0 or count<=max_points: return np.arange(count)
    buckets = max(1, (max_points-2)//(2*values.shape[1]))
    selected = {0, count-1}
    for a, b in zip(np.linspace(0, count, buckets+1, dtype=int)[:-1], np.linspace(0, count, buckets+1, dtype=int)[1:]):
        if a==b: continue
        for channel in range(values.shape[1]):
            selected.add(a+int(np.argmin(values[a:b, channel])))
            selected.add(a+int(np.argmax(values[a:b, channel])))
    return np.array(sorted(selected), dtype=int)


def time_figure(kind, results, out, max_points=4000):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "axes.labelsize":11,
        "axes.titlesize":11, "legend.fontsize":9, "pdf.fonttype":42, "ps.fonttype":42,
        "svg.fonttype":"none", "axes.spines.top":False, "axes.spines.right":False})
    panels = [("position_error_mm", "Position error (mm)", "(a) Payload position tracking error"),
              ("internal_force_N", "Internal force (N)", "(b) Physical Internal Force"),
              ("internal_moment_Nm", "Internal moment (Nm)", "(c) Physical Internal Moment")]
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 8.3), constrained_layout=True)
    info, kept = {}, {}
    available = [r for r in results if r.curves and r.row["status"]=="PASS"]
    for result in available:
        variant=result.row["variant"]; c=result.curves
        series=np.c_[tuple(c[key] for key,_,_ in panels)]
        indices=extrema_indices(series,max_points)
        kept[variant+"_indices"]=indices
        color,style=STYLES[variant]
        for ax,(key,ylabel,title) in zip(axes,panels):
            ax.plot(c["relative_time_s"][indices],c[key][indices],color=color,linestyle=style,
                    linewidth=1.05,label=result.row["method"],rasterized=False)
        info[variant]=dict(raw=str(result.paths["raw"]),complete_points=len(series),display_points=len(indices),
            color=color,line_style=style,global_extrema_preserved=all(np.min(series[indices,j])==np.min(series[:,j]) and np.max(series[indices,j])==np.max(series[:,j]) for j in range(3)))
    for ax,(_,ylabel,title) in zip(axes,panels):
        ax.set_title(title,loc="left");ax.set_ylabel(ylabel)
        ax.set_xlim(0,8);ax.set_ylim(bottom=0);ax.grid(alpha=.22,linewidth=.55)
        ax.axvspan(0,.5,color="#777777",alpha=.06,zorder=-1)
        ax.axvspan(7.5,8,color="#777777",alpha=.06,zorder=-1)
        if not available: ax.text(.5,.5,"NOT_AVAILABLE: no verified composite RAW",ha="center",transform=ax.transAxes)
    axes[-1].set_xlabel("Time from evaluation start (s)")
    reference_visible=False
    if available:
        peak=max(float(r.curves["position_error_mm"].max()) for r in available)
        if 3<=4*peak:
            axes[0].axhline(3,color="#333333",linestyle=(0,(4,3)),linewidth=.8,label="3 mm task reference")
            reference_visible=True
        else:
            axes[0].text(.99,.97,"3 mm task reference is above this axis",ha="right",va="top",transform=axes[0].transAxes,fontsize=8)
        axes[0].legend(loc="upper right",ncol=3,framealpha=.9)
    fig.supxlabel("Frozen task window: 17–25 s; shaded regions: disturbance ramps",fontsize=9)
    stem="fig5_ablation_composite" if kind=="ablation" else "fig6_external_composite"
    folder=out/"figures";folder.mkdir(parents=True,exist_ok=True)
    files=[]
    for suffix in ("png","pdf","svg"):
        path=folder/(stem+"."+suffix)
        fig.savefig(path,dpi=350,facecolor="white")
        files.append(str(path.relative_to(out)))
    plt.close(fig)
    np.savez_compressed(folder/(stem+"_display_indices.npz"),**kept)
    manifest=dict(status="PASS" if len(available)==len(results) else "NOT_AVAILABLE", files=files,
        time_window_s=[17,25],relative_time_s=[0,8],dpi=350,reference_3mm_drawn=reference_visible,
        data_processing="No smoothing. Full-resolution metrics. Plot-only union of per-bucket minima/maxima across all three displayed signals.",
        series=info,missing=[r.row["variant"] for r in results if r.row["variant"] not in info],physical_steps=0)
    write_json(folder/(stem+"_manifest.json"),manifest)
    return manifest


def grasp_figure(source,out):
    """The one native subprocess restores recorded qpos on a frozen MJCF; never steps."""
    log=out/"diagnostics/grasp_render.log";log.parent.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,MUJOCO_GL="egl",PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    with log.open("w") as stream:
        result=subprocess.run([sys.executable,"-B","-m","analysis.composite_render","--data",str(source),"--output",str(out)],
            cwd=Path(__file__).resolve().parents[1],env=env,stdout=stream,stderr=subprocess.STDOUT)
    path=out/"figures/fig7_grasp_configurations_manifest.json"
    if result.returncode or not path.exists():
        manifest=dict(status="NOT_AVAILABLE",reason="Frozen-model rendering failed; no synthetic substitute was made",log=str(log.relative_to(out)),physical_steps=0)
        write_json(path,manifest)
        return manifest
    import json
    return json.loads(path.read_text())
