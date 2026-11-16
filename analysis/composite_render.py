"""Zero-integration rendering of official G1–G4 qpos at task t=20s.

Native imports are isolated from the numerical report/plot process. No pickle,
controller, environment, mj_step/mj_step1/mj_step2, or replacement scene is used.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL","egl")
import numpy as np

from .composite_metrics import Inputs, LABELS, ARMS, sha, read, ROOT
from .composite_reports import write_json


def assets_for(model,inputs):
    files=[]
    tree=ET.parse(inputs.track(model)).getroot()
    compiler=tree.find("compiler")
    meshdir=Path(compiler.get("meshdir",str(model.parent)))
    if not meshdir.is_absolute():meshdir=model.parent/meshdir
    texturedir=compiler.get("texturedir")
    texturebase=Path(texturedir) if texturedir else None
    if texturebase is not None and not texturebase.is_absolute():texturebase=model.parent/texturebase
    nodes=[(item,model.parent) for item in tree.findall("./asset/*")]
    for item,origin in list(nodes):
        if item.tag=="include":
            include=Path(item.get("file"))
            if not include.is_absolute():include=model.parent/include
            files.append(inputs.track(include));nodes.extend((child,include.parent) for child in ET.parse(include).getroot())
    for item,origin in nodes:
        name=item.get("file")
        if not name or item.tag=="include":continue
        path=Path(name)
        if not path.is_absolute():path=((texturebase or origin) if item.tag=="texture" else meshdir)/path
        files.append(inputs.track(path))
    return files


def render(source,out):
    import mujoco
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    inputs=Inputs();entries={};folder=out/"figures/grasp_panels";folder.mkdir(parents=True,exist_ok=True)
    source_hashes=inputs.json(source/"SOURCE_HASHES.json")
    protected=source_hashes.get("protected_before",{})
    # These replacements fail closed if any render accidentally tries integration.
    def forbidden(*args,**kwargs):raise AssertionError("RENDER_CANNOT_ADVANCE_PHYSICS")
    with patch.object(mujoco,"mj_step",forbidden),patch.object(mujoco,"mj_step1",forbidden),patch.object(mujoco,"mj_step2",forbidden):
        for case,label in LABELS.items():
            model_path=source/"inputs"/label/"model.xml"
            raw_path=source/"raw"/f"{case}_{label}_RAW.npz"
            raw=inputs.npz(raw_path,("task_tick","qpos","qvel","native_time"))
            match=np.flatnonzero(raw["task_tick"]==20000)
            if len(match)!=1:raise ValueError(f"Missing unique t=20s RAW frame: {case}")
            index=int(match[0]);assets=assets_for(model_path,inputs)
            for asset in assets:
                parts=asset.parts
                if "developsuit" in parts:
                    relative=str(Path(*parts[parts.index("developsuit"):]))
                    if relative in protected and sha(asset)!=protected[relative]:raise ValueError("Frozen asset changed: "+relative)
            model=mujoco.MjModel.from_xml_path(str(model_path));data=mujoco.MjData(model)
            data.qpos[:]=raw["qpos"][index];data.qvel[:]=raw["qvel"][index];data.time=float(raw["native_time"][index])
            for i in range(model.neq):data.eq_active[i]=True
            mujoco.mj_forward(model,data)
            model.geom_rgba[model.geom("fixed_transport_support").id,3]=0
            plane=model.geom("work_plane").id
            model.geom_matid[plane]=-1;model.geom_rgba[plane]=[.86,.88,.90,1.];model.geom_size[plane,:2]=50
            model.vis.global_.offwidth=1800;model.vis.global_.offheight=1350
            camera=mujoco.MjvCamera();camera.lookat[:]=[0.,0.,.30];camera.azimuth=45;camera.elevation=-55;camera.distance=3.8
            renderer=mujoco.Renderer(model,width=1800,height=1350)
            try:
                renderer.update_scene(data,camera=camera)
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=False
                pixels=renderer.render()
                renderer.enable_segmentation_rendering();seg=renderer.render()
            finally:renderer.close()
            foreground=(seg[...,1]==int(mujoco.mjtObj.mjOBJ_GEOM))&(seg[...,0]!=plane)
            yy,xx=np.nonzero(foreground)
            if not len(xx):raise ValueError("Empty MuJoCo render")
            bbox=[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())]
            if bbox[0]<=5 or bbox[1]<=5 or bbox[2]>=1794 or bbox[3]>=1344:
                raise ValueError(f"Clipped scene {case}: {bbox}")
            image_path=folder/f"{case}_frozen_model_t20.png"
            Image.fromarray(pixels).save(image_path,dpi=(350,350))
            entries[case]=dict(n=ARMS[case],raw=str(raw_path),model=str(model_path),raw_sha256=sha(raw_path),
                model_sha256=sha(model_path),qpos_sha256=hashlib.sha256(raw["qpos"][index].tobytes()).hexdigest(),
                image=str(image_path.relative_to(out)),image_sha256=sha(image_path),foreground_bbox_px=bbox,
                task_time_s=20.,physical_steps=0,forward_calls=1,camera=dict(lookat=[0,0,.30],azimuth=45,elevation=-55,distance=3.8,width=1800,height=1350),
                visualization_only="Independent display model: support transparent, neutral enlarged floor, shadows disabled. No rollout model/RAW was modified.")
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"svg.fonttype":"none"})
    fig,axes=plt.subplots(2,2,figsize=(12,9),dpi=350)
    captions=["(a) G1: n=2, 140 deg non-opposed","(b) G2: n=3, 120 deg symmetric",
              "(c) G3: n=3, 90/130/140 deg asymmetric","(d) G4: n=4, 90 deg symmetric"]
    for ax,(case,entry),caption in zip(axes.flat,entries.items(),captions):
        ax.imshow(Image.open(out/entry["image"]));ax.axis("off");ax.set_title(caption,fontsize=12,pad=5)
    fig.subplots_adjust(left=.005,right=.995,bottom=.04,top=.97,hspace=.06,wspace=.01)
    fig.text(.5,.012,"Frozen models at recorded t=20 s; identical camera and scale",ha="center",fontsize=10)
    files=[]
    for suffix in ("png","pdf","svg"):
        path=out/"figures"/f"fig7_grasp_configurations.{suffix}";fig.savefig(path,dpi=350,facecolor="white");files.append(str(path.relative_to(out)))
    plt.close(fig)
    manifest=dict(status="PASS",files=files,cases=entries,dpi=350,physical_steps=0,forward_calls=4,
        vector_note="PDF/SVG keep editable text; actual MuJoCo scene panels are embedded raster renders.",input_hashes=inputs.verify())
    write_json(out/"figures/fig7_grasp_configurations_manifest.json",manifest)


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument("--data",type=Path,required=True);parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();render(args.data.resolve(),args.output.resolve())


if __name__=="__main__":main()
