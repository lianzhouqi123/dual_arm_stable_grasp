"""Render each new RAW state with its exact archived MuJoCo model; never step."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
import gzip
import hashlib
import pickle
from unittest.mock import patch
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .configuration import *

CAPTIONS=['(a) Two robots, 140° non-opposed grasp','(b) Three robots, symmetric grasp',
          '(c) Three robots, asymmetric grasp','(d) Four robots, symmetric grasp']

def render_all(out):
    import mujoco
    manifest={}; errors=[]
    for case,(label,_,n) in CASES.items():
        path=raw_path(out,case)
        if not path.exists():
            errors.append(dict(case=case,error='RAW missing')); continue
        with np.load(path) as z:
            ticks=z['task_tick']; matches=np.flatnonzero(ticks==20000)
            if not len(matches):
                errors.append(dict(case=case,error='No new t=20.0 state; no historical image substituted')); continue
            index=int(matches[0]); q=z['qpos'][index]; v=z['qvel'][index]; native=float(z['native_time'][index])
            payload=z['payload_pos'][index]; eef=z['eef_pose_world'][index,:,:3]; bases=z['base_pose_world'][index,:,:3]
        with gzip.open(out/'inputs'/label/'ARCHIVED_INITIAL.pkl.gz','rb') as f: archive=pickle.load(f)
        m=archive['data'].model; d=mujoco.MjData(m); mujoco.mj_copyData(d,m,archive['data'])
        support_geom=m.geom('fixed_transport_support').id
        m.geom_rgba[support_geom,3]=0.0
        d.qpos[:]=q;d.qvel[:]=v;d.time=native
        with patch.object(mujoco,'mj_step',side_effect=AssertionError('RENDER_CANNOT_STEP')):
            mujoco.mj_forward(m,d)
        # Visualization-only properties on this independent renderer model.
        plane=m.geom('work_plane').id;m.geom_matid[plane]=-1;m.geom_rgba[plane]=[.60,.63,.67,1];m.geom_size[plane,:2]=[50.,50.]
        m.vis.global_.offwidth=1600;m.vis.global_.offheight=1200
        cam=mujoco.MjvCamera();cam.lookat[:]=[float(payload[0]),float(payload[1]),.30]
        cam.azimuth=45;cam.elevation=-50;cam.distance=3.70
        try:
            renderer=mujoco.Renderer(m,width=1600,height=1200)
            renderer.update_scene(d,camera=cam)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=False
            pixels=renderer.render()
            renderer.enable_segmentation_rendering();segmentation=renderer.render();renderer.close()
            foreground=(segmentation[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM))&(segmentation[:,:,0]!=plane)
            yy,xx=np.nonzero(foreground); bounds=[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())]
            image_path=out/'figures'/f'{case}_{label}_MUJOCO.png';Image.fromarray(pixels).save(image_path)
            manifest[case]=dict(file=str(image_path.relative_to(out)),case=case,label=label,n=n,task_time=20.,task_tick=20000,native_time=native,
                raw_sha256=sha(path),model_sha256=sha(out/'inputs'/label/'model.xml'),
                archive_sha256=sha(out/'inputs'/label/'ARCHIVED_INITIAL.pkl.gz'),
                qpos_sha256=hashlib.sha256(q.tobytes()).hexdigest(),image_sha256=sha(image_path),
                camera=dict(lookat=cam.lookat.copy(),azimuth=cam.azimuth,elevation=cam.elevation,distance=cam.distance,projection='perspective',width=1600,height=1200),
                foreground_bbox_px=bounds,renderer='MuJoCo Renderer, '+os.environ.get('MUJOCO_GL','default'),physical_steps=0,
                visualization_only='independent model: transparent transport support, neutral enlarged visual floor, and disabled shadows on independent renderer clone; rollout physics unchanged',
                eef_world=eef,base_world=bases)
        except Exception as exc:
            errors.append(dict(case=case,backend=os.environ.get('MUJOCO_GL'),error=repr(exc)))
    if len(manifest)==4:
        fig,axes=plt.subplots(2,2,figsize=(12,9.5),dpi=300)
        for ax,(case,entry),caption in zip(axes.flat,manifest.items(),CAPTIONS):
            ax.imshow(Image.open(out/entry['file']));ax.axis('off');ax.set_title(caption,fontsize=11,pad=7)
        fig.subplots_adjust(left=.008,right=.992,bottom=.045,top=.97,wspace=.015,hspace=.10)
        fig.text(.5,.014,'Fig. X. Multi-mobile-manipulator grasp configurations used in the generalization experiments.',ha='center',fontsize=10)
        fig.savefig(out/'figures/FIG_5_4_FOUR_GRASP_CONFIGURATIONS.png',dpi=300,facecolor='white')
        fig.savefig(out/'figures/FIG_5_4_FOUR_GRASP_CONFIGURATIONS.pdf',facecolor='white')
        plt.close(fig)
    write(out/'figures/RENDER_MANIFEST.json',dict(cases=manifest,errors=errors,all_four_rendered=len(manifest)==4))
    if errors: print('Rendering errors:',errors,flush=True)


def render_initial_cases(out, cases=('G2','G4')):
    """Render corrected archived grasp states without advancing physics."""
    import mujoco
    manifest={}
    for case in cases:
        label,_,n=CASES[case]
        folder=out/'inputs'/label
        with gzip.open(folder/'ARCHIVED_INITIAL.pkl.gz','rb') as stream:
            archive=pickle.load(stream)
        m=archive['data'].model;d=mujoco.MjData(m)
        mujoco.mj_copyData(d,m,archive['data'])
        with patch.object(mujoco,'mj_step',side_effect=AssertionError('INITIAL_RENDER_CANNOT_STEP')):
            mujoco.mj_forward(m,d)
        support=m.geom('fixed_transport_support').id;m.geom_rgba[support,3]=0.
        plane=m.geom('work_plane').id;m.geom_matid[plane]=-1
        m.geom_rgba[plane]=[.60,.63,.67,1.];m.geom_size[plane,:2]=[50.,50.]
        m.vis.global_.offwidth=1600;m.vis.global_.offheight=1200
        payload=m.body('transport_object').id
        cam=mujoco.MjvCamera();cam.lookat[:]=d.xpos[payload]
        cam.azimuth=45;cam.elevation=-50;cam.distance=3.70
        renderer=mujoco.Renderer(m,width=1600,height=1200)
        renderer.update_scene(d,camera=cam)
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=False
        pixels=renderer.render();renderer.close()
        path=out/'figures'/f'{case}_{label}_AXIS_SYMMETRIC_INITIAL.png'
        Image.fromarray(pixels).save(path)
        axis=m.geom('transport_object_geom').pos[:2]
        sites=np.array([m.site(f'grasp_on_object_{i+1}').pos for i in range(n)])
        angles=np.rad2deg(np.arctan2(sites[:,1]-axis[1],sites[:,0]-axis[0]))%360
        eef_ids=[m.site('end_effector_left' if i==0 else f'end_effector_left_{i+1}').id for i in range(n)]
        grasp_ids=[m.site(f'grasp_on_object_{i+1}').id for i in range(n)]
        manifest[case]=dict(file=str(path.relative_to(out)),case=case,label=label,n=n,
            initial_native_time=float(d.time),axis_angles_deg=angles,
            grasp_radius_m=np.linalg.norm(sites[:,:2]-axis,axis=1),
            max_eef_position_error_m=float(max(np.max(abs(d.site_xpos[e]-d.site_xpos[g])) for e,g in zip(eef_ids,grasp_ids))),
            max_eef_rotation_matrix_error=float(max(np.max(abs(d.site_xmat[e]-d.site_xmat[g])) for e,g in zip(eef_ids,grasp_ids))),
            model_sha256=sha(folder/'model.xml'),archive_sha256=sha(folder/'ARCHIVED_INITIAL.pkl.gz'),
            image_sha256=sha(path),renderer='MuJoCo Renderer, '+os.environ.get('MUJOCO_GL','default'),
            physical_steps=0,forward_calls=1)
    write(out/'figures/INITIAL_SCENE_RENDER_MANIFEST.json',
          dict(cases=manifest,all_requested_rendered=len(manifest)==len(cases),physical_steps=0))
    return manifest
