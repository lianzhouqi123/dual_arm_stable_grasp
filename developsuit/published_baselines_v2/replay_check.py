"""Verify own Liu checkpoints against recorded continuation, no concatenation."""
from __future__ import annotations
import gzip
import pickle
import time
import mujoco
import numpy as np
from .common import OUT, DT, plant, load_data, clone_setup, Measurements, apply, write_json


def main():
    directory=OUT/'closed_loop/L1_paper_scale'
    arrays=np.load(directory/'closed_loop.npz');sched=dict(np.load(directory/'task_schedule.npz'))
    results=[]
    for t in (10.5,17.,25.):
        m=mujoco.MjModel.from_xml_path(str(plant.XML_DEFAULT));m.opt.timestep=DT
        d=load_data(directory/f'checkpoint_{t:g}s_mjdata.pkl.gz',m)
        with gzip.open(directory/f'checkpoint_{t:g}s_controller.pkl.gz','rb') as stream:ctrl=pickle.load(stream)
        setup=clone_setup(m,d);io=Measurements(setup)
        errors=[]
        for j in range(10):
            index=round(t/DT)+j;local=io.local();tau,_=ctrl.step(float(d.time),index,local)
            k=index-8500
            errors.append(dict(qpos=float(np.max(abs(d.qpos-arrays['qpos'][k]))),
                               qvel=float(np.max(abs(d.qvel-arrays['qvel'][k]))),
                               tau=float(np.max(abs(tau.reshape(12)-arrays['tau_applied'][k]))),
                               raw_ft=float(np.max(abs(local['raw_ft']-arrays['raw_ft'][k])))))
            apply(setup,sched,index,tau);mujoco.mj_step(m,d)
        peak={k:max(e[k] for e in errors) for k in errors[0]}
        results.append(dict(checkpoint_s=t,replayed_physics_steps=10,max_errors=peak,passed=max(peak.values())<1e-9))
    write_json(OUT/'own_checkpoint_replay_verification.json',dict(results=results,
        passed=all(r['passed'] for r in results),performance_logs_modified=False,
        purpose='reproducibility diagnostic; main 0-32s run was already continuous without restoring any checkpoint'))


if __name__=='__main__':main()
