"""Package-only replay, writing to a fresh directory outside sealed inputs."""
import argparse,gzip,json,pickle,sys
from pathlib import Path
from types import SimpleNamespace


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--result-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True);parser.add_argument('--max-steps',type=int)
    args=parser.parse_args();folder=args.result_dir.resolve();out=args.output_dir.resolve()
    assert folder not in out.parents and out!=folder,'Output must be outside sealed input'
    out.mkdir(parents=True,exist_ok=False);sys.path.insert(0,str(folder/'source_final'))
    import mujoco
    import numpy as np
    from developsuit.caccavale_p7_c7.common import DT,plant,write_json
    from developsuit.caccavale_p7_c7.check_candidate import same_state
    from developsuit.caccavale_p7_c7.run_physical import Session
    from developsuit.published_baselines_v2.common import load_data,clone_setup,Measurements,apply,hard_safety
    schedule=dict(np.load(folder/'task_schedule.npz'));details=[]
    for branch in sorted((folder/'short_windows').glob('S*/*-DERIVED')):
        original=dict(np.load(branch/'trajectory.npz'));model=mujoco.MjModel.from_xml_path(str(plant.XML_DEFAULT));model.opt.timestep=DT
        d=load_data(branch/'initial_mjdata.pkl.gz',model);s=clone_setup(model,d);io=Measurements(s)
        with gzip.open(branch/'initial_controller.pkl.gz','rb') as f:c=pickle.load(f)
        c.models=io.bias.arms;previous=d.ctrl[s['arm_actuators']].copy();context=SimpleNamespace(p=c.parameters)
        n=len(original['time']) if args.max_steps is None else min(args.max_steps,len(original['time']))
        keys=[k for k in original if k!='control_wall_s'];matched={k:True for k in keys}
        for j in range(n):
            index=int(original['global_index'][j]);local=io.local()
            target=tuple(schedule[k][index] for k in ['desired_pose','desired_twist','desired_acceleration'])
            tau,extra=c.step(float(d.time),index,local,target)
            row=io.evaluation_row(index,schedule,previous,tau,0.,local);row.update(extra);row.update(Session.diagnostics(context,extra,target))
            row.update(tau_requested=tau.ravel().copy(),last_applied_tau=previous.copy(),request_accepted=True,
                raw_sensor_time=float(d.time)-DT,compensation_time=float(d.time),evaluation_time=float(d.time))
            for k in keys:matched[k]&=bool(np.array_equal(row[k],original[k][j]))
            apply(s,schedule,index,tau);mujoco.mj_step(model,d);previous=tau.ravel().copy()
        hard_safety(s,previous);full=n==len(original['time']);native_equal=None;controller_equal=None
        if full:
            native=load_data(branch/'terminal_mjdata.pkl.gz',model)
            native_equal={k:bool(np.array_equal(getattr(d,k),getattr(native,k))) for k in ['qpos','qvel','qacc','act','ctrl','qacc_warmstart','sensordata','site_xpos','site_xmat','eq_active']}
            with gzip.open(branch/'terminal_controller.pkl.gz','rb') as f:terminal=pickle.load(f)
            controller_equal=same_state(c,terminal)
        passed=all(matched.values()) and (not full or all(native_equal.values()) and controller_equal)
        details.append(dict(branch=str(branch.relative_to(folder)),passed=passed,physical_validation_steps=n,
            full_branch_replayed=full,all_nonwall_arrays_bitwise=matched,terminal_native_equal=native_equal,terminal_controller_equal=controller_equal))
        print(branch.parent.name,branch.name,n,'PASS',passed,flush=True)
    write_json(out/'REPLAY_PACKAGE_RESULT.json',dict(passed=all(r['passed'] for r in details),branches=details,
        physical_validation_steps=sum(r['physical_validation_steps'] for r in details),all_inputs_from_package=True,
        sealed_inputs_not_modified=True,not_a_new_selected_control_trial=True,full_replay=all(r['full_branch_replayed'] for r in details)))


if __name__=='__main__':main()
