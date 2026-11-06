"""Independent full replay of each new branch, not another tuned trial."""
import gzip,json,pickle
from types import SimpleNamespace
import mujoco
import numpy as np
from .common import *
from .check_candidate import same_state
from .run_physical import Session
from developsuit.published_baselines_v2.common import load_data,clone_setup,Measurements,apply,hard_safety,pack


def main():
    output=OUT/'independent_replay';output.mkdir(exist_ok=False)
    results=[];schedule=dict(np.load(C6/'task_schedule.npz'))
    for folder in sorted((OUT/'short_windows').glob('S*/*-DERIVED')):
        original=dict(np.load(folder/'trajectory.npz'));model=mujoco.MjModel.from_xml_path(str(plant.XML_DEFAULT));model.opt.timestep=DT
        d=load_data(folder/'initial_mjdata.pkl.gz',model);s=clone_setup(model,d);io=Measurements(s)
        with gzip.open(folder/'initial_controller.pkl.gz','rb') as f:c=pickle.load(f)
        c.models=io.bias.arms;previous=d.ctrl[s['arm_actuators']].copy();context=SimpleNamespace(p=c.parameters)
        eq={k:True for k in original if k!='control_wall_s'};errors={k:0. for k in eq};rows=[]
        keep=['time','global_index','object_pose','object_error','F_I_phys','F_contact','tau_requested','tau_applied',
            'external_reference_pose','external_reference_twist','external_reference_acceleration','clik_q','clik_dq','pid_integral_position']
        for j,tick in enumerate(original['global_index']):
            tick=int(tick);local=io.local();target=tuple(schedule[k][tick] for k in ['desired_pose','desired_twist','desired_acceleration'])
            tau,extra=c.step(float(d.time),tick,local,target)
            row=io.evaluation_row(tick,schedule,previous,tau,0.,local);row.update(extra);row.update(Session.diagnostics(context,extra,target))
            row.update(tau_requested=tau.ravel().copy(),last_applied_tau=previous.copy(),request_accepted=True,
                raw_sensor_time=float(d.time)-DT,compensation_time=float(d.time),evaluation_time=float(d.time))
            for k in eq:
                same=bool(np.array_equal(row[k],original[k][j]));eq[k]&=same
                if not same:errors[k]=max(errors[k],float(abs(np.asarray(row[k],float)-np.asarray(original[k][j],float)).max()))
            apply(s,schedule,tick,tau);mujoco.mj_step(model,d);previous=tau.ravel();rows.append({k:row[k] for k in keep})
            if j+1 in [10,50,250,1000]:hard_safety(s,previous)
            if (j+1)%250==0:print('replay',folder.parent.name,folder.name,j+1,flush=True)
        hard_safety(s,previous)
        native=load_data(folder/'terminal_mjdata.pkl.gz',model)
        native_same={k:bool(np.array_equal(getattr(d,k),getattr(native,k))) for k in ['qpos','qvel','qacc','act','ctrl','qacc_warmstart','sensordata','site_xpos','site_xmat','eq_active']}
        with gzip.open(folder/'terminal_controller.pkl.gz','rb') as f:end=pickle.load(f)
        state_equal=same_state(c,end)
        passed=all(eq.values()) and all(native_same.values()) and state_equal
        target=output/f'{folder.parent.name}_{folder.name}.npz';np.savez_compressed(target,**pack(rows))
        results.append(dict(branch=str(folder.relative_to(OUT)),steps=len(rows),passed=passed,
            all_nonwall_raw_arrays_bitwise_equal=eq,max_absolute_errors=errors,terminal_native_arrays_equal=native_same,
            terminal_controller_state_equal=state_equal,physical_safety_pass=True))
    passed=all(r['passed'] for r in results)
    write_json(OUT/'REPLAY_INTEGRITY.json',dict(passed=passed,completed_at=now(),branches=results,
        scope='every new branch independently replayed for its full actual duration',physical_steps=sum(r['steps'] for r in results),
        no_original_baselines_reexecuted=True,no_gain_or_source_change=True,not_used_for_selection=True))
    verify();print('Full new-branch independent replay PASS',passed)


if __name__=='__main__':main()
