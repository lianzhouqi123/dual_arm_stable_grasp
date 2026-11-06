"""Ten actual deterministic MuJoCo replay steps for every completed branch."""
import gzip,json,pickle
import mujoco
import numpy as np
from .common import *
from developsuit.published_baselines_v2.common import load_data,clone_setup,Measurements,apply,pack,hard_safety


def main():
    results=[];schedule=dict(np.load(OUT/'task_schedule.npz'))
    for folder in sorted((OUT/'short_windows').glob('S*/C*')):
        z=dict(np.load(folder/'trajectory.npz'));model=mujoco.MjModel.from_xml_path(str(plant.XML_DEFAULT));model.opt.timestep=DT
        data=load_data(folder/'initial_mjdata.pkl.gz',model);s=clone_setup(model,data)
        io=Measurements(s)
        with gzip.open(folder/'initial_controller.pkl.gz','rb') as f:c=pickle.load(f)
        c.models=io.bias.arms;previous=data.ctrl[s['arm_actuators']].copy();rows=[]
        equal={k:True for k in z if k!='control_wall_s'};errors={k:0. for k in equal}
        for j in range(min(10,len(z['time']))):
            tick=int(z['global_index'][j]);local=io.local()
            target=tuple(schedule[k][tick] for k in ['desired_pose','desired_twist','desired_acceleration'])
            tau,extra=c.step(float(data.time),tick,local,target)
            row=io.evaluation_row(tick,schedule,previous,tau,0.,local);row.update(extra)
            row.update(tau_requested=tau.ravel().copy(),last_applied_tau=previous.copy(),request_accepted=True,
                raw_sensor_time=float(data.time)-DT,compensation_time=float(data.time),evaluation_time=float(data.time))
            for k in equal:
                same=np.array_equal(row[k],z[k][j]);equal[k]&=same
                if not same:errors[k]=max(errors[k],float(abs(np.asarray(row[k],float)-np.asarray(z[k][j],float)).max()))
            apply(s,schedule,tick,tau);mujoco.mj_step(model,data);previous=tau.ravel();rows.append(row)
        hard_safety(s,previous)
        np.savez_compressed(folder/'independent_initial10ms_replay.npz',**pack(rows))
        result=dict(branch=str(folder.relative_to(OUT)),steps=len(rows),passed=all(equal.values()),all_nonwall_arrays_bitwise_equal=equal,max_absolute_errors=errors)
        results.append(result);print(result['branch'],result['passed'],flush=True)
    assert all(r['passed'] for r in results),[(r['branch'],r['max_absolute_errors']) for r in results if not r['passed']]
    write_json(OUT/'REPLAY_INTEGRITY.json',dict(passed=True,branches=results,scope='7 independent10ms native+own-controller initial replays; not a1s or full-task replay',
        controller_or_parameter_changes=False,metrics_never_fed_back=True))
    verify()


if __name__=='__main__':main()
