"""Matched finite-time physical probes in suspended S1/S2 states; Stage A only."""
from __future__ import annotations
import time
import mujoco
import numpy as np
from .common import (OUT, DT, plant, Measurements, load_data, clone_setup, apply,
                     pack, write_json, platform_support, initialize_manifest)
from .configuration import freeze, PROBES, SERVO
from developsuit.published_baselines.spatial import point_twist_map, inverse_velocity


def run_case(state_name, interface, case, sched):
    model = mujoco.MjModel.from_xml_path(str(plant.XML_DEFAULT)); model.opt.timestep = DT
    data = load_data(OUT/f'{state_name}_full_mjdata.pkl.gz', model)
    setup = clone_setup(model, data)
    io = Measurements(setup)
    saved = np.load(OUT/f'{state_name}_mechanical_state.npz')
    replay = {key: float(np.max(abs(getattr(data, key).astype(float)-saved[key].astype(float))))
              for key in ('qpos', 'qvel', 'ctrl', 'qacc_warmstart', 'eq_active', 'sensordata')}
    assert max(replay.values()) == 0
    local = io.local()
    velocity0, q0 = local['dq'].copy(), local['q'].copy()
    holding = saved['previous_tau'].reshape(2, 6).copy()
    torque_integral = holding-local['bias']
    origin = data.xpos[setup['object_body']].copy()
    start = int(round(data.time/DT))
    previous = holding.reshape(12).copy()
    rows, failure = [], None
    axis = 0 if case.startswith('Fx') else 5
    sign = -1 if case.endswith('minus') else 1
    active = not case.startswith('zero')
    last_input = np.zeros(6)
    for tick in range(250):
        before = time.perf_counter()
        index = start+tick
        local = io.local()
        u = min(1., (tick+1)*DT/PROBES['ramp_s'])
        envelope = u**3*(10-15*u+6*u*u)
        signal = np.zeros(6)
        if active:
            amplitudes = PROBES['velocity_increment'] if interface == 'L' else PROBES['torque_wrench_increment']
            signal[axis] = sign*amplitudes[0 if axis == 0 else 1]*envelope
        delta_v, delta_tau = np.zeros((2, 6)), np.zeros((2, 6))
        for arm, direction in enumerate((1., -1.)):
            radius = local['poses'][arm, :3]-origin
            if interface == 'L':
                delta_v[arm] = inverse_velocity(local['jacobians'][arm], point_twist_map(radius)@(direction*signal))
            else:
                wrench_e = np.linalg.solve(point_twist_map(radius).T, direction*signal)
                delta_tau[arm] = local['jacobians'][arm].T@wrench_e
        error = velocity0+delta_v-local['dq']
        torque_integral += np.einsum('aij,aj->ai', local['mass'], SERVO['ki']*error)*DT
        baseline = local['bias']+torque_integral+np.einsum('aij,aj->ai', local['mass'], SERVO['kv']*error)
        tau = baseline+delta_tau
        wall = time.perf_counter()-before
        # Match frozen evaluation phase: fresh scratch observer BEFORE writing
        # the new actuator command; cached control F/T remains one tick old.
        row = io.evaluation_row(index, sched, previous, tau, wall, local)
        try: apply(setup, sched, index, tau)
        except Exception as ex:
            failure = dict(time_s=float(data.time), message=str(ex), proposed_tau=tau.tolist()); break
        row.update(probe_signal=signal, delta_qdot_command=delta_v, delta_tau=delta_tau,
                   background_tau=baseline, servo_velocity_error=error,
                   nominal_velocity=velocity0, nominal_q=q0+(tick*DT)*velocity0,
                   raw_sensor_time=float(data.time)-DT, compensation_time=float(data.time))
        rows.append(row)
        mujoco.mj_step(model, data)
        previous = tau.reshape(12).copy(); last_input = signal
    path = OUT/'probes'/f'{state_name}_{interface}_{case}.npz'; path.parent.mkdir(exist_ok=True)
    arrays = pack(rows); np.savez_compressed(path, **arrays)
    return arrays, dict(state=state_name, interface=interface, case=case, replay_max_errors=replay,
        samples=len(rows), failure=failure, last_time_s=float(data.time),
        physical_execution_background=PROBES['background'], paper_controller_qualification=False)


def main():
    initialize_manifest(); freeze()
    states = __import__('json').loads((OUT/'diagnostic_states_audit.json').read_text())['states']
    for name, info in states.items():
        assert info['support_normal_peak_last100ms_N'] < 1e-6
        assert info['support_normal_impulse_last100ms_Ns'] < 1e-9
        assert all(info['weld_active'])
    sched = dict(np.load(OUT/'diagnostic_task_schedule.npz'))
    audits, responses = [], []
    for state in PROBES['states']:
        for interface in ('L', 'Z'):
            results = {}
            for case in PROBES['cases']:
                results[case], audit = run_case(state, interface, case, sched)
                audits.append(audit)
                print(state, interface, case, audit['samples'], audit['failure'], flush=True)
            zero, repeat = results['zero'], results['zero_repeat']
            assert len(zero['time']) == len(repeat['time']) == 250
            background = max(float(np.max(abs(zero[k]-repeat[k]))) for k in ('qpos', 'qvel', 'F_I_phys', 'tau_applied'))
            for case in PROBES['cases'][2:]:
                z = results[case]
                for n in (10, 50, 250):
                    if len(z['time']) < n: continue
                    fi = z['F_I_phys'][:n]-zero['F_I_phys'][:n]
                    contact = z['F_contact'][:n]-zero['F_contact'][:n]
                    err = z['object_error'][:n]-zero['object_error'][:n]
                    responses.append(dict(state=state, interface=interface, case=case, horizon_s=n*DT,
                        deterministic_background=background, internal_delta_peak_by_axis=np.max(abs(fi), axis=0),
                        internal_Tz_delta_mean=float(np.mean(fi[:, 5]-fi[:, 11])/2),
                        contact_delta_peak_by_axis=np.max(abs(contact), axis=0),
                        payload_error_delta_peak=np.max(abs(err), axis=0),
                        state_delta_norm=float(np.linalg.norm(z['qpos'][n-1]-zero['qpos'][n-1])),
                        measured_response_above_background=bool(np.max(abs(fi)) > max(1e-10, background*100)),
                        support_impulse_Ns=float(np.sum(z['support_normal_impulse_Ns'][:n]))))
    passed = all(a['failure'] is None for a in audits) and all(r['measured_response_above_background'] for r in responses)
    write_json(OUT/'physical_probes_results.json', dict(
        status='A-PHYSICAL-EXECUTION-PASS' if passed else 'A-RESPONSE-UNRESOLVED',
        trials=audits, responses=responses, meaning='local execution response under snapshot-bias PI holding, not independent paper control',
        background='No production Primary is evaluated inside any probe branch; holding bias initialized from Stage A snapshot actuator state only'))


if __name__ == '__main__': main()
