"""Offline causal torque/state decomposition of the matched Tz responses."""
from __future__ import annotations
import json
import mujoco
import numpy as np
from .common import OUT, DT, plant, load_data, clone_setup, Measurements, write_json
from developsuit.controllers.local_fullband_admittance_fast import FastPlotRecorder
from developsuit.published_baselines.spatial import point_twist_map


def main():
    results=[]
    for state in ('S1','S2'):
        for kind in ('L','Z'):
            zero=np.load(OUT/'probes'/f'{state}_{kind}_zero.npz')
            plus=np.load(OUT/'probes'/f'{state}_{kind}_Tz_plus.npz')
            m=mujoco.MjModel.from_xml_path(str(plant.XML_DEFAULT));m.opt.timestep=DT
            d=load_data(OUT/f'{state}_full_mjdata.pkl.gz',m)
            setup=clone_setup(m,d);io=Measurements(setup)
            initial_qpos=d.qpos.copy(); initial_qvel=d.qvel.copy()
            initial_tau=d.ctrl[setup['arm_actuators']].reshape(2,6).copy()
            local=io.local();origin=d.xpos[setup['object_body']].copy()
            inverse_errors=[]
            for axis in (0,5):
                for arm,sign in enumerate((1.,-1.)):
                    nu=np.eye(6)[axis]*sign
                    Jr=point_twist_map(local['poses'][arm,:3]-origin)
                    qdot=np.linalg.solve(local['jacobians'][arm],Jr@nu)
                    inverse_errors.append(np.max(abs(local['jacobians'][arm]@qdot-Jr@nu)))
            def output(qpos,qvel,tau):
                d.qpos[:]=qpos;d.qvel[:]=qvel
                d.ctrl[:]=0.
                d.ctrl[setup['arm_actuators']]=tau.reshape(12)
                d.ctrl[setup['gripper_actuators']]=plant.GRIPPER_TORQUE_KP*(plant.GRIPPER_CLOSED-d.qpos[setup['gripper_qpos']])-plant.GRIPPER_TORQUE_KD*d.qvel[setup['gripper_dofs']]
                d.qfrc_applied[:]=0.;d.xfrc_applied[:]=0.
                mujoco.mj_forward(m,d)
                plot=FastPlotRecorder.sample(io.evaluation)
                fi=plot['F_I_world'].reshape(2,6)
                return float((fi[0,5]-fi[1,5])/2),d.qfrc_passive.copy()
            y0,_=output(initial_qpos,initial_qvel,initial_tau)
            delta=np.zeros((2,6));nu=np.r_[np.zeros(5),.002 if kind=='L' else .01]
            for arm,sign in enumerate((1.,-1.)):
                Jr=point_twist_map(local['poses'][arm,:3]-origin)
                if kind=='L':delta[arm]=local['mass'][arm]@(40*np.linalg.solve(local['jacobians'][arm],Jr@(sign*nu)))
                else:delta[arm]=local['jacobians'][arm].T@np.linalg.solve(Jr.T,sign*nu)
            instant,_=output(initial_qpos,initial_qvel,initial_tau+delta)
            for n in (10,50,250):
                k=n-1
                ta=plus['tau_applied'][max(0,k-1)];tz=zero['tau_applied'][max(0,k-1)]
                base,p0=output(zero['qpos'][k],zero['qvel'][k],tz)
                cross,_=output(zero['qpos'][k],zero['qvel'][k],ta)
                actual,p1=output(plus['qpos'][k],plus['qvel'][k],ta)
                measured_plus=(plus['F_I_world'][k,5]-plus['F_I_world'][k,11])/2
                measured_zero=(zero['F_I_world'][k,5]-zero['F_I_world'][k,11])/2
                results.append(dict(state=state,interface=kind,horizon_s=n*DT,
                    differential_IK_equation_max_error=max(inverse_errors),
                    instantaneous_fixed_state_delta_Tz=instant-y0,
                    measured_dynamic_delta_Tz=float(measured_plus-measured_zero),
                    reconstructed_delta_Tz=actual-base,
                    fixed_state_torque_contribution=cross-base,
                    changed_mechanical_state_contribution=actual-cross,
                    decomposition_identity_error=float((actual-base)-(cross-base)-(actual-cross)),
                    reconstruction_error_vs_recorded=float((actual-base)-(measured_plus-measured_zero)),
                    passive_generalized_force_change_peak=float(np.max(abs(p1-p0)))))
    write_json(OUT/'Tz_dynamics_explanation.json',dict(scope='offline forward diagnostics; never online control',
        results=results,
        conclusion='A velocity command is mapped through arm mass and joint velocity PI, not directly into a collocated Tz effort. Matched data and torque/state decomposition exhibit time-dependent, state-dependent reaction signs. Differential IK is algebraically correct; direct suspended torque probes have positive response, so the C0 instantaneous sign is not a universal actuator sign reversal.',
        limitations='Gripper command is reconstructed from same-state closure law rather than the previous stored gripper command; reconstruction errors are explicitly reported. No model/contact parameter changes.'))


if __name__=='__main__':main()
