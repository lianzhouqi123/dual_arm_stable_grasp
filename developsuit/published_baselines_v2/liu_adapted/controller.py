"""Liu Eq.(9) with explicit VIRTUAL stiffness, causal communication and PI velocity servo."""
from __future__ import annotations
import numpy as np
from ..configuration import SERVO
from ..communication import CausalBus
from ..common import DT, plant
from developsuit.published_baselines.liu.controller import joint_error_from_wrench, equation9, LiuConfig
from developsuit.published_baselines.liu.planning import build_nominal_plan
from developsuit.published_baselines.spatial import move_wrench


class LiuAdapted:
    def __init__(self, candidate, schedule, calibration, local, start_time=8.5):
        self.p = candidate
        self.Kv = np.asarray(candidate['Kv'])
        assert self.Kv.shape == (6,) and np.all(self.Kv > 0)
        self.plan, self.planning_audit = build_nominal_plan(schedule, calibration, local['root_poses'], local['q'])
        self.schedule, self.calibration = schedule, calibration
        self.bus = CausalBus()
        self.correction = np.zeros((2, 6))
        self.torque_integral = np.zeros((2, 6))
        self.start = start_time
        self.initial_q = local['q'].copy()
        self.integrated_command = np.zeros((2, 6))
        self.steps = 0

    def step(self, time, index, local):
        tick = self.steps
        self.bus.receive(tick)
        qplan, vplan, href_nominal = self.plan.at(time)
        nominal_poses = plant._eef_desired_poses(self.schedule['desired_pose'][index], self.calibration['grasps'])
        h, href, xi = [], [], []
        for arm in range(2):
            # Rotate/transport in a common WORLD frame and EEF point FIRST,
            # then apply action/reaction to both measured and desired wrench.
            h.append(-move_wrench(local['contact'][arm], local['poses'][arm, :3], local['poses'][arm, :3]))
            href.append(-move_wrench(-href_nominal[arm], nominal_poses[arm, :3], local['poses'][arm, :3]))
            xi.append(joint_error_from_wrench(h[-1], href[-1], local['jacobians'][arm], self.Kv))
        h, href, xi = np.array(h), np.array(href), np.array(xi)
        self.bus.publish(tick, time, [dict(xi=xi[arm], raw_stamp=time-DT if tick else time) for arm in range(2)])
        ages = np.array([self.bus.age(arm, time) for arm in range(2)])
        neighbor_terms = np.zeros((2, 6))
        if tick % 40 == 0:
            for arm in range(2):
                peer = self.bus.peer(arm)
                if peer is not None:
                    assert 0 <= ages[arm] <= .011
                    neighbor_terms[arm] = LiuConfig().k*LiuConfig().beta*peer['xi']
                    self.correction[arm] = equation9(xi[arm], [peer['xi']])
        command = vplan+self.correction
        velocity_error = command-local['dq']
        self.torque_integral += DT*np.einsum('aij,aj->ai', local['mass'], SERVO['ki']*velocity_error)
        tau = local['bias']+self.torque_integral+np.einsum('aij,aj->ai', local['mass'], SERVO['kv']*velocity_error)
        self.integrated_command += DT*command
        self.steps += 1
        return tau, dict(nominal_q=qplan, nominal_velocity=vplan, nominal_joint_error=qplan-local['q'],
            liu_correction=self.correction.copy(), liu_local_joint_error=xi,
            liu_neighbor_contribution_on_update=neighbor_terms,
            liu_h=h, liu_href=href, liu_h_error=h-href,
            servo_velocity_command=command, servo_velocity_error=velocity_error,
            servo_integral_torque=self.torque_integral.copy(),
            integrated_joint_command=self.initial_q+self.integrated_command,
            communication_age_s=ages, correction_update=bool(tick % 40 == 0),
            torque_limited=np.zeros((2, 6), dtype=bool))
