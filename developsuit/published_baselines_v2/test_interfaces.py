"""Focused V2 checks: causality, coordinates, servo and unmodified equations."""
import copy
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from .communication import CausalBus
from .zeng import LocalChart, PhysicalNeuralNorm, LocalObservers, ObserverWarmup, ZengAdapted
from .configuration import ZENG, LIU
from .common import OUT, write_json
from developsuit.published_baselines.liu.controller import joint_error_from_wrench, equation9


class Checks(unittest.TestCase):
    def test_communication_cadence_delay_and_immutability(self):
        b = CausalBus()
        for tick in range(101):
            b.receive(tick)
            b.publish(tick, tick*.001, [dict(x=np.ones(6)*tick), dict(x=-np.ones(6)*tick)])
            p = b.peer(0)
            if p is not None:
                self.assertLessEqual(p['tick'], tick-1)
                with self.assertRaises(ValueError): p['x'][0] = 0
        self.assertEqual(len(b.events), 22)
        self.assertTrue(all(e['arrival_tick'] == e['tick']+1 for e in b.events))

    def test_so3_chart_at_original_grasp_gimbal_configuration(self):
        anchor = Rotation.from_euler('y', -np.pi/2).as_matrix()
        chart = LocalChart(anchor)
        x = np.array([.1, -.2, .3, .03, -.04, .05])
        pose = chart.decode(x)
        np.testing.assert_allclose(chart.encode(pose), x, atol=1e-14)
        dx = np.array([.1, .1, .1, -.3, .5, .2])
        h = 1e-6
        r1, r0 = Rotation.from_quat(chart.decode(x+h*dx)[[4,5,6,3]]), Rotation.from_quat(chart.decode(x-h*dx)[[4,5,6,3]])
        omega = (r1*r0.inv()).as_rotvec()/(2*h)
        np.testing.assert_allclose(chart.mapping(x)@dx, np.r_[dx[:3], omega], atol=1e-9)
        wrench = np.arange(6.)
        self.assertAlmostEqual((chart.mapping(x).T@wrench)@dx, wrench@(chart.mapping(x)@dx))

    def test_second_mobile_base_pi_yaw_uses_local_anchor(self):
        anchor = Rotation.from_euler('z', np.pi).as_matrix()
        chart = LocalChart(anchor)
        x = np.r_[.9, 0., .18, .01, -.01, .002]
        np.testing.assert_allclose(chart.encode(chart.decode(x)), x, atol=1e-14)

    def test_follower_has_no_direct_root_source(self):
        o = LocalObservers(); b = CausalBus(); root = np.ones((4, 6))*.1
        o.advance(np.zeros((2, 6)), root, b)
        np.testing.assert_array_equal(o.state[1], 0)
        b.publish(0, 0., [dict(observer_state=o.state[i]) for i in range(2)])
        b.receive(1)
        state = copy.deepcopy(o)
        a = o.advance(np.zeros((2,6)), root, b)
        state.advance(np.zeros((2,6)), root*100, b)
        np.testing.assert_array_equal(o.state[1], state.state[1])

    def test_neural_eq60_and_eq62_and_nonnegative_exact_leakage(self):
        for config in ZENG:
            c = PhysicalNeuralNorm(config, 0)
            q=np.zeros(6); dq=np.arange(6.)*.001; F=np.arange(6.)*.01
            tau, info=c.step(0., q, dq, q, q, q, q, np.eye(6), np.eye(6), F)
            norm=info['b2']; rho=info['varrho']; z=dq
            expected=F-z*norm/np.sqrt(z@z*norm+rho*rho)-(config['k1']+config['k2']*np.linalg.norm(F))*z
            np.testing.assert_allclose(tau,expected)
            self.assertGreaterEqual(info['theta'],0.)
            self.assertEqual(info['regressor'].shape,(36,))

    def test_fixed_coordinate_map_preserves_power_and_internal_feedforward(self):
        from .coordinate_profile import Z3
        rng=np.random.default_rng(73);raw=rng.normal(size=(6,6));M=raw.T@raw+np.eye(6)*.1
        S=np.linalg.cholesky(M).T;dq=rng.normal(size=6);tau_rho=rng.normal(size=6)
        self.assertAlmostEqual((S.T@tau_rho)@dq,tau_rho@(S@dq))
        J=rng.normal(size=(6,6));F=rng.normal(size=6)
        c=PhysicalNeuralNorm(Z3,0,S);zero=np.zeros(6)
        tau,info=c.step(0.,zero,zero,zero,zero,zero,zero,J,J,F)
        np.testing.assert_allclose(tau,J.T@F,atol=1e-13)

    def test_virtual_stiffness_distributed_law_six_axes(self):
        K=np.array(LIU[0]['Kv'])
        for axis in range(6):
            h=np.eye(6)[axis]
            e=joint_error_from_wrench(h,np.zeros(6),np.eye(6),K)
            u=equation9(e,[-e])
            self.assertGreater(u[axis],0.)
            self.assertGreater(np.linalg.norm(equation9(e,[-e])-equation9(e,[np.zeros(6)])),0.)

    def test_full_zeng_torque_ignores_uncommunicated_peer_and_follower_root_truth(self):
        warm=ObserverWarmup();warm.observers.seeded=[True,True]
        poses=np.array([[-.22,0,0,1,0,0,0],[.22,0,0,1,0,0,0]])
        warm.bus.latest=[dict(observer_state=np.zeros((4,6)),F_reference=np.zeros(6),reference_point=np.zeros(3),
            corrected=poses[1,:3].tolist()+[0,0,0],desired=poses[1,:3].tolist()+[0,0,0],tick=8490,stamp=8.49),
            dict(observer_state=np.zeros((4,6)),F_reference=np.zeros(6),reference_point=np.zeros(3),
            corrected=poses[0,:3].tolist()+[0,0,0],desired=poses[0,:3].tolist()+[0,0,0],tick=8490,stamp=8.49)]
        for p in warm.bus.latest:
            for k in ('corrected','desired'):p[k]=np.array(p[k])
        sched=dict(desired_pose=np.tile([0,0,0,1,0,0,0],(8501,1)),desired_twist=np.zeros((8501,6)),
                   desired_acceleration=np.zeros((8501,6)),phase_id=np.full(8501,3))
        local=dict(poses=poses,twists=np.zeros((2,6)),q=np.zeros((2,6)),dq=np.zeros((2,6)),
            jacobians=np.array([np.eye(6)]*2),root_poses=poses.copy(),root_twists=np.zeros((2,6)),contact=np.zeros((2,6)))
        c=ZengAdapted(ZENG[0],sched,local,np.array([0,0,0,1,0,0,0]),warm)
        a,b,d=copy.deepcopy(c),copy.deepcopy(c),copy.deepcopy(c)
        t0,_=a.step(8.5,8500,local,np.array([0,0,0,1,0,0,0]))
        altered=copy.deepcopy(local);altered['contact'][1]=20.;altered['poses'][1,0]+=.03
        t1,_=b.step(8.5,8500,altered,np.array([0,0,0,1,0,0,0]))
        np.testing.assert_array_equal(t0[0],t1[0])
        changed_root=np.array([.2,.1,0,1,0,0,0])
        t2,_=d.step(8.5,8500,local,changed_root)
        np.testing.assert_array_equal(t0[1],t2[1])


def main():
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Checks))
    write_json(OUT/'v2_interface_tests.json',dict(tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),passed=result.wasSuccessful()))
    raise SystemExit(0 if result.wasSuccessful() else 1)

if __name__=='__main__':main()
