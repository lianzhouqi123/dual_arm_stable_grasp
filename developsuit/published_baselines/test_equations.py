"""Independent Phase B checks, including expected source counterexamples.

Run in mujoco_warp_rl with python -m developsuit.published_baselines.test_equations.
Passing these checks does not qualify either baseline for the plant.
"""
from __future__ import annotations
import json
import time
import unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .spatial import (AdaptationBlocked, move_wrench, point_twist_map, chart_map,
                      chart_map_dot, chart_to_pose, pose_to_chart, geometric_to_chart,
                      inverse_velocity)
from .liu.controller import (LiuCorrection, LiuConfig, StiffnessEvidence, equation7,
                             equation9, joint_error_from_wrench, VelocityServo,
                             NominalMotionPlan, stability_margins)
from .zeng.controller import (DistributedObservers, ObserverConfig, grasp_reference,
                              wrench_relations, MechanicalInternalMap, AdaptiveImpedance,
                              ImpedanceConfig, printed_tank_rhs, CrossCoupledReference,
                              NeuralNormController, ZengEquationPipeline)

OUT = Path(__file__).resolve().parents[2]/'results/p7_c0_published_baseline_qualification_v1'
EVIDENCE = {}


class GeometryChecks(unittest.TestCase):
    def test_power_and_reference_point(self):
        rng = np.random.default_rng(70)
        for _ in range(20):
            r, f, v = rng.normal(size=3), rng.normal(size=6), rng.normal(size=6)
            moved = move_wrench(f, r, np.zeros(3))
            self.assertAlmostEqual(moved@v, f@(point_twist_map(r)@v), places=11)
        np.testing.assert_allclose(move_wrench([0, 2, 0, 0, 0, 0], [1, 0, 0], [0, 0, 0]), [0, 2, 0, 0, 0, 2])

    def test_rpy_geometric_rate_finite_difference(self):
        x = np.array([.1, .2, .3, .4, -.5, .7])
        dx = np.array([.2, -.3, .1, -.6, .9, -.2])
        eps = 1e-6
        r0 = Rotation.from_euler('xyz', (x-eps*dx)[3:])
        r1 = Rotation.from_euler('xyz', (x+eps*dx)[3:])
        omega = (r1*r0.inv()).as_rotvec()/(2*eps)
        np.testing.assert_allclose((chart_map(x)@dx)[3:], omega, atol=1e-9)
        np.testing.assert_allclose(chart_map_dot(x, dx),
                                   (chart_map(x+eps*dx)-chart_map(x-eps*dx))/(2*eps), atol=1e-9)
        f = np.array([1., 2., 3., .4, -.5, .6])
        self.assertAlmostEqual((chart_map(x).T@f)@dx, f@(chart_map(x)@dx))

    def test_chart_roundtrip_and_gimbal_gate(self):
        x = np.array([.1, .2, .3, .4, -.5, .7])
        np.testing.assert_allclose(pose_to_chart(chart_to_pose(x)), x, atol=1e-14)
        with self.assertRaises(AdaptationBlocked):
            chart_map(np.r_[np.zeros(4), np.pi/2, 0])

    def test_ik_full_rank_and_singular_rejection(self):
        rng = np.random.default_rng(8)
        J = np.eye(6)+.1*rng.normal(size=(6, 6))
        v = rng.normal(size=6)
        np.testing.assert_allclose(J@inverse_velocity(J, v), v, atol=1e-14)
        J[-1] = J[-2]
        with self.assertRaises(AdaptationBlocked):
            inverse_velocity(J, v)


class LiuChecks(unittest.TestCase):
    def test_zero_error_and_no_global_planner(self):
        self.assertTrue(np.array_equal(equation9(np.zeros(6), np.zeros((1, 6))), np.zeros(6)))
        # Eq.(7) ignores a common global trajectory error, exactly as Remark 1.
        e = np.tile([.1, -.2, .3, .1, .2, -.3], (2, 1))
        np.testing.assert_allclose(equation7(e, np.zeros((2, 6)), np.ones(6)), 0)

    def test_all_six_positive_negative_corrections(self):
        k = np.array([100., 200., 300., 10., 20., 30.])
        for axis in range(6):
            for sign in (-1, 1):
                e = np.zeros((2, 6))
                e[0, axis], e[1, axis] = sign*.001, -sign*.001
                h = equation7(e, np.zeros_like(e), k)
                errors = [joint_error_from_wrench(h[i], np.zeros(6), np.eye(6), k) for i in range(2)]
                u = np.array([equation9(errors[i], [errors[1-i]]) for i in range(2)])
                self.assertLess(float(np.sum(e*u)), 0)
        EVIDENCE['liu_all6_signs'] = '12 signed perturbations dissipate relative displacement'

    def test_printed8_printed10_sign_inconsistency(self):
        # (10): h-href=K*(e_d-e). (8) prints its negative.
        e, ed, K = np.ones(6)*.01, np.zeros(6), np.arange(1, 7.)
        h10, h8 = K*(ed-e), K*(e-ed)
        np.testing.assert_allclose(h10, -h8)
        EVIDENCE['liu_source_sign'] = {'equation8': h8.tolist(), 'equation10': h10.tolist(),
                                       'chosen': 'Eq9 with Eq7/10/11; differential IK'}

    def test_nominal_velocity_and_servo_direction(self):
        servo = VelocityServo()
        M = np.diag([1., 2., 3., 4., 5., 6.])
        dq = np.ones(6)*.1
        tau = servo.output(np.zeros(6), np.zeros(6), dq, M, np.zeros(6))
        self.assertLess(float(tau@dq), 0)
        np.testing.assert_allclose(servo.output(dq, np.zeros(6), dq, M, np.arange(6.)), np.arange(6.))
        with self.assertRaises(AdaptationBlocked):
            servo.output(np.ones(6)*100, np.zeros(6), dq, M, np.zeros(6))

    def test_25hz_update_and_causal_packets(self):
        node = LiuCorrection(StiffnessEvidence(np.ones(6), 'synthetic unit test'))
        node.measure(np.ones(6), np.zeros(6), np.eye(6))
        u = node.update(0., [(0., np.zeros(6))])
        node.measure(-np.ones(6), np.zeros(6), np.eye(6))
        np.testing.assert_array_equal(node.update(.001, [(0., np.zeros(6))]), u)
        self.assertTrue(np.all(node.update(.04, [(.03, np.zeros(6))]) < 0))
        with self.assertRaises(AdaptationBlocked):
            node.update(.08, [(.09, np.zeros(6))])

    def test_delay_free_synthetic_six_dimensional_convergence(self):
        K = np.array([100., 200., 300., 10., 20., 30.])
        e = np.array([[.01]*6, [-.01]*6])
        rows = []
        for tick in range(500):
            h = equation7(e, np.zeros_like(e), K)
            errors = [joint_error_from_wrench(h[i], np.zeros(6), np.eye(6), K) for i in range(2)]
            u = np.array([equation9(errors[i], [errors[1-i]]) for i in range(2)])
            rows.append([tick*.04, np.linalg.norm(e)])
            e += .04*u
        self.assertLess(np.linalg.norm(e), 1e-10)
        EVIDENCE['liu_synthetic_curve'] = rows

    def test_printed_delay_criterion(self):
        margins = stability_margins(2, .05, .5, .2, 1., .112, .011)
        self.assertTrue((margins > 0).all())
        EVIDENCE['liu_eq28_margins'] = margins.tolist()

    def test_no_unqualified_weld_stiffness(self):
        with self.assertRaises(AdaptationBlocked):
            LiuCorrection(StiffnessEvidence(np.ones(6), 'empirical'), plant=True)

    def test_plan_separate_from_correction(self):
        q = np.zeros((3, 2, 6))
        plan = NominalMotionPlan([0., .04, .08], q, q+1, q+2)
        _, dq, h = plan.at(.041)
        np.testing.assert_array_equal(dq, 1.)
        np.testing.assert_array_equal(h, 2.)
        with self.assertRaises(ValueError):
            plan.at(.1)


class ZengChecks(unittest.TestCase):
    def test_stiffness_update_absolute_product(self):
        x = np.r_[.1, np.zeros(5)]
        pos = printed_tank_rhs(x, np.zeros(6), np.ones(6), np.ones(6)*300, 2.)
        neg = printed_tank_rhs(x, np.zeros(6), -np.ones(6), np.ones(6)*300, 2.)
        np.testing.assert_allclose(pos['kdot'], neg['kdot'])
        self.assertGreater(pos['kdot'][0], 0.)

    def test_storage_derivative_matches_supply_minus_dissipation(self):
        x = np.linspace(.01, .03, 6)
        v = np.linspace(-.02, .02, 6)
        f = np.arange(6.)
        p = ImpedanceConfig()
        K = np.ones(6)*300
        z = printed_tank_rhs(x, v, f, K, 2., p)
        dv = (f-z['damping']*v-K*x)/np.asarray(p.mass)
        storage_dot = np.dot(np.asarray(p.mass)*v, dv)+np.dot(K*x, v)+.5*np.dot(x*x, z['kdot'])+z['tank_rate']
        np.testing.assert_allclose(storage_dot, v@f-(1-p.mu)*z['dissipation'], atol=1e-13)

    def test_neural_internal_feedforward_no_duplicate_payload(self):
        c = NeuralNormController()
        f = np.arange(6.)*.1
        J = np.diag(np.arange(1., 7.))
        out = c.step(0., *[np.zeros(6)]*4, J, J, f)
        np.testing.assert_allclose(out['torque'], J.T@f)

    def test_information_propagation_no_follower_pinning(self):
        obs = DistributedObservers()
        src = dict(actual=np.r_[.1, np.zeros(5)], x=np.r_[.1, np.zeros(5)], v=np.zeros(6), a=np.zeros(6))
        local = np.zeros((2, 6))
        first = obs.step(local, local, src)
        self.assertEqual(first['x'][1, 0], 0.)
        self.assertGreater(first['x'][0, 0], 0.)
        second = obs.step(local, local, src)
        self.assertGreater(second['x'][1, 0], 0.)
        self.assertEqual(obs.b.tolist(), [1., 0.])

    def test_observer_zero_error_and_finite_integration(self):
        obs = DistributedObservers()
        src = {k: np.zeros(6) for k in ('actual', 'x', 'v', 'a')}
        for _ in range(100):
            result = obs.step(np.zeros((2, 6)), np.zeros((2, 6)), src)
        np.testing.assert_array_equal(result['actual'], 0.)
        np.testing.assert_array_equal(result['x'], 0.)

    def test_printed_actual_observer_stationary_counterexample(self):
        # Static EE -> k1=0 in (18), independent of adaptive k3.
        obs = DistributedObservers()
        obs.actual[:] = .1
        src = {k: np.zeros(6) for k in ('actual', 'x', 'v', 'a')}
        res = obs.step(np.zeros((2, 6)), np.zeros((2, 6)), src)
        np.testing.assert_array_equal(res['k1'], 0.)
        self.assertGreater(res['actual'][0, 0], 0.)
        EVIDENCE['zeng_stationary_observer'] = 'k1r=0: root error obeys e_dot=-0.2e; no strict finite-time reaching from nonzero error'

    def test_rigid_offset_reference_with_rotating_object(self):
        # Known local transform, rotating desired reference; translation must
        # include omega cross radius and centripetal acceleration.
        eef = chart_to_pose([.2, 0, 0, 0, 0, 0])
        ref = grasp_reference(eef, np.zeros(6), np.zeros(6), np.r_[np.zeros(5), 2.], np.zeros(6))
        np.testing.assert_allclose(ref['dx'][:3], [0., .4, 0.], atol=1e-13)
        np.testing.assert_allclose(ref['ddx'][:3], [-.8, 0., 0.], atol=1e-13)

    def test_operation_internal_moments_sum(self):
        f = np.array([[0., 0., 2., 0, 0, 0], [0., 0., 3., 0, 0, 0]])
        r = np.array([[-.2, 0, 0], [.2, 0, 0]])
        z = wrench_relations(f, r, [.5, .5])
        np.testing.assert_allclose(z['internal'].sum(axis=0), 0., atol=1e-14)
        np.testing.assert_allclose(z['operation'].sum(axis=0), [0, 0, 5, 0, -.2, 0], atol=1e-14)

    def test_mechanical_map_not_projected_physical_internal(self):
        with self.assertRaises(AdaptationBlocked):
            MechanicalInternalMap(plant=True)
        m = MechanicalInternalMap(np.eye(6), provenance='synthetic only')
        np.testing.assert_allclose(m.evaluate(np.arange(6.), np.eye(6)), np.arange(6.))

    def test_impedance_all6_signs_and_static_equilibrium(self):
        for axis in range(6):
            for sign in (-1., 1.):
                imp = AdaptiveImpedance()
                f = np.zeros(6)
                f[axis] = sign
                z = imp.step(f, np.zeros(6), np.zeros(6))
                self.assertGreater(z['delta'][axis]*sign, 0.)
                # x_c=xhat_ed-delta, correction relieves robot-on-object force.
                self.assertLess(-z['delta'][axis]*sign, 0.)
        imp = AdaptiveImpedance()
        z = imp.step(np.zeros(6), np.zeros(6), np.zeros(6))
        np.testing.assert_array_equal(z['delta'], 0.)
        self.assertEqual(z['tank'], 2.)

    def test_printed_tank_floor_counterexample(self):
        p = ImpedanceConfig(mass=(1.,)*6, stiffness_initial=(1.,)*6, gamma_force=1.)
        x = np.r_[1., np.zeros(5)]
        v = np.r_[np.sqrt(.5), np.zeros(5)]  # B=2 -> dissipation = 1
        f = np.r_[1.6, np.zeros(5)]          # injection = 0.8, p = -0.2
        z = printed_tank_rhs(x, v, f, np.ones(6), 1., p)
        self.assertLess(z['tank_rate'], 0.)
        self.assertTrue(z['delta2'][0])
        EVIDENCE['zeng_printed_tank_counterexample'] = dict(dissipation=1., injection=.8, mu=.6,
                                                          power=float(z['p'][0]), rate=z['tank_rate'],
                                                          h_next_literal_euler=1.+.001*z['tank_rate'])

    def test_discrete_tank_budget_lower_upper_and_permission(self):
        rng = np.random.default_rng(40)
        imp = AdaptiveImpedance()
        rows = []
        for i in range(2000):
            f = rng.normal(size=6)*50
            x = rng.normal(size=6)*.2
            v = rng.normal(size=6)*.1 if i > 700 else np.zeros(6)
            z = imp.step(f, x, v)
            self.assertGreaterEqual(z['tank'], 1.-1e-14)
            self.assertLessEqual(z['tank'], 10.+1e-14)
            rows.append([i*.001, z['tank'], z['budget_scale']])
        imp.energy = 1.
        before = imp.k.copy()
        z = imp.step(np.ones(6)*1000, np.ones(6), np.zeros(6))
        np.testing.assert_allclose(imp.k, before)
        self.assertEqual(z['budget_scale'], 1.)  # original delta2 already forbids this case
        imp.energy = 10.
        z = imp.step(np.zeros(6), np.zeros(6), np.ones(6)*100)
        self.assertEqual(z['tank'], 10.)
        self.assertGreater(z['discarded_energy'], 0.)
        EVIDENCE['zeng_tank_curve'] = rows

    def test_neural_single_norm_feedback_and_equilibrium(self):
        c = NeuralNormController()
        z = c.step(0., np.zeros(6), np.ones(6)*.1, np.zeros(6), np.zeros(6), np.eye(6), np.eye(6), np.zeros(6))
        self.assertLess(float(z['torque']@z['z']), 0.)
        self.assertEqual(z['bases'].shape, (2401,))
        self.assertTrue(np.isscalar(z['theta']))
        c = NeuralNormController()
        eq = c.step(0., *[np.zeros(6)]*4, np.eye(6), np.eye(6), np.zeros(6))
        np.testing.assert_array_equal(eq['torque'], 0.)
        self.assertAlmostEqual(eq['theta_dot'], -.2)

    def test_joint_acceleration_derivative_and_cross_coupling(self):
        c = CrossCoupledReference()
        J = np.diag(np.arange(1., 7.))
        Jdot = np.eye(6)*.1
        corr = dict(x=np.zeros(6), dx=np.ones(6), ddx=np.ones(6)*.2)
        out = c.step(np.zeros(6), np.ones(6), corr, np.zeros(6), [], J, Jdot)
        np.testing.assert_allclose(J@out['rho_ddot']+Jdot@out['rho_dot'], .2)

    def test_complete_equation_pipeline_zero_equilibrium(self):
        material = MechanicalInternalMap(np.eye(6), provenance='synthetic only')
        pipe = ZengEquationPipeline(material)
        poses = np.array([chart_to_pose(np.zeros(6))]*2)
        src = {k: np.zeros(6) for k in ('actual', 'x', 'v', 'a')}
        out = pipe.step(0., poses, np.zeros((2, 6)), src, np.zeros((2, 6)), np.zeros((2, 6)),
                        np.array([np.eye(6)]*2), np.zeros((2, 6, 6)), np.zeros((2, 6)),
                        np.array([np.eye(6)]*2), np.zeros((2, 6)))
        for o in out['outputs']:
            np.testing.assert_array_equal(o['torque'], 0.)
        with self.assertRaises(AdaptationBlocked):
            ZengEquationPipeline(material, plant=True)


class JSONResult(unittest.TextTestResult):
    def startTest(self, test):
        self._start = time.perf_counter()
        super().startTest(test)

    def addSuccess(self, test):
        super().addSuccess(test)
        self.entries.append(dict(test=test.id(), passed=True, wall_s=time.perf_counter()-self._start))

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.entries.append(dict(test=test.id(), passed=False, error=self._exc_info_to_string(err, test)))

    def addError(self, test, err):
        super().addError(test, err)
        self.entries.append(dict(test=test.id(), passed=False, error=self._exc_info_to_string(err, test)))

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.entries = []


def main():
    suite = unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__, fromlist=['']))
    result = unittest.TextTestRunner(verbosity=2, resultclass=JSONResult).run(suite)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'phase_b_results.json').write_text(json.dumps(dict(passed=result.wasSuccessful(), tests=result.entries,
                     evidence=EVIDENCE, baseline_qualification='BLOCKED_PHYSICAL_ASSUMPTIONS'), indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    curve = np.asarray(EVIDENCE.get('liu_synthetic_curve', []))
    if len(curve):
        axes[0].semilogy(curve[:, 0], curve[:, 1])
    axes[0].set(title='Liu: synthetic 6D relative error', xlabel='Time (s)', ylabel='Norm (mixed chart units)')
    curve = np.asarray(EVIDENCE.get('zeng_tank_curve', []))
    if len(curve):
        axes[1].plot(curve[:, 0], curve[:, 1])
    for y in (1, 10):
        axes[1].axhline(y, linestyle='--', color='gray')
    axes[1].set(title='Zeng: adapted discrete tank test', xlabel='Time (s)', ylabel='Virtual stored energy')
    fig.tight_layout()
    fig.savefig(OUT/'phase_b_math.png', dpi=150)
    plt.close(fig)
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == '__main__':
    main()
