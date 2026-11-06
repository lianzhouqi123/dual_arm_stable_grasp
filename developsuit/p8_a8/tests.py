"""Small arithmetic checks for independent multipliers and original recovery."""
import copy
import unittest
from dataclasses import replace
import numpy as np
from developsuit.controllers.local_fullband_admittance_fast import FastFullBandCore
from developsuit.controllers.local_admittance_primitives import HFParameters
from developsuit.p8_a7.tests import Tests as PriorFixtures
from developsuit.p8_a7.reference import RelativeReference
from .control import JointParameters,GainCore,JointReference


class Tests(unittest.TestCase):
    def test_force_identity_and_gamma(self):
        params=HFParameters(np.ones(6));a=FastFullBandCore(params);a.gamma=.37
        b=copy.deepcopy(a);b.__class__=GainCore;b.joint_parameters=JointParameters()
        for tick in range(8):
            r=np.arange(6.)*.01+tick*.003
            x=a.observe(tick,r,True);y=b.observe(tick,r,True)
            for key in x:np.testing.assert_array_equal(x[key],y[key])
            self.assertEqual(b.gamma,.37)

    def test_force_gain_changes_only_force_expression(self):
        params=HFParameters(np.ones(6));a=FastFullBandCore(params);a.gamma=.23
        b=copy.deepcopy(a);b.__class__=GainCore;b.joint_parameters=JointParameters(1.4,.6,1.5)
        r=np.arange(6.)*.01;a.observe(0,r,True);b.observe(0,r,True)
        np.testing.assert_array_equal(a.last['residual'],b.last['residual'])
        np.testing.assert_array_equal(a.low,b.low)
        np.testing.assert_allclose(b.last['force'],a.last['force']*1.4,atol=1e-16)
        self.assertEqual(b.gamma,.23)

    def test_REF1_identity_and_independence(self):
        g,c,args,sample=PriorFixtures().fixture();a=RelativeReference(g,c)
        b=JointReference(g,c,joint_parameters=JointParameters());a.receive(*args);b.receive(*args)
        for tick in (0,4,9):
            x=a.sample(tick,*sample);y=b.sample(tick,*sample)
            for key in x:np.testing.assert_array_equal(x[key],y[key])
        p=JointReference(g,c,joint_parameters=JointParameters(1.4,.6,1.5));p.receive(*args)
        z=p.sample(4,*sample);base=b.sample(4,*sample)
        np.testing.assert_allclose(z['relative_position_feedback'],.6*base['relative_position_feedback'],atol=1e-14)
        np.testing.assert_allclose(z['relative_velocity_feedback'],1.5*base['relative_velocity_feedback'],atol=1e-14)
        np.testing.assert_array_equal(z['relative_reference_jet'],base['relative_reference_jet'])
        np.testing.assert_allclose(z['correction'].sum(axis=0),0,atol=1e-13)
        p.joint_parameters=replace(p.joint_parameters,relative_position_gain_multiplier=1.5)
        np.testing.assert_array_equal(p.sample(4,*sample)['relative_velocity_feedback'],z['relative_velocity_feedback'])
        p.joint_parameters=replace(p.joint_parameters,relative_velocity_gain_multiplier=.6)
        np.testing.assert_allclose(p.sample(4,*sample)['relative_position_feedback'],1.5*base['relative_position_feedback'],atol=1e-14)
        with self.assertRaises(RuntimeError):p.sample(10,*sample)

    def test_positive_parameters(self):
        for value in (0,-1,np.inf,np.nan):
            with self.assertRaises(ValueError):JointParameters(value,1,1)


def run_tests():
    result=unittest.TestResult();unittest.defaultTestLoader.loadTestsFromTestCase(Tests).run(result)
    return dict(passed=result.wasSuccessful(),tests=result.testsRun,failures=[str(x) for x in result.failures],errors=[str(x) for x in result.errors],physics_steps=0)

if __name__=='__main__':
    r=run_tests();print(r)
    if not r['passed']:raise SystemExit(1)
