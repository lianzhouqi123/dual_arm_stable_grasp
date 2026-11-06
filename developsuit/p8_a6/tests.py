"""Necessary deterministic tests, without plant integration."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from developsuit.runtime.local_fullband_runtime import _nominal_eef_references
from developsuit.controllers.rbf_v3 import desired_common_acceleration
from developsuit.controllers.local_admittance_primitives import compose_local
from developsuit.p8_a5.kinematics import motion_jets
from .mapping import mapping_tests
from .reference import actual_departure,RelativeReference


class Tests(unittest.TestCase):
    def test_independent_mapping(self):self.assertTrue(mapping_tests()['passed'])

    def test_desired_point_consistency(self):
        pose=np.r_[.4,-.2,.7,Rotation.from_euler('xyz',[.3,-.2,.1]).as_quat()[[3,0,1,2]]]
        v=np.array([.1,-.2,.3,.3,-.1,.4]);a=np.array([-.3,.2,.4,-.2,.4,.1])
        g=np.array([[.2,.1,.01,1,0,0,0],[-.2,-.08,-.02,1,0,0,0]])
        _,_,acc=_nominal_eef_references(pose,v,a,g)
        np.testing.assert_array_equal((acc[0]+acc[1])/np.sqrt(2),desired_common_acceleration(pose,v,a,g))

    def test_reference_SO3_derivatives(self):
        p=np.array([.2,-.3,.6,1.,0,0,0]);w=np.array([.1,-.2,.3,.4,-.2,.1]);a=np.array([-.1,.2,.3,-.3,.1,.2])
        x=np.array([.0002,-.0001,.0003,.002,-.001,.0015]);v=x*4;acc=x*20
        ref=compose_local(p,w,a,x,v,acc)
        def at(t):
            q=Rotation.from_rotvec(t*w[3:]+.5*t*t*a[3:]).as_quat()[[3,0,1,2]]
            return compose_local(np.r_[p[:3]+t*w[:3]+.5*t*t*a[:3],q],w+t*a,a,x+t*v+.5*t*t*acc,v+t*acc,acc)
        h=1e-4;minus=at(-h);plus=at(h)
        np.testing.assert_allclose((plus[0][:3]-minus[0][:3])/(2*h),ref[1][:3],atol=1e-10)
        np.testing.assert_allclose((plus[1]-minus[1])/(2*h),ref[2],atol=1e-8)

    def test_rigid_motion_has_zero_relative_departure(self):
        g=np.array([[.21,.1,.03,1,0,0,0],[-.19,-.08,-.02,1,0,0,0]])
        c=np.array([.02,0,.008]);Rd=Rotation.from_euler('xyz',[.1,-.2,.3])
        Ra=Rotation.from_euler('xyz',[.14,-.15,.25]);pd=np.array([.2,.3,.8]);pa=pd+np.array([.001,-.002,.001])
        vd=np.array([.1,.2,-.1,.2,-.3,.1]);va=vd+np.array([.01,-.02,.01,.03,.02,-.04])
        nposes,nv,_=_nominal_eef_references(np.r_[pd,Rd.as_quat()[[3,0,1,2]]],vd,np.zeros(6),g)
        poses,av,_=_nominal_eef_references(np.r_[pa,Ra.as_quat()[[3,0,1,2]]],va,np.zeros(6),g)
        departures=[]
        for arm in range(2):
            T,_=motion_jets(Rd.as_matrix(),vd[3:],np.zeros(3),g[arm,:3]-c)
            departures.append(actual_departure(poses[arm],av[arm],nposes[arm],nv[arm],T))
        np.testing.assert_allclose(departures[0],departures[1],atol=2e-13)

    def test_REF_common_acceleration_preserved_and_packet_age(self):
        from types import SimpleNamespace
        g=np.array([[.2,.1,0,1,0,0,0],[-.2,-.1,0,1,0,0,0]])
        r=RelativeReference(g,np.array([.02,0,.008]));p=np.array([0.,0.,.5,1,0,0,0])
        poses,v,a=_nominal_eef_references(p,np.zeros(6),np.zeros(6),g)
        x=np.array([.0001,-.0002,.0003,.001,-.002,.003])
        nodes=[SimpleNamespace(x=x*s,v=x*2*s,acceleration=x*8*s) for s in (1,-.7)]
        r.receive(0,poses,v,nodes,poses,v,np.eye(3),np.zeros(3),np.zeros(3))
        for tick in (0,1,9):
            result=r.sample(tick,poses,v,a,np.eye(3),np.zeros(3),np.zeros(3))
            np.testing.assert_allclose(result['correction'].sum(axis=0),0,atol=1e-14)
        with self.assertRaises(RuntimeError):r.sample(10,poses,v,a,np.eye(3),np.zeros(3),np.zeros(3))


def run_tests():
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Tests);r=unittest.TestResult();suite.run(r)
    return dict(passed=r.wasSuccessful(),tests=r.testsRun,failures=[str(x) for x in r.failures],errors=[str(x) for x in r.errors],physical_steps=0)

if __name__=='__main__':
    result=run_tests();print(result)
    if not result['passed']:raise SystemExit(1)
