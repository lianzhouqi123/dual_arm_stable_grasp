"""Small correctness tests; no MuJoCo rollouts or shadow controllers."""
import copy
import unittest
from dataclasses import replace
import numpy as np
from scipy.spatial.transform import Rotation
from developsuit.controllers.local_admittance_primitives import so3_jacobian_and_rate
from developsuit.controllers.common_centered_eef_admittance_v1 import execute_incremental_arm_reference
from .kinematics import (jacobian_jet,motion_jets,to_common,from_common,CommonPredictor,
                         acceleration_to_shared,acceleration_from_shared,skew)


class BasicTests(unittest.TestCase):
    def test_so3_jet(self):
        t=np.array([.001,-.002,.0005]);v=np.array([.02,.01,-.01]);a=np.array([.2,-.4,.3])
        J,Jd,Jdd=jacobian_jet(t,v,a);j,jd=so3_jacobian_and_rate(t,v)
        np.testing.assert_allclose(J,j,atol=1e-12);np.testing.assert_allclose(Jd,jd,atol=2e-10)
        h=1e-4
        plus=jacobian_jet(t+h*v+.5*h*h*a,v+h*a,a)[1]
        minus=jacobian_jet(t-h*v+.5*h*h*a,v-h*a,a)[1]
        np.testing.assert_allclose(Jdd,(plus-minus)/(2*h),atol=1e-9)

    def test_SE3_round_trip(self):
        R=Rotation.from_euler('xyz',[.2,-.1,.3]).as_matrix()
        T,Ti=motion_jets(R,np.array([.2,.1,.4]),np.array([.1,-.3,.2]),np.array([.2,-.15,.01]))
        x=np.array([1e-4,-2e-4,3e-5,.001,-.002,.0005]);v=x*4;a=x*30
        actual=from_common(*to_common(x,v,a,T),Ti)
        for value,target in zip(actual,(x,v,a)):np.testing.assert_allclose(value,target,atol=1e-12)

    def test_moving_frame_derivatives(self):
        x=np.array([1e-4,-2e-4,3e-5,.001,-.002,.0005]);v=x*4;a=x*30
        w=np.array([.2,.1,.4]);alpha=np.array([.1,-.3,.2]);r=np.array([.2,-.15,.01])
        T,_=motion_jets(np.eye(3),w,alpha,r);z,zd,zdd=to_common(x,v,a,T)
        h=1e-4;values=[]
        for s in (-h,h):
            R=Rotation.from_rotvec(w*s+.5*alpha*s*s).as_matrix()
            Ts,_=motion_jets(R,w+alpha*s,alpha,r)
            values.append(to_common(x+s*v+.5*s*s*a,v+s*a,a,Ts)[0])
        np.testing.assert_allclose((values[1]-values[0])/(2*h),zd,atol=1e-8)
        np.testing.assert_allclose((values[1]-2*z+values[0])/h**2,zdd,atol=1e-7)

    def test_common_rigid_increment_is_same_at_two_points(self):
        z=np.array([1e-4,2e-4,-1e-4,.001,.002,-.001]);R=Rotation.from_euler('x',.3).as_matrix()
        for r in (np.array([.2,.1,0.]),np.array([-.2,-.1,0.])):
            T,Ti=motion_jets(R,np.zeros(3),np.zeros(3),r)
            x,v,a=from_common(z,np.zeros(6),np.zeros(6),Ti)
            Q=Rotation.from_rotvec(x[3:]).as_matrix()
            translated=R.T@(x[:3]-(Q-np.eye(3))@(R@r))
            J=jacobian_jet(z[3:],np.zeros(3),np.zeros(3))[0]
            np.testing.assert_allclose(translated,J@z[:3],atol=1e-13)
            np.testing.assert_allclose(to_common(x,v,a,T)[0],z,atol=1e-13)

    def test_shared_C2_reference(self):
        p=CommonPredictor();p.receive(0,np.ones(6)*.001,np.ones(6)*.02,np.ones(6)*.1)
        end=p.sample(10);p.receive(10,np.ones(6)*-.002,np.ones(6)*-.01,np.ones(6)*-.2)
        for before,after in zip(end,p.sample(10)):np.testing.assert_allclose(before,after,atol=1e-12)
        h=1e-4;tick=15.;a=p.sample(tick-h);b=p.sample(tick+h);c=p.sample(tick)
        np.testing.assert_allclose((b[0]-a[0])/(2*h*.001),c[1],atol=1e-7)
        np.testing.assert_allclose((b[1]-a[1])/(2*h*.001),c[2],atol=1e-5)

    def test_acceleration_reference_points(self):
        R=Rotation.from_euler('xyz',[.2,-.1,.3]).as_matrix();p=np.array([.1,.2,.3]);target=np.array([-.1,.4,.6])
        value=np.array([1.,2.,3.,-.2,.3,.1])
        shared=acceleration_to_shared(value,p,R,target)
        np.testing.assert_allclose(acceleration_from_shared(shared,p,R,target),value,atol=1e-14)
        p2=np.array([.3,-.2,.1]);value2=np.r_[value[:3]+np.cross(value[3:],p2-p),value[3:]]
        np.testing.assert_allclose(acceleration_to_shared(value2,p2,R,target),shared,atol=1e-14)

    def test_acceleration_only_execution(self):
        pose=np.array([0.,0.,0.,1.,0.,0.,0.]);other=pose.copy();other[:3]=.001
        result=execute_incremental_arm_reference(pose,np.zeros(6),np.zeros(6),other,np.ones(6),np.arange(6.)/10,
            np.zeros(6),np.eye(6),np.eye(6),np.zeros(6),natural_hz=0.)
        np.testing.assert_array_equal(result['reference_acceleration_correction'],np.arange(6.)/10)

    def test_discrete_10Hz_reaching(self):
        alpha=1-np.exp(-2*np.pi*10*.001)
        self.assertGreater(alpha,1-np.exp(-2*np.pi*3*.001));self.assertAlmostEqual(alpha,.06089863257570738)


def run_tests():
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(BasicTests)
    result=unittest.TestResult();suite.run(result)
    return dict(passed=result.wasSuccessful(),tests=result.testsRun,
        failures=[str(v) for v in result.failures],errors=[str(v) for v in result.errors],physical_steps=0)


if __name__=='__main__':
    result=run_tests();print(result)
    if not result['passed']:raise SystemExit(1)
