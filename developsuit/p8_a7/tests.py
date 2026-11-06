"""Production mapping and the two isolated REF1 port switches."""
import unittest
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from developsuit.controllers import rbf_v3 as primary,fixed_shape_numerics as numeric
from developsuit.controllers.local_admittance_primitives import compose_local
from developsuit.runtime.local_fullband_runtime import _nominal_eef_references
from developsuit.p8_a6.mapping import corrected_grasp_acceleration
from developsuit.p8_a6.reference import RelativeReference as OriginalReference
from .reference import RelativeReference


class Tests(unittest.TestCase):
    def test_production_mapping_independent_analytic_and_FD(self):
        R=Rotation.from_euler('xyz',[.31,-.27,.43]);p=np.array([.4,-.3,.7]);v=np.array([.2,-.1,.05]);a=np.array([.3,.12,-.2])
        grasps=np.array([[.21,.08,.04],[-.19,-.1,-.02]])
        for c in (np.zeros(3),np.array([.02,-.011,.008])):
            est=SimpleNamespace(object_pose_est=np.r_[p,R.as_quat()[[3,0,1,2]]],payload_COM_est=p+R.apply(c),grasp_transforms=np.c_[grasps,np.tile([1,0,0,0],(2,1))])
            for omega,alpha in ((np.zeros(3),np.zeros(3)),(np.array([.7,-.4,.3]),np.zeros(3)),
                                (np.zeros(3),np.array([.5,.8,-.6])),(np.array([.7,-.4,.3]),np.array([.5,.8,-.6]))):
                ac=a+np.cross(alpha,R.apply(c))+np.cross(omega,np.cross(omega,R.apply(c)))
                vc=v+np.cross(omega,R.apply(c));av=np.r_[ac,alpha];vv=np.r_[vc,omega]
                for arm,g in enumerate(grasps):
                    expected=np.r_[a+np.cross(alpha,R.apply(g))+np.cross(omega,np.cross(omega,R.apply(g))),alpha]
                    result=primary.rigid_grasp_acceleration(est,av,vv,arm)
                    np.testing.assert_allclose(result,expected,atol=2e-15,rtol=0)
                    np.testing.assert_array_equal(result,corrected_grasp_acceleration(est,av,vv,arm))
                    np.testing.assert_array_equal(result,numeric._grasp_acceleration(est,av,vv,arm))
                    def point(t):return p+t*v+.5*t*t*a+Rotation.from_rotvec(t*omega+.5*t*t*alpha).apply(R.apply(g))
                    h=3e-4
                    np.testing.assert_allclose((point(h)-2*point(0)+point(-h))/h**2,result[:3],atol=2e-7,rtol=0)

    def test_real_binding_ordinary_and_fast(self):
        self.assertIs(primary.ReachBandlimitedSelfInertiaV3.local.__globals__['rigid_grasp_acceleration'],primary.rigid_grasp_acceleration)
        self.assertIs(numeric.FixedShapePrimary.local.__globals__['rigid_grasp_acceleration'],numeric._grasp_acceleration)
        self.assertIs(numeric._grasp_acceleration.__code__,primary.rigid_grasp_acceleration.__code__)
        from developsuit.runtime.local_fullband_plant import _v3_controller
        self.assertIs(_v3_controller().local.__func__,primary.ReachBandlimitedSelfInertiaV3.local)

    def fixture(self):
        g=np.array([[.2,.1,.03,1.,0,0,0],[-.2,-.1,-.02,1,0,0,0]])
        p=np.r_[.2,.3,.7,Rotation.from_euler('xyz',[.2,-.1,.3]).as_quat()[[3,0,1,2]]]
        twist=np.array([.1,-.2,.3,.2,-.1,.4]);acc=np.array([.3,.1,-.2,-.1,.3,.2])
        poses,vel,ac=_nominal_eef_references(p,twist,acc,g)
        x=np.array([.0001,-.0002,.0003,.001,-.002,.0005])
        nodes=[SimpleNamespace(x=s*x,v=s*3*x,acceleration=s*12*x) for s in (1.,-.7)]
        actual=poses.copy()
        actual[1,:3]+=np.array([1e-5,-2e-5,3e-6])
        args=(0,poses,vel,nodes,actual,vel,Rotation.from_quat(p[[4,5,6,3]]).as_matrix(),twist[3:],acc[3:])
        return g,np.array([.02,0,.008]),args,(poses,vel,ac,args[-3],args[-2],args[-1])

    def test_FULL_preserves_A6_packet_and_prediction(self):
        g,c,args,sample=self.fixture();old=OriginalReference(g,c);new=RelativeReference(g,c)
        old.receive(*args);new.receive(*args)
        for tick in (0,1,9):
            a=old.sample(tick,*sample);b=new.sample(tick,*sample)
            for key in a:np.testing.assert_array_equal(a[key],b[key])

    def test_ZERO_reference_blocks_nonzero_history(self):
        g,c,args,sample=self.fixture();r=RelativeReference(g,c,use_force_driven_relative_reference=False)
        r.ref=np.ones((3,6))*123.;r.receive(*args)
        self.assertGreater(np.max(abs(r.packet['raw_ref'])),0)
        for tick in (0,3,9):
            z=r.sample(tick,*sample)
            np.testing.assert_array_equal(z['relative_reference_jet'],np.zeros((3,6)))
            np.testing.assert_array_equal(z['relative_error_jet'],-z['relative_actual_jet'])
            self.assertGreater(np.max(abs(z['relative_feedback'])),0)

    def test_FF_and_negative_control(self):
        g,c,args,sample=self.fixture()
        for force in (False,True):
            r=RelativeReference(g,c,use_force_driven_relative_reference=force,use_actual_relative_error_feedback=False);r.receive(*args)
            for tick in (0,5,9):
                z=r.sample(tick,*sample);np.testing.assert_array_equal(z['relative_feedback'],np.zeros(6))
                np.testing.assert_array_equal(z['relative_command'],z['relative_reference_jet'][2])
                np.testing.assert_allclose(z['correction'].sum(axis=0),0,atol=1e-14)
                if not force:
                    np.testing.assert_array_equal(z['correction'],np.zeros((2,6)))
                    np.testing.assert_array_equal(z['preprojection_correction'],np.zeros((2,6)))
            with self.assertRaises(RuntimeError):r.sample(10,*sample)


def run_tests():
    r=unittest.TestResult();unittest.defaultTestLoader.loadTestsFromTestCase(Tests).run(r)
    return dict(passed=r.wasSuccessful(),tests=r.testsRun,failures=[str(v) for v in r.failures],errors=[str(v) for v in r.errors],physical_steps=0)

if __name__=='__main__':
    r=run_tests();print(r)
    if not r['passed']:raise SystemExit(1)
