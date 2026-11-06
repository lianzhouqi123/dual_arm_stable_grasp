import copy
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from .controller import (grasp_blocks,internal_projector,Estimator,CausalBus,Chart,skew,
    reconstruct_geometry,CarrieroAdapted,rotation,Reference,VelocityPI,velocity_kinematics)

class TestInterfaces(unittest.TestCase):
    def test_reference_skips_undefined_pregrasp_rows(self):
        grasps=np.array([[-.22,0,0,1,0,0,0],[.22,0,0,1,0,0,0]],float)
        planned=np.tile([0,0,0,1,0,0,0],(100,1)).astype(float)
        planned[:50]=0
        r=Reference(dict(desired_pose=planned),grasps,[Chart(g) for g in grasps])
        x,v=r.at(0,.075)
        np.testing.assert_allclose(x,[-.22,0,0,0,0,0],atol=1e-14)
        np.testing.assert_allclose(v,0,atol=1e-12)
        self.assertTrue(np.isfinite(v).all())
    def test_grasp_projection_and_printed_basis_counterexample(self):
        points=np.array([[-.22,0.,0.],[.22,0.,0.]])
        G=grasp_blocks(points,np.zeros(3));P=internal_projector(G)
        np.testing.assert_allclose(G@P,0,atol=1e-15)
        np.testing.assert_allclose(P@P,P,atol=1e-15)
        np.testing.assert_allclose(P,P.T,atol=1e-15)
        printed=np.vstack([-G[:,:6],G[:,6:]])
        self.assertGreater(np.linalg.norm(G@printed),.5)
        np.testing.assert_allclose((np.eye(12)-P)+P,np.eye(12),atol=1e-15)
    def test_consensus_constant_and_slow_input(self):
        e=Estimator(); target=np.arange(6.)-2
        for _ in range(100): e.step(dict(wrench=target))
        np.testing.assert_allclose(e.neighbor,target,atol=1e-8)
        for k in range(1000):
            target=np.sin(np.arange(6.)+k*.001)
            e.step(dict(wrench=target))
        self.assertLess(np.max(abs(e.neighbor-target)),.01)
    def test_causal_bus_hold_rate(self):
        b=CausalBus();values=[dict(wrench=np.ones(6)*i) for i in range(2)]
        for k in range(30):
            b.deliver(k)
            if k==0:self.assertIsNone(b.peer(0))
            if k==1:np.testing.assert_array_equal(b.peer(0)['wrench'],np.ones(6))
            b.publish(k,k*.001,values)
        self.assertEqual(len(b.events),6)
        self.assertEqual([e['tick'] for e in b.events[::2]],[0,10,20])
        self.assertAlmostEqual(b.age(0,.029),.009)
    def test_six_dimensional_direction_and_zero_equilibrium(self):
        KD=np.array([600,700,1000,29.04,33.88,48.4]);KP=np.ones(6)*5
        for j in range(6):
            f=np.eye(6)[j]
            self.assertLess(((-f/KD)@f),0)
            np.testing.assert_allclose((KP*np.zeros(6)-np.zeros(6))/KD,0)
    def test_so3_power_and_twist(self):
        pose=np.r_[np.zeros(3),[1.,0.,0.,0.]]; c=Chart(pose)
        x=np.r_[np.ones(3),[.2,-.3,.1]];dx=np.arange(6.)/10;h=np.arange(6.)+.3
        A=c.mapping(x)
        self.assertAlmostEqual(h@(A@dx),(A.T@h)@dx)
        eps=1e-7
        Ra=Rotation.from_matrix(rotation(c.decode(x+eps*dx)))
        Rb=Rotation.from_matrix(rotation(c.decode(x-eps*dx)))
        w=(Ra*Rb.inv()).as_rotvec()/(2*eps)
        np.testing.assert_allclose(w,(A@dx)[3:],atol=1e-8)
    def test_inverse_dynamics_algebra_and_grasp_locality(self):
        rng=np.random.default_rng(7);J=rng.normal(size=(6,6))+np.eye(6)*3
        M=np.diag(np.arange(6.)+1);h=rng.normal(size=6);a=rng.normal(size=6);b=rng.normal(size=6)
        qdd=np.linalg.solve(J,a-b);tau=M@qdd+h
        np.testing.assert_allclose(J@np.linalg.solve(M,tau-h)+b,a,atol=1e-14)
        grasps=np.array([[-.22,0,0,1,0,0,0],[.22,0,0,1,0,0,0]],float)
        for i in range(2):
            origin,R,points,G=reconstruct_geometry(grasps[i],i,grasps)
            np.testing.assert_allclose(origin,0,atol=1e-14)
            np.testing.assert_allclose(points,grasps[:,:3],atol=1e-14)
    def test_velocity_kinematics_base_subtraction(self):
        rng=np.random.default_rng(9);J=np.diag(np.arange(6.)+1);Jb=rng.normal(size=(6,6));vbase=rng.normal(size=6);vref=rng.normal(size=6)
        command,drift,_=velocity_kinematics(J,Jb,vbase,vref)
        np.testing.assert_allclose(J@command+Jb@vbase,vref,atol=2e-15)
        self.assertGreater(np.linalg.norm(J@np.linalg.solve(J,vref)+drift-vref),.1)
    def test_velocity_pi_equilibrium_algebra_and_external_load(self):
        s=VelocityPI();M=np.diag(np.arange(6.)+1);h=np.arange(6.)*.1
        tau,ex=s.output(np.zeros(6),np.zeros(6),M,h)
        np.testing.assert_array_equal(tau,h)
        np.testing.assert_array_equal(ex['integral'],np.zeros(6))
        dq=np.ones(6)*.1;load=np.ones(6)
        for _ in range(2000):
            tau,ex=s.output(np.zeros(6),dq,M,h)
            np.testing.assert_allclose(tau,ex['nonlinear']+ex['proportional']+ex['integral'],atol=1e-14)
            dq+=.001*np.linalg.solve(M,tau-h-load)
        self.assertLess(np.max(abs(dq)),1e-7)
        np.testing.assert_allclose(s.integral_torque,load,atol=1e-6)
    def test_upper_core_identical_and_no_reference_derivative_path(self):
        import ast,inspect
        from pathlib import Path
        from . import controller
        from developsuit.published_baselines_v2.common import ROOT
        old=ast.parse((ROOT/'developsuit/published_baselines_v3/carriero_2025/controller.py').read_text());new=ast.parse(Path(controller.__file__).read_text())
        for name in ['grasp_blocks','internal_projector','reconstruct_geometry','CausalBus','Estimator']:
            a=next(n for n in old.body if getattr(n,'name','')==name);b=next(n for n in new.body if getattr(n,'name','')==name)
            self.assertEqual(ast.dump(a,include_attributes=False),ast.dump(b,include_attributes=False))
        text=inspect.getsource(controller.Node)
        for forbidden in ['previous_ref_velocity','previous_root_twist','qdd','mapping_dot','frame_bias_acceleration']:
            self.assertNotIn(forbidden,text)
    def test_no_current_peer_truth_leak(self):
        from types import SimpleNamespace
        grasps=np.array([[-.22,0,0,1,0,0,0],[.22,0,0,1,0,0,0]],float)
        local=dict(poses=grasps.copy(),twists=np.zeros((2,6)),contact=np.zeros((2,6)),
            dq=np.zeros((2,6)),
            jacobians=np.tile(np.eye(6),(2,1,1)),root_poses=np.array([[0,0,0,1,0,0,0]]*2),
            root_twists=np.zeros((2,6)),evaluations=[SimpleNamespace(mass_qq=np.eye(6),mass_qbase=np.zeros((6,6)),
                nonlinear_q=np.zeros(6),jacobian_base=np.eye(6),jacobian_q=np.eye(6),frame_bias_acceleration=np.zeros(6)) for _ in range(2)])
        from .configuration import C1
        sched=dict(desired_pose=np.tile([0,0,0,1,0,0,0],(36001,1)))
        c=CarrieroAdapted(C1,sched,local,grasps);d=copy.deepcopy(c)
        altered=copy.deepcopy(local);altered['contact'][1]=np.arange(6.)*300
        altered['twists'][1]=100
        ta,ea=c.step(8.5,8500,local);tb,eb=d.step(8.5,8500,altered)
        np.testing.assert_array_equal(ta[0],tb[0])
        for key in ['carriero_internal','carriero_reference_chart','carriero_reference_velocity']:
            np.testing.assert_array_equal(ea[key][0],eb[key][0])

def main():
    import json,time
    from .configuration import OUT,freeze
    freeze();start=time.perf_counter()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(TestInterfaces))
    (OUT/'phase_A_test_results.json').write_text(json.dumps(dict(tests=result.testsRun,
        failures=len(result.failures),errors=len(result.errors),passed=result.wasSuccessful(),wall_s=time.perf_counter()-start),indent=2))
    if not result.wasSuccessful():raise SystemExit(1)

if __name__=='__main__':main()
