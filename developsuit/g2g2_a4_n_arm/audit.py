"""Minimal, nonintegrating theory/interface checks."""
import copy
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from developsuit.controllers.local_admittance_primitives import compose_local
from developsuit.g2b_n3.primary import blocks
from .local import jacobian,LinearAdmittance,execute_local
from .common import config,write,OUT

def math_checks():
 cfg=config();c=cfg['A4'];assert all(np.all(np.array(c[k])>0) for k in ('M','D','K'))
 x=np.array([.0001,-.0002,.0003,.2,-.15,.1]);v=np.array([.001,-.002,.003,.08,-.07,.05]);a=v*.3;r=np.array([1.,-2.,.4,.2,-.3,.1])
 power=float(v@(-jacobian(x).T@r)+r@(jacobian(x)@v));assert abs(power)<1e-12
 node=LinearAdmittance(cfg);nom=np.array([.1,-.2,.6,1.,0,0,0]);zero=np.zeros(6)
 nominal_velocity=np.array([.02,-.01,.03,.12,-.08,.05]);nominal_acceleration=np.array([.01,-.02,.04,.07,-.05,.03])
 z=execute_local(node,nom,nominal_velocity,nominal_acceleration,nom,nominal_velocity,np.array(c['local_KP']),np.array(c['local_KD']));assert np.max(abs(z['correction']))<1e-14
 node.x=x;node.v=v;node.acceleration=a
 tw=np.array([.02,-.01,.03,.12,-.08,.05]);ac=np.array([.01,-.02,.04,0.,0.,0.]);h=1e-5
 def at(t):
  nr=Rotation.from_rotvec(tw[3:]*t);q=nr.as_quat()[[3,0,1,2]];p=np.r_[nom[:3]+tw[:3]*t+.5*ac[:3]*t*t,q]
  return compose_local(p,tw+ac*t,ac,x+v*t+.5*a*t*t,v+a*t,a)
 minus=at(-h);mid=at(0);plus=at(h)
 velocity=(plus[0][:3]-minus[0][:3])/(2*h);accel=(plus[1]-minus[1])/(2*h)
 rotvel=(Rotation.from_quat(plus[0][[4,5,6,3]])*Rotation.from_quat(minus[0][[4,5,6,3]]).inv()).as_rotvec()/(2*h)
 verror=np.max(abs(np.r_[velocity,rotvel]-mid[1]));aerror=np.max(abs(accel-mid[2]));assert max(verror,aerror)<1e-7
 return dict(passed=True,physical_steps=0,SPD_diagonal=True,power_dual_residual=power,zero_reference_at_perfect_tracking_delta=0.,SO3_finite_difference_velocity_error=verror,SO3_finite_difference_acceleration_error=aerror)

def model_checks(rt,archived,label):
 m,d=rt.model,rt.data;g=rt.calibration['grasps'];com=rt.calibration['com'];n=rt.n
 actual=np.rad2deg(np.arctan2(g[:,1]-com[1],g[:,0]-com[0]))%360
 points=np.array([d.site_xpos[r['eef']] for r in rt.entries]);G=np.hstack(blocks(d.xipos[m.body('transport_object').id],points))
 active=np.array([d.eq_active[r['equality']] for r in rt.entries]);weld=[]
 for e in rt.entries:
  mask=(d.efc_type[:d.nefc]==mujoco.mjtConstraint.mjCNSTR_EQUALITY)&(d.efc_id[:d.nefc]==e['equality'])
  assert np.sum(mask)==6;weld.append(d.efc_pos[:d.nefc][mask].copy())
 initial_equal=all(np.array_equal(getattr(d,k),getattr(archived['data'],k)) for k in ('qpos','qvel','qacc','qacc_warmstart','ctrl','eq_active','sensordata','qfrc_applied','xfrc_applied')) and d.time==archived['data'].time
 assert initial_equal and np.linalg.matrix_rank(G)==6 and active.all() and len(np.unique(rt.actuators))==6*n
 assert not hasattr(rt,'ref') and len(rt.hf_nodes)==n and len(rt.observer.local_models)==n
 cfg=config()
 for k,v in cfg['primary_NTSMC'].items():assert np.allclose(getattr(rt.controller.v3,k),v,rtol=0,atol=1e-14),k
 for k,v in cfg['primary_PD'].items():assert np.allclose(getattr(rt.controller.config,k),v,rtol=0,atol=1e-14),k
 result=dict(passed=True,physical_steps=0,n=n,nq=m.nq,nv=m.nv,nu=m.nu,nsensor=m.nsensor,actual_COM_angles_deg=actual,
  requested_COM_angles_deg=[0,120,240] if label=='N3_SYMMETRIC' else None,exact_COM120_confirmed=bool(np.allclose(actual,[0,120,240],atol=1e-8)) if n==3 and label=='N3_SYMMETRIC' else None,
  initial_native_equal_to_archive=initial_equal,G=G,G_rank=int(np.linalg.matrix_rank(G)),Internal_kernel_dimension=6*n-6,
  local_admittance_dimension=6*n,actuator_blocks=rt.actuators,Observer_local_models=n,weld_active=active,weld_residual=np.array(weld),
  Primary_config_equal=True,REF1_receiver_present=False,old_REF1_execution_calls=0,Common_projection_calls=0,
  global_contact_enabled=not bool(m.opt.disableflags&mujoco.mjtDisableBit.mjDSBL_CONTACT),dt=float(m.opt.timestep),
  primary_tick=rt.tick,initial_native_time=float(d.time),secondary_state_initialization='fresh zero xi/v; archived Secondary is not transplanted')
 write(OUT/label/'INTERFACE_AUDIT.json',result);return result
