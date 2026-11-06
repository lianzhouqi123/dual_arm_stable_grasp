"""OFFLINE ONLY: J.T lambda / virtual work and independent Newton--Euler.

These functions are never imported by the packet-only observer module.
"""
import numpy as np
import mujoco
from developsuit.g1_n3.audit import dense_constraint_jacobian
from developsuit.utils.eef_contact_wrench_observer import transport_wrench_world
from .common import product,skew


def native_site_quat(m,d,s):return product(d.xquat[int(m.site_bodyid[s])],m.site_quat[s])


def native_B(m,d,eq):
    s1,s2=int(m.eq_obj1id[eq]),int(m.eq_obj2id[eq])
    q1,q2=native_site_quat(m,d,s1),native_site_quat(m,d,s2)
    return np.column_stack([.5*m.eq_data[eq,10]*product(product(q2*np.array([1,-1,-1,-1]),np.r_[0.,np.eye(3)[j]]),q1)[1:] for j in range(3)])


def weld_oracle(m,d,entries):
    J=dense_constraint_jacobian(m,d);payload=m.body('transport_object').id
    adr=m.joint('transport_object_freejoint').dofadr[0];dofs=np.arange(adr,adr+6)
    result={k:[] for k in ('at_payload_site','at_eef','multipliers','rows','J','generalized_reaction','virtual_basis','map_J_error')}
    for r in entries:
        eq=r['equality'];rows=np.flatnonzero((d.efc_type[:d.nefc]==mujoco.mjtConstraint.mjCNSTR_EQUALITY)&(d.efc_id[:d.nefc]==eq))
        if len(rows)!=6:raise RuntimeError('each grasp must have exactly six active constraint rows')
        basis=np.zeros((m.nv,6),order='F');P=d.site_xpos[r['payload_site']]
        for axis,u in enumerate(np.eye(6)):mujoco.mj_applyFT(m,d,u[:3],u[3:],P,payload,basis[:,axis])
        q=J[rows].T@d.efc_force[rows]
        physical=np.linalg.solve(basis[dofs],q[dofs])
        jacr=[]
        for s in (int(m.eq_obj1id[eq]),int(m.eq_obj2id[eq])):
            jp,jr=np.zeros((3,m.nv)),np.zeros((3,m.nv));mujoco.mj_jacSite(m,d,jp,jr,s);jacr.append(jr)
        predicted=native_B(m,d,eq)@(jacr[0]-jacr[1])
        values=dict(at_payload_site=physical,at_eef=transport_wrench_world(physical,P,d.site_xpos[r['eef']]),
            multipliers=d.efc_force[rows].copy(),rows=rows,J=J[rows].copy(),
            generalized_reaction=q,virtual_basis=basis[dofs].copy(),map_J_error=np.max(abs(predicted-J[rows[3:]])))
        for key,value in values.items():result[key].append(value)
    return {k:np.asarray(v) for k,v in result.items()}


def payload_balance(m,d,sample_qvel,support,external):
    """Freejoint qacc + rigid-body formula; no weld lambda/J or distal routine."""
    b=m.body('transport_object').id;adr=m.joint('transport_object_freejoint').dofadr[0]
    R=d.xmat[b].reshape(3,3);r=d.xipos[b]-d.xpos[b]
    omega=R@sample_qvel[adr+3:adr+6];alpha=R@d.qacc[adr+3:adr+6]
    accel=d.qacc[adr:adr+3]+np.cross(alpha,r)+np.cross(omega,np.cross(omega,r))
    Q=d.ximat[b].reshape(3,3);I=Q@np.diag(m.body_inertia[b])@Q.T
    inertial=np.r_[m.body_mass[b]*(accel-m.opt.gravity),I@alpha+np.cross(omega,I@omega)]
    # qfrc rotational freejoint entries are body-frame torques at body origin.
    F=support[adr:adr+3]
    fixture=np.r_[F,R@support[adr+3:adr+6]-np.cross(r,F)]
    return dict(inertial_proper=inertial,known_support_COM=fixture,known_external_COM=np.asarray(external),
        required_contact_COM=inertial-fixture-external,COM_position=d.xipos[b].copy(),
        physical_acceleration_COM=accel,angular_velocity=omega,angular_acceleration=alpha)
