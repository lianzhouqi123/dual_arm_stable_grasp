"""Observer + adaptive impedance + tank + neural norm controller.

This module is plant-independent. The unqualified Eq.(32) material map is
an explicit gate, not replaced with the project's Physical Internal observer.
All pose derivatives use an RPY analytic chart and its exact velocity map;
all physical wrenches use [F,T] at an explicitly selected reference point.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc
from ..spatial import (AdaptationBlocked, finite, skew, chart_map, chart_map_dot,
                       chart_to_pose, pose_to_chart, point_twist_map,
                       geometric_to_chart, projected_rate, rk4_linear_impedance,
                       inverse_velocity)


def sig(x, exponent):
    return np.sign(x)*np.abs(x)**exponent


@dataclass(frozen=True)
class ObserverConfig:
    dt: float = .001
    k2_actual: float = .2
    gamma: float = .2
    exponent: float = .8
    max_gain: float = 100.


class DistributedObservers:
    """Eqs.(16)-(22), synchronous snapshot Euler integration.

    Only node 0 may receive root_source={actual,x,v,a}. Other nodes receive
    observer states along A_ij. Delay-free every 1 ms matches the theoretical
    graph; a sampled/delayed implementation requires fresh qualification.
    """
    def __init__(self, config=ObserverConfig(), adjacency=None):
        self.p = config
        self.A = np.array([[0., 0.], [1., 0.]]) if adjacency is None else finite(adjacency, (2, 2))
        self.b = np.array([1., 0.])
        self.actual = np.zeros((2, 6))
        self.x = np.zeros((2, 6))
        self.v = np.zeros((2, 6))
        self.a = np.zeros((2, 6))
        self.gains = np.ones((2, 4))  # k3r, kx, kv, ka
        self.steps = 0

    def step(self, local_eef_chart, local_eef_dx, root_source):
        ee, dee = finite(local_eef_chart, (2, 6)), finite(local_eef_dx, (2, 6))
        # The sole root input is used only in row b[0]. No global state API.
        sources = [finite(root_source[key], (6,)) for key in ('actual', 'x', 'v', 'a')]
        old = [self.actual.copy(), self.x.copy(), self.v.copy(), self.a.copy()]
        errors = []
        for state, source in zip(old, sources):
            error = np.array([sum((self.A[i, j]*(state[i]-state[j]) for j in range(2)), np.zeros(6))
                              +self.b[i]*(state[i]-source) for i in range(2)])
            errors.append(error)
        er, ex, ev, ea = errors
        k1 = np.empty(2)
        for i in range(2):
            re = Rotation.from_euler('xyz', ee[i, 3:]).as_matrix()
            omega = (chart_map(ee[i])@dee[i])[3:]
            k1[i] = np.linalg.norm(dee[i])+np.linalg.norm(skew(omega)@re, 2)*self.gains[i, 0]
        derivatives = [
            -k1[:, None]*np.sign(er)-self.p.k2_actual*er,
            old[2]-self.gains[:, 1, None]*sig(ex, self.p.exponent),
            old[3]-self.gains[:, 2, None]*sig(ev, self.p.exponent),
            -self.gains[:, 3, None]*(np.sign(ea)+sig(ea, self.p.exponent))]
        rates = self.p.gamma*np.stack([np.sum(e*e, axis=1) for e in errors], axis=1)
        rates = projected_rate(self.gains, rates, 1e-8, self.p.max_gain)
        updated = [finite(s+self.p.dt*d, (2, 6)) for s, d in zip(old, derivatives)]
        self.actual, self.x, self.v, self.a = updated
        self.gains = np.clip(self.gains+self.p.dt*rates, 1e-8, self.p.max_gain)
        self.steps += 1
        return dict(actual=self.actual.copy(), x=self.x.copy(), v=self.v.copy(), a=self.a.copy(),
                    gains=self.gains.copy(), errors=np.asarray(errors), k1=k1)


def grasp_reference(eef_pose, estimated_actual, estimated_desired, desired_dx, desired_ddx):
    """Eqs.(27)-(31), exact SE(3) offsets replacing additive RPY offsets."""
    ee = pose_to_chart(eef_pose)
    ar, xd = finite(estimated_actual, (6,)), finite(estimated_desired, (6,))
    re = Rotation.from_euler('xyz', ee[3:]).as_matrix()
    rr = Rotation.from_euler('xyz', ar[3:]).as_matrix()
    rd = Rotation.from_euler('xyz', xd[3:]).as_matrix()
    local_radius = re.T@(ee[:3]-ar[:3])
    relative_rotation = rr.T@re
    red = rd@relative_rotation
    r = red@local_radius
    q = Rotation.from_matrix(red).as_quat()
    pose = np.r_[xd[:3]+r, q[[3, 0, 1, 2]]]
    chart = pose_to_chart(pose, near=ee)
    vd = chart_map(xd)@finite(desired_dx, (6,))
    ad = chart_map(xd)@finite(desired_ddx, (6,))+chart_map_dot(xd, desired_dx)@desired_dx
    twist = np.r_[vd[:3]+np.cross(vd[3:], r), vd[3:]]
    acc = np.r_[ad[:3]+np.cross(ad[3:], r)+np.cross(vd[3:], np.cross(vd[3:], r)), ad[3:]]
    dx, ddx = geometric_to_chart(chart, twist, acc)
    return dict(x=chart, dx=dx, ddx=ddx, pose=pose, local_radius=local_radius,
                relative_rotation=relative_rotation, radius_world=r)


def wrench_relations(contact_wrenches, radii, load_shares):
    """Eqs.(7)-(10) algebra only, NOT the Eq.(32) control sensor."""
    forces = finite(contact_wrenches, (2, 6))
    r = finite(radii, (2, 3))
    lam = finite(load_shares, (2,))
    if np.any(lam < 0) or not np.isclose(lam.sum(), 1):
        raise ValueError('nonnegative load shares summing to 1 required')
    at_reference = np.array([point_twist_map(r[i]).T@forces[i] for i in range(2)])
    operation = lam[:, None]*at_reference.sum(axis=0)
    return dict(at_reference=at_reference, operation=operation, internal=at_reference-operation)


class MechanicalInternalMap:
    """Eq.(32), requires a separately justified six-dimensional strain model.

    Reference-point and analytic force conversion must be supplied explicitly.
    A rigid weld's residual or its numerical solref is not material strain.
    """
    def __init__(self, stiffness=None, *, provenance='', qualified=False, plant=False):
        if stiffness is None or (plant and not qualified):
            raise AdaptationBlocked('Zeng Eq.(32): no qualified mechanical Ko / contact strain map')
        self.k = finite(stiffness, (6, 6))
        if not np.allclose(self.k, self.k.T) or np.linalg.eigvalsh(self.k).min() <= 0 or not provenance:
            raise ValueError('mechanical stiffness requires SPD matrix and provenance')

    def evaluate(self, strain_at_contact, cotangent_to_reference):
        return finite(cotangent_to_reference, (6, 6))@self.k@finite(strain_at_contact, (6,))


@dataclass(frozen=True)
class ImpedanceConfig:
    mass: tuple = (5., 5., 5., 5., 5., 5.)
    stiffness_initial: tuple = (300., 300., 300., 300., 300., 300.)
    gamma_force: float = .2  # source Gamma_F not numerically specified
    max_stiffness: float = 1e5
    power_limit: float = 5.
    mu: float = .6
    tank_min: float = 1.
    tank_max: float = 10.
    tank_initial: float = 2.
    dt: float = .001


def printed_tank_rhs(delta, delta_dot, force_error, stiffness, energy, p=ImpedanceConfig()):
    """Printed Eqs.(34), (39)-(43), including absolute value in (39).

    Exposes the source floor issue for mu<1; no claim of a global invariant.
    """
    x, v, f, k = [finite(z, (6,)) for z in (delta, delta_dot, force_error, stiffness)]
    damping = 2*np.sqrt(np.asarray(p.mass)*k)
    raw = projected_rate(k, p.gamma_force*np.abs(f*x), 1e-8, p.max_stiffness)
    dissipated = damping*v*v
    power = .5*x*x*raw-dissipated
    gamma_s = np.ones(6)
    active = power >= p.power_limit
    if np.any(active):
        gamma_s[active] = np.divide(p.power_limit, power[active],
                                   out=np.zeros_like(power[active]), where=power[active] != 0)
    permit = ~((power > 0) & (energy <= p.tank_min))
    kdot = permit*gamma_s*raw
    tank_rate = float(p.mu*dissipated.sum()-.5*np.dot(x*x, kdot))
    if tank_rate > 0 and energy >= p.tank_max:
        tank_rate = 0.
    return dict(kdot=kdot, tank_rate=tank_rate, damping=damping, p=power,
                gamma_s=gamma_s, delta2=permit, dissipation=float(dissipated.sum()))


class AdaptiveImpedance:
    """Eqs.(33)-(49), with an explicit discrete budget adaptation.

    Eq.(49) is integrated in delta_c = xhat_ed - x_c, not actual tracking
    delta. Parameter learning and tank bookkeeping use actual tracking delta.
    """
    def __init__(self, config=ImpedanceConfig()):
        self.p = config
        self.mass = finite(config.mass, (6,))
        self.k = finite(config.stiffness_initial, (6,)).copy()
        if np.any(self.mass <= 0) or np.any(self.k <= 0):
            raise ValueError('positive impedance parameters required')
        self.energy = config.tank_initial
        self.delta = np.zeros(6)
        self.velocity = np.zeros(6)
        if not config.tank_min <= self.energy <= config.tank_max:
            raise ValueError('initial tank energy out of bounds')

    def step(self, force_error, actual_delta, actual_delta_dot):
        p = self.p
        info = printed_tank_rhs(actual_delta, actual_delta_dot, force_error, self.k, self.energy, p)
        kdot = info['kdot'].copy()
        # Enforce a shared, finite-sample energy budget BEFORE increasing K.
        injection = .5*np.dot(np.asarray(actual_delta)**2, kdot)
        budget = p.mu*info['dissipation']+max(0., self.energy-p.tank_min)/p.dt
        scale = min(1., budget/injection) if injection > 0 else 1.
        kdot *= scale
        injection *= scale
        tank_unclipped = self.energy+p.dt*(p.mu*info['dissipation']-injection)
        self.energy = float(np.clip(tank_unclipped, p.tank_min, p.tank_max))
        self.k = np.minimum(self.k+p.dt*kdot, p.max_stiffness)
        damping = 2*np.sqrt(self.mass*self.k)
        self.delta, self.velocity = rk4_linear_impedance(
            self.delta, self.velocity, finite(force_error, (6,)), self.mass, damping, self.k, p.dt)
        acceleration = (force_error-damping*self.velocity-self.k*self.delta)/self.mass
        return dict(delta=self.delta.copy(), velocity=self.velocity.copy(), acceleration=acceleration,
                    stiffness=self.k.copy(), damping=damping, tank=self.energy, kdot=kdot,
                    budget_scale=scale, discarded_energy=max(0., tank_unclipped-p.tank_max),
                    printed_rhs=info)


class CrossCoupledReference:
    """Eqs.(51)-(57). Neighbor values are current reference packets only."""
    def __init__(self, ell3=1., Lambda=2., dt=.001):
        self.integral = np.zeros(6)
        self.ell3, self.Lambda, self.dt = ell3, Lambda, dt

    def step(self, actual_x, actual_dx, corrected, desired, peers,
             analytic_jacobian, analytic_jacobian_dot):
        x, dx, ddx = [finite(corrected[k], (6,)) for k in ('x', 'dx', 'ddx')]
        coupling = sum((x-finite(peer_c, (6,))-(desired-finite(peer_d, (6,)))
                        for peer_c, peer_d in peers), np.zeros(6))
        s = finite(actual_x, (6,))-x+self.integral
        sdot = finite(actual_dx, (6,))-dx+self.ell3*coupling
        j = finite(analytic_jacobian, (6, 6))
        jd = finite(analytic_jacobian_dot, (6, 6))
        rho_dot = inverse_velocity(j, dx-self.Lambda*s)
        # For full rank square J, d(J^-1)/dt = -J^-1 Jdot J^-1.
        rho_ddot = inverse_velocity(j, ddx-self.Lambda*sdot-jd@rho_dot)
        self.integral += self.dt*self.ell3*coupling
        return dict(rho_dot=rho_dot, rho_ddot=rho_ddot, s=s, sdot=sdot,
                    integral=self.integral.copy())


class NeuralNormController:
    """Eqs.(15), (59)-(62): fixed RBFs, ONE adaptive norm, no W-hat vector.

    Scalar Ybar.T Ybar uses the stacked bases of all output channels, with
    one bias per channel. Centers are deterministic Halton centers in the
    4n input space; source's 2401-node grid description is dimensionally ambiguous.
    """
    def __init__(self, dofs=6, nodes=2401, width=20., k1=8., k2=.2, gamma=.2,
                 varrho0=1., dt=.001):
        self.n, self.width = dofs, width
        self.centers = -1.5+3*qmc.Halton(d=4*dofs, scramble=False).random(nodes)
        self.k1, self.k2, self.gamma = k1, k2, gamma
        self.varrho0, self.dt = varrho0, dt
        self.theta = 1.

    def step(self, time, rho, rho_dot, rho_dot_desired, rho_ddot_desired,
             analytic_jacobian, estimated_Jsigma, internal_at_reference):
        n = self.n
        q, dq, dqd, ddqd = [finite(v, (n,)) for v in (rho, rho_dot, rho_dot_desired, rho_ddot_desired)]
        J, Js = finite(analytic_jacobian, (6, n)), finite(estimated_Jsigma, (6, n))
        f = finite(internal_at_reference, (6,))
        z = dq-dqd
        inputs = np.r_[q, dq, dqd, ddqd]
        bases = np.exp(-np.sum((inputs-self.centers)**2, axis=1)/self.width**2)
        b2 = float(n*(np.dot(bases, bases)+1))
        varrho = self.varrho0*np.exp(-.5*time)
        if varrho <= 0:
            raise AdaptationBlocked('integrable varrho underflow; no fixed floor substituted')
        zz = float(z@z)
        den = np.sqrt(zz*b2+varrho**2)
        neural = -self.theta*z*b2/den
        ki = self.k1+self.k2*np.linalg.norm(f)
        torque = Js.T@f+neural-ki*J.T@J@z
        theta_dot = self.gamma*(zz*b2/den-varrho*self.theta)
        self.theta += self.dt*theta_dot
        if not np.isfinite(self.theta) or self.theta < 0:
            raise AdaptationBlocked('neural norm integration invalid')
        finite(torque, (n,))
        # No separate gravity or payload feedforward: f_i already includes both.
        return dict(torque=torque, neural=neural, theta=self.theta, theta_dot=theta_dot,
                    z=z, bases=bases, basis_squared_norm=b2, varrho=varrho)


class ZengEquationPipeline:
    """Complete equation signal path on fully actuated, square analytic inputs.

    Intentionally not a MuJoCo driver: the frozen passive moving-base system
    has yet to qualify the source full-actuation and Eq.(32) interfaces.
    No mechanical internal signal is manufactured from evaluation truth.
    """
    def __init__(self, mechanical_map, *, plant=False):
        if plant:
            raise AdaptationBlocked('Zeng passive-base actuation and Eq.(32) interfaces not qualified')
        self.material = mechanical_map
        self.observers = DistributedObservers()
        self.impedances = [AdaptiveImpedance() for _ in range(2)]
        self.references = [CrossCoupledReference() for _ in range(2)]
        self.neural = [NeuralNormController(varrho0=v) for v in (1., 10.)]
        self.previous_corrected = None

    def step(self, time, eef_poses, eef_twists, root_source, rho, rho_dot,
             geometric_jacobians, analytic_jacobian_dots, mechanical_strains,
             contact_to_reference_cotangents, desired_internal):
        poses = finite(eef_poses, (2, 7))
        twists = finite(eef_twists, (2, 6))
        charts = np.array([pose_to_chart(pose) for pose in poses])
        dxs = np.array([np.linalg.solve(chart_map(charts[i]), twists[i]) for i in range(2)])
        obs = self.observers.step(charts, dxs, root_source)
        refs, corrected, internal, impedance = [], [], [], []
        for i in range(2):
            ref = grasp_reference(poses[i], obs['actual'][i], obs['x'][i], obs['v'][i], obs['a'][i])
            force = self.material.evaluate(mechanical_strains[i], contact_to_reference_cotangents[i])
            # FiI at reference -> equivalent contact wrench -> analytic EE force.
            Jri = point_twist_map(poses[i, :3]-obs['actual'][i, :3])
            force_contact = np.linalg.solve(Jri.T, force)
            desired_contact = np.linalg.solve(Jri.T, desired_internal[i])
            force_error = chart_map(charts[i]).T@(force_contact-desired_contact)
            imp = self.impedances[i].step(force_error, ref['x']-charts[i], ref['dx']-dxs[i])
            refs.append(ref)
            corrected.append(dict(x=ref['x']-imp['delta'], dx=ref['dx']-imp['velocity'],
                                  ddx=ref['ddx']-imp['acceleration']))
            internal.append(force)
            impedance.append(imp)
        outputs = []
        # Snapshot references precede joint commands: no traversal-order dependence.
        for i in range(2):
            j = 1-i
            peers = [(corrected[j]['x'], refs[j]['x'])] if self.observers.A[i, j] else []
            J = np.linalg.solve(chart_map(charts[i]), geometric_jacobians[i])
            desired = self.references[i].step(charts[i], dxs[i], corrected[i], refs[i]['x'], peers,
                                              J, analytic_jacobian_dots[i])
            Jri = point_twist_map(poses[i, :3]-obs['actual'][i, :3])
            Js = np.linalg.solve(Jri, geometric_jacobians[i])
            outputs.append(self.neural[i].step(time, rho[i], rho_dot[i], desired['rho_dot'],
                                               desired['rho_ddot'], J, Js, internal[i]))
            outputs[-1].update(reference=desired, impedance=impedance[i], corrected=corrected[i])
        self.previous_corrected = corrected
        return dict(outputs=outputs, observers=obs, grasp_references=refs,
                    internal_at_reference=np.asarray(internal))
