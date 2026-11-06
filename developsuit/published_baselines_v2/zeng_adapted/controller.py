"""Zeng distributed observer/AIM/tank/neural law on actuated arm coordinates.

Internal = local reference wrench minus assigned share of the causally
available sum. No true G, weld force, Primary, or added common controller.
"""
from __future__ import annotations
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc
from ..common import DT, plant
from ..communication import CausalBus
from developsuit.published_baselines.spatial import skew, move_wrench, point_twist_map, inverse_velocity
from developsuit.published_baselines.zeng.controller import AdaptiveImpedance, sig


def rotation(pose): return Rotation.from_quat(np.asarray(pose)[[4, 5, 6, 3]]).as_matrix()


def left_jacobian(phi):
    p = np.asarray(phi); theta = np.linalg.norm(p); K = skew(p)
    if theta < 1e-6: return np.eye(3)+K/2+K@K/6
    return np.eye(3)+(1-np.cos(theta))/theta**2*K+(theta-np.sin(theta))/theta**3*(K@K)


class LocalChart:
    """Fixed spatial rotation-vector chart avoids the grasp's RPY gimbal lock."""
    def __init__(self, rotation_anchor=None):
        self.anchor = np.eye(3) if rotation_anchor is None else rotation_anchor.copy()

    def encode(self, pose):
        phi = Rotation.from_matrix(rotation(pose)@self.anchor.T).as_rotvec()
        if np.linalg.norm(phi) > np.pi-.01: raise RuntimeError('local SO3 chart branch boundary')
        return np.r_[pose[:3], phi]

    def decode(self, x):
        q = Rotation.from_matrix(Rotation.from_rotvec(x[3:]).as_matrix()@self.anchor).as_quat()
        return np.r_[x[:3], q[[3, 0, 1, 2]]]

    @staticmethod
    def mapping(x):
        a = np.eye(6); a[3:, 3:] = left_jacobian(x[3:]); return a

    @classmethod
    def mapping_dot(cls, x, dx):
        # Directional derivative of a smooth local coordinate map, no future
        # physical state or sensor sample. This is not trajectory prediction.
        epsilon = 1e-6
        return (cls.mapping(x+epsilon*dx)-cls.mapping(x-epsilon*dx))/(2*epsilon)


class LocalObservers:
    def __init__(self):
        self.state = np.zeros((2, 4, 6))  # actual, desired, desired v, desired a
        self.gains = np.ones((2, 4))
        self.seeded = [False, False]
        self.chart = LocalChart()

    def advance(self, local_twists, root_source, bus):
        old = self.state.copy(); errors = np.zeros_like(old); k1s = np.zeros(2)
        if not self.seeded[0]:
            old[0, 0] = root_source[0]; old[0, 1:] = root_source[1:]; self.seeded[0] = True
        for i in range(2):
            if i == 0: errors[i] = old[i]-root_source
            else:
                peer = bus.peer(i)
                if peer is None: continue
                if not self.seeded[i]:
                    # Initial condition from a received OBSERVER packet only.
                    # Subsequent updates always use Eqs.(18),(21),(19),(22).
                    old[i] = peer['observer_state']; self.seeded[i] = True
                errors[i] = old[i]-peer['observer_state']
            er, ex, ev, ea = errors[i]
            k1 = np.linalg.norm(local_twists[i])+np.linalg.norm(local_twists[i, 3:])*self.gains[i, 0]
            k1s[i] = k1
            g = self.gains[i]
            derivative = np.array([-k1*np.sign(er)-.2*er,
                old[i, 2]-g[1]*sig(ex, .8), old[i, 3]-g[2]*sig(ev, .8),
                -g[3]*(np.sign(ea)+sig(ea, .8))])
            self.state[i] = old[i]+DT*derivative
            self.gains[i] = np.minimum(100., g+DT*.2*np.sum(errors[i]**2, axis=1))
        if not np.isfinite(self.state).all(): raise RuntimeError('observer integration nonfinite')
        return errors, k1s


class ObserverWarmup:
    """Runs observations during identical pregrasp; never changes its torques."""
    def __init__(self):
        self.observers = LocalObservers(); self.bus = CausalBus(); self.rows = []

    def observe_env(self, env):
        model, data = env.model, env.data
        joint = env._id(__import__('mujoco').mjtObj.mjOBJ_JOINT, plant.OBJECT_FREEJOINT)
        qaddr = int(model.jnt_qposadr[joint]); pose = data.qpos[qaddr:qaddr+7].copy()
        root = self.observers.chart.encode(pose)
        tick = int(round(data.time/DT)); self.bus.receive(tick)
        twists = []
        import mujoco
        for name in plant.EEF_SITES:
            site = env._id(mujoco.mjtObj.mjOBJ_SITE, name)
            jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
            mujoco.mj_jacSite(model, data, jp, jr, site)
            twists.append(np.vstack([jp, jr])@data.qvel)
        errors, k1 = self.observers.advance(np.array(twists), np.array([root, root, np.zeros(6), np.zeros(6)]), self.bus)
        self.bus.publish(tick, float(data.time), [dict(observer_state=self.observers.state[i]) for i in range(2)])
        if tick % 10 == 0:
            self.rows.append(dict(time=float(data.time), state=self.observers.state.copy(), gains=self.observers.gains.copy()))


class PhysicalNeuralNorm:
    """Original (60)/(62), augmented measured root state in fixed RBF inputs."""
    def __init__(self, config, arm, metric=None):
        self.p = config; self.arm = arm; self.theta = config['theta0']
        self.centers = -1.5+3*qmc.Halton(36, scramble=False).random(2401)
        self.metric = None if metric is None else metric.copy()
        self.inverse_metric = None if metric is None else np.linalg.inv(metric)

    def step(self, elapsed, q, dq, qd, qdd, root, root_twist, J, Js, internal):
        z_joint=dq-qd
        if self.metric is not None:
            q,dq,qd,qdd=[self.metric@v for v in (q,dq,qd,qdd)]
            J=J@self.inverse_metric;Js=Js@self.inverse_metric
        z = dq-qd
        inputs = np.r_[q, dq, qd, qdd, root, root_twist]
        bases = np.exp(-np.sum((inputs-self.centers)**2, axis=1)/400.)
        b2 = float(6*(np.dot(bases, bases)+1))
        varrho = self.p['varrho0'][self.arm]*np.exp(-self.p.get('varrho_decay',.5)*elapsed)
        den = np.sqrt(float(z@z)*b2+varrho*varrho)
        neural = -self.theta*z*b2/den
        damping = -(self.p['k1']+self.p['k2']*np.linalg.norm(internal))*J.T@J@z
        tau = Js.T@internal+neural+damping
        if self.metric is not None:
            tau=self.metric.T@tau;neural=self.metric.T@neural;damping=self.metric.T@damping
        theta_dot = self.p['gamma_theta']*(float(z@z)*b2/den-varrho*self.theta)
        # Exact frozen-coefficient integration of the scalar leakage term
        # avoids artificial negative theta when varrho0 is large. Adaptation
        # source and leakage are unchanged; no clipping or torque compensation.
        decay = self.p['gamma_theta']*varrho
        drive = self.p['gamma_theta']*float(z@z)*b2/den
        a = np.exp(-decay*DT)
        self.theta = self.theta*a+drive*(-np.expm1(-decay*DT))/decay if decay > 0 else self.theta+DT*drive
        if not np.isfinite(tau).all() or not np.isfinite(self.theta): raise RuntimeError('neural nonfinite')
        return tau, dict(theta=self.theta, theta_dot=theta_dot, neural=neural, damping=damping,
                         z=z_joint, coordinate_z=z, b2=b2, varrho=varrho, regressor=inputs)


class ZengAdapted:
    def __init__(self, config, schedule, local, anchor, warmup=None):
        self.p, self.schedule = config, schedule
        if warmup is None: raise RuntimeError('Zeng requires its own causal pregrasp observer warmup')
        self.observers, self.bus = warmup.observers, warmup.bus
        self.charts = [LocalChart(rotation(local['poses'][i])) for i in range(2)]
        self.root_charts = [LocalChart(rotation(local['root_poses'][i])) for i in range(2)]
        self.impedance = [AdaptiveImpedance() for _ in range(2)]
        self.coordinate_metrics=[np.linalg.cholesky(local['mass'][i]).T if config.get('inertia_coordinates')
                                 else np.eye(6) for i in range(2)]
        self.neural = [PhysicalNeuralNorm(config, i, self.coordinate_metrics[i] if config.get('inertia_coordinates') else None)
                       for i in range(2)]
        self.coupling_integral = np.zeros((2, 6))
        self.previous_J, self.previous_drift = None, None
        self.start = 8.5

    def reference_source(self, index):
        pose = self.schedule['desired_pose'][index]
        x = self.observers.chart.encode(pose)
        v = self.schedule['desired_twist'][index].copy()
        a = self.schedule['desired_acceleration'][index].copy()
        # Analytic derivatives of the unchanged lift position schedule. The
        # frozen schedule arrays are never modified. Original lift derivative
        # channels were zero; the paper requires derivatives of its x_d.
        phase = int(self.schedule['phase_id'][index])
        if plant.PHASE_NAMES[phase] == 'lift':
            ids = np.flatnonzero(self.schedule['phase_id'] == phase)
            alpha = (index-ids[0])/max(1, len(ids)-1)
            duration = (len(ids)-1)*DT
            v[2] = .1*6*alpha*(1-alpha)/duration
            a[2] = .1*6*(1-2*alpha)/duration**2
        A = LocalChart.mapping(x); dx = np.linalg.solve(A, v)
        ddx = np.linalg.solve(A, a-LocalChart.mapping_dot(x, dx)@dx)
        return x, dx, ddx

    def step(self, time, index, local, root_actual):
        self.bus.receive(index)
        actual = self.observers.chart.encode(root_actual)
        xd, vd, ad = self.reference_source(index)
        errors, k1s = self.observers.advance(local['twists'], np.array([actual, xd, vd, ad]), self.bus)
        refs, corrected, states, feedback = [], [], [], []
        internal, synchronous = [], []
        power_checks, held_power = [], []
        own_at_reference = []
        actual_chart = np.array([self.charts[i].encode(local['poses'][i]) for i in range(2)])
        actual_dx = np.array([np.linalg.solve(self.charts[i].mapping(actual_chart[i]), local['twists'][i]) for i in range(2)])
        for i in range(2):
            xr, dhat, vhat, ahat = self.observers.state[i]
            Rr, Rd, Re = [rotation(p) for p in (self.observers.chart.decode(xr), self.observers.chart.decode(dhat), local['poses'][i])]
            radius = Re.T@(local['poses'][i, :3]-xr[:3])
            rel = Rr.T@Re; Red = Rd@rel; rd = Red@radius
            quat = Rotation.from_matrix(Red).as_quat()
            pose_ed = np.r_[dhat[:3]+rd, quat[[3, 0, 1, 2]]]
            xed = self.charts[i].encode(pose_ed)
            Ao = LocalChart.mapping(dhat); vo = Ao@vhat
            ao = Ao@ahat+LocalChart.mapping_dot(dhat, vhat)@vhat
            ve = np.r_[vo[:3]+np.cross(vo[3:], rd), vo[3:]]
            ae = np.r_[ao[:3]+np.cross(ao[3:], rd)+np.cross(vo[3:], np.cross(vo[3:], rd)), ao[3:]]
            Ae = LocalChart.mapping(xed); dxed = np.linalg.solve(Ae, ve)
            ddxed = np.linalg.solve(Ae, ae-LocalChart.mapping_dot(xed, dxed)@dxed)
            own = move_wrench(local['contact'][i], local['poses'][i, :3], xr[:3])
            own_at_reference.append(own)
            peer = self.bus.peer(i)
            remote = np.zeros(6)
            if peer is not None and 'F_reference' in peer:
                remote = move_wrench(peer['F_reference'], peer['reference_point'], xr[:3])
            fi = own-.5*(own+remote)
            # Synchronous counterpart is OFFLINE DIAGNOSTIC ONLY; never used
            # in controller reference, adaptation, tank or torque computation.
            fresh_remote = move_wrench(local['contact'][1-i], local['poses'][1-i, :3], xr[:3])
            fi_sync = own-.5*(own+fresh_remote)
            Jri = point_twist_map(local['poses'][i, :3]-xr[:3])
            fcontact = np.linalg.solve(Jri.T, fi)
            Aactual = LocalChart.mapping(actual_chart[i])
            Q = Aactual.T@fcontact
            delta, delta_dot = xed-actual_chart[i], dxed-actual_dx[i]
            imp = self.impedance[i].step(Q, delta, delta_dot)
            corrected.append(dict(x=xed-imp['delta'], dx=dxed-imp['velocity'], ddx=ddxed-imp['acceleration']))
            refs.append(dict(x=xed, dx=dxed, ddx=ddxed, local_radius=radius, Jri=Jri))
            states.append(imp); internal.append(fi); synchronous.append(fi_sync); feedback.append(Q)
            vr = np.linalg.solve(Jri, Aactual@delta_dot)
            power_checks.append(float(Q@delta_dot-fi@vr))
            held_power.append(float((fi-fi_sync)@vr))
        Jall, driftall, tauall, controls = [], [], [], []
        for i in range(2):
            J = np.linalg.solve(LocalChart.mapping(actual_chart[i]), local['jacobians'][i])
            drift = actual_dx[i]-J@local['dq'][i]
            Jall.append(J); driftall.append(drift)
            peer = self.bus.peer(i)
            coupling = np.zeros(6)
            if i == 1 and peer is not None and 'corrected' in peer:
                coupling = corrected[i]['x']-peer['corrected']-(refs[i]['x']-peer['desired'])
            s = actual_chart[i]-corrected[i]['x']+self.coupling_integral[i]
            sdot = actual_dx[i]-corrected[i]['dx']+coupling
            qd = inverse_velocity(J, corrected[i]['dx']-2*s-drift)
            Jdot = np.zeros((6, 6)) if self.previous_J is None else (J-self.previous_J[i])/DT
            drift_dot = np.zeros(6) if self.previous_drift is None else (drift-self.previous_drift[i])/DT
            qdd = inverse_velocity(J, corrected[i]['ddx']-2*sdot-drift_dot-Jdot@qd)
            self.coupling_integral[i] += DT*coupling
            Js = np.linalg.solve(refs[i]['Jri'], local['jacobians'][i])
            root_chart = self.root_charts[i].encode(local['root_poses'][i])
            tau, control = self.neural[i].step(time-self.start, local['q'][i], local['dq'][i], qd, qdd,
                root_chart, local['root_twists'][i], J, Js, internal[i])
            control.update(qd=qd, qdd=qdd, s=s, drift=drift,
                kinematic_identity_error=J@qdd+Jdot@qd+drift_dot-(corrected[i]['ddx']-2*sdot))
            tauall.append(tau); controls.append(control)
        self.previous_J, self.previous_drift = np.array(Jall), np.array(driftall)
        self.bus.publish(index, time, [dict(observer_state=self.observers.state[i],
            F_reference=own_at_reference[i], reference_point=self.observers.state[i, 0, :3],
            corrected=corrected[i]['x'], desired=refs[i]['x'], raw_stamp=time if index==8500 else time-DT) for i in range(2)])
        ages = np.array([self.bus.age(i, time) for i in range(2)])
        return np.array(tauall), dict(
            communication_age_s=ages, zeng_observer_states=self.observers.state.copy(),
            zeng_observer_gains=self.observers.gains.copy(), zeng_observer_consensus_error=errors,
            zeng_observer_k1=k1s, zeng_actual_observer_error=self.observers.state[:, 0]-actual,
            zeng_desired_observer_error=self.observers.state[:, 1]-xd,
            zeng_internal_reference=np.array(internal), zeng_internal_synchronous_diagnostic=np.array(synchronous),
            zeng_internal_analytic=np.array(feedback), zeng_internal_desired=np.zeros((2, 6)),
            zeng_tank=np.array([s['tank'] for s in states]),
            zeng_stiffness=np.array([s['stiffness'] for s in states]),
            zeng_damping=np.array([s['damping'] for s in states]),
            zeng_impedance_delta=np.array([s['delta'] for s in states]),
            zeng_impedance_velocity=np.array([s['velocity'] for s in states]),
            zeng_impedance_acceleration=np.array([s['acceleration'] for s in states]),
            zeng_tank_budget_scale=np.array([s['budget_scale'] for s in states]),
            zeng_kdot=np.array([s['kdot'] for s in states]),
            zeng_tank_hold_power_error=np.array(held_power), zeng_power_duality_error=np.array(power_checks),
            zeng_theta=np.array([c['theta'] for c in controls]),
            zeng_theta_dot=np.array([c['theta_dot'] for c in controls]),
            zeng_neural=np.array([c['neural'] for c in controls]),
            zeng_velocity_error=np.array([c['z'] for c in controls]),
            zeng_coordinate_velocity_error=np.array([c['coordinate_z'] for c in controls]),
            zeng_qdot_desired=np.array([c['qd'] for c in controls]),
            zeng_qddot_desired=np.array([c['qdd'] for c in controls]),
            zeng_root_drift=np.array([c['drift'] for c in controls]),
            zeng_kinematic_identity_error=np.array([c['kinematic_identity_error'] for c in controls]),
            zeng_RBF_squared_norm=np.array([c['b2'] for c in controls]),
            zeng_RBF_regressor=np.array([c['regressor'] for c in controls]),
            zeng_varrho=np.array([c['varrho'] for c in controls]),
            zeng_reference=np.array([r['x'] for r in refs]),
            zeng_corrected_reference=np.array([c['x'] for c in corrected]),
            zeng_cross_integral=self.coupling_integral.copy())
