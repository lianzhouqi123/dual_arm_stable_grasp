"""Arm-local information interface. Only nominal one-arm objects survive construction."""

from dataclasses import dataclass, replace
import numpy as np, mujoco as mj
from developsuit.runtime.local_observer_kinematics import LocalCausalReconstruction
from developsuit.runtime import local_fullband_plant as f


@dataclass(frozen=True, slots=True)
class Packet:
    timestamp: float
    sample_available_time: float
    pose: np.ndarray
    twist: np.ndarray
    q: np.ndarray
    dq: np.ndarray
    sensor_wrench: np.ndarray


def state(m, d, p):
    d.qpos[:7] = p.pose
    d.qpos[7:] = p.q
    r = np.empty(9)
    mj.mju_quat2Mat(r, p.pose[3:])
    r = r.reshape(3, 3)
    d.qvel[:3] = p.twist[:3]
    d.qvel[3:6] = r.T @ p.twist[3:]
    d.qvel[6:] = p.dq
    mj.mj_kinematics(m, d)
    mj.mj_comPos(m, d)
    mj.mj_comVel(m, d)
    return r


class Arm:
    def __init__(self, a, i):
        n = a.model
        root = a.root_ids[i]
        ids = a.subtree_ids[i]
        local = LocalCausalReconstruction(n, root, ids)
        self.m = local.model
        self.d = local.data
        self.ids = np.asarray(local.distal_ids)
        self.mass = n.body_mass[ids, None].copy()
        self.I = n.body_inertia[ids].copy()
        e = a.eef_sites[i]
        s = a.wrench_sites[i]
        eq = a.equality_ids[i]
        assert n.eq_obj1id[eq] == e and n.site_bodyid[e] == n.site_bodyid[s] == ids[0]
        assert np.all(n.site_quat[[s, e]] == [1, 0, 0, 0]) and not n.site_pos[s].any()
        self.offset = n.site_pos[e].copy()
        self.scale = n.eq_data[eq, 10]
        self.grasp = n.site_quat[n.eq_obj2id[eq]].copy()
        self.d0 = self.ids[0]
        self.jac = np.empty((6, self.m.nv))
        assert self.m.nv == 18 and np.allclose(
            self.mass.ravel(), self.m.body_mass[self.ids]
        )

    def fk(self, p):
        m, d = self.m, self.d
        state(m, d, p)
        j = self.d0
        R = d.xmat[j].reshape(3, 3)
        point = d.xpos[j] + R @ self.offset
        mj.mj_jac(m, d, self.jac[:3], self.jac[3:], point, j)
        return np.concatenate((point, f.mat2quat(R))), self.jac[:, 6:12].copy()

    def observe(self, p, now):
        # The completed interval p has both endpoints available when now is sampled.
        assert (
            abs(now.timestamp - p.timestamp - 0.001) < 1e-8
            and p.sample_available_time <= now.timestamp + 1e-8
        )
        m, d = self.m, self.d
        R = state(m, d, p)
        d.qacc[:3] = (now.twist[:3] - p.twist[:3]) * 1000
        d.qacc[3:6] = R.T @ (now.twist[3:] - p.twist[3:]) * 1000
        d.qacc[6:] = (now.dq - p.dq) * 1000
        mj.mj_rnePostConstraint(m, d)
        acc = np.empty((len(self.ids), 6))
        for k, b in enumerate(self.ids):
            mj.mj_objectAcceleration(m, d, mj.mjtObj.mjOBJ_BODY, b, acc[k], 0)
        idx = self.ids
        w = d.cvel[idx, :3]
        rot = d.ximat[idx].reshape(-1, 3, 3)
        sensor = d.xpos[self.d0]
        G = d.xmat[self.d0].reshape(3, 3)
        offset = G @ self.offset
        point = sensor + offset
        F = self.mass * acc[:, 3:]
        inertia = (rot * self.I[:, None, :]) @ rot.transpose(0, 2, 1)
        mu = (
            (inertia @ acc[:, :3, None])[..., 0]
            + np.cross(w, (inertia @ w[..., None])[..., 0])
            + np.cross(d.xipos[idx] - point, F)
        )
        force = G @ p.sensor_wrench[:3]
        raw = G @ p.sensor_wrench[3:] - np.cross(offset, force) - mu.sum(0)
        # Nominal site lifts on the design grasp branch are opposite for both arms.
        result = np.concatenate((force - F.sum(0), -0.5 * self.scale * (G @ raw)))
        return result, acc


def capture(a, m, d, i, t, q, v, ft):
    root = a.root_ids[i]
    ids = a.local_joint_ids[i]
    jac = np.empty((6, m.nv))
    mj.mj_jac(m, d, jac[:3], jac[3:], d.xpos[root], root)
    return Packet(
        float(t),
        float(d.time),
        np.concatenate((d.xpos[root], d.xquat[root])),
        jac @ v,
        q[a.model.jnt_qposadr[ids]],
        v[a.model.jnt_dofadr[ids]],
        ft,
    )


def collect(a, m, d, **kw):
    packets = []
    for i in range(2):
        ft = np.concatenate(
            [f._sensor_data(m, d, s) for s in (a.force_ids[i], a.torque_ids[i])]
        )
        packets.append(
            capture(
                a, m, d, i, kw["sample_time"], kw["sample_qpos"], kw["sample_qvel"], ft
            )
        )
    a.last_packets = tuple(packets)
    return a.last_packets


from developsuit.p4_s3b.observer import GraspRotationMeasurementAdapter


class CausalAdapter(GraspRotationMeasurementAdapter):
    collect_local_measurement_packets = collect


class LocalObserver:
    def __init__(self, r):
        self.adapter = r.measurement_adapter
        self.models = [Arm(self.adapter, i) for i in range(2)]

    def current(self, setup, bias):
        m, d = setup["model"], setup["data"]
        poses = []
        twists = []
        jac = []
        self.now = []
        for i, local in enumerate(self.models):
            p = capture(self.adapter, m, d, i, d.time, d.qpos, d.qvel, None)
            self.now.append(p)
            x, J = local.fk(p)
            poses.append(x)
            jac.append(J)
            twists.append(
                bias.arms[i]
                .evaluate(p.pose, p.twist, p.q[:6], p.dq[:6])
                .eef_twist_world
            )
        return (
            np.array(poses),
            np.array(twists),
            np.array(jac),
            np.hstack([p.dq[:6] for p in self.now]),
        )

    def estimate(self, packets):
        values = [k.observe(p, n) for k, p, n in zip(self.models, packets, self.now)]
        self.acc = np.array([v[1] for v in values])
        return np.array([v[0] for v in values])


class MultiArmObserver:
    def __init__(self, r):
        m = r.model

        def ids(k):
            return [e[k] for e in r.entries]

        self.root_ids = ids("root")
        self.model = m
        self.subtree_ids = ids("distal")
        self.eef_sites = ids("eef")
        self.wrench_sites = ids("sensor")
        self.equality_ids = ids("equality")
        self.local_joint_ids = [m.dof_jntid[i] for i in ids("local_dof")]
        self.sensors = list(zip(ids("force"), ids("torque")))
        self.models = [Arm(self, i) for i in range(r.n)]
        # Nominal initial lift, fixed design payload orientation is identity.
        self.estimate_count = 0
        self.sign = []
        for i, e in enumerate(self.eef_sites):
            assert np.allclose(m.site_quat[e], [1, 0, 0, 0])
            prod = r.data.xquat[m.site_bodyid[e]] @ m.site_quat[ids("payload_site")[i]]
            assert abs(prod) > 0.9999
            self.sign.append(int(np.sign(prod)))
        self.collect(
            m, r.data, sample_time=8.5, sample_qpos=r.data.qpos, sample_qvel=r.data.qvel
        )

    def collect(self, m, d, *, sample_time, sample_qpos, sample_qvel):
        self.last_packets = [
            capture(
                self,
                m,
                d,
                i,
                sample_time,
                sample_qpos,
                sample_qvel,
                np.concatenate([f._sensor_data(m, d, s) for s in sensors]),
            )
            for i, sensors in enumerate(self.sensors)
        ]

    def sense(self, r, data):
        poses = []
        twists = []
        jac = []
        evals = []
        self.now = []
        for i, a in enumerate(self.models):
            p = capture(self, r.model, data, i, data.time, data.qpos, data.qvel, None)
            self.now.append(p)
            pose, j = a.fk(p)
            e = r.bias.arms[i].evaluate(p.pose, p.twist, p.q[:6], p.dq[:6])
            poses.append(pose)
            jac.append(j)
            twists.append(e.eef_twist_world)
            evals.append(e)
        return np.array(poses), np.array(twists), np.array(jac), evals

    def estimate(self, packets):
        self.estimate_count += 1
        x = []
        for a, p, n, s in zip(self.models, packets, self.now, self.sign):
            if p.timestamp == n.timestamp:
                assert p.timestamp == 8.5
                p = replace(p, timestamp=p.timestamp - 0.001)
            w, _ = a.observe(p, n)
            w[3:] *= -s
            x.append(w)
        return np.array(x)
