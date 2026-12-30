"""Nominal pregrasp, retaining the one-step mass/bias cache."""

import numpy as np
import mujoco as mj
from .local_observer_kinematics import LocalCausalReconstruction
from . import local_fullband_plant as f

TASK_ANCHOR = np.array(
    [
        -5.819608205227028e-07,
        -1.712121090971309e-07,
        0.4199996198013899,
        0.9999999999953131,
        -1.6673618908872858e-06,
        2.553324182377215e-06,
        -2.7263935156516814e-07,
    ]
)


def targets():
    model = mj.MjModel.from_xml_path(str(f.XML_DEFAULT))
    return np.vstack(
        [
            np.r_[model.site(name).pos + [0, 0, 0.42], model.site(name).quat]
            for name in f.GRASP_SITE_NAMES
        ]
    )


class NominalPre:
    def __init__(self, n, i):
        first = 6 + 21 * i
        self.used = np.r_[0:3, 9:16]
        self.m = m = LocalCausalReconstruction(n, 2 + 17 * i, [], free_root=False).model
        assert m.nv == 21
        m.dof_armature[:] = n.dof_armature[first : first + 21]
        mj.mj_setConst(m, mj.MjData(m))
        self.d = mj.MjData(m)
        self.mass = np.empty((21, 21))
        self.h = np.empty(21)
        self.first = True

    def dynamics(self, q, v):
        m, d = self.m, self.d
        d.qpos[:] = q
        d.qvel[:] = v
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_comVel(m, d)
        mj.mj_crb(m, d)
        mj.mj_fullM(m, d, self.mass)
        mj.mj_rne(m, d, 0, self.h)

    def compute(self, q, v, acc):
        if self.first:
            self.dynamics(q, v)
            self.first = False
        # Preserve the original one-step derived-array cache for M and h.
        answer = self.mass[np.ix_(self.used, self.used)] @ acc + self.h[self.used]
        self.dynamics(q, v)
        return answer


def step(self, target):
    if not hasattr(self, "nominal"):
        n = mj.MjModel.from_xml_path(str(f.XML_DEFAULT))
        self.nominal = [NominalPre(n, i) for i in range(2)]
    error = target - self.data.qpos[self.qpos_adrs]
    self.integral += error * 0.001
    acc = self.kp * error - self.kd * self.data.qvel[self.dof_adrs]
    for i, arm in enumerate(self.nominal):
        # Ideal chassis planar pose and relative mounting frame XYZ + intrinsic XYZ,
        # rates, arm and finger encoders. Scalar joints have nq=nv=1.
        start = 6 + 21 * i
        s = slice(i * 10, i * 10 + 10)
        self.data.ctrl[self.actuator_ids[s]] = arm.compute(
            self.data.qpos[start + 1 : start + 22].copy(),
            self.data.qvel[start : start + 21].copy(),
            acc[s],
        )
    self.action = target.copy()
    self.data.qfrc_applied[:] = 0
    self.data.xfrc_applied[:] = 0
    mj.mj_step(self.model, self.data)
    self.step_count += 1
    if self.viewer is not None and self.step_count % 50 == 0:
        self.viewer.sync()
