from __future__ import annotations
import gzip
import hashlib
import json
import pickle
import subprocess
from pathlib import Path
from types import SimpleNamespace
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from developsuit.runtime import local_fullband_plant as plant
from developsuit.controllers.local_fullband_admittance_fast import FastPlotRecorder
from developsuit.published_baselines.spatial import move_wrench, point_twist_map

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/p7_c1_published_baseline_physical_adaptation_v2'
ARCHIVE = ROOT/'results/local_fullband_admittance_full_demo/controllers_cleanup_validation'
DT = .001


def safe(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, dict): return {str(k): safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [safe(v) for v in x]
    if isinstance(x, Path): return str(x)
    return x


def write_json(p, x):
    p = Path(p); p.parent.mkdir(exist_ok=True, parents=True)
    p.write_text(json.dumps(safe(x), ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def protected():
    paths = set(ROOT/p for p in subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0') if p)
    for directory in (ROOT/'developsuit/published_baselines', ROOT/'results/p7_c0_published_baseline_qualification_v1'):
        paths.update(p for p in directory.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    paths.update(ROOT.glob('*.pdf'))
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths) if p.is_file()}


def initialize_manifest():
    OUT.mkdir(exist_ok=True, parents=True)
    target = OUT/'protected_inputs_before.json'
    if target.exists():
        old = json.loads(target.read_text())
        if old['files'] != protected(): raise RuntimeError('protected source/archive changed')
    else:
        write_json(target, dict(git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT).decode().strip(),
                                files=protected()))


def schedule(anchor):
    # This is a task factory only; no production controller is created here.
    from demo.demo_local_fullband_admittance_full_demo import _build_schedule
    return _build_schedule(anchor)


def prepare():
    pre, initial, audit, env = plant._run_precontroller_from_zero(plant.XML_DEFAULT, enable_viewer=False)
    setup = plant._setup(plant.XML_DEFAULT, existing_env=env)
    sched, burst = schedule(initial['anchor_pose'])
    return pre, initial, audit, env, setup, sched, burst


def save_data(path, data):
    # Native MjData pickle includes all sensor/kinematic/solver caches, unlike
    # qpos-only replay or a fresh forward that changes the sensor sample phase.
    with gzip.open(path, 'wb', compresslevel=3) as stream: pickle.dump(data, stream, protocol=5)


def load_data(path, model):
    with gzip.open(path, 'rb') as stream: old = pickle.load(stream)
    data = mujoco.MjData(model)
    mujoco.mj_copyData(data, model, old)
    return data


class Measurements:
    """Original F/T observer and dynamics only. No Primary control instance."""
    def __init__(self, setup):
        self.setup = setup
        self.bias = plant.NominalArmBiasProvider(plant.XML_DEFAULT, setup['model'])
        self.observer = plant.NominalWrenchEstimator(plant.XML_DEFAULT)
        self.evaluation = SimpleNamespace(model=setup['model'], data=setup['data'], setup=setup,
            _plot_data=mujoco.MjData(setup['model']),
            _plot_observer=plant.NominalWrenchEstimator(plant.XML_DEFAULT), wrench_estimator=self.observer)
        self.last_eef_twist = None

    def local(self):
        m, d = self.setup['model'], self.setup['data']
        poses, twists, jac, dq = plant._local_measurements(self.setup, self.bias)
        evaluations = []
        roots, root_twists = [], []
        for i, arm in enumerate(self.bias.arms):
            root = self.bias.root_ids[i]
            pose = np.r_[d.xpos[root], d.xquat[root]]
            twist = plant._body_twist_world(m, d, root)
            evaluations.append(arm.evaluate(pose, twist, d.qpos[self.bias.qpos[i]], d.qvel[self.bias.dofs[i]]))
            roots.append(pose); root_twists.append(twist)
        wrench = self.observer.estimate(m, d)
        raw = np.array([np.r_[plant._sensor_data(m, d, self.observer.force_ids[i]),
                             plant._sensor_data(m, d, self.observer.torque_ids[i])] for i in range(2)])
        return dict(poses=poses, twists=twists, jacobians=jac,
            q=np.array([d.qpos[q] for q in self.bias.qpos]), dq=dq.reshape(2, 6),
            mass=np.array([e.mass_qq for e in evaluations]),
            bias=self.bias.evaluate(d).reshape(2, 6), evaluations=evaluations,
            root_poses=np.array(roots), root_twists=np.array(root_twists),
            contact=wrench, raw_ft=raw)

    def evaluation_row(self, index, sched, previous_tau, tau, control_wall_s, local):
        m, d, s = self.setup['model'], self.setup['data'], self.setup
        plot = FastPlotRecorder.sample(self.evaluation)
        fresh = self.evaluation._plot_data
        physical = plot['F_contact'].reshape(2, 6)
        R = fresh.xmat[s['object_body']].reshape(3, 3)
        pcom = fresh.xipos[s['object_body']]
        radii = (R.T@(fresh.site_xpos[s['site_ids']]-pcom).T).T
        common_body = sum((point_twist_map(r).T@f for r, f in zip(radii, physical)), np.zeros(6))
        common_world = np.r_[R@common_body[:3], R@common_body[3:]]
        pose = d.qpos[s['object_qpos']:s['object_qpos']+7].copy()
        twist = plant._body_twist_world(m, fresh, s['object_body'])
        accel = np.zeros(6)
        mujoco.mj_objectAcceleration(m, fresh, mujoco.mjtObj.mjOBJ_BODY, s['object_body'], accel, 0)
        eef_acc = np.zeros((2, 6)) if self.last_eef_twist is None else (local['twists']-self.last_eef_twist)/DT
        self.last_eef_twist = local['twists'].copy()
        support = platform_support(s)
        return dict(time=float(d.time), global_index=index, qpos=d.qpos.copy(), qvel=d.qvel.copy(),
            qacc=d.qacc.copy(), object_pose=pose, object_twist=twist,
            object_acceleration_angular_linear=accel, desired_pose=sched['desired_pose'][index].copy(),
            object_error=plant._pose_error(sched['desired_pose'][index], pose),
            payload_common_wrench_world=common_world,
            eef_pose=local['poses'], eef_twist=local['twists'], eef_acceleration_fd=eef_acc,
            contact_control_world=local['contact'], raw_ft=local['raw_ft'],
            tau_applied=np.asarray(tau).reshape(12).copy(), applied_rate=(np.asarray(tau).reshape(12)-previous_tau)/DT,
            control_wall_s=control_wall_s, weld_active=d.eq_active[s['equality_ids']].copy(),
            solver_warning_count=plant._warning_count(d), **support, **plot)


def platform_support(setup):
    m, d = setup['model'], setup['data']
    payload = set(setup['payload_geom_ids'].tolist())
    total, force, count = 0., np.zeros(3), 0
    for i in range(d.ncon):
        c = d.contact[i]
        if setup['support_id'] not in (int(c.geom1), int(c.geom2)): continue
        a, b = int(c.geom1), int(c.geom2)
        if a not in payload and b not in payload: continue
        f = np.zeros(6); mujoco.mj_contactForce(m, d, i, f)
        total += max(0., f[0])
        force += (1 if b in payload else -1)*(np.asarray(c.frame).reshape(3, 3).T@f[:3])
        count += 1
    return dict(support_normal_N=float(total), support_force_world=force,
                support_normal_impulse_Ns=float(total*DT), support_contact_count=count)


def hard_safety(setup, tau):
    m, d = setup['model'], setup['data']
    t = np.asarray(tau).reshape(12)
    if not np.isfinite(t).all(): raise RuntimeError('nonfinite control')
    if np.max(abs(t)) >= plant.JOINT_TORQUE_LIMIT_NM: raise RuntimeError('joint torque bound reached')
    limited = np.asarray(m.actuator_ctrllimited)[setup['arm_actuators']].astype(bool)
    limits = np.asarray(m.actuator_ctrlrange)[setup['arm_actuators']]
    if np.any(((t < limits[:, 0]) | (t > limits[:, 1])) & limited): raise RuntimeError('actuator control range reached')
    if not d.eq_active[setup['equality_ids']].all(): raise RuntimeError('weld lost')
    if plant._warning_count(d): raise RuntimeError('MuJoCo solver warning')
    physics = plant._physics_sample(setup)  # original HARD SAFETY, not a feedback signal
    if not np.isfinite(np.r_[d.qpos, d.qvel, d.qacc, physics['arm_wrenches'].ravel()]).all():
        raise RuntimeError('nonfinite state/control')


def apply(setup, sched, index, tau):
    hard_safety(setup, tau)
    plant._apply_frozen_plant_protocol(setup, index, sched['mount_reference'])
    setup['data'].ctrl[setup['arm_actuators']] = np.asarray(tau).reshape(12)
    mujoco.mj_forward(setup['model'], setup['data'])
    hard_safety(setup, tau)


def pack(rows): return {k: np.asarray([r[k] for r in rows]) for k in rows[0]} if rows else {}


def clone_setup(model, data):
    env = SimpleNamespace(model=model, data=data, nominal_plant_hash=plant._plant_parameter_hash(model),
                          perturbed_plant_hash=plant._plant_parameter_hash(model), plant_mismatch_records=None)
    return plant._setup(plant.XML_DEFAULT, existing_env=env)
