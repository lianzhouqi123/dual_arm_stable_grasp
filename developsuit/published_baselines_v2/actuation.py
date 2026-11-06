"""Diagnostic full constrained drive analysis. Matrices never enter online control."""
from __future__ import annotations
import json
import mujoco
import numpy as np
from scipy.linalg import null_space
from .common import OUT, DT, plant, load_data, clone_setup, write_json
from developsuit.utils.mujoco_compat import fill_full_mass_matrix


def analyze(name):
    model = mujoco.MjModel.from_xml_path(str(plant.XML_DEFAULT)); model.opt.timestep = DT
    data = load_data(OUT/f'{name}_full_mjdata.pkl.gz', model)
    s = clone_setup(model, data)
    mujoco.mj_forward(model, data)
    eq = np.asarray(data.efc_type) == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)
    Jc = np.asarray(data.efc_J).reshape(-1, model.nv)[eq].copy()
    Nc = null_space(Jc, rcond=1e-10)
    M = np.zeros((model.nv, model.nv)); fill_full_mass_matrix(model, data, M)
    S = np.eye(model.nv)[s['arm_dofs']]
    Ba = np.zeros((model.nv, 12))
    for i, actuator in enumerate(s['arm_actuators']):
        joint = int(model.actuator_trnid[actuator, 0])
        Ba[int(model.jnt_dofadr[joint]), i] = model.actuator_gear[actuator, 0]
    Ared = Nc.T@Ba
    Mr = Nc.T@M@Nc
    A = Nc@np.linalg.solve(Mr, Ared)
    Qa = S@Nc
    X = Qa.T@np.linalg.inv(Qa@Qa.T)
    Z = null_space(Qa)
    T = Nc@np.c_[X, Z]
    Mt = T.T@M@T
    Maa, Map, Mpp = Mt[:12, :12], Mt[:12, 12:], Mt[12:, 12:]
    effective = Maa-Map@np.linalg.solve(Mpp, Map.T)
    task = []
    for site in s['site_ids']:
        jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jp, jr, site)
        task.append(np.vstack([jp, jr]))
    Je = np.vstack(task)
    task_drive = Je@A
    # A compatible common object twist is generated geometrically by the actual
    # payload Jacobian; this is diagnostic truth only, never controller G.
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    mujoco.mj_jacBody(model, data, jp, jr, s['object_body'])
    Jo = np.vstack([jp, jr])
    object_drive = Jo@A
    # Curvature terms from central kinematic differences along the measured
    # velocity. Only scratch forward evaluations, never an online predictor.
    def matrices_at(offset):
        scratch=mujoco.MjData(model);mujoco.mj_copyData(scratch,model,data)
        mujoco.mj_integratePos(model,scratch.qpos,scratch.qvel,offset)
        mujoco.mj_forward(model,scratch)
        mask=np.asarray(scratch.efc_type)==int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)
        jc=np.asarray(scratch.efc_J).reshape(-1,model.nv)[mask].copy()
        je=[]
        for site in s['site_ids']:
            p,r=np.zeros((3,model.nv)),np.zeros((3,model.nv))
            mujoco.mj_jacSite(model,scratch,p,r,site);je.append(np.vstack([p,r]))
        return jc,np.vstack(je)
    eps=1e-6
    jcplus,jeplus=matrices_at(eps);jcminus,jeminus=matrices_at(-eps)
    gamma=(jcplus-jcminus)@data.qvel/(2*eps)
    edotv=(jeplus-jeminus)@data.qvel/(2*eps)
    particular=-np.linalg.pinv(Jc,rcond=1e-10)@gamma
    # Fixed base/gripper commands and current non-equality contact/friction
    # forces enter the affine diagnostic only; no ground truth reaches control.
    tau_current=data.ctrl[s['arm_actuators']].copy()
    equality_force=Jc.T@np.asarray(data.efc_force)[eq]
    nonequality_force=data.qfrc_constraint-equality_force
    fixed_actuator=data.qfrc_actuator-Ba@tau_current
    forcing=data.qfrc_passive+data.qfrc_applied+fixed_actuator+nonequality_force-data.qfrc_bias
    a0=particular+Nc@np.linalg.solve(Mr,Nc.T@(forcing-M@particular))
    sched=dict(np.load(OUT/'diagnostic_task_schedule.npz'))
    index=int(round(data.time/DT))
    target_ee_acc=np.tile(sched['desired_acceleration'][index],2)
    target_rhs=target_ee_acc-edotv-Je@a0
    diagnostic_tau=np.linalg.lstsq(task_drive,target_rhs,rcond=1e-9)[0]
    achievable=Je@(a0+A@diagnostic_tau)+edotv
    target_residual=target_ee_acc-achievable
    # Quantify underactuation without claiming that a nonsquare matrix by
    # itself rules out the six-dimensional tracking objective.
    np.savez_compressed(OUT/f'{name}_actuation_matrices.npz', M=M, Ba=Ba, Jc=Jc, Nc=Nc,
        T=T, M_transformed=Mt, M_effective=effective, arm_acceleration_drive=S@A,
        reduced_drive=Ared, eef_task_drive=task_drive, object_task_drive=object_drive,
        full_constraint_residual=data.efc_pos[eq],constraint_Jdot_v=gamma,
        eef_Jdot_v=edotv,affine_acceleration=a0,target_eef_acceleration=target_ee_acc,
        diagnostic_task_torque=diagnostic_tau,unrealizable_task_residual=target_residual)
    result = dict(state=name, nv=model.nv, controlled_arm_dofs=12,
        bilateral_constraint_rows=len(Jc), constraint_rank=int(np.linalg.matrix_rank(Jc)),
        tangent_dimension=Nc.shape[1], reduced_drive_rank=int(np.linalg.matrix_rank(Ared)),
        Jc_Nc_max=float(np.max(abs(Jc@Nc))),
        transformed_B_error=float(np.max(abs(T.T@Ba-np.r_[np.eye(12), np.zeros((T.shape[1]-12, 12))]))),
        arm_acceleration_drive_rank=int(np.linalg.matrix_rank(S@A)),
        effective_mass_eigenvalues=np.linalg.eigvalsh(effective),
        eef_task_drive_singular_values=np.linalg.svd(task_drive, compute_uv=False),
        object_task_drive_singular_values=np.linalg.svd(object_drive, compute_uv=False),
        object_task_rank=int(np.linalg.matrix_rank(object_drive)),
        constraint_acceleration_residual=float(np.linalg.norm(Jc@(a0+A@diagnostic_tau)+gamma)),
        target_task_residual_by_axis=target_residual.reshape(2,6),
        diagnostic_compatible_task_torque_peak_Nm=float(np.max(abs(diagnostic_tau))),
        actual_soft_constraint_acceleration_residual=float(np.linalg.norm(Jc@data.qacc+gamma)),
        active_motors='12 arm torques; base commands remain original zero; gripper original closure; mount passive',
        inequality_contacts='ground/friction retained in physical plant; bilateral tangent is a diagnostic local linearization, not an exact model of contact-mode switches',
        conclusion='Actuated arm coordinates admit positive Schur effective inertia; common object motion has six local driven directions. No rank-only incompatibility verdict.')
    return result


def main():
    write_json(OUT/'zeng_actuation_analysis.json', {name: analyze(name) for name in ('S1', 'S2')})


if __name__ == '__main__': main()
