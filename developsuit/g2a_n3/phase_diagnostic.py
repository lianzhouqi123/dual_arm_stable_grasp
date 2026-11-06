"""Six-step diagnostic used to distinguish primal qacc and actual Euler motion.

Already executed once in this study (6 steps total). This entrypoint refuses
to overwrite that evidence; inspect the JSON or use a fresh isolated study.
"""
from .common import *
from .oracles import payload_balance,weld_oracle
from developsuit.g1_n3.grasp_math import grasp_matrix


def main():
    target=OUT/'PAYLOAD_BALANCE_PHASE_DIAGNOSTIC.json'
    if target.exists():raise FileExistsError('six-step evidence already exists; no extra integration requested')
    m,d=make_state();entries=registry(m);support=d.qfrc_applied.copy();payload=m.body('transport_object').id
    adr=m.joint('transport_object_freejoint').dofadr[0];rows=[]
    for k in range(6):
        mujoco.mj_forward(m,d);velocity=d.qvel.copy();qacc_before=d.qacc.copy()
        mujoco.mj_step(m,d)
        balance=payload_balance(m,d,velocity,support,np.zeros(6));proper=body_vec(m,d,payload,True)
        Q=d.ximat[payload].reshape(3,3);I=Q@np.diag(m.body_inertia[payload])@Q.T;omega=body_vec(m,d,payload)[:3]
        cached=np.r_[m.body_mass[payload]*proper[3:],I@proper[:3]+np.cross(omega,I@omega)]-balance['known_support_COM']
        truth=weld_oracle(m,d,entries);G=grasp_matrix(d.site_xpos[[r['eef'] for r in entries]],d.xipos[payload])
        rows.append(dict(k=k,qacc_post=d.qacc[adr:adr+6].copy(),qacc_before=qacc_before[adr:adr+6],
            inertial_qacc=balance['required_contact_COM'],inertial_cached_cacc=cached,oracle=G@truth['at_eef'].ravel(),
            solver_niter=d.solver_niter.copy(),solver_gradient=np.array([s.gradient for s in d.solver[:10]])))
    write(target,dict(physical_steps=6,rows=rows,model_or_solver_modified=False))


if __name__=='__main__':main()
