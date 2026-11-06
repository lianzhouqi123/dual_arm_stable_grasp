import json,shutil,subprocess,sys
import mujoco
import numpy as np
from .common import *
from .controller import rot
from developsuit.published_baselines_v2.common import load_data,clone_setup,Measurements,platform_support


def main():
    OUT.mkdir(parents=True,exist_ok=True);audit=OUT/'shared_audit';audit.mkdir(exist_ok=True)
    before=audit/'PROTECTED_BEFORE.json'
    if not before.exists():write_json(before,dict(recorded_at=now(),git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),files=protected()))
    verify()
    paper=audit/'paper';paper.mkdir(exist_ok=True)
    shutil.copyfile(PAPER,paper/'Caccavale_2008.pdf')
    subprocess.run(['pdftotext','-layout',str(PAPER),str(paper/'full_text_layout.txt')],check=True)
    write_json(paper/'SOURCE_INDEX.json',dict(original=str(PAPER.relative_to(ROOT)),sha256=sha(PAPER),pages=11,
        DOI='10.1109/TMECH.2008.2002816',full_text_read=True,core_equation_pages_visually_checked=[577,578,579,580,581,582,583],
        printed_ambiguities=['Eq3 r verbal direction vs Eq7/moment mapping','W inverse not specified numerically; Eq6 retains Euclidean VVdagger','Eq21 K in kinetic term rather than inertial M','SectionVI second Eq22 parameter list clearly belongs to Eq24','Eq22 elastic and gravity/C signs inconsistent with Eq20/23 under stated h direction']))
    subprocess.run(['pdftoppm','-f','2','-l','8','-scale-to','1800','-png',str(PAPER),str(paper/'page')],check=True)
    states={};inertias=[];payload=None
    for name in ['S1','S2']:
        model=mujoco.MjModel.from_xml_path(str(plant.XML_DEFAULT));model.opt.timestep=DT
        path=INPUT/f'{name}_full_mjdata.pkl.gz';data=load_data(path,model);setup=clone_setup(model,data)
        saved=dict(np.load(INPUT/f'{name}_mechanical_state.npz'))
        exact={k:bool(np.array_equal(getattr(data,k),saved[k])) for k in ['qpos','qvel','ctrl','qacc_warmstart','eq_active','sensordata']}
        assert all(exact.values()) and data.eq_active[setup['equality_ids']].all()
        support=platform_support(setup);assert support['support_normal_N']==0 and support['support_normal_impulse_Ns']==0
        io=Measurements(setup);local=io.local()
        if name=='S1':
            inertias=[np.diag(e.mass_qq) for e in local['evaluations']]
            body=setup['object_body'];q=model.body_iquat[body]
            R=rot(np.r_[np.zeros(3),q]);J=R@np.diag(model.body_inertia[body])@R.T
            payload=dict(mass_kg=float(model.body_mass[body]),inertia_object_axes=J.tolist(),com_object_m=model.body_ipos[body].tolist())
        states[name]=dict(time_s=float(data.time),source=str(path.relative_to(ROOT)),sha256=sha(path),restore_exact=exact,
            support=support,both_weld_active=True,actual_sensor_phase='native raw/site/root cached t-1ms; no initial forward',
            Jacobian_min_sigma=[float(np.linalg.svd(e.jacobian_q,compute_uv=False)[-1]) for e in local['evaluations']],
            actual_model_q=local['q'],actual_model_dq=local['dq'])
        folder=OUT/'initial_states'/name;folder.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,folder/'native_mjdata.pkl.gz');shutil.copyfile(INPUT/f'{name}_mechanical_state.npz',folder/'mechanical_state.npz')
    original=dict(PID_P=[77,233,60,25,17,.4],PID_D=[.77,1.55,1,.33,.17,.06],PID_I=[.24,.73,.18,.077,.11,.0027],
        clik_kPp=150.,clik_kPo=50.,clik_kVp=192.,clik_kVo=13.8,
        mass_kg=1.3792,inertia_kg_m2=[.03,.03,.0123],alpha=[1.5]*6,
        D_external=[1300.,1300.,1500.,10.,10.,10.],Kp_external=[650.,650.,800.],Ko_external=[1.5,1.5,10.],
        M_internal=[2.,1.,2.,2.,2.,2.],D_internal=[1000.,1000.,1000.,80.,80.,80.],
        Kp_internal=[370.,500.,370.],Ko_internal=[2.,2.,2.])
    I=np.mean(inertias,axis=0);rate=20.;M=np.zeros((6,6));M[:3,:3]=np.eye(3)*payload['mass_kg'];M[3:,3:]=payload['inertia_object_axes']
    adapted={**original,**payload, 'PID_P':(3*rate**2*I).tolist(),'PID_D':(3*rate*I).tolist(),
        'PID_I':(rate**3*I).tolist(),'object_mass_matrix':M.tolist(),
        'name':'ONE_DIMENSIONAL_ADAPTATION_A1','PID_frozen_effective_joint_inertia_kg_m2':I.tolist(),
        'PID_pole_scale_per_s':rate,'PID_initial_integral_rad_s':[0.]*6,
        'PID_nonlinear_or_gravity_feedforward':False,
        'integrator':'1ms implicit damping / held spring, C and wrench; Lie midpoint orientation and position integration',
        'external_source':'EQ22_PRINTED_NO_SIGN_CORRECTION','grasp_inverse':'explicit Euclidean nullspace Eq6; unvalidated physical stress-optimal load sharing',
        'base_acceleration':'causal previous/current local root twist finite difference; first derivative0, with spatial/classical conversion',
        'gain_configurations_allowed':1,'paper_gains_implemented_not_physically_tuned':True}
    target=OUT/'PARAMETERS_FROZEN_BEFORE_PHYSICS.json'
    source={'controller.py':sha(CODE/'controller.py')}
    record=dict(created_at=now(),original=original,adapted=adapted,controller_sha256=source,
        basis='constant diagonal model inertia, PID characteristic s^3+60s^2+1200s+8000=(s+20)^3 per isolated joint; no online M scaling, no Ours gains/state, no hidden gravity term',
        no_parameter_search=True,original_impedance_and_CLIK_gains_unchanged=True)
    if target.exists():
        old=json.loads(target.read_text());assert old['adapted']==adapted and old['controller_sha256']==source
    else:write_json(target,record)
    write_json(audit/'SNAPSHOT_AUDIT.json',dict(passed=True,states=states,old_control_internal_states_copied=False,only_short_diagnostics=True))
    shutil.copyfile(INPUT/'diagnostic_task_schedule.npz',OUT/'task_schedule.npz')
    write_json(audit/'INPUT_HASHES.json',dict(paper=sha(PAPER),XML=sha(plant.XML_DEFAULT),
        grasp=sha(ROOT/'configs/rbf_v3_grasp_calibration.json'),schedule=sha(INPUT/'diagnostic_task_schedule.npz'),
        frozen_formal_metrics=sha(ROOT/'developsuit/published_baselines_v2/summarize.py'),
        frozen_observer=sha(ROOT/'developsuit/observers/contact_wrench_observer.py')))
    write_json(OUT/'RUN_MANIFEST.json',dict(experiment='P7_C6_CACCAVALE_2008_INITIAL_QUALIFICATION_V1',created_at=now(),python=sys.executable,
        physical_dt_s=DT,control_dt_s=DT,central_both_wrenches_Hz=1000,grasp_preserved=True,
        full36_run=False,older_baselines_reexecuted=False,maximum_adapted_parameter_configurations=1,
        source_warning='Printed Eq22 implementation, its contradictory equilibrium/stiffness conditions tested rather than corrected',
        task='short diagnostic S1=16s,S2=19s; not formal task comparison'))
    print('Initialized; frozen PID model inertias',I.tolist(),'payload',payload,flush=True)


if __name__=='__main__':main()
