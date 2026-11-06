from pathlib import Path
from types import SimpleNamespace
from dataclasses import replace
import hashlib
import json
import numpy as np
from demo import demo_local_fullband_admittance_full_demo as demo
from developsuit.g2a_n3.common import ROOT,XML,registry,make_state,sha,write,load

OUT=ROOT/'results/g2b_n3_coordinated_control_architecture_v1'
A8=ROOT/'results/p8_a8_admittance_relative_joint_optimization_v1'
DT=.001


def frozen_config():
    selection=json.loads((A8/'FROZEN_SELECTION.json').read_text())
    archived=json.loads((A8/'full36/OPTIMIZED_FULL36/active/PARAMETERS.json').read_text())
    p=archived['parameters'][0]
    return dict(name='P8_A8_C13_NONLINEAR_D10_EXPLICIT_CANDIDATE',selection=selection,
        gF=selection['theta'][0],kP=selection['theta'][1],kD=selection['theta'][2],ref_hz=2.5,
        HF=p,rho=.6,R1=False,C2=False,dt=DT,comm_ticks=10,smoothing_ticks=5,
        jacobian_damping=.03,reaching_hz=3.,virtual_reference_kappa=2.,
        radial_preload_N=0.,preload_note='actual P8A8 has pinv gravity plus Common effort; G1 radial1N was an offline nullspace test, not a production preload amplitude',
        production_defaults_modified=False,primary_reference='actual current G1 corrected COM-to-EEF code',
        projection_policy='COM_BEFORE_EEF_MAP',legacy_policy='LEGACY_EEF_MEAN_DIAGNOSTIC_ONLY')


def hf_parameters():
    c=frozen_config();p=c['HF'];r=demo._hf_parameters()
    for key in ('wrench_scale','displacement','M','D','k0','ke','velocity'):setattr(r,key,np.asarray(p[key],float).copy())
    r.input_sign=p['input_sign'];r.dt=DT
    r.r1_settings=replace(demo._r1_settings(),enabled=False,c2_checks_enabled=False)
    return r


def helmert(n):
    if int(n)!=n or n<2:raise ValueError('at least two arms required')
    H=np.zeros((n,n-1))
    for column in range(n-1):
        k=column+1;H[:k,column]=1/np.sqrt(k*(k+1));H[k,column]=-k/np.sqrt(k*(k+1))
    return H


def array_digest(a):return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()


def prepare():
    import mujoco,sys,datetime
    OUT.mkdir(parents=True,exist_ok=False)
    hashes={}
    for p in sorted(ROOT.rglob('*')):
        if not p.is_file() or '.git' in p.relative_to(ROOT).parts:continue
        rel=str(p.relative_to(ROOT))
        if rel.startswith(('developsuit/g2b_n3/','results/g2b_n3_coordinated_control_architecture_v1/')):continue
        hashes[rel]=sha(p)
    write(OUT/'PROTECTED_FILES_HASHES.json',dict(before=hashes,count=len(hashes),scope='current session baseline, all existing project files including historical archives'))
    qualification=json.loads((ROOT/'results/g2a_n3_physical_observer_qualification_v1/QUALIFICATION.json').read_text())
    assert qualification['classification']=='G2A-OBSERVER-QUALIFIED'
    g2hash=json.loads((ROOT/'results/g2a_n3_physical_observer_qualification_v1/SOURCE_HASHES.json').read_text())
    essential=['developsuit/g2a_n3/measurement.py','developsuit/p4_s3b/observer.py','developsuit/utils/eef_contact_wrench_observer.py']
    assert all(sha(ROOT/p)==g2hash[p] for p in essential)
    write(OUT/'FROZEN_CONTROLLER_CONFIG.json',frozen_config())
    write(OUT/'EXPERIMENT_MANIFEST.json',dict(name='G2B_N3_COORDINATED_CONTROL_ARCHITECTURE_V1',
        client_date='2026-10-26',timezone='Asia/Shanghai',mujoco=mujoco.__version__,python=sys.version,executable=sys.executable,
        frozen_model=str(XML),model_sha256=sha(XML),G2A=qualification,
        current_demo=dict(HF_M=demo.HF_M,HF_D=demo.HF_D,HF_LINEAR_K=demo.HF_LINEAR_K,
            nonlinear=demo.HF_NONLINEAR_STIFFNESS_ENABLED,white_noise_cutoff=demo.WHITE_NOISE_CUTOFF_HZ,REF1=demo.REF1_ENABLED),
        candidate='explicit archived P8A8 C13; current demo linear low-D remains unchanged',
        physical_permission='no physical integration until B1..B6 structural gates pass; then500ms hold and at most2s smooth motion',
        no_tuning=True,no_36s=True,no_production_mutation=True,
        thresholds=dict(n2_boundary_abs=1e-9,geometry_abs=1e-10,common_motion_abs=1e-10,quaternion_rotation_abs=1e-10,
            torque_limit_Nm=80.,joint_limit_source='G1 ARM_LIMITS',physical_hold_max_position_m=.003,
            physical_hold_max_orientation_rad=float(np.deg2rad(2)),physical_motion_max_position_m=.003,
            physical_motion_max_orientation_rad=float(np.deg2rad(2))),
        known_incompatibility_to_test='original REF1 EEF-mean projection versus required COM projection; never conceal this as floating roundoff'))
    print('Current protected files:',len(hashes),'frozen P8A8 C13; primary Common-projection discrepancy will be tested',flush=True)


if __name__=='__main__':prepare()
