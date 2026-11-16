"""Independent numerical evaluation: no MuJoCo, runtime or controller imports."""
import csv
import numpy as np
from scipy.spatial.transform import Rotation
from analysis.payload_com_metrics import com_tracking
from .configuration import *

COLUMNS=['Configuration','Phase','Position RMS (mm)','Position Peak (mm)','Orientation RMS (deg)',
         'Internal Force RMS (N)','Internal Moment RMS (N·m)','Torque-rate RMS (N·m/s)']
KEYS=['configuration','phase','position_rms_mm','position_peak_mm','orientation_rms_deg',
      'internal_force_rms_N','internal_moment_rms_Nm','torque_rate_rms_Nm_s']
TITLE='TABLE X. GENERALIZATION RESULTS UNDER DIFFERENT ROBOT NUMBERS AND GRASP CONFIGURATIONS'

def load(path):
    with np.load(path,allow_pickle=False) as z: return {k:z[k] for k in z.files}

def orientation_error(actual,desired):
    return (Rotation.from_quat(desired[:,[1,2,3,0]])*Rotation.from_quat(actual[:,[1,2,3,0]]).inv()).magnitude()

def position_tracking(raw):
    return com_tracking(np.c_[raw['payload_pos'],raw['payload_quat']],
                        np.c_[raw['payload_pos_des'],raw['payload_quat_des']],
                        actual_com_world=raw['payload_COM_world'])

def reconstruct_grasp(points,com):
    count,n,_=points.shape; G=np.tile(np.eye(6),(count,1,n))
    for i in range(n):
        r=points[:,i]-com; b=G[:,3:,6*i:6*i+3]
        b[:,0,1]=-r[:,2]; b[:,0,2]=r[:,1]; b[:,1,0]=r[:,2]
        b[:,1,2]=-r[:,0]; b[:,2,0]=-r[:,1]; b[:,2,1]=r[:,0]
    return G

def recompute_internal(raw,chunk=1000):
    # Same full-row-rank Euclidean map as frozen solve(G G.T, G).
    G=reconstruct_grasp(raw['eef_pose_world'][:,:,:3],raw['payload_COM_world'])
    contacts=raw['physical_contact_wrench']; out=np.empty_like(contacts)
    diagnostics=dict(G_geometry_error=float(np.max(abs(G-raw['grasp_matrix']))),nullspace_residual=0.,
        idempotency_error=0.,pinv_convention_error=0.,minimum_rank=6,minimum_singular_value=1e100)
    n=contacts.shape[1]; identity=np.eye(6*n)
    for start in range(0,len(G),chunk):
        gg=G[start:start+chunk]; fc=contacts[start:start+chunk].reshape(-1,6*n)
        P=identity-np.swapaxes(gg,1,2)@np.linalg.solve(gg@np.swapaxes(gg,1,2),gg)
        fi=(P@fc[:,:,None])[:,:,0]; out[start:start+chunk]=fi.reshape(-1,n,6)
        diagnostics['nullspace_residual']=max(diagnostics['nullspace_residual'],float(np.max(abs(gg@fi[:,:,None]))))
        diagnostics['idempotency_error']=max(diagnostics['idempotency_error'],float(np.max(abs(P@P-P))))
        s=np.linalg.svd(gg,compute_uv=False)
        diagnostics['minimum_rank']=min(diagnostics['minimum_rank'],int(np.min(np.sum(s>1e-12*s[:,:1],axis=1))))
        diagnostics['minimum_singular_value']=min(diagnostics['minimum_singular_value'],float(s.min()))
        # Sample SVD equivalence independently; no new weighted decomposition.
        ps=identity-np.linalg.pinv(gg[0],rcond=1e-12)@gg[0]
        diagnostics['pinv_convention_error']=max(diagnostics['pinv_convention_error'],float(np.max(abs(ps-P[0]))))
    diagnostics['saved_internal_error']=float(np.max(abs(out-raw['physical_internal_wrench'])))
    diagnostics['saved_common_error']=float(np.max(abs((G@contacts.reshape(-1,6*n,1))[:,:,0]-raw['physical_common_wrench'])))
    return out,diagnostics

def metrics(raw,case,internal=None):
    if internal is None: internal,_=recompute_internal(raw)
    n=CASES[case][2]; pos=position_tracking(raw)['error_norm_mm']/1000
    rot=orientation_error(raw['payload_quat'],raw['payload_quat_des'])
    tau=raw['applied_torque']; rate=np.full_like(tau,np.nan); rate[1:]=np.diff(tau,axis=0)/DT
    main=[]; perarm=[]; actuation=[]; validity=[]
    for phase,(lo,hi) in WINDOWS.items():
        mask=(raw['task_tick']>=lo)&(raw['task_tick']<hi); N=int(mask.sum()); expected=hi-lo
        base=dict(case=case,configuration=CASES[case][1],phase=phase,samples=N,expected_samples=expected,complete_window=N==expected)
        # Missing windows are not promoted to official complete statistics.
        if N:
            pe=pos[mask]; re=rot[mask]; fi=internal[mask]; tv=tau[mask]; dv=rate[mask]
            F=np.linalg.norm(fi[:,:,:3],axis=2); M=np.linalg.norm(fi[:,:,3:],axis=2)
            values=dict(position_rms_mm=1000*np.sqrt(np.mean(pe**2)),position_peak_mm=1000*np.max(pe),
                orientation_rms_deg=np.rad2deg(np.sqrt(np.mean(re**2))),orientation_peak_deg=np.rad2deg(np.max(re)),
                internal_force_rms_N=np.sqrt(np.mean(F**2)),internal_moment_rms_Nm=np.sqrt(np.mean(M**2)),
                torque_rms_Nm=np.sqrt(np.mean(tv**2)),torque_rate_rms_Nm_s=np.sqrt(np.mean(dv**2)),
                max_applied_torque_Nm=np.max(abs(tv)),position_exceed_3mm_s=DT*np.sum(pe>.003),orientation_exceed_2deg_s=DT*np.sum(re>np.deg2rad(2)))
            for arm in range(n):
                perarm.append(dict(base,arm=arm+1,force_rms_N=np.sqrt(np.mean(F[:,arm]**2)),force_peak_N=np.max(F[:,arm]),
                    moment_rms_Nm=np.sqrt(np.mean(M[:,arm]**2)),moment_peak_Nm=np.max(M[:,arm]),
                    desired_preload_force_rms_N=np.sqrt(np.mean(np.sum(raw['desired_internal_wrench'][mask,arm,:3]**2,axis=1))),
                    internal_minus_desired_force_rms_N=np.sqrt(np.mean(np.sum((fi[:,arm,:3]-raw['desired_internal_wrench'][mask,arm,:3])**2,axis=1)))))
                for joint in range(6):
                    actuation.append(dict(base,scope='joint',arm=arm+1,joint=joint+1,
                        applied_torque_rms_Nm=np.sqrt(np.mean(tv[:,arm,joint]**2)),
                        applied_torque_rate_rms_Nm_s=np.sqrt(np.mean(dv[:,arm,joint]**2)),
                        max_applied_torque_Nm=np.max(abs(tv[:,arm,joint]))))
                actuation.append(dict(base,scope='arm',arm=arm+1,joint='all',
                    applied_torque_rms_Nm=np.sqrt(np.mean(tv[:,arm]**2)),applied_torque_rate_rms_Nm_s=np.sqrt(np.mean(dv[:,arm]**2)),
                    max_applied_torque_Nm=np.max(abs(tv[:,arm]))))
            actuation.append(dict(base,scope='all',arm='all',joint='all',applied_torque_rms_Nm=values['torque_rms_Nm'],
                applied_torque_rate_rms_Nm_s=values['torque_rate_rms_Nm_s'],max_applied_torque_Nm=values['max_applied_torque_Nm']))
            validity.append(dict(base,**values,finite=bool(raw['finite'][mask].all()),
                weld_all_active=bool(raw['weld_active'][mask].all()),weld_six_rows=bool(np.all(raw['weld_constraint_rows'][mask]==6)),
                weld_residual_peak=float(np.max(abs(raw['weld_constraint_residual'][mask]))),
                solver_warning_count=int(np.max(raw['solver_warning_count'][mask])),
                protection_events=int(np.sum(raw['requested_hard_limit'][mask])),saturation_rows=int(np.sum(np.any(raw['applied_saturation'][mask],axis=(1,2)))),
                reference_monitor_exceeded_rows=int(np.sum(np.any(raw['reference_monitor_exceeded'][mask],axis=1))),
                actual_disturbance_reference_rms_m=float(np.sqrt(np.mean(raw['disturbance_applied_reference'][mask,:,:3]**2))),
                actual_base_mount_translation_rms_m=float(np.sqrt(np.mean(raw['base_mount_qpos'][mask,:,:3]**2)))))
            main.append(dict(base,**values))
        else:
            main.append(dict(base,**{k:None for k in KEYS[2:]}))
    return dict(main=main,perarm=perarm,actuation=actuation,validity=validity)

def write_csv(path,rows,fields=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=fields or list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(safe(rows))

def printable(row):
    return [str(row[k]) if j<2 else ('NA' if row.get(k) is None or not row.get('complete_window',True) else f'{row[k]:.6f}') for j,k in enumerate(KEYS)]

def write_main(out,rows):
    cells=[printable(row) for row in rows]
    write_csv(out/'tables/TABLE_5_4_GENERALIZATION.csv',[dict(zip(COLUMNS,c)) for c in cells],COLUMNS)
    md=TITLE+'\n\n|'+'|'.join(COLUMNS)+'|\n|'+'|'.join(['---']*len(COLUMNS))+'|\n'
    md+='\n'.join('|'+'|'.join(c)+'|' for c in cells)+'\n'
    (out/'tables/TABLE_5_4_GENERALIZATION.md').write_text(md)
    header=['Configuration','Phase','Position RMS (mm)','Position Peak (mm)','Orientation RMS (deg)',
            'Internal Force RMS (N)',r'Internal Moment RMS (N$\cdot$m)',r'Torque-rate RMS (N$\cdot$m/s)']
    tex='\\begin{table*}[t]\n\\centering\n\\caption{'+TITLE+'}\n\\begin{tabular}{llrrrrrr}\n\\hline\n'
    tex+=' & '.join(header)+r' \\'+'\n\\hline\n'
    tex+='\n'.join(' & '.join(c)+r' \\' for c in cells)+'\n\\hline\n\\end{tabular}\n\\end{table*}\n'
    (out/'tables/TABLE_5_4_GENERALIZATION.tex').write_text(tex)
