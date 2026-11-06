"""Offline continuous quintic bounds for the saved software REF1 reference.

No new integration, projection clipping, gain change or online C2 claim.
"""
from developsuit.controllers.relative_admittance_reference import motion_jets,from_common
from developsuit.controllers.local_admittance_primitives import quintic,bridge_extrema
from .common import *


def run():
    source=OUT/'N3_COMMUNICATION_TIMELINE.npz';a=load(source)
    cal=json.loads((OUT/'FROZEN_N3_CALIBRATION.json').read_text());grasps=np.asarray(cal['grasps']);com=np.asarray(cal['com'])
    H=helmert(3);states=[]
    for jet in a['modal_ref'][:,0]:
        owned=np.einsum('ia,jak->ijk',H,jet);value=[]
        for arm in range(3):
            _,inverse=motion_jets(np.eye(3),np.zeros(3),np.zeros(3),grasps[arm,:3]-com)
            value.append(from_common(*owned[arm],inverse))
        states.append(value)
    states=np.asarray(states);extrema=[]
    for k in range(1,len(states)):
        row=[]
        for arm in range(3):
            bridge=quintic(*states[k-1,arm],*states[k,arm],DT)
            row.append(bridge_extrema(bridge,DT))
        extrema.append(row)
    extrema=np.asarray(extrema);cfg=frozen_config();p=np.asarray(cfg['HF']['displacement']);v=np.asarray(cfg['HF']['velocity'])
    pr=extrema[:,:,0]/p;vr=extrema[:,:,1]/v
    np.savez_compressed(OUT/'N3_OFFLINE_REFERENCE_BOUNDS.npz',tick=a['tick'],local_reference_xva=states,
        interval_start_tick=a['tick'][:-1],interval_extrema=extrema,position_ratio=pr,velocity_ratio=vr,
        displacement_limit=p,velocity_limit=v)
    result=dict(source_sha256=sha(source),intervals=len(extrema),arms=3,dt=DT,
        position_ratio_peak=float(pr.max()),velocity_ratio_peak=float(vr.max()),tested_trace_within_original_caps=bool(pr.max()<=1 and vr.max()<=1),
        online_C2_enabled=False,physical_steps=0,
        scope='offline continuous quintic bridges of saved500tick software reference at static nominal pose, plus separate HF frozen single-step bridge; no general bound certificate, no physical rollout')
    write(OUT/'N3_OFFLINE_REFERENCE_BOUNDS.json',result);print(result,flush=True)


if __name__=='__main__':run()
