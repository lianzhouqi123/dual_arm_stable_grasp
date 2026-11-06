"""Rebuild the saved native bytes without any forward solve or integration."""
import gzip
import pickle

from developsuit.g2a_n3.measurement import NArmWrenchEstimator
from developsuit.g2a_n3.oracles import weld_oracle
from .common import *


def run():
    folder=OUT/'observer_takeover'
    with gzip.open(folder/'NATIVE_BASE.bin.gz','rb') as stream:base=stream.read()
    records=[];errors=[]
    with gzip.open(folder/'NATIVE_TICKS.pkl.gz','rb') as stream:
        while True:
            try:record=pickle.load(stream)
            except EOFError:break
            raw=record['native']
            if record['encoding']=='xor':raw=np.bitwise_xor(np.frombuffer(raw,np.uint8),np.frombuffer(base,np.uint8)).tobytes()
            d=mujoco.MjData.__new__(mujoco.MjData);d.__setstate__(raw);m=d.model
            exact_bytes=d.__getstate__()==raw
            entries=registry(m);oracle=weld_oracle(m,d,entries)
            estimate=NArmWrenchEstimator(m,entries).estimate(record['acquisition'].last_packets)
            diag=record['diagnostic']
            gap=np.array([d.site_xpos[r['payload_site']]-d.site_xpos[r['robot_site']] for r in entries])
            physical=oracle['at_eef'];error=estimate-physical
            expected=-np.cross(gap,physical[:,:3])
            errors.append(dict(index=record['index'],native_bytes_roundtrip_exact=exact_bytes,
                formal_saved_difference=float(np.max(abs(estimate-diag['formal']))),
                oracle_saved_difference=float(np.max(abs(physical-diag['truth'])))))
            records.append(dict(index=record['index'],time=diag['time'],native_available_time=d.time,
                formal=estimate,truth=physical,error=error,weld_gap=gap,
                predicted_soft_weld_moment_error=expected,unexplained_moment_error=error[:,3:]-expected,
                native_qacc=d.qacc.copy(),native_qacc_warmstart=d.qacc_warmstart.copy(),
                native_sensordata=d.sensordata.copy()))
    result=dict(samples=len(records),native_bytes_roundtrip_exact=all(r['native_bytes_roundtrip_exact'] for r in errors),
        formal_saved_difference_peak=max(r['formal_saved_difference'] for r in errors),
        oracle_saved_difference_peak=max(r['oracle_saved_difference'] for r in errors),per_tick=errors,
        no_forward=True,no_integration=True,
        qualification='serialized native bytes roundtrip and diagnostic recomputation only; no claim of bit-exact rerun of future physics')
    arrays={key:np.asarray([r[key] for r in records]) for key in records[0]}
    result['soft_weld_gap_peak_m']=float(np.max(np.linalg.norm(arrays['weld_gap'],axis=2)))
    result['unexplained_moment_component_peak_Nm']=float(np.max(abs(arrays['unexplained_moment_error'])))
    result['passed']=result['native_bytes_roundtrip_exact'] and result['formal_saved_difference_peak']==0 and result['oracle_saved_difference_peak']==0
    write(OUT/'NATIVE_REPLAY_AUDIT.json',result)
    np.savez_compressed(OUT/'OBSERVER_NATIVE_CAUSAL_AUDIT.npz',**arrays)
    print('NATIVE AUDIT',result['passed'],'unexplained moment',result['unexplained_moment_component_peak_Nm'],flush=True)
    return result


if __name__=='__main__':run()
