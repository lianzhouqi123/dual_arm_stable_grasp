"""Read-only evidence checks for the actual three-method low-rate interfaces."""
from pathlib import Path

import numpy as np

from .composite_metrics import Inputs, safe

CORE_SOURCES = (
    'developsuit/controllers/rbf_v3.py',
    'developsuit/controllers/local_fullband_admittance_fast.py',
    'developsuit/controllers/a4_local_admittance.py',
    'developsuit/controllers/fixed_shape_numerics.py',
    'developsuit/communication/comm100_interface.py',
    'developsuit/p4_s3b/observer.py',
    'developsuit/published_baselines_v2/liu_adapted/controller.py',
    'developsuit/published_baselines_v2/communication.py',
    'developsuit/published_baselines_v2/configuration.py',
    'developsuit/published_baselines_v4/carriero_2025/controller.py',
    'developsuit/published_baselines_v4/carriero_2025/configuration.py',
    'developsuit/assets/robots/mobile_robot.xml',
    'configs/rbf_v3_frozen_config.json',
)


def audit_archive(source, method, inputs=None, k0=200.):
    """Reconstruct cached packets from actual deliveries, including startup."""
    inputs=inputs or Inputs();source=Path(source)
    paths=[source/'raw'/f'{method}_communication_events.json',source/'raw'/f'{method}_control_calls.json',source/'raw'/f'{method}_raw.npz']
    if any(not p.exists() for p in paths):
        return dict(status='NOT_AVAILABLE',missing=[str(p) for p in paths if not p.exists()])
    events,calls=inputs.json(paths[0]),inputs.json(paths[1])
    keys=('time','global_index','communication_age_s','communication_epoch','liu_local_joint_error',
          'liu_correction','correction_update','carriero_estimated_peer','actual_eef_pose',
          'actual_eef_pose_fresh','eval_eef_points_world','eval_observer_timestamp')
    raw=inputs.npz(paths[2],keys)
    times=np.array([c['time'] for c in calls]);ticks=np.array([c['index'] for c in calls])
    sends=[e for e in events if e['event']=='send'];receives=[e for e in events if e['event']=='receive']
    intervals=[np.diff([e['time'] for e in sends if e['sender']==arm]) for arm in range(2)]
    min_interval=min(float(d.min()) for d in intervals)
    max_interval=max(float(d.max()) for d in intervals)
    latency=np.array([e['latency_s'] for e in receives])
    expected_latency=0. if method=='Proposed' else .001
    checks=dict(local_1kHz=bool(len(times)==16500 and np.all(np.diff(ticks)==1) and np.max(abs(np.diff(times)-.001))<1e-8),
        per_sender_at_most_100Hz=min_interval>=.010-1e-8,
        no_missing_publish=all(len(d)==1649 for d in intervals),
        matched_deliveries=len(sends)==len(receives)==3300,
        causal_delivery=bool((latency>=-1e-10).all()),
        declared_latency_matches=bool(np.max(abs(latency-expected_latency))<1e-8))
    cache=np.full((len(times),2),-1.);peer_values=np.zeros((len(times),2,6));have=np.zeros((len(times),2),bool)
    field='xi' if method=='Liu' else 'wrench'
    for receiver in range(2):
        incoming=sorted([e for e in receives if e['receiver']==receiver],key=lambda e:e['time'])
        position=0;last=None
        for k,t in enumerate(times):
            while position<len(incoming) and incoming[position]['time']<=t+1e-10:
                last=incoming[position];position+=1
            if last is not None:
                cache[k,receiver]=t-last['send_stamp'];have[k,receiver]=True
                if method!='Proposed':peer_values[k,receiver]=last['payload'][field]
    result=dict(method=method,source=str(source),checks=checks,control_calls=len(times),send_packets=len(sends),receive_packets=len(receives),
        per_sender_min_interval_s=min_interval,per_sender_max_interval_s=max_interval,
        transport_latency_min_s=float(latency.min()),transport_latency_max_s=float(latency.max()),
        peer_packet_age_min_s=float(cache[have].min()),peer_packet_age_max_s=float(cache[have].max()),
        startup_without_peer_samples=int(np.sum(~have[:,0])),future_physical_state_used=False,
        planned_reference_preview='Known frozen desired trajectory only; no future actual robot state or noise sample enters feedback.')
    if method!='Proposed':
        error=float(np.max(abs(raw['communication_age_s']-cache)))
        result['cache_age_reconstruction_error_s']=error;checks['actual_cache_age_matches_delivery']=error<1e-8
    if method=='Liu':
        correction=np.zeros((2,6));history=[]
        for k in range(len(times)):
            if k%40==0:
                for arm in range(2):
                    if have[k,arm]:correction[arm]=-.5*(raw['liu_local_joint_error'][k,arm]-.2*peer_values[k,arm])
            history.append(correction.copy())
        error=float(np.max(abs(np.array(history)-raw['liu_correction'])))
        checks['Eq9_uses_delivered_peer_and_25Hz_hold']=error<1e-10
        checks['correction_clock']=np.array_equal(raw['correction_update'],np.arange(len(times))%40==0)
        result['cached_peer_law_residual']=error
    elif method=='Carriero':
        estimate=np.zeros((2,6));history=[]
        for k in range(len(times)):
            estimate[have[k]]+=.001*k0*(peer_values[k,have[k]]-estimate[have[k]])
            history.append(estimate.copy())
        error=float(np.max(abs(np.array(history)-raw['carriero_estimated_peer'])))
        checks['wrench_estimator_uses_delivered_peer_only']=error<1e-10
        result['cached_peer_law_residual']=error
    else:
        checks['100Hz_epoch_ZOH']=np.array_equal(raw['communication_epoch'],np.arange(len(times))//10*10)
    current=raw['eval_eef_points_world']
    local=raw['actual_eef_pose_fresh' if method=='Proposed' else 'actual_eef_pose'][...,:3]
    result['local_geometry_current_error_m']=float(np.max(abs(local-current)))
    result['local_geometry_previous_frame_error_m']=float(np.max(abs(local[1:]-current[:-1])))
    result['local_geometry_phase']='refreshed current kinematics' if method=='Proposed' else 'previous Euler kinematics cache; q/dq are current, not a uniform state delay'
    age=raw['time'][:,None]-raw['eval_observer_timestamp']
    result['official_observer_age_range_s']=[float(age.min()),float(age.max())]
    result['status']='PASS' if all(checks.values()) else 'FAIL'
    return safe(result)
