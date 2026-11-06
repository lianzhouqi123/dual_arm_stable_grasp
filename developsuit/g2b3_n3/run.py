"""Run every authorized stage in order, stop on first failed qualification."""
import argparse
import shutil

from developsuit.g2b2_n3.evaluate import metrics
from .common import *


def short_window(label):
    from .physics import fresh,restore,body_pose,small_motion,segment
    if label=='static':
        require(1,2,3,4,5);rt=fresh('static');anchor=body_pose(rt)
        desired=[(anchor,np.zeros(6),np.zeros(6))]*500;start=8.5;number=6;target='N3_STATIC_500MS.npz'
    else:
        require(1,2,3,4,5,6);rt=restore(OUT/'static/TERMINAL.pkl.gz','short');anchor=body_pose(rt)
        desired=small_motion(anchor);start=9.;number=7;target='N3_SHORT_2S.npz'
    result=segment(rt,label,desired,task_start=start)
    shutil.copy2(OUT/label/'RAW.npz',OUT/target)
    z=load(OUT/target);m=metrics(z)
    balance=float(np.mean(z['Physical_Common_truth'][-100:,2])) if m['samples'] else None
    passed=result['completed'] and m.get('task_tolerance_fraction')==1 and m.get('reference_intervals_passed',False)
    if label=='static':passed &= balance is not None and abs(balance-.25*9.81)<=.25
    write(OUT/(label.upper()+'_METRICS.json'),dict(summary=result,metrics=m,passed=passed,
        mean_last100_vertical_truth_N=balance,gravity_N=.25*9.81))
    gate(number,passed,label.upper()+'_METRICS.json')
    update_failure_gates(result)
    return passed


def update_failure_gates(summary):
    failure=summary.get('failure')
    if failure:
        error=failure['error']
        if 'REFERENCE_' in error:gate(8,False,failure)
        elif 'CONTACT_SCOPE' in error:gate(2,False,failure)
        elif 'OBSERVER_' in error:gate(3,False,failure)


def reference_preflight():
    from .physics import restore,body_pose,task_schedule
    require(1,2,3,4,5,6,7)
    rt=restore(OUT/'static/TERMINAL.pkl.gz','task')
    schedule,burst=task_schedule(body_pose(rt))
    np.savez_compressed(OUT/'TASK_SCHEDULE.npz',**schedule)
    np.savez_compressed(OUT/'TASK_DISTURBANCE_BURST.npz',**burst)
    event_rows={}
    for event in EVENTS:
        k=round(event/DT)
        event_rows[str(event)]={name:schedule[name][max(8500,k-2):k+3] for name in ('desired_pose','desired_twist','desired_acceleration')}
    # This is an audit of known reference generation, with the original G2B2
    # event probes. Future state-dependent HF jets are certified before apply.
    preflight=read('REFERENCE_PREFLIGHT.json')
    finite=all(np.isfinite(schedule[name][8500:]).all() for name in ('desired_pose','desired_twist','desired_acceleration','mount_reference'))
    record=dict(passed=bool(finite and preflight['passed']),finite=finite,
        event_neighborhoods=event_rows,TransitionHF_duration_s=TRANSITION_DURATION,
        declared_scope='8.5–36s GRASPED_COOPERATIVE_TASK; original desired_pose[0:8500] intentionally undefined and never executed by this entry',
        event_s=list(EVENTS),future_state_dependent_reference_certified=False,
        qualification='known generator finite and frozen TransitionHF tests passed; each actual HF/REF1 interval must pass original continuous bridge bounds before torque application',
        nominal_velocity_peak_per_axis=np.max(abs(schedule['desired_twist'][8500:]),axis=0),
        nominal_acceleration_peak_per_axis=np.max(abs(schedule['desired_acceleration'][8500:]),axis=0))
    write(OUT/'TASK_REFERENCE_PREFLIGHT.json',record)
    gate(8,record['passed'],'TASK_REFERENCE_PREFLIGHT.json + per-tick apply safety')
    return record['passed']


def task(label):
    from .physics import restore,segment
    require(1,2,3,4,5,6,7,8)
    rt=restore(OUT/'static/TERMINAL.pkl.gz','task',secondary=label=='T1_FULL_CONTROL')
    schedule=load(OUT/'TASK_SCHEDULE.npz')
    desired=list(zip(*(schedule[k][8500:] for k in ('desired_pose','desired_twist','desired_acceleration'))))
    result=segment(rt,label,desired,task_start=8.5,mount=schedule['mount_reference'][8500:])
    shutil.copy2(OUT/label/'RAW.npz',OUT/('N3_'+label+'.npz'))
    z=load(OUT/label/'RAW.npz');m=metrics(z)
    passed=result['completed'] and m.get('task_tolerance_fraction')==1 and m.get('reference_intervals_passed',False)
    write(OUT/(label+'_METRICS.json'),dict(summary=result,metrics=m,passed=passed))
    if label=='T1_FULL_CONTROL':
        stopped_reference=bool(result.get('failure') and 'REFERENCE_' in result['failure']['error'])
        gate(9,passed,label+'_METRICS.json',status='PASS' if passed else 'NOT_QUALIFIED_REFERENCE_STOP' if stopped_reference else 'FAIL')
    update_failure_gates(result)
    return passed


def finalize():
    from .report import generate
    generate()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=('all','resume','regression','static','short','reference','tasks','finalize'),nargs='?',default='all')
    args=parser.parse_args()
    if args.phase=='finalize':finalize();return
    from .model import audit,contact_scope
    from .qualification import observer_qualification,controller_regression,negative_control
    stages=[('regression',controller_regression),('static',lambda:short_window('static')),
        ('short',lambda:short_window('short')),('reference',reference_preflight),
        ('tasks',lambda:task('T1_FULL_CONTROL') and task('T0_PRIMARY_ONLY'))]
    with configured():
        if args.phase=='all':
            prepare();negative_control()
            if not audit()['passed']:finalize();return
            m,d=make_state();scope=contact_scope(m,d);gate(2,scope['passed'],'INITIAL_CONTACT_SCOPE.json')
            if not scope['passed'] or not observer_qualification():finalize();return
        if args.phase in ('all','resume'):
            if args.phase=='resume':
                require(1,2,3)
                assert not any(v['status']=='FAIL' for v in read('GATE_RESULTS.json')['gates'].values()), 'resume forbidden after qualification failure'
            for name,operation in stages:
                numbers={'regression':5,'static':6,'short':7,'reference':8,'tasks':9}
                if args.phase=='resume' and read('GATE_RESULTS.json')['gates'][f'G{numbers[name]}']['passed']:continue
                if not operation():break
            finalize()
        else:
            dict(stages)[args.phase]()


if __name__=='__main__':main()
