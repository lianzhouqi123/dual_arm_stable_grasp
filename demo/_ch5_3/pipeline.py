from __future__ import annotations
import argparse
import datetime
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from .common import ROOT, DEFAULT_OUT, METHODS, HIST, configuration, hashes, read, sha, write
from demo._shared.experiment_scenarios import LEGACY,SCENARIOS,scenario_plan,plan_from_config,run_duration

def prepare(out, methods, seed, scenario=LEGACY):
    if out.exists() and any(out.iterdir()):
        out = out.with_name(out.name+'_'+datetime.datetime.now().strftime('%H%M%S_%f'))
    for protected in ('demo','developsuit','configs','archive','analysis','tests'):
        p=ROOT/protected
        if out==p or out.is_relative_to(p) or p.is_relative_to(out):
            raise ValueError('Output overlaps project source')
    for directory in ('config','configs','raw','tables','figures','audit','logs'):
        (out/directory).mkdir(parents=True,exist_ok=True)
    cfg=configuration(scenario)
    if seed is not None and seed != cfg['white_noise_seed']:
        raise ValueError('Formal task freezes the historical disturbance seed; no seed search')
    write(out/'EXPERIMENT_CONFIGURATION.json',cfg)
    write(out/'config/frozen_experiment_config.json',cfg)
    protected={}
    for folder in ('developsuit','demo','configs','analysis','tests'):
        if not (ROOT/folder).exists(): continue
        for p,h in hashes(ROOT/folder).items(): protected[folder+'/'+p]=h
        shutil.copytree(ROOT/folder,out/'source_snapshot'/folder,
                        ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    provenance={}
    candidates={
        'Liu': dict(Kv=[500000.,200000.,200000.,100.,100.,100.]),
        'Carriero': dict(k0=200., KD=[600.,700.,1000.,29.04,33.88,48.4],
                         KP=[1700.,1500.,1500.,82.28,72.6,72.6],
                         mass_kg=.25, com_object_m=[.02,0.,.008],
                         communication_period_s=.01, communication_delay_s=.001,
                         local_period_s=.001, gravity_measurement_compensation=True),
    }
    files={'Liu':'developsuit/published_baselines_v2/liu_adapted/controller.py',
           'Carriero':'developsuit/published_baselines_v4/carriero_2025/controller.py'}
    for method in ('Liu','Carriero'):
        file=files[method];params=candidates[method]
        write(out/f'configs/{METHODS[method]}.json',params)
        provenance[method]=dict(core=file,sha256=sha(ROOT/file),historical_source=None,
                                parameters=params,standalone=True)
    write(out/'audit/PROTECTED_INPUTS_BEFORE.json',protected)
    write(out/'config/METHOD_PROVENANCE.json',provenance)
    manifest=hashes(out/'source_snapshot')
    write(out/'SOURCE_SNAPSHOT_SHA256.json',manifest)
    write(out/'config/source_hashes.json',manifest)
    write(out/'config/run_manifest.json',dict(run_id=out.name,started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        methods=methods,python=sys.executable,python_version=platform.python_version(),
        entrypoint='demo/demo_ch5_3_comparative_studies.py',metrics='analysis/ch5_3_independent_metrics.py',
        plots='analysis/ch5_3_paper_figures.py',tests='tests/test_ch5_3_comparative_metrics.py',
        from_zero=True,historical_trajectory_reuse=False,controller_mutation=False,workspace_root=str(ROOT),argv=sys.argv))
    return out

def child(out,*args,log):
    script=out/'source_snapshot/demo/demo_ch5_3_comparative_studies.py'
    native=out/'logs'/Path(log).stem
    native.mkdir(exist_ok=True)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
    with (out/'logs'/log).open('w') as stream:
        result=subprocess.run([sys.executable,'-B',str(script),'--out',str(out),*args],
                              cwd=native,env=env,stdout=stream,stderr=subprocess.STDOUT)
    return result.returncode

def offline(out,mode):
    # Assert even accidental physics integration is forbidden during analysis.
    from analysis.offline import no_physics
    with no_physics():
        if mode in ('postprocess','all'):
            from analysis.ch5_3_independent_metrics import postprocess
            postprocess(out)
        if mode in ('plot','all'):
            from analysis.ch5_3_paper_figures import plot
            plot(out)
        if mode in ('verify','all'):
            from analysis.ch5_3_independent_metrics import verify
            result=verify(out)
            if not result['passed']: raise RuntimeError('Independent verification failed; inspect audit JSON')

def main(default_scenario=LEGACY):
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--out',type=Path,default=DEFAULT_OUT)
    p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS))
    p.add_argument('--mode',choices=('run','postprocess','plot','verify'),default='run')
    p.add_argument('--headless',action='store_true',default=True)
    p.add_argument('--seed',type=int,help='Frozen disturbance seed (20261025)')
    p.add_argument('--scenario',choices=SCENARIOS,default=default_scenario)
    p.add_argument('--duration',type=float,help='Optional partial run stop time; default is the selected scenario end')
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--resume-prepared',action='store_true')
    p.add_argument('--worker',choices=METHODS,help=argparse.SUPPRESS)
    p.add_argument('--prepare-worker',action='store_true',help=argparse.SUPPRESS)
    args=p.parse_args();out=args.out.resolve()
    if args.prepare_worker:
        from .recording import preflight
        preflight(out);return
    if args.worker:
        from .recording import worker
        status=worker(out,args.worker,args.duration)
        if status.get('failure'):raise SystemExit(2)
        return
    if args.mode!='run':offline(out,args.mode);return
    if not args.resume_prepared:
        run_duration(args.duration,scenario_plan(args.scenario))
        if args.out==DEFAULT_OUT and args.scenario!=LEGACY:
            out=out.with_name(out.name+'_'+args.scenario)
        out=prepare(out,args.methods,args.seed,args.scenario)
        print('OUTPUT',out,flush=True)
        if child(out,'--prepare-worker',log='preflight.log'):raise RuntimeError('Preflight failed')
    else:
        assert (out/'audit/STRUCTURAL_PREFLIGHT.json').exists()
        assert not any((out/'raw').glob('*_raw.npz')),'Cannot rerun an existing trajectory'
        assert hashes(out/'source_snapshot')==read(out/'SOURCE_SNAPSHOT_SHA256.json')
    plan=plan_from_config(read(out/'EXPERIMENT_CONFIGURATION.json'))
    duration=run_duration(args.duration,plan)
    if args.prepare_only:return
    codes={}
    for method in args.methods:
        print('START',method,flush=True)
        codes[method]=child(out,'--worker',method,'--duration',str(duration),log=method+'.log')
        print('FINISH',method,'exit',codes[method],flush=True)
    write(out/'audit/WORKER_EXIT_CODES.json',codes)
    if any(codes.values()):raise SystemExit(2)
    if duration<plan['duration_s']:
        write(out/'audit/PARTIAL_PREFLIGHT.json',dict(formal=False,scenario=plan['scenario'],duration=duration,methods=args.methods,exit_codes=codes))
        return
    print('SAVED',out,flush=True)
