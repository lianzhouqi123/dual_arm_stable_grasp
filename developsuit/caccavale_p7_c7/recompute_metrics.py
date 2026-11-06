"""Recompute all formal fields from this package only; no simulation."""
import argparse,json,sys
from pathlib import Path
import numpy as np


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--result-dir',type=Path,required=True);parser.add_argument('--output',type=Path)
    args=parser.parse_args();folder=args.result_dir.resolve();sys.path.insert(0,str(folder/'source_final'))
    from developsuit.published_baselines_v2.summarize import metrics
    records=json.loads((folder/'SHORT_WINDOW_METRICS.json').read_text())['rows'];cache={};details=[]
    for r in records:
        key=r['raw_path']
        if key not in cache:cache[key]=dict(np.load(folder/key))
        z=cache[key];mask=np.arange(len(z['time']))<r['duration_ms'];new=metrics(z,mask)
        bad=[k for k,v in new.items() if not np.isclose(v,r[k],atol=1e-10,rtol=1e-12)]
        assert not bad,(r['state'],r['mode'],r['duration_ms'],bad)
        details.append(dict(state=r['state'],mode=r['mode'],duration_ms=r['duration_ms'],formal_fields=len(new),passed=True))
    for z in cache.values():assert abs(np.einsum('nij,nj->ni',z['P_I'],z['F_contact'])-z['F_I_phys']).max()<1e-10
    output=args.output or folder/'PORTABLE_METRIC_RECOMPUTATION.json'
    output.write_text(json.dumps(dict(passed=True,formal_metric_rows=len(details),branches=len(cache),details=details,
        all_PF_contact_reconstruction_pass=True,simulation_executed=False,old_project_inputs_required=False),indent=2)+'\n')
    print('Portable',len(details),'row formal metric recomputation PASS')


if __name__=='__main__':main()
