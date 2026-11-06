"""Re-execute saved states and inputs in a fresh result directory."""
import argparse,os,shutil,subprocess,sys
from .common import *

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--include-historical-baseline',action='store_true');args=p.parse_args()
 target=Path(args.output).resolve();target.mkdir(parents=True,exist_ok=False);labels=list(FORMAL_CASES)
 if args.include_historical_baseline:labels.append('N3_SYMMETRIC')
 shutil.copy2(OUT/'FROZEN_CONFIG.json',target/'FROZEN_CONFIG.json')
 for label in labels:
  (target/label).mkdir()
  for name in ('ARCHIVED_INITIAL.pkl.gz','model.xml','TASK_SCHEDULE.npz','INPUT_PROVENANCE.json'):
   shutil.copy2(OUT/label/name,target/label/name)
 env=dict(os.environ,G2G2_OUT=str(target),PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
 processes=[]
 for label in labels:
  stream=(target/(label+'_run.log')).open('w');process=subprocess.Popen([sys.executable,'-B','-u','-m','developsuit.g2g2_a4_n_arm.run',label],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT);processes.append((label,process,stream))
 status={}
 for label,process,stream in processes:status[label]=process.wait();stream.close()
 write(target/'PROCESS_EXIT_CODES.json',status);print(status)
if __name__=='__main__':main()
