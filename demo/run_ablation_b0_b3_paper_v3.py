"""Run B0--B3 from zero and save experiment data using current source/configs."""
import os,sys

# circle_with_noise：17–25 s 同时跟踪circle并施加滤波白噪声，25 s结束。
# legacy_36s：原circle与disturbance分开的36 s场景。
EXPERIMENT_SCENARIO = "circle_with_noise"
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from demo._ablation_paper_v3.run import main
if __name__=='__main__':main(default_scenario=EXPERIMENT_SCENARIO)
