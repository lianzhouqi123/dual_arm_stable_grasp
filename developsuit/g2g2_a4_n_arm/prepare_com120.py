"""Resolve the historical O-vs-COM angle mismatch without changing A4 gains."""
import gzip,pickle
from unittest.mock import patch
import numpy as np
from developsuit.g2g1_n_arm import scene
from developsuit.g2b_n3.runtime import Runtime as BaseRuntime
from .common import *

def main():
 label='N3_COM120';folder=OUT/label
 if folder.exists():raise FileExistsError(folder)
 with patch.object(scene,'OUT',OUT):m,d,xml,cal,geom=scene.generate(label,[0,120,240])
 # A newly solved closed-chain state: no old qpos, velocity or learned state is
 # transplanted into the changed geometry. No physical step is taken here.
 base=BaseRuntime(m,d,xml,cal,tick=0,previous=np.zeros(18));base.acquisition.collect(m,d)
 keys=('controller','locals','smoothers','previous','tick','time_origin','last_motion_epoch','read_counts','network')
 s=dict(data=d,calibration=cal,state={k:getattr(base,k) for k in keys},acquisition=base.acquisition,observer_count=base.observer.estimate_count)
 with gzip.open(folder/'ARCHIVED_INITIAL.pkl.gz','wb',compresslevel=1) as stream:pickle.dump(s,stream,protocol=5)
 import shutil
 shutil.copy2(OUT/'N3_SYMMETRIC/TASK_SCHEDULE.npz',folder/'TASK_SCHEDULE.npz')
 write(folder/'INPUT_PROVENANCE.json',dict(initial='new exact-COM120 IK state, no physical initialization; controller at rest before first8.5s task command',
  model='same G2G1 general n generator, unchanged payload and robot structure',schedule='byte copy of historical B7R2 N3 task',
  initial_sha256=sha(folder/'ARCHIVED_INITIAL.pkl.gz'),model_sha256=sha(xml),schedule_sha256=sha(folder/'TASK_SCHEDULE.npz'),
  historical_mechanical_state_match=False,historical_Primary_state_match=False,
  reason='original successful N3 angles are0/120/240 about O, but0/123.811261/236.188739 about COM; exact requested geometry cannot use the old closed-chain state',
  old_trajectory_not_rerun=True,physical_preparation_steps=0))
 print('Exact COM120 new legal IK state saved; no physics or parameter change.',flush=True)
if __name__=='__main__':main()
