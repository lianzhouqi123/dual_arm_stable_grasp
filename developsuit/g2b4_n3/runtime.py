"""Full-state proposal rollback; only certified candidates commit at apply."""
import copy
import gzip
import hashlib
import pickle

from developsuit.g2b3_n3.physics import Runtime as B3Runtime
from developsuit.g2b2_n3.physical import FIELDS
from developsuit.g2b_n3.structures import calibration_n3
from .common import *
from .relative import GovernedReference

OWNED=tuple(k for k in FIELDS if k!='network')+('last_row',)


class Runtime(B3Runtime):
    def __init__(self,*args,governor_enabled=True,**kwargs):
        super().__init__(*args,**kwargs)
        self.governor_enabled=governor_enabled;self._pending=None;self.last_rejection=None
        self._rollback_data=mujoco.MjData(self.model)
        if governor_enabled and self.secondary_enabled:
            self.ref=[GovernedReference(r.grasps,r.com,copy.deepcopy(r.settings),projection='legacy_eef') for r in self.ref]

    def authorize(self):
        if self.phase in ('static','short'):require(1,2,3,4,5)
        elif self.phase=='transition':require(1,2,3,4,5,6)
        elif self.phase=='task':require(1,2,3,4,5,6,7)
        else:raise RuntimeError('G2B4 undeclared physical phase')

    def owned(self):
        # Network records only append. Preserve history once and record deltas
        # rather than copying the entire ever-growing ledger every millisecond.
        return copy.deepcopy({k:getattr(self,k) for k in OWNED}),len(self.network),self.observer.estimate_count

    def install(self,state,network_len,observer_count):
        for k,v in state.items():setattr(self,k,v)
        del self.network[network_len:];self.observer.estimate_count=observer_count

    def compute(self,*args,**kwargs):
        if self._pending is not None:raise RuntimeError('uncommitted proposal already exists')
        before,count,observer_count=self.owned()
        try:
            row=super().compute(*args,**kwargs)
            if self.governor_enabled and self.secondary_enabled:
                governed=np.array([r.governor.last for r in self.ref])
                if not all(np.array_equal(governed[0],v) for v in governed):raise RuntimeError('receiver governor reference disagreement')
                diag=[r.governor.last_diagnostic for r in self.ref]
                row.update(raw_modal_reference=row['REF1']['raw_relative_reference_jet'].copy(),
                    governed_modal_reference=governed[0].copy(),receiver_modal_reference=governed,
                    governor_progress=np.array([d['progress'] for d in diag]),
                    governor_active=np.array([d['active'] for d in diag]),
                    governor_refresh_age_s=np.array([d['exact_target_refresh_age_s'] for d in diag]),
                    governor_raw_position_extrema=diag[0]['raw_position_extrema'],
                    governor_raw_velocity_extrema=diag[0]['raw_velocity_extrema'],
                    governor_modal_quintic=diag[0]['modal_quintic'],
                    governor_reference_error=diag[0]['reference_error'],
                    governor_raw_local_reference=diag[0]['raw_local'])
            else:
                ref=row['REF1']['relative_reference_jet']
                row.update(raw_modal_reference=ref.copy(),governed_modal_reference=ref.copy(),
                    receiver_modal_reference=np.repeat(ref[None],self.n,axis=0),
                    governor_progress=np.ones(self.n),governor_active=np.zeros(self.n,bool),governor_refresh_age_s=np.zeros(self.n),
                    governor_raw_position_extrema=np.zeros((self.n,6)),governor_raw_velocity_extrema=np.zeros((self.n,6)),
                    governor_modal_quintic=np.zeros((6,self.n-1,6)),governor_reference_error=np.zeros_like(ref),
                    governor_raw_local_reference=row['REF1_local_reference_jet'].copy())
            after,_,after_observer=self.owned();delta=self.network[count:].copy()
            self.install(before,count,observer_count)
            self._pending=(row,after,delta,after_observer)
            return row
        except Exception as exc:
            candidate,_,candidate_observer=self.owned()
            self.last_rejection=dict(error=repr(exc),before=before,candidate=candidate,
                candidate_network_delta=self.network[count:].copy(),candidate_observer_count=candidate_observer,
                native_time=float(self.data.time),tick=int(before['tick']))
            self.install(before,count,observer_count)
            raise

    def commit_software(self,row):
        """Offline-only commit without installing torque or advancing physics."""
        if self._pending is None or self._pending[0] is not row:raise RuntimeError('invalid proposal token')
        _,state,delta,observer_count=self._pending
        for k,v in state.items():setattr(self,k,v)
        self.network.extend(delta);self.observer.estimate_count=observer_count;self._pending=None

    def apply(self,row,mount_reference=None):
        self.authorize()
        if self._pending is None or self._pending[0] is not row:raise RuntimeError('missing proposal transaction')
        if not row['reference_bounds_valid']:
            self.last_rejection=dict(error='REFERENCE_TRANSITION_OR_BOUNDS_REJECTED',candidate=self._pending[1],
                candidate_network_delta=self._pending[2],native_time=float(self.data.time),tick=self.tick)
            self._pending=None
            raise RuntimeError('REFERENCE_TRANSITION_OR_BOUNDS_REJECTED')
        before,count,observer_count=self.owned();time=float(self.data.time)
        mujoco.mj_copyData(self._rollback_data,self.model,self.data)
        self.commit_software(row)
        try:super().apply(row,mount_reference)
        except Exception:
            if float(self.data.time)==time:
                mujoco.mj_copyData(self.data,self.model,self._rollback_data)
                self.install(before,count,observer_count)
            raise


def fresh(phase='static',secondary=True,governor=True):
    m,d=make_state();rt=Runtime(m,d,XML,calibration_n3(m),transition_enabled=True,
        secondary_enabled=secondary,governor_enabled=governor)
    rt.phase=phase;rt.acquisition.collect(m,d);return rt


def restore(path,phase,secondary=True,governor=True):
    with gzip.open(path,'rb') as stream:saved=pickle.load(stream)
    data=saved['data'];m=data.model;d=mujoco.MjData(m);mujoco.mj_copyData(d,m,data)
    rt=Runtime(m,d,XML,saved['calibration'],transition_enabled=True,secondary_enabled=secondary,
        governor_enabled=governor,tick=saved['state']['tick'],previous=saved['state']['previous'])
    old_refs=saved['state']['ref']
    for k,v in saved['state'].items():
        if k!='ref':setattr(rt,k,copy.deepcopy(v))
    rt.ref=copy.deepcopy(old_refs)
    if not governor or not secondary:
        from developsuit.g2b_n3.relative import CoordinatedReference
        rt.ref=[]
        for r in old_refs:
            original=CoordinatedReference(r.grasps,r.com,copy.deepcopy(r.settings),projection='legacy_eef')
            original.round=copy.deepcopy(r.round);rt.ref.append(original)
    if governor and secondary and not isinstance(rt.ref[0],GovernedReference):
        new=[]
        for index,r in enumerate(rt.ref):
            governed=GovernedReference(r.grasps,r.com,copy.deepcopy(r.settings),projection='legacy_eef')
            governed.round=copy.deepcopy(r.round)
            # Exact archived last emitted modal jet is stored alongside B3
            # static/task initial states; no q/dq-only history reconstruction.
            source=B3/'static/RAW.npz'
            z=load(source);modal=z['modal_reference'][-1]
            governed.governor.seed(modal,rt.last_reference_jet,rt.tick-1)
            new.append(governed)
        rt.ref=new
    rt.acquisition=copy.deepcopy(saved['acquisition']);rt.observer.estimate_count=saved['observer_count'];rt.phase=phase
    return rt


def snapshot(rt,path,metadata=None):
    with gzip.open(path,'wb',compresslevel=1) as stream:
        pickle.dump(dict(data=rt.data,calibration=rt.calibration,state={k:getattr(rt,k) for k in FIELDS},
            acquisition=rt.acquisition,observer_count=rt.observer.estimate_count,
            metadata=metadata,secondary=rt.secondary_enabled,governor=rt.governor_enabled,
            last_rejection=rt.last_rejection),stream,protocol=5)
