"""Actual serialized N-party100Hz messages; no plant/runtime dependencies."""
from dataclasses import dataclass
import struct
import numpy as np

HEADER=struct.Struct('<IIQdII') # sender,sequence,tick,time,kind,valid =32bytes


@dataclass(frozen=True)
class Message:
    sender:int
    sequence:int
    tick:int
    timestamp:float
    kind:int
    values:np.ndarray
    valid:int=1

    def __post_init__(self):
        size={1:13,2:30}.get(self.kind)
        a=np.asarray(self.values,dtype='<f8').reshape(-1)
        if size is None or a.size!=size or not np.isfinite(a).all() or self.sender<0 or self.tick<0 or self.tick%10 or self.sequence!=self.tick//10 or not np.isfinite(self.timestamp) or self.valid!=1:
            raise ValueError('invalid coordinated packet')
        a=a.copy();a.setflags(write=False);object.__setattr__(self,'values',a)

    @property
    def wire_bytes(self):return HEADER.size+self.values.nbytes
    @property
    def eef_pose_world(self):return self.values[:7]
    @property
    def eef_twist_world(self):return self.values[7:13]
    @property
    def sender_arm(self):return self.sender
    @property
    def sequence_id(self):return self.sequence

    def encode(self):return HEADER.pack(self.sender,self.sequence,self.tick,self.timestamp,self.kind,self.valid)+self.values.tobytes()

    @classmethod
    def decode(cls,wire):
        if len(wire)<32:raise ValueError('truncated header')
        sender,seq,tick,timestamp,kind,valid=HEADER.unpack(wire[:32])
        size={1:13,2:30}.get(kind)
        if size is None or len(wire)!=32+8*size:raise ValueError('packet payload size')
        return cls(sender,seq,tick,timestamp,kind,np.frombuffer(wire[32:],dtype='<f8'),valid)


class AlignedRound:
    """One independent receiver; incomplete/mixed/future rounds fail closed.

    The old complete round remains available only through age9. At age10,
    missing coordination raises before any torque output; no silent truth read.
    """
    def __init__(self,n):self.n=n;self.pending={};self.complete=None;self.received=0

    def receive(self,wire,tick):
        m=Message.decode(wire)
        if m.kind!=2 or m.sender>=self.n or m.tick>tick:raise ValueError('foreign/future REF1 packet')
        if tick-m.tick>=10:raise ValueError('stale REF1 arrival')
        if self.complete is not None and m.tick<=self.complete[0]:raise ValueError('duplicate/old round')
        bucket=self.pending.setdefault(m.tick,{})
        if m.sender in bucket:raise ValueError('duplicate sender')
        if bucket and abs(next(iter(bucket.values())).timestamp-m.timestamp)>1e-12:raise ValueError('mixed timestamps')
        bucket[m.sender]=m;self.received+=1
        if len(bucket)==self.n:
            if self.complete is not None and m.tick!=self.complete[0]+10:raise ValueError('skipped round')
            self.complete=(m.tick,tuple(bucket[i] for i in range(self.n)));self.pending={k:v for k,v in self.pending.items() if k>m.tick}

    def sample(self,tick):
        if self.complete is None or not 0<=tick-self.complete[0]<10:raise RuntimeError('missing/future/stale coordinated round; stop before actuation')
        return self.complete
