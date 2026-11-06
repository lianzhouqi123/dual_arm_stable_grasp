"""100 Hz paired publish cycles, explicit 1 ms latency, immutable causal packets."""
from __future__ import annotations
import copy
import numpy as np


class CausalBus:
    def __init__(self, period_ticks=10, latency_ticks=1):
        self.period, self.delay = period_ticks, latency_ticks
        self.queue = []
        self.latest = [None, None]
        self.events = []

    def receive(self, tick):
        remaining = []
        for arrival, sender, packet in self.queue:
            if arrival <= tick:
                assert packet['tick'] <= tick-self.delay
                self.latest[1-sender] = packet
            else: remaining.append((arrival, sender, packet))
        self.queue = remaining

    def publish(self, tick, time, packets):
        if tick % self.period: return
        for sender, values in enumerate(packets):
            packet = {k: np.asarray(v, dtype=float).copy() for k, v in values.items()}
            for a in packet.values(): a.setflags(write=False)
            packet.update(tick=int(tick), stamp=float(time), sender=sender)
            nbytes = sum(a.nbytes for a in packet.values() if isinstance(a, np.ndarray))+24
            self.queue.append((tick+self.delay, sender, packet))
            self.events.append(dict(tick=tick, sender=sender, receiver=1-sender,
                stamp=time, arrival_tick=tick+self.delay, payload_bytes=nbytes))

    def peer(self, arm): return self.latest[arm]

    def age(self, arm, time):
        peer = self.peer(arm)
        return float(time-peer['stamp']) if peer is not None else -1.

