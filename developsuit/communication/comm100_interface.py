"""Frozen, self-contained COMM100 packet and causal smoothing interface."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from developsuit.utils.transform_utils import quat_slerp

COMMUNICATION_RATE_HZ = 100.0
LOCAL_CONTROL_RATE_HZ = 1000.0
CAUSAL_SMOOTHING_TIME_S = 0.005


def _array(value, shape: tuple[int, ...], name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64).reshape(shape).copy()
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite with shape {shape}")
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class MinimalEEFPacket:
    """The complete cross-arm packet: timestamp plus EEF pose and twist."""

    sequence_id: int
    tick: int
    timestamp: float
    sender_arm: int
    eef_pose_world: np.ndarray
    eef_twist_world: np.ndarray

    def __post_init__(self) -> None:
        if self.sequence_id < 0 or self.tick < 0 or self.sender_arm not in (0, 1):
            raise ValueError("invalid minimal COMM100 packet header")
        if not np.isfinite(self.timestamp):
            raise ValueError("invalid minimal COMM100 packet timestamp")
        object.__setattr__(self, "eef_pose_world", _array(self.eef_pose_world, (7,), "eef_pose_world"))
        object.__setattr__(self, "eef_twist_world", _array(self.eef_twist_world, (6,), "eef_twist_world"))

    @property
    def payload_float64_count(self) -> int:
        return 13

    @property
    def payload_bytes(self) -> int:
        return 8 * self.payload_float64_count

    @property
    def wire_bytes(self) -> int:
        return self.payload_bytes + 32

    def payload_vector(self) -> np.ndarray:
        return np.r_[self.eef_pose_world, self.eef_twist_world]


@dataclass(frozen=True)
class SmoothedEEFView:
    """Causal local reconstruction of an already received peer packet."""

    eef_pose_world: np.ndarray
    eef_twist_world: np.ndarray
    target_packet_tick: int
    local_tick: int
    interpolation_fraction: float
    smoothstep_fraction: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "eef_pose_world", _array(self.eef_pose_world, (7,), "eef_pose_world"))
        object.__setattr__(self, "eef_twist_world", _array(self.eef_twist_world, (6,), "eef_twist_world"))
        if self.target_packet_tick > self.local_tick:
            raise ValueError("smoothed view cannot target a future packet")
        if not 0.0 <= self.interpolation_fraction <= 1.0 or not 0.0 <= self.smoothstep_fraction <= 1.0:
            raise ValueError("invalid smoothing fraction")


class CausalEEFPacketSmoother:
    """Cubic local transition with shortest-path quaternion SLERP."""

    def __init__(self, smoothing_ticks: int):
        if int(smoothing_ticks) != smoothing_ticks or smoothing_ticks < 0:
            raise ValueError("smoothing_ticks must be a nonnegative integer")
        self.smoothing_ticks = int(smoothing_ticks)
        self._old_pose: np.ndarray | None = None
        self._old_twist: np.ndarray | None = None
        self._target_packet: MinimalEEFPacket | None = None
        self._arrival_tick: int | None = None
        self.receive_count = 0
        self.future_packet_access_count = 0

    @staticmethod
    def _smoothstep(alpha: float) -> float:
        value = float(np.clip(alpha, 0.0, 1.0))
        return value * value * (3.0 - 2.0 * value)

    def _sample_arrays(self, local_tick: int) -> tuple[np.ndarray, np.ndarray, float, float]:
        if self._target_packet is None or self._arrival_tick is None or self._old_pose is None or self._old_twist is None:
            raise RuntimeError("smoother has not received an initial packet")
        if local_tick < self._arrival_tick:
            self.future_packet_access_count += 1
            raise ValueError("local tick precedes last packet arrival")
        alpha = 1.0 if self.smoothing_ticks == 0 else float(np.clip(
            (local_tick - self._arrival_tick) / self.smoothing_ticks, 0.0, 1.0
        ))
        fraction = self._smoothstep(alpha)
        pose = np.empty(7, dtype=np.float64)
        pose[:3] = (1.0 - fraction) * self._old_pose[:3] + fraction * self._target_packet.eef_pose_world[:3]
        pose[3:] = quat_slerp(self._old_pose[3:], self._target_packet.eef_pose_world[3:], fraction, shortestpath=True)
        twist = (1.0 - fraction) * self._old_twist + fraction * self._target_packet.eef_twist_world
        return pose, twist, alpha, fraction

    def receive(self, packet: MinimalEEFPacket, local_tick: int) -> None:
        if packet.tick > local_tick:
            self.future_packet_access_count += 1
            raise ValueError("cannot receive a future packet")
        if self._target_packet is None:
            current_pose = packet.eef_pose_world.copy()
            current_twist = packet.eef_twist_world.copy()
        else:
            current_pose, current_twist, _, _ = self._sample_arrays(local_tick)
        self._old_pose = current_pose
        self._old_twist = current_twist
        self._target_packet = packet
        self._arrival_tick = int(local_tick)
        self.receive_count += 1

    def sample(self, local_tick: int) -> SmoothedEEFView:
        pose, twist, alpha, fraction = self._sample_arrays(local_tick)
        assert self._target_packet is not None
        return SmoothedEEFView(pose, twist, self._target_packet.tick, int(local_tick), alpha, fraction)

__all__ = [
    "CAUSAL_SMOOTHING_TIME_S",
    "COMMUNICATION_RATE_HZ",
    "CausalEEFPacketSmoother",
    "LOCAL_CONTROL_RATE_HZ",
    "MinimalEEFPacket",
    "SmoothedEEFView",
]
