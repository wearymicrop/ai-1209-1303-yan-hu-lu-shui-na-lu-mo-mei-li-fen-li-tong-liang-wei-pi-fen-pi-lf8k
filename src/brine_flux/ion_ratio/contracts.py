"""Contracts for rational version-locked scaling of salt-lake brine telemetry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass
class IonScaleGuard:
    min_spread_eps: float = 1e-18
    sentinel_threshold: float = -88888.0
    max_magnitude: float = 1e6

    def validate(self) -> None:
        if self.min_spread_eps <= 0.0:
            raise ValueError("min_spread_eps must be > 0")
        if self.max_magnitude <= 0.0:
            raise ValueError("max_magnitude must be > 0")


@dataclass
class IonRatioVector:
    reading_key: str
    housing_id: str
    captured_at: int
    policy_rev: str
    scaled_channels: Tuple[float, ...]
    sentinel_flags: Tuple[bool, ...]
    permeate_lmh: float
    raw_conductivity_ms: float
    valid: bool = True

    def canonical_tuple(self) -> Tuple[str, int, str]:
        return (self.housing_id, int(self.captured_at), self.reading_key)


@dataclass
class IonScaleStats:
    policy_rev: str
    valid_vectors: int
    empty_dropped: int
    sentinel_count: int
    zero_spread_guards: int
    extreme_magnitude_hits: int
    missing_per_channel: Dict[str, int] = field(default_factory=dict)


@dataclass
class ScaledBrineChunk:
    chunk_seq: int
    policy_rev: str
    vectors: Tuple[IonRatioVector, ...]
    stats: IonScaleStats
