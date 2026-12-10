"""Contracts for salt-lake brine membrane feed slicing and epoch gating."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


BRINE_MISSING_SENTINEL = -88888.0


@dataclass
class EpochGateConfig:
    start_epoch: int
    end_epoch: int
    chunk_size: int = 4
    pad_tail_chunk: bool = False

    def ensure_valid(self) -> None:
        if self.end_epoch < self.start_epoch:
            raise ValueError("end_epoch must be >= start_epoch")
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")


@dataclass
class BrineReading:
    reading_key: str
    housing_id: str
    captured_at: int
    mg_li_ratio: Optional[float]
    transmembrane_bar: Optional[float]
    conductivity_ms: Optional[float]
    brine_temp_c: Optional[float]
    permeate_lmh: Optional[float]
    empty_slot: bool = False

    def order_key(self) -> Tuple[str, int, str]:
        return (self.housing_id, int(self.captured_at), self.reading_key)

    def channel_map(self) -> Dict[str, Optional[float]]:
        return {
            "mg_li_ratio": self.mg_li_ratio,
            "transmembrane_bar": self.transmembrane_bar,
            "conductivity_ms": self.conductivity_ms,
            "brine_temp_c": self.brine_temp_c,
        }


@dataclass
class EpochRejection:
    reading_key: str
    housing_id: str
    captured_at: int
    tag: str


@dataclass
class BrineChunk:
    chunk_seq: int
    policy_rev: str
    readings: Tuple[BrineReading, ...]
    active_bits: Tuple[bool, ...]

    def valid_total(self) -> int:
        return sum(1 for bit in self.active_bits if bit)


@dataclass
class SalineFeedBatch:
    cycle_id: str
    policy_rev: str
    chunks: Tuple[BrineChunk, ...]
    valid_count: int
    empty_slot_count: int
    future_blocked: Tuple[EpochRejection, ...] = field(default_factory=tuple)
    late_isolated: Tuple[EpochRejection, ...] = field(default_factory=tuple)
    fingerprint: str = ""
    window_start_epoch: int = 0
    window_end_epoch: int = 0
