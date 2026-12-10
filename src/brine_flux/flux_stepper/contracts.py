"""Contracts for brine flux regression stepping and policy-rev buffer binding."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Tuple


@dataclass
class FluxModelState:
    policy_rev: str
    rev_seq: int
    theta: Tuple[float, ...]
    offset_lmh: float

    def predict_flux(self, scaled_channels: Tuple[float, ...]) -> float:
        acc = Fraction(self.offset_lmh)
        for t, x in zip(self.theta, scaled_channels):
            acc += Fraction(t) * Fraction(x)
        return float(acc)


@dataclass
class PolicySwitchRecord:
    prior_policy_rev: str
    active_policy_rev: str
    dropped_chunks: int
    dropped_readings: int


@dataclass
class RationalGradBuffer:
    policy_rev: str
    rev_seq: int
    grad_accum: Tuple[Fraction, ...]
    bias_accum: Fraction
    reading_total: int = 0
    chunks_folded: int = 0
    switch_log: Tuple[PolicySwitchRecord, ...] = field(default_factory=tuple)


@dataclass
class FluxUpdateReport:
    previous: FluxModelState
    updated: FluxModelState
    policy_rev: str
    readings_applied: int
    raw_l2_norm: float
    clipped_l2_norm: float
    clip_triggered: bool
    mean_grad: Tuple[float, ...]
    mean_bias_grad: float
    switches: Tuple[PolicySwitchRecord, ...] = field(default_factory=tuple)
