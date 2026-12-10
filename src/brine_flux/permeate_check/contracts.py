"""Contracts for permeate flux reconciliation, 5-way parity, and benchmarks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass
class ModeEvaluation:
    label: str
    valid_count: int
    theta: Tuple[float, ...]
    offset_lmh: float
    channel_means: Tuple[float, ...]
    channel_vars: Tuple[float, ...]
    flux_mean: float
    flux_var: float
    mse_lmh2: float


@dataclass
class FiveWayParityAudit:
    policy_rev: str
    tolerance: float
    theta_max_diff: float
    offset_max_diff: float
    moment_max_diff: float
    equivalent: bool
    evaluations: Dict[str, ModeEvaluation] = field(default_factory=dict)
    readings_fingerprint: str = ""

    def as_summary(self) -> Dict[str, object]:
        return {
            "policy_rev": self.policy_rev,
            "tolerance": self.tolerance,
            "theta_max_diff": self.theta_max_diff,
            "offset_max_diff": self.offset_max_diff,
            "moment_max_diff": self.moment_max_diff,
            "equivalent": self.equivalent,
            "modes": sorted(self.evaluations),
            "readings_fingerprint": self.readings_fingerprint,
        }


@dataclass
class CycleBalanceSummary:
    cycle_id: str
    policy_rev: str
    valid_readings: int
    pre_rmse_lmh: float
    post_rmse_lmh: float
    rmse_shift: float
    actual_mean_lmh: float
    predicted_mean_lmh: float
    reconciled: bool


@dataclass
class FluxBenchSnapshot:
    readings_total: int
    cycles_run: int
    duration_sec: float
    readings_per_sec: float
    p95_cycle_ms: float
    peak_mem_kb: float

    def as_summary(self) -> Dict[str, object]:
        return {
            "readings_total": self.readings_total,
            "cycles_run": self.cycles_run,
            "duration_sec": round(self.duration_sec, 6),
            "readings_per_sec": round(self.readings_per_sec, 2),
            "p95_cycle_ms": round(self.p95_cycle_ms, 4),
            "peak_mem_kb": round(self.peak_mem_kb, 2),
        }


@dataclass
class ReplayDiagnostics:
    five_way_ok: bool
    offset_var_delta: float
    offset_ok: bool
    idempotent_ok: bool
    conflict_rollback_ok: bool
    overall_ok: bool
    extra: Dict[str, object] = field(default_factory=dict)
