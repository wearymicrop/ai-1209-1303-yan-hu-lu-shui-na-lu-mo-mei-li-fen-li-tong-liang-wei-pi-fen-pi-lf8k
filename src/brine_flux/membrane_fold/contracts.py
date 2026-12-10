"""Contracts for exact rational sufficient-statistics membrane flux folding."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, Tuple


@dataclass
class HousingRationalFold:
    housing_id: str
    policy_rev: str
    count_n: int
    sum_x: Tuple[Fraction, ...]
    sum_x2: Tuple[Fraction, ...]
    sum_y: Fraction
    sum_y2: Fraction
    grad_sum: Tuple[Fraction, ...]
    bias_grad_sum: Fraction
    sq_err_sum: Fraction
    err_sum: Fraction
    peak_conductivity_ms: float
    min_flux_lmh: float
    max_flux_lmh: float

    def quantized_channel_means(self) -> Tuple[float, ...]:
        if self.count_n <= 0:
            return tuple(0.0 for _ in self.sum_x)
        return tuple(float(sx / self.count_n) for sx in self.sum_x)

    def quantized_channel_vars(self) -> Tuple[float, ...]:
        if self.count_n <= 0:
            return tuple(0.0 for _ in self.sum_x2)
        n = self.count_n
        return tuple(float((sx2 - (sx * sx) / n) / n) for sx, sx2 in zip(self.sum_x, self.sum_x2))

    def mean_residual_lmh(self) -> float:
        return float(self.err_sum / self.count_n) if self.count_n > 0 else 0.0


@dataclass
class FoldSummaryMetrics:
    policy_rev: str
    housing_count: int
    valid_readings: int
    rmse_lmh: float
    mean_flux_lmh: float
    var_flux_lmh2: float
    channel_means: Tuple[float, ...]
    channel_vars: Tuple[float, ...]


@dataclass
class MembraneFoldResult:
    policy_rev: str
    valid_count: int
    channel_means: Tuple[float, ...]
    channel_vars: Tuple[float, ...]
    flux_mean: float
    flux_var: float
    grad_exact: Tuple[Fraction, ...]
    bias_grad_exact: Fraction
    grad_quantized: Tuple[float, ...]
    bias_grad_quantized: float
    mse_lmh2: float
    per_housing: Dict[str, HousingRationalFold] = field(default_factory=dict)
    summary: FoldSummaryMetrics | None = None
