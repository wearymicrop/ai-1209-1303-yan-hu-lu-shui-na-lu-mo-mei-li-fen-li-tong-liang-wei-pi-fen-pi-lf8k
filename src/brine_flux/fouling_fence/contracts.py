"""Contracts for membrane fouling adjudication and high-salinity brine retention."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Literal, Tuple

from brine_flux.membrane_fold.contracts import MembraneFoldResult


HousingStatus = Literal["CLEAN", "HIGH_SALINITY_KEPT", "DOWNWEIGHTED", "QUARANTINED"]

@dataclass
class FoulingFenceRules:
    quarantine_z: float = 5.8
    downweight_z: float = 3.0
    downweight_scale: float = 0.2
    min_flux_lmh: float = 2.0
    max_flux_lmh: float = 92.0
    high_salinity_ms_floor: float = 185.0
    robust_sigma_floor: float = 0.4

    def check_bounds(self) -> None:
        if self.quarantine_z <= self.downweight_z:
            raise ValueError("quarantine_z must be strictly greater than downweight_z")
        if not (0.0 < self.downweight_scale < 1.0):
            raise ValueError("downweight_scale must be inside (0, 1)")


@dataclass
class HousingVerdict:
    housing_id: str
    status: HousingStatus
    assigned_scale: float
    z_value: float
    mean_residual_lmh: float
    peak_conductivity_ms: float
    tag_reason: str
    is_high_salinity_tail: bool = False
    decision_basis: Dict[str, object] = field(default_factory=dict)


@dataclass
class FenceVerdictReport:
    policy_rev: str
    fenced_fold: MembraneFoldResult
    verdicts: Tuple[HousingVerdict, ...]
    housing_scales: Dict[str, float] = field(default_factory=dict)
    quarantined_ids: Tuple[str, ...] = field(default_factory=tuple)
    downweighted_ids: Tuple[str, ...] = field(default_factory=tuple)
    high_salinity_kept_ids: Tuple[str, ...] = field(default_factory=tuple)
    approved_for_commit: bool = True
    reject_reason: str = ""

    def quarantine_rows(self) -> Tuple[Tuple[str, str, float], ...]:
        return tuple(
            (v.housing_id, v.tag_reason, v.z_value)
            for v in self.verdicts
            if v.status == "QUARANTINED"
        )

    def high_salinity_verdicts(self) -> Tuple[HousingVerdict, ...]:
        return tuple(v for v in self.verdicts if v.is_high_salinity_tail)
