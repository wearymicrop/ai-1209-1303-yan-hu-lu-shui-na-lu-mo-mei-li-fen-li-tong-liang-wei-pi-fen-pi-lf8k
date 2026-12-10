"""Membrane fouling adjudicator separating sensor/fouling faults from high-salinity tail brine."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

from brine_flux.membrane_fold.contracts import HousingRationalFold, MembraneFoldResult
from brine_flux.membrane_fold.service import MembraneRationalFolder
from brine_flux.pond_state.contracts import MembranePolicyVersion

from .contracts import (
    FenceVerdictReport,
    FoulingFenceRules,
    HousingVerdict,
)


def _median_value(nums: Sequence[float]) -> float:
    ordered = sorted(nums)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


class MembraneFoulingFence:
    """Inspects folded membrane housing statistics to quarantine fouling while retaining tail brine."""

    def __init__(
        self,
        policy: MembranePolicyVersion,
        rules: Optional[FoulingFenceRules] = None,
    ) -> None:
        self._policy = policy
        self._rules = rules or FoulingFenceRules()
        self._rules.check_bounds()
        self._folder = MembraneRationalFolder(policy)

    @property
    def rules(self) -> FoulingFenceRules:
        return self._rules

    def inspect_fold(self, fold_res: MembraneFoldResult) -> FenceVerdictReport:
        if fold_res.policy_rev != self._policy.policy_rev:
            raise ValueError(
                f"Fence policy_rev={self._policy.policy_rev} != fold={fold_res.policy_rev}"
            )
        if not fold_res.per_housing:
            return FenceVerdictReport(
                self._policy.policy_rev, fold_res, (), {}, (), (), (),
                False, "no_valid_readings_in_cycle",
            )

        hids = sorted(fold_res.per_housing)
        resids = [fold_res.per_housing[h].mean_residual_lmh() for h in hids]
        med = _median_value(resids)
        mad = _median_value([abs(r - med) for r in resids])
        sigma = max(self._rules.robust_sigma_floor, 1.4826 * mad)

        verdicts: List[HousingVerdict] = []
        scales: Dict[str, float] = {}
        quarantined: List[str] = []
        downweighted: List[str] = []
        tail_kept: List[str] = []

        for hid in hids:
            hf = fold_res.per_housing[hid]
            z_val = abs(hf.mean_residual_lmh() - med) / sigma
            verdict = self._evaluate_housing(hf, z_val, med, sigma)
            verdicts.append(verdict)
            scales[hid] = verdict.assigned_scale
            if verdict.status == "QUARANTINED":
                quarantined.append(hid)
            elif verdict.status == "DOWNWEIGHTED":
                downweighted.append(hid)
            elif verdict.status == "HIGH_SALINITY_KEPT":
                tail_kept.append(hid)

        fenced = self._folder.quantize_housings(fold_res.per_housing, housing_weights=scales)
        approved = fenced.valid_count > 0 and len(quarantined) < len(hids)
        if approved:
            reject_reason = ""
        elif fenced.valid_count <= 0:
            reject_reason = "all_housings_quarantined_zero_surviving_readings"
        else:
            reject_reason = "all_housings_quarantined"
        return FenceVerdictReport(
            policy_rev=self._policy.policy_rev,
            fenced_fold=fenced,
            verdicts=tuple(verdicts),
            housing_scales=scales,
            quarantined_ids=tuple(quarantined),
            downweighted_ids=tuple(downweighted),
            high_salinity_kept_ids=tuple(tail_kept),
            approved_for_commit=approved,
            reject_reason=reject_reason,
        )

    def count_by_status(self, report: FenceVerdictReport) -> Dict[str, int]:
        tally: Dict[str, int] = {"CLEAN": 0, "HIGH_SALINITY_KEPT": 0, "DOWNWEIGHTED": 0, "QUARANTINED": 0}
        for v in report.verdicts:
            tally[v.status] = tally.get(v.status, 0) + 1
        return tally

    def _evaluate_housing(
        self,
        hf: HousingRationalFold,
        z_val: float,
        robust_median: float,
        robust_sigma: float,
    ) -> HousingVerdict:
        r = self._rules
        mean_r = hf.mean_residual_lmh()
        z_safe = z_val if math.isfinite(z_val) else 999.0
        is_tail = hf.peak_conductivity_ms >= r.high_salinity_ms_floor

        def basis(trigger: str) -> Dict[str, object]:
            """Quantitative evidence behind the ruling, auditable downstream."""
            return {
                "trigger": trigger,
                "robust_median_residual_lmh": robust_median,
                "robust_sigma_lmh": robust_sigma,
                "robust_z_score": z_safe,
                "quarantine_z_threshold": r.quarantine_z,
                "downweight_z_threshold": r.downweight_z,
                "peak_conductivity_ms": hf.peak_conductivity_ms,
                "high_salinity_ms_floor": r.high_salinity_ms_floor,
                "is_high_salinity_tail": is_tail,
                "min_flux_lmh": hf.min_flux_lmh,
                "max_flux_lmh": hf.max_flux_lmh,
                "flux_envelope": [r.min_flux_lmh, r.max_flux_lmh],
                "sample_count": hf.count_n,
            }

        envelope_breach = hf.min_flux_lmh < r.min_flux_lmh or hf.max_flux_lmh > r.max_flux_lmh
        if envelope_breach:
            reason = (
                "high_salinity_tail_confirmed_fouled_physical_envelope_breach"
                if is_tail
                else "flux_physical_envelope_violation"
            )
            return HousingVerdict(
                hf.housing_id, "QUARANTINED", 0.0, z_safe, mean_r,
                hf.peak_conductivity_ms, reason, is_tail, basis("flux_envelope_breach"),
            )
        if not math.isfinite(z_val) or z_val >= r.quarantine_z:
            reason = (
                "high_salinity_tail_confirmed_fouled_outlier"
                if is_tail
                else "severe_membrane_fouling_outlier"
            )
            return HousingVerdict(
                hf.housing_id, "QUARANTINED", 0.0, z_safe, mean_r,
                hf.peak_conductivity_ms, reason, is_tail, basis("robust_z_quarantine"),
            )
        if is_tail:
            # High-salinity suspected-fouling ruling: conductivity crosses the tail
            # floor but residual stays inside the robust envelope, so the regime is a
            # valid high-mineralization operating condition and must not be dropped.
            return HousingVerdict(
                hf.housing_id, "HIGH_SALINITY_KEPT", 1.0, z_safe, mean_r,
                hf.peak_conductivity_ms, "high_salinity_tail_brine_preserved",
                True, basis("high_salinity_tail_retained_inside_envelope"),
            )
        if z_val >= r.downweight_z:
            return HousingVerdict(
                hf.housing_id, "DOWNWEIGHTED", r.downweight_scale, z_safe, mean_r,
                hf.peak_conductivity_ms, "early_scaling_fouling_downweighted",
                False, basis("robust_z_downweight"),
            )
        return HousingVerdict(
            hf.housing_id, "CLEAN", 1.0, z_safe, mean_r,
            hf.peak_conductivity_ms, "membrane_clean",
            False, basis("within_all_envelopes"),
        )
