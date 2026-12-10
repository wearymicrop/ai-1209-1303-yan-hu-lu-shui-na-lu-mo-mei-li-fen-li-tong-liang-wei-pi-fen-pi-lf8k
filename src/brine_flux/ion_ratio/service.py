"""Exact rational scaling with huge-offset centering and sentinel/extreme-scale guards."""

from __future__ import annotations

from fractions import Fraction
import math
from typing import Dict, List, Optional, Sequence, Tuple

from brine_flux.pond_state.contracts import ION_CHANNEL_KEYS, MembranePolicyVersion
from brine_flux.saline_feed.contracts import BrineChunk, BrineReading, SalineFeedBatch

from .contracts import (
    IonRatioVector,
    IonScaleGuard,
    IonScaleStats,
    ScaledBrineChunk,
)


def _rational_zscore(val: float, offset: float, spread: float, max_mag: float) -> float:
    f_spread = Fraction(spread)
    if f_spread == 0:
        return 0.0
    ratio = (Fraction(val) - Fraction(offset)) / f_spread
    if ratio > max_mag:
        return max_mag
    if ratio < -max_mag:
        return -max_mag
    result = float(ratio)
    if not math.isfinite(result):
        return math.copysign(max_mag, float(ratio > 0) - 0.5)
    return result


def _exact_channel_center_spread(vals: Sequence[float]) -> Tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    fracs = [Fraction(v) for v in vals]
    n = len(fracs)
    mean_f = sum(fracs, Fraction(0)) / n
    if n < 2:
        return float(mean_f), 0.0
    var_f = sum((f - mean_f) ** 2 for f in fracs) / n
    var_float = float(var_f)
    return float(mean_f), math.sqrt(max(0.0, var_float))


class IonRatioScaler:
    """Scales brine membrane channels using exact rational arithmetic and version binding."""

    def __init__(
        self,
        policy: MembranePolicyVersion,
        guard: Optional[IonScaleGuard] = None,
    ) -> None:
        self._policy = policy
        self._guard = guard or IonScaleGuard()
        self._guard.validate()

    @property
    def policy_rev(self) -> str:
        return self._policy.policy_rev

    def scale_chunk(self, chunk: BrineChunk) -> ScaledBrineChunk:
        if chunk.policy_rev != self._policy.policy_rev:
            raise ValueError(
                f"Policy version mismatch: chunk={chunk.policy_rev}, scaler={self._policy.policy_rev}"
            )
        vectors: List[IonRatioVector] = []
        empty_cnt = 0
        sentinel_cnt = 0
        zero_guard_cnt = 0
        extreme_cnt = 0
        missing_tally: Dict[str, int] = {k: 0 for k in ION_CHANNEL_KEYS}

        for row, is_active in zip(chunk.readings, chunk.active_bits):
            if not is_active or row.empty_slot:
                empty_cnt += 1
                continue
            vec, s_hit, z_hit, e_hit = self._encode_reading(row, missing_tally)
            vectors.append(vec)
            sentinel_cnt += s_hit
            zero_guard_cnt += z_hit
            extreme_cnt += e_hit

        stats = IonScaleStats(
            policy_rev=self._policy.policy_rev,
            valid_vectors=len(vectors),
            empty_dropped=empty_cnt,
            sentinel_count=sentinel_cnt,
            zero_spread_guards=zero_guard_cnt,
            extreme_magnitude_hits=extreme_cnt,
            missing_per_channel=missing_tally,
        )
        return ScaledBrineChunk(chunk.chunk_seq, self._policy.policy_rev, tuple(vectors), stats)

    def scale_feed(self, feed: SalineFeedBatch) -> Tuple[ScaledBrineChunk, ...]:
        if feed.policy_rev != self._policy.policy_rev:
            raise ValueError(f"Feed policy_rev={feed.policy_rev} != scaler={self._policy.policy_rev}")
        return tuple(self.scale_chunk(ch) for ch in feed.chunks)

    def calibrate_policy_from_readings(
        self,
        new_policy_rev: str,
        readings: Sequence[BrineReading],
    ) -> MembranePolicyVersion:
        """Compute exact rational channel offsets and spreads ignoring empty/sentinel slots."""
        offsets: Dict[str, float] = {}
        spreads: Dict[str, float] = {}
        for key in ION_CHANNEL_KEYS:
            clean = [
                float(val)
                for row in readings
                if not row.empty_slot
                for val in (row.channel_map().get(key),)
                if self._is_usable(val)
            ]
            mu, sig = _exact_channel_center_spread(clean)
            offsets[key] = mu
            spreads[key] = sig
        return MembranePolicyVersion(
            policy_rev=new_policy_rev,
            offsets=offsets,
            spreads=spreads,
            step_eta=self._policy.step_eta,
            l2_penalty=self._policy.l2_penalty,
            norm_clip=self._policy.norm_clip,
            enabled=True,
        )

    def _encode_reading(
        self,
        row: BrineReading,
        missing_tally: Dict[str, int],
    ) -> Tuple[IonRatioVector, int, int, int]:
        ch_map = row.channel_map()
        scaled_vals: List[float] = []
        flags: List[bool] = []
        s_hits = 0
        z_hits = 0
        e_hits = 0

        for key in ION_CHANNEL_KEYS:
            raw = ch_map.get(key)
            off = float(self._policy.offsets.get(key, 0.0))
            spr = float(self._policy.spreads.get(key, 1.0))

            if not self._is_usable(raw):
                scaled_vals.append(0.0)
                flags.append(True)
                s_hits += 1
                missing_tally[key] += 1
                continue

            v = float(raw)
            if abs(v) >= 1e50 or (0.0 < abs(v) <= 1e-50) or abs(spr) >= 1e50 or (0.0 < abs(spr) <= 1e-50):
                e_hits += 1
            if not math.isfinite(spr) or abs(spr) <= self._guard.min_spread_eps:
                scaled_vals.append(0.0)
                flags.append(False)
                z_hits += 1
                continue

            scaled_vals.append(_rational_zscore(v, off, spr, self._guard.max_magnitude))
            flags.append(False)

        raw_cond = float(row.conductivity_ms) if self._is_usable(row.conductivity_ms) else 0.0
        target = float(row.permeate_lmh) if row.permeate_lmh is not None else 0.0
        vec = IonRatioVector(
            reading_key=row.reading_key,
            housing_id=row.housing_id,
            captured_at=row.captured_at,
            policy_rev=self._policy.policy_rev,
            scaled_channels=tuple(scaled_vals),
            sentinel_flags=tuple(flags),
            permeate_lmh=target,
            raw_conductivity_ms=raw_cond,
            valid=True,
        )
        return vec, s_hits, z_hits, e_hits

    def _is_usable(self, val: Optional[float]) -> bool:
        return val is not None and math.isfinite(val) and val > self._guard.sentinel_threshold
