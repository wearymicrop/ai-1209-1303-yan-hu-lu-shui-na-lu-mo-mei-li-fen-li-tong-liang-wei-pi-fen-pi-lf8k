"""Exact Fraction sufficient-statistics folder with boundary quantization."""

from __future__ import annotations

from fractions import Fraction
import math
from typing import Dict, Iterable, List, Sequence

from brine_flux.ion_ratio.contracts import IonRatioVector, ScaledBrineChunk
from brine_flux.pond_state.contracts import ION_CHANNEL_KEYS, MembranePolicyVersion

from .contracts import FoldSummaryMetrics, HousingRationalFold, MembraneFoldResult


class MembraneRationalFolder:
    """Folds membrane housing flux sufficient statistics in exact Fraction arithmetic."""

    def __init__(self, policy: MembranePolicyVersion) -> None:
        self._policy = policy
        self._dim = len(ION_CHANNEL_KEYS)

    @property
    def policy_rev(self) -> str:
        return self._policy.policy_rev

    def fold_housing_vectors(
        self,
        housing_id: str,
        vectors: Sequence[IonRatioVector],
        theta: Sequence[float],
        offset_lmh: float,
    ) -> HousingRationalFold:
        if len(theta) != self._dim:
            raise ValueError(f"Expected {self._dim} theta params, got {len(theta)}")
        active = sorted((v for v in vectors if v.valid), key=lambda item: item.canonical_tuple())
        if any(v.policy_rev != self._policy.policy_rev for v in active):
            raise ValueError(f"Vector policy_rev mismatch with folder {self._policy.policy_rev}")
        if not active:
            return self._zero_housing(housing_id)

        th_f = [Fraction(t) for t in theta]
        off_f = Fraction(offset_lmh)
        sx = [Fraction(0)] * self._dim
        sx2 = [Fraction(0)] * self._dim
        grad_f = [Fraction(0)] * self._dim
        sy = Fraction(0)
        sy2 = Fraction(0)
        b_grad = Fraction(0)
        sq_err = Fraction(0)
        err_sum = Fraction(0)

        for vec in active:
            xf = [Fraction(c) for c in vec.scaled_channels]
            yf = Fraction(vec.permeate_lmh)
            sy += yf
            sy2 += yf * yf
            pred = off_f
            for j in range(self._dim):
                sx[j] += xf[j]
                sx2[j] += xf[j] * xf[j]
                pred += th_f[j] * xf[j]
            err = pred - yf
            two_e = err * 2
            err_sum += err
            b_grad += two_e
            sq_err += err * err
            for j in range(self._dim):
                grad_f[j] += two_e * xf[j]

        return HousingRationalFold(
            housing_id=housing_id,
            policy_rev=self._policy.policy_rev,
            count_n=len(active),
            sum_x=tuple(sx),
            sum_x2=tuple(sx2),
            sum_y=sy,
            sum_y2=sy2,
            grad_sum=tuple(grad_f),
            bias_grad_sum=b_grad,
            sq_err_sum=sq_err,
            err_sum=err_sum,
            peak_conductivity_ms=max(v.raw_conductivity_ms for v in active),
            min_flux_lmh=min(v.permeate_lmh for v in active),
            max_flux_lmh=max(v.permeate_lmh for v in active),
        )

    def add_housing_folds(
        self,
        first: HousingRationalFold,
        second: HousingRationalFold,
        merged_id: str = "COMBINED",
    ) -> HousingRationalFold:
        if first.policy_rev != second.policy_rev:
            raise ValueError("Cannot add housing folds across different policy_rev versions")
        if first.count_n == 0:
            return self._retag_fold(second, merged_id)
        if second.count_n == 0:
            return self._retag_fold(first, merged_id)

        return HousingRationalFold(
            housing_id=merged_id,
            policy_rev=first.policy_rev,
            count_n=first.count_n + second.count_n,
            sum_x=tuple(a + b for a, b in zip(first.sum_x, second.sum_x)),
            sum_x2=tuple(a + b for a, b in zip(first.sum_x2, second.sum_x2)),
            sum_y=first.sum_y + second.sum_y,
            sum_y2=first.sum_y2 + second.sum_y2,
            grad_sum=tuple(a + b for a, b in zip(first.grad_sum, second.grad_sum)),
            bias_grad_sum=first.bias_grad_sum + second.bias_grad_sum,
            sq_err_sum=first.sq_err_sum + second.sq_err_sum,
            err_sum=first.err_sum + second.err_sum,
            peak_conductivity_ms=max(first.peak_conductivity_ms, second.peak_conductivity_ms),
            min_flux_lmh=min(first.min_flux_lmh, second.min_flux_lmh),
            max_flux_lmh=max(first.max_flux_lmh, second.max_flux_lmh),
        )

    def fold_chunks(
        self,
        chunks: Iterable[ScaledBrineChunk],
        theta: Sequence[float],
        offset_lmh: float,
    ) -> MembraneFoldResult:
        per_housing: Dict[str, HousingRationalFold] = {}
        for chunk in chunks:
            if chunk.policy_rev != self._policy.policy_rev:
                raise ValueError(f"Chunk policy_rev={chunk.policy_rev} != folder={self._policy.policy_rev}")
            grouped: Dict[str, List[IonRatioVector]] = {}
            for vec in chunk.vectors:
                if vec.valid:
                    grouped.setdefault(vec.housing_id, []).append(vec)
            for hid in sorted(grouped):
                part = self.fold_housing_vectors(hid, grouped[hid], theta, offset_lmh)
                per_housing[hid] = self.add_housing_folds(per_housing[hid], part, hid) if hid in per_housing else part
        return self.quantize_housings(per_housing)

    def quantize_housings(
        self,
        per_housing: Dict[str, HousingRationalFold],
        housing_weights: Dict[str, float] | None = None,
    ) -> MembraneFoldResult:
        ordered = sorted(per_housing)
        z_f = tuple(Fraction(0) for _ in range(self._dim))
        z_flt = tuple(0.0 for _ in range(self._dim))
        if not ordered:
            summary = FoldSummaryMetrics(self._policy.policy_rev, 0, 0, 0.0, 0.0, 0.0, z_flt, z_flt)
            return MembraneFoldResult(self._policy.policy_rev, 0, z_flt, z_flt, 0.0, 0.0, z_f, Fraction(0), z_flt, 0.0, 0.0, {}, summary)

        total_fold = self._zero_housing("ALL")
        w_grads = [Fraction(0)] * self._dim
        w_bias = Fraction(0)

        for hid in ordered:
            hf = per_housing[hid]
            weight = 1.0 if housing_weights is None else float(housing_weights.get(hid, 1.0))
            if weight <= 0.0 or hf.count_n <= 0:
                continue
            total_fold = self.add_housing_folds(total_fold, hf, "ALL")
            w_frac = Fraction(weight)
            for j in range(self._dim):
                w_grads[j] += hf.grad_sum[j] * w_frac
            w_bias += hf.bias_grad_sum * w_frac

        if total_fold.count_n == 0:
            return self.quantize_housings({})

        n = total_fold.count_n
        ch_means = total_fold.quantized_channel_means()
        ch_vars = total_fold.quantized_channel_vars()
        flux_mean = float(total_fold.sum_y / n)
        flux_var = float((total_fold.sum_y2 - (total_fold.sum_y * total_fold.sum_y) / n) / n)
        mse = float(total_fold.sq_err_sum / n)
        grad_q = tuple(float(g) for g in w_grads)
        bias_q = float(w_bias)

        summary = FoldSummaryMetrics(
            self._policy.policy_rev, len(ordered), n, math.sqrt(max(0.0, mse)),
            flux_mean, flux_var, ch_means, ch_vars,
        )
        return MembraneFoldResult(
            self._policy.policy_rev, n, ch_means, ch_vars, flux_mean, flux_var,
            tuple(w_grads), w_bias, grad_q, bias_q, mse, {h: per_housing[h] for h in ordered}, summary,
        )

    def _zero_housing(self, housing_id: str) -> HousingRationalFold:
        zf = tuple(Fraction(0) for _ in range(self._dim))
        return HousingRationalFold(
            housing_id, self._policy.policy_rev, 0, zf, zf, Fraction(0), Fraction(0),
            zf, Fraction(0), Fraction(0), Fraction(0), 0.0, 0.0, 0.0,
        )

    @staticmethod
    def _retag_fold(src: HousingRationalFold, housing_id: str) -> HousingRationalFold:
        return HousingRationalFold(
            housing_id, src.policy_rev, src.count_n, src.sum_x, src.sum_x2, src.sum_y, src.sum_y2,
            src.grad_sum, src.bias_grad_sum, src.sq_err_sum, src.err_sum,
            src.peak_conductivity_ms, src.min_flux_lmh, src.max_flux_lmh,
        )
