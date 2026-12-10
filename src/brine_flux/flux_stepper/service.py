"""Policy-bound rational gradient accumulator with L2 clipping and penalty decay."""

from __future__ import annotations

from fractions import Fraction
import math
from typing import List, Optional, Sequence

from brine_flux.membrane_fold.contracts import HousingRationalFold, MembraneFoldResult
from brine_flux.pond_state.contracts import ION_CHANNEL_KEYS, MembranePolicyVersion

from .contracts import (
    FluxModelState,
    FluxUpdateReport,
    PolicySwitchRecord,
    RationalGradBuffer,
)


class FluxWeightStepper:
    """Accumulates exact rational flux gradients with automatic reset on policy_rev change."""

    def __init__(self, policy: MembranePolicyVersion, rev_seq: int = 0) -> None:
        self._policy = policy
        self._dim = len(ION_CHANNEL_KEYS)
        self._buf = self._new_buffer(policy.policy_rev, rev_seq)

    @property
    def policy_rev(self) -> str:
        return self._policy.policy_rev

    @property
    def buffer(self) -> RationalGradBuffer:
        return self._buf

    def activate_policy(self, new_policy: MembranePolicyVersion, rev_seq: int) -> Optional[PolicySwitchRecord]:
        if new_policy.policy_rev == self._policy.policy_rev:
            self._policy = new_policy
            self._buf.rev_seq = rev_seq
            return None
        record = PolicySwitchRecord(
            prior_policy_rev=self._policy.policy_rev,
            active_policy_rev=new_policy.policy_rev,
            dropped_chunks=self._buf.chunks_folded,
            dropped_readings=self._buf.reading_total,
        )
        prev_log = self._buf.switch_log + (record,)
        self._policy = new_policy
        self._buf = self._new_buffer(new_policy.policy_rev, rev_seq, prev_log)
        return record

    def accumulate_fold(self, fold_res: MembraneFoldResult) -> RationalGradBuffer:
        if fold_res.policy_rev != self._buf.policy_rev:
            raise ValueError(
                f"Policy mismatch: buffer={self._buf.policy_rev}, fold={fold_res.policy_rev}"
            )
        if fold_res.valid_count <= 0:
            return self._buf
        self._buf.grad_accum = tuple(
            a + b for a, b in zip(self._buf.grad_accum, fold_res.grad_exact)
        )
        self._buf.bias_accum += fold_res.bias_grad_exact
        self._buf.reading_total += fold_res.valid_count
        self._buf.chunks_folded += 1
        return self._buf

    def accumulate_housing(self, housing: HousingRationalFold, weight: float = 1.0) -> RationalGradBuffer:
        if housing.policy_rev != self._buf.policy_rev:
            raise ValueError(f"Housing policy_rev={housing.policy_rev} != buffer={self._buf.policy_rev}")
        if housing.count_n <= 0 or weight <= 0.0:
            return self._buf
        wf = Fraction(weight)
        self._buf.grad_accum = tuple(
            a + b * wf for a, b in zip(self._buf.grad_accum, housing.grad_sum)
        )
        self._buf.bias_accum += housing.bias_grad_sum * wf
        self._buf.reading_total += housing.count_n
        self._buf.chunks_folded += 1
        return self._buf

    def commit_step(self, current: FluxModelState, next_rev_seq: Optional[int] = None) -> FluxUpdateReport:
        if current.policy_rev != self._policy.policy_rev:
            raise ValueError(
                f"State policy_rev={current.policy_rev} != stepper={self._policy.policy_rev}"
            )
        if len(current.theta) != self._dim:
            raise ValueError(f"Expected {self._dim} theta weights, got {len(current.theta)}")

        switches = self._buf.switch_log
        if self._buf.reading_total <= 0:
            return FluxUpdateReport(
                previous=current,
                updated=current,
                policy_rev=self._policy.policy_rev,
                readings_applied=0,
                raw_l2_norm=0.0,
                clipped_l2_norm=0.0,
                clip_triggered=False,
                mean_grad=tuple(0.0 for _ in range(self._dim)),
                mean_bias_grad=0.0,
                switches=switches,
            )

        n = self._buf.reading_total
        mean_g = [g / n for g in self._buf.grad_accum]
        mean_b = self._buf.bias_accum / n
        sq_norm_f = sum((g * g for g in mean_g), Fraction(0)) + (mean_b * mean_b)
        raw_norm = math.sqrt(max(0.0, float(sq_norm_f)))

        clipped = False
        scale = 1.0
        if self._policy.norm_clip > 0.0 and raw_norm > self._policy.norm_clip:
            scale = self._policy.norm_clip / raw_norm
            clipped = True

        scale_f = Fraction(scale)
        eta_f = Fraction(self._policy.step_eta)
        pen_f = Fraction(self._policy.l2_penalty)
        applied_g = [g * scale_f for g in mean_g]
        applied_b = mean_b * scale_f

        next_theta: List[float] = []
        for j in range(self._dim):
            th_j = Fraction(current.theta[j])
            decayed = th_j * (Fraction(1) - eta_f * pen_f)
            next_theta.append(float(decayed - eta_f * applied_g[j]))
        next_offset = float(Fraction(current.offset_lmh) - eta_f * applied_b)

        target_seq = current.rev_seq + 1 if next_rev_seq is None else next_rev_seq
        used = self._buf.reading_total
        self._buf = self._new_buffer(self._policy.policy_rev, target_seq)

        updated = FluxModelState(self._policy.policy_rev, target_seq, tuple(next_theta), next_offset)
        return FluxUpdateReport(
            previous=current,
            updated=updated,
            policy_rev=self._policy.policy_rev,
            readings_applied=used,
            raw_l2_norm=raw_norm,
            clipped_l2_norm=raw_norm * scale,
            clip_triggered=clipped,
            mean_grad=tuple(float(g) for g in applied_g),
            mean_bias_grad=float(applied_b),
            switches=switches,
        )

    def clear_buffer(self, rev_seq: Optional[int] = None) -> None:
        seq = self._buf.rev_seq if rev_seq is None else rev_seq
        self._buf = self._new_buffer(self._policy.policy_rev, seq)

    def _new_buffer(
        self,
        policy_rev: str,
        rev_seq: int,
        switches: Sequence[PolicySwitchRecord] = (),
    ) -> RationalGradBuffer:
        zeros = tuple(Fraction(0) for _ in range(self._dim))
        return RationalGradBuffer(policy_rev, rev_seq, zeros, Fraction(0), 0, 0, tuple(switches))
