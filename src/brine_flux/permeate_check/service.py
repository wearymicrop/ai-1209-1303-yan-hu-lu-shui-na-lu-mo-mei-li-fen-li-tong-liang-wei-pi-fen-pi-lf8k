"""Permeate flux 5-way equivalence verifier, fault replayer, and O(N) benchmarker."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Dict, List, Mapping, Optional, Sequence

from brine_flux.flux_stepper.contracts import FluxModelState
from brine_flux.flux_stepper.service import FluxWeightStepper
from brine_flux.fouling_fence.contracts import FoulingFenceRules
from brine_flux.fouling_fence.service import MembraneFoulingFence
from brine_flux.ion_ratio.contracts import IonScaleGuard
from brine_flux.ion_ratio.service import IonRatioScaler
from brine_flux.membrane_fold.service import MembraneRationalFolder
from brine_flux.pond_state.contracts import MembranePolicyVersion, PondRevisionConflictError
from brine_flux.pond_state.service import PondStateDB
from brine_flux.saline_feed.contracts import BRINE_MISSING_SENTINEL, BrineReading, EpochGateConfig, SalineFeedBatch
from brine_flux.saline_feed.service import SalineFeedIngestor

from .contracts import (
    CycleBalanceSummary,
    FiveWayParityAudit,
    FluxBenchSnapshot,
    ModeEvaluation,
    ReplayDiagnostics,
)


class PermeateConsistencyChecker:
    """Runs 5-way permutation/batch parity checks, fault replays, and linear benchmarks."""

    def __init__(
        self,
        policy: MembranePolicyVersion,
        fence_rules: Optional[FoulingFenceRules] = None,
    ) -> None:
        self._policy = policy
        self._fence_rules = fence_rules or FoulingFenceRules()

    def build_canonical_feed(
        self,
        cycle_id: str,
        readings: Sequence[Mapping[str, object] | BrineReading],
        start_epoch: int,
        end_epoch: int,
        chunk_size: int = 4,
        pad_tail: bool = False,
    ) -> SalineFeedBatch:
        """Same intake path as the aggregation entry: gating, masking, canonical sort."""
        return SalineFeedIngestor(self._policy).build_feed_batch(
            cycle_id, readings, EpochGateConfig(start_epoch, end_epoch, max(1, int(chunk_size)), pad_tail)
        )

    def evaluate_feed(
        self,
        label: str,
        feed: SalineFeedBatch,
        base_state: FluxModelState,
    ) -> ModeEvaluation:
        """Run scale -> fold -> fence -> step on an already canonicalized feed batch."""
        if feed.policy_rev != self._policy.policy_rev:
            raise ValueError(
                f"Feed policy_rev={feed.policy_rev} != checker={self._policy.policy_rev}"
            )
        scaled = IonRatioScaler(self._policy).scale_feed(feed)
        raw_fold = MembraneRationalFolder(self._policy).fold_chunks(
            scaled, base_state.theta, base_state.offset_lmh
        )
        fenced = MembraneFoulingFence(self._policy, self._fence_rules).inspect_fold(raw_fold)
        stepper = FluxWeightStepper(self._policy, base_state.rev_seq)
        stepper.accumulate_fold(fenced.fenced_fold)
        upd = stepper.commit_step(base_state)
        fld = fenced.fenced_fold
        return ModeEvaluation(
            label, fld.valid_count, upd.updated.theta, upd.updated.offset_lmh,
            fld.channel_means, fld.channel_vars, fld.flux_mean, fld.flux_var, fld.mse_lmh2,
        )

    def evaluate_mode(
        self,
        label: str,
        readings: Sequence[Mapping[str, object] | BrineReading],
        start_epoch: int,
        end_epoch: int,
        base_state: FluxModelState,
        chunk_size: int,
        pad_tail: bool = False,
    ) -> ModeEvaluation:
        feed = self.build_canonical_feed(label, readings, start_epoch, end_epoch, chunk_size, pad_tail)
        return self.evaluate_feed(label, feed, base_state)

    def audit_canonical_feed(
        self,
        feed: SalineFeedBatch,
        base_state: FluxModelState,
        tolerance: float = 1e-12,
        shuffle_seed: int = 130301,
    ) -> FiveWayParityAudit:
        """Five-way parity where every mode re-chunks the *same* canonicalized rows.

        The canonical feed has already applied epoch gating, empty-slot masking and
        the canonical (housing, timestamp, key) ordering, so all five modes consume
        the identical batch of readings and only differ in chunk boundaries/order.
        """
        if feed.policy_rev != self._policy.policy_rev:
            raise ValueError(
                f"Feed policy_rev={feed.policy_rev} != checker={self._policy.policy_rev}"
            )
        ordered = [r for ch in feed.chunks for r, bit in zip(ch.readings, ch.active_bits) if bit]
        reordered = list(ordered)
        random.Random(shuffle_seed).shuffle(reordered)
        anchor_ts = ordered[0].captured_at if ordered else feed.window_start_epoch
        with_empty = list(ordered)
        for idx in range(4):
            with_empty.insert(
                idx * 2,
                {"reading_key": f"PAD-{idx}", "housing_id": "NF-PAD", "captured_at": anchor_ts, "mg_li_ratio": BRINE_MISSING_SENTINEL, "transmembrane_bar": None, "conductivity_ms": float("nan"), "brine_temp_c": BRINE_MISSING_SENTINEL, "permeate_lmh": BRINE_MISSING_SENTINEL, "empty_slot": True},
            )

        plan = [
            ("single_reading", ordered, 1, False),
            ("micro_chunk", ordered, 3, False),
            ("full_cycle", ordered, max(1, len(ordered)), False),
            ("shuffled_housings", reordered, 4, False),
            ("empty_padded", with_empty, 5, True),
        ]
        evals: Dict[str, ModeEvaluation] = {
            name: self.evaluate_feed(
                name,
                self.build_canonical_feed(
                    f"chk-{name}", rows, feed.window_start_epoch, feed.window_end_epoch, csz, pt
                ),
                base_state,
            )
            for name, rows, csz, pt in plan
        }
        return self._summarize_parity(evals, tolerance, feed.fingerprint)

    def audit_five_ways(
        self,
        readings: Sequence[Mapping[str, object] | BrineReading],
        start_epoch: int,
        end_epoch: int,
        base_state: FluxModelState,
        tolerance: float = 1e-12,
        shuffle_seed: int = 130301,
    ) -> FiveWayParityAudit:
        canonical = self.build_canonical_feed(
            "chk-canonical", readings, start_epoch, end_epoch,
            chunk_size=max(1, len(readings)),
        )
        return self.audit_canonical_feed(canonical, base_state, tolerance, shuffle_seed)

    def _summarize_parity(
        self,
        evals: Dict[str, ModeEvaluation],
        tolerance: float,
        fingerprint: str,
    ) -> FiveWayParityAudit:
        ref = evals["full_cycle"]
        t_diff = max(abs(a - b) for ev in evals.values() for a, b in zip(ref.theta, ev.theta))
        o_diff = max(abs(ref.offset_lmh - ev.offset_lmh) for ev in evals.values())
        m_diff = max(
            max(abs(a - b) for a, b in zip(ref.channel_means + ref.channel_vars + (ref.flux_var,), ev.channel_means + ev.channel_vars + (ev.flux_var,)))
            for ev in evals.values()
        )
        ok = t_diff <= tolerance and o_diff <= tolerance and m_diff <= tolerance and all(ev.valid_count == ref.valid_count for ev in evals.values())
        return FiveWayParityAudit(self._policy.policy_rev, tolerance, t_diff, o_diff, m_diff, ok, evals, fingerprint)

    def check_cycle_balance_feed(
        self,
        cycle_id: str,
        feed: SalineFeedBatch,
        pre_state: FluxModelState,
        post_state: FluxModelState,
    ) -> CycleBalanceSummary:
        """Pre/post flux reconciliation over the exact feed batch used by the update."""
        if feed.policy_rev != self._policy.policy_rev:
            raise ValueError(
                f"Feed policy_rev={feed.policy_rev} != checker={self._policy.policy_rev}"
            )
        scaled = IonRatioScaler(self._policy).scale_feed(feed)
        folder = MembraneRationalFolder(self._policy)
        f_pre = folder.fold_chunks(scaled, pre_state.theta, pre_state.offset_lmh)
        f_post = folder.fold_chunks(scaled, post_state.theta, post_state.offset_lmh)
        pre_rmse = math.sqrt(max(0.0, f_pre.mse_lmh2))
        post_rmse = math.sqrt(max(0.0, f_post.mse_lmh2))
        vecs = [v for ch in scaled for v in ch.vectors if v.valid]
        pred_avg = sum(post_state.predict_flux(v.scaled_channels) for v in vecs) / len(vecs) if vecs else 0.0
        return CycleBalanceSummary(
            cycle_id, self._policy.policy_rev, f_pre.valid_count, pre_rmse, post_rmse,
            post_rmse - pre_rmse, f_pre.flux_mean, pred_avg, math.isfinite(post_rmse) and f_pre.valid_count == f_post.valid_count,
        )

    def check_cycle_balance(
        self,
        cycle_id: str,
        readings: Sequence[Mapping[str, object] | BrineReading],
        start_epoch: int,
        end_epoch: int,
        pre_state: FluxModelState,
        post_state: FluxModelState,
    ) -> CycleBalanceSummary:
        feed = self.build_canonical_feed(
            cycle_id, readings, start_epoch, end_epoch, max(1, len(readings))
        )
        return self.check_cycle_balance_feed(cycle_id, feed, pre_state, post_state)

    def run_fault_replay(
        self, readings: Sequence[Mapping[str, object]], start_epoch: int, end_epoch: int, base_state: FluxModelState
    ) -> ReplayDiagnostics:
        audit = self.audit_five_ways(readings, start_epoch, end_epoch, base_state)

        probe_pol = MembranePolicyVersion("offset-nf-v1", {"mg_li_ratio": 0.0, "transmembrane_bar": 0.0, "conductivity_ms": 0.0, "brine_temp_c": 0.0}, {"mg_li_ratio": 1.0, "transmembrane_bar": 1.0, "conductivity_ms": 1.0, "brine_temp_c": 1.0}, 0.01, 0.0, 10.0)
        off_rows = [
            BrineReading(f"O-{i}", "NF-H01" if i < 2 else "NF-H02", start_epoch + i * 20, 1e9 + d, 22.0, 148.0, 21.0, 24.5)
            for i, d in enumerate((3.0, 6.0, 9.0, 12.0))
        ]
        f_off = SalineFeedIngestor(probe_pol).build_feed_batch("off", off_rows, EpochGateConfig(start_epoch, end_epoch, chunk_size=1))
        s_off = IonRatioScaler(probe_pol, IonScaleGuard(max_magnitude=1e12)).scale_feed(f_off)
        fld_off = MembraneRationalFolder(probe_pol).fold_chunks(s_off, (0.0, 0.0, 0.0, 0.0), 24.5)
        expected_var = 11.25
        var_delta = abs(fld_off.channel_vars[0] - expected_var)
        offset_ok = var_delta < 1e-12

        db = PondStateDB(":memory:")
        try:
            db.save_policy_version(self._policy, enable=True)
            c1, r1 = db.persist_cycle_checkpoint(cycle_id="cyc-1", policy_rev=self._policy.policy_rev, theta=base_state.theta, offset_lmh=base_state.offset_lmh, valid_count=8, fingerprint="fp-1", expected_rev_seq=0)
            c1_dup, r2 = db.persist_cycle_checkpoint(cycle_id="cyc-1", policy_rev=self._policy.policy_rev, theta=(9.0, 9.0, 9.0, 9.0), offset_lmh=99.0, valid_count=99, fingerprint="fp-1", expected_rev_seq=0)
            idempotent_ok = (not r1) and r2 and c1.ckpt_id == c1_dup.ckpt_id and c1_dup.theta == base_state.theta

            conflict_ok = False
            try:
                db.persist_cycle_checkpoint(cycle_id="cyc-stale", policy_rev=self._policy.policy_rev, theta=(1.0, 1.0, 1.0, 1.0), offset_lmh=30.0, valid_count=4, fingerprint="fp-s", expected_rev_seq=0, quarantined=[("NF-BAD", "severe_membrane_fouling_outlier", 9.0)])
            except PondRevisionConflictError:
                conflict_ok = len(db.history_checkpoints()) == 1 and len(db.quarantined_housings()) == 0
        finally:
            db.dispose()

        overall = audit.equivalent and offset_ok and idempotent_ok and conflict_ok
        return ReplayDiagnostics(audit.equivalent, var_delta, offset_ok, idempotent_ok, conflict_ok, overall, {"parity": audit.as_summary(), "expected_offset_var": expected_var, "observed_offset_var": fld_off.channel_vars[0]})

    def run_linear_benchmark(self, items_total: int, batches_count: int, base_state: FluxModelState) -> FluxBenchSnapshot:
        batches_count = max(1, batches_count)
        per_cycle = max(1, items_total // batches_count)
        housings = ("NF-H01", "NF-H02", "NF-H03", "NF-H04")
        t0 = 1733720000
        cycles: List[List[BrineReading]] = [
            [
                BrineReading(f"C{c}-{c * per_cycle + i}", housings[(c * per_cycle + i) % 4], t0 + ((c * per_cycle + i) % 5000), 26.0 + ((c * per_cycle + i) % 9) * 0.6, 20.5 + ((c * per_cycle + i) % 7) * 0.5, 140.0 + ((c * per_cycle + i) % 8) * 2.5, 20.0 + ((c * per_cycle + i) % 5) * 0.4, 24.0 + ((c * per_cycle + i) % 6) * 0.25)
                for i in range(per_cycle)
            ]
            for c in range(batches_count)
        ]
        tracemalloc.start()
        t_begin = time.perf_counter()
        cycle_ms: List[float] = []
        done = 0
        for idx, rows in enumerate(cycles):
            ct0 = time.perf_counter()
            self.evaluate_mode(f"bench-{idx}", rows, t0, t0 + 7200, base_state, max(1, per_cycle // 4))
            cycle_ms.append((time.perf_counter() - ct0) * 1000.0)
            done += len(rows)
        dur = max(1e-9, time.perf_counter() - t_begin)
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        cycle_ms.sort()
        p95_idx = min(len(cycle_ms) - 1, int(math.ceil(0.95 * len(cycle_ms))) - 1)
        return FluxBenchSnapshot(done, batches_count, dur, done / dur, cycle_ms[p95_idx], peak_b / 1024.0)
