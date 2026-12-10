"""Exclusive unit tests for permeate_check (5-way equivalence, fault replay, bench)."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from brine_flux.flux_stepper import FluxModelState
from brine_flux.fouling_fence import FoulingFenceRules
from brine_flux.permeate_check import PermeateConsistencyChecker
from brine_flux.pond_state import MembranePolicyVersion


def _load_brine_fixtures():
    d = Path(__file__).resolve().parents[1] / "data"
    cfg = json.loads((d / "brine_policy.json").read_text(encoding="utf-8"))
    cyc = json.loads((d / "brine_batches.json").read_text(encoding="utf-8"))
    pol = MembranePolicyVersion(
        cfg["policy_rev"], cfg["offsets"], cfg["spreads"],
        cfg["step_eta"], cfg["l2_penalty"], cfg["norm_clip"],
    )
    state = FluxModelState(pol.policy_rev, 0, tuple(cfg["init_theta"]), float(cfg["init_offset_lmh"]))
    rules = FoulingFenceRules(**cfg["fouling_rules"])
    return pol, state, rules, cyc


class TestPermeateConsistencyChecker(unittest.TestCase):
    def test_five_way_permutation_and_batch_parity_is_exact(self) -> None:
        pol, state, rules, cyc = _load_brine_fixtures()
        checker = PermeateConsistencyChecker(pol, rules)
        audit = checker.audit_five_ways(cyc["readings"], cyc["start_epoch"], cyc["end_epoch"], state)
        self.assertTrue(audit.equivalent)
        self.assertEqual(audit.theta_max_diff, 0.0)
        self.assertEqual(audit.offset_max_diff, 0.0)
        self.assertEqual(audit.moment_max_diff, 0.0)
        self.assertEqual(len(audit.evaluations), 5)

    def test_cycle_balance_reduces_post_rmse_and_preserves_counts(self) -> None:
        pol, state, rules, cyc = _load_brine_fixtures()
        checker = PermeateConsistencyChecker(pol, rules)
        ev = checker.evaluate_mode(
            "full_cycle", cyc["readings"], cyc["start_epoch"], cyc["end_epoch"], state, len(cyc["readings"])
        )
        post = FluxModelState(pol.policy_rev, 1, ev.theta, ev.offset_lmh)
        bal = checker.check_cycle_balance(cyc["cycle_id"], cyc["readings"], cyc["start_epoch"], cyc["end_epoch"], state, post)
        self.assertTrue(bal.reconciled)
        self.assertEqual(bal.valid_readings, len(cyc["readings"]))
        self.assertLess(bal.post_rmse_lmh, bal.pre_rmse_lmh)

    def test_fault_replay_confirms_parity_offset_idempotency_and_lock_rollback(self) -> None:
        pol, state, rules, cyc = _load_brine_fixtures()
        checker = PermeateConsistencyChecker(pol, rules)
        diag = checker.run_fault_replay(cyc["readings"], cyc["start_epoch"], cyc["end_epoch"], state)
        self.assertTrue(diag.five_way_ok)
        self.assertTrue(diag.offset_ok)
        self.assertTrue(diag.idempotent_ok)
        self.assertTrue(diag.conflict_rollback_ok)
        self.assertTrue(diag.overall_ok)
        self.assertEqual(diag.offset_var_delta, 0.0)

    def test_linear_benchmark_reports_throughput_p95_and_peak_mem(self) -> None:
        pol, state, rules, _ = _load_brine_fixtures()
        checker = PermeateConsistencyChecker(pol, rules)
        snap = checker.run_linear_benchmark(items_total=240, batches_count=6, base_state=state)
        self.assertEqual(snap.readings_total, 240)
        self.assertGreater(snap.readings_per_sec, 0.0)
        self.assertGreaterEqual(snap.p95_cycle_ms, 0.0)
        self.assertGreater(snap.peak_mem_kb, 0.0)

    def test_multiple_shuffle_seeds_produce_bit_identical_theta(self) -> None:
        pol, state, rules, cyc = _load_brine_fixtures()
        checker = PermeateConsistencyChecker(pol, rules)
        a1 = checker.audit_five_ways(cyc["readings"], cyc["start_epoch"], cyc["end_epoch"], state, shuffle_seed=19)
        a2 = checker.audit_five_ways(cyc["readings"], cyc["start_epoch"], cyc["end_epoch"], state, shuffle_seed=909)
        self.assertEqual(a1.evaluations["shuffled_housings"].theta, a2.evaluations["shuffled_housings"].theta)

    def test_audit_summary_contains_all_five_mode_labels(self) -> None:
        pol, state, rules, cyc = _load_brine_fixtures()
        checker = PermeateConsistencyChecker(pol, rules)
        summary = checker.audit_five_ways(cyc["readings"], cyc["start_epoch"], cyc["end_epoch"], state).as_summary()
        self.assertEqual(len(summary["modes"]), 5)
        self.assertTrue(summary["equivalent"])


if __name__ == "__main__":
    unittest.main()
