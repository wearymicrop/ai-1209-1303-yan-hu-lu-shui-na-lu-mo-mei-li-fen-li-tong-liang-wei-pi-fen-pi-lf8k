"""Integration tests for policy-locked reconciliation, all-quarantine snapshot retention,
and micro/full/shuffled batch equivalence through the aggregation entry."""

from __future__ import annotations

import json
from pathlib import Path
import random
import unittest

from brine_flux.pipeline import BrineFluxCoordinator


def _fixture_cycle() -> dict:
    return json.loads(
        (Path(__file__).resolve().parents[1] / "data" / "brine_batches.json").read_text(encoding="utf-8")
    )


def _policy_v2_payload() -> dict:
    return {
        "policy_rev": "nf-mem-v2",
        "offsets": {"mg_li_ratio": 29.0, "transmembrane_bar": 23.0, "conductivity_ms": 152.0, "brine_temp_c": 22.0},
        "spreads": {"mg_li_ratio": 4.0, "transmembrane_bar": 2.5, "conductivity_ms": 16.0, "brine_temp_c": 3.0},
        "step_eta": 0.02,
        "l2_penalty": 0.001,
        "norm_clip": 3.5,
    }


class TestChunkAndOrderEquivalence(unittest.TestCase):
    def test_single_micro_full_padded_and_shuffled_paths_match_exactly(self) -> None:
        cyc = _fixture_cycle()
        results = []
        for csz, pad in ((1, False), (3, False), (len(cyc["readings"]), False), (5, True)):
            eng = BrineFluxCoordinator(":memory:")
            try:
                out = eng.aggregate_cycle(
                    cycle_id=f"parity-{csz}-{pad}",
                    readings=cyc["readings"],
                    start_epoch=cyc["start_epoch"],
                    end_epoch=cyc["end_epoch"],
                    chunk_size=csz,
                    pad_tail_chunk=pad,
                )
            finally:
                eng.close()
            self.assertTrue(out["committed"])
            results.append((out["checkpoint"]["theta"], out["checkpoint"]["offset_lmh"], out["readings_fingerprint"]))

        shuffled = list(cyc["readings"])
        random.Random(20261210).shuffle(shuffled)
        eng = BrineFluxCoordinator(":memory:")
        try:
            out = eng.aggregate_cycle(
                cycle_id="parity-shuffled",
                readings=shuffled,
                start_epoch=cyc["start_epoch"],
                end_epoch=cyc["end_epoch"],
                chunk_size=3,
            )
        finally:
            eng.close()
        results.append((out["checkpoint"]["theta"], out["checkpoint"]["offset_lmh"], out["readings_fingerprint"]))

        ref_theta, ref_offset, ref_fp = results[0]
        for theta, offset, fp in results[1:]:
            self.assertEqual(theta, ref_theta)
            self.assertEqual(offset, ref_offset)
            self.assertEqual(fp, ref_fp)


class TestPolicyLockedReconciliation(unittest.TestCase):
    def test_verify_uses_same_policy_rev_and_same_readings_fingerprint(self) -> None:
        cyc = _fixture_cycle()
        eng = BrineFluxCoordinator(":memory:")
        try:
            agg = eng.aggregate_cycle(
                cycle_id=cyc["cycle_id"],
                readings=cyc["readings"],
                start_epoch=cyc["start_epoch"],
                end_epoch=cyc["end_epoch"],
                chunk_size=3,
            )
            ver = eng.verify_cycle(
                cycle_id=cyc["cycle_id"],
                readings=cyc["readings"],
                start_epoch=cyc["start_epoch"],
                end_epoch=cyc["end_epoch"],
                chunk_size=3,
            )
            self.assertTrue(ver["five_way"]["equivalent"])
            self.assertEqual(ver["policy_rev"], agg["policy_rev"])
            self.assertEqual(ver["readings_fingerprint"], agg["readings_fingerprint"])
            self.assertTrue(ver["audit_fingerprint_matches_feed"])
            self.assertTrue(ver["update_reconciliation_match"])
        finally:
            eng.close()

    def test_pinned_policy_rev_survives_active_policy_switch(self) -> None:
        cyc = _fixture_cycle()
        eng = BrineFluxCoordinator(":memory:")
        try:
            eng.install_policy(_policy_v2_payload())
            self.assertEqual(eng.state_db.active_policy().policy_rev, "nf-mem-v2")

            v1 = eng.verify_cycle(
                cycle_id="probe-v1",
                readings=cyc["readings"],
                start_epoch=cyc["start_epoch"],
                end_epoch=cyc["end_epoch"],
                policy_rev="nf-mem-v1",
            )
            v2 = eng.verify_cycle(
                cycle_id="probe-v2",
                readings=cyc["readings"],
                start_epoch=cyc["start_epoch"],
                end_epoch=cyc["end_epoch"],
                policy_rev="nf-mem-v2",
            )
            self.assertEqual(v1["policy_rev"], "nf-mem-v1")
            self.assertEqual(v2["policy_rev"], "nf-mem-v2")
            # Fingerprint is policy-bound: same raw readings, different rev -> different fp.
            self.assertNotEqual(v1["readings_fingerprint"], v2["readings_fingerprint"])
            self.assertEqual(v1["five_way"]["readings_fingerprint"], v1["readings_fingerprint"])
            self.assertTrue(v1["update_reconciliation_match"])
            self.assertTrue(v2["update_reconciliation_match"])

            agg = eng.aggregate_cycle(
                cycle_id="pinned-agg",
                readings=cyc["readings"],
                start_epoch=cyc["start_epoch"],
                end_epoch=cyc["end_epoch"],
                policy_rev="nf-mem-v1",
                chunk_size=4,
            )
            ver = eng.verify_cycle(
                cycle_id="pinned-agg",
                readings=cyc["readings"],
                start_epoch=cyc["start_epoch"],
                end_epoch=cyc["end_epoch"],
                policy_rev="nf-mem-v1",
                chunk_size=4,
            )
            self.assertEqual(agg["policy_rev"], "nf-mem-v1")
            self.assertEqual(agg["readings_fingerprint"], ver["readings_fingerprint"])
            self.assertEqual(agg["checkpoint"]["policy_rev"], "nf-mem-v1")
        finally:
            eng.close()


class TestAllQuarantineSnapshotRetention(unittest.TestCase):
    def _all_quarantine_rows(self, cyc: dict) -> list:
        return [
            {**r, "reading_key": f"BAD-{i}", "housing_id": f"NF-Q{i:02d}", "permeate_lmh": 0.4}
            for i, r in enumerate(cyc["readings"][:8])
        ]

    def test_fully_quarantined_cycle_rejects_commit_and_keeps_old_snapshot(self) -> None:
        cyc = _fixture_cycle()
        eng = BrineFluxCoordinator(":memory:")
        try:
            base = eng.aggregate_cycle(
                cycle_id="base-cycle",
                readings=cyc["readings"],
                start_epoch=cyc["start_epoch"],
                end_epoch=cyc["end_epoch"],
            )
            head_before = eng.state_db.latest_checkpoint()
            ckpt_count_before = len(eng.state_db.history_checkpoints())

            rej = eng.aggregate_cycle(
                cycle_id="all-quarantine",
                readings=self._all_quarantine_rows(cyc),
                start_epoch=cyc["start_epoch"],
                end_epoch=cyc["end_epoch"],
            )
            self.assertFalse(rej["committed"])
            self.assertTrue(rej["rejected"])
            self.assertIn("all_housings", rej["reject_reason"])
            # Old snapshot remains the ledger head, rev_seq frozen, no replay receipt.
            head_after = eng.state_db.latest_checkpoint()
            self.assertEqual(head_after.ckpt_id, head_before.ckpt_id)
            self.assertEqual(head_after.rev_seq, head_before.rev_seq)
            self.assertEqual(len(eng.state_db.history_checkpoints()), ckpt_count_before)
            self.assertIsNone(eng.state_db.get_receipt("all-quarantine"))
            self.assertEqual(rej["checkpoint"]["ckpt_id"], base["checkpoint"]["ckpt_id"])

            audits = [a for a in eng.state_db.audit_entries() if a.op_type == "CYCLE_COMMIT_REJECTED"]
            self.assertEqual(len(audits), 1)
            self.assertEqual(audits[0].details["reject_reason"], rej["reject_reason"])
            quarantined = eng.state_db.quarantined_housings()
            self.assertEqual({q.housing_id for q in quarantined}, {f"NF-Q{i:02d}" for i in range(8)})
        finally:
            eng.close()

    def test_repeated_rejected_cycles_never_advance_the_ledger(self) -> None:
        cyc = _fixture_cycle()
        eng = BrineFluxCoordinator(":memory:")
        try:
            eng.aggregate_cycle(
                cycle_id="base-cycle",
                readings=cyc["readings"],
                start_epoch=cyc["start_epoch"],
                end_epoch=cyc["end_epoch"],
            )
            head_id = eng.state_db.latest_checkpoint().ckpt_id
            for idx in range(3):
                rej = eng.aggregate_cycle(
                    cycle_id=f"all-quarantine-{idx}",
                    readings=self._all_quarantine_rows(cyc),
                    start_epoch=cyc["start_epoch"],
                    end_epoch=cyc["end_epoch"],
                )
                self.assertFalse(rej["committed"])
                self.assertEqual(eng.state_db.latest_checkpoint().ckpt_id, head_id)
            self.assertEqual(
                len([a for a in eng.state_db.audit_entries() if a.op_type == "CYCLE_COMMIT_REJECTED"]),
                3,
            )
        finally:
            eng.close()

    def test_cycle_with_no_valid_readings_is_rejected_without_snapshot(self) -> None:
        cyc = _fixture_cycle()
        eng = BrineFluxCoordinator(":memory:")
        try:
            empty = [
                {**r, "reading_key": "", "permeate_lmh": None}
                for r in cyc["readings"][:4]
            ]
            rej = eng.aggregate_cycle(
                cycle_id="no-valid",
                readings=empty,
                start_epoch=cyc["start_epoch"],
                end_epoch=cyc["end_epoch"],
            )
            self.assertFalse(rej["committed"])
            self.assertEqual(rej["reject_reason"], "no_valid_readings_in_cycle")
            self.assertIsNone(eng.state_db.latest_checkpoint())
            self.assertIsNone(eng.state_db.get_receipt("no-valid"))
        finally:
            eng.close()


class TestHighSalinityAdjudicationEvidence(unittest.TestCase):
    def _rows(self) -> list:
        cyc = _fixture_cycle()
        base = cyc["start_epoch"]
        rows = [
            {"reading_key": f"K-{i}", "housing_id": "NF-H01", "captured_at": base + 300 + i * 60,
             "mg_li_ratio": 28.0, "transmembrane_bar": 22.0, "conductivity_ms": 150.0,
             "brine_temp_c": 21.0, "permeate_lmh": 24.5, "empty_slot": False}
            for i in range(4)
        ]
        rows.append(
            {"reading_key": "SALT-1", "housing_id": "NF-SALT", "captured_at": base + 900,
             "mg_li_ratio": 33.0, "transmembrane_bar": 24.0, "conductivity_ms": 196.0,
             "brine_temp_c": 22.6, "permeate_lmh": 23.9, "empty_slot": False}
        )
        return rows, cyc

    def test_high_salinity_in_envelope_is_kept_with_quantitative_basis(self) -> None:
        rows, cyc = self._rows()
        eng = BrineFluxCoordinator(":memory:")
        try:
            out = eng.aggregate_cycle(
                cycle_id="salt-kept",
                readings=rows,
                start_epoch=cyc["start_epoch"],
                end_epoch=cyc["end_epoch"],
            )
            verdict = next(v for v in out["housing_verdicts"] if v["housing_id"] == "NF-SALT")
            self.assertEqual(verdict["status"], "HIGH_SALINITY_KEPT")
            self.assertTrue(verdict["is_high_salinity_tail"])
            basis = verdict["decision_basis"]
            self.assertEqual(basis["peak_conductivity_ms"], 196.0)
            self.assertEqual(basis["high_salinity_ms_floor"], 185.0)
            self.assertLess(basis["robust_z_score"], basis["quarantine_z_threshold"])
            self.assertTrue(basis["is_high_salinity_tail"])
            self.assertIn("NF-SALT", out["report"]["high_salinity_kept"])
            self.assertEqual(out["report"]["high_salinity_verdicts"][0]["housing_id"], "NF-SALT")
        finally:
            eng.close()

    def test_high_salinity_physical_breach_is_quarantined_with_tail_confirmed_reason(self) -> None:
        rows, cyc = self._rows()
        rows[-1] = {**rows[-1], "permeate_lmh": 0.5}
        eng = BrineFluxCoordinator(":memory:")
        try:
            out = eng.aggregate_cycle(
                cycle_id="salt-fouled",
                readings=rows,
                start_epoch=cyc["start_epoch"],
                end_epoch=cyc["end_epoch"],
            )
            verdict = next(v for v in out["housing_verdicts"] if v["housing_id"] == "NF-SALT")
            self.assertEqual(verdict["status"], "QUARANTINED")
            self.assertTrue(verdict["is_high_salinity_tail"])
            self.assertIn("high_salinity_tail_confirmed_fouled", verdict["tag_reason"])
            self.assertEqual(verdict["decision_basis"]["trigger"], "flux_envelope_breach")
        finally:
            eng.close()


if __name__ == "__main__":
    unittest.main()
