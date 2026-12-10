"""Exclusive unit tests for pond_state (SQLite WAL policy, idempotency, lock, retract)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from brine_flux.pond_state import (
    MembranePolicyVersion,
    PolicyRevNotFoundError,
    PondRevisionConflictError,
    PondStateDB,
)


def _policy(rev: str = "nf-mem-v1", eta: float = 0.03) -> MembranePolicyVersion:
    return MembranePolicyVersion(
        policy_rev=rev,
        offsets={"mg_li_ratio": 28.0, "transmembrane_bar": 22.0, "conductivity_ms": 148.0, "brine_temp_c": 21.0},
        spreads={"mg_li_ratio": 4.5, "transmembrane_bar": 3.0, "conductivity_ms": 18.0, "brine_temp_c": 3.5},
        step_eta=eta,
        l2_penalty=0.002,
        norm_clip=4.0,
    )


class TestPondStateDB(unittest.TestCase):
    def test_wal_file_persists_enabled_policy_across_restart(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_file = Path(td) / "pond.sqlite3"
            db = PondStateDB(db_file)
            db.save_policy_version(_policy("nf-mem-v1", 0.03), enable=True)
            db.save_policy_version(_policy("nf-mem-v2", 0.015), enable=True)
            db.dispose()

            db2 = PondStateDB(db_file)
            try:
                active = db2.active_policy()
                self.assertEqual(active.policy_rev, "nf-mem-v2")
                self.assertAlmostEqual(active.step_eta, 0.015)
                v1 = db2.read_policy("nf-mem-v1")
                self.assertFalse(v1.enabled)
            finally:
                db2.dispose()

    def test_missing_policy_rev_raises_key_error(self) -> None:
        db = PondStateDB(":memory:")
        try:
            with self.assertRaises(PolicyRevNotFoundError):
                db.active_policy()
            with self.assertRaises(PolicyRevNotFoundError):
                db.read_policy("nf-none")
        finally:
            db.dispose()

    def test_duplicate_cycle_id_replays_original_checkpoint_idempotently(self) -> None:
        db = PondStateDB(":memory:")
        try:
            db.save_policy_version(_policy(), enable=True)
            c1, rep1 = db.persist_cycle_checkpoint(
                cycle_id="cyc-01",
                policy_rev="nf-mem-v1",
                theta=(-0.3, 0.4, -0.2, 0.1),
                offset_lmh=24.4,
                valid_count=12,
                fingerprint="fp-a",
                expected_rev_seq=0,
            )
            c2, rep2 = db.persist_cycle_checkpoint(
                cycle_id="cyc-01",
                policy_rev="nf-mem-v1",
                theta=(5.0, 5.0, 5.0, 5.0),
                offset_lmh=90.0,
                valid_count=99,
                fingerprint="fp-a",
                expected_rev_seq=0,
            )
            self.assertFalse(rep1)
            self.assertTrue(rep2)
            self.assertEqual(c1.ckpt_id, c2.ckpt_id)
            self.assertEqual(c2.theta, (-0.3, 0.4, -0.2, 0.1))
            self.assertEqual(len(db.history_checkpoints()), 1)
        finally:
            db.dispose()

    def test_stale_expected_rev_seq_raises_conflict_and_rolls_back_all_writes(self) -> None:
        db = PondStateDB(":memory:")
        try:
            db.save_policy_version(_policy(), enable=True)
            c1, _ = db.persist_cycle_checkpoint(
                cycle_id="cyc-a", policy_rev="nf-mem-v1", theta=(-0.3, 0.4, -0.2, 0.1),
                offset_lmh=24.5, valid_count=10, fingerprint="f1", expected_rev_seq=0,
            )
            self.assertEqual(c1.rev_seq, 1)
            with self.assertRaises(PondRevisionConflictError):
                db.persist_cycle_checkpoint(
                    cycle_id="cyc-conflict", policy_rev="nf-mem-v1", theta=(1.0, 1.0, 1.0, 1.0),
                    offset_lmh=30.0, valid_count=10, fingerprint="f2", expected_rev_seq=0,
                    quarantined=[("NF-BAD", "severe_membrane_fouling_outlier", 8.8)],
                )
            self.assertEqual(len(db.history_checkpoints()), 1)
            self.assertEqual(len(db.quarantined_housings()), 0)
            self.assertIsNone(db.get_receipt("cyc-conflict"))
        finally:
            db.dispose()

    def test_retract_cycle_restores_previous_checkpoint_and_clears_quarantine(self) -> None:
        db = PondStateDB(":memory:")
        try:
            db.save_policy_version(_policy(), enable=True)
            c1, _ = db.persist_cycle_checkpoint(
                cycle_id="cyc-1", policy_rev="nf-mem-v1", theta=(-0.3, 0.4, -0.2, 0.1),
                offset_lmh=24.5, valid_count=8, fingerprint="fp1", expected_rev_seq=0,
            )
            db.persist_cycle_checkpoint(
                cycle_id="cyc-2", policy_rev="nf-mem-v1", theta=(-0.4, 0.5, -0.3, 0.2),
                offset_lmh=24.9, valid_count=8, fingerprint="fp2", expected_rev_seq=c1.rev_seq,
                quarantined=[("NF-H04", "flux_physical_envelope_violation", 10.5)],
            )
            self.assertEqual(len(db.quarantined_housings()), 1)
            restored = db.retract_cycle("cyc-2", cause="lab_reassay_retraction")
            self.assertIsNotNone(restored)
            self.assertEqual(restored.ckpt_id, c1.ckpt_id)
            self.assertEqual(len(db.quarantined_housings()), 0)
            self.assertIsNone(db.get_receipt("cyc-2"))
            ops = [e.op_type for e in db.audit_entries()]
            self.assertIn("CYCLE_RETRACTED", ops)
        finally:
            db.dispose()

    def test_recommit_after_retraction_increments_rev_seq_cleanly(self) -> None:
        db = PondStateDB(":memory:")
        try:
            db.save_policy_version(_policy(), enable=True)
            c1, _ = db.persist_cycle_checkpoint(
                cycle_id="c1", policy_rev="nf-mem-v1", theta=(-0.1, 0.1, -0.1, 0.1),
                offset_lmh=24.0, valid_count=4, fingerprint="1", expected_rev_seq=0,
            )
            db.persist_cycle_checkpoint(
                cycle_id="c2", policy_rev="nf-mem-v1", theta=(-0.2, 0.2, -0.2, 0.2),
                offset_lmh=24.2, valid_count=4, fingerprint="2", expected_rev_seq=c1.rev_seq,
            )
            db.retract_cycle("c2")
            c3, replayed = db.persist_cycle_checkpoint(
                cycle_id="c2", policy_rev="nf-mem-v1", theta=(-0.15, 0.15, -0.15, 0.15),
                offset_lmh=24.1, valid_count=4, fingerprint="2b", expected_rev_seq=c1.rev_seq,
            )
            self.assertFalse(replayed)
            self.assertEqual(c3.rev_seq, 3)
            self.assertEqual(c3.prev_ckpt_id, c1.ckpt_id)
        finally:
            db.dispose()


if __name__ == "__main__":
    unittest.main()
