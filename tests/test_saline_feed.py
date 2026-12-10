"""Exclusive unit tests for saline_feed (epoch gating, empty-slot masking, chunking)."""

from __future__ import annotations

import unittest

from brine_flux.pond_state import MembranePolicyVersion
from brine_flux.saline_feed import (
    BRINE_MISSING_SENTINEL,
    BrineReading,
    EpochGateConfig,
    SalineFeedIngestor,
)


def _pol() -> MembranePolicyVersion:
    return MembranePolicyVersion(
        "nf-mem-v1",
        {"mg_li_ratio": 28.0, "transmembrane_bar": 22.0, "conductivity_ms": 148.0, "brine_temp_c": 21.0},
        {"mg_li_ratio": 4.5, "transmembrane_bar": 3.0, "conductivity_ms": 18.0, "brine_temp_c": 3.5},
        0.03, 0.002, 4.0,
    )


class TestSalineFeedIngestor(unittest.TestCase):
    def test_future_and_late_readings_are_gated_at_epoch_boundaries(self) -> None:
        ing = SalineFeedIngestor(_pol())
        rows = [
            BrineReading("LATE-1", "NF-H01", 7999, 27.0, 22.0, 145.0, 21.0, 24.5),
            BrineReading("OPEN-1", "NF-H01", 8000, 27.5, 22.1, 146.0, 21.0, 24.6),
            BrineReading("CLOSE-1", "NF-H02", 9000, 28.5, 22.5, 149.0, 21.5, 24.2),
            BrineReading("FUT-1", "NF-H02", 9001, 30.0, 23.0, 155.0, 22.0, 23.8),
        ]
        batch = ing.build_feed_batch("c-win", rows, EpochGateConfig(8000, 9000, chunk_size=4))
        self.assertEqual(batch.valid_count, 2)
        self.assertEqual(len(batch.future_blocked), 1)
        self.assertEqual(batch.future_blocked[0].reading_key, "FUT-1")
        self.assertEqual(len(batch.late_isolated), 1)
        self.assertEqual(batch.late_isolated[0].reading_key, "LATE-1")

    def test_empty_slots_and_corrupt_targets_are_masked_out(self) -> None:
        ing = SalineFeedIngestor(_pol())
        raw = [
            {"reading_key": "K-1", "housing_id": "NF-H01", "captured_at": 8100, "mg_li_ratio": 28.0, "transmembrane_bar": 22.0, "conductivity_ms": 148.0, "brine_temp_c": 21.0, "permeate_lmh": 24.5, "empty_slot": False},
            {"reading_key": "E-1", "housing_id": "NF-H01", "captured_at": 8120, "mg_li_ratio": BRINE_MISSING_SENTINEL, "transmembrane_bar": BRINE_MISSING_SENTINEL, "conductivity_ms": BRINE_MISSING_SENTINEL, "brine_temp_c": BRINE_MISSING_SENTINEL, "permeate_lmh": BRINE_MISSING_SENTINEL, "empty_slot": True},
            {"reading_key": "", "housing_id": "NF-H02", "captured_at": 8140, "mg_li_ratio": 28.0, "transmembrane_bar": 22.0, "conductivity_ms": 148.0, "brine_temp_c": 21.0, "permeate_lmh": 24.5},
            {"reading_key": "K-NAN", "housing_id": "NF-H02", "captured_at": 8160, "mg_li_ratio": 28.0, "transmembrane_bar": 22.0, "conductivity_ms": 148.0, "brine_temp_c": 21.0, "permeate_lmh": float("nan")},
        ]
        batch = ing.build_feed_batch("c-pad", raw, EpochGateConfig(8000, 9000, chunk_size=3, pad_tail_chunk=True))
        self.assertEqual(batch.valid_count, 1)
        self.assertEqual(batch.empty_slot_count, 5)
        self.assertEqual(batch.chunks[0].active_bits, (True, False, False))

    def test_canonical_sorting_produces_order_invariant_fingerprint(self) -> None:
        ing = SalineFeedIngestor(_pol())
        rows = [
            BrineReading("K-2", "NF-H02", 8500, 29.0, 23.0, 150.0, 21.5, 24.1),
            BrineReading("K-1", "NF-H01", 8100, 27.0, 21.5, 144.0, 20.5, 25.0),
            BrineReading("K-3", "NF-H01", 8300, 28.0, 22.0, 148.0, 21.0, 24.6),
        ]
        b1 = ing.build_feed_batch("c", rows, EpochGateConfig(8000, 9000, chunk_size=2))
        b2 = ing.build_feed_batch("c", list(reversed(rows)), EpochGateConfig(8000, 9000, chunk_size=2))
        self.assertEqual(b1.fingerprint, b2.fingerprint)
        keys = [r.reading_key for ch in b1.chunks for r in ch.readings]
        self.assertEqual(keys, ["K-1", "K-3", "K-2"])

    def test_single_vs_full_chunk_sizes_emit_identical_fingerprint(self) -> None:
        ing = SalineFeedIngestor(_pol())
        rows = [BrineReading(f"K-{i}", "NF-H01", 8000 + i * 30, 28.0, 22.0, 148.0, 21.0, 24.5) for i in range(5)]
        b1 = ing.build_feed_batch("c", rows, EpochGateConfig(8000, 9000, chunk_size=1))
        b5 = ing.build_feed_batch("c", rows, EpochGateConfig(8000, 9000, chunk_size=5))
        self.assertEqual(len(b1.chunks), 5)
        self.assertEqual(len(b5.chunks), 1)
        self.assertEqual(b1.fingerprint, b5.fingerprint)

    def test_invalid_epoch_gate_raises_value_error(self) -> None:
        ing = SalineFeedIngestor(_pol())
        with self.assertRaises(ValueError):
            ing.build_feed_batch("bad", [], EpochGateConfig(9000, 8000, chunk_size=2))
        with self.assertRaises(ValueError):
            ing.build_feed_batch("bad", [], EpochGateConfig(8000, 9000, chunk_size=0))

    def test_empty_source_yields_zero_chunks(self) -> None:
        ing = SalineFeedIngestor(_pol())
        batch = ing.build_feed_batch("empty", [], EpochGateConfig(8000, 9000, chunk_size=4))
        self.assertEqual(batch.valid_count, 0)
        self.assertEqual(batch.chunks, ())
        self.assertEqual(batch.policy_rev, "nf-mem-v1")


if __name__ == "__main__":
    unittest.main()
