"""Exclusive unit tests for fouling_fence (quarantine, downweighting, high-salinity tail)."""

from __future__ import annotations

import unittest

from brine_flux.fouling_fence import FoulingFenceRules, MembraneFoulingFence
from brine_flux.ion_ratio import IonRatioScaler
from brine_flux.membrane_fold import MembraneRationalFolder
from brine_flux.pond_state import MembranePolicyVersion
from brine_flux.saline_feed import BrineReading, EpochGateConfig, SalineFeedIngestor


def _pol() -> MembranePolicyVersion:
    return MembranePolicyVersion(
        "nf-mem-v1",
        {"mg_li_ratio": 28.0, "transmembrane_bar": 22.0, "conductivity_ms": 148.0, "brine_temp_c": 21.0},
        {"mg_li_ratio": 4.5, "transmembrane_bar": 3.0, "conductivity_ms": 18.0, "brine_temp_c": 3.5},
        0.03, 0.002, 4.0,
    )


def _fold_rows(pol: MembranePolicyVersion, rows: list[BrineReading]):
    f = SalineFeedIngestor(pol).build_feed_batch("fc", rows, EpochGateConfig(8000, 9000, chunk_size=4))
    s = IonRatioScaler(pol).scale_feed(f)
    return MembraneRationalFolder(pol).fold_chunks(s, (-0.35, 0.48, -0.22, 0.14), 24.5)


class TestMembraneFoulingFence(unittest.TestCase):
    def test_physical_flux_envelope_breach_quarantines_housing(self) -> None:
        pol = _pol()
        rows = [
            BrineReading("A-1", "NF-H01", 8100, 28.0, 22.0, 148.0, 21.0, 24.5),
            BrineReading("B-1", "NF-H02", 8120, 28.2, 22.1, 149.0, 21.1, 24.4),
            BrineReading("C-1", "NF-H03", 8140, 27.8, 21.9, 147.0, 20.9, 24.6),
            BrineReading("BAD", "NF-BAD", 8160, 28.0, 22.0, 148.0, 21.0, 0.3),
        ]
        rep = MembraneFoulingFence(pol).inspect_fold(_fold_rows(pol, rows))
        self.assertIn("NF-BAD", rep.quarantined_ids)
        self.assertEqual(rep.housing_scales["NF-BAD"], 0.0)
        self.assertEqual(rep.fenced_fold.valid_count, 3)
        self.assertTrue(rep.approved_for_commit)

    def test_high_salinity_mineralized_brine_tail_regime_is_kept(self) -> None:
        pol = _pol()
        rows = [
            BrineReading("A-1", "NF-H01", 8100, 28.0, 22.0, 148.0, 21.0, 24.5),
            BrineReading("B-1", "NF-H02", 8120, 28.0, 22.0, 148.5, 21.0, 24.4),
            BrineReading("C-1", "NF-H03", 8140, 28.0, 22.0, 147.5, 21.0, 24.6),
            BrineReading("HI", "NF-BRINE", 8160, 33.0, 24.0, 195.0, 22.5, 22.2),
        ]
        rep = MembraneFoulingFence(pol).inspect_fold(_fold_rows(pol, rows))
        self.assertIn("NF-BRINE", rep.high_salinity_kept_ids)
        self.assertEqual(rep.housing_scales["NF-BRINE"], 1.0)
        self.assertEqual(rep.quarantined_ids, ())

    def test_early_scaling_fouling_is_downweighted_without_quarantine(self) -> None:
        pol = _pol()
        rows = [
            BrineReading("A-1", "NF-H01", 8100, 28.0, 22.0, 148.0, 21.0, 24.5),
            BrineReading("B-1", "NF-H02", 8120, 28.0, 22.0, 148.0, 21.0, 24.55),
            BrineReading("C-1", "NF-H03", 8140, 28.0, 22.0, 148.0, 21.0, 24.45),
            BrineReading("D-1", "NF-SCALE", 8160, 28.0, 22.0, 148.0, 21.0, 22.8),
        ]
        rules = FoulingFenceRules(downweight_z=3.0, quarantine_z=5.8, downweight_scale=0.2)
        rep = MembraneFoulingFence(pol, rules).inspect_fold(_fold_rows(pol, rows))
        self.assertIn("NF-SCALE", rep.downweighted_ids)
        self.assertAlmostEqual(rep.housing_scales["NF-SCALE"], 0.2)
        self.assertEqual(rep.quarantined_ids, ())

    def test_severe_fouling_z_spike_emits_quarantine_row(self) -> None:
        pol = _pol()
        rows = [
            BrineReading("A-1", "NF-H01", 8100, 28.0, 22.0, 148.0, 21.0, 24.5),
            BrineReading("B-1", "NF-H02", 8120, 28.0, 22.0, 148.0, 21.0, 24.5),
            BrineReading("C-1", "NF-H03", 8140, 28.0, 22.0, 148.0, 21.0, 24.5),
            BrineReading("FL", "NF-FOUL", 8160, 28.0, 22.0, 148.0, 21.0, 11.0),
        ]
        fence = MembraneFoulingFence(pol)
        rep = fence.inspect_fold(_fold_rows(pol, rows))
        self.assertIn("NF-FOUL", rep.quarantined_ids)
        q_rows = rep.quarantine_rows()
        self.assertEqual(len(q_rows), 1)
        self.assertEqual(q_rows[0][1], "severe_membrane_fouling_outlier")
        self.assertEqual(fence.count_by_status(rep)["QUARANTINED"], 1)

    def test_empty_fold_is_not_approved_for_commit(self) -> None:
        pol = _pol()
        empty = MembraneRationalFolder(pol).fold_chunks([], (0.0, 0.0, 0.0, 0.0), 24.5)
        rep = MembraneFoulingFence(pol).inspect_fold(empty)
        self.assertFalse(rep.approved_for_commit)

    def test_invalid_fence_rules_raise_value_error(self) -> None:
        pol = _pol()
        with self.assertRaises(ValueError):
            MembraneFoulingFence(pol, FoulingFenceRules(quarantine_z=2.0, downweight_z=3.0))
        with self.assertRaises(ValueError):
            MembraneFoulingFence(pol, FoulingFenceRules(downweight_scale=1.2))


if __name__ == "__main__":
    unittest.main()
