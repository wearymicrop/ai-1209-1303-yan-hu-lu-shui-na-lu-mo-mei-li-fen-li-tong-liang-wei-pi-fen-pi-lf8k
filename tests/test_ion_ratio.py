"""Exclusive unit tests for ion_ratio (rational scaling, sentinels, extreme scales)."""

from __future__ import annotations

import math
import unittest

from brine_flux.ion_ratio import IonRatioScaler, IonScaleGuard
from brine_flux.pond_state import MembranePolicyVersion
from brine_flux.saline_feed import (
    BRINE_MISSING_SENTINEL,
    BrineReading,
    EpochGateConfig,
    SalineFeedIngestor,
)


def _pol(rev: str = "nf-mem-v1", offsets: dict | None = None, spreads: dict | None = None) -> MembranePolicyVersion:
    return MembranePolicyVersion(
        policy_rev=rev,
        offsets=offsets or {"mg_li_ratio": 28.0, "transmembrane_bar": 22.0, "conductivity_ms": 148.0, "brine_temp_c": 21.0},
        spreads=spreads or {"mg_li_ratio": 4.0, "transmembrane_bar": 2.0, "conductivity_ms": 20.0, "brine_temp_c": 5.0},
        step_eta=0.03,
        l2_penalty=0.002,
        norm_clip=4.0,
    )


class TestIonRatioScaler(unittest.TestCase):
    def test_zero_spread_channels_guard_against_division_by_zero(self) -> None:
        pol = _pol(spreads={"mg_li_ratio": 0.0, "transmembrane_bar": 1e-24, "conductivity_ms": 20.0, "brine_temp_c": 5.0})
        feed = SalineFeedIngestor(pol).build_feed_batch(
            "zv", [BrineReading("K-1", "NF-H01", 8100, 32.0, 24.0, 168.0, 26.0, 24.0)], EpochGateConfig(8000, 9000)
        )
        ch = IonRatioScaler(pol).scale_feed(feed)[0]
        self.assertEqual(ch.vectors[0].scaled_channels, (0.0, 0.0, 1.0, 1.0))
        self.assertEqual(ch.stats.zero_spread_guards, 2)

    def test_missing_sentinels_are_isolated_and_recorded(self) -> None:
        pol = _pol()
        row = BrineReading("K-M", "NF-H01", 8100, BRINE_MISSING_SENTINEL, None, float("nan"), 26.0, 24.5)
        feed = SalineFeedIngestor(pol).build_feed_batch("m", [row], EpochGateConfig(8000, 9000))
        ch = IonRatioScaler(pol).scale_feed(feed)[0]
        v = ch.vectors[0]
        self.assertEqual(v.scaled_channels, (0.0, 0.0, 0.0, 1.0))
        self.assertEqual(v.sentinel_flags, (True, True, True, False))
        self.assertEqual(ch.stats.sentinel_count, 3)

    def test_extreme_scales_1e120_and_1e_minus_120_stay_exact_in_rational_scaling(self) -> None:
        pol = _pol(
            offsets={"mg_li_ratio": 1e120, "transmembrane_bar": 1e-120, "conductivity_ms": 148.0, "brine_temp_c": 21.0},
            spreads={"mg_li_ratio": 1e120, "transmembrane_bar": 1e-120, "conductivity_ms": 20.0, "brine_temp_c": 5.0},
        )
        row = BrineReading("K-EX", "NF-H01", 8100, 3e120, 5e-120, 168.0, 26.0, 24.0)
        feed = SalineFeedIngestor(pol).build_feed_batch("ex", [row], EpochGateConfig(8000, 9000))
        ch = IonRatioScaler(pol, IonScaleGuard(min_spread_eps=1e-150)).scale_feed(feed)[0]
        sc = ch.vectors[0].scaled_channels
        self.assertTrue(all(math.isfinite(x) for x in sc))
        self.assertAlmostEqual(sc[0], 2.0, places=11)
        self.assertAlmostEqual(sc[1], 4.0, places=11)
        self.assertGreaterEqual(ch.stats.extreme_magnitude_hits, 2)

    def test_padded_empty_slots_in_tail_chunk_are_dropped(self) -> None:
        pol = _pol()
        feed = SalineFeedIngestor(pol).build_feed_batch(
            "p", [BrineReading("K-1", "NF-H01", 8100, 32.0, 24.0, 168.0, 26.0, 24.0)], EpochGateConfig(8000, 9000, chunk_size=4, pad_tail_chunk=True)
        )
        ch = IonRatioScaler(pol).scale_feed(feed)[0]
        self.assertEqual(len(ch.vectors), 1)
        self.assertEqual(ch.stats.empty_dropped, 3)

    def test_policy_rev_mismatch_raises_value_error(self) -> None:
        p1, p2 = _pol("nf-mem-v1"), _pol("nf-mem-v2")
        feed = SalineFeedIngestor(p1).build_feed_batch(
            "v", [BrineReading("K-1", "NF-H01", 8100, 28.0, 22.0, 148.0, 21.0, 24.5)], EpochGateConfig(8000, 9000)
        )
        with self.assertRaises(ValueError):
            IonRatioScaler(p2).scale_feed(feed)

    def test_calibrate_policy_handles_1e9_offset_with_zero_cancellation(self) -> None:
        pol = _pol()
        rows = [BrineReading(f"O-{i}", "NF-H01", 8100 + i, 1e9 + d, 22.0, 148.0, 21.0, 24.5) for i, d in enumerate((3.0, 6.0, 9.0, 12.0))]
        cal = IonRatioScaler(pol).calibrate_policy_from_readings("nf-mem-v2", rows)
        self.assertAlmostEqual(cal.offsets["mg_li_ratio"], 1e9 + 7.5, places=8)
        self.assertAlmostEqual(cal.spreads["mg_li_ratio"], math.sqrt(11.25), places=11)
        self.assertEqual(cal.spreads["transmembrane_bar"], 0.0)


if __name__ == "__main__":
    unittest.main()
