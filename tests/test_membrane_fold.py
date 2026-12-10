"""Exclusive unit tests for membrane_fold (exact rational Fraction folding)."""

from __future__ import annotations

import random
import unittest

from brine_flux.ion_ratio import IonRatioScaler, IonScaleGuard
from brine_flux.membrane_fold import MembraneRationalFolder
from brine_flux.pond_state import MembranePolicyVersion
from brine_flux.saline_feed import BrineReading, EpochGateConfig, SalineFeedIngestor


def _pol(rev: str = "nf-mem-v1", off_mg: float = 28.0, spr_mg: float = 4.5) -> MembranePolicyVersion:
    return MembranePolicyVersion(
        rev,
        {"mg_li_ratio": off_mg, "transmembrane_bar": 22.0, "conductivity_ms": 148.0, "brine_temp_c": 21.0},
        {"mg_li_ratio": spr_mg, "transmembrane_bar": 3.0, "conductivity_ms": 18.0, "brine_temp_c": 3.5},
        0.03, 0.002, 4.0,
    )


def _readings() -> list[BrineReading]:
    return [
        BrineReading("K-1", "NF-H01", 8100, 26.5, 21.2, 142.0, 20.4, 25.1),
        BrineReading("K-2", "NF-H01", 8200, 29.8, 23.6, 154.0, 22.1, 24.2),
        BrineReading("K-3", "NF-H02", 8150, 25.2, 20.5, 138.5, 19.8, 25.4),
        BrineReading("K-4", "NF-H02", 8300, 28.9, 22.9, 150.2, 21.5, 24.5),
        BrineReading("K-5", "NF-H03", 8250, 26.8, 21.6, 144.0, 20.7, 24.9),
        BrineReading("K-6", "NF-H03", 8400, 30.4, 23.8, 156.0, 22.2, 23.9),
    ]


class TestMembraneRationalFolder(unittest.TestCase):
    def test_single_micro_and_full_cycle_folds_are_bit_identical(self) -> None:
        pol = _pol()
        rows = _readings()
        theta = (-0.35, 0.48, -0.22, 0.14)
        offset = 24.5

        folds = []
        for csz in (1, 2, 6):
            feed = SalineFeedIngestor(pol).build_feed_batch(f"c-{csz}", rows, EpochGateConfig(8000, 9000, chunk_size=csz))
            scaled = IonRatioScaler(pol).scale_feed(feed)
            folds.append(MembraneRationalFolder(pol).fold_chunks(scaled, theta, offset))

        ref = folds[2]
        for cand in folds[:2]:
            self.assertEqual(cand.valid_count, ref.valid_count)
            self.assertEqual(cand.grad_exact, ref.grad_exact)
            self.assertEqual(cand.bias_grad_exact, ref.bias_grad_exact)
            self.assertEqual(cand.channel_vars, ref.channel_vars)
            self.assertEqual(cand.flux_var, ref.flux_var)

    def test_shuffled_housings_yield_exact_same_rational_sufficient_stats(self) -> None:
        pol = _pol()
        rows = _readings()
        shuffled = list(rows)
        random.Random(31415).shuffle(shuffled)

        def _fold(items):
            f = SalineFeedIngestor(pol).build_feed_batch("perm", items, EpochGateConfig(8000, 9000, chunk_size=2))
            s = IonRatioScaler(pol).scale_feed(f)
            return MembraneRationalFolder(pol).fold_chunks(s, (-0.35, 0.48, -0.22, 0.14), 24.5)

        r1, r2 = _fold(rows), _fold(shuffled)
        self.assertEqual(r1.grad_exact, r2.grad_exact)
        self.assertEqual(r1.bias_grad_exact, r2.bias_grad_exact)
        self.assertEqual(r1.flux_var, r2.flux_var)

    def test_huge_offset_1e9_plus_delta_is_exact_in_rational_moments(self) -> None:
        pol = _pol(off_mg=0.0, spr_mg=1.0)
        rows = [
            BrineReading(f"O-{i}", "NF-H01" if i < 2 else "NF-H02", 8100 + i, 1e9 + d, 22.0, 148.0, 21.0, 24.5)
            for i, d in enumerate((3.0, 6.0, 9.0, 12.0))
        ]
        f = SalineFeedIngestor(pol).build_feed_batch("off", rows, EpochGateConfig(8000, 9000, chunk_size=1))
        s = IonRatioScaler(pol, IonScaleGuard(max_magnitude=1e12)).scale_feed(f)
        fld = MembraneRationalFolder(pol).fold_chunks(s, (0.0, 0.0, 0.0, 0.0), 24.5)
        self.assertAlmostEqual(fld.channel_means[0], 1e9 + 7.5, delta=1e-9)
        self.assertAlmostEqual(fld.channel_vars[0], 11.25, delta=1e-14)

    def test_quantize_housings_excludes_zero_weight_housing(self) -> None:
        pol = _pol()
        f = SalineFeedIngestor(pol).build_feed_batch("w", _readings(), EpochGateConfig(8000, 9000, chunk_size=3))
        s = IonRatioScaler(pol).scale_feed(f)
        folder = MembraneRationalFolder(pol)
        raw = folder.fold_chunks(s, (-0.2, 0.3, -0.1, 0.1), 24.5)
        sub = folder.quantize_housings(raw.per_housing, housing_weights={"NF-H01": 1.0, "NF-H02": 0.0, "NF-H03": 1.0})
        self.assertEqual(sub.valid_count, 4)

    def test_add_housing_folds_rejects_cross_policy_revs(self) -> None:
        f1 = MembraneRationalFolder(_pol("nf-mem-v1"))
        f2 = MembraneRationalFolder(_pol("nf-mem-v2"))
        h1 = f1.fold_housing_vectors("NF-H01", [], (0.0, 0.0, 0.0, 0.0), 24.0)
        h2 = f2.fold_housing_vectors("NF-H02", [], (0.0, 0.0, 0.0, 0.0), 24.0)
        with self.assertRaises(ValueError):
            f1.add_housing_folds(h1, h2)

    def test_empty_chunks_return_zero_valid_fold(self) -> None:
        fld = MembraneRationalFolder(_pol()).fold_chunks([], (0.0, 0.0, 0.0, 0.0), 24.5)
        self.assertEqual(fld.valid_count, 0)
        self.assertEqual(fld.grad_quantized, (0.0, 0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
