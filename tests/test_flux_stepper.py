"""Exclusive unit tests for flux_stepper (rational gradient accumulation, clipping, reset)."""

from __future__ import annotations

from fractions import Fraction
import unittest

from brine_flux.flux_stepper import FluxModelState, FluxWeightStepper
from brine_flux.membrane_fold.contracts import MembraneFoldResult
from brine_flux.pond_state import MembranePolicyVersion


def _pol(rev: str = "nf-mem-v1", eta: float = 0.05, clip: float = 2.0) -> MembranePolicyVersion:
    return MembranePolicyVersion(
        rev,
        {"mg_li_ratio": 28.0, "transmembrane_bar": 22.0, "conductivity_ms": 148.0, "brine_temp_c": 21.0},
        {"mg_li_ratio": 4.5, "transmembrane_bar": 3.0, "conductivity_ms": 18.0, "brine_temp_c": 3.5},
        eta, 0.004, clip,
    )


def _fold(rev: str, n: int, g: tuple[float, ...], bg: float) -> MembraneFoldResult:
    gf = tuple(Fraction(x) for x in g)
    bf = Fraction(bg)
    return MembraneFoldResult(rev, n, (0.0, 0.0, 0.0, 0.0), (1.0, 1.0, 1.0, 1.0), 24.5, 1.0, gf, bf, g, bg, 0.3)


class TestFluxWeightStepper(unittest.TestCase):
    def test_multi_chunk_accumulation_equals_single_cycle_commit(self) -> None:
        pol = _pol()
        base = FluxModelState("nf-mem-v1", 0, (-0.3, 0.45, -0.2, 0.12), 24.5)

        s_full = FluxWeightStepper(pol)
        s_full.accumulate_fold(_fold("nf-mem-v1", 6, (3.0, -2.4, 1.2, -0.6), 1.8))
        out_full = s_full.commit_step(base)

        s_part = FluxWeightStepper(pol)
        s_part.accumulate_fold(_fold("nf-mem-v1", 2, (1.0, -0.8, 0.4, -0.2), 0.6))
        s_part.accumulate_fold(_fold("nf-mem-v1", 4, (2.0, -1.6, 0.8, -0.4), 1.2))
        out_part = s_part.commit_step(base)

        self.assertEqual(out_full.updated.theta, out_part.updated.theta)
        self.assertEqual(out_full.updated.offset_lmh, out_part.updated.offset_lmh)

    def test_activating_new_policy_rev_clears_prior_rational_buffer(self) -> None:
        p1, p2 = _pol("nf-mem-v1"), _pol("nf-mem-v2", eta=0.02)
        stepper = FluxWeightStepper(p1, rev_seq=2)
        stepper.accumulate_fold(_fold("nf-mem-v1", 5, (2.0, 1.0, -1.0, 0.5), 1.0))
        self.assertEqual(stepper.buffer.reading_total, 5)

        rec = stepper.activate_policy(p2, rev_seq=2)
        self.assertIsNotNone(rec)
        self.assertEqual(rec.prior_policy_rev, "nf-mem-v1")
        self.assertEqual(rec.active_policy_rev, "nf-mem-v2")
        self.assertEqual(rec.dropped_readings, 5)
        self.assertEqual(stepper.buffer.reading_total, 0)
        self.assertEqual(stepper.buffer.grad_accum, (Fraction(0), Fraction(0), Fraction(0), Fraction(0)))

    def test_accumulating_stale_policy_fold_raises_value_error(self) -> None:
        stepper = FluxWeightStepper(_pol("nf-mem-v2"))
        with self.assertRaises(ValueError):
            stepper.accumulate_fold(_fold("nf-mem-v1", 3, (1.0, 1.0, 1.0, 1.0), 0.5))

    def test_l2_norm_clipping_caps_update_vector(self) -> None:
        pol = _pol(eta=0.1, clip=1.5)
        base = FluxModelState("nf-mem-v1", 0, (0.0, 0.0, 0.0, 0.0), 24.0)
        stepper = FluxWeightStepper(pol)
        stepper.accumulate_fold(_fold("nf-mem-v1", 2, (24.0, 0.0, 0.0, 0.0), 0.0))
        upd = stepper.commit_step(base)
        self.assertTrue(upd.clip_triggered)
        self.assertAlmostEqual(upd.clipped_l2_norm, 1.5, delta=1e-12)
        self.assertAlmostEqual(upd.updated.theta[0], -0.15, delta=1e-12)

    def test_zero_reading_commit_preserves_state_unchanged(self) -> None:
        pol = _pol()
        base = FluxModelState("nf-mem-v1", 3, (-0.2, 0.3, -0.1, 0.1), 24.5)
        upd = FluxWeightStepper(pol, rev_seq=3).commit_step(base)
        self.assertEqual(upd.readings_applied, 0)
        self.assertEqual(upd.updated, base)

    def test_commit_step_rejects_mismatched_state_policy_rev(self) -> None:
        stepper = FluxWeightStepper(_pol("nf-mem-v2"))
        old_state = FluxModelState("nf-mem-v1", 0, (0.0, 0.0, 0.0, 0.0), 24.0)
        with self.assertRaises(ValueError):
            stepper.commit_step(old_state)
        self.assertAlmostEqual(old_state.predict_flux((1.0, 1.0, 1.0, 1.0)), 24.0)


if __name__ == "__main__":
    unittest.main()
