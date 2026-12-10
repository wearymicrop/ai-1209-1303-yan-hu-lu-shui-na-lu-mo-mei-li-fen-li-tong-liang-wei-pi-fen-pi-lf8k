"""Integration tests for BrineFluxCoordinator, BrineRouter HTTP API, and CLI."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import unittest
import urllib.request

from brine_flux.cli import cli_bench, cli_demo, cli_fault_replay
from brine_flux.http_api import BrineRouter, start_brine_http_server
from brine_flux.pipeline import BrineFluxCoordinator


def _fixture_cycle() -> dict:
    return json.loads(
        (Path(__file__).resolve().parents[1] / "data" / "brine_batches.json").read_text(encoding="utf-8")
    )


class TestBrineCoordinatorAndHttp(unittest.TestCase):
    def test_healthz_and_routes_catalog(self) -> None:
        eng = BrineFluxCoordinator(":memory:")
        try:
            router = BrineRouter(eng)
            c1, h = router.dispatch("GET", "/healthz")
            self.assertEqual(c1, 200)
            self.assertTrue(h["ok"])
            c2, r = router.dispatch("GET", "/routes")
            self.assertEqual(c2, 200)
            paths = {item["path"] for item in r["catalog"]}
            self.assertIn("/brine/v1/aggregate", paths)
            self.assertIn("/brine/v1/verify", paths)
            self.assertIn("/brine/v1/state", paths)
        finally:
            eng.close()

    def test_aggregate_idempotency_and_rev_seq_409_conflict(self) -> None:
        cyc = _fixture_cycle()
        eng = BrineFluxCoordinator(":memory:")
        try:
            router = BrineRouter(eng)
            raw = json.dumps(cyc).encode("utf-8")
            c1, r1 = router.dispatch("POST", "/brine/v1/aggregate", raw)
            self.assertEqual(c1, 200)
            self.assertFalse(r1["from_replay_receipt"])

            c2, r2 = router.dispatch("POST", "/brine/v1/aggregate", raw)
            self.assertEqual(c2, 200)
            self.assertTrue(r2["from_replay_receipt"])
            self.assertEqual(r1["checkpoint"]["ckpt_id"], r2["checkpoint"]["ckpt_id"])

            stale = dict(cyc, cycle_id="cyc-conflict", expected_rev_seq=0)
            c3, r3 = router.dispatch("POST", "/brine/v1/aggregate", json.dumps(stale).encode("utf-8"))
            self.assertEqual(c3, 409)
            self.assertEqual(r3["err"], "rev_seq_conflict")
        finally:
            eng.close()

    def test_verify_and_cycle_retraction_roundtrip(self) -> None:
        cyc = _fixture_cycle()
        eng = BrineFluxCoordinator(":memory:")
        try:
            router = BrineRouter(eng)
            cv, rv = router.dispatch("POST", "/brine/v1/verify", json.dumps(cyc).encode("utf-8"))
            self.assertEqual(cv, 200)
            self.assertTrue(rv["five_way"]["equivalent"])

            router.dispatch("POST", "/brine/v1/aggregate", json.dumps(cyc).encode("utf-8"))
            ret_req = json.dumps({"mode": "retract", "cycle_id": cyc["cycle_id"]}).encode("utf-8")
            cr, rr = router.dispatch("POST", "/brine/v1/retract", ret_req)
            self.assertEqual(cr, 200)
            self.assertIsNone(rr["current_checkpoint"])

            cs, rs = router.dispatch("GET", "/brine/v1/state")
            self.assertEqual(cs, 200)
            self.assertIsNone(rs["latest_checkpoint"])
        finally:
            eng.close()

    def test_install_new_membrane_policy_updates_active_policy_rev(self) -> None:
        eng = BrineFluxCoordinator(":memory:")
        try:
            router = BrineRouter(eng)
            req = {
                "mode": "install_policy",
                "policy_rev": "nf-mem-v2",
                "offsets": {"mg_li_ratio": 29.0, "transmembrane_bar": 23.0, "conductivity_ms": 152.0, "brine_temp_c": 22.0},
                "spreads": {"mg_li_ratio": 4.0, "transmembrane_bar": 2.5, "conductivity_ms": 16.0, "brine_temp_c": 3.0},
                "step_eta": 0.02,
            }
            c, res = router.dispatch("POST", "/brine/v1/retract", json.dumps(req).encode("utf-8"))
            self.assertEqual(c, 200)
            self.assertEqual(res["policy"]["policy_rev"], "nf-mem-v2")
            _, health = router.dispatch("GET", "/healthz")
            self.assertEqual(health["policy_rev"], "nf-mem-v2")
        finally:
            eng.close()

    def test_invalid_json_and_unknown_url_return_4xx(self) -> None:
        eng = BrineFluxCoordinator(":memory:")
        try:
            router = BrineRouter(eng)
            c404, _ = router.dispatch("GET", "/brine/v1/missing")
            self.assertEqual(c404, 404)
            c400, _ = router.dispatch("POST", "/brine/v1/aggregate", b"{invalid")
            self.assertEqual(c400, 400)
        finally:
            eng.close()

    def test_ephemeral_tcp_server_smoke(self) -> None:
        eng = BrineFluxCoordinator(":memory:")
        srv = start_brine_http_server("127.0.0.1", 0, eng)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        th.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["component"], "brine_flux")
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=2)
            eng.close()

    def test_cli_demo_bench_and_fault_replay(self) -> None:
        d = cli_demo(":memory:")
        self.assertTrue(d["verify"]["five_way"]["equivalent"])
        b = cli_bench(120, 4)
        self.assertGreater(b["snapshot"]["readings_per_sec"], 0.0)
        f = cli_fault_replay()
        self.assertTrue(f["diagnostics"]["overall_ok"])


if __name__ == "__main__":
    unittest.main()
