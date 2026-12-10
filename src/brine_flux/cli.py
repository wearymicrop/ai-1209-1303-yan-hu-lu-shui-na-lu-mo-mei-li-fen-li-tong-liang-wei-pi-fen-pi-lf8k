"""Command-line interface for brine_flux demo, bench, fault-replay, and HTTP serve."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from typing import Dict, List, Optional

from brine_flux.http_api import start_brine_http_server
from brine_flux.permeate_check import PermeateConsistencyChecker
from brine_flux.pipeline import BrineFluxCoordinator, locate_data_directory


def _load_fixture_cycle() -> Dict[str, object]:
    src = locate_data_directory() / "brine_batches.json"
    return json.loads(src.read_text(encoding="utf-8"))


def cli_demo(db_uri: str = ":memory:") -> Dict[str, object]:
    cyc = _load_fixture_cycle()
    eng = BrineFluxCoordinator(db_uri=db_uri)
    try:
        agg = eng.aggregate_cycle(
            cycle_id=str(cyc["cycle_id"]),
            readings=cyc["readings"],  # type: ignore[arg-type]
            start_epoch=int(cyc["start_epoch"]),  # type: ignore[arg-type]
            end_epoch=int(cyc["end_epoch"]),  # type: ignore[arg-type]
            chunk_size=3,
        )
        ver = eng.verify_cycle(
            cycle_id=str(cyc["cycle_id"]),
            readings=cyc["readings"],  # type: ignore[arg-type]
            start_epoch=int(cyc["start_epoch"]),  # type: ignore[arg-type]
            end_epoch=int(cyc["end_epoch"]),  # type: ignore[arg-type]
        )
        return {"op": "demo", "aggregate": agg, "verify": ver}
    finally:
        eng.close()


def cli_bench(items: int, batches: int) -> Dict[str, object]:
    eng = BrineFluxCoordinator(db_uri=":memory:")
    try:
        checker = PermeateConsistencyChecker(eng.state_db.active_policy(), eng.fence_rules)
        snap = checker.run_linear_benchmark(items, batches, eng.live_model_state())
        return {"op": "bench", "snapshot": snap.as_summary()}
    finally:
        eng.close()


def cli_fault_replay() -> Dict[str, object]:
    cyc = _load_fixture_cycle()
    eng = BrineFluxCoordinator(db_uri=":memory:")
    try:
        checker = PermeateConsistencyChecker(eng.state_db.active_policy(), eng.fence_rules)
        diag = checker.run_fault_replay(
            cyc["readings"],  # type: ignore[arg-type]
            int(cyc["start_epoch"]),  # type: ignore[arg-type]
            int(cyc["end_epoch"]),  # type: ignore[arg-type]
            eng.live_model_state(),
        )
        return {"op": "fault-replay", "diagnostics": asdict(diag)}
    finally:
        eng.close()


def create_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="brine_flux",
        description="Salt-lake brine nanofiltration Mg/Li flux alignment CLI",
    )
    sub = parser.add_subparsers(dest="action", required=True)

    d_cmd = sub.add_parser("demo", help="Aggregate sample salt-pond cycle and verify 5-way parity")
    d_cmd.add_argument("--db-uri", default=":memory:", help="SQLite database path")

    b_cmd = sub.add_parser("bench", help="Measure O(N) throughput, P95 latency, and peak memory")
    b_cmd.add_argument("--items", type=int, default=1200, help="Total synthetic readings")
    b_cmd.add_argument("--batches", type=int, default=8, help="Number of cycles")

    sub.add_parser("fault-replay", help="Replay 5-way parity, huge offset, idempotency, and lock conflicts")

    s_cmd = sub.add_parser("serve", help="Serve brine_flux HTTP API")
    s_cmd.add_argument("--host", default="0.0.0.0", help="Bind address")
    s_cmd.add_argument("--port", type=int, default=8000, help="Bind TCP port")
    s_cmd.add_argument(
        "--db-uri",
        default=os.environ.get("BRINE_STATE_DB", "/tmp/brine_flux.sqlite3"),
        help="SQLite WAL path",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = create_cli_parser().parse_args(argv)
    if args.action == "demo":
        print(json.dumps(cli_demo(args.db_uri), ensure_ascii=False, indent=2))
        return 0
    if args.action == "bench":
        print(json.dumps(cli_bench(args.items, args.batches), ensure_ascii=False, indent=2))
        return 0
    if args.action == "fault-replay":
        res = cli_fault_replay()
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["diagnostics"]["overall_ok"] else 1  # type: ignore[index]
    if args.action == "serve":
        target = Path(args.db_uri)
        if str(target) != ":memory:":
            target.parent.mkdir(parents=True, exist_ok=True)
        eng = BrineFluxCoordinator(db_uri=str(target))
        srv = start_brine_http_server(args.host, args.port, eng)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
            eng.close()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
