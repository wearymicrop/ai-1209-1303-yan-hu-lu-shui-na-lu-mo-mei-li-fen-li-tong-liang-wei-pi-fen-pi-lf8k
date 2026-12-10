"""Ad-hoc verification of policy-locked reconciliation, all-quarantine, parity."""

from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brine_flux.pipeline import BrineFluxCoordinator

DATA = Path("/workspace/data")
cyc = json.loads((DATA / "brine_batches.json").read_text(encoding="utf-8"))
pol_cfg = json.loads((DATA / "brine_policy.json").read_text(encoding="utf-8"))

print("=== 1. chunk/order invariance through the aggregate entry ===")
eng = BrineFluxCoordinator(":memory:")
try:
    outs = []
    for idx, (csz, pad) in enumerate([(1, False), (3, False), (len(cyc["readings"]), False), (4, True)]):
        e = BrineFluxCoordinator(":memory:")
        r = e.aggregate_cycle(
            cycle_id=f"par-{idx}",
            readings=cyc["readings"],
            start_epoch=cyc["start_epoch"],
            end_epoch=cyc["end_epoch"],
            chunk_size=csz,
            pad_tail_chunk=pad,
        )
        outs.append((csz, r["checkpoint"]["theta"], r["checkpoint"]["offset_lmh"], r["readings_fingerprint"]))
        e.close()
    ref_theta, ref_off, ref_fp = outs[0][1], outs[0][2], outs[0][3]
    for csz, th, off, fp in outs:
        assert th == ref_theta and off == ref_off and fp == ref_fp, (csz, th, off, fp)
    print("all chunk sizes bit-identical theta/offset/fingerprint OK")

    shuffled = list(cyc["readings"])
    import random
    random.Random(7).shuffle(shuffled)
    e = BrineFluxCoordinator(":memory:")
    r = e.aggregate_cycle(cycle_id="par-shuf", readings=shuffled,
                          start_epoch=cyc["start_epoch"], end_epoch=cyc["end_epoch"], chunk_size=3)
    assert r["checkpoint"]["theta"] == ref_theta and r["readings_fingerprint"] == ref_fp
    print("shuffled arrivals bit-identical OK")
    e.close()
finally:
    eng.close()

print()
print("=== 2. verify locks same policy rev + same readings batch ===")
eng = BrineFluxCoordinator(":memory:")
try:
    v = eng.verify_cycle(cycle_id=cyc["cycle_id"], readings=cyc["readings"],
                         start_epoch=cyc["start_epoch"], end_epoch=cyc["end_epoch"])
    assert v["five_way"]["equivalent"]
    assert v["audit_fingerprint_matches_feed"]
    assert v["update_reconciliation_match"]
    print("verify five_way equivalent, fingerprint match, update match OK")

    eng.install_policy({
        "policy_rev": "nf-mem-v2",
        "offsets": {k: v + 1.0 for k, v in pol_cfg["offsets"].items()},
        "spreads": pol_cfg["spreads"],
        "step_eta": 0.02,
        "l2_penalty": 0.001,
        "norm_clip": 3.5,
    })
    active = eng.state_db.active_policy().policy_rev
    assert active == "nf-mem-v2"
    # reconcile against the OLD revision while v2 is active, mirroring a pinned aggregate
    v1 = eng.verify_cycle(cycle_id="probe-v1", readings=cyc["readings"],
                          start_epoch=cyc["start_epoch"], end_epoch=cyc["end_epoch"],
                          policy_rev="nf-mem-v1")
    v2 = eng.verify_cycle(cycle_id="probe-v2", readings=cyc["readings"],
                          start_epoch=cyc["start_epoch"], end_epoch=cyc["end_epoch"],
                          policy_rev="nf-mem-v2")
    assert v1["policy_rev"] == "nf-mem-v1" and v2["policy_rev"] == "nf-mem-v2"
    assert v1["readings_fingerprint"] != v2["readings_fingerprint"], "fingerprint must be policy-bound"
    assert v1["five_way"]["readings_fingerprint"] == v1["readings_fingerprint"]
    assert v1["update_reconciliation_match"] and v2["update_reconciliation_match"]
    print("policy-pinned verify uses correct rev; fingerprint policy-bound OK")

    a1 = eng.aggregate_cycle(cycle_id="agg-v1", readings=cyc["readings"],
                             start_epoch=cyc["start_epoch"], end_epoch=cyc["end_epoch"],
                             policy_rev="nf-mem-v1", chunk_size=3)
    vv1 = eng.verify_cycle(cycle_id="agg-v1", readings=cyc["readings"],
                           start_epoch=cyc["start_epoch"], end_epoch=cyc["end_epoch"],
                           policy_rev="nf-mem-v1", chunk_size=3)
    assert a1["readings_fingerprint"] == vv1["readings_fingerprint"]
    assert a1["policy_rev"] == vv1["policy_rev"] == "nf-mem-v1"
    print("aggregate vs verify same policy rev + same fingerprint OK")
finally:
    eng.close()

print()
print("=== 3. all housings quarantined keeps previous snapshot ===")
eng = BrineFluxCoordinator(":memory:")
try:
    good = eng.aggregate_cycle(cycle_id="base", readings=cyc["readings"],
                               start_epoch=cyc["start_epoch"], end_epoch=cyc["end_epoch"])
    head_before = eng.state_db.latest_checkpoint()
    n_ckpt_before = len(eng.state_db.history_checkpoints())
    seq_before = head_before.rev_seq

    bad_rows = [
        {**r, "reading_key": f"BAD-{i}", "housing_id": f"NF-Q{i:02d}", "permeate_lmh": 0.4}
        for i, r in enumerate(cyc["readings"][:8])
    ]
    rej = eng.aggregate_cycle(cycle_id="all-quarantine", readings=bad_rows,
                              start_epoch=cyc["start_epoch"], end_epoch=cyc["end_epoch"])
    assert rej["committed"] is False and rej["rejected"] is True
    assert "all_housings" in rej["reject_reason"]
    head_after = eng.state_db.latest_checkpoint()
    assert head_after.ckpt_id == head_before.ckpt_id, "snapshot must be preserved"
    assert head_after.rev_seq == seq_before, "rev_seq must not advance"
    assert len(eng.state_db.history_checkpoints()) == n_ckpt_before
    assert eng.state_db.get_receipt("all-quarantine") is None, "no receipt for rejected cycle"
    audit = [a for a in eng.state_db.audit_entries() if a.op_type == "CYCLE_COMMIT_REJECTED"]
    assert len(audit) == 1 and audit[0].details["reject_reason"] == rej["reject_reason"]
    qs = eng.state_db.quarantined_housings()
    assert {q.housing_id for q in qs} == {f"NF-Q{i:02d}" for i in range(8)}
    print("rejected; old snapshot retained; rev_seq frozen; audit + quarantine rows written OK")

    # retry is independently re-adjudicated, still rejected, head unchanged
    rej2 = eng.aggregate_cycle(cycle_id="all-quarantine-2", readings=bad_rows,
                               start_epoch=cyc["start_epoch"], end_epoch=cyc["end_epoch"])
    assert rej2["committed"] is False
    assert eng.state_db.latest_checkpoint().ckpt_id == head_before.ckpt_id
    print("repeated all-quarantine cycle still keeps old snapshot OK")
finally:
    eng.close()

print()
print("=== 4. high-salinity suspected fouling: system ruling with evidence ===")
eng = BrineFluxCoordinator(":memory:")
try:
    # one high-conductivity housing inside residual envelope -> kept with evidence
    rows = [
        {"reading_key": f"K-{i}", "housing_id": "NF-H01", "captured_at": cyc["start_epoch"] + 300 + i * 60,
         "mg_li_ratio": 28.0, "transmembrane_bar": 22.0, "conductivity_ms": 150.0,
         "brine_temp_c": 21.0, "permeate_lmh": 24.5, "empty_slot": False}
        for i in range(4)
    ]
    rows.append({"reading_key": "SALT-1", "housing_id": "NF-SALT", "captured_at": cyc["start_epoch"] + 900,
                 "mg_li_ratio": 33.0, "transmembrane_bar": 24.0, "conductivity_ms": 196.0,
                 "brine_temp_c": 22.6, "permeate_lmh": 23.9, "empty_slot": False})
    out = eng.aggregate_cycle(cycle_id="salt", readings=rows,
                              start_epoch=cyc["start_epoch"], end_epoch=cyc["end_epoch"])
    salt_v = next(v for v in out["housing_verdicts"] if v["housing_id"] == "NF-SALT")
    assert salt_v["status"] == "HIGH_SALINITY_KEPT"
    assert salt_v["is_high_salinity_tail"] is True
    b = salt_v["decision_basis"]
    assert b["peak_conductivity_ms"] == 196.0 and b["high_salinity_ms_floor"] == 185.0
    assert b["robust_z_score"] < b["quarantine_z_threshold"]
    print("high-salinity in-envelope KEPT, evidence:", json.dumps(b, ensure_ascii=False))

    # high conductivity BUT physical envelope breach -> still quarantined, reason says tail-confirmed fouling
    rows[-1] = {**rows[-1], "permeate_lmh": 0.5}
    out2 = eng.aggregate_cycle(cycle_id="salt-foul", readings=rows,
                               start_epoch=cyc["start_epoch"], end_epoch=cyc["end_epoch"])
    qv = next(v for v in out2["housing_verdicts"] if v["housing_id"] == "NF-SALT")
    assert qv["status"] == "QUARANTINED" and qv["is_high_salinity_tail"] is True
    assert "high_salinity_tail_confirmed_fouled" in qv["tag_reason"]
    print("high-salinity envelope breach QUARANTINED with distinct reason OK")
finally:
    eng.close()

print()
print("ALL SCENARIOS PASS")
