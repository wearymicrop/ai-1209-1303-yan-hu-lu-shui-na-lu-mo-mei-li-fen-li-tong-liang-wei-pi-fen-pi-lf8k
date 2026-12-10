"""Manual-transaction SQLite WAL store for membrane policies and flux checkpoints."""

from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from .contracts import (
    FouledHousingRow,
    MembranePolicyVersion,
    PolicyRevNotFoundError,
    PondCheckpoint,
    PondRevisionConflictError,
    ReplayReceipt,
    RetractionAuditRow,
)

_DDL_SCRIPT = """
CREATE TABLE IF NOT EXISTS membrane_policy_versions (
    policy_rev TEXT PRIMARY KEY,
    offsets_json TEXT NOT NULL,
    spreads_json TEXT NOT NULL,
    step_eta REAL NOT NULL,
    l2_penalty REAL NOT NULL,
    norm_clip REAL NOT NULL,
    enabled INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS pond_model_checkpoints (
    ckpt_id TEXT PRIMARY KEY,
    rev_seq INTEGER NOT NULL UNIQUE,
    policy_rev TEXT NOT NULL REFERENCES membrane_policy_versions(policy_rev),
    theta_json TEXT NOT NULL,
    offset_lmh REAL NOT NULL,
    valid_count INTEGER NOT NULL,
    cycle_id TEXT NOT NULL,
    prev_ckpt_id TEXT,
    is_retracted INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS replay_receipts (
    cycle_id TEXT PRIMARY KEY,
    ckpt_id TEXT NOT NULL,
    policy_rev TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    report_meta_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS fouled_housing_quarantine (
    row_id INTEGER PRIMARY KEY AUTOINCREMENT,
    cycle_id TEXT NOT NULL,
    housing_id TEXT NOT NULL,
    policy_rev TEXT NOT NULL,
    tag_reason TEXT NOT NULL,
    z_value REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS retraction_audit_log (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    op_type TEXT NOT NULL,
    cycle_id TEXT NOT NULL,
    policy_rev TEXT NOT NULL,
    details_json TEXT NOT NULL
);
"""


@contextmanager
def _immediate_tx(conn: sqlite3.Connection) -> Iterator[sqlite3.Cursor]:
    cur = conn.cursor()
    cur.execute("BEGIN IMMEDIATE")
    try:
        yield cur
    except Exception:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")


class PondStateDB:
    """Explicit-transaction SQLite WAL persistence for salt-lake membrane flux state."""

    def __init__(self, db_uri: str | Path = ":memory:") -> None:
        self._uri = str(db_uri)
        self._conn = sqlite3.connect(self._uri, isolation_level=None, check_same_thread=False)
        self._conn.execute("PRAGMA foreign_keys = ON")
        if self._uri != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")
        with _immediate_tx(self._conn) as cur:
            for stmt in _DDL_SCRIPT.strip().split(";"):
                cleaned = stmt.strip()
                if cleaned:
                    cur.execute(cleaned)

    def dispose(self) -> None:
        self._conn.close()

    def save_policy_version(self, policy: MembranePolicyVersion, enable: bool = True) -> MembranePolicyVersion:
        with _immediate_tx(self._conn) as cur:
            if enable:
                cur.execute("UPDATE membrane_policy_versions SET enabled = 0")
            cur.execute(
                "INSERT INTO membrane_policy_versions VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(policy_rev) DO UPDATE SET offsets_json=excluded.offsets_json, "
                "spreads_json=excluded.spreads_json, step_eta=excluded.step_eta, "
                "l2_penalty=excluded.l2_penalty, norm_clip=excluded.norm_clip, enabled=excluded.enabled",
                (
                    policy.policy_rev,
                    json.dumps(policy.offsets, sort_keys=True),
                    json.dumps(policy.spreads, sort_keys=True),
                    float(policy.step_eta),
                    float(policy.l2_penalty),
                    float(policy.norm_clip),
                    1 if enable else 0,
                ),
            )
            cur.execute(
                "INSERT INTO retraction_audit_log (op_type, cycle_id, policy_rev, details_json) VALUES (?, ?, ?, ?)",
                ("POLICY_SAVED", "admin", policy.policy_rev, json.dumps({"enabled": enable})),
            )
        return self.read_policy(policy.policy_rev)

    def read_policy(self, policy_rev: str) -> MembranePolicyVersion:
        row = self._conn.execute("SELECT * FROM membrane_policy_versions WHERE policy_rev = ?", (policy_rev,)).fetchone()
        if row is None:
            raise PolicyRevNotFoundError(f"Membrane policy_rev missing: {policy_rev}")
        return self._hydrate_policy(row)

    def active_policy(self) -> MembranePolicyVersion:
        row = self._conn.execute("SELECT * FROM membrane_policy_versions WHERE enabled = 1 LIMIT 1").fetchone()
        if row is None:
            raise PolicyRevNotFoundError("No enabled membrane policy in pond_state")
        return self._hydrate_policy(row)

    def latest_checkpoint(self, include_retracted: bool = False) -> Optional[PondCheckpoint]:
        flt = "" if include_retracted else "WHERE is_retracted = 0"
        row = self._conn.execute(f"SELECT * FROM pond_model_checkpoints {flt} ORDER BY rev_seq DESC LIMIT 1").fetchone()
        return self._hydrate_ckpt(row) if row is not None else None

    def history_checkpoints(self) -> List[PondCheckpoint]:
        rows = self._conn.execute("SELECT * FROM pond_model_checkpoints ORDER BY rev_seq ASC").fetchall()
        return [self._hydrate_ckpt(r) for r in rows]

    def get_receipt(self, cycle_id: str) -> Optional[ReplayReceipt]:
        row = self._conn.execute("SELECT * FROM replay_receipts WHERE cycle_id = ?", (cycle_id,)).fetchone()
        if row is None:
            return None
        return ReplayReceipt(str(row[0]), str(row[1]), str(row[2]), str(row[3]), json.loads(row[4]))

    def persist_cycle_checkpoint(
        self,
        *,
        cycle_id: str,
        policy_rev: str,
        theta: Sequence[float],
        offset_lmh: float,
        valid_count: int,
        fingerprint: str,
        expected_rev_seq: Optional[int],
        quarantined: Sequence[Tuple[str, str, float]] = (),
        report_meta: Optional[Dict[str, object]] = None,
    ) -> Tuple[PondCheckpoint, bool]:
        prior = self.get_receipt(cycle_id)
        if prior is not None:
            existing_row = self._conn.execute("SELECT * FROM pond_model_checkpoints WHERE ckpt_id = ?", (prior.ckpt_id,)).fetchone()
            if existing_row is not None:
                return self._hydrate_ckpt(existing_row), True

        self.read_policy(policy_rev)
        with _immediate_tx(self._conn) as cur:
            top = cur.execute("SELECT ckpt_id, rev_seq FROM pond_model_checkpoints WHERE is_retracted = 0 ORDER BY rev_seq DESC LIMIT 1").fetchone()
            live_seq = int(top[1]) if top is not None else 0
            prev_id = str(top[0]) if top is not None else None
            if expected_rev_seq is not None and live_seq != expected_rev_seq:
                raise PondRevisionConflictError(f"Expected rev_seq={expected_rev_seq}, live={live_seq}")
            max_seq = int(cur.execute("SELECT COALESCE(MAX(rev_seq), 0) FROM pond_model_checkpoints").fetchone()[0])
            new_seq = max_seq + 1
            ckpt_id = f"pond-{new_seq:05d}-{cycle_id[:14]}"
            cur.execute(
                "INSERT INTO pond_model_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)",
                (ckpt_id, new_seq, policy_rev, json.dumps([float(v) for v in theta]), float(offset_lmh), int(valid_count), cycle_id, prev_id),
            )
            cur.executemany(
                "INSERT INTO fouled_housing_quarantine (cycle_id, housing_id, policy_rev, tag_reason, z_value) VALUES (?, ?, ?, ?, ?)",
                [(cycle_id, hid, policy_rev, reason, float(zv)) for hid, reason, zv in quarantined],
            )
            cur.execute(
                "INSERT INTO replay_receipts VALUES (?, ?, ?, ?, ?)",
                (cycle_id, ckpt_id, policy_rev, fingerprint, json.dumps(report_meta or {}, sort_keys=True)),
            )
            cur.execute(
                "INSERT INTO retraction_audit_log (op_type, cycle_id, policy_rev, details_json) VALUES (?, ?, ?, ?)",
                ("CYCLE_COMMIT", cycle_id, policy_rev, json.dumps({"rev_seq": new_seq, "quarantined": len(quarantined)})),
            )
        row = self._conn.execute("SELECT * FROM pond_model_checkpoints WHERE ckpt_id = ?", (ckpt_id,)).fetchone()
        return self._hydrate_ckpt(row), False

    def record_rejected_cycle(
        self,
        *,
        cycle_id: str,
        policy_rev: str,
        reject_reason: str,
        quarantined: Sequence[Tuple[str, str, float]] = (),
        details: Optional[Dict[str, object]] = None,
    ) -> None:
        """Atomically record a cycle rejected for commit (e.g. all housings quarantined).

        No checkpoint and no replay receipt are written, so rev_seq stays untouched
        and the previously live snapshot remains the ledger head.
        """
        self.read_policy(policy_rev)
        payload = {"reject_reason": reject_reason, **(details or {})}
        with _immediate_tx(self._conn) as cur:
            cur.executemany(
                "INSERT INTO fouled_housing_quarantine (cycle_id, housing_id, policy_rev, tag_reason, z_value) VALUES (?, ?, ?, ?, ?)",
                [(cycle_id, hid, policy_rev, reason, float(zv)) for hid, reason, zv in quarantined],
            )
            cur.execute(
                "INSERT INTO retraction_audit_log (op_type, cycle_id, policy_rev, details_json) VALUES (?, ?, ?, ?)",
                ("CYCLE_COMMIT_REJECTED", cycle_id, policy_rev, json.dumps(payload, sort_keys=True)),
            )

    def retract_cycle(self, cycle_id: str, cause: str = "late_brine_retraction") -> Optional[PondCheckpoint]:
        with _immediate_tx(self._conn) as cur:
            hit = cur.execute("SELECT rev_seq, policy_rev FROM pond_model_checkpoints WHERE cycle_id = ? AND is_retracted = 0", (cycle_id,)).fetchone()
            if hit is None:
                return self.latest_checkpoint()
            cut_seq = int(hit[0])
            cur.execute("UPDATE pond_model_checkpoints SET is_retracted = 1 WHERE rev_seq >= ?", (cut_seq,))
            cur.execute(
                "DELETE FROM replay_receipts WHERE ckpt_id IN (SELECT ckpt_id FROM pond_model_checkpoints WHERE rev_seq >= ?)",
                (cut_seq,),
            )
            cur.execute("DELETE FROM fouled_housing_quarantine WHERE cycle_id = ?", (cycle_id,))
            cur.execute(
                "INSERT INTO retraction_audit_log (op_type, cycle_id, policy_rev, details_json) VALUES (?, ?, ?, ?)",
                ("CYCLE_RETRACTED", cycle_id, str(hit[1]), json.dumps({"cut_seq": cut_seq, "cause": cause})),
            )
        return self.latest_checkpoint()

    def quarantined_housings(self) -> List[FouledHousingRow]:
        rows = self._conn.execute("SELECT * FROM fouled_housing_quarantine ORDER BY row_id ASC").fetchall()
        return [FouledHousingRow(int(r[0]), str(r[1]), str(r[2]), str(r[3]), str(r[4]), float(r[5])) for r in rows]

    def audit_entries(self) -> List[RetractionAuditRow]:
        rows = self._conn.execute("SELECT * FROM retraction_audit_log ORDER BY log_id ASC").fetchall()
        return [RetractionAuditRow(int(r[0]), str(r[1]), str(r[2]), str(r[3]), json.loads(r[4])) for r in rows]

    @staticmethod
    def _hydrate_policy(row: Tuple) -> MembranePolicyVersion:
        return MembranePolicyVersion(
            policy_rev=str(row[0]),
            offsets={k: float(v) for k, v in json.loads(row[1]).items()},
            spreads={k: float(v) for k, v in json.loads(row[2]).items()},
            step_eta=float(row[3]),
            l2_penalty=float(row[4]),
            norm_clip=float(row[5]),
            enabled=bool(row[6]),
        )

    @staticmethod
    def _hydrate_ckpt(row: Tuple) -> PondCheckpoint:
        return PondCheckpoint(
            ckpt_id=str(row[0]),
            rev_seq=int(row[1]),
            policy_rev=str(row[2]),
            theta=tuple(float(v) for v in json.loads(row[3])),
            offset_lmh=float(row[4]),
            valid_count=int(row[5]),
            cycle_id=str(row[6]),
            prev_ckpt_id=row[7],
            is_retracted=bool(row[8]),
        )
