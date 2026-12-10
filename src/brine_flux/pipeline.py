"""End-to-end brine nanofiltration aggregation coordinator across M1..M7."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from brine_flux.flux_stepper import FluxModelState, FluxWeightStepper
from brine_flux.fouling_fence import FoulingFenceRules, MembraneFoulingFence
from brine_flux.fouling_fence.contracts import FenceVerdictReport
from brine_flux.ion_ratio import IonRatioScaler
from brine_flux.membrane_fold import MembraneRationalFolder
from brine_flux.permeate_check import PermeateConsistencyChecker
from brine_flux.pond_state import MembranePolicyVersion, PondStateDB
from brine_flux.saline_feed import EpochGateConfig, SalineFeedBatch, SalineFeedIngestor


def locate_data_directory() -> Path:
    return Path(__file__).resolve().parents[2] / "data"


class BrineFluxCoordinator:
    """Coordinates pond_state, saline_feed, ion_ratio, membrane_fold, fouling_fence, and stepping."""

    def __init__(
        self,
        db_uri: str | Path = ":memory:",
        policy_json_path: Optional[Path] = None,
    ) -> None:
        self._db = PondStateDB(db_uri)
        p_path = policy_json_path or (locate_data_directory() / "brine_policy.json")
        self._defaults = json.loads(p_path.read_text(encoding="utf-8"))
        self._fence_rules = FoulingFenceRules(**self._defaults["fouling_rules"])
        self._init_theta = tuple(float(v) for v in self._defaults["init_theta"])
        self._init_offset = float(self._defaults["init_offset_lmh"])
        self._bootstrap_policy()
        cur_policy = self._db.active_policy()
        self._stepper = FluxWeightStepper(cur_policy, rev_seq=self.current_rev_seq())

    @property
    def state_db(self) -> PondStateDB:
        return self._db

    @property
    def fence_rules(self) -> FoulingFenceRules:
        return self._fence_rules

    def close(self) -> None:
        self._db.dispose()

    def current_rev_seq(self) -> int:
        ckpt = self._db.latest_checkpoint()
        return ckpt.rev_seq if ckpt is not None else 0

    def live_model_state(self) -> FluxModelState:
        policy = self._db.active_policy()
        ckpt = self._db.latest_checkpoint()
        if ckpt is not None and ckpt.policy_rev == policy.policy_rev:
            return FluxModelState(policy.policy_rev, ckpt.rev_seq, ckpt.theta, ckpt.offset_lmh)
        seq = ckpt.rev_seq if ckpt is not None else 0
        return FluxModelState(policy.policy_rev, seq, self._init_theta, self._init_offset)

    def install_policy(self, data: Mapping[str, Any], enable: bool = True) -> Dict[str, Any]:
        pol = MembranePolicyVersion(
            policy_rev=str(data["policy_rev"]),
            offsets={k: float(v) for k, v in data["offsets"].items()},
            spreads={k: float(v) for k, v in data["spreads"].items()},
            step_eta=float(data.get("step_eta", 0.03)),
            l2_penalty=float(data.get("l2_penalty", 0.002)),
            norm_clip=float(data.get("norm_clip", 4.0)),
            enabled=enable,
        )
        stored = self._db.save_policy_version(pol, enable=enable)
        switch_rec = self._stepper.activate_policy(stored, self.current_rev_seq()) if enable else None
        return {
            "policy": stored.serialize(),
            "buffer_switch": asdict(switch_rec) if switch_rec is not None else None,
        }

    def _resolve_policy(self, policy_rev: Optional[str]) -> MembranePolicyVersion:
        """Resolve the single policy revision binding a whole cycle (update + reconciliation)."""
        policy = self._db.read_policy(policy_rev) if policy_rev else self._db.active_policy()
        self._stepper.activate_policy(policy, self.current_rev_seq())
        return policy

    def _epoch_window(
        self, start_epoch: Optional[int], end_epoch: Optional[int]
    ) -> Tuple[int, int]:
        return (
            int(start_epoch if start_epoch is not None else self._defaults["start_epoch"]),
            int(end_epoch if end_epoch is not None else self._defaults["end_epoch"]),
        )

    def _base_model_state(self, policy: MembranePolicyVersion) -> FluxModelState:
        """Pre-update model state under the resolved policy revision."""
        ckpt = self._db.latest_checkpoint()
        if ckpt is not None and ckpt.policy_rev == policy.policy_rev:
            return FluxModelState(policy.policy_rev, ckpt.rev_seq, ckpt.theta, ckpt.offset_lmh)
        seq = ckpt.rev_seq if ckpt is not None else 0
        return FluxModelState(policy.policy_rev, seq, self._init_theta, self._init_offset)

    def run_canonical_pipeline(
        self,
        *,
        cycle_id: str,
        readings: Sequence[Mapping[str, Any]],
        policy: MembranePolicyVersion,
        t_start: int,
        t_end: int,
        chunk_size: int,
        pad_tail_chunk: bool,
    ) -> Tuple[SalineFeedBatch, FluxModelState, FenceVerdictReport]:
        """The one canonical feed -> scale -> fold -> fence path shared by update and verify.

        Both the flux weight update and the reconciliation audit must call this so they
        are provably bound to the same policy revision and the same batch of readings
        (identical canonical fingerprint), regardless of chunk size or arrival order.
        """
        feed = SalineFeedIngestor(policy).build_feed_batch(
            cycle_id,
            readings,
            EpochGateConfig(t_start, t_end, max(1, int(chunk_size)), pad_tail_chunk),
        )
        scaled_chunks = IonRatioScaler(policy).scale_feed(feed)
        base_state = self._base_model_state(policy)
        raw_fold = MembraneRationalFolder(policy).fold_chunks(
            scaled_chunks, base_state.theta, base_state.offset_lmh
        )
        fenced = MembraneFoulingFence(policy, self._fence_rules).inspect_fold(raw_fold)
        return feed, base_state, fenced

    def aggregate_cycle(
        self,
        *,
        cycle_id: str,
        readings: Sequence[Mapping[str, Any]],
        start_epoch: Optional[int] = None,
        end_epoch: Optional[int] = None,
        chunk_size: int = 4,
        pad_tail_chunk: bool = False,
        expected_rev_seq: Optional[int] = None,
        policy_rev: Optional[str] = None,
    ) -> Dict[str, Any]:
        policy = self._resolve_policy(policy_rev)

        receipt = self._db.get_receipt(cycle_id)
        if receipt is not None:
            found = next((c for c in self._db.history_checkpoints() if c.ckpt_id == receipt.ckpt_id), self._db.latest_checkpoint())
            return {
                "cycle_id": cycle_id,
                "from_replay_receipt": True,
                "committed": True,
                "checkpoint": found.serialize() if found else None,
                "report": receipt.report_meta,
                "policy_rev": receipt.policy_rev,
                "readings_fingerprint": receipt.fingerprint,
            }

        t_start, t_end = self._epoch_window(start_epoch, end_epoch)
        feed, model_now, fenced = self.run_canonical_pipeline(
            cycle_id=cycle_id,
            readings=readings,
            policy=policy,
            t_start=t_start,
            t_end=t_end,
            chunk_size=chunk_size,
            pad_tail_chunk=pad_tail_chunk,
        )

        report_meta = {
            "policy_rev": policy.policy_rev,
            "readings_fingerprint": feed.fingerprint,
            "valid_readings": fenced.fenced_fold.valid_count,
            "empty_slots_ignored": feed.empty_slot_count,
            "future_blocked": len(feed.future_blocked),
            "late_isolated": len(feed.late_isolated),
            "quarantined_housings": list(fenced.quarantined_ids),
            "downweighted_housings": list(fenced.downweighted_ids),
            "high_salinity_kept": list(fenced.high_salinity_kept_ids),
            "high_salinity_verdicts": [
                {
                    "housing_id": v.housing_id,
                    "status": v.status,
                    "tag_reason": v.tag_reason,
                    "decision_basis": v.decision_basis,
                }
                for v in fenced.high_salinity_verdicts()
            ],
        }

        # All housings quarantined (or no surviving readings): keep the previous
        # snapshot as ledger head. No checkpoint, no receipt, no rev_seq advance.
        if not fenced.approved_for_commit:
            self._db.record_rejected_cycle(
                cycle_id=cycle_id,
                policy_rev=policy.policy_rev,
                reject_reason=fenced.reject_reason,
                quarantined=fenced.quarantine_rows(),
                details={
                    "readings_fingerprint": feed.fingerprint,
                    "valid_readings": fenced.fenced_fold.valid_count,
                    "housing_total": len(fenced.verdicts),
                    "quarantined": list(fenced.quarantined_ids),
                },
            )
            previous = self._db.latest_checkpoint()
            return {
                "cycle_id": cycle_id,
                "from_replay_receipt": False,
                "committed": False,
                "rejected": True,
                "reject_reason": fenced.reject_reason,
                "checkpoint": previous.serialize() if previous is not None else None,
                "report": report_meta,
                "housing_verdicts": [asdict(v) for v in fenced.verdicts],
                "policy_rev": policy.policy_rev,
                "readings_fingerprint": feed.fingerprint,
            }

        self._stepper.clear_buffer(model_now.rev_seq)
        self._stepper.accumulate_fold(fenced.fenced_fold)
        upd = self._stepper.commit_step(model_now)
        report_meta["raw_l2_norm"] = upd.raw_l2_norm
        report_meta["clip_triggered"] = upd.clip_triggered

        ckpt, replayed = self._db.persist_cycle_checkpoint(
            cycle_id=cycle_id,
            policy_rev=policy.policy_rev,
            theta=upd.updated.theta,
            offset_lmh=upd.updated.offset_lmh,
            valid_count=fenced.fenced_fold.valid_count,
            fingerprint=feed.fingerprint,
            expected_rev_seq=expected_rev_seq,
            quarantined=fenced.quarantine_rows(),
            report_meta=report_meta,
        )
        return {
            "cycle_id": cycle_id,
            "from_replay_receipt": replayed,
            "committed": True,
            "checkpoint": ckpt.serialize(),
            "report": report_meta,
            "housing_verdicts": [asdict(v) for v in fenced.verdicts],
            "policy_rev": policy.policy_rev,
            "readings_fingerprint": feed.fingerprint,
        }

    def verify_cycle(
        self,
        *,
        cycle_id: str,
        readings: Sequence[Mapping[str, Any]],
        start_epoch: Optional[int] = None,
        end_epoch: Optional[int] = None,
        chunk_size: int = 4,
        pad_tail_chunk: bool = False,
        policy_rev: Optional[str] = None,
    ) -> Dict[str, Any]:
        # Reconciliation resolves the exact same policy revision as the update path.
        policy = self._resolve_policy(policy_rev)
        t_start, t_end = self._epoch_window(start_epoch, end_epoch)
        # Build the canonical feed through the identical intake used by aggregation,
        # so the audit binds to the same readings batch and the same fingerprint.
        feed, base, fenced = self.run_canonical_pipeline(
            cycle_id=cycle_id,
            readings=readings,
            policy=policy,
            t_start=t_start,
            t_end=t_end,
            chunk_size=chunk_size,
            pad_tail_chunk=pad_tail_chunk,
        )
        checker = PermeateConsistencyChecker(policy, self._fence_rules)
        parity = checker.audit_canonical_feed(feed, base)
        full_ev = parity.evaluations["full_cycle"]
        post_state = FluxModelState(policy.policy_rev, base.rev_seq + 1, full_ev.theta, full_ev.offset_lmh)
        balance = checker.check_cycle_balance_feed(cycle_id, feed, base, post_state)

        # Cross-check that the reconciliation recomputation matches the exact update
        # the aggregation entry would commit from this same feed.
        self._stepper.clear_buffer(base.rev_seq)
        self._stepper.accumulate_fold(fenced.fenced_fold)
        upd = self._stepper.commit_step(base)
        update_match = (
            tuple(upd.updated.theta) == tuple(full_ev.theta)
            and upd.updated.offset_lmh == full_ev.offset_lmh
        )
        return {
            "five_way": parity.as_summary(),
            "balance": asdict(balance),
            "policy_rev": policy.policy_rev,
            "readings_fingerprint": feed.fingerprint,
            "audit_fingerprint_matches_feed": parity.readings_fingerprint == feed.fingerprint,
            "update_reconciliation_match": update_match,
            "fence_approved_for_commit": fenced.approved_for_commit,
            "fence_reject_reason": fenced.reject_reason,
        }

    def retract_cycle(self, cycle_id: str, cause: str = "api_retract") -> Dict[str, Any]:
        restored = self._db.retract_cycle(cycle_id, cause=cause)
        return {
            "retracted_cycle_id": cycle_id,
            "current_checkpoint": restored.serialize() if restored is not None else None,
        }

    def state_report(self) -> Dict[str, Any]:
        pol = self._db.active_policy()
        latest = self._db.latest_checkpoint()
        return {
            "active_policy": pol.serialize(),
            "latest_checkpoint": latest.serialize() if latest is not None else None,
            "checkpoint_count": len(self._db.history_checkpoints()),
            "quarantined_housings": [asdict(q) for q in self._db.quarantined_housings()],
            "audit_log": [asdict(a) for a in self._db.audit_entries()],
        }

    def _bootstrap_policy(self) -> None:
        try:
            self._db.active_policy()
        except KeyError:
            self._db.save_policy_version(
                MembranePolicyVersion(
                    policy_rev=str(self._defaults["policy_rev"]),
                    offsets={k: float(v) for k, v in self._defaults["offsets"].items()},
                    spreads={k: float(v) for k, v in self._defaults["spreads"].items()},
                    step_eta=float(self._defaults["step_eta"]),
                    l2_penalty=float(self._defaults["l2_penalty"]),
                    norm_clip=float(self._defaults["norm_clip"]),
                    enabled=True,
                ),
                enable=True,
            )
