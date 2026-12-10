"""Data contracts and domain exceptions for brine_flux pond_state storage."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


class PondRevisionConflictError(RuntimeError):
    """Raised when concurrent commit carries a stale expected rev_seq."""


class PolicyRevNotFoundError(KeyError):
    """Raised when a membrane policy revision cannot be located in pond_state."""


ION_CHANNEL_KEYS: Tuple[str, ...] = (
    "mg_li_ratio",
    "transmembrane_bar",
    "conductivity_ms",
    "brine_temp_c",
)


@dataclass
class MembranePolicyVersion:
    policy_rev: str
    offsets: Dict[str, float]
    spreads: Dict[str, float]
    step_eta: float
    l2_penalty: float
    norm_clip: float
    enabled: bool = True

    def serialize(self) -> Dict[str, object]:
        return {
            "policy_rev": self.policy_rev,
            "offsets": dict(self.offsets),
            "spreads": dict(self.spreads),
            "step_eta": self.step_eta,
            "l2_penalty": self.l2_penalty,
            "norm_clip": self.norm_clip,
            "enabled": self.enabled,
        }


@dataclass
class PondCheckpoint:
    ckpt_id: str
    rev_seq: int
    policy_rev: str
    theta: Tuple[float, ...]
    offset_lmh: float
    valid_count: int
    cycle_id: str
    prev_ckpt_id: Optional[str] = None
    is_retracted: bool = False

    def serialize(self) -> Dict[str, object]:
        return {
            "ckpt_id": self.ckpt_id,
            "rev_seq": self.rev_seq,
            "policy_rev": self.policy_rev,
            "theta": list(self.theta),
            "offset_lmh": self.offset_lmh,
            "valid_count": self.valid_count,
            "cycle_id": self.cycle_id,
            "prev_ckpt_id": self.prev_ckpt_id,
            "is_retracted": self.is_retracted,
        }


@dataclass
class ReplayReceipt:
    cycle_id: str
    ckpt_id: str
    policy_rev: str
    fingerprint: str
    report_meta: Dict[str, object] = field(default_factory=dict)


@dataclass
class FouledHousingRow:
    row_id: int
    cycle_id: str
    housing_id: str
    policy_rev: str
    tag_reason: str
    z_value: float


@dataclass
class RetractionAuditRow:
    log_id: int
    op_type: str
    cycle_id: str
    policy_rev: str
    details: Dict[str, object] = field(default_factory=dict)
