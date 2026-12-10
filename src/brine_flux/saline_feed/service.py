"""Canonical brine reading intake, empty-slot masking, and epoch-window gating."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from brine_flux.pond_state.contracts import MembranePolicyVersion

from .contracts import (
    BRINE_MISSING_SENTINEL,
    BrineChunk,
    BrineReading,
    EpochGateConfig,
    EpochRejection,
    SalineFeedBatch,
)

ReadingSource = Union[BrineReading, Mapping[str, object]]


def _safe_float(raw: object) -> Optional[float]:
    if raw is None or raw == "":
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _blank_placeholder(idx: int) -> BrineReading:
    return BrineReading(
        reading_key=f"EMPTY_{idx}",
        housing_id="NF-EMPTY",
        captured_at=0,
        mg_li_ratio=BRINE_MISSING_SENTINEL,
        transmembrane_bar=BRINE_MISSING_SENTINEL,
        conductivity_ms=BRINE_MISSING_SENTINEL,
        brine_temp_c=BRINE_MISSING_SENTINEL,
        permeate_lmh=BRINE_MISSING_SENTINEL,
        empty_slot=True,
    )


class SalineFeedIngestor:
    """Validates timestamps, strips empty slots, sorts canonically, and emits chunks."""

    def __init__(self, policy: MembranePolicyVersion) -> None:
        self._policy_rev = policy.policy_rev

    @property
    def policy_rev(self) -> str:
        return self._policy_rev

    def normalize_input(self, src: ReadingSource) -> BrineReading:
        if isinstance(src, BrineReading):
            return src
        return BrineReading(
            reading_key=str(src.get("reading_key", "") or "").strip(),
            housing_id=str(src.get("housing_id", "") or "").strip(),
            captured_at=int(src.get("captured_at", 0)),
            mg_li_ratio=_safe_float(src.get("mg_li_ratio")),
            transmembrane_bar=_safe_float(src.get("transmembrane_bar")),
            conductivity_ms=_safe_float(src.get("conductivity_ms")),
            brine_temp_c=_safe_float(src.get("brine_temp_c")),
            permeate_lmh=_safe_float(src.get("permeate_lmh")),
            empty_slot=bool(src.get("empty_slot", False)),
        )

    def build_feed_batch(
        self,
        cycle_id: str,
        sources: Iterable[ReadingSource],
        gate: EpochGateConfig,
    ) -> SalineFeedBatch:
        gate.ensure_valid()
        valid_rows: List[BrineReading] = []
        future_rows: List[EpochRejection] = []
        late_rows: List[EpochRejection] = []
        skipped_empty = 0

        for src in sources:
            item = self.normalize_input(src)
            if self._is_empty_or_corrupt_target(item):
                skipped_empty += 1
                continue
            if item.captured_at > gate.end_epoch:
                future_rows.append(EpochRejection(item.reading_key, item.housing_id, item.captured_at, "future_epoch_leak"))
                continue
            if item.captured_at < gate.start_epoch:
                late_rows.append(EpochRejection(item.reading_key, item.housing_id, item.captured_at, "late_arrival_before_window"))
                continue
            valid_rows.append(item)

        valid_rows.sort(key=lambda r: r.order_key())
        future_rows.sort(key=lambda e: (e.housing_id, e.captured_at, e.reading_key))
        late_rows.sort(key=lambda e: (e.housing_id, e.captured_at, e.reading_key))

        chunks, added_empty = self._chunk_ordered(valid_rows, gate)
        fp = self._fingerprint_readings(valid_rows, self._policy_rev)
        return SalineFeedBatch(
            cycle_id=cycle_id,
            policy_rev=self._policy_rev,
            chunks=tuple(chunks),
            valid_count=len(valid_rows),
            empty_slot_count=skipped_empty + added_empty,
            future_blocked=tuple(future_rows),
            late_isolated=tuple(late_rows),
            fingerprint=fp,
            window_start_epoch=gate.start_epoch,
            window_end_epoch=gate.end_epoch,
        )

    def _chunk_ordered(
        self,
        ordered: Sequence[BrineReading],
        gate: EpochGateConfig,
    ) -> Tuple[List[BrineChunk], int]:
        if not ordered:
            return [], 0
        step = gate.chunk_size
        chunks: List[BrineChunk] = []
        padded = 0
        for pos in range(0, len(ordered), step):
            seg = list(ordered[pos : pos + step])
            bits = [True] * len(seg)
            if gate.pad_tail_chunk and len(seg) < step:
                need = step - len(seg)
                padded += need
                for k in range(need):
                    seg.append(_blank_placeholder(pos + k))
                    bits.append(False)
            chunks.append(BrineChunk(len(chunks), self._policy_rev, tuple(seg), tuple(bits)))
        return chunks, padded

    @staticmethod
    def _is_empty_or_corrupt_target(row: BrineReading) -> bool:
        if row.empty_slot or not row.reading_key or not row.housing_id:
            return True
        if row.permeate_lmh is None or not math.isfinite(row.permeate_lmh):
            return True
        return row.permeate_lmh <= BRINE_MISSING_SENTINEL

    @staticmethod
    def _fingerprint_readings(rows: Sequence[BrineReading], policy_rev: str) -> str:
        canonical = [
            [
                r.housing_id,
                r.captured_at,
                r.reading_key,
                r.mg_li_ratio,
                r.transmembrane_bar,
                r.conductivity_ms,
                r.brine_temp_c,
                r.permeate_lmh,
            ]
            for r in rows
        ]
        raw = json.dumps({"rev": policy_rev, "items": canonical}, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()
