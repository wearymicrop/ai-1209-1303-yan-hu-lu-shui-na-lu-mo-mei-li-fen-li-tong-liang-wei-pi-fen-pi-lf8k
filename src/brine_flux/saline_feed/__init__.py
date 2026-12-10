"""Brine housing micro-batch ingestion, empty-slot masking, and epoch window gating."""

from .contracts import (
    BRINE_MISSING_SENTINEL,
    BrineChunk,
    BrineReading,
    EpochGateConfig,
    EpochRejection,
    SalineFeedBatch,
)
from .service import SalineFeedIngestor

__all__ = [
    "BRINE_MISSING_SENTINEL",
    "BrineChunk",
    "BrineReading",
    "EpochGateConfig",
    "EpochRejection",
    "SalineFeedBatch",
    "SalineFeedIngestor",
]
