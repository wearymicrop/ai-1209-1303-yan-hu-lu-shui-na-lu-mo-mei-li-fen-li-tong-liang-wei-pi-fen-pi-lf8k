"""Membrane housing fouling isolation, downweighting, and high-salinity tail retention."""

from .contracts import (
    FenceVerdictReport,
    FoulingFenceRules,
    HousingStatus,
    HousingVerdict,
)
from .service import MembraneFoulingFence

__all__ = [
    "FenceVerdictReport",
    "FoulingFenceRules",
    "HousingStatus",
    "HousingVerdict",
    "MembraneFoulingFence",
]
