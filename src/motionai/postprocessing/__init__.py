"""Optional motion post-processing stages."""

from motionai.postprocessing.foot_contact import (
    FootContactResult,
    MoMaskFootContactCorrector,
    detect_foot_contacts,
    foot_sliding_distance,
)

__all__ = [
    "FootContactResult",
    "MoMaskFootContactCorrector",
    "detect_foot_contacts",
    "foot_sliding_distance",
]
