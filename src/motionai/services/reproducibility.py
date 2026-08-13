"""Determinism checks for text-to-motion backends."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np

from motionai.backends.base import TextToMotionBackend
from motionai.domain import GenerationRequest


@dataclass(frozen=True)
class ReproducibilityResult:
    reproducible: bool
    first_sha256: str
    second_sha256: str
    maximum_absolute_difference: float


def motion_sha256(positions: np.ndarray) -> str:  # type: ignore[type-arg]
    """Hash a canonical contiguous view of a motion array."""
    canonical = np.ascontiguousarray(positions.astype(np.float32, copy=False))
    return hashlib.sha256(canonical.tobytes()).hexdigest()


def verify_reproducibility(
    backend: TextToMotionBackend,
    request: GenerationRequest,
) -> ReproducibilityResult:
    """Generate twice and compare the resulting positions exactly."""
    first = backend.generate(request).positions
    second = backend.generate(request).positions
    first_hash = motion_sha256(first)
    second_hash = motion_sha256(second)
    maximum_difference = float(np.max(np.abs(first - second)))
    return ReproducibilityResult(
        reproducible=first_hash == second_hash,
        first_sha256=first_hash,
        second_sha256=second_hash,
        maximum_absolute_difference=maximum_difference,
    )

