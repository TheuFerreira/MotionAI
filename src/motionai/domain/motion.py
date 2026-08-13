"""Normalized motion types shared by all model backends."""

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
from numpy.typing import NDArray


FloatMotion = NDArray[np.float32]


@dataclass(frozen=True)
class GenerationRequest:
    """Validated text-to-motion generation parameters."""

    prompt: str
    duration_seconds: float = 6.0
    seed: int = 42

    def __post_init__(self) -> None:
        if not self.prompt.strip():
            raise ValueError("The prompt cannot be empty.")
        if not 0.2 <= self.duration_seconds <= 9.8:
            raise ValueError("MoMask duration must be between 0.2 and 9.8 seconds.")
        if self.seed < 0:
            raise ValueError("The seed must be zero or greater.")


@dataclass(frozen=True)
class Motion:
    """A backend-independent sequence of XYZ joint positions."""

    positions: FloatMotion
    fps: int
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        positions = np.asarray(self.positions, dtype=np.float32)
        if positions.ndim != 3 or positions.shape[2] != 3:
            raise ValueError("Motion positions must have shape (frames, joints, 3).")
        if positions.shape[0] == 0 or positions.shape[1] == 0:
            raise ValueError("Motion positions cannot be empty.")
        if not np.isfinite(positions).all():
            raise ValueError("Motion positions must contain only finite values.")
        if self.fps <= 0:
            raise ValueError("Motion FPS must be greater than zero.")
        object.__setattr__(self, "positions", positions)

    @property
    def duration_seconds(self) -> float:
        """Return the actual motion duration."""
        return self.positions.shape[0] / self.fps

