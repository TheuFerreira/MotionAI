"""Foot-contact correction using MoMask's released IK implementation."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from importlib import import_module
import os
from pathlib import Path
import sys
from threading import Lock
from typing import Any, Iterator

import numpy as np
from numpy.typing import NDArray

from motionai.domain import Motion
from motionai.exceptions import BackendConfigurationError


FloatMotion = NDArray[np.float32]
HUMANML3D_FOOT_JOINTS = (7, 10, 8, 11)
_WORKING_DIRECTORY_LOCK = Lock()


@dataclass(frozen=True)
class FootContactResult:
    motion: Motion
    sliding_before: float
    sliding_after: float
    improvement_percent: float


def detect_foot_contacts(positions: FloatMotion) -> NDArray[np.bool_]:
    """Detect HumanML3D ankle/toe contacts using MoMask's released thresholds."""
    feet = positions[:, HUMANML3D_FOOT_JOINTS]
    paired_heights = np.minimum(
        positions[:, (7, 10), 1], positions[:, (8, 11), 1]
    ).min(axis=1)
    sorted_heights = np.sort(paired_heights)
    start = int(0.25 * len(sorted_heights))
    stop = max(start + 1, int(0.5 * len(sorted_heights)))
    floor = float(np.mean(sorted_heights[start:stop]))
    squared_velocity = np.sum((feet[1:] - feet[:-1]) ** 2, axis=-1)
    height = feet[:-1, :, 1] - floor
    velocity_threshold = np.asarray((0.05, 0.2, 0.05, 0.2), dtype=np.float32)
    height_threshold = np.asarray((0.06, 0.03, 0.06, 0.03), dtype=np.float32)
    return np.asarray(
        (squared_velocity < velocity_threshold) & (height < height_threshold),
        dtype=np.bool_,
    )


def foot_sliding_distance(
    positions: FloatMotion,
    contacts: NDArray[np.bool_] | None = None,
) -> float:
    """Measure horizontal foot travel during detected ground contacts."""
    feet = positions[:, HUMANML3D_FOOT_JOINTS]
    horizontal = np.linalg.norm(
        feet[1:, :, (0, 2)] - feet[:-1, :, (0, 2)], axis=-1
    )
    active_contacts = detect_foot_contacts(positions) if contacts is None else contacts
    return float(np.sum(horizontal[active_contacts]))


@contextmanager
def _temporary_working_directory(path: Path) -> Iterator[None]:
    """Enter legacy source root safely for its relative template path."""
    with _WORKING_DIRECTORY_LOCK:
        previous = Path.cwd()
        os.chdir(path)
        try:
            yield
        finally:
            os.chdir(previous)


class MoMaskFootContactCorrector:
    """Apply released foot locking followed by full-body inverse kinematics."""

    def __init__(self, source_directory: Path, iterations: int = 10) -> None:
        self.source_directory = source_directory.resolve()
        self.iterations = iterations
        self._converter: Any = None

    def _load_converter(self) -> Any:
        if self._converter is not None:
            return self._converter
        if not (self.source_directory / "visualization/data/template.bvh").is_file():
            raise BackendConfigurationError("MoMask IK template.bvh was not found.")
        source = str(self.source_directory)
        if source not in sys.path:
            sys.path.insert(0, source)
        module = import_module("visualization.joints2bvh")
        with _temporary_working_directory(self.source_directory):
            self._converter = module.Joint2BVHConvertor()
        return self._converter

    def correct(self, motion: Motion) -> FootContactResult:
        if motion.positions.shape[1] != 22:
            raise ValueError("Foot-contact correction requires the 22-joint HumanML3D skeleton.")
        contacts = detect_foot_contacts(motion.positions)
        before = foot_sliding_distance(motion.positions, contacts)
        converter = self._load_converter()
        with _temporary_working_directory(self.source_directory):
            _, corrected = converter.convert(
                motion.positions.copy(),
                filename=None,
                iterations=self.iterations,
                foot_ik=True,
            )
        corrected_positions = np.asarray(corrected, dtype=np.float32)
        after = foot_sliding_distance(corrected_positions, contacts)
        improvement = 0.0 if before == 0 else (before - after) / before * 100.0
        corrected_motion = Motion(
            positions=corrected_positions,
            fps=motion.fps,
            metadata={**motion.metadata, "foot_contact_correction": True},
        )
        return FootContactResult(corrected_motion, before, after, improvement)
