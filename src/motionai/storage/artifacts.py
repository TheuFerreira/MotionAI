"""Persistence of lossless motion data and generation metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from motionai.domain import Motion


def save_motion_artifacts(
    motion: Motion,
    directory: Path,
    metadata: Mapping[str, Any],
    *,
    save_npy: bool = True,
    save_json: bool = True,
) -> dict[str, Path]:
    """Save selected technical artifacts and return their paths."""
    directory.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    if save_npy:
        npy_path = directory / "motion.npy"
        np.save(npy_path, motion.positions, allow_pickle=False)
        paths["npy"] = npy_path
    if save_json:
        json_path = directory / "metadata.json"
        document = {
            **motion.metadata,
            **metadata,
            "fps": motion.fps,
            "shape": list(motion.positions.shape),
            "dtype": str(motion.positions.dtype),
            "actual_duration_seconds": motion.duration_seconds,
        }
        json_path.write_text(
            json.dumps(document, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        paths["json"] = json_path
    return paths

