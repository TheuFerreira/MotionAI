"""Generate the first MotionAI technical-proof sample with MoMask."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch

from motionai.backends import MoMaskBackend
from motionai.domain import GenerationRequest


PROMPT = "A person walks forward and waves with the right hand."
DURATION_SECONDS = 6.0
SEED = 42
OUTPUT_DIRECTORY = Path("outputs/first-sample")


def main() -> None:
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    backend = MoMaskBackend()

    if backend.device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    load_started = time.perf_counter()
    backend.load()
    load_seconds = time.perf_counter() - load_started

    generation_started = time.perf_counter()
    motion = backend.generate(
        GenerationRequest(
            prompt=PROMPT,
            duration_seconds=DURATION_SECONDS,
            seed=SEED,
        )
    )
    generation_seconds = time.perf_counter() - generation_started

    motion_path = OUTPUT_DIRECTORY / "motion.npy"
    metadata_path = OUTPUT_DIRECTORY / "metadata.json"
    np.save(motion_path, motion.positions, allow_pickle=False)

    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / 1024**2 if backend.device.type == "cuda" else 0.0
    )
    metadata = {
        **motion.metadata,
        "requested_duration_seconds": DURATION_SECONDS,
        "actual_duration_seconds": motion.duration_seconds,
        "fps": motion.fps,
        "shape": list(motion.positions.shape),
        "dtype": str(motion.positions.dtype),
        "load_seconds": load_seconds,
        "generation_seconds": generation_seconds,
        "peak_vram_mb": peak_vram_mb,
        "positions_min": float(motion.positions.min()),
        "positions_max": float(motion.positions.max()),
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    backend.unload()
    print(json.dumps(metadata, indent=2, ensure_ascii=False))
    print(f"motion_path={motion_path.resolve()}")
    print(f"metadata_path={metadata_path.resolve()}")


if __name__ == "__main__":
    main()

