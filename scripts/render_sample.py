"""Render the first generated sample to MP4."""

from pathlib import Path
import time

import numpy as np

from motionai.domain import Motion
from motionai.rendering import HumanML3DMp4Renderer


SAMPLE_DIRECTORY = Path("outputs/first-sample")
PROMPT = "A person walks forward and waves with the right hand."


def main() -> None:
    positions = np.load(SAMPLE_DIRECTORY / "motion.npy", allow_pickle=False)
    motion = Motion(positions=positions, fps=20, metadata={"prompt": PROMPT})
    started = time.perf_counter()
    output = HumanML3DMp4Renderer().render(
        motion,
        SAMPLE_DIRECTORY / "motion.mp4",
        title=PROMPT,
    )
    elapsed = time.perf_counter() - started
    print(f"video_path={output.resolve()}")
    print(f"video_bytes={output.stat().st_size}")
    print(f"render_seconds={elapsed:.2f}")


if __name__ == "__main__":
    main()

