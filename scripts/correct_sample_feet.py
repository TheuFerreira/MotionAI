"""Apply foot locking and full-body IK to the first generated sample."""

import json
from pathlib import Path

import numpy as np

from motionai.domain import Motion
from motionai.postprocessing import MoMaskFootContactCorrector
from motionai.rendering import HumanML3DMp4Renderer


def main() -> None:
    directory = Path("outputs/first-sample")
    motion = Motion(np.load(directory / "motion.npy", allow_pickle=False), fps=20)
    result = MoMaskFootContactCorrector(Path("data/momask/source")).correct(motion)
    np.save(directory / "motion-foot-locked.npy", result.motion.positions, allow_pickle=False)
    HumanML3DMp4Renderer().render(
        result.motion,
        directory / "motion-foot-locked.mp4",
        title="Foot-contact corrected",
    )
    report = {
        "foot_sliding_before": result.sliding_before,
        "foot_sliding_after": result.sliding_after,
        "improvement_percent": result.improvement_percent,
    }
    (directory / "foot-contact-report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
