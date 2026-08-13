"""Optional tests using the real local MoMask source and checkpoints."""

import os
from pathlib import Path

import numpy as np
import pytest

from motionai.backends import MoMaskBackend
from motionai.domain import GenerationRequest


pytestmark = pytest.mark.integration


def _integration_enabled() -> bool:
    return os.environ.get("MOTIONAI_RUN_INTEGRATION") == "1"


@pytest.mark.skipif(
    not _integration_enabled(),
    reason="Set MOTIONAI_RUN_INTEGRATION=1 to run real-model integration tests.",
)
def test_real_momask_checkpoint_generates_finite_humanml3d_motion() -> None:
    if not Path("data/momask/source/gen_t2m.py").is_file():
        pytest.skip("Local MoMask source is unavailable.")
    backend = MoMaskBackend()
    try:
        backend.load()
        motion = backend.generate(
            GenerationRequest(
                prompt="A person takes two steps forward.",
                duration_seconds=0.4,
                seed=42,
            )
        )
    finally:
        backend.unload()

    assert motion.positions.shape == (8, 22, 3)
    assert motion.positions.dtype == np.float32
    assert np.isfinite(motion.positions).all()

